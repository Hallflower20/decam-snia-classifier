"""Inductive 30% masked self-supervised pretraining of the Masked Light-Curve Transformer.

* Data: **only** ``split == "train"`` valid light curves (labels ignored). A deterministic ~10%
  subset *inside Train* (hash of snid) is held out for SSL early stopping, so ``val``/``test``
  light curves are never read here.
* Dynamic masking: each time an item is drawn, a fresh mask ``M`` with ``|M| = max(1, ⌊0.3 L⌋)``
  (keeping ``|U| ≥ 2``; LCs with ``L < 3`` are skipped). ``s_lc``, ``t_anchor``, ``u_i`` and
  ``g_obs`` are recomputed from the unmasked set ``U`` only (:func:`~decam_snia.features.normalization.tokenize`).
* Loss: uncertainty-weighted Huber (δ = 0.5) on masked ``flux_norm`` (optional Gaussian NLL).
* AdamW(3e-4, wd 1e-2), 5-epoch warm-up + cosine → 1e-5, batch 128, AMP on CUDA.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from decam_snia.config import SSLConfig, TransformerConfig, amp_dtype, get_device
from decam_snia.data.store import LightCurve, LightCurveStore
from decam_snia.features.normalization import StandardScalerNP, crop_indices, tokenize
from decam_snia.features.tabular_features import gobs_features
from decam_snia.models.transformer import PAD_BAND, MaskedLightCurveTransformer, ssl_loss


def ssl_holdout_mask(snids: np.ndarray, frac: float = 0.10) -> np.ndarray:
    """Deterministic hash-based holdout (Knuth multiplicative hash on snid)."""
    h = (np.asarray(snids, np.uint64) * np.uint64(2654435761)) % np.uint64(1000)
    return h < np.uint64(int(frac * 1000))


def fit_gobs_scaler(lcs) -> StandardScalerNP:
    """``StandardScaler`` for ``g_obs`` fit strictly on Train light curves."""
    return StandardScalerNP().fit(np.stack([gobs_features(lc) for lc in lcs]))


def draw_mask(n: int, ratio: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask over ``n`` epochs with ``max(1, floor(ratio n))`` masked and >= 2 unmasked."""
    k = max(1, int(math.floor(ratio * n)))
    k = min(k, n - 2)
    m = np.zeros(n, bool)
    if k > 0:
        m[rng.choice(n, k, replace=False)] = True
    return m


def make_item(lc: LightCurve, scaler: StandardScalerNP, masked: np.ndarray | None = None,
              anchor_shift: float = 0.0, max_len: int = 256, y: int = -1, w: float = 1.0) -> dict:
    keep = crop_indices(lc.mjd, lc.flux, lc.fluxerr, max_len)
    mjd, band, flux, err, clean = lc.mjd[keep], lc.band[keep], lc.flux[keep], lc.fluxerr[keep], lc.clean[keep]
    if masked is not None:
        masked = masked[: len(keep)] if len(masked) >= len(keep) else masked
    unmasked = None if masked is None else ~masked
    tok = tokenize(mjd, band, flux, err, clean, unmasked, anchor_shift)
    n = len(mjd)
    return {
        "dt": tok.dt, "band": band.astype(np.int64), "u": tok.u,
        "masked": np.zeros(n, bool) if masked is None else masked,
        "gobs": scaler.transform(tok.gobs[None])[0], "n": n, "y": y, "w": w, "snid": lc.snid,
    }


class TokenDataset(Dataset):
    """Transformer token dataset over a light-curve store.

    ``mode``: ``"ssl_train"`` (fresh random mask + anchor jitter each draw), ``"ssl_eval"``
    (deterministic per-snid mask, no jitter), ``"sup_train"`` (no mask, anchor jitter),
    ``"eval"`` (no mask, no jitter). ``lcs`` may be pre-truncated light curves (early-epoch eval).
    """

    def __init__(self, lcs: list[LightCurve], scaler: StandardScalerNP, mode: str = "eval", y=None, w=None,
                 mask_ratio: float = 0.30, anchor_jitter: float = 5.0, max_len: int = 256, seed: int = 0):
        self.lcs, self.scaler, self.mode = lcs, scaler, mode
        self.y = np.full(len(lcs), -1) if y is None else np.asarray(y)
        self.w = np.ones(len(lcs), np.float32) if w is None else np.asarray(w, np.float32)
        self.mask_ratio, self.anchor_jitter, self.max_len = mask_ratio, anchor_jitter, max_len
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.lcs)

    def __getitem__(self, i):
        lc = self.lcs[i]
        n = min(len(lc), self.max_len)
        masked, shift = None, 0.0
        if self.mode == "ssl_train":
            masked = draw_mask(n, self.mask_ratio, self._rng)
            shift = float(self._rng.uniform(-self.anchor_jitter, self.anchor_jitter))
        elif self.mode == "ssl_eval":
            masked = draw_mask(n, self.mask_ratio, np.random.default_rng(int(lc.snid) % (2 ** 32) + self.seed))
        elif self.mode == "sup_train":
            shift = float(self._rng.uniform(-self.anchor_jitter, self.anchor_jitter))
        return make_item(lc, self.scaler, masked, shift, self.max_len, int(self.y[i]), float(self.w[i]))


def worker_init(worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    ds._rng = np.random.default_rng(ds.seed + 1000 * worker_id + int(torch.initial_seed() % 100000))


def collate_tokens(items: list[dict]) -> dict:
    B = len(items)
    L = max(1, max(it["n"] for it in items))
    out = {
        "dt": torch.zeros(B, L), "band": torch.full((B, L), PAD_BAND, dtype=torch.long),
        "u": torch.zeros(B, L, 5), "valid": torch.zeros(B, L, dtype=torch.bool),
        "masked": torch.zeros(B, L, dtype=torch.bool),
        "gobs": torch.from_numpy(np.stack([it["gobs"] for it in items])).float(),
        "y": torch.tensor([it["y"] for it in items], dtype=torch.long),
        "w": torch.tensor([it["w"] for it in items], dtype=torch.float32),
        "snid": torch.tensor([it["snid"] for it in items], dtype=torch.long),
    }
    for j, it in enumerate(items):
        n = it["n"]
        out["dt"][j, :n] = torch.from_numpy(it["dt"])
        out["band"][j, :n] = torch.from_numpy(it["band"])
        out["u"][j, :n] = torch.from_numpy(it["u"])
        out["valid"][j, :n] = True
        out["masked"][j, :n] = torch.from_numpy(it["masked"])
    return out


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def ssl_step_loss(model, batch, loss_type="huber", delta=0.5) -> torch.Tensor:
    f_hat, s_hat = model.reconstruct(batch)
    return ssl_loss(f_hat, s_hat, batch["u"][..., 0], batch["u"][..., 1], batch["masked"] & batch["valid"],
                    loss_type, delta)


@torch.no_grad()
def evaluate_ssl(model, loader, device, cfg: SSLConfig) -> float:
    model.eval()
    adt = amp_dtype(device)
    tot, n = 0.0, 0
    for b in loader:
        b = to_device(b, device)
        with torch.autocast(device.type, dtype=adt, enabled=adt is not None):
            loss = ssl_step_loss(model, b, cfg.loss_type, cfg.huber_delta)
        tot += float(loss) * len(b["y"])
        n += len(b["y"])
    return tot / max(n, 1)


@torch.no_grad()
def reconstruction_error(model, lcs, scaler, device=None, mask_ratio=0.3, batch_size=256, seed=0) -> np.ndarray:
    """Per-object mean |f̂ - f| on a deterministic 30% mask (zero-label anomaly score)."""
    device = device or next(model.parameters()).device
    ds = TokenDataset(lcs, scaler, "ssl_eval", mask_ratio=mask_ratio, seed=seed)
    model.eval()
    out = []
    for b in DataLoader(ds, batch_size=batch_size, collate_fn=collate_tokens):
        b = to_device(b, device)
        f_hat, _ = model.reconstruct(b)
        m = (b["masked"] & b["valid"]).float()
        err = ((f_hat - b["u"][..., 0]).abs() * m).sum(1) / m.sum(1).clamp_min(1)
        out.append(err.cpu().numpy())
    return np.concatenate(out)


def pretrain(train_lcs: list[LightCurve], holdout_lcs: list[LightCurve], scaler: StandardScalerNP,
             tcfg: TransformerConfig | None = None, cfg: SSLConfig | None = None, device=None, seed: int = 42,
             verbose: bool = True, log_every: int = 1) -> tuple[MaskedLightCurveTransformer, dict]:
    tcfg, cfg = tcfg or TransformerConfig(), cfg or SSLConfig()
    device = device or get_device()
    torch.manual_seed(seed)
    train_lcs = [lc for lc in train_lcs if len(lc) >= 3]
    holdout_lcs = [lc for lc in holdout_lcs if len(lc) >= 3]
    model = MaskedLightCurveTransformer(**asdict(tcfg)).to(device)
    tr = TokenDataset(train_lcs, scaler, "ssl_train", mask_ratio=cfg.mask_ratio, anchor_jitter=cfg.anchor_jitter_days,
                      max_len=tcfg.max_len, seed=seed)
    ho = TokenDataset(holdout_lcs, scaler, "ssl_eval", mask_ratio=cfg.mask_ratio, max_len=tcfg.max_len, seed=seed)
    nw = cfg.num_workers if device.type == "cuda" else 0
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(tr, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_tokens, num_workers=nw,
                    worker_init_fn=worker_init if nw else None, persistent_workers=bool(nw), generator=g,
                    pin_memory=device.type == "cuda")
    dlh = DataLoader(ho, batch_size=256, shuffle=False, collate_fn=collate_tokens)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * len(dl)
    warm = cfg.warmup_epochs * len(dl)

    def lr_lambda(s):
        if s < warm:
            return (s + 1) / warm
        prog = (s - warm) / max(1, steps - warm)
        return (cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * prog))) / cfg.lr

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    adt = amp_dtype(device)
    hist = {"epoch": [], "train_loss": [], "holdout_loss": [], "time": [], "lr": []}
    best, best_state = float("inf"), None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for ep in range(cfg.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in dl:
            b = to_device(b, device)
            with torch.autocast(device.type, dtype=adt, enabled=adt is not None):
                loss = ssl_step_loss(model, b, cfg.loss_type, cfg.huber_delta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss)
            nb += 1
        hl = evaluate_ssl(model, dlh, device, cfg)
        for k, v in zip(hist, (ep, tot / nb, hl, time.time() - t0, sched.get_last_lr()[0])):
            hist[k].append(v)
        if hl < best:
            best, best_state = hl, copy.deepcopy(model.state_dict())
        if verbose and ep % log_every == 0:
            print(f"[ssl] ep {ep:3d} train {tot / nb:.4f} holdout {hl:.4f} ({time.time() - t0:.1f}s)", flush=True)
    model.load_state_dict(best_state)
    hist["best_holdout_loss"] = best
    if device.type == "cuda":
        hist["peak_vram_mb"] = torch.cuda.max_memory_allocated(device) / 2 ** 20
    return model, hist


def save_transformer(model, scaler: StandardScalerNP, tcfg: TransformerConfig, path: str | Path, extra=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "tcfg": asdict(tcfg), "gobs_scaler": scaler.state_dict(),
                "extra": extra or {}}, path)


def load_transformer(path: str | Path, device=None) -> tuple[MaskedLightCurveTransformer, StandardScalerNP, TransformerConfig]:
    device = device or get_device()
    d = torch.load(path, map_location="cpu", weights_only=False)
    tcfg = TransformerConfig(**d["tcfg"])
    model = MaskedLightCurveTransformer(**asdict(tcfg))
    model.load_state_dict(d["state_dict"])
    return model.to(device).eval(), StandardScalerNP.from_state(d["gobs_scaler"]), tcfg


def load_store_split(store: LightCurveStore, cat, split: str = "train") -> list[LightCurve]:
    snids = cat.loc[(cat["split"] == split) & cat["has_valid_lc"], "snid"].to_numpy()
    return store.get_many(snids)
