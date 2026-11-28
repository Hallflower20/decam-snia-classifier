"""Unified SuperNNova training loop: Baseline (CE), MC-Dropout (CE) and BBB (scaled ELBO).

* ``AdamW(lr=1e-3, wd=1e-4)``, cosine decay, grad-clip 1.0, class-weighted (and optionally
  sample-weighted) cross-entropy, early stopping on Val PR-AUC.
* BBB: ``CE + β_t · KL / (M · B)`` with optional linear KL warm-up over the first epochs.
* Runs on ``cuda:0`` with ``torch.amp.autocast`` when available, else CPU.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from decam_snia.config import RNNConfig, amp_dtype, get_device
from decam_snia.evaluation.metrics import pr_auc
from decam_snia.features.supernnova_features import SuperNNovaFeaturizer
from decam_snia.models import build_rnn
from decam_snia.models.supernnova_bbb import SuperNNovaBBBRNN, elbo_loss


class RNNSeqDataset(Dataset):
    """Pre-featurized step matrices (+ optional host-z context with train-time redshift dropout)."""

    def __init__(self, X: list[np.ndarray], y=None, w=None, hostz_dropout: float = 0.0, seed: int = 0):
        self.X = X
        self.y = np.zeros(len(X), np.int64) if y is None else np.asarray(y, np.int64)
        self.w = np.ones(len(X), np.float32) if w is None else np.asarray(w, np.float32)
        self.hostz_dropout = hostz_dropout
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i]
        if self.hostz_dropout > 0 and x.shape[1] == 17 and self.rng.random() < self.hostz_dropout:
            x = x.copy()
            x[:, 13:16] = (-1.0, -1.0, 1.0)  # hide host-z (keep mwebv)
        return x, self.y[i], self.w[i]


def collate_rnn(batch):
    xs, ys, ws = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    L, D = int(lengths.max()), xs[0].shape[1]
    X = torch.zeros(len(xs), L, D)
    for j, x in enumerate(xs):
        X[j, : len(x)] = torch.from_numpy(x)
    return X, lengths, torch.tensor(ys, dtype=torch.long), torch.tensor(ws, dtype=torch.float32)


def featurize(featurizer: SuperNNovaFeaturizer, lcs, host: np.ndarray | None = None) -> list[np.ndarray]:
    if host is None:
        return [featurizer.transform(lc) for lc in lcs]
    return [featurizer.transform(lc, h) for lc, h in zip(lcs, host)]


@torch.no_grad()
def predict_rnn(model, X: list[np.ndarray], device=None, n_samples: int | None = None, batch_size: int = 256) -> dict:
    """Ia probability (+ MC stats when ``n_samples``) for a list of step matrices."""
    device = device or next(model.parameters()).device
    model.eval()
    dl = DataLoader(RNNSeqDataset(X), batch_size=batch_size, shuffle=False, collate_fn=collate_rnn)
    out = {"p_mean": [], "p_std": [], "entropy": [], "mi": []}
    for xb, lb, _, _ in dl:
        xb, lb = xb.to(device), lb.to(device)
        if n_samples and hasattr(model, "predict_mc"):
            r = model.predict_mc(xb, lb, n_samples=n_samples)
            mean = r["mean"]
            out["p_std"].append(r["std"].cpu().numpy())
            out["entropy"].append(r["entropy"].cpu().numpy())
            out["mi"].append(r["mi"].cpu().numpy())
        else:
            if isinstance(model, SuperNNovaBBBRNN):
                model.set_stochastic(False)
            mean = F.softmax(model(xb, lb).float(), -1)
            if isinstance(model, SuperNNovaBBBRNN):
                model.set_stochastic(True)
        ia = mean[:, 1:].sum(-1) if mean.shape[-1] > 2 else mean[:, 1]
        out["p_mean"].append(ia.cpu().numpy())
        if mean.shape[-1] > 2:
            out.setdefault("p3", []).append(mean.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items() if v}


def train_rnn(variant: str, X_tr: list[np.ndarray], y_tr, X_val: list[np.ndarray], y_val, cfg: RNNConfig | None = None,
              w_tr=None, device=None, epochs: int = 100, patience: int = 15, batch_size: int = 128, lr: float = 1e-3,
              weight_decay: float = 1e-4, seed: int = 42, hostz_dropout: float = 0.0, y_val_bin=None,
              verbose: bool = False) -> tuple[torch.nn.Module, dict]:
    """Train one SuperNNova variant; early stopping on Val PR-AUC of the merged Ia probability."""
    cfg = cfg or RNNConfig()
    device = device or get_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    y_tr = np.asarray(y_tr, np.int64)
    C = int(max(y_tr.max() + 1, cfg.num_classes))
    cfg = copy.copy(cfg)
    cfg.num_classes = C
    model = build_rnn(variant, X_tr[0].shape[1], cfg).to(device)
    w_tr = np.ones(len(y_tr), np.float32) if w_tr is None else np.asarray(w_tr, np.float32)
    # inverse-frequency class weights on the (sample-weighted) class totals
    tot = np.array([w_tr[y_tr == c].sum() for c in range(C)])
    cw = torch.tensor(tot.sum() / (C * np.maximum(tot, 1e-6)), dtype=torch.float32, device=device)
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(RNNSeqDataset(X_tr, y_tr, w_tr, hostz_dropout, seed), batch_size=batch_size, shuffle=True,
                    collate_fn=collate_rnn, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    yv = np.asarray(y_val_bin if y_val_bin is not None else y_val)
    M = len(dl)
    is_bbb = variant == "bbb"
    adt = amp_dtype(device)
    hist = {"epoch": [], "loss": [], "ce": [], "kl": [], "val_pr_auc": [], "time": []}
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        tl = tce = tkl = 0.0
        beta = cfg.kl_beta * min(1.0, (ep + 1) / max(cfg.kl_warmup_epochs, 1)) if is_bbb else 0.0
        for xb, lb, yb, wb in dl:
            xb, lb, yb, wb = xb.to(device), lb.to(device), yb.to(device), wb.to(device)
            # BBB's python-loop GRU stays in fp32 (numerically delicate KL); cuDNN RNNs use autocast
            with torch.autocast(device.type, dtype=adt, enabled=adt is not None and not is_bbb):
                logits = model(xb, lb)
            sw = wb * cw[yb]
            if is_bbb:
                loss, ce, kl = elbo_loss(logits, yb, model.kl(), M, len(yb), beta, sample_weight=sw)
                tkl += float(kl)
            else:
                ce = (F.cross_entropy(logits.float(), yb, reduction="none") * sw).sum() / sw.sum()
                loss = ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += float(loss)
            tce += float(ce)
        sched.step()
        pv = predict_rnn(model, X_val, device)["p_mean"]
        score = pr_auc(yv, pv)
        for k, v in zip(hist, (ep, tl / M, tce / M, tkl / M, score, time.time() - t0)):
            hist[k].append(v)
        if verbose:
            print(f"[{variant}] ep {ep:3d} loss {tl / M:.4f} ce {tce / M:.4f} kl {tkl / M:.4f} val PR-AUC {score:.4f}")
        if score > best + 1e-4:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    hist["best_val_pr_auc"] = best
    hist["best_epoch"] = int(np.argmax(hist["val_pr_auc"]))
    model.cfg = cfg
    return model, hist


class RNNPredictor:
    """Featurizer + trained SuperNNova model; predicts directly from (possibly truncated) light curves."""

    def __init__(self, variant: str, featurizer: SuperNNovaFeaturizer, model, cfg: RNNConfig):
        self.variant, self.featurizer, self.model, self.cfg = variant, featurizer, model, cfg

    def predict_lcs(self, lcs, host: np.ndarray | None = None, n_samples: int | None = None) -> dict:
        X = featurize(self.featurizer, lcs, host if self.featurizer.regime == "phot_plus_hostz" else None)
        return predict_rnn(self.model, X, n_samples=n_samples)

    def __call__(self, lcs, n_samples: int | None = None) -> np.ndarray:
        return self.predict_lcs(lcs, n_samples=n_samples)["p_mean"]

    def save(self, path: str | Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"variant": self.variant, "cfg": asdict(self.cfg), "featurizer": self.featurizer.state_dict(),
                    "state_dict": self.model.state_dict(), "input_dim": self.featurizer.dim,
                    "extra": json.dumps(extra or {})}, path)

    @classmethod
    def load(cls, path: str | Path, device=None) -> "RNNPredictor":
        device = device or get_device()
        d = torch.load(path, map_location="cpu", weights_only=False)
        cfg = RNNConfig(**d["cfg"])
        model = build_rnn(d["variant"], d["input_dim"], cfg)
        model.load_state_dict(d["state_dict"])
        model.to(device).eval()
        return cls(d["variant"], SuperNNovaFeaturizer.from_state(d["featurizer"]), model, cfg)
