"""3-stage sim-to-real curriculum for the Masked LC Transformer and the attention BiGRU (Round 1).

Stage 1 (Transformer only): masked SSL (``mask_mode="visit_block"``) on unlabeled ``split == "train"``
real light curves + the SNANA simulation sample. Val / Test light curves are never read.

Stage 2: 4-class supervised pre-finetuning on the simulations only (``0 = SNIa, 1 = CC_II,
2 = CC_Ibc, 3 = PecIa``), early-stopped on a deterministic stratified 10% sim holdout.

Stage 3: strictly fold-isolated Track A fine-tuning. For outer fold ``k`` an inner stratified
3-fold split of ``tr_k`` gives three models, each trained on 2/3 of ``tr_k`` (+ a small sim replay,
4-class CE) and early-stopped on the remaining 1/3 of ``tr_k`` (binary log-loss). ``te_k`` / Val /
Test predictions are the mean of the three inner models; the inner held-out predictions are kept
as strictly-inside-``tr_k`` inner-OOF predictions for fold-paired stacking.

Real rows use a binary likelihood on the 4-class head: ``p_Ia = softmax(logits)[0]``.
Label encoding inside a batch: ``0..3`` = sim class, ``10 + y`` = real binary label.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from decam_snia.config import SSLConfig, TransformerConfig, amp_dtype, get_device
from decam_snia.features.normalization import StandardScalerNP, lc_scale
from decam_snia.features.supernnova_features import SuperNNovaFeaturizer
from decam_snia.models.supernnova_rnn import AttnSuperNNovaRNN
from decam_snia.models.transformer import MaskedLightCurveTransformer
from decam_snia.training.pretrain_transformer import (
    TokenDataset,
    collate_tokens,
    make_item,
    pretrain,
    to_device,
    worker_init,
)
from decam_snia.training.strict_cv import inner_folds
from decam_snia.training.train_rnn import RNNSeqDataset, collate_rnn

REAL_OFFSET = 10


def mixed_loss(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Sim rows: 4-class CE. Real rows: binary NLL with ``p_Ia = softmax[0]``. Weighted mean."""
    logp = F.log_softmax(logits.float(), -1)
    is_real = y >= REAL_OFFSET
    yr = (y - REAL_OFFSET).clamp(0, 1)
    lp_ia = logp[:, 0]
    lp_non = torch.logsumexp(logp[:, 1:], -1)
    real_nll = -(yr * lp_ia + (1 - yr) * lp_non)
    sim_nll = F.nll_loss(logp, y.clamp(0, logits.shape[1] - 1), reduction="none")
    nll = torch.where(is_real, real_nll, sim_nll)
    return (nll * w).sum() / w.sum().clamp_min(1e-8)


def _bin_logloss(y, p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    w = np.where(y == 1, 0.5 / max(y.mean(), 1e-3), 0.5 / max(1 - y.mean(), 1e-3))
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())


def balanced(y) -> np.ndarray:
    y = np.asarray(y)
    w = np.ones(len(y), np.float32)
    for c in np.unique(y):
        w[y == c] = len(y) / (len(np.unique(y)) * (y == c).sum())
    return w


def stratified_holdout(y, frac=0.1, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ho = np.zeros(len(y), bool)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        ho[rng.choice(idx, max(1, int(round(frac * len(idx)))), replace=False)] = True
    return ho


# ============================================================================================
# Transformer
# ============================================================================================
def stage1_ssl(lcs_train, lcs_holdout, scaler, tcfg: TransformerConfig, epochs=40, device=None, seed=42, verbose=True):
    cfg = SSLConfig(epochs=epochs, warmup_epochs=3, num_workers=6)
    return pretrain(lcs_train, lcs_holdout, scaler, tcfg, cfg, device, seed, verbose, log_every=5,
                    mask_mode="visit_block")


@torch.no_grad()
def transformer_proba(model, lcs, scaler, n_feat, device, batch_size=256, max_len=256) -> np.ndarray:
    model.eval()
    ds = TokenDataset(lcs, scaler, "eval", max_len=max_len, n_feat=n_feat)
    out = []
    adt = amp_dtype(device)
    for b in DataLoader(ds, batch_size=batch_size, collate_fn=collate_tokens, num_workers=4 if len(lcs) > 2000 else 0):
        b = to_device(b, device)
        with torch.autocast(device.type, dtype=adt, enabled=adt is not None):
            logits, _ = model.forward_classify(b)
        out.append(F.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def _sup_loop_transformer(model, lcs, y, w, scaler, n_feat, device, epochs, patience, es_fn, lr_bb, lr_head,
                          batch_size=64, seed=0, replay=None, verbose=False, tag=""):
    """Generic supervised loop. ``replay``: (sim_lcs, y4, n_per_epoch, total_weight_frac) resampled per epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW([{"params": model.backbone_parameters(), "lr": lr_bb},
                             {"params": model.head_parameters(), "lr": lr_head}], weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    adt = amp_dtype(device)
    best, best_state, bad = np.inf, copy.deepcopy(model.state_dict()), 0
    hist = []
    for ep in range(epochs):
        model.train()
        L, Y, W = list(lcs), list(y), list(w)
        if replay is not None:
            s_lcs, s_y, n_rep, frac = replay
            j = rng.choice(len(s_lcs), min(n_rep, len(s_lcs)), replace=False)
            sw = balanced(s_y[j]) * (frac * float(np.sum(w)) / len(j))
            L += [s_lcs[i] for i in j]
            Y += list(s_y[j])
            W += list(sw)
        ds = TokenDataset(L, scaler, "sup_train", y=np.asarray(Y), w=np.asarray(W, np.float32), anchor_jitter=5.0,
                          n_feat=n_feat, seed=seed * 1000 + ep)
        nw = 6 if len(L) > 2000 else 0
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_tokens, num_workers=nw,
                        worker_init_fn=worker_init if nw else None,
                        generator=torch.Generator().manual_seed(seed + ep))
        tot = 0.0
        for b in dl:
            b = to_device(b, device)
            with torch.autocast(device.type, dtype=adt, enabled=adt is not None):
                logits, _ = model.forward_classify(b)
            loss = mixed_loss(logits, b["y"], b["w"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
        sched.step()
        score = es_fn(model)
        hist.append(score)
        if verbose:
            print(f"  [{tag}] ep {ep:2d} loss {tot / max(len(dl), 1):.4f} es {score:.4f}", flush=True)
        if score < best - 1e-4:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), {"es_curve": hist, "best": float(best), "best_epoch": int(np.argmin(hist))}


def stage2_sim_transformer(pre_state, tcfg: TransformerConfig, sim_lcs, sim_y4, scaler, device, epochs=25,
                           seed=42, verbose=True):
    kw = asdict(tcfg) | {"num_classes": 4, "head_dropout": 0.2}
    torch.manual_seed(seed)
    model = MaskedLightCurveTransformer(**kw)
    if pre_state is not None:
        model.load_state_dict({k: v for k, v in pre_state.items() if not k.startswith("cls_head")}, strict=False)
    model.to(device)
    ho = stratified_holdout(sim_y4, 0.1, seed)
    tr_l = [sim_lcs[i] for i in np.flatnonzero(~ho)]
    ho_l = [sim_lcs[i] for i in np.flatnonzero(ho)]
    y_ho = sim_y4[ho]

    def es(m):
        p = transformer_proba(m, ho_l, scaler, tcfg.n_feat, device)
        return float(F.nll_loss(torch.log(torch.from_numpy(p).clamp_min(1e-6)), torch.from_numpy(y_ho),
                                weight=torch.tensor(1.0 / np.bincount(y_ho, minlength=4).clip(1), dtype=torch.float32)))

    ytr = sim_y4[~ho]
    return _sup_loop_transformer(model, tr_l, ytr, balanced(ytr), scaler, tcfg.n_feat, device, epochs, 5, es,
                                 2e-4, 1e-3, batch_size=128, seed=seed, verbose=verbose, tag="stage2-tfm")


def stage3_folds_transformer(stage2_state, tcfg: TransformerConfig, lcs_tr, y_tr, folds, lcs_val, lcs_test, scaler,
                             sim_lcs, sim_y4, device, epochs=30, replay_frac=0.15, n_inner=3, seed=42, audit=None,
                             snid_tr=None, verbose=False) -> dict:
    kw = asdict(tcfg) | {"num_classes": 4, "head_dropout": 0.2}
    K = int(folds.max()) + 1
    oof = np.full(len(y_tr), np.nan)
    vf, tf, inner = [], [], []
    for k in range(K):
        t0 = time.time()
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        ip = np.full(len(tr), np.nan)
        pv, pt, pte = [], [], []
        for j, (a, b) in enumerate(inner_folds(y_tr[tr], n_inner, seed=seed + 101 * k)):
            model = MaskedLightCurveTransformer(**kw)
            model.load_state_dict(stage2_state)
            model.to(device)
            la = [lcs_tr[i] for i in tr[a]]
            lb = [lcs_tr[i] for i in tr[b]]
            yb = y_tr[tr[b]]
            es = lambda m: _bin_logloss(yb, transformer_proba(m, lb, scaler, tcfg.n_feat, device)[:, 0])  # noqa: E731
            ya = y_tr[tr[a]]
            model, _ = _sup_loop_transformer(model, la, REAL_OFFSET + ya, balanced(ya), scaler, tcfg.n_feat, device,
                                             epochs, 8, es, 5e-5, 3e-4, 32, seed + 7 * k + j,
                                             (sim_lcs, sim_y4, 2 * len(la), replay_frac), verbose, f"s3 k{k}j{j}")
            if audit is not None:
                audit.log("curriculum_transformer", k, "inner_fit", snid_tr[tr[a]], snid_tr[te])
                audit.log("curriculum_transformer", k, "inner_es", snid_tr[tr[b]], snid_tr[te])
            ip[b] = transformer_proba(model, lb, scaler, tcfg.n_feat, device)[:, 0]
            pte.append(transformer_proba(model, [lcs_tr[i] for i in te], scaler, tcfg.n_feat, device)[:, 0])
            pv.append(transformer_proba(model, lcs_val, scaler, tcfg.n_feat, device)[:, 0])
            pt.append(transformer_proba(model, lcs_test, scaler, tcfg.n_feat, device)[:, 0])
            del model
            torch.cuda.empty_cache()
        oof[te] = np.mean(pte, 0)
        vf.append(np.mean(pv, 0))
        tf.append(np.mean(pt, 0))
        inner.append((tr, ip))
        if verbose:
            print(f"[s3-tfm] fold {k} done ({time.time() - t0:.0f}s)", flush=True)
    return {"oof": oof, "val_folds": np.stack(vf), "test_folds": np.stack(tf), "val": np.mean(vf, 0),
            "test": np.mean(tf, 0), "inner": inner}


# ============================================================================================
# Attention BiGRU
# ============================================================================================
class RNNInputs:
    """SuperNNova nightly step matrices (featurizer fit on **simulations only**) + broadcast static
    context ``[log10 s_lc, (host...)]``. No statistic is fit on any real light curve."""

    def __init__(self, sim_lcs, host_sim: np.ndarray | None = None, max_steps: int = 128):
        self.fz = SuperNNovaFeaturizer(normalization="cosmo_quantile", regime="phot_only", max_steps=max_steps)
        self.fz.fit(sim_lcs)
        self.host_dim = 0 if host_sim is None else host_sim.shape[1]
        if host_sim is not None:
            from sklearn.preprocessing import QuantileTransformer
            H = np.where(np.isfinite(host_sim), host_sim, np.nan)
            self.h_med = np.nanmedian(H, 0)
            self.qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0)
            self.qt.fit(np.where(np.isnan(H), self.h_med, H))

    def host_block(self, H):
        H = np.where(np.isfinite(H), H, np.nan)
        miss = np.isnan(H).astype(np.float32)
        Z = np.clip(self.qt.transform(np.where(np.isnan(H), self.h_med, H)), -4, 4) / 2.0
        return np.concatenate([Z * (1 - miss), miss], 1).astype(np.float32)

    @property
    def dim(self):
        return 13 + 1 + 2 * self.host_dim

    def transform(self, lcs, host: np.ndarray | None = None) -> list[np.ndarray]:
        out = []
        HB = self.host_block(host) if (self.host_dim and host is not None) else None
        for i, lc in enumerate(lcs):
            x = self.fz.transform(lc)
            s = lc_scale(lc.flux, lc.fluxerr, "cosmo_quantile")
            g = [np.full((len(x), 1), (np.log10(s) - 2.0), np.float32)]
            if HB is not None:
                g.append(np.repeat(HB[i][None], len(x), 0))
            out.append(np.concatenate([x] + g, 1).astype(np.float32))
        return out


@torch.no_grad()
def rnn_proba(model, X, device, batch_size=512) -> np.ndarray:
    model.eval()
    out = []
    for xb, lb, _, _ in DataLoader(RNNSeqDataset(X), batch_size=batch_size, collate_fn=collate_rnn):
        out.append(F.softmax(model(xb.to(device), lb.to(device)).float(), -1).cpu().numpy())
    return np.concatenate(out)


def _sup_loop_rnn(model, X, y, w, device, epochs, patience, es_fn, lr, seed=0, replay=None, batch_size=64,
                  verbose=False, tag=""):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    best, best_state, bad = np.inf, copy.deepcopy(model.state_dict()), 0
    hist = []
    for ep in range(epochs):
        model.train()
        XX, Y, W = list(X), list(y), list(w)
        if replay is not None:
            Xs, ys, n_rep, frac = replay
            j = rng.choice(len(Xs), min(n_rep, len(Xs)), replace=False)
            XX += [Xs[i] for i in j]
            Y += list(ys[j])
            W += list(balanced(ys[j]) * (frac * float(np.sum(w)) / len(j)))
        dl = DataLoader(RNNSeqDataset(XX, np.asarray(Y), np.asarray(W, np.float32)), batch_size=batch_size,
                        shuffle=True, collate_fn=collate_rnn, generator=torch.Generator().manual_seed(seed + ep))
        for xb, lb, yb, wb in dl:
            xb, lb, yb, wb = xb.to(device), lb.to(device), yb.to(device), wb.to(device)
            loss = mixed_loss(model(xb, lb), yb, wb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        score = es_fn(model)
        hist.append(score)
        if verbose:
            print(f"  [{tag}] ep {ep:2d} es {score:.4f}", flush=True)
        if score < best - 1e-4:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), {"es_curve": hist, "best": float(best)}


def stage2_sim_rnn(X_sim, sim_y4, input_dim, device, epochs=40, seed=42, verbose=True, hidden=64):
    torch.manual_seed(seed)
    model = AttnSuperNNovaRNN(input_dim, hidden, 2, 4, 0.2).to(device)
    ho = stratified_holdout(sim_y4, 0.1, seed)
    Xtr = [X_sim[i] for i in np.flatnonzero(~ho)]
    Xho = [X_sim[i] for i in np.flatnonzero(ho)]
    yho = sim_y4[ho]
    wcls = torch.tensor(1.0 / np.bincount(yho, minlength=4).clip(1), dtype=torch.float32)

    def es(m):
        p = rnn_proba(m, Xho, device)
        return float(F.nll_loss(torch.log(torch.from_numpy(p).clamp_min(1e-6)), torch.from_numpy(yho), weight=wcls))

    ytr = sim_y4[~ho]
    return _sup_loop_rnn(model, Xtr, ytr, balanced(ytr), device, epochs, 6, es, 2e-3, seed, None, 128, verbose,
                         "stage2-rnn")


def stage3_folds_rnn(stage2_state, input_dim, X_tr, y_tr, folds, X_val, X_test, X_sim, sim_y4, device, epochs=40,
                     replay_frac=0.15, n_inner=3, seed=42, audit=None, snid_tr=None, hidden=64, name="curriculum_bigru",
                     verbose=False) -> dict:
    K = int(folds.max()) + 1
    oof = np.full(len(y_tr), np.nan)
    vf, tf, inner = [], [], []
    for k in range(K):
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        ip = np.full(len(tr), np.nan)
        pv, pt, pte = [], [], []
        for j, (a, b) in enumerate(inner_folds(y_tr[tr], n_inner, seed=seed + 101 * k)):
            model = AttnSuperNNovaRNN(input_dim, hidden, 2, 4, 0.2)
            model.load_state_dict(stage2_state)
            model.to(device)
            Xa, Xb = [X_tr[i] for i in tr[a]], [X_tr[i] for i in tr[b]]
            ya, yb = y_tr[tr[a]], y_tr[tr[b]]
            es = lambda m: _bin_logloss(yb, rnn_proba(m, Xb, device)[:, 0])  # noqa: E731
            model, _ = _sup_loop_rnn(model, Xa, REAL_OFFSET + ya, balanced(ya), device, epochs, 8, es, 3e-4,
                                     seed + 7 * k + j, (X_sim, sim_y4, 2 * len(Xa), replay_frac), 32, verbose,
                                     f"s3-rnn k{k}j{j}")
            if audit is not None:
                audit.log(name, k, "inner_fit", snid_tr[tr[a]], snid_tr[te])
                audit.log(name, k, "inner_es", snid_tr[tr[b]], snid_tr[te])
            ip[b] = rnn_proba(model, Xb, device)[:, 0]
            pte.append(rnn_proba(model, [X_tr[i] for i in te], device)[:, 0])
            pv.append(rnn_proba(model, X_val, device)[:, 0])
            pt.append(rnn_proba(model, X_test, device)[:, 0])
        oof[te] = np.mean(pte, 0)
        vf.append(np.mean(pv, 0))
        tf.append(np.mean(pt, 0))
        inner.append((tr, ip))
    return {"oof": oof, "val_folds": np.stack(vf), "test_folds": np.stack(tf), "val": np.mean(vf, 0),
            "test": np.mean(tf, 0), "inner": inner}


# ============================================================================================
# Round 2 utilities: SWA, sim-fit context scaler
# ============================================================================================
class SWA:
    """Uniform running average of a model's floating-point state over the final epochs."""

    def __init__(self):
        self.n, self.avg = 0, None

    def update(self, model):
        sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
        if self.avg is None:
            self.avg = sd
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    self.avg[k] += (v - self.avg[k]) / (self.n + 1)
                else:
                    self.avg[k] = v
        self.n += 1

    def apply(self, model):
        ref = model.state_dict()
        model.load_state_dict({k: v.to(ref[k].dtype) for k, v in self.avg.items()})
        return model


class SimContextScaler:
    """Quantile→normal transform of late-fusion context columns fit on **simulations only** (+ missing
    flags). No statistic is fit on any real object."""

    def __init__(self, C_sim: np.ndarray):
        from sklearn.preprocessing import QuantileTransformer
        H = np.where(np.isfinite(C_sim), C_sim, np.nan)
        self.med = np.nan_to_num(np.nanmedian(H, 0), nan=0.0)
        self.qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0)
        self.qt.fit(np.where(np.isnan(H), self.med, H))
        self.dim = 2 * C_sim.shape[1]

    def transform(self, C: np.ndarray) -> np.ndarray:
        H = np.where(np.isfinite(C), C, np.nan)
        miss = np.isnan(H).astype(np.float32)
        Z = np.clip(self.qt.transform(np.where(np.isnan(H), self.med, H)), -4, 4) / 2.0
        return np.concatenate([Z * (1 - miss), miss], 1).astype(np.float32)


# ============================================================================================
# Round 2: GP-ResNet1D curriculum
# ============================================================================================
GRID_LEN = 61


def _crop(x: torch.Tensor, off: torch.Tensor, margin: int = 2) -> torch.Tensor:
    idx = (margin + off)[:, None] + torch.arange(GRID_LEN, device=x.device)[None, :]
    return torch.gather(x, 2, idx[:, None, :].expand(-1, x.shape[1], -1))


def grid_augment(x: torch.Tensor, gen: torch.Generator, p_band=0.15, p_pre=0.15, max_shift=2) -> torch.Tensor:
    """±``2·max_shift`` d phase jitter, random 1–2 band dropout (mean→0, σ→2) and pre-peak masking."""
    B, dev = x.shape[0], x.device
    off = torch.randint(-max_shift, max_shift + 1, (B,), generator=gen).to(dev)
    x = _crop(x, off).clone()
    r = torch.rand(B, generator=gen)
    for i in (r < p_band).nonzero().flatten().tolist():
        nb = 1 + int(torch.rand(1, generator=gen) < 0.5)
        bands = torch.randperm(4, generator=gen)[:nb].tolist()
        for b in bands:
            x[i, b] = 0.0
            x[i, 4 + b] = 2.0
    r2 = torch.rand(B, generator=gen)
    phases = -30.0 + 2.0 * torch.arange(GRID_LEN, device=dev)
    for i in (r2 < p_pre).nonzero().flatten().tolist():
        cut = float(-5.0 + 20.0 * torch.rand(1, generator=gen))
        m = phases < cut
        x[i, :4, m] = 0.0
        x[i, 4:8, m] = 2.0
    return x


@torch.no_grad()
def gpr_proba(model, X: np.ndarray, ctx: np.ndarray | None, device, shifts=(-1, 0, 1), batch_size=1024) -> np.ndarray:
    """Softmax probabilities averaged (in log space) over phase-shift TTA crops."""
    model.eval()
    out = []
    for s in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[s:s + batch_size]).to(device)
        cb = None if ctx is None else torch.from_numpy(ctx[s:s + batch_size]).to(device)
        lp = torch.stack([F.log_softmax(model(_crop(xb, torch.full((len(xb),), o, device=device)), cb).float(), -1)
                          for o in shifts]).mean(0)   # mask-aware wrappers default to is_real_mask = 1
        out.append(F.softmax(lp, -1).cpu().numpy())
    return np.concatenate(out)


def _gpr_loop(model, X, y, w, ctx, device, epochs, lr, seed, swa_last=0, replay=None, batch_size=64,
              weight_decay=1e-2, aux=None, param_groups=None):
    """Fixed-epoch cosine training (no early stopping); SWA over the final ``swa_last`` epochs.
    ``replay = (X_sim, y4, ctx_sim, n_per_epoch, total_weight_frac)``.
    ``aux = (A [N, d], M [N, d] bool, aux_w)`` (row-aligned with ``X``; Stage 2 on simulations only):
    adds ``aux_w ·`` masked SmoothL1 between ``model(..., return_aux=True)[1]`` and ``A``.
    Round 4: ``param_groups`` (AdamW groups with their own ``lr`` / ``weight_decay``; the cosine schedule
    decays each to 2% of its own base lr) and models with ``uses_real_mask = True`` receive
    ``is_real_mask = (y >= REAL_OFFSET)`` so simulated replay rows never reach the host branch."""
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if param_groups is None:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    else:
        opt = torch.optim.AdamW(param_groups)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(e, epochs) / epochs)))
    use_mask = bool(getattr(model, "uses_real_mask", False))
    swa = SWA() if swa_last else None
    if aux is not None:
        assert replay is None and len(aux[0]) == len(X)
        A_all, M_all, aux_w = np.asarray(aux[0], np.float32), np.asarray(aux[1], np.float32), float(aux[2])
    for ep in range(epochs):
        model.train()
        XX, YY, WW, CC = X, y, w, ctx
        if replay is not None:
            Xs, ys, cs, n_rep, frac = replay
            j = rng.choice(len(Xs), min(n_rep, len(Xs)), replace=False)
            sw = balanced(ys[j]) * (frac * float(np.sum(w)) / len(j))
            XX, YY, WW = np.concatenate([X, Xs[j]]), np.concatenate([y, ys[j]]), np.concatenate([w, sw])
            CC = None if ctx is None else np.concatenate([ctx, cs[j]])
        perm = rng.permutation(len(XX))
        for s in range(0, len(perm), batch_size):
            b = perm[s:s + batch_size]
            xb = grid_augment(torch.from_numpy(XX[b]).to(device), gen)
            cb = None if CC is None else torch.from_numpy(CC[b]).to(device)
            yb = torch.from_numpy(np.asarray(YY[b])).long().to(device)
            wb = torch.from_numpy(np.asarray(WW[b], np.float32)).to(device)
            if use_mask:
                assert aux is None
                loss = mixed_loss(model(xb, cb, is_real_mask=(yb >= REAL_OFFSET).float()), yb, wb)
            elif aux is None:
                loss = mixed_loss(model(xb, cb), yb, wb)
            else:
                logits, pa = model(xb, cb, return_aux=True)
                At = torch.from_numpy(A_all[b]).to(device)
                Mt = torch.from_numpy(M_all[b]).to(device)
                la = (F.smooth_l1_loss(pa.float(), At, reduction="none") * Mt).sum() / Mt.sum().clamp_min(1.0)
                loss = mixed_loss(logits, yb, wb) + aux_w * la
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if swa is not None and ep >= epochs - swa_last:
            swa.update(model)
    if swa is not None:
        swa.apply(model)
    return model.eval()


def _gp_model(arch="resnet", ctx_dim=0, aux_dim=0):
    from decam_snia.models.gp_resnet import make_gp_model
    return make_gp_model(arch, ctx_dim=ctx_dim, aux_dim=aux_dim)


def gpr_stage2(X_sim, y4, ctx_sim, device, epochs=40, seed=42, ctx_dim=0, arch="resnet", aux_targets=None,
               aux_mask=None, aux_w=0.15, lr=2e-3):
    """4-class class-balanced pretraining on all simulations (fixed epochs + SWA over the last 6).

    Round 3: ``arch`` ∈ {``resnet``, ``patch``}; with ``aux_targets`` / ``aux_mask`` (``[N_sim, d]``,
    simulation truth only) an auxiliary physics head is trained jointly (weight ``aux_w``)."""
    torch.manual_seed(seed)
    aux_dim = 0 if aux_targets is None else int(np.asarray(aux_targets).shape[1])
    model = _gp_model(arch, ctx_dim, aux_dim).to(device)
    aux = None if aux_targets is None else (aux_targets, aux_mask, aux_w)
    return _gpr_loop(model, X_sim, y4, balanced(y4), ctx_sim, device, epochs, lr, seed, swa_last=6,
                     batch_size=256, aux=aux)


def stage3_folds_gpr(stage2_state, X_tr, y_tr, folds, X_val, X_test, X_sim, y4, device, ctx=None, ctx_sim=None,
                     epochs=25, swa_last=6, replay_frac=0.25, n_seeds=3, n_inner=3, seed=42, audit=None, snid_tr=None,
                     name="gp_resnet1d", ctx_dim=0, lr=5e-4, arch="resnet", aux_dim=0, verbose=False,
                     batch_size=32) -> dict:
    """Strict fold-isolated fine-tuning: ``n_seeds`` fixed-epoch SWA models on ``tr_k`` (→ ``te_k``,
    Val, Test) + ``n_inner`` inner-fold models on ``tr_k[a]`` (→ unbiased inner-OOF ``ip[b]``).
    The Stage-2 auxiliary head (``aux_dim``) is loaded but receives no loss in Stage 3."""
    K = int(folds.max()) + 1
    oof = np.full(len(y_tr), np.nan)
    vf, tf, inner = [], [], []
    cx = (lambda idx: None) if ctx is None else (lambda idx: ctx["train"][idx])  # noqa: E731

    def fit(idx, sd):
        m = _gp_model(arch, ctx_dim, aux_dim)
        m.load_state_dict(stage2_state)
        m.to(device)
        ya = y_tr[idx]
        return _gpr_loop(m, X_tr[idx], REAL_OFFSET + ya, balanced(ya), cx(idx), device, epochs, lr, sd, swa_last,
                         (X_sim, y4, ctx_sim, 2 * len(idx), replay_frac), batch_size=batch_size)

    for k in range(K):
        t0 = time.time()
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        ip = np.full(len(tr), np.nan)
        for j, (a, b) in enumerate(inner_folds(y_tr[tr], n_inner, seed=seed + 101 * k)):
            m = fit(tr[a], seed + 7 * k + j)
            ip[b] = gpr_proba(m, X_tr[tr[b]], cx(tr[b]), device)[:, 0]
            if audit is not None:
                audit.log(name, k, "inner_fit", snid_tr[tr[a]], snid_tr[te])
        pte, pv, pt = [], [], []
        for sd in range(n_seeds):
            m = fit(tr, seed + 1000 * (sd + 1) + 7 * k)
            if audit is not None:
                audit.log(name, k, "fold_fit", snid_tr[tr], snid_tr[te])
            pte.append(logit_np(gpr_proba(m, X_tr[te], cx(te), device)[:, 0]))
            pv.append(logit_np(gpr_proba(m, X_val, None if ctx is None else ctx["val"], device)[:, 0]))
            pt.append(logit_np(gpr_proba(m, X_test, None if ctx is None else ctx["test"], device)[:, 0]))
        oof[te] = sigmoid_np(np.mean(pte, 0))
        vf.append(sigmoid_np(np.mean(pv, 0)))
        tf.append(sigmoid_np(np.mean(pt, 0)))
        inner.append((tr, ip))
        if verbose:
            print(f"  [{name}] fold {k} done ({time.time() - t0:.0f}s)", flush=True)
    return {"oof": oof, "val_folds": np.stack(vf), "test_folds": np.stack(tf), "val": np.mean(vf, 0),
            "test": np.mean(tf, 0), "inner": inner}


# ============================================================================================
# Round 4: zero-init residual real-only host fusion on top of the pure-LC Stage-2 model
# ============================================================================================
class ZeroInitResidualHost(nn.Module):
    """``logits = base.forward_lc(x) + host_out(host_mlp(ctx)) · is_real_mask``.

    ``base`` is the pure light-curve Stage-2 model (``ctx_dim = 0``). ``host_out`` has **both** weight and
    bias zero-initialized and there is no multiplicative gate parameter, so at step 0 the output equals the
    base exactly while ``∂L/∂host_out.weight = δ · h`` is non-zero on real rows (no ``0·0`` saddle). Rows
    with ``is_real_mask = 0`` (simulated replay) contribute exactly zero to every host-branch gradient.
    """

    uses_real_mask = True

    def __init__(self, base: nn.Module, ctx_dim: int, ctx_hidden: int = 32, ctx_dropout: float = 0.35,
                 num_classes: int = 4):
        super().__init__()
        self.base = base
        self.ctx_dim = ctx_dim
        self.host_mlp = nn.Sequential(nn.Linear(ctx_dim, ctx_hidden), nn.GELU(), nn.Dropout(ctx_dropout),
                                      nn.Linear(ctx_hidden, ctx_hidden), nn.GELU(), nn.Dropout(ctx_dropout))
        self.host_out = nn.Linear(ctx_hidden, num_classes)
        nn.init.zeros_(self.host_out.weight)
        nn.init.zeros_(self.host_out.bias)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None, is_real_mask: torch.Tensor | None = None):
        lg = self.base.forward_lc(x)
        if ctx is None:
            return lg
        if is_real_mask is None:
            is_real_mask = torch.ones(len(x), device=x.device, dtype=lg.dtype)
        return lg + self.host_out(self.host_mlp(ctx)) * is_real_mask.to(lg.dtype).unsqueeze(-1)

    def lc_parameters(self):
        return list(self.base.parameters())

    def host_parameters(self):
        return list(self.host_mlp.parameters()) + list(self.host_out.parameters())


class RealContextScaler(SimContextScaler):
    """Quantile→normal + missing-flag context transform fit on **real** ``tr_k`` (or ``tr_k[a]``) rows only."""


def stage3_folds_gpr_real_host(stage2_lc_state, X_tr, y_tr, folds, X_val, X_test, X_sim, y4, device, C_raw,
                               epochs=25, swa_last=6, replay_frac=0.25, n_seeds=4, n_inner=3, seed=42, audit=None,
                               snid_tr=None, name="gp_host", arch="resnet21", aux_dim=0, lr_lc=5e-4, wd_lc=1e-2,
                               lr_host=2e-3, wd_host=0.10, ctx_hidden=32, ctx_dropout=0.35, batch_size=48,
                               verbose=False) -> dict:
    """``phot_all`` Stage 3: every fold / seed starts from the **pure-LC** Stage-2 checkpoint wrapped in
    :class:`ZeroInitResidualHost`. ``C_raw`` (dict split → raw host columns) is transformed by a
    :class:`RealContextScaler` fit strictly on the fit rows (``tr_k`` or ``tr_k[a]``; audited as
    ``ctx_scaler_fit``). Simulated replay rows carry a zero context and ``is_real_mask = 0``.
    Two AdamW groups: LC trunk ``(lr_lc, wd_lc)``, host branch ``(lr_host, wd_host)``."""
    K = int(folds.max()) + 1
    oof = np.full(len(y_tr), np.nan)
    vf, tf, inner = [], [], []
    ctx_dim = 2 * C_raw["train"].shape[1]
    zsim = np.zeros((len(X_sim), ctx_dim), np.float32)

    def fit(idx, sd, k, purpose):
        sc = RealContextScaler(C_raw["train"][idx])
        if audit is not None:
            audit.log(name, k, "ctx_scaler_fit" + ("_inner" if purpose == "inner_fit" else ""), snid_tr[idx],
                      snid_tr[folds == k])
        torch.manual_seed(sd)
        base = _gp_model(arch, 0, aux_dim)
        base.load_state_dict(stage2_lc_state)
        m = ZeroInitResidualHost(base, ctx_dim, ctx_hidden, ctx_dropout).to(device)
        groups = [{"params": m.lc_parameters(), "lr": lr_lc, "weight_decay": wd_lc},
                  {"params": m.host_parameters(), "lr": lr_host, "weight_decay": wd_host}]
        ya = y_tr[idx]
        m = _gpr_loop(m, X_tr[idx], REAL_OFFSET + ya, balanced(ya), sc.transform(C_raw["train"][idx]), device,
                      epochs, lr_lc, sd, swa_last, (X_sim, y4, zsim, 2 * len(idx), replay_frac),
                      batch_size=batch_size, param_groups=groups)
        return m, sc

    for k in range(K):
        t0 = time.time()
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        ip = np.full(len(tr), np.nan)
        for j, (a, b) in enumerate(inner_folds(y_tr[tr], n_inner, seed=seed + 101 * k)):
            m, sc = fit(tr[a], seed + 7 * k + j, k, "inner_fit")
            ip[b] = gpr_proba(m, X_tr[tr[b]], sc.transform(C_raw["train"][tr[b]]), device)[:, 0]
            if audit is not None:
                audit.log(name, k, "inner_fit", snid_tr[tr[a]], snid_tr[te])
        pte, pv, pt = [], [], []
        for sd in range(n_seeds):
            m, sc = fit(tr, seed + 1000 * (sd + 1) + 7 * k, k, "fold_fit")
            if audit is not None:
                audit.log(name, k, "fold_fit", snid_tr[tr], snid_tr[te])
            pte.append(logit_np(gpr_proba(m, X_tr[te], sc.transform(C_raw["train"][te]), device)[:, 0]))
            pv.append(logit_np(gpr_proba(m, X_val, sc.transform(C_raw["val"]), device)[:, 0]))
            pt.append(logit_np(gpr_proba(m, X_test, sc.transform(C_raw["test"]), device)[:, 0]))
        oof[te] = sigmoid_np(np.mean(pte, 0))
        vf.append(sigmoid_np(np.mean(pv, 0)))
        tf.append(sigmoid_np(np.mean(pt, 0)))
        inner.append((tr, ip))
        if verbose:
            print(f"  [{name}] fold {k} done ({time.time() - t0:.0f}s)", flush=True)
    return {"oof": oof, "val_folds": np.stack(vf), "test_folds": np.stack(tf), "val": np.mean(vf, 0),
            "test": np.mean(tf, 0), "inner": inner}


def logit_np(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


# ============================================================================================
# Round 2: fixed Transformer (band dropout, pre-peak truncation, fixed epochs + SWA, TTA, host fusion)
# ============================================================================================
def augment_lc(lc, rng: np.random.Generator, p_band=0.15, p_keep1=0.05, p_pre=0.15):
    """Random band dropout (drop 1–2 bands with p=0.15, keep a single band with p=0.05) and random
    pre-peak truncation (p=0.15: drop epochs with ``t - t_peak < U(-5, +15)`` d)."""
    from decam_snia.data.store import LightCurve
    keep = np.ones(len(lc), bool)
    present = np.unique(lc.band)
    r = rng.random()
    if len(present) >= 2 and r < p_keep1:
        snr = lc.flux / lc.fluxerr
        bb = present[np.argmax([np.max(snr[lc.band == b]) for b in present])]
        keep &= lc.band == bb
    elif len(present) >= 2 and r < p_keep1 + p_band:
        nb = min(len(present) - 1, 1 + int(rng.random() < 0.5))
        keep &= ~np.isin(lc.band, rng.choice(present, nb, replace=False))
    if rng.random() < p_pre:
        tpk = lc.mjd[int(np.argmax(np.where(keep, lc.flux, -np.inf)))]
        keep &= lc.mjd >= tpk + rng.uniform(-5, 15)
    if keep.sum() < 3:
        return lc
    return LightCurve(lc.snid, lc.mjd[keep], lc.band[keep], lc.flux[keep], lc.fluxerr[keep], lc.clean[keep],
                      lc.detect[keep])


class R2TokenDataset(TokenDataset):
    """Supervised token dataset with Round 2 LC augmentation, fixed anchor shifts (TTA) and an
    optional late-fusion context vector per item."""

    def __init__(self, lcs, scaler, mode="eval", y=None, w=None, n_feat=8, seed=0, ctx=None, augment=False,
                 shift=0.0, anchor_jitter=5.0):
        super().__init__(lcs, scaler, mode, y=y, w=w, n_feat=n_feat, seed=seed, anchor_jitter=anchor_jitter)
        self.ctx, self.augment, self.fixed_shift = ctx, augment, shift

    def __getitem__(self, i):
        lc = self.lcs[i]
        if self.augment:
            lc = augment_lc(lc, self._rng)
        shift = float(self._rng.uniform(-self.anchor_jitter, self.anchor_jitter)) if self.mode == "sup_train" \
            else self.fixed_shift
        it = make_item(lc, self.scaler, None, shift, self.max_len, int(self.y[i]), float(self.w[i]), self.n_feat)
        if self.ctx is not None:
            it["ctx"] = self.ctx[i]
        return it


def collate_tokens_ctx(items):
    out = collate_tokens(items)
    if "ctx" in items[0]:
        out["ctx"] = torch.from_numpy(np.stack([it["ctx"] for it in items])).float()
    return out


class TransformerLateFusion(nn.Module):
    """Wraps a 4-class transformer: logits = Linear([z || MLP(ctx)]), context fused after pooling.
    Initialized so that the zero-context output equals the base head (host columns start at 0)."""

    def __init__(self, base, ctx_dim: int, ctx_hidden: int = 32, dropout: float = 0.3):
        super().__init__()
        self.base = base
        self.ctx = nn.Sequential(nn.Linear(ctx_dim, ctx_hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ctx_hidden, ctx_hidden), nn.GELU(), nn.Dropout(dropout))
        d = base.cls_head.in_features
        self.head = nn.Linear(d + ctx_hidden, base.cls_head.out_features)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.weight[:, :d] = base.cls_head.weight
            self.head.bias.copy_(base.cls_head.bias)

    def forward_classify(self, batch):
        z = self.base.encode_latent(batch)
        h = torch.cat([self.base.head_dropout(z), self.ctx(batch["ctx"])], -1)
        return self.head(h), z

    def backbone_parameters(self):
        return self.base.backbone_parameters()

    def head_parameters(self):
        return self.base.head_parameters() + list(self.ctx.parameters()) + list(self.head.parameters())


@torch.no_grad()
def transformer_proba_tta(model, lcs, scaler, n_feat, device, shifts=(-4.0, -2.0, 0.0, 2.0, 4.0), ctx=None,
                          batch_size=256) -> np.ndarray:
    """5× anchor-jitter TTA: log-softmax averaged over fixed anchor shifts."""
    model.eval()
    adt = amp_dtype(device)
    acc = None
    for sh in shifts:
        ds = R2TokenDataset(lcs, scaler, "eval", n_feat=n_feat, ctx=ctx, shift=sh)
        out = []
        for b in DataLoader(ds, batch_size=batch_size, collate_fn=collate_tokens_ctx,
                            num_workers=4 if len(lcs) > 2000 else 0):
            b = to_device(b, device)
            with torch.autocast(device.type, dtype=adt, enabled=adt is not None):
                logits, _ = model.forward_classify(b)
            out.append(F.log_softmax(logits.float(), -1).cpu().numpy())
        lp = np.concatenate(out)
        acc = lp if acc is None else acc + lp
    lp = acc / len(shifts)
    p = np.exp(lp - lp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def _fixed_loop_transformer(model, lcs, y, w, scaler, n_feat, device, epochs, lr_bb, lr_head, batch_size=64, seed=0,
                            replay=None, swa_last=6, ctx=None, verbose=False, tag=""):
    """Fixed-epoch cosine training with Round 2 augmentation; SWA over the final ``swa_last`` epochs.
    ``replay = (sim_lcs, y4, n_per_epoch, total_weight_frac, sim_ctx)``."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW([{"params": model.backbone_parameters(), "lr": lr_bb},
                             {"params": model.head_parameters(), "lr": lr_head}], weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    adt = amp_dtype(device)
    swa = SWA() if swa_last else None
    for ep in range(epochs):
        model.train()
        L, Y, W = list(lcs), list(y), list(w)
        C = None if ctx is None else [c for c in ctx]
        if replay is not None:
            s_lcs, s_y, n_rep, frac, s_ctx = replay
            j = rng.choice(len(s_lcs), min(n_rep, len(s_lcs)), replace=False)
            sw = balanced(s_y[j]) * (frac * float(np.sum(w)) / len(j))
            L += [s_lcs[i] for i in j]
            Y += list(s_y[j])
            W += list(sw)
            if C is not None:
                C += [s_ctx[i] for i in j]
        ds = R2TokenDataset(L, scaler, "sup_train", y=np.asarray(Y), w=np.asarray(W, np.float32), n_feat=n_feat,
                            seed=seed * 1000 + ep, ctx=None if C is None else np.asarray(C, np.float32),
                            augment=True)
        nw = 6 if len(L) > 2000 else 0
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_tokens_ctx, num_workers=nw,
                        worker_init_fn=worker_init if nw else None,
                        generator=torch.Generator().manual_seed(seed + ep))
        tot = 0.0
        for b in dl:
            b = to_device(b, device)
            with torch.autocast(device.type, dtype=adt, enabled=adt is not None):
                logits, _ = model.forward_classify(b)
            loss = mixed_loss(logits, b["y"], b["w"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
        sched.step()
        if swa is not None and ep >= epochs - swa_last:
            swa.update(model)
        if verbose:
            print(f"  [{tag}] ep {ep:2d} loss {tot / max(len(dl), 1):.4f}", flush=True)
    if swa is not None:
        swa.apply(model)
    return model.eval()


def stage2_sim_transformer_r2(pre_state, tcfg: TransformerConfig, sim_lcs, sim_y4, scaler, device, epochs=20,
                              seed=42, verbose=True):
    """4-class sim pre-finetuning with band dropout / pre-peak truncation, fixed epochs + SWA."""
    kw = asdict(tcfg) | {"num_classes": 4, "head_dropout": 0.2, "band_fallback": True}
    torch.manual_seed(seed)
    model = MaskedLightCurveTransformer(**kw)
    if pre_state is not None:
        model.load_state_dict({k: v for k, v in pre_state.items() if not k.startswith("cls_head")}, strict=False)
    model.to(device)
    return _fixed_loop_transformer(model, sim_lcs, sim_y4, balanced(sim_y4), scaler, tcfg.n_feat, device, epochs,
                                   2e-4, 1e-3, batch_size=128, seed=seed, swa_last=4, verbose=verbose,
                                   tag="stage2-tfm-r2")


def stage3_folds_transformer_r2(stage2_state, tcfg: TransformerConfig, lcs_tr, y_tr, folds, lcs_val, lcs_test, scaler,
                                sim_lcs, sim_y4, device, epochs=25, swa_last=6, replay_frac=0.25, n_seeds=3,
                                n_inner=3, seed=42, audit=None, snid_tr=None, name="curriculum_transformer",
                                ctx=None, ctx_sim=None, verbose=False) -> dict:
    """Fold-isolated fine-tuning: ``n_seeds`` fixed-epoch SWA models on ``tr_k`` + ``n_inner`` inner-fold
    models for unbiased inner-OOF; 5× anchor-jitter TTA at evaluation. ``ctx`` (dict split → array)
    enables the late-fusion host head."""
    kw = asdict(tcfg) | {"num_classes": 4, "head_dropout": 0.2, "band_fallback": True}
    K = int(folds.max()) + 1
    oof = np.full(len(y_tr), np.nan)
    vf, tf, inner = [], [], []
    cx = (lambda idx: None) if ctx is None else (lambda idx: ctx["train"][idx])  # noqa: E731

    def build():
        base = MaskedLightCurveTransformer(**kw)
        base.load_state_dict(stage2_state)
        m = base if ctx is None else TransformerLateFusion(base, ctx["train"].shape[1])
        return m.to(device)

    def fit(idx, sd):
        m = build()
        ya = y_tr[idx]
        return _fixed_loop_transformer(m, [lcs_tr[i] for i in idx], REAL_OFFSET + ya, balanced(ya), scaler,
                                       tcfg.n_feat, device, epochs, 5e-5, 3e-4, 32, sd,
                                       (sim_lcs, sim_y4, 2 * len(idx), replay_frac, ctx_sim), swa_last, cx(idx))

    P = lambda m, lcs, c: transformer_proba_tta(m, lcs, scaler, tcfg.n_feat, device, ctx=c)[:, 0]  # noqa: E731
    for k in range(K):
        t0 = time.time()
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        ip = np.full(len(tr), np.nan)
        for j, (a, b) in enumerate(inner_folds(y_tr[tr], n_inner, seed=seed + 101 * k)):
            m = fit(tr[a], seed + 7 * k + j)
            ip[b] = P(m, [lcs_tr[i] for i in tr[b]], cx(tr[b]))
            if audit is not None:
                audit.log(name, k, "inner_fit", snid_tr[tr[a]], snid_tr[te])
            del m
            torch.cuda.empty_cache()
        pte, pv, pt = [], [], []
        for sd in range(n_seeds):
            m = fit(tr, seed + 1000 * (sd + 1) + 7 * k)
            if audit is not None:
                audit.log(name, k, "fold_fit", snid_tr[tr], snid_tr[te])
            pte.append(logit_np(P(m, [lcs_tr[i] for i in te], cx(te))))
            pv.append(logit_np(P(m, lcs_val, None if ctx is None else ctx["val"])))
            pt.append(logit_np(P(m, lcs_test, None if ctx is None else ctx["test"])))
            del m
            torch.cuda.empty_cache()
        oof[te] = sigmoid_np(np.mean(pte, 0))
        vf.append(sigmoid_np(np.mean(pv, 0)))
        tf.append(sigmoid_np(np.mean(pt, 0)))
        inner.append((tr, ip))
        if verbose:
            print(f"[s3-tfm-r2:{name}] fold {k} done ({time.time() - t0:.0f}s)", flush=True)
    return {"oof": oof, "val_folds": np.stack(vf), "test_folds": np.stack(tf), "val": np.mean(vf, 0),
            "test": np.mean(tf, 0), "inner": inner}
