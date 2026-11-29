#!/usr/bin/env python
"""Strict 5-fold training of the full model suite on the Zenodo 3265189 DES simulations (~1.98M LCs).

For every fold ``k`` (``cv_fold`` from ``data/processed/zenodo_3265189/catalog.parquet``):

* **fit rows**  ``cv_fold != k & ~es_holdout`` – all scalers (LogDtScaler, ``g_obs`` scaler, aux-target
  moments) and model weights;
* **ES rows**   ``cv_fold != k &  es_holdout`` (~5%) – early stopping / checkpoint selection and the
  fold's Platt calibration;
* **OOF rows**  ``cv_fold == k`` – never touched until the fold's final prediction;
* **real DES**  508 Track A spectroscopic + 59 ``SNIa?`` objects – predicted by all 5 fold models and
  averaged in logit space. **No real DES row is used for any fit, scaler, early stop or calibration.**

Model keys (``z32_*``)::

    snn_baseline_phot (M1_sim)  snn_mcdropout_phot (M2_sim)  snn_bbb_phot (M3_sim)  snn_baseline_hostz
    tfx_scratch_xgb (M4_sim)  tfx_pretrained_linear (M5_sim)  tfx_pretrained_xgb (M6_sim)  tab_xgb (M7_sim)
    gp_resnet21_phot  gp_patch_tfm_phot  gp_bigru_phot  gp_gbdt_phot  gp_patch_tfm_hostz  gp_gbdt_hostz
    blend_gp_neural_3arch_phot (M10_sim)  blend_gp_hybrid_phot (M8_sim)  blend_gp_hybrid_hostz (M11_sim)

Per (model, fold) outputs go to ``artifacts/zenodo_3265189/preds/<model>/fold<k>.npz`` (resumable);
``--aggregate`` writes OOF / real-DES tables, metrics and the committed ``docs/zenodo_3265189_*`` files.

    .venv/bin/python scripts/train_zenodo_3265189.py --groups snn tf gp gbdt
    .venv/bin/python scripts/train_zenodo_3265189.py --timing          # 1-epoch / 1-fold calibration
    .venv/bin/python scripts/train_zenodo_3265189.py --aggregate
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decam_snia.config import RNNConfig, TransformerConfig, free_cuda  # noqa: E402
from decam_snia.data.zenodo_3265189 import SNN_DT_CH  # noqa: E402
from decam_snia.features.zenodo_gpu import (  # noqa: E402
    ChunkedLoader,
    crop_grid,
    fit_platt,
    gpu_tokenize,
    grid_augment_fast,
    logit_np,
    random_token_mask,
    snn_batch,
)
from decam_snia.models import build_rnn  # noqa: E402
from decam_snia.models.gp_resnet import make_gp_model  # noqa: E402
from decam_snia.models.supernnova_bbb import SuperNNovaBBBRNN, elbo_loss  # noqa: E402
from decam_snia.models.transformer import MaskedLightCurveTransformer, ssl_loss  # noqa: E402

DATA = ROOT / "data" / "processed" / "zenodo_3265189"
ART = ROOT / "artifacts" / "zenodo_3265189"
PRED = ART / "preds"
MODELS = ART / "models"
LOGS = ART / "logs"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ADT = torch.bfloat16 if DEV.type == "cuda" and torch.cuda.is_bf16_supported() else None
VRAM_FRACTION = 0.245      # 0.245 × 10 GB ≈ 2.45 GB hard cap (RTX 3080 shared with other processes); --vram-frac
K = 5

SPEC = {
    # key: (group, display, short)
    "z32_snn_baseline_phot": ("snn", "SuperNNova Baseline BiGRU", "M1_sim"),
    "z32_snn_mcdropout_phot": ("snn", "SuperNNova MC-Dropout BiGRU", "M2_sim"),
    "z32_snn_bbb_phot": ("snn", "SuperNNova BBB BiGRU", "M3_sim"),
    "z32_snn_baseline_hostz": ("snn", "SuperNNova Baseline BiGRU + host-z", "M1_sim_hostz"),
    "z32_tfx_scratch_xgb": ("tf", "Scratch Transformer + XGBoost", "M4_sim"),
    "z32_tfx_pretrained_linear": ("tf", "SSL Transformer + Linear", "M5_sim"),
    "z32_tfx_pretrained_xgb": ("tf", "SSL Transformer + XGBoost", "M6_sim"),
    "z32_tab_xgb": ("gbdt", "Tabular Summary + XGBoost", "M7_sim"),
    "z32_gp_resnet21_phot": ("gp", "GPResNet1D_21ch", "GPResNet21_sim"),
    "z32_gp_patch_tfm_phot": ("gp", "GPPatchTransformer", "GPPatch_sim"),
    "z32_gp_bigru_phot": ("gp", "GPBiGRUAttn", "GPBiGRU_sim"),
    "z32_gp_gbdt_phot": ("gbdt", "GP+Tabular XGB/LGBM (3-class)", "GPGBDT_sim"),
    "z32_gp_patch_tfm_hostz": ("gp", "GPPatchTransformer + host-z", "GPPatch_sim_hostz"),
    "z32_gp_gbdt_hostz": ("gbdt", "GP+Tabular GBDT + host-z", "GPGBDT_sim_hostz"),
    "z32_blend_gp_neural_3arch_phot": ("blend", "3-Arch GP-Neural blend", "M10_sim"),
    "z32_blend_gp_hybrid_phot": ("blend", "GP-Neural + GBDT hybrid", "M8_sim"),
    "z32_blend_gp_hybrid_hostz": ("blend", "GPPatch + GBDT hybrid (host-z)", "M11_sim"),
}
BLENDS = {
    "z32_blend_gp_neural_3arch_phot": [(1 / 3, "z32_gp_resnet21_phot"), (1 / 3, "z32_gp_patch_tfm_phot"),
                                       (1 / 3, "z32_gp_bigru_phot")],
    "z32_blend_gp_hybrid_phot": [(0.5, "z32_blend_gp_neural_3arch_phot"), (0.5, "z32_gp_gbdt_phot")],
    "z32_blend_gp_hybrid_hostz": [(0.5, "z32_gp_patch_tfm_hostz"), (0.5, "z32_gp_gbdt_hostz")],
}

# hyper-parameters (chosen from the --timing calibration; see docs/ZENODO_3265189_BENCHMARK.md)
HP = {
    "snn": dict(epochs=2, bs=4096, lr=4e-3, wd=1e-4, evals_per_epoch=2, patience=3, mc_oof=10, mc_real=50,
                bbb_beta=0.1, bbb_epochs=2, bbb_bs=2048, bbb_subsample=1.0, hostz_dropout=0.5),
    "ssl": dict(epochs=2, bs=512, lr=6e-4, wd=1e-2, warmup_frac=0.05, mask_ratio=0.30, jitter=5.0,
                subset_gobs=300_000),
    "ft": dict(epochs={"scratch": 1, "pretrained": 1}, bs=512, lr_bb=2e-4, lr_head=2e-3, wd=2e-2, evals_per_epoch=3, patience=3, jitter=5.0),
    "gp": dict(epochs=2, bs=1024, bs_bigru=640, lr=2e-3, wd=1e-2, aux_w=0.15, evals_per_epoch=2, patience=3,
               hostz_dropout=0.5),
    "xgb": dict(n_estimators=3000, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.7,
                min_child_weight=5.0, reg_lambda=2.0, max_bin=256, early_stopping_rounds=60),
    "lgbm": dict(n_estimators=3000, num_leaves=127, learning_rate=0.1, subsample=0.5, subsample_freq=1,
                 colsample_bytree=0.7, min_child_samples=40, reg_lambda=2.0, max_bin=127, early_stopping=60),
}


# =============================================================================================
# data
# =============================================================================================
class ZData:
    SIM_ARRAYS = ("snn_steps", "snn_lens", "hostz", "tf_tokens", "tf_dt", "tf_band", "tf_len", "tf_s0", "gp_grid",
                  "aux_targets", "tab_feats")

    def __init__(self):
        self.cat = pd.read_parquet(DATA / "catalog.parquet",
                                   columns=["uid", "sntype", "y", "class3", "subtype", "cv_fold", "es_holdout"])
        self.N = len(self.cat)
        self.y = self.cat["y"].to_numpy(np.int64)
        self.c3 = self.cat["class3"].to_numpy(np.int64)
        self.fold = self.cat["cv_fold"].to_numpy(np.int64)
        self.es = self.cat["es_holdout"].to_numpy(bool)
        self.mm = {n: np.load(DATA / f"{n}.npy", mmap_mode="r") for n in self.SIM_ARRAYS}
        self.rcat = pd.read_parquet(DATA / "real_des" / "catalog.parquet")
        self.real = {n: np.load(DATA / "real_des" / f"{n}.npy") for n in self.SIM_ARRAYS}
        self.n_real = len(self.rcat)

    def split(self, k: int):
        other = self.fold != k
        return (np.flatnonzero(other & ~self.es), np.flatnonzero(other & self.es), np.flatnonzero(self.fold == k))

    def sim(self, names, extra=None):
        d = {n: self.mm[n] for n in names}
        return d | (extra or {})

    def realset(self, names):
        return {n: self.real[n] for n in names}


def _t(a, dtype=None):
    t = torch.from_numpy(np.asarray(a))
    t = t.to(DEV, non_blocking=True)
    return t if dtype is None else t.to(dtype)


def class_weights(y: np.ndarray, C: int) -> torch.Tensor:
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    return torch.tensor(cnt.sum() / (C * np.maximum(cnt, 1)), dtype=torch.float32, device=DEV)


def auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def out_path(key: str, k: int) -> Path:
    return PRED / key / f"fold{k}.npz"


def save_fold(key: str, k: int, **arrs) -> None:
    p = out_path(key, k)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez(tmp, **{a: (np.asarray(v) if not isinstance(v, (dict, list)) else np.array(json.dumps(v)))
                     for a, v in arrs.items()})
    tmp.replace(p)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def vram_stats() -> dict:
    if DEV.type != "cuda":
        return {}
    return {"peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)}


def calibrate(lo_es, y_es, *others):
    a, b = fit_platt(lo_es, y_es)
    return (a, b), [a * np.asarray(o, np.float64) + b for o in (lo_es, *others)]


# =============================================================================================
# generic neural fit loop with ES-checkpoint selection
# =============================================================================================
def fit_neural(model, arrays, fit_idx, es_idx, y_es, step_fn, predict_fn, epochs, bs, opt, sched_fn,
               evals_per_epoch=2, patience=3, seed=0, tag="", max_steps=None):
    """``step_fn(model, batch, step, n_steps) -> loss``; ``predict_fn(model, arrays, idx) -> binary logit``.
    Keeps the state with the best ES ROC-AUC; stops after ``patience`` evaluations without improvement."""
    loader = ChunkedLoader(arrays, fit_idx, bs, shuffle=True, seed=seed, drop_last=True)
    n_steps = epochs * len(loader) if max_steps is None else min(max_steps, epochs * len(loader))
    every = max(1, len(loader) // evals_per_epoch)
    sched = sched_fn(opt, n_steps)
    best, best_state, bad, step = -1.0, None, 0, 0
    hist = {"step": [], "loss": [], "es_auc": [], "seconds": []}
    t0 = time.time()
    run, nrun = 0.0, 0
    stop = False
    for ep in range(epochs):
        model.train()
        for b in loader:
            loss = step_fn(model, b, step, n_steps)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss.detach())
            nrun += 1
            step += 1
            if step % every == 0 or step == n_steps:
                s = auc(y_es, predict_fn(model, arrays, es_idx))
                model.train()
                hist["step"].append(step)
                hist["loss"].append(run / max(nrun, 1))
                hist["es_auc"].append(s)
                hist["seconds"].append(time.time() - t0)
                log(f"  {tag} ep {ep} step {step}/{n_steps} loss {run / max(nrun, 1):.4f} ES AUC {s:.5f} "
                    f"({time.time() - t0:.0f}s)")
                run, nrun = 0.0, 0
                if s > best + 1e-5:
                    best, best_state, bad = s, copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    if bad >= patience:
                        stop = True
            if step >= n_steps or stop:
                stop = True
                break
        if stop:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["best_es_auc"] = best
    hist["train_seconds"] = time.time() - t0
    return model.eval(), hist


def cosine_sched(warmup_frac=0.02, floor=0.02):
    def make(opt, n):
        w = max(1, int(warmup_frac * n))

        def f(s):
            if s < w:
                return (s + 1) / w
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - w) / max(1, n - w))))
        return torch.optim.lr_scheduler.LambdaLR(opt, f)
    return make


def iterate(arrays, idx, bs):
    yield from ChunkedLoader(arrays, idx, bs, shuffle=False, chunk=262144)


# =============================================================================================
# SuperNNova recreation
# =============================================================================================
SNN_VARIANT = {"z32_snn_baseline_phot": ("baseline", False), "z32_snn_mcdropout_phot": ("mcdropout", False),
               "z32_snn_bbb_phot": ("bbb", False), "z32_snn_baseline_hostz": ("baseline", True)}


def snn_inputs(b, mu, sd, hostz, train, gen=None, p_drop=0.5):
    x = _t(b["snn_steps"])
    lens = _t(b["snn_lens"]).long()
    xx = snn_batch(x, lens, mu, sd, SNN_DT_CH)
    if hostz:
        hz = _t(b["hostz"]).float()
        if train and p_drop > 0:
            drop = torch.rand(len(hz), device=DEV, generator=gen) < p_drop
            hide = torch.tensor([-1.0, -1.0, 1.0], device=DEV)
            hz[:, :3] = torch.where(drop[:, None], hide.expand(len(hz), 3), hz[:, :3])
        xx = torch.cat([xx, hz[:, None, :].expand(-1, xx.shape[1], -1)], -1)
    return xx, lens


@torch.no_grad()
def snn_predict(model, arrays, idx, mu, sd, hostz, n_mc=0, bs=8192):
    """Binary logit of P(Ia) (+ MC std / entropy when ``n_mc``)."""
    model.eval()
    lo, std, ent = [], [], []
    for b in iterate(arrays, idx, bs):
        x, lens = snn_inputs(b, mu, sd, hostz, False)
        if n_mc:
            r = model.predict_mc(x, lens, n_samples=n_mc)
            p = r["mean"][:, 1]
            std.append(r["std"].cpu().numpy())
            ent.append(r["entropy"].cpu().numpy())
        else:
            if isinstance(model, SuperNNovaBBBRNN):
                model.set_stochastic(False)
            with torch.autocast(DEV.type, dtype=ADT, enabled=ADT is not None and not isinstance(model, SuperNNovaBBBRNN)):
                p = F.softmax(model(x, lens).float(), -1)[:, 1]
            if isinstance(model, SuperNNovaBBBRNN):
                model.set_stochastic(True)
        lo.append(logit_np(p.float().cpu().numpy()))
    out = {"lo": np.concatenate(lo)}
    if n_mc:
        out["std"], out["entropy"] = np.concatenate(std), np.concatenate(ent)
    return out


def run_snn(D: ZData, key: str, k: int, hp: dict, timing=False):
    variant, hostz = SNN_VARIANT[key]
    fit, es, te = D.split(k)
    names = ["snn_steps", "snn_lens"] + (["hostz"] if hostz else [])
    S = D.sim(names, {"y": D.y})
    # LogDtScaler strictly on the fold's fit rows (chunked pass over the memmap)
    mu, sd = _logdt_on(D, fit if not timing else fit[:200_000])
    cfg = RNNConfig(kl_beta=hp["bbb_beta"], kl_warmup_epochs=1)
    model = build_rnn(variant, 17 if hostz else 13, cfg).to(DEV)
    is_bbb = variant == "bbb"
    cw = class_weights(D.y[fit], 2)
    gen = torch.Generator(device=DEV).manual_seed(1000 + k)
    epochs = hp["bbb_epochs"] if is_bbb else hp["epochs"]
    bs = hp["bbb_bs"] if is_bbb else hp["bs"]
    fit_train = fit
    if is_bbb and hp.get("bbb_subsample", 1.0) < 1.0:
        # BBB's Python time-step GRU is ~10x slower than cuDNN: deterministic label-stratified subsample of the
        # fold's fit rows (scalers above still use every fit row; OOF / real predictions are on the full sets)
        rng = np.random.default_rng(2000 + k)
        fit_train = np.sort(np.concatenate([rng.choice(fit[D.y[fit] == c], int(round(hp["bbb_subsample"] *
                                            (D.y[fit] == c).sum())), replace=False) for c in (0, 1)]))
    n_batches = len(fit_train) // bs

    def step(m, b, s, n):
        x, lens = snn_inputs(b, mu, sd, hostz, True, gen, hp["hostz_dropout"])
        yb = _t(b["y"]).long()
        with torch.autocast(DEV.type, dtype=ADT, enabled=ADT is not None and not is_bbb):
            logits = m(x, lens)
        if is_bbb:
            beta = hp["bbb_beta"] * min(1.0, (s + 1) / max(1, n_batches))
            loss, _, _ = elbo_loss(logits, yb, m.kl(), n_batches, len(yb), beta, weight=cw)
            return loss
        return F.cross_entropy(logits.float(), yb, weight=cw)

    def pred(m, arrays, idx):
        return snn_predict(m, arrays, idx, mu, sd, hostz)["lo"]

    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    torch.manual_seed(42 + k)
    model, hist = fit_neural(model, S, fit_train, es, D.y[es], step, pred, epochs, bs, opt, cosine_sched(),
                             hp["evals_per_epoch"], hp["patience"], seed=k, tag=f"{key}[{k}]",
                             max_steps=200 if timing else None)
    if timing:
        return hist
    n_mc_oof = hp["mc_oof"] if variant != "baseline" else 0
    n_mc_real = hp["mc_real"] if variant != "baseline" else 0
    hist["n_fit_rows_used"] = int(len(fit_train))
    t1 = time.time()
    pbs = 8192
    r_es = snn_predict(model, S, es, mu, sd, hostz, n_mc_oof, bs=pbs)
    r_te = snn_predict(model, S, te, mu, sd, hostz, n_mc_oof, bs=pbs)
    R = D.realset(names)
    r_re = snn_predict(model, R, np.arange(D.n_real), mu, sd, hostz, n_mc_real)
    hist["predict_seconds"] = time.time() - t1
    (a, b), (c_es, c_te, c_re) = calibrate(r_es["lo"], D.y[es], r_te["lo"], r_re["lo"])
    extra = {}
    if n_mc_oof:
        extra = {"std_te": r_te["std"], "ent_te": r_te["entropy"], "std_real": r_re["std"],
                 "ent_real": r_re["entropy"]}
    save_fold(key, k, te_idx=te, es_idx=es, lo_te_raw=r_te["lo"], lo_es_raw=r_es["lo"], lo_real_raw=r_re["lo"],
              lo_te=c_te, lo_es=c_es, lo_real=c_re, platt=np.array([a, b]), hist=hist | vram_stats(),
              logdt=np.array([mu, sd]), **extra)
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "variant": variant, "hostz": hostz, "cfg": asdict(cfg),
                "logdt": (mu, sd), "platt": (a, b)}, MODELS / f"{key}_fold{k}.pt")
    return hist


def _logdt_on(D: ZData, idx: np.ndarray) -> tuple[float, float]:
    s1 = s2 = 0.0
    n = 0
    for b in iterate({"snn_steps": D.mm["snn_steps"], "snn_lens": D.mm["snn_lens"]}, idx, 262144):
        x = b["snn_steps"][:, :, SNN_DT_CH].astype(np.float64)
        m = np.arange(x.shape[1])[None] < b["snn_lens"][:, None]
        v = np.log(x[m] + 1e-5)
        s1 += v.sum()
        s2 += (v * v).sum()
        n += v.size
    mu = s1 / n
    return float(mu), float(max(math.sqrt(max(s2 / n - mu * mu, 0.0)), 1e-6))


# =============================================================================================
# Masked Transformer (+ XGBoost)
# =============================================================================================
TF_NAMES = ["tf_tokens", "tf_dt", "tf_band", "tf_len", "tf_s0"]
TCFG = TransformerConfig(max_len=80)


def tf_batch(b, gobs_mu, gobs_sd, masked_ratio=0.0, jitter=0.0, gen=None):
    tok = _t(b["tf_tokens"])
    dt = _t(b["tf_dt"]).float()
    band = _t(b["tf_band"]).long()
    ln = _t(b["tf_len"]).long()
    s0 = _t(b["tf_s0"]).float()
    L = int(ln.max())
    tok, dt, band = tok[:, :L], dt[:, :L], band[:, :L]
    masked = random_token_mask(ln, L, masked_ratio, gen) if masked_ratio > 0 else None
    shift = None
    if jitter > 0:
        shift = (torch.rand(len(ln), device=DEV, generator=gen) * 2 - 1) * jitter
    out = gpu_tokenize(tok, dt, band, ln, s0, masked, shift)
    out["gobs"] = (out.pop("gobs_raw") - gobs_mu) / gobs_sd
    if masked is None:
        out.pop("masked")
    return out


@torch.no_grad()
def gobs_moments(D: ZData, idx: np.ndarray, n_max: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(idx, min(n_max, len(idx)), replace=False))
    G = []
    for b in iterate(D.sim(TF_NAMES), sub, 16384):
        tok = _t(b["tf_tokens"])
        ln = _t(b["tf_len"]).long()
        o = gpu_tokenize(tok, _t(b["tf_dt"]).float(), _t(b["tf_band"]).long(), ln, _t(b["tf_s0"]).float())
        G.append(o["gobs_raw"])
    G = torch.cat(G).double()
    mu = G.mean(0)
    sd = G.std(0, unbiased=False)
    sd = torch.where(sd > 1e-8, sd, torch.ones_like(sd))
    return mu.float(), sd.float()


def run_ssl(D: ZData, k: int, hp: dict, timing=False):
    """30% masked SSL pretraining on fold-k fit rows (labels unused); ES = masked loss on the fold's ES rows."""
    fit, es, _ = D.split(k)
    gmu, gsd = gobs_moments(D, fit, hp["subset_gobs"], seed=k)
    torch.manual_seed(42)  # identical init for every fold
    model = MaskedLightCurveTransformer(**asdict(TCFG)).to(DEV)
    S = D.sim(TF_NAMES)
    gen = torch.Generator(device=DEV).manual_seed(500 + k)
    es_sub = np.sort(np.random.default_rng(k).choice(es, min(40000, len(es)), replace=False))

    def ssl_step(m, b, s, n):
        bt = tf_batch(b, gmu, gsd, hp["mask_ratio"], hp["jitter"], gen)
        with torch.autocast(DEV.type, dtype=ADT, enabled=ADT is not None):
            f_hat, s_hat = m.reconstruct(bt)
        return ssl_loss(f_hat, s_hat, bt["u"][..., 0], bt["u"][..., 1], bt["masked"] & bt["valid"])

    @torch.no_grad()
    def es_loss(m):
        m.eval()
        g = torch.Generator(device=DEV).manual_seed(77)
        tot, n = 0.0, 0
        for b in iterate(S, es_sub, 2048):
            bt = tf_batch(b, gmu, gsd, hp["mask_ratio"], 0.0, g)
            with torch.autocast(DEV.type, dtype=ADT, enabled=ADT is not None):
                f_hat, s_hat = m.reconstruct(bt)
            tot += float(ssl_loss(f_hat, s_hat, bt["u"][..., 0], bt["u"][..., 1], bt["masked"] & bt["valid"])) * len(f_hat)
            n += len(f_hat)
        m.train()
        return tot / n

    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    loader = ChunkedLoader(S, fit, hp["bs"], shuffle=True, seed=100 + k, drop_last=True)
    n_steps = hp["epochs"] * len(loader) if not timing else 300
    sched = cosine_sched(hp["warmup_frac"], 0.03)(opt, n_steps)
    hist = {"step": [], "train_loss": [], "es_loss": [], "seconds": []}
    best, best_state, step, t0 = float("inf"), None, 0, time.time()
    run, nrun = 0.0, 0
    every = max(1, len(loader) // 2)
    done = False
    for ep in range(hp["epochs"]):
        model.train()
        for b in loader:
            loss = ssl_step(model, b, step, n_steps)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss.detach())
            nrun += 1
            step += 1
            if step % every == 0 or step >= n_steps:
                el = es_loss(model)
                hist["step"].append(step)
                hist["train_loss"].append(run / nrun)
                hist["es_loss"].append(el)
                hist["seconds"].append(time.time() - t0)
                log(f"  ssl[{k}] ep {ep} step {step}/{n_steps} train {run / nrun:.4f} ES masked-Huber {el:.4f} "
                    f"({time.time() - t0:.0f}s)")
                run, nrun = 0.0, 0
                if el < best:
                    best, best_state = el, copy.deepcopy(model.state_dict())
            if step >= n_steps:
                done = True
                break
        if done:
            break
    model.load_state_dict(best_state)
    hist["best_es_loss"] = best
    hist["train_seconds"] = time.time() - t0
    hist["sequence_updates"] = step * hp["bs"]
    if timing:
        return hist
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "tcfg": asdict(TCFG), "gobs_mu": gmu.cpu(), "gobs_sd": gsd.cpu(),
                "hist": hist | vram_stats()}, MODELS / f"z32_ssl_fold{k}.pt")
    return hist


@torch.no_grad()
def tf_predict(model, arrays, idx, gmu, gsd, bs=4096):
    model.eval()
    lo, zs = [], []
    for b in iterate(arrays, idx, bs):
        bt = tf_batch(b, gmu, gsd)
        with torch.autocast(DEV.type, dtype=ADT, enabled=ADT is not None):
            logits, z = model.forward_classify(bt)
        lp = F.log_softmax(logits.float(), -1)
        lo.append((lp[:, 1] - lp[:, 0]).cpu().numpy())
        zs.append(z.float().cpu().numpy().astype(np.float16))
    return np.concatenate(lo), np.concatenate(zs)


def run_tf_finetune(D: ZData, variant: str, k: int, hp: dict, timing=False):
    """``variant`` ∈ {scratch, pretrained}: binary fine-tuning from the identical random init / fold-k SSL encoder."""
    key = {"scratch": "z32_tfx_scratch", "pretrained": "z32_tfx_pretrained"}[variant]
    fit, es, te = D.split(k)
    if variant == "pretrained":
        ck = torch.load(MODELS / f"z32_ssl_fold{k}.pt", map_location="cpu", weights_only=False)
        gmu, gsd = ck["gobs_mu"].to(DEV), ck["gobs_sd"].to(DEV)
        pre = {kk: v for kk, v in ck["state_dict"].items() if not kk.startswith("cls_head")}
    else:
        gmu, gsd = gobs_moments(D, fit, 300_000, seed=k)
        pre = None
    torch.manual_seed(42)
    model = MaskedLightCurveTransformer(**(asdict(TCFG) | {"num_classes": 2, "head_dropout": 0.2}))
    if pre is not None:
        model.load_state_dict(pre, strict=False)
    model.to(DEV)
    torch.manual_seed(42 + k)
    S = D.sim(TF_NAMES, {"y": D.y})
    cw = class_weights(D.y[fit], 2)
    gen = torch.Generator(device=DEV).manual_seed(900 + k)

    def step(m, b, s, n):
        bt = tf_batch(b, gmu, gsd, 0.0, hp["jitter"], gen)
        with torch.autocast(DEV.type, dtype=ADT, enabled=ADT is not None):
            logits, _ = m.forward_classify(bt)
        return F.cross_entropy(logits.float(), _t(b["y"]).long(), weight=cw)

    def pred(m, arrays, idx):
        return tf_predict(m, arrays, idx, gmu, gsd)[0]

    opt = torch.optim.AdamW([{"params": model.backbone_parameters(), "lr": hp["lr_bb"]},
                             {"params": model.head_parameters(), "lr": hp["lr_head"]}], weight_decay=hp["wd"])
    model, hist = fit_neural(model, S, fit, es, D.y[es], step, pred, hp["epochs"][variant], hp["bs"], opt,
                             cosine_sched(0.02, 0.02), hp["evals_per_epoch"], hp["patience"], seed=k,
                             tag=f"{key}[{k}]", max_steps=200 if timing else None)
    if timing:
        return hist
    lo_es, z_es = tf_predict(model, S, es, gmu, gsd)
    lo_te, z_te = tf_predict(model, S, te, gmu, gsd)
    lo_re, z_re = tf_predict(model, D.realset(TF_NAMES), np.arange(D.n_real), gmu, gsd)
    (a, b), (c_es, c_te, c_re) = calibrate(lo_es, D.y[es], lo_te, lo_re)
    save_fold(key, k, te_idx=te, es_idx=es, lo_te_raw=lo_te, lo_es_raw=lo_es, lo_real_raw=lo_re, lo_te=c_te,
              lo_es=c_es, lo_real=c_re, platt=np.array([a, b]), z_te=z_te, z_es=z_es, z_real=z_re,
              hist=hist | vram_stats())
    torch.save({"state_dict": model.state_dict(), "tcfg": asdict(TCFG), "gobs_mu": gmu.cpu(), "gobs_sd": gsd.cpu(),
                "platt": (a, b)}, MODELS / f"{key}_fold{k}.pt")
    return hist


# =============================================================================================
# GP-grid neural family
# =============================================================================================
GP_ARCH = {"z32_gp_resnet21_phot": ("resnet21", False), "z32_gp_patch_tfm_phot": ("patch", False),
           "z32_gp_bigru_phot": ("bigru", False), "z32_gp_patch_tfm_hostz": ("patch", True)}


def gp_ctx(hz: torch.Tensor, train: bool, gen=None, p_drop=0.5) -> torch.Tensor:
    """3-d late-fusion context ``(hostgal_specz, missing, 10·mwebv)`` with optional train-time z dropout."""
    c = hz[:, [0, 2, 3]].float().clone()
    if train and p_drop > 0:
        drop = torch.rand(len(c), device=DEV, generator=gen) < p_drop
        c[:, 0] = torch.where(drop, torch.full_like(c[:, 0], -1.0), c[:, 0])
        c[:, 1] = torch.where(drop, torch.ones_like(c[:, 1]), c[:, 1])
    return c


@torch.no_grad()
def gp_predict(model, arrays, idx, hostz, shifts=(-1, 0, 1), bs=4096):
    """TTA (log-space mean over phase-shift crops) → ``(binary logit, p3)``."""
    model.eval()
    lo, p3 = [], []
    for b in iterate(arrays, idx, bs):
        x = _t(b["gp_grid"]).float()
        ctx = gp_ctx(_t(b["hostz"]), False) if hostz else None
        with torch.autocast(DEV.type, dtype=ADT, enabled=ADT is not None):
            lp = torch.stack([F.log_softmax(model(crop_grid(x, o), ctx).float(), -1) for o in shifts]).mean(0)
        p = F.softmax(lp, -1)
        lp = torch.log(p.clamp_min(1e-12))
        lo.append((lp[:, 0] - torch.logsumexp(lp[:, 1:], -1)).cpu().numpy())
        p3.append(p.cpu().numpy().astype(np.float32))
    return np.concatenate(lo), np.concatenate(p3)


def run_gp(D: ZData, key: str, k: int, hp: dict, timing=False):
    arch, hostz = GP_ARCH[key]
    fit, es, te = D.split(k)
    names = ["gp_grid", "aux_targets"] + (["hostz"] if hostz else [])
    S = D.sim(names, {"c3": D.c3})
    # aux-target moments on fit rows only
    A = np.asarray(D.mm["aux_targets"][np.sort(np.random.default_rng(k).choice(fit, min(400_000, len(fit)), replace=False))],
                   np.float64)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            amu = np.nan_to_num(np.nanmean(A, 0), nan=0.0)
            asd = np.nan_to_num(np.nanstd(A, 0), nan=1.0) + 1e-6     # SIM_AV = -9 in every shard → never valid
    amu_t, asd_t = torch.tensor(amu, device=DEV, dtype=torch.float32), torch.tensor(asd, device=DEV, dtype=torch.float32)
    torch.manual_seed(42 + k)
    model = make_gp_model(arch, num_classes=3, ctx_dim=3 if hostz else 0, aux_dim=8).to(DEV)
    cw = class_weights(D.c3[fit], 3)
    gen = torch.Generator(device=DEV).manual_seed(300 + k)

    def step(m, b, s, n):
        x = grid_augment_fast(_t(b["gp_grid"]).float(), gen)
        ctx = gp_ctx(_t(b["hostz"]), True, gen, hp["hostz_dropout"]) if hostz else None
        yb = _t(b["c3"]).long()
        at = _t(b["aux_targets"]).float()
        mask = torch.isfinite(at)
        at = torch.where(mask, (at - amu_t) / asd_t, torch.zeros_like(at))
        with torch.autocast(DEV.type, dtype=ADT, enabled=ADT is not None):
            logits, pa = m(x, ctx, return_aux=True)
        ce = F.cross_entropy(logits.float(), yb, weight=cw)
        mf = mask.float()
        la = (F.smooth_l1_loss(pa.float(), at, reduction="none") * mf).sum() / mf.sum().clamp_min(1.0)
        return ce + hp["aux_w"] * la

    def pred(m, arrays, idx):
        return gp_predict(m, arrays, idx, hostz, shifts=(0,))[0]

    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    bs = hp["bs_bigru"] if arch == "bigru" else hp["bs"]
    model, hist = fit_neural(model, S, fit, es, D.y[es], step, pred, hp["epochs"], bs, opt, cosine_sched(),
                             hp["evals_per_epoch"], hp["patience"], seed=k, tag=f"{key}[{k}]",
                             max_steps=200 if timing else None)
    if timing:
        return hist
    lo_es, p_es = gp_predict(model, S, es, hostz)
    lo_te, p_te = gp_predict(model, S, te, hostz)
    lo_re, p_re = gp_predict(model, D.realset(names), np.arange(D.n_real), hostz)
    (a, b), (c_es, c_te, c_re) = calibrate(lo_es, D.y[es], lo_te, lo_re)
    save_fold(key, k, te_idx=te, es_idx=es, lo_te_raw=lo_te, lo_es_raw=lo_es, lo_real_raw=lo_re, lo_te=c_te,
              lo_es=c_es, lo_real=c_re, platt=np.array([a, b]), p3_te=p_te, p3_es=p_es, p3_real=p_re,
              hist=hist | vram_stats(), aux_mu=amu, aux_sd=asd)
    torch.save({"state_dict": model.state_dict(), "arch": arch, "hostz": hostz, "platt": (a, b), "aux_mu": amu,
                "aux_sd": asd}, MODELS / f"{key}_fold{k}.pt")
    return hist


# =============================================================================================
# GBDTs (tabular / GP summaries; XGBoost on GPU, LightGBM on CPU)
# =============================================================================================
def _xgb(n_class: int, seed: int, hp: dict):
    from xgboost import XGBClassifier
    p = dict(hp)
    es_rounds = p.pop("early_stopping_rounds")
    obj = dict(objective="multi:softprob", num_class=n_class, eval_metric="mlogloss") if n_class > 2 else \
        dict(objective="binary:logistic", eval_metric="logloss")
    return XGBClassifier(**p, **obj, tree_method="hist", device="cuda" if DEV.type == "cuda" else "cpu",
                         early_stopping_rounds=es_rounds, random_state=seed, verbosity=0)


def _bin_logit(P: np.ndarray) -> np.ndarray:
    P = np.clip(np.asarray(P, np.float64), 1e-9, 1.0)
    if P.ndim == 1:
        return logit_np(P)
    if P.shape[1] == 2:
        return logit_np(P[:, 1])
    return np.log(P[:, 0]) - np.log(np.clip(P[:, 1:].sum(1), 1e-9, None))


def _balanced_w(y):
    cnt = np.bincount(y).astype(np.float64)
    return (cnt.sum() / (len(cnt) * cnt))[y].astype(np.float32)


def load_tab(D: ZData, cols=None):
    X = np.asarray(D.mm["tab_feats"], np.float32) if cols is None else np.asarray(D.mm["tab_feats"][:, cols], np.float32)
    Xr = D.real["tab_feats"].astype(np.float32) if cols is None else D.real["tab_feats"][:, cols].astype(np.float32)
    return X, Xr


def hostz_cols(hz: np.ndarray, drop: np.ndarray | None = None) -> np.ndarray:
    z = np.where(hz[:, 2] > 0.5, np.nan, hz[:, 0]).astype(np.float32)
    if drop is not None:
        z = np.where(drop, np.nan, z)
    mw = np.where(hz[:, 3] >= 0, hz[:, 3], np.nan).astype(np.float32)
    return np.stack([z, mw], 1)


def run_gbdt(D: ZData, key: str, k: int, X: np.ndarray, Xr: np.ndarray, timing=False):
    """``z32_tab_xgb`` (binary XGB on 28 tabular cols) or ``z32_gp_gbdt_*`` (3-class XGB + LightGBM blend)."""
    fit, es, te = D.split(k)
    t0 = time.time()
    if timing:
        fit = np.sort(np.random.default_rng(0).choice(fit, 200_000, replace=False))
    hostz = key.endswith("hostz")
    if hostz:
        hz, hzr = np.asarray(D.mm["hostz"]), D.real["hostz"]
        drop = np.random.default_rng(700 + k).random(D.N) < 0.5
        Hfit = hostz_cols(hz[fit], drop[fit])
        Xf, Xe, Xt, Xre = (np.concatenate([X[fit], Hfit], 1), np.concatenate([X[es], hostz_cols(hz[es])], 1),
                           np.concatenate([X[te], hostz_cols(hz[te])], 1), np.concatenate([Xr, hostz_cols(hzr)], 1))
    else:
        Xf, Xe, Xt, Xre = X[fit], X[es], X[te], Xr
    out, hist = {}, {}
    if key == "z32_tab_xgb":
        yf, ye = D.y[fit], D.y[es]
        m = _xgb(2, 42 + k, HP["xgb"] | {"max_depth": 6})
        m.fit(Xf, yf, sample_weight=_balanced_w(yf), eval_set=[(Xe, ye)], sample_weight_eval_set=[_balanced_w(ye)],
              verbose=False)
        hist["xgb_best_iter"] = int(m.best_iteration) + 1
        lo = {n: _bin_logit(m.predict_proba(A)) for n, A in (("es", Xe), ("te", Xt), ("re", Xre))}
        models = {"xgb": m}
    else:
        import lightgbm as lgb
        yf, ye = D.c3[fit], D.c3[es]
        mx = _xgb(3, 42 + k, HP["xgb"])
        mx.fit(Xf, yf, sample_weight=_balanced_w(yf), eval_set=[(Xe, ye)], sample_weight_eval_set=[_balanced_w(ye)],
               verbose=False)
        hist["xgb_best_iter"] = int(mx.best_iteration) + 1
        hist["xgb_seconds"] = time.time() - t0
        p = dict(HP["lgbm"])
        es_r = p.pop("early_stopping")
        ml = lgb.LGBMClassifier(**p, objective="multiclass", num_class=3, random_state=42 + k, n_jobs=12, verbose=-1)
        ml.fit(Xf, yf, sample_weight=_balanced_w(yf), eval_set=[(Xe, ye)], eval_sample_weight=[_balanced_w(ye)],
               callbacks=[lgb.early_stopping(es_r, verbose=False)])
        hist["lgbm_best_iter"] = int(ml.best_iteration_ or p["n_estimators"])
        P = {}
        for n, A in (("es", Xe), ("te", Xt), ("re", Xre)):
            P[n] = (mx.predict_proba(A), ml.predict_proba(A))
            out[f"p3_{n}"] = (0.5 * (P[n][0] + P[n][1])).astype(np.float32)
        lo = {n: 0.5 * (_bin_logit(P[n][0]) + _bin_logit(P[n][1])) for n in P}
        for n in P:
            out[f"lo_{n}_xgb"], out[f"lo_{n}_lgbm"] = _bin_logit(P[n][0]), _bin_logit(P[n][1])
        models = {"xgb": mx, "lgbm": ml}
    hist["train_seconds"] = time.time() - t0
    log(f"  {key}[{k}] ES AUC {auc(D.y[es], lo['es']):.5f} ({hist['train_seconds']:.0f}s) {hist}")
    if timing:
        return hist
    (a, b), (c_es, c_te, c_re) = calibrate(lo["es"], D.y[es], lo["te"], lo["re"])
    ren = {kk.replace("_re", "_real") if kk.startswith(("p3_re", "lo_re")) else kk: v for kk, v in out.items()}
    save_fold(key, k, te_idx=te, es_idx=es, lo_te_raw=lo["te"], lo_es_raw=lo["es"], lo_real_raw=lo["re"],
              lo_te=c_te, lo_es=c_es, lo_real=c_re, platt=np.array([a, b]), hist=hist, **ren)
    MODELS.mkdir(parents=True, exist_ok=True)
    for n, m in models.items():
        if n == "xgb":
            m.save_model(MODELS / f"{key}_fold{k}_xgb.json")
        else:
            m.booster_.save_model(str(MODELS / f"{key}_fold{k}_lgbm.txt"))
    return hist


def run_tf_xgb(D: ZData, variant: str, k: int, Z: np.ndarray, Zr_folds: np.ndarray, G: np.ndarray, Gr: np.ndarray):
    """Stage 2 of M4 / M6: XGB_k on ``[z_OOF | g_obs]`` (same folds). Real DES is scored **paired**: XGB_k on the
    latent of fine-tuned model k — exactly how the OOF rows of fold k are scored. (Each fold has its own SSL encoder,
    so fold latents are not aligned and a fold-mean ``z̄`` would mix incompatible bases; it is kept only as the
    ``lo_real_foldmean_raw`` diagnostic.)"""
    key = {"scratch": "z32_tfx_scratch_xgb", "pretrained": "z32_tfx_pretrained_xgb"}[variant]
    fit, es, te = D.split(k)
    t0 = time.time()
    XZ = lambda idx: np.concatenate([Z[idx].astype(np.float32), G[idx]], 1)  # noqa: E731
    Xre = np.concatenate([Zr_folds[k].astype(np.float32), Gr], 1)
    Xre_mean = np.concatenate([Zr_folds.mean(0).astype(np.float32), Gr], 1)
    yf, ye = D.y[fit], D.y[es]
    m = _xgb(2, 42 + k, HP["xgb"] | {"max_depth": 6})
    Xe = XZ(es)
    m.fit(XZ(fit), yf, sample_weight=_balanced_w(yf), eval_set=[(Xe, ye)], sample_weight_eval_set=[_balanced_w(ye)],
          verbose=False)
    lo = {n: _bin_logit(m.predict_proba(A)) for n, A in (("es", Xe), ("te", XZ(te)), ("re", Xre), ("rm", Xre_mean))}
    hist = {"xgb_best_iter": int(m.best_iteration) + 1, "train_seconds": time.time() - t0, "real_scoring": "paired"}
    (a, b), (c_es, c_te, c_re) = calibrate(lo["es"], ye, lo["te"], lo["re"])
    save_fold(key, k, te_idx=te, es_idx=es, lo_te_raw=lo["te"], lo_es_raw=lo["es"], lo_real_raw=lo["re"],
              lo_te=c_te, lo_es=c_es, lo_real=c_re, platt=np.array([a, b]), hist=hist,
              lo_real_foldmean_raw=lo["rm"])
    m.save_model(MODELS / f"{key}_fold{k}_xgb.json")
    log(f"  {key}[{k}] ES AUC {auc(ye, lo['es']):.5f} ({hist['train_seconds']:.0f}s)")
    return hist


def collect_latents(D: ZData, variant: str):
    """``Z_OOF [N, 64]`` (row i holds the latent of the fold model that never saw it) and per-fold real latents
    ``[K, n_real, 64]``."""
    key = {"scratch": "z32_tfx_scratch", "pretrained": "z32_tfx_pretrained"}[variant]
    Z = np.zeros((D.N, TCFG.d_latent), np.float16)
    zr = []
    for k in range(K):
        f = np.load(out_path(key, k))
        Z[f["te_idx"]] = f["z_te"]
        zr.append(f["z_real"].astype(np.float32))
    return Z, np.stack(zr)


# =============================================================================================
# driver
# =============================================================================================
def done(key, k):
    return out_path(key, k).exists()


KEYS: set[str] = set()   # optional --keys filter


def claim(key, k) -> bool:
    """True if (key, fold) is not done, passes ``--keys`` and no other process holds its lock (lock created)."""
    if (KEYS and key not in KEYS) or done(key, k):
        return False
    lock = out_path(key, k).with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:                                   # steal a stale lock whose owner process is gone
            os.kill(int(lock.read_text().strip() or 0), 0)
            return False
        except (ProcessLookupError, ValueError):
            lock.unlink(missing_ok=True)
            return claim(key, k)
        except PermissionError:
            return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def release(key, k) -> None:
    out_path(key, k).with_suffix(".lock").unlink(missing_ok=True)


def train_groups(D: ZData, groups, folds):
    if DEV.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    times = {}
    LOGS.mkdir(parents=True, exist_ok=True)

    def timed(name, fn):
        t0 = time.time()
        if DEV.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        r = fn()
        times[name] = round(time.time() - t0, 1)
        free_cuda()
        log(f"done {name} in {times[name]:.0f}s {vram_stats()}")
        return r

    if "snn" in groups:
        for key in SNN_VARIANT:
            for k in folds:
                if claim(key, k):
                    try:
                        timed(f"{key}[{k}]", lambda: run_snn(D, key, k, HP["snn"]))
                    finally:
                        release(key, k)
    if "tf" in groups:
        for variant in ("pretrained", "scratch"):
            key = {"scratch": "z32_tfx_scratch", "pretrained": "z32_tfx_pretrained"}[variant]
            for k in folds:
                if variant == "pretrained" and not (MODELS / f"z32_ssl_fold{k}.pt").exists():
                    timed(f"ssl[{k}]", lambda: run_ssl(D, k, HP["ssl"]))
                if not done(key, k):
                    timed(f"{key}[{k}]", lambda: run_tf_finetune(D, variant, k, HP["ft"]))
        G, Gr = load_tab(D, list(range(12)))
        for variant in ("scratch", "pretrained"):
            if all(done({"scratch": "z32_tfx_scratch", "pretrained": "z32_tfx_pretrained"}[variant], k) for k in range(K)):
                Z, Zr = collect_latents(D, variant)
                xkey = {"scratch": "z32_tfx_scratch_xgb", "pretrained": "z32_tfx_pretrained_xgb"}[variant]
                for k in folds:
                    if not done(xkey, k):
                        timed(f"{xkey}[{k}]", lambda: run_tf_xgb(D, variant, k, Z, Zr, G, Gr))
                del Z
    if "gp" in groups:
        for key in GP_ARCH:
            for k in folds:
                if claim(key, k):
                    try:
                        timed(f"{key}[{k}]", lambda: run_gp(D, key, k, HP["gp"]))
                    finally:
                        release(key, k)
    if "gbdt" in groups:
        X, Xr = load_tab(D)
        for key in ("z32_gp_gbdt_phot", "z32_gp_gbdt_hostz"):
            for k in folds:
                if not done(key, k):
                    timed(f"{key}[{k}]", lambda: run_gbdt(D, key, k, X, Xr))
        X28, Xr28 = X[:, :28], Xr[:, :28]
        for k in folds:
            if not done("z32_tab_xgb", k):
                timed(f"z32_tab_xgb[{k}]", lambda: run_gbdt(D, "z32_tab_xgb", k, X28, Xr28))
        del X
    tf = LOGS / f"train_times_{'_'.join(groups)}.json"     # one file per parallel chain
    old = json.loads(tf.read_text()) if tf.exists() else {}
    tf.write_text(json.dumps(old | times, indent=2))


def timing_run(D: ZData):
    """200-step (≈ 0.2–0.4M sequence) single-fold calibration of every trainable family."""
    if DEV.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    res = {}
    fit, _, _ = D.split(0)
    for name, fn, bs in (
        ("snn_baseline", lambda: run_snn(D, "z32_snn_baseline_phot", 0, HP["snn"], timing=True), HP["snn"]["bs"]),
        ("snn_bbb", lambda: run_snn(D, "z32_snn_bbb_phot", 0, HP["snn"], timing=True), HP["snn"]["bs"]),
        ("ssl", lambda: run_ssl(D, 0, HP["ssl"], timing=True), HP["ssl"]["bs"]),
        ("gp_resnet21", lambda: run_gp(D, "z32_gp_resnet21_phot", 0, HP["gp"], timing=True), HP["gp"]["bs"]),
        ("gp_patch", lambda: run_gp(D, "z32_gp_patch_tfm_phot", 0, HP["gp"], timing=True), HP["gp"]["bs"]),
        ("gp_bigru", lambda: run_gp(D, "z32_gp_bigru_phot", 0, HP["gp"], timing=True), HP["gp"]["bs"]),
    ):
        torch.cuda.reset_peak_memory_stats() if DEV.type == "cuda" else None
        t0 = time.time()
        h = fn()
        el = time.time() - t0
        steps = h["step"][-1] if h.get("step") else 0
        tr = h.get("seconds", [el])[-1] if h.get("seconds") else el
        res[name] = {"steps": steps, "seconds": round(el, 1), "train_loop_seconds": round(tr, 1),
                     "s_per_epoch_est": round(tr / max(steps, 1) * len(fit) / bs, 1)} | vram_stats()
        log(f"TIMING {name}: {res[name]}")
        free_cuda()
    X, Xr = load_tab(D)
    t0 = time.time()
    run_gbdt(D, "z32_gp_gbdt_phot", 0, X, Xr, timing=True)
    res["gbdt_200k"] = {"seconds": round(time.time() - t0, 1)}
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "timing.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", default=[], choices=["snn", "tf", "gp", "gbdt"])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(K)))
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--keys", nargs="+", default=[], help="restrict training to these model keys")
    ap.add_argument("--vram-frac", type=float, default=VRAM_FRACTION,
                    help="per-process torch VRAM cap as a fraction of the 10 GB card (two parallel chains: 0.19 + 0.22)")
    args = ap.parse_args()
    globals()["VRAM_FRACTION"] = min(args.vram_frac, 0.245)
    KEYS.update(args.keys)
    D = ZData()
    log(f"Zenodo 3265189: N = {D.N:,} sims, {D.n_real} real DES rows; device {DEV}")
    if args.timing:
        timing_run(D)
    if args.groups:
        train_groups(D, args.groups, args.folds)
    if args.aggregate:
        from zenodo_3265189_aggregate import aggregate  # noqa: E402  (scripts/ on sys.path)
        aggregate(D)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
