#!/usr/bin/env python
"""§5 frozen-model probe: score SNANA sims with the saved Zenodo-3265189 5-fold checkpoints (no training).

Models (loaded read-only from ``artifacts/zenodo_3265189``) and inference exactly as the published real-DES numbers
(``scripts/train_zenodo_3265189.py`` + ``artifacts/des_gap_investigation/{gaplib,expA_gp_inference,expB_seq_inference}.py``):

* ``GPResNet21_sim`` – ``z32_gp_resnet21_phot``: ``gp_predict`` (TTA shifts −1/0/+1), per-fold Platt, mean of the
  5 calibrated logits.
* ``M10_sim`` – equal logit mean of the calibrated fold-mean GPResNet21 / GPPatch / GPBiGRU (phot) scores (the
  published re-Platt is monotone; ROC-AUC unaffected).
* ``M6_sim`` – SSL Transformer (``z32_tfx_pretrained``) embeddings + 12 ``g_obs`` -> per-fold XGBoost
  (``z32_tfx_pretrained_xgb``), per-fold Platt from ``preds/…/fold{k}.npz``, mean of calibrated logits.

Variants: ``full`` (whole light curve – the published numbers) and ``win_-30_+100`` (epochs within [−30, +100] d of
the header PEAKMJD; GP grid re-fit on the window, tokens re-cropped; < 4 epochs -> full LC), as in the gap doc §1.

Step 1 reproduces the published real Track A numbers (N = 508); if any differs by > ``--tol`` the script stops
before scoring sims. Step 2 scores ``split_sim == test_speclike & speclike_accept == 1`` of ``--sim-dir``.
Writes ``docs/snana_frozen_probe.json`` (rendered by ``validate_snana_sims.py`` §5).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from decam_snia.features.physics_features import (  # noqa: E402
    GP_WINDOW, GRID_CHANNELS, GRID_PHASES, GRID_UNKNOWN_SD, LAMBDA_EFF, _rms, gp_fit)
from decam_snia.features.physics_features import gp_predict as gp_eval  # noqa: E402

#: published real Track A ROC-AUC (gap doc §1: All-Spec / Ia-vs-CC), N = 508
PUBLISHED = {"full": {"GPResNet21_sim": (0.9852, 0.9805), "M10_sim": (0.9828, 0.9772), "M6_sim": (0.6330, 0.5993)},
             "win_-30_+100": {"GPResNet21_sim": (0.9872, 0.9832), "M10_sim": (0.9882, 0.9846),
                              "M6_sim": (0.9698, 0.9638)}}
WINDOWS = {"full": None, "win_-30_+100": (-30.0, 100.0)}
SN_GROUPS_REAL = ("SNIa", "SNIa-pec", "CC_II", "CC_Ibc")


def load_T():
    spec = importlib.util.spec_from_file_location("train_zenodo_3265189", ROOT / "scripts" / "train_zenodo_3265189.py")
    T = importlib.util.module_from_spec(spec)
    sys.modules["train_zenodo_3265189"] = T
    spec.loader.exec_module(T)
    return T


# ------------------------------------------------------------------------------------------ GP grid (gaplib copy)
def gp_grid_win(mjd, band, flux, fluxerr, lo=None, hi=None):
    """``physics_features.gp_grid`` restricted to ``lo <= mjd <= hi`` (verbatim from des_gap_investigation/gaplib)."""
    G = np.zeros((len(GRID_CHANNELS), len(GRID_PHASES)), np.float32)
    G[4:8] = GRID_UNKNOWN_SD
    mjd, band = np.asarray(mjd, np.float64), np.asarray(band, np.int64)
    flux, err = np.asarray(flux, np.float64), np.asarray(fluxerr, np.float64)
    keep = np.ones(len(mjd), bool)
    if lo is not None and np.isfinite(lo):
        keep &= mjd >= lo
    if hi is not None and np.isfinite(hi):
        keep &= mjd <= hi
    if keep.sum() < 4:
        keep[:] = True
    mjd, band, flux, err = mjd[keep], band[keep], flux[keep], err[keep]
    if len(mjd) == 0:
        return G
    order = np.argsort(mjd, kind="mergesort")
    mjd, band, flux, err = mjd[order], band[order], flux[order], err[order]
    snr = flux / err
    ipk = int(np.argmax(np.where(snr > 3, flux, -np.inf))) if (snr > 3).any() else int(np.argmax(snr))
    t_obs_peak = mjd[ipk]
    s = max(float(flux[ipk]), 3.0 * float(np.median(err)), 1e-2)
    G[8] = np.log10(s) - 2.0
    win = (mjd >= t_obs_peak + GP_WINDOW[0]) & (mjd <= t_obs_peak + GP_WINDOW[1])
    tw, bw, yw, ew = mjd[win], band[win], flux[win] / s, err[win] / s
    st = gp_fit(tw - t_obs_peak, LAMBDA_EFF[bw], yw, ew) if len(tw) >= 5 else None
    t0 = t_obs_peak
    if st is not None:
        lo_c, hi_c = tw.min() - t_obs_peak, tw.max() - t_obs_peak
        cg = np.arange(max(lo_c, -100.0), min(hi_c, 150.0) + 1.0, 1.0)
        if len(cg) < 2:
            cg = np.array([0.0, 1.0])
        tot = sum(gp_eval(st, cg, np.full(len(cg), LAMBDA_EFF[b])) for b in range(4))
        t0 = t_obs_peak + float(cg[int(np.argmax(tot))])
        gt = GRID_PHASES + (t0 - t_obs_peak)
        for b in range(4):
            mu, sd = gp_eval(st, gt, np.full(len(gt), LAMBDA_EFF[b]), return_std=True)
            G[b] = np.clip(mu, -2.0, 5.0)
            G[4 + b] = np.clip(sd, 0.0, GRID_UNKNOWN_SD)
    dt = mjd - t0
    oow = (dt < -30) | (dt > 100)
    if oow.sum() >= 3:
        G[9] = np.clip(_rms(flux[oow] / s), 0, 5)
    return G


def _feat_job(items):
    os.environ["OMP_NUM_THREADS"] = "1"
    from decam_snia.data.zenodo_3265189 import LCArrays, tf_tokens
    from decam_snia.features.tabular_features import tabular_features
    out = []
    for mjd, band, flux, err, det, clean, pk, win in items:
        k = np.ones(len(mjd), bool)
        lo = hi = None
        if win is not None and np.isfinite(pk):
            lo, hi = pk + win[0], pk + win[1]
            k = (mjd >= lo) & (mjd <= hi)
            if k.sum() < 4:
                k[:] = True
        a = LCArrays(mjd[k], band[k], flux[k], err[k], det[k], clean[k])
        with np.errstate(all="ignore"):
            G = gp_grid_win(mjd, band, flux, err, lo, hi)
            tk, dt, bd, n, s0, _ = tf_tokens(a)
            gob = tabular_features(a)[:12]
        out.append((G, tk, dt, bd, n, s0, gob))
    return out


def featurize(lcs, pks, win, n_jobs=8):
    items = [(np.asarray(l.mjd, np.float64), np.asarray(l.band, np.int64), np.asarray(l.flux, np.float64),
              np.asarray(l.fluxerr, np.float64), np.asarray(l.detect, bool), np.asarray(l.clean, np.float32), p, win)
             for l, p in zip(lcs, pks)]
    chunks = [items[i:i + 32] for i in range(0, len(items), 32)]
    with ProcessPoolExecutor(n_jobs) as ex:
        res = [r for c in ex.map(_feat_job, chunks) for r in c]
    return {"gp_grid": np.stack([r[0] for r in res]).astype(np.float16),
            "tf_tokens": np.stack([r[1] for r in res]).astype(np.float16),
            "tf_dt": np.stack([r[2] for r in res]).astype(np.float32),
            "tf_band": np.stack([r[3] for r in res]).astype(np.uint8),
            "tf_len": np.array([r[4] for r in res], np.uint8), "tf_s0": np.array([r[5] for r in res], np.float32),
            "gobs": np.stack([r[6] for r in res]).astype(np.float32)}


# ------------------------------------------------------------------------------------------ models
def gp_fold(T, key, A):
    import torch
    from decam_snia.models.gp_resnet import make_gp_model
    los = []
    for k in range(5):
        ck = torch.load(T.MODELS / f"{key}_fold{k}.pt", map_location="cpu", weights_only=False)
        m = make_gp_model(ck["arch"], num_classes=3, ctx_dim=3 if ck["hostz"] else 0, aux_dim=8)
        m.load_state_dict(ck["state_dict"])
        m.to(T.DEV).eval()
        raw, _ = T.gp_predict(m, {"gp_grid": A["gp_grid"]}, np.arange(len(A["gp_grid"])), ck["hostz"])
        a, b = ck["platt"]
        los.append(a * raw + b)
    return np.mean(los, 0)


def m6(T, A):
    import torch
    from xgboost import XGBClassifier

    from decam_snia.models.transformer import MaskedLightCurveTransformer
    idx = np.arange(len(A["tf_len"]))
    los = []
    for k in range(5):
        ck = torch.load(T.MODELS / f"z32_tfx_pretrained_fold{k}.pt", map_location="cpu", weights_only=False)
        m = MaskedLightCurveTransformer(**(ck["tcfg"] | {"num_classes": 2, "head_dropout": 0.2}))
        m.load_state_dict(ck["state_dict"])
        m.to(T.DEV).eval()
        _, z = T.tf_predict(m, A, idx, ck["gobs_mu"].to(T.DEV), ck["gobs_sd"].to(T.DEV))
        xm = XGBClassifier()
        xm.load_model(str(T.MODELS / f"z32_tfx_pretrained_xgb_fold{k}_xgb.json"))
        lx = T._bin_logit(xm.predict_proba(np.concatenate([z.astype(np.float16).astype(np.float32), A["gobs"]], 1)))
        pl = np.load(T.PRED / "z32_tfx_pretrained_xgb" / f"fold{k}.npz")["platt"]
        los.append(pl[0] * lx + pl[1])
    return np.mean(los, 0)


def score_all(T, A) -> dict:
    r = gp_fold(T, "z32_gp_resnet21_phot", A)
    p = gp_fold(T, "z32_gp_patch_tfm_phot", A)
    b = gp_fold(T, "z32_gp_bigru_phot", A)
    return {"GPResNet21_sim": r, "M10_sim": (r + p + b) / 3.0, "M6_sim": m6(T, A)}


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.asarray(y), np.asarray(s, float)))


def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


def class_dist(lo, groups) -> dict:
    out = {}
    p = sig(lo)
    for g in pd.unique(groups):
        m = groups == g
        q = np.percentile(p[m], [10, 50, 90])
        out[str(g)] = {"n": int(m.sum()), "p_ia_p10": round(float(q[0]), 4), "p_ia_median": round(float(q[1]), 4),
                       "p_ia_p90": round(float(q[2]), 4), "frac_p_ia_ge_0.5": round(float((p[m] >= 0.5).mean()), 4)}
    return out


# ------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim-dir", type=Path, required=True)
    ap.add_argument("--label", default="DECam v1")
    ap.add_argument("--tol", type=float, default=0.0015, help="max |AUC - published| for the reproduction gate")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "snana_frozen_probe.json")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    t0 = time.time()
    T = load_T()
    if T.DEV.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.2)
    from decam_snia.data.snana_loader import TokenStore
    from decam_snia.data.store import LightCurveStore

    # ---------------- step 1: real Track A reproduction
    rc = pd.read_parquet(args.sim_dir / "real_des" / "catalog.parquet")
    cat = pd.read_parquet(ROOT / "data" / "processed" / "catalog.parquet", columns=["snid", "peak_mjd"])
    rc = rc.merge(cat, on="snid", how="left")
    rc = rc[rc["is_track_a"]].reset_index(drop=True)
    store = LightCurveStore.from_path(ROOT / "data" / "processed" / "sequences_cache.pt")
    lcs = [store.get(int(s)) for s in rc["snid"]]
    y = rc["y"].to_numpy()
    sn = rc["spec_subtype_group"].isin(SN_GROUPS_REAL).to_numpy()
    stored = pd.read_parquet(ROOT / "docs" / "zenodo_3265189_real_des_spec_preds.parquet").set_index("snid").loc[rc["snid"]]
    real = {}
    ok_all = True
    real_scores = {}
    for vname, win in WINDOWS.items():
        A = featurize(lcs, rc["peak_mjd"].to_numpy(np.float64), win, args.workers)
        S = score_all(T, A)
        real_scores[vname] = S
        real[vname] = {}
        for mname, lo in S.items():
            a_all, a_cc = auc(y, lo), auc(y[sn], lo[sn])
            pub = PUBLISHED[vname][mname]
            ok = abs(a_all - pub[0]) <= args.tol and abs(a_cc - pub[1]) <= args.tol
            ok_all &= ok
            real[vname][mname] = {"all_spec": round(a_all, 4), "ia_vs_cc": round(a_cc, 4), "published": list(pub),
                                  "reproduced": bool(ok),
                                  "per_class": class_dist(lo, rc["spec_subtype_group"].to_numpy())}
            if vname == "full":
                col = {"GPResNet21_sim": "z32_gp_resnet21_phot", "M6_sim": "z32_tfx_pretrained_xgb"}.get(mname)
                if col:
                    real[vname][mname]["max_abs_diff_p_vs_stored_preds"] = float(np.abs(sig(lo) - stored[col].to_numpy()).max())
            print(vname, mname, real[vname][mname]["all_spec"], real[vname][mname]["ia_vs_cc"], "pub", pub,
                  "OK" if ok else "MISMATCH", flush=True)
    out = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "device": str(T.DEV), "tolerance": args.tol,
           "real_track_a": {"n": int(len(rc)), "n_sn_only": int(sn.sum()), "results": real},
           "reproduction_passed": bool(ok_all), "sim": None}
    if not ok_all:
        out["sim"] = {"status": "not_run", "reason": "real Track A reproduction failed; sim numbers withheld"}
        args.out.write_text(json.dumps(out, indent=1))
        print("REPRODUCTION FAILED – sims not scored")
        return 2

    # ---------------- step 2: accepted spec-like sims
    sc = pd.read_parquet(args.sim_dir / "catalog.parquet")
    m = (sc["split_sim"].astype(str) == "test_speclike").to_numpy().copy()
    if "speclike_accept" in sc:
        m &= (sc["speclike_accept"] == 1).to_numpy()
    rows = np.flatnonzero(m)
    ts = TokenStore(args.sim_dir)
    slcs = []
    for g in rows:
        l = ts.lc(int(g))
        l.clean = np.ones(len(l), np.float32)
        slcs.append(l)
    ys = sc["binary_ia"].to_numpy()[rows]
    cls = sc["class_name"].astype(str).to_numpy()[rows]
    snm = np.isin(cls, ["Ia", "CC_II", "CC_Ibc"])
    sim = {"label": args.label, "sim_dir": str(args.sim_dir), "n": int(len(rows)),
           "class_counts": {str(k): int(v) for k, v in zip(*np.unique(cls, return_counts=True))}, "results": {}}
    for vname, win in WINDOWS.items():
        A = featurize(slcs, sc["peakmjd"].to_numpy(np.float64)[rows], win, args.workers)
        if vname == "full":
            G0 = np.load(args.sim_dir / "gp_grid.npy", mmap_mode="r")[rows]
            sim["full_grid_max_abs_diff_vs_ingest"] = float(np.abs(G0.astype(np.float32) - A["gp_grid"].astype(np.float32)).max())
        S = score_all(T, A)
        sim["results"][vname] = {}
        for mname, lo in S.items():
            sim["results"][vname][mname] = {"all_classes": round(auc(ys, lo), 4), "ia_vs_cc": round(auc(ys[snm], lo[snm]), 4),
                                            "per_class": class_dist(lo, cls)}
            print("SIM", vname, mname, sim["results"][vname][mname]["all_classes"], sim["results"][vname][mname]["ia_vs_cc"],
                  flush=True)
    out["sim"] = sim
    out["seconds"] = round(time.time() - t0, 1)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out} ({out['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
