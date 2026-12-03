#!/usr/bin/env python
"""Domain check for the real-DES cadence transplant: can a classifier tell real from simulated light curves using
cadence / noise summaries, before and after the transplant? Donors come from the real Train split; the real
comparison sample is the real Val split (different objects), Locked Test untouched. No labels are used."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decam_snia.training.real_cadence import NIGHT_SHIFT, RealCadenceLibrary  # noqa: E402
from decam_snia.training.snana_seq import TokenSource  # noqa: E402

NAMES = ["n_epochs", "n_nights", "bands_per_night", "span", "max_gap", "med_night_dt", "frac_g", "frac_z",
         "err_faint_med", "t_first_minus_peak"]


def feats(t, band, f, e):
    night = np.floor(t + NIGHT_SHIFT)
    un = np.unique(night)
    gaps = np.diff(un) if len(un) > 1 else np.array([0.0])
    faint = np.abs(f) < 3 * e
    pk = t[int(np.argmax(f))]
    return [len(t), len(un), len(t) / len(un), t[-1] - t[0], gaps.max(), np.median(gaps), (band == 0).mean(),
            (band == 3).mean(), np.median(e[faint]) if faint.any() else np.median(e), t[0] - pk]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proc-dir", type=Path, default=ROOT / "data/processed/snana_decam_v1")
    ap.add_argument("--n-sim", type=int, default=12000)
    ap.add_argument("--tol", type=float, default=3.0)
    ap.add_argument("--band-drop", type=float, default=0.08)
    ap.add_argument("--dpeak", type=float, default=20.0)
    ap.add_argument("--out", type=Path, default=ROOT / "docs/snana_cadence_transplant_check.json")
    a = ap.parse_args()
    sp = json.loads((ROOT / "data/processed/splits.json").read_text())["snids"]
    lcp, catp = ROOT / "data/processed/lightcurves.parquet", ROOT / "data/processed/catalog.parquet"
    lib = RealCadenceLibrary.build(lcp, catp, exclude_snids=sp["val"] + sp["test"])
    real, _ = TokenSource.from_lightcurves_parquet(lcp, sp["train"] + sp["test"])            # = Val objects
    R = np.array([feats(*real.get(i)[:4]) for i in range(len(real)) if len(real.get(i)[0]) >= 8])
    cat = pd.read_parquet(a.proc_dir / "catalog.parquet", columns=["split_sim", "ra", "dec", "peakmjd"])
    rows = np.flatnonzero((cat["split_sim"] == "test_datalike").to_numpy())
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(rows, min(a.n_sim, len(rows)), replace=False))
    src = TokenSource.from_processed(a.proc_dir, rows)
    fid = lib.field_id(cat["ra"].to_numpy()[rows], cat["dec"].to_numpy()[rows])
    peak = cat["peakmjd"].to_numpy()[rows]
    S0, S1, nt, frac = [], [], 0, []
    for i in range(len(rows)):
        t, b, f, e, _ = src.get(i)
        if len(t) < 8:
            continue
        S0.append(feats(t, b, f, e))
        tp = lib.transplant(t, b, f, e, int(fid[i]), float(peak[i]), rng, dpeak=a.dpeak, tol_days=a.tol,
                            p_band_drop=a.band_drop)
        if tp is not None and tp[0].sum() >= 8:
            k = tp[0]
            nt += 1
            frac.append(k.mean())
            S1.append(feats(t[k], b[k], tp[1][k], tp[2][k]))
    S0, S1 = np.array(S0), np.array(S1)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
    res = {"tol_days": a.tol, "band_drop": a.band_drop, "dpeak": a.dpeak, "n_real_val": len(R), "n_sim": len(S0), "n_transplanted": nt, "median_fraction_of_epochs_kept": float(np.median(frac)),
           "medians": {n: {"real": float(np.median(R[:, j])), "sim_raw": float(np.median(S0[:, j])),
                           "sim_transplant": float(np.median(S1[:, j]))} for j, n in enumerate(NAMES)}}
    for name, S in (("sim_raw", S0), ("sim_transplant", S1)):
        for tag, cols in (("all", list(range(len(NAMES)))), ("cadence_only", [0, 1, 2, 3, 4, 5, 6, 7])):
            X = np.r_[R[:, cols], S[:, cols]]
            y = np.r_[np.ones(len(R)), np.zeros(len(S))]
            p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200), X, y, cv=5, method="predict_proba")[:, 1]
            res[f"domain_auc_{name}_{tag}"] = float(roc_auc_score(y, p))
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
