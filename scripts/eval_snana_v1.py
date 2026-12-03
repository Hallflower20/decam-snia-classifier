#!/usr/bin/env python
"""Common evaluation of every model of a v1 run directory (new model, SuperNNova retrain, frozen Zenodo baselines).

Discovers prediction files ``<run>/preds``, ``<run>/snn_*/preds``, ``<run>/frozen/*/preds`` (columns ``prob`` +
keys) and reports:

* **sim test_speclike** (accepted rows; large N – a ΔAUC of ~0.002 is resolvable): ROC-AUC Ia vs all non-Ia,
  ROC-AUC Ia vs CC (CC_II + CC_Ibc), purity at 90% Ia efficiency, per-class median P(Ia) / fraction ≥ 0.5, and a
  paired bootstrap ΔAUC of every model vs the new model;
* **real Track A Train + Val** (N ≈ 432, zero-shot; the Locked Test split is never loaded): All-Spec and Ia-vs-CC
  ROC-AUC for every model and for the official DES ``PROB_SNN`` on identical objects, with paired stratified bootstrap
  95% CIs of ΔAUC (new model − PROB_SNN, new model − each baseline). At N ≈ 432 a ΔAUC of 0.002 is NOT resolvable.

    python scripts/eval_snana_v1.py --run-dir artifacts/snana_decam_v1/tfv1 [--label "DECam v1"]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NEW = "SeqTransformerV1"
CC = ("CC_II", "CC_Ibc")
REAL_SN = ("SNIa", "SNIa-pec", "CC_II", "CC_Ibc")


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, float)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def fast_auc(y, s):
    """Rank-based AUC (ties averaged) for bootstrap loops."""
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def purity_at_eff(y, p, eff=0.90):
    y, p = np.asarray(y), np.asarray(p, float)
    thr = np.quantile(p[y == 1], 1 - eff)
    sel = p >= thr
    return float((y[sel] == 1).mean()), float(thr)


def paired_boot(y, a, b, n=2000, seed=0):
    """Stratified paired bootstrap of AUC(a) − AUC(b); returns (delta, lo95, hi95)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        d.append(fast_auc(y[idx], a[idx]) - fast_auc(y[idx], b[idx]))
    return float(fast_auc(y, a) - fast_auc(y, b)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def discover(run: Path) -> dict:
    out = {}
    if (run / "preds").exists():
        out[NEW] = run / "preds"
    for d in sorted(run.glob("snn_*")):
        if (d / "preds").exists():
            out[f"SuperNNova_v1[{d.name[4:]}]"] = d / "preds"
    for d in sorted((run / "frozen").glob("*")) if (run / "frozen").exists() else []:
        if (d / "preds").exists():
            out[f"frozen_{d.name}"] = d / "preds"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--label", default="DECam v1")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    models = discover(a.run_dir)
    res = {"label": a.label, "models": list(models), "sim_test_speclike": {}, "real_trainval": {}}
    md = [f"# v1 evaluation – {a.label} (`{a.run_dir.name}`)\n",
          "Selection / calibration on sim val only; real Locked Test never loaded. Real Train+Val N ≈ 432: a ΔAUC "
          "of ~0.002 is not resolvable there (see bootstrap CIs); the sim test_speclike set is the large-N comparison.\n"]
    # ---------------- sim
    sims = {m: pd.read_parquet(p / "sim_test_speclike.parquet") for m, p in models.items()
            if (p / "sim_test_speclike.parquet").exists()}
    if sims:
        ref = sims.get(NEW, next(iter(sims.values())))
        rows = []
        for m, df in sims.items():
            y = df["binary_ia"].to_numpy().astype(int)
            cc = df["class_name"].isin(("Ia",) + CC).to_numpy()
            pur, thr = purity_at_eff(y, df["prob"])
            r = {"n": int(len(df)), "auc_all": auc(y, df["prob"]), "auc_ia_vs_cc": auc(y[cc], df["prob"].to_numpy()[cc]),
                 "purity_at_eff90": pur, "per_class": {}}
            for c, g in df.groupby("class_name"):
                r["per_class"][str(c)] = {"n": int(len(g)), "p_ia_median": float(g["prob"].median()),
                                          "frac_ge_0.5": float((g["prob"] >= 0.5).mean())}
            if m != NEW and NEW in sims:
                j = ref[["uid", "prob"]].merge(df[["uid", "prob", "binary_ia"]], on="uid", suffixes=("_new", ""))
                r["delta_auc_new_minus_this"] = paired_boot(j["binary_ia"].to_numpy().astype(int), j["prob_new"].to_numpy(),
                                                            j["prob"].to_numpy(), min(a.n_boot, 300))
            res["sim_test_speclike"][m] = r
            rows.append(f"| {m} | {r['n']:,} | {r['auc_all']:.4f} | {r['auc_ia_vs_cc']:.4f} | {pur:.4f} | "
                        + (f"{r['delta_auc_new_minus_this'][0]:+.4f} [{r['delta_auc_new_minus_this'][1]:+.4f}, "
                           f"{r['delta_auc_new_minus_this'][2]:+.4f}]" if "delta_auc_new_minus_this" in r else "–") + " |")
        md += ["## Sim test_speclike (accepted rows)\n", "| model | N | AUC all | AUC Ia-vs-CC | purity @ 90% eff | "
               f"ΔAUC {NEW} − model [95% CI] |", "|---|---|---|---|---|---|"] + rows + [""]
    # ---------------- real
    reals = {m: pd.read_parquet(p / "real_trainval.parquet") for m, p in models.items()
             if (p / "real_trainval.parquet").exists()}
    if reals:
        base = next(iter(reals.values()))[["snid", "y", "spec_subtype_group", "prob_snn_main", "split"]]
        assert not (base["split"] == "test").any(), "Locked Test rows must never be present"
        M = base.copy()
        for m, df in reals.items():
            M = M.merge(df[["snid", "prob"]].rename(columns={"prob": m}), on="snid", how="inner")
        fin = np.isfinite(M["prob_snn_main"].to_numpy(float))
        y = M["y"].to_numpy().astype(int)
        sn = M["spec_subtype_group"].isin(REAL_SN).to_numpy()
        scores = {"DES PROB_SNN": M["prob_snn_main"].to_numpy(float)} | {m: M[m].to_numpy(float) for m in reals}
        rows = []
        for m, s in scores.items():
            r = {"n_all": int(fin.sum()), "auc_all_spec": auc(y[fin], s[fin]),
                 "auc_ia_vs_cc": auc(y[fin & sn], s[fin & sn])}
            if NEW in scores and m != NEW:
                r["delta_new_minus_this_all"] = paired_boot(y[fin], scores[NEW][fin], s[fin], a.n_boot)
                r["delta_new_minus_this_ia_vs_cc"] = paired_boot(y[fin & sn], scores[NEW][fin & sn], s[fin & sn], a.n_boot)
            res["real_trainval"][m] = r
            dd = r.get("delta_new_minus_this_all")
            rows.append(f"| {m} | {r['auc_all_spec']:.4f} | {r['auc_ia_vs_cc']:.4f} | "
                        + (f"{dd[0]:+.4f} [{dd[1]:+.4f}, {dd[2]:+.4f}]" if dd else "–") + " |")
        res["real_trainval"]["n_objects"] = int(fin.sum())
        res["real_trainval"]["n_ia_vs_cc"] = int((fin & sn).sum())
        md += [f"## Real Track A Train + Val (zero-shot; N = {int(fin.sum())} with finite PROB_SNN, Ia-vs-CC N = "
               f"{int((fin & sn).sum())})\n", f"| model | AUC All-Spec | AUC Ia-vs-CC | ΔAUC {NEW} − model [95% CI] |",
               "|---|---|---|---|"] + rows + [""]
    (a.run_dir / "eval_v1.json").write_text(json.dumps(res, indent=1))
    (a.run_dir / "eval_v1.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
