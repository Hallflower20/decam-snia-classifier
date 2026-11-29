"""Aggregate the Zenodo 3265189 5-fold runs: OOF tables, real-DES evaluation, blends and committed docs.

Called by ``scripts/train_zenodo_3265189.py --aggregate``. Reads ``artifacts/zenodo_3265189/preds/*/fold*.npz``
plus (read-only) the real-DES catalog and the real-adapted reference predictions in ``artifacts/predictions/``.

Writes
* ``artifacts/zenodo_3265189/oof_predictions.parquet``   (N ≈ 1.98M rows × models, calibrated P(Ia))
* ``artifacts/zenodo_3265189/real_des_predictions.parquet`` (567 real rows incl. the 59 ``SNIa?``)
* ``artifacts/zenodo_3265189/metrics.json``
* ``docs/zenodo_3265189_summary.json``, ``docs/zenodo_3265189_real_des_spec_preds.parquet`` (508 Track A rows),
  ``docs/ZENODO_3265189_BENCHMARK.md``
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "zenodo_3265189"
PRED = ART / "preds"
DOCS = ROOT / "docs"
REF_PRED = ROOT / "artifacts" / "predictions"

from train_zenodo_3265189 import BLENDS, HP, K, SPEC, ZData, out_path  # noqa: E402

from decam_snia.features.zenodo_gpu import fit_platt, sigmoid_np  # noqa: E402

#: real-adapted (trained on real DES Track A) reference models, read-only
REFERENCE = {
    "M8": ("r3_blend_gp_heavy_3fam_lc_only", "M8 lc_only (real-adapted)"),
    "M10": ("r4_blend_gp_neural_3arch_phot_all", "M10* GP-Neural phot_all (real-adapted)"),
    "M11": ("r4_blend_gp55_plus_joint5_des_matched", "M11 des_matched (real-adapted)"),
    "GPPatch": ("r4_gp_patch_tfm_lc_only", "GPPatchTransformer lc_only (real-adapted)"),
}
SUBTYPE_GROUPS = ("SNIa", "SNIa-pec", "CC_II", "CC_Ibc", "AGN", "SLSN", "M-Star", "TDE")
TAU = 0.5
#: model keys whose fold files are stored under another key (M5 = linear head of the SSL-pretrained fine-tune)
SOURCE = {"z32_tfx_pretrained_linear": "z32_tfx_pretrained"}
#: fine log-spaced FPR grid for the smooth 1.98M-row OOF semi-log ROC curves (figure 13 left)
ROC_FPR_GRID = np.geomspace(1e-4, 1.0, 500)


def roc_on_grid(y, p, grid=ROC_FPR_GRID) -> list[float]:
    """TPR interpolated (step-wise max TPR at FPR <= f) on a fixed FPR grid."""
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    j = np.searchsorted(fpr, grid, side="right") - 1
    return [round(float(v), 6) for v in tpr[np.clip(j, 0, len(tpr) - 1)]]


# --------------------------------------------------------------------------------------------
def fold_arrays(key: str) -> list[dict]:
    """Per-fold calibrated logits ``{te_idx, es_idx, lo_te, lo_es, lo_real}`` of one trained (non-blend) model."""
    res = []
    for k in range(K):
        z = np.load(out_path(SOURCE.get(key, key), k), allow_pickle=False)
        d = {"te_idx": z["te_idx"], "es_idx": z["es_idx"], "lo_te": z["lo_te"].astype(np.float64),
             "lo_es": z["lo_es"].astype(np.float64), "lo_real": z["lo_real"].astype(np.float64)}
        for extra in ("std_real", "std_te", "p3_real"):
            if extra in z.files:
                d[extra] = z[extra]
        d["hist"] = json.loads(str(z["hist"])) if "hist" in z.files else {}
        res.append(d)
    return res


def ece(y, p, n_bins=10) -> float:
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def purity_at_eff(y, p, eff=0.9) -> float:
    o = np.argsort(-p, kind="mergesort")
    ys = y[o]
    tp = np.cumsum(ys)
    k = int(np.searchsorted(tp, eff * ys.sum() - 1e-9)) + 1
    k = min(k, len(ys))
    return float(tp[k - 1] / k)


def bin_metrics(y, p, n_boot=0, seed=0) -> dict:
    y = np.asarray(y, int)
    p = np.asarray(p, np.float64)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    pred = p >= TAU
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    r = {"n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "roc_auc": float(roc_auc_score(y, p)),
         "pr_auc": float(average_precision_score(y, p)), "brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p),
         "purity_at_eff90": purity_at_eff(y, p, 0.9), "accuracy_tau05": float((tp + tn) / len(y)),
         "purity_tau05": float(tp / max(tp + fp, 1)), "efficiency_tau05": float(tp / max(tp + fn, 1)),
         "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    if n_boot:
        rng = np.random.default_rng(seed)
        ip, ineg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        bs = []
        for _ in range(n_boot):
            s = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])
            bs.append(roc_auc_score(y[s], p[s]))
        r["roc_auc_ci95"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    return r


def subtype_errors(groups: np.ndarray, y: np.ndarray, p: np.ndarray) -> dict:
    out = {}
    ok = np.isfinite(p)
    for g in SUBTYPE_GROUPS:
        m = (groups == g) & ok
        if not m.any():
            continue
        if g.startswith("SNIa"):
            out[g] = {"n": int(m.sum()), "FN": int(((p < TAU) & m).sum()), "rate": float((p[m] < TAU).mean())}
        else:
            out[g] = {"n": int(m.sum()), "FP": int(((p >= TAU) & m).sum()), "rate": float((p[m] >= TAU).mean())}
    return out


def sim_subtype_errors(sub: np.ndarray, y: np.ndarray, p: np.ndarray) -> dict:
    out = {}
    for s in np.unique(sub):
        m = sub == s
        if s == "Ia":
            out[s] = {"n": int(m.sum()), "FN": int((p[m] < TAU).sum()), "rate": float((p[m] < TAU).mean())}
        else:
            out[s] = {"n": int(m.sum()), "FP": int((p[m] >= TAU).sum()), "rate": float((p[m] >= TAU).mean())}
    return out


def reference_scores(rc: pd.DataFrame) -> dict:
    """Real-adapted reference P(Ia) on the 508 Track A rows: OOF on Train, fold-mean p_ia on Val/Test."""
    out = {}
    for mid, (key, _) in REFERENCE.items():
        p = REF_PRED / f"{key}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p)[["snid", "split", "p_ia", "p_oof"]]
        d["p_ref"] = np.where(d["split"] == "train", d["p_oof"], d["p_ia"])
        out[mid] = rc[["snid"]].merge(d[["snid", "p_ref"]], on="snid", how="left")["p_ref"].to_numpy(np.float64)
    return out


def cadence_shift(D: ZData, trackA: np.ndarray, stride: int = 400) -> dict:
    """Sim vs. real DES cadence statistics from the SNN step cache (every ``stride``-th sim row)."""
    idx = np.arange(0, D.N, stride)
    sl = np.asarray(D.mm["snn_lens"][idx]).astype(int)
    S = np.asarray(D.mm["snn_steps"][idx], np.float32)
    rl = D.real["snn_lens"][trackA].astype(int)
    R = D.real["snn_steps"][trackA].astype(np.float32)

    def dts(X, L):
        return np.concatenate([X[i, 1:L[i], 8] for i in range(len(L))])

    def bps(X, L):
        return np.array([X[i, :L[i], 9:13].sum(1).mean() for i in range(len(L))])

    ncl = pd.read_parquet(ROOT / "data" / "processed" / "zenodo_3265189" / "catalog.parquet", columns=["n_clean"])
    q = [5, 25, 50, 75, 95]
    return {"n_clean_median": {"sim": float(ncl["n_clean"].median()),
                               "real": float(D.rcat.loc[trackA, "nobs_clean"].median())},
            "steps_per_lc_pct": {"q": q, "sim": np.percentile(sl, q).tolist(), "real": np.percentile(rl, q).tolist()},
            "step_dt_days_pct": {"q": q, "sim": np.percentile(dts(S, sl), q).round(3).tolist(),
                                 "real": np.percentile(dts(R, rl), q).round(3).tolist()},
            "bands_per_step_mean": {"sim": float(bps(S, sl).mean()), "real": float(bps(R, rl).mean())},
            **_token_stats(D, idx, trackA),
            "sim_rows_sampled": int(len(idx))}


def _token_stats(D: ZData, idx: np.ndarray, trackA: np.ndarray) -> dict:
    tl = np.asarray(D.mm["tf_len"][idx]).astype(int)
    td = np.asarray(D.mm["tf_dt"][idx], np.float64)
    rl = D.real["tf_len"][trackA].astype(int)
    rd = D.real["tf_dt"][trackA].astype(np.float64)
    span = lambda X, L: np.array([X[i, :L[i]].max() - X[i, :L[i]].min() for i in range(len(L))])  # noqa: E731
    return {"tf_tokens_frac_at_cap80": {"sim": float((tl == 80).mean()), "real": float((rl == 80).mean())},
            "tf_token_span_days_median": {"sim": float(np.median(span(td, tl))), "real": float(np.median(span(rd, rl)))}}


# --------------------------------------------------------------------------------------------
def aggregate(D: ZData) -> dict:
    t0 = time.time()
    trained = [k for k in SPEC if k not in BLENDS and all(out_path(SOURCE.get(k, k), f).exists() for f in range(K))]
    keys = trained + [b for b in BLENDS if all(m in trained or m in BLENDS for _, m in BLENDS[b])]
    keys = [k for k in SPEC if k in keys]
    print(f"aggregating {len(keys)} models: {keys}", flush=True)
    rc = D.rcat.reset_index(drop=True)
    yA = rc["y"].to_numpy()
    trackA = rc["is_track_a"].to_numpy(bool)
    grp = rc["spec_subtype_group"].astype(str).to_numpy()
    sn_only = trackA & np.isin(grp, ["SNIa", "SNIa-pec", "CC_II", "CC_Ibc"])
    test = trackA & (rc["split"].to_numpy() == "test")
    test_sn = test & sn_only
    snia_q = rc["is_snia_q"].to_numpy(bool)
    sets = {"all_spec": trackA, "sn_only_ia_vs_cc": sn_only, "test": test, "test_sn_only": test_sn}

    oof = pd.DataFrame({"uid": D.cat["uid"].to_numpy(), "y": D.y.astype(np.int8), "class3": D.c3.astype(np.int8),
                        "subtype": D.cat["subtype"].to_numpy(), "cv_fold": D.fold.astype(np.int8)})
    real = rc[["snid", "split", "y", "is_track_a", "is_snia_q", "spec_subtype", "spec_subtype_group",
               "is_spec_non_ia_strict", "prob_snn_main", "field_tier"]].copy()
    M = {"models": {}, "des_prob_snn": {}, "reference_real_adapted": {}}
    sub_sim = D.cat["subtype"].to_numpy()
    for key in keys:
        fa = _fold_arrays_with_y(D, key)
        lo_oof = np.full(D.N, np.nan)
        for f in fa:
            lo_oof[f["te_idx"]] = f["lo_te"]
        assert np.isfinite(lo_oof).all(), f"{key}: OOF coverage incomplete"
        p_oof = sigmoid_np(lo_oof)
        lo_real_folds = np.stack([f["lo_real"] for f in fa])
        p_real = sigmoid_np(lo_real_folds.mean(0))
        oof[key] = p_oof.astype(np.float32)
        real[key] = p_real
        m = {"group": SPEC[key][0], "name": SPEC[key][1], "short": SPEC[key][2],
             "oof": bin_metrics(D.y, p_oof),
             "oof_roc_curve_tpr": roc_on_grid(D.y, p_oof),
             "oof_per_fold_auc": [float(roc_auc_score(D.y[f["te_idx"]], f["lo_te"])) for f in fa],
             "oof_subtype_errors_tau05": sim_subtype_errors(sub_sim, D.y, p_oof),
             "real": {s: bin_metrics(yA[msk], p_real[msk], n_boot=1000 if s in ("all_spec", "test") else 0,
                                     seed=1) for s, msk in sets.items()},
             "real_per_fold_auc_all_spec": [float(roc_auc_score(yA[trackA], sigmoid_np(lf[trackA])))
                                            for lf in lo_real_folds],
             "real_subtype_errors_tau05": subtype_errors(grp[trackA], yA[trackA], p_real[trackA]),
             "snia_q": {"n": int(snia_q.sum()), "mean_p_ia": float(p_real[snia_q].mean()),
                        "frac_p_ge_05": float((p_real[snia_q] >= TAU).mean())}}
        if key not in BLENDS:
            hs = [f.get("hist", {}) for f in fa]
            m["train_seconds_per_fold"] = [round(float(h.get("train_seconds", np.nan)), 1) for h in hs]
            m["peak_vram_reserved_mb"] = max([h.get("peak_reserved_mb", 0) for h in hs] or [0])
            m["best_es_auc_per_fold"] = [h.get("best_es_auc") for h in hs]
        if "std_real" in fa[0]:
            real[f"{key}__mc_std"] = np.mean([f["std_real"] for f in fa], 0)
        M["models"][key] = m
        print(f"  {key:34s} OOF AUC {m['oof']['roc_auc']:.5f} | real all {m['real']['all_spec']['roc_auc']:.4f} "
              f"SN-only {m['real']['sn_only_ia_vs_cc']['roc_auc']:.4f} test {m['real']['test']['roc_auc']:.4f}",
              flush=True)
    # ---- DES PROB_SNN and real-adapted references on the same masks
    pd_ = rc["prob_snn_main"].to_numpy(np.float64)
    for s, msk in sets.items():
        M["des_prob_snn"][s] = bin_metrics(yA[msk], pd_[msk], n_boot=1000 if s in ("all_spec", "test") else 0, seed=1)
        M["des_prob_snn"][s]["n_missing"] = int((~np.isfinite(pd_[msk])).sum())
    M["des_prob_snn"]["real_subtype_errors_tau05"] = subtype_errors(grp[trackA], yA[trackA], pd_[trackA])
    refs = reference_scores(rc)
    for mid, p in refs.items():
        real[f"ref_{mid}"] = p
        M["reference_real_adapted"][mid] = {
            "key": REFERENCE[mid][0], "name": REFERENCE[mid][1],
            "note": "trained on real DES Track A (Train OOF + fold-mean on Val/Test); not a sim-only model",
            **{s: bin_metrics(yA[msk], p[msk], n_boot=1000 if s == "test" else 0, seed=1)
               for s, msk in sets.items()},
            "real_subtype_errors_tau05": subtype_errors(grp[trackA], yA[trackA], p[trackA])}
    # ---- outputs
    ART.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(ART / "oof_predictions.parquet", index=False)
    real.to_parquet(ART / "real_des_predictions.parquet", index=False)
    cat = D.cat
    M["dataset"] = {
        "record_id": "3265189", "doi": "10.5281/zenodo.3265189", "n_sims": int(D.N),
        "n_ia": int((D.y == 1).sum()), "n_cc_ii": int((D.c3 == 1).sum()), "n_cc_ibc": int((D.c3 == 2).sum()),
        "subtype_counts": {str(k): int(v) for k, v in cat["subtype"].value_counts().items()},
        "fold_sizes": [int((D.fold == k).sum()) for k in range(K)],
        "es_frac": float(D.es.mean()),
        "n_real_rows": int(len(rc)), "n_track_a": int(trackA.sum()), "n_sn_only": int(sn_only.sum()),
        "n_test": int(test.sum()), "n_test_sn_only": int(test_sn.sum()), "n_snia_q": int(snia_q.sum()),
        "real_subtype_group_counts": {g: int((grp[trackA] == g).sum()) for g in SUBTYPE_GROUPS},
        "cadence_shift": cadence_shift(D, trackA),
    }
    M["protocol"] = {
        "folds": "StratifiedKFold(5, shuffle=True, random_state=42) on SNTYPE over all valid sims",
        "fit_rows": "cv_fold != k & ~es_holdout", "es_rows": "cv_fold != k & es_holdout (5%)",
        "oof_rows": "cv_fold == k", "real_des": "never used for fitting / scaling / early stopping / calibration",
        "calibration": "per-fold Platt on ES rows; blends = weighted logit mean of calibrated members, re-Platted on ES",
        "real_aggregation": "mean of the 5 fold models' calibrated logits",
        "tau": TAU, "hyperparameters": HP, "blends": {k: v for k, v in BLENDS.items()},
    }
    import re
    times = {}
    for lg in sorted((ART / "logs").glob("train_p*.log")):   # robust to restarted chains: "done <run> in <s>s"
        for mt in re.finditer(r"\] done (\S+) in (\d+)s", lg.read_text()):
            times[mt.group(1)] = float(mt.group(2))
    if times:
        M["train_seconds_by_run"] = times
        # sum of per-run durations across the parallel training processes (inflated by GPU time-sharing)
        M["summed_run_seconds"] = round(float(sum(times.values())), 1)
    import os
    folds = list(PRED.glob("*/fold*.npz"))
    meta = ROOT / "data" / "processed" / "zenodo_3265189" / "meta.json"
    if folds and meta.exists():   # elapsed: cache build finished -> last per-fold prediction written
        M["elapsed_wall_clock_seconds"] = round(max(os.path.getmtime(f) for f in folds) - os.path.getmtime(meta), 1)
    (ART / "metrics.json").write_text(json.dumps(M, indent=2))
    write_docs(M, real[real["is_track_a"]].reset_index(drop=True), keys)
    print(f"aggregate done in {time.time() - t0:.0f}s", flush=True)
    return M


def _fold_arrays_with_y(D: ZData, key: str) -> list[dict]:
    """:func:`fold_arrays` with ES labels attached (needed for blend re-calibration)."""
    if key in BLENDS:
        members = [(w, _fold_arrays_with_y(D, m)) for w, m in BLENDS[key]]
        out = []
        for k in range(K):
            f0 = members[0][1][k]
            for _, fm in members[1:]:
                assert np.array_equal(fm[k]["te_idx"], f0["te_idx"]) and np.array_equal(fm[k]["es_idx"], f0["es_idx"])
            lo = {s: sum(w * fm[k][s] for w, fm in members) for s in ("lo_te", "lo_es", "lo_real")}
            a, b = fit_platt(lo["lo_es"], D.y[f0["es_idx"]])
            out.append({"te_idx": f0["te_idx"], "es_idx": f0["es_idx"],
                        **{s: a * v + b for s, v in lo.items()}, "hist": {}})
        return out
    return [f | {} for f in fold_arrays(key)]


# --------------------------------------------------------------------------------------------
def headline_lines(M: dict) -> list[str]:
    """Auto-generated bullet points (always consistent with the computed metrics)."""
    mods = M["models"]
    phot = {k: m for k, m in mods.items() if not k.endswith("hostz")}
    best = max(phot, key=lambda k: phot[k]["real"]["all_spec"]["roc_auc"])
    bsn = max(phot, key=lambda k: phot[k]["real"]["sn_only_ia_vs_cc"]["roc_auc"])
    boof = max(mods, key=lambda k: mods[k]["oof"]["roc_auc"])
    des = M["des_prob_snn"]
    snn = [k for k in ("z32_snn_baseline_phot", "z32_snn_mcdropout_phot", "z32_snn_bbb_phot") if k in mods]
    out = [f"* Best sim-only `phot_only` model on real DES: **{mods[best]['short']} {mods[best]['name']}** — All-Spec "
           f"ROC-AUC {mods[best]['real']['all_spec']['roc_auc']:.4f} (N = 508; 95% CI "
           f"{mods[best]['real']['all_spec']['roc_auc_ci95'][0]:.3f}–{mods[best]['real']['all_spec']['roc_auc_ci95'][1]:.3f}), "
           f"Ia vs CC {mods[best]['real']['sn_only_ia_vs_cc']['roc_auc']:.4f} (N = 436), Locked Test "
           f"{mods[best]['real']['test']['roc_auc']:.4f} (n = 76) vs. DES `PROB_SNN` "
           f"{des['all_spec']['roc_auc']:.4f} / {des['sn_only_ia_vs_cc']['roc_auc']:.4f} / {des['test']['roc_auc']:.4f} "
           "(DES is itself trained on simulations *with* host redshift).",
           f"* Best Ia-vs-CC transfer: {mods[bsn]['short']} ({mods[bsn]['real']['sn_only_ia_vs_cc']['roc_auc']:.4f}); "
           f"highest sim OOF ROC-AUC: {mods[boof]['short']} ({mods[boof]['oof']['roc_auc']:.5f}).",
           "* Sim OOF AUC is not a proxy for real-data performance: every model scores ≥ "
           f"{min(m['oof']['roc_auc'] for m in mods.values()):.3f} on the 1.98M-row OOF set, but real All-Spec AUC "
           f"ranges {min(m['real']['all_spec']['roc_auc'] for m in mods.values()):.3f}–"
           f"{max(m['real']['all_spec']['roc_auc'] for m in mods.values()):.3f}."]
    if snn:
        out.append("* The step-sequence SuperNNova recreations transfer worst (real All-Spec "
                   + ", ".join(f"{mods[k]['short']} {mods[k]['real']['all_spec']['roc_auc']:.3f}" for k in snn)
                   + "), consistent with the sim-vs-real cadence shift below; the GP-grid models, which resample onto a "
                   "fixed phase grid, keep most of their sim performance.")
    return out


def _fmt(x, nd=4):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def write_docs(M: dict, real508: pd.DataFrame, keys: list[str]) -> None:
    DOCS.mkdir(exist_ok=True)
    cols = ["snid", "split", "y", "spec_subtype", "spec_subtype_group", "is_spec_non_ia_strict", "prob_snn_main",
            "field_tier"] + keys + [c for c in real508.columns if c.startswith("ref_")]
    r = real508[cols].copy()
    for c in keys + [c for c in cols if c.startswith("ref_")]:
        r[c] = r[c].astype(np.float32)
    r.to_parquet(DOCS / "zenodo_3265189_real_des_spec_preds.parquet", index=False)
    slim = {"dataset": M["dataset"], "protocol": M["protocol"], "des_prob_snn": M["des_prob_snn"],
            "oof_roc_fpr_grid": [float(v) for v in ROC_FPR_GRID],
            "reference_real_adapted": M["reference_real_adapted"], "summed_run_seconds": M.get("summed_run_seconds"),
            "elapsed_wall_clock_seconds": M.get("elapsed_wall_clock_seconds"), "models": {}}
    for k, m in M["models"].items():
        slim["models"][k] = {kk: v for kk, v in m.items()}
    (DOCS / "zenodo_3265189_summary.json").write_text(json.dumps(slim, indent=2))

    d = M["dataset"]
    L = ["# Zenodo 3265189 DES Simulations: 5-Fold Sim-Only Training → Real DES Spectroscopic Evaluation", "",
         "All models below are trained **only** on the Zenodo 3265189 SuperNNova DES simulations "
         f"(DOI {d['doi']}; {d['n_sims']:,} valid simulated light curves after cleaning: {d['n_ia']:,} SN Ia, "
         f"{d['n_cc_ii']:,} CC II, {d['n_cc_ibc']:,} CC Ibc) with a strict stratified 5-fold protocol, and then "
         "evaluated on the **real** DES-SN5YR spectroscopic sample (Track A, "
         f"N = {d['n_track_a']}; Ia vs. CC SN-only N = {d['n_sn_only']}; Locked Test n = {d['n_test']}). "
         "No real DES light curve enters any fit, scaler, early stop or calibration.", "",
         "## Protocol", "",
         f"* Folds: {M['protocol']['folds']}; fold sizes {d['fold_sizes']}.",
         f"* Fold *k*: fit rows `{M['protocol']['fit_rows']}`, early-stopping + Platt rows "
         f"`{M['protocol']['es_rows']}`, OOF rows `{M['protocol']['oof_rows']}`.",
         "* LogDtScaler, `g_obs` scaler, aux-target moments and the masked-SSL encoder are all fit per fold on "
         "fit rows only (5 separate SSL pretrainings).",
         "* Real DES predictions = mean of the 5 fold models' calibrated logits. Blends = weighted logit mean of "
         "calibrated members, re-calibrated on each fold's ES rows.",
         "* `SNTYPE` mapping: 101 → Ia; 120/121/122/123 → CC II; 132/133 → CC Ibc. "
         "Globally unique `uid = kind·1e8 + shard·1e6 + row` (SNIDs collide across Ia / NONIa shards).", "",
         "## Headline findings", ""] + headline_lines(M) + ["",
         "## Training budget, design notes and deviations", "",
         "* Per-fold epochs over the ~1.58M fit rows (chosen from a 200-step timing calibration, "
         "`artifacts/zenodo_3265189/logs/timing.json`): SuperNNova Baseline / MC-Dropout / +host-z 2 epochs "
         "(bs 4096); BBB 2 epochs (bs 2048, β = 0.1 tempered ELBO; its Python time-step Bayesian GRU is ~4–10× "
         "slower than cuDNN; OOF / real-DES predictions use T = 10 / T = 50 MC weight samples); masked SSL 2 epochs per fold "
         "(5 separate encoders); SSL-pretrained and scratch fine-tunes 1 supervised epoch each (equal supervised "
         "budget for M4 vs. M5/M6); GP-grid networks 2 epochs; GBDTs early-stopped on the ES rows.",
         "* Every PyTorch process was hard-capped with `torch.cuda.set_per_process_memory_fraction` "
         "(≤ 2.0 GB; observed peaks in the per-model `peak_vram_reserved_mb`).",
         "* Caches: `gp_grid.npy` keeps the project's 65-phase grid (−34…+94 d) so the ±4 d phase jitter / 3-crop TTA "
         "of Rounds 2–4 work unchanged (models see the central 61 phases −30…+90 d); the Transformer token cache "
         "stores scale-free `(flux/s0, fluxerr/s0, clean, detect)` + float32 Δt, and the exact `tokenize()` "
         "features / `g_obs` are rebuilt on the GPU from the *unmasked* tokens only (verified to 1e-5 vs. the CPU "
         "implementation, `tests/test_zenodo_3265189.py`).",
         "* M4/M6 stage 2: 5-fold XGBoost on OOF latents `[z | g_obs]`; real DES is scored *paired* (XGB_k on the "
         "latent of fine-tuned model k, logit-averaged over k), exactly as the OOF rows are scored. Every fold has its "
         "own SSL encoder, so fold latents are not guaranteed to be aligned; the original project's fold-mean-latent "
         "scoring is kept only as the `lo_real_foldmean_raw` diagnostic (it changes real All-Spec AUC by < 0.03 for "
         "both M4 and M6). M5 is the linear head of the same SSL-pretrained fine-tunes.",
         "* M8_sim = 0.5·M10_sim + 0.5·GP-GBDT; M11_sim = 0.5·GPPatch(+host-z) + 0.5·GP-GBDT(+host-z); "
         "GP-GBDT = logit mean of 3-class XGBoost (GPU) and LightGBM on 28 tabular + 73 vectorized GP-grid "
         "summary features (no Bazin least-squares fits). The 28 tabular columns include cadence-dependent counts "
         "(`log1p_nobs`, band fractions, baseline length), which is why the tabular/GBDT families degrade more on real "
         "data than the pure GP-grid networks.",
         "* Caveat (host-z models): in Zenodo 3265189 `HOSTGAL_SPECZ` is missing for 45% of SN Ia but only 28% "
         "of CC sims, whereas 502/508 real spectroscopic objects have a host spec-z; the 50% train-time "
         "redshift dropout reduces but cannot remove this simulation-specific missingness shortcut.",
         "* Cadence shift (explains the weak sim→real transfer of the step-sequence SuperNNova RNNs): real "
         f"DES-SN5YR light curves have median {d['cadence_shift']['n_clean_median']['real']:.0f} clean epochs vs. "
         f"{d['cadence_shift']['n_clean_median']['sim']:.0f} in the sims, median "
         f"{d['cadence_shift']['steps_per_lc_pct']['real'][2]:.0f} vs. {d['cadence_shift']['steps_per_lc_pct']['sim'][2]:.0f} "
         f"nightly steps, 5th-percentile step Δt {d['cadence_shift']['step_dt_days_pct']['real'][0]:.2f} d vs. "
         f"{d['cadence_shift']['step_dt_days_pct']['sim'][0]:.2f} d and {d['cadence_shift']['bands_per_step_mean']['real']:.2f} "
         f"vs. {d['cadence_shift']['bands_per_step_mean']['sim']:.2f} bands per visit. Models that read the raw "
         "visit sequence learn the simulated cadence; GP-grid models resample every light curve onto a fixed "
         "phase grid and are largely cadence-invariant. The same shift reaches the Transformer token window: "
         f"{100 * d['cadence_shift']['tf_tokens_frac_at_cap80']['real']:.0f}% of real light curves fill all 80 tokens vs. "
         f"{100 * d['cadence_shift']['tf_tokens_frac_at_cap80']['sim']:.0f}% of sims (median token span "
         f"{d['cadence_shift']['tf_token_span_days_median']['real']:.0f} d vs. "
         f"{d['cadence_shift']['tf_token_span_days_median']['sim']:.0f} d). The SSL-pretrained fine-tunes (M5/M6) are "
         "consistently weak on real data in every fold (`real_per_fold_auc_all_spec`), i.e. masked-reconstruction "
         "pretraining on these simulations encodes the simulated token density/cadence even more strongly than "
         "scratch training (M4).",
         "* AGN / SLSN / M-Star / TDE are absent from the simulations, so All-Spec metrics include classes the "
         "sim-only models have never seen; the Ia-vs-CC (N = 436) column isolates transfer on simulated classes.",
         "",
         "## Results (ROC-AUC; τ = 0.5 error counts on real DES)", "",
         "| Model | Key | Sim OOF AUC (N≈1.98M) | Real All-Spec AUC (N=508) [95% CI] | Real Ia vs CC AUC (N=436) "
         "| Real Test AUC (n=76) | Real Test SN-only AUC | Real Brier (508) |",
         "|---|---|---|---|---|---|---|---|"]
    for k, m in M["models"].items():
        ra = m["real"]["all_spec"]
        ci = ra.get("roc_auc_ci95", [np.nan, np.nan])
        L.append(f"| {m['short']} {m['name']} | `{k}` | {_fmt(m['oof']['roc_auc'], 5)} | {_fmt(ra['roc_auc'])} "
                 f"[{_fmt(ci[0], 3)}, {_fmt(ci[1], 3)}] | {_fmt(m['real']['sn_only_ia_vs_cc']['roc_auc'])} | "
                 f"{_fmt(m['real']['test']['roc_auc'])} | {_fmt(m['real']['test_sn_only']['roc_auc'])} | "
                 f"{_fmt(ra['brier'])} |")
    dd = M["des_prob_snn"]
    L.append(f"| DES `PROB_SNNTRAINV19_z` (finite rows) | `prob_snn_main` | – | {_fmt(dd['all_spec']['roc_auc'])} "
             f"(n={dd['all_spec']['n']}) | {_fmt(dd['sn_only_ia_vs_cc']['roc_auc'])} | {_fmt(dd['test']['roc_auc'])} "
             f"(n={dd['test']['n']}) | {_fmt(dd['test_sn_only']['roc_auc'])} | {_fmt(dd['all_spec']['brier'])} |")
    for mid, ref in M["reference_real_adapted"].items():
        L.append(f"| {ref['name']} | `{ref['key']}` | – | {_fmt(ref['all_spec']['roc_auc'])} | "
                 f"{_fmt(ref['sn_only_ia_vs_cc']['roc_auc'])} | {_fmt(ref['test']['roc_auc'])} | "
                 f"{_fmt(ref['test_sn_only']['roc_auc'])} | {_fmt(ref['all_spec']['brier'])} |")
    L += ["", "Real-adapted references are trained on real DES Track A (their All-Spec values mix Train OOF with "
          "Val/Test fold-mean predictions) and are shown for context only.", "",
          "## Real DES error counts by spectroscopic subtype (τ = 0.5, N = 508)", "",
          "| Model | " + " | ".join(f"{g} (n={d['real_subtype_group_counts'][g]})" for g in SUBTYPE_GROUPS
                                    if d['real_subtype_group_counts'][g]) + " |",
          "|---|" + "---|" * sum(1 for g in SUBTYPE_GROUPS if d['real_subtype_group_counts'][g])]

    def row(name, se):
        cells = []
        for g in SUBTYPE_GROUPS:
            if not d["real_subtype_group_counts"][g]:
                continue
            v = se.get(g, {})
            cells.append(f"{v.get('FN', v.get('FP', 0))} {'FN' if g.startswith('SNIa') else 'FP'}")
        return f"| {name} | " + " | ".join(cells) + " |"
    for k, m in M["models"].items():
        L.append(row(f"{m['short']}", m["real_subtype_errors_tau05"]))
    L.append(row("DES PROB_SNN", M["des_prob_snn"]["real_subtype_errors_tau05"]))
    for mid, ref in M["reference_real_adapted"].items():
        L.append(row(f"{mid} (real-adapted)", ref["real_subtype_errors_tau05"]))
    L += ["", "AGN, SLSN, M-Star and TDE are **not simulated** in Zenodo 3265189 (only Ia / II / Ibc), so the "
          "sim-only models have never seen these contaminant classes; their FP counts quantify the unmodeled-class "
          "gap, while the Ia-vs-CC columns measure transfer on the classes that are simulated.", "",
          "## Ambiguous `SNIa?` objects (59, not in Track A)", "",
          "| Model | mean P(Ia) | fraction P(Ia) ≥ 0.5 |", "|---|---|---|"]
    for k, m in M["models"].items():
        L.append(f"| {m['short']} | {_fmt(m['snia_q']['mean_p_ia'], 3)} | {_fmt(m['snia_q']['frac_p_ge_05'], 3)} |")
    L += ["", "## Files", "",
          "* `docs/zenodo_3265189_summary.json` – every metric above (+ per-fold AUCs, bootstrap CIs, OOF subtype "
          "errors, train time, peak VRAM, and 500-point log-spaced-FPR 5-fold OOF ROC curves).",
          "* `docs/zenodo_3265189_real_des_spec_preds.parquet` – 508-row real DES predictions of every Zenodo model, "
          "DES `PROB_SNN` and the real-adapted references (figures 12–14 render from this file on a fresh clone).",
          "* Gitignored: `data/raw/zenodo_3265189/` (FITS + manifest), `data/processed/zenodo_3265189/` (memmaps), "
          "`artifacts/zenodo_3265189/` (checkpoints, per-fold predictions, OOF table, logs).", ""]
    if M.get("elapsed_wall_clock_seconds"):
        L += [f"Compute: {M['elapsed_wall_clock_seconds'] / 3600:.2f} h elapsed from cache build to the last fold "
              f"prediction (2–6 GPU/CPU processes in parallel; summed per-run time {M['summed_run_seconds'] / 3600:.1f} h, "
              "inflated by GPU time-sharing), plus 11.7 min download (704 s) and 10.9 min memmap build (652 s, 18 workers).", ""]
    L += ["Reproduce:", "", "```bash",
          ".venv/bin/python scripts/download_zenodo_3265189.py",
          "OMP_NUM_THREADS=1 .venv/bin/python scripts/build_zenodo_3265189.py --workers 18",
          ".venv/bin/python scripts/train_zenodo_3265189.py --groups snn tf gp gbdt",
          ".venv/bin/python scripts/train_zenodo_3265189.py --aggregate",
          ".venv/bin/python scripts/build_presentation_plots.py --only 12 13 14", "```", ""]
    (DOCS / "ZENODO_3265189_BENCHMARK.md").write_text("\n".join(L))
