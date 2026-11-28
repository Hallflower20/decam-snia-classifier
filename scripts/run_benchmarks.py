#!/usr/bin/env python
"""CLI: complete 11-model benchmark + ablations + early-epoch + OOD + calibration + figures.

Reads ``artifacts/predictions/`` (written by the three training scripts, plus the Round 3/4 flagship
predictions registered by ``scripts/register_round_models.py``) and produces:

* ``artifacts/benchmarks/summary.csv``      – headline M1–M11 + DES references (Track A Test w/ 95% CIs + OOF Train
                                              + paired ΔROC-AUC vs DES ``prob_snn_main``)
* ``artifacts/benchmarks/summary_all.csv``  – every registered model (ablations, Track B, sim→real)
* ``artifacts/benchmarks/early_epoch.csv``  – causal + peak-relative prefix truncation (recomputed features)
* ``artifacts/benchmarks/metrics.json``     – full nested results (strata, calibration, OOD, 3-class, concordance, SNIa?)
* ``artifacts/benchmarks/figures/*.png``
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from decam_snia.config import Paths, free_cuda, get_device
from decam_snia.evaluation.benchmarks import Evaluator, flatten_row, load_predictor
from decam_snia.evaluation.early_epoch import evaluate_early_epoch, horizons
from decam_snia.evaluation.metrics import brier, ece, paired_bootstrap_delta_auc, tune_threshold_f1
from decam_snia.io_utils import load_data, load_json, load_predictions, load_registry, save_json
from decam_snia import plotting as PL

SHORT = {1: "M1 SNN Baseline", 2: "M2 SNN MC-Dropout", 3: "M3 SNN BBB", 4: "M4 Scratch TF+XGB",
         5: "M5 Pretrained TF+Linear", 6: "M6 Pretrained TF+XGB", 7: "M7 Tabular XGB",
         8: "M8 GP+Sim5 Hybrid (lc_only)", 9: "M9 GP+Sim5 Hybrid (phot_all)",
         10: "M10 3-Arch GP-Neural (phot_all)", 11: "M11 GP+Sim5 Hybrid (des_matched)"}
DELTA_REF = "prob_snn_main"
SPLIT_OF = {"oof_train": ("train", "p_oof"), "val": ("val", "p_ia"), "test": ("test", "p_ia")}


def paired_vs_des(ev: Evaluator, pred: pd.DataFrame, n_boot: int = 2000) -> dict:
    """Paired stratified bootstrap ΔROC-AUC(model − DES ``prob_snn_main``) on common SNIDs, per split."""
    out = {}
    for name, (split, col) in SPLIT_OF.items():
        if col not in pred:
            continue
        p = ev.p(pred, split, col)
        q = ev.A[split][DELTA_REF].to_numpy(np.float64)
        if np.isfinite(p).sum() >= 10:
            out[name] = paired_bootstrap_delta_auc(ev.A[split]["y"].to_numpy(), p, q, n_boot=n_boot, seed=42)
    return out


def round_calibrated(ev: Evaluator, pred: pd.DataFrame) -> dict:
    """Brier/ECE of the Round 3/4 per-fold ``reg_zplatt`` calibrated column (the values in ``round_{3,4}.json``)."""
    out = {}
    for name, (split, _) in SPLIT_OF.items():
        p = ev.p(pred, split, "p_ia_calibrated")
        y = ev.A[split]["y"].to_numpy()
        out[name] = {"brier": float(brier(y, p)), "ece": float(ece(y, p))}
    return out


def check_round_json(key: str, meta: dict, res: dict, rc: dict, tol: float = 6e-6) -> None:
    """Every Round 3/4 entry must reproduce the AUCs and calibrated Brier stored in ``round_{3,4}.json``."""
    for js, ref in meta["round_json_metrics"].items():
        got = res["oof_train"]["roc_auc"] if js == "oof_train" else res[js]["roc_auc"]
        assert abs(got - ref["roc_auc"]) < tol, (key, js, got, ref["roc_auc"])
        assert abs(rc[js]["brier"] - ref["brier_calibrated"]) < tol, (key, js, rc[js]["brier"], ref["brier_calibrated"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--skip-early", action="store_true")
    ap.add_argument("--no-tsne", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    P = Paths()
    out = P.artifacts / "benchmarks"
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    PL.set_style()
    cat, store = load_data(P)
    reg = load_registry(P)
    ev = Evaluator(cat, args.n_boot)
    preds = {k: load_predictions(k, P) for k in reg}
    rec_path = P.artifacts / "transformer_ssl" / "recon_error.parquet"
    recon = pd.read_parquet(rec_path).set_index("snid")["recon_err"] if rec_path.exists() else None

    # ------------------------------------------------------------------ evaluate every model
    results, rows = {}, []
    for key, meta in reg.items():
        res = ev.evaluate(preds[key])
        res["meta"] = meta
        is_round = meta.get("group") in ("round3", "round4")
        # Round 3/4 files cover only the 508 Track A objects (no SNIa? predictions) → skip that diagnostic
        res["ambiguous_snia"] = None if is_round else ev.ambiguous_snia(preds[key])
        res["concordance"] = ev.concordance(preds[key])
        tc = ev.three_class(preds[key])
        if tc:
            res["three_class"] = tc
        if any(c in preds[key] for c in ("entropy", "mi")):
            res["ood"] = ev.ood(preds[key])
        extra = {"group": meta.get("group"), "track": meta.get("track"), "regime": meta.get("regime"),
                 "model_num": meta.get("model_num")}
        if meta.get("headline") or is_round:
            res["paired_vs_prob_snn_main"] = paired_vs_des(ev, preds[key])
            for js, d in res["paired_vs_prob_snn_main"].items():
                pre = "oof" if js == "oof_train" else js
                extra.update({f"{pre}_dauc_vs_snn_main": d["delta"], f"{pre}_dauc_vs_snn_main_lo": d["lo"],
                              f"{pre}_dauc_vs_snn_main_hi": d["hi"], f"{pre}_dauc_vs_snn_main_n": d["n"]})
        if is_round:
            rc = round_calibrated(ev, preds[key])
            check_round_json(key, meta, res, rc)
            res["round_calibrated"] = rc
            extra["selection"] = meta.get("selection")
            for js, d in rc.items():
                pre = "oof" if js == "oof_train" else js
                extra[f"{pre}_brier_roundcal"], extra[f"{pre}_ece_roundcal"] = d["brier"], d["ece"]
        results[key] = res
        rows.append(flatten_row(meta["name"], key, res, extra))
    allt = pd.DataFrame(rows)
    des = ev.des_reference_rows()
    for col, r in des.items():
        row = {"model": r["name"], "key": col, "group": "DES reference", "track": "ref", "regime": "sim-trained"}
        for m in ("roc_auc", "pr_auc", "purity_at_eff90", "purity_at_eff95", "f1_tau05", "brier", "ece"):
            row[f"test_{m}"] = r.get("test", {}).get(m)
            row[f"val_{m}"] = r.get("val", {}).get(m)
        row["test_coverage"] = r.get("test", {}).get("coverage")
        row["test_eff_at_0.5_covered_ia"] = r.get("test", {}).get("efficiency_at_0.5_on_covered_ia")
        rows.append(row)
    allt = pd.DataFrame(rows)
    allt.to_csv(out / "summary_all.csv", index=False)
    head = allt[allt["model_num"].notna()].sort_values("model_num")
    head = pd.concat([head, allt[allt["group"] == "DES reference"]])
    cols = list(dict.fromkeys(
        ["model", "key", "model_num", "test_coverage", "test_eff_at_0.5_covered_ia"]
        + [c for c in allt.columns if c.startswith(("test_", "oof_"))]
        + ["val_roc_auc", "val_pr_auc", "val_brier_roundcal"]
        + [c for c in allt.columns if c.startswith("val_dauc_")]
        + ["tau_star", "selection"]
    ))
    head[[c for c in cols if c in head]].to_csv(out / "summary.csv", index=False)
    print(head[["model", "val_roc_auc", "test_roc_auc", "test_pr_auc", "test_purity_at_eff90", "test_f1_tau_star",
                "test_brier", "test_ece", "oof_roc_auc", "oof_pr_auc", "test_dauc_vs_snn_main"]].to_string(index=False),
          flush=True)

    # recon-error OOD (model independent, zero labels)
    ood_recon = ev.ood(pd.DataFrame({"snid": recon.index, "p_ia": 0.0}), {"ssl_recon_err": recon}) if recon is not None else None
    sim = P.artifacts / "supernnova" / "sim_transfer.json"
    metrics = {"models": results, "des_references": des, "ood_ssl_recon_error": ood_recon,
               "sim_transfer": load_json(sim) if sim.exists() else None,
               "track_a_counts": {s: {"n": int(len(ev.A[s])), "n_ia": int(ev.A[s]["y"].sum())} for s in ev.A},
               "paired_delta_auc_vs_prob_snn_main": {
                   k: {"model": SHORT.get(r["meta"].get("model_num")) or r["meta"]["name"], **r["paired_vs_prob_snn_main"]}
                   for k, r in results.items() if "paired_vs_prob_snn_main" in r},
               "headline_selection": {SHORT[m["model_num"]]: m.get("selection", "M1-M7 controlled baseline")
                                      for m in reg.values() if m.get("headline")}}
    for f in ("latent_alignment.json", "latent_alignment_scratch.json", "feature_ladder.json"):
        p = P.artifacts / "transformer_xgb" / f
        if p.exists():
            metrics[f.replace(".json", "")] = load_json(p)

    # ------------------------------------------------------------------ early-epoch (headline models with a predictor)
    headline_early = {k: m for k, m in reg.items() if m.get("headline") and m.get("predictor")}
    headline_early = dict(sorted(headline_early.items(), key=lambda kv: kv[1]["model_num"]))
    # all headline models (M1–M11; M8–M11 are prediction-only: no predictor, so no early-epoch re-featurization)
    headline_all = dict(sorted({k: m for k, m in reg.items() if m.get("headline")}.items(),
                               key=lambda kv: kv[1]["model_num"]))
    if not args.skip_early:
        dev = get_device()
        T = ev.A["test"]
        yt = T["y"].to_numpy()
        ee = []
        for key, meta in headline_early.items():
            t1 = time.time()
            fn = load_predictor(meta, P, dev)
            tau = results[key]["tau_star"]
            df = evaluate_early_epoch(fn, store, T, yt, tau, 2, horizons())
            df.insert(0, "model", SHORT[meta["model_num"]])
            df.insert(1, "key", key)
            ee.append(df)
            print(f"early-epoch {key}: {time.time() - t1:.0f}s", flush=True)
            del fn
            free_cuda()
        ee = pd.concat(ee)
        ee.to_csv(out / "early_epoch.csv", index=False)
        metrics["early_epoch"] = ee.to_dict(orient="records")
        fig, _ = PL.plot_early_epoch(ee, "roc_auc")
        PL.savefig(fig, fig_dir / "early_epoch_roc_auc.png")
        fig, _ = PL.plot_early_epoch(ee, "pr_auc")
        PL.savefig(fig, fig_dir / "early_epoch_pr_auc.png")
    save_json(metrics, out / "metrics.json")

    # ------------------------------------------------------------------ figures
    import matplotlib.pyplot as plt

    yt = ev.A["test"]["y"].to_numpy()
    yo = ev.A["train"]["y"].to_numpy()
    hp = {SHORT[m["model_num"]]: ev.p(preds[k], "test") for k, m in headline_all.items()}
    for col in ("prob_snn_main", "prob_snn_noz_ens"):
        q = ev.A["test"][col].to_numpy(np.float64)
        if np.isfinite(q).all():
            hp[f"DES {col}"] = q
    fig, _ = PL.plot_roc_pr(yt, hp, title_suffix=" — Track A spec Test (n=%d)" % len(yt))
    PL.savefig(fig, fig_dir / "roc_pr_test.png")
    hpo = {SHORT[m["model_num"]]: ev.p(preds[k], "train", "p_oof") for k, m in headline_all.items()}
    fig, _ = PL.plot_roc_pr(yo, hpo, title_suffix=" — 5-fold OOF Train (n=%d)" % len(yo))
    PL.savefig(fig, fig_dir / "roc_pr_oof_train.png")
    fig, _ = PL.plot_reliability(yt, {k: v for k, v in hp.items() if not k.startswith("DES")})
    PL.savefig(fig, fig_dir / "reliability_test.png")
    fig, _ = PL.plot_reliability(yo, hpo)
    fig.axes[0].set_title("Reliability diagram — OOF Train")
    PL.savefig(fig, fig_dir / "reliability_oof_train.png")
    plt.close("all")
    ht = head[head["model_num"].notna()].copy()
    ht["model"] = ht["model_num"].map(lambda n: SHORT[int(n)])
    for m in ("roc_auc", "pr_auc", "purity_at_eff90"):
        fig, _ = PL.plot_metric_forest(ht, f"test_{m}")
        PL.savefig(fig, fig_dir / f"forest_test_{m}.png")
    sd = []
    for _, r in ht.iterrows():
        for tier in ("shallow", "deep"):
            sd.append({"model": r["model"], "tier": tier, "ROC-AUC": r.get(f"test_roc_auc_{tier}")})
    fig, ax = plt.subplots(figsize=(max(8.0, 1.05 * len(ht)), 4.4))
    PL.plot_grouped_bars(pd.DataFrame(sd), "model", "tier", "ROC-AUC", ax=ax, title="Shallow vs deep fields (Test)")
    ax.set_ylim(0.5, 1.0)
    PL.savefig(fig, fig_dir / "shallow_vs_deep_test.png")
    plt.close("all")

    # uncertainty by spectroscopic group (Val+Test)
    c = cat[cat["split"].isin(["val", "test"]) & cat["has_valid_lc"]].copy()
    c["group"] = c["spec_subtype_group"]
    unc_keys = [k for k, m in headline_early.items() if m.get("uncertainty")]
    if unc_keys:
        fig, axes = plt.subplots(len(unc_keys), 2, figsize=(13, 3.6 * len(unc_keys)), squeeze=False)
        for j, k in enumerate(unc_keys):
            d = preds[k].set_index("snid").reindex(c["snid"])
            cc = c.assign(entropy=d["entropy"].to_numpy(), mi=d["mi"].to_numpy())
            cc = pd.concat([cc[cc["group"] != "Untyped"], cc[cc["group"] == "Untyped"].sample(300, random_state=0)])
            for ax, v in zip(axes[j], ("entropy", "mi")):
                PL.plot_uncertainty_by_group(cc, v, ax=ax)
                ax.set_title(f"{SHORT[reg[k]['model_num']]} — {v}")
        fig.tight_layout()
        PL.savefig(fig, fig_dir / "uncertainty_by_group.png")
        plt.close("all")
    if recon is not None:
        cc = c.assign(recon_err=recon.reindex(c["snid"]).to_numpy())
        cc = pd.concat([cc[cc["group"] != "Untyped"], cc[cc["group"] == "Untyped"].sample(300, random_state=0)])
        fig, _ = PL.plot_uncertainty_by_group(cc, "recon_err")
        fig.axes[0].set_title("SSL masked-reconstruction error by class (zero-label anomaly score)")
        PL.savefig(fig, fig_dir / "ssl_recon_error_by_group.png")

    # 3-class confusion matrices
    tcs = {k: r["three_class"] for k, r in results.items() if "three_class" in r}
    if tcs:
        fig, axes = plt.subplots(1, len(tcs), figsize=(4.8 * len(tcs), 4), squeeze=False)
        for ax, (k, r) in zip(axes[0], tcs.items()):
            PL.plot_confusion(r["confusion"], ax=ax, title=f"{k}\nmacro-F1={r['macro_f1']:.3f}")
        fig.tight_layout()
        PL.savefig(fig, fig_dir / "trackB_3class_confusion.png")

    # concordance scatter (M6 & M1 vs Möller+24 no-z and DES SNN) on all Test objects
    ct = cat[(cat["split"] == "test") & cat["has_valid_lc"]]
    sc_keys = [k for k in ("tfx_pretrained_xgb", "snn_baseline_trackA", "snn_baseline_trackB_binary") if k in preds]
    if sc_keys:
        fig, axes = plt.subplots(len(sc_keys), 2, figsize=(10, 4.2 * len(sc_keys)), squeeze=False)
        for j, k in enumerate(sc_keys):
            p = preds[k].set_index("snid").reindex(ct["snid"])["p_ia"].to_numpy()
            for ax, col in zip(axes[j], ("prob_snn_noz_ens", "prob_snn_main")):
                q = ct[col].to_numpy()
                ok = np.isfinite(q)
                ax.scatter(q[ok], p[ok], s=4, alpha=0.4, c=ct["label"].to_numpy()[ok], cmap="viridis")
                r = results[k]["concordance"].get(col, {})
                ax.set(xlabel=col, ylabel=f"{k} P(Ia)",
                       title=f"n={r.get('n')} Spearman={r.get('spearman', np.nan):.2f} agree@0.5={r.get('agree_at_0.5', np.nan):.2f}")
        fig.tight_layout()
        PL.savefig(fig, fig_dir / "des_concordance_scatter.png")
        plt.close("all")

    # TreeSHAP for M6 and M7 on Test
    try:
        _shap_figures(P, cat, store, fig_dir, metrics)
    except Exception as e:  # pragma: no cover - figures are best-effort
        print("SHAP figure failed:", e)
    try:
        _latent_figures(P, cat, fig_dir, tsne=not args.no_tsne)
    except Exception as e:  # pragma: no cover
        print("latent figure failed:", e)
    try:
        hist = {}
        for k in ("snn_baseline_trackA", "snn_mcdropout_trackA", "snn_bbb_trackA"):
            p = P.artifacts / "supernnova" / "histories" / f"{k}.json"
            if p.exists():
                hist[k] = load_json(p)
        if hist:
            fig, _ = PL.plot_training_curves(hist, ("loss", "ce", "val_pr_auc"))
            PL.savefig(fig, fig_dir / "supernnova_training_curves.png")
        p = P.artifacts / "transformer_ssl" / "history.json"
        if p.exists():
            h = load_json(p)
            fig, _ = PL.plot_training_curves({"SSL": h}, ("train_loss", "holdout_loss"))
            PL.savefig(fig, fig_dir / "ssl_training_curve.png")
        lad = metrics.get("feature_ladder")
        if lad:
            d = pd.DataFrame([{"config": k, "split": s, "PR-AUC": v[s]["pr_auc"]} for k, v in lad.items() for s in v])
            fig, _ = PL.plot_grouped_bars(d, "config", "split", "PR-AUC", title="z feature ladder (XGBoost)")
            PL.savefig(fig, fig_dir / "feature_ladder.png")
    except Exception as e:  # pragma: no cover
        print("curve figure failed:", e)
    plt.close("all")
    save_json(metrics, out / "metrics.json")
    print(f"benchmarks done in {(time.time() - t0) / 60:.1f} min → {out}", flush=True)
    return 0


def _shap_figures(P, cat, store, fig_dir, metrics):
    from decam_snia.data.tracks import track_a_frame
    from decam_snia.features.tabular_features import gobs_features, tabular_features
    from decam_snia.models.xgboost_hybrid import XGBoostClassifierWrapper
    from decam_snia.training.train_xgboost import assemble, feature_names

    tx = P.artifacts / "transformer_xgb"
    lat = np.load(tx / "oof_latents.npz")
    snid_all = lat["snid_all"]
    pos = {int(s): i for i, s in enumerate(snid_all)}
    T = track_a_frame(cat, "test")
    ii = np.array([pos[int(s)] for s in T["snid"]])
    lcs = store.get_many(T["snid"])
    G = np.stack([gobs_features(lc) for lc in lcs])
    Tab = np.stack([tabular_features(lc) for lc in lcs])
    out = {}
    for key, kind, X in (("xgb_pretrained_aligned_z_plus_gobs", "z_plus_gobs",
                          assemble("z_plus_gobs", z=lat["pretrained_z_mean_all"][ii], gobs=G)),
                         ("xgb_tabular", "tabular", assemble("tabular", tab=Tab))):
        m = XGBoostClassifierWrapper.load(tx / "models" / key)
        sv = m.shap_values(X)
        names = feature_names(kind)
        imp = np.abs(sv[:, :-1]).mean(0)
        out[key] = {"top": [(names[j], float(imp[j])) for j in np.argsort(imp)[::-1][:15]],
                    "share_latent": float(imp[[n.startswith("z") for n in names]].sum() / imp.sum()) if kind != "tabular" else 0.0}
        fig, _ = PL.plot_shap_bar(sv, names, 20, title=f"Mean |TreeSHAP| — {key} (Test)")
        PL.savefig(fig, fig_dir / f"shap_bar_{kind}.png")
        fig, _ = PL.plot_shap_beeswarm(sv, X, names, 15)
        PL.savefig(fig, fig_dir / f"shap_beeswarm_{kind}.png")
    metrics["treeshap"] = out


def _latent_figures(P, cat, fig_dir, tsne=True):
    from sklearn.decomposition import PCA

    z = np.load(P.artifacts / "transformer_xgb" / "latents_fulltrain.npz")
    c = cat.set_index("snid").reindex(z["snid"])
    grp = c["spec_subtype_group"].to_numpy()
    rng = np.random.default_rng(0)
    keep = (grp != "Untyped") | (rng.random(len(grp)) < 0.12)
    import matplotlib.pyplot as plt

    for name, Z in (("finetuned", z["z"]), ("frozen_ssl", z["z_frozen"])):
        E = PCA(2, random_state=0).fit_transform(Z[keep])
        ncol = 2 if tsne else 1
        fig, axes = plt.subplots(1, ncol, figsize=(6.5 * ncol, 5.5), squeeze=False)
        PL.plot_embedding_2d(E, grp[keep], axes[0][0], f"PCA of z ({name})")
        if tsne:
            from sklearn.manifold import TSNE

            E2 = TSNE(2, random_state=0, init="pca", perplexity=30).fit_transform(Z[keep])
            PL.plot_embedding_2d(E2, grp[keep], axes[0][1], f"t-SNE of z ({name})")
        fig.tight_layout()
        PL.savefig(fig, fig_dir / f"latent_2d_{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
