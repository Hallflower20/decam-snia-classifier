#!/usr/bin/env python
"""CLI: Transformer latent ``z`` + XGBoost hybrids, controls and ablations.

Models (Track A, ``phot_only`` unless noted):

* **M4  Scratch Transformer + XGBoost** – 5-fold OOF fine-tuning from random init → XGB on [z | g_obs]
* **M5  Pretrained Transformer + Linear** – fold-model linear heads (OOF on Train, fold-mean on Val/Test, MC-dropout)
* **M6  Pretrained Transformer + XGBoost** – 5-fold OOF fine-tuning from the SSL checkpoint →
  (a) aligned XGB on z_OOF applied to fold-mean z̄, (b) paired (FineTuned_k → XGB_k) ensemble
* **Frozen control** – XGB on frozen SSL z (zero supervised drift)
* **M7  Tabular Summary + XGBoost** – 28 redshift-free features
* Feature ladder (z_only, z_plus_gobs, z_plus_gobs_unc, z_plus_tabular, z_plus_gobs_hostz) and the
  isolated ``phot_plus_hostz`` context ablation (host spec-z + MW E(B-V), 50% train-time z dropout)
* **Track B** – frozen z + g_obs and tabular XGB: binary, 3-class (0/1/2) and ``label_hd_strict``
* Full-Train fine-tuned Transformer for coherent 2-D visualizations (``latents_fulltrain.npz``)
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch

from decam_snia.config import FinetuneConfig, Paths, XGBConfig, free_cuda, get_device, save_config, seed_everything
from decam_snia.data.tracks import track_a_frame, track_b_frame
from decam_snia.evaluation.metrics import binary_metrics
from decam_snia.evaluation.uncertainty import predictive_stats
from decam_snia.features.tabular_features import gobs_features, tabular_features
from decam_snia.io_utils import load_data, save_json, save_predictions, valid_catalog
from decam_snia.training.finetune_transformer import finetune, init_model, run_oof, transformer_outputs
from decam_snia.training.pretrain_transformer import load_transformer, save_transformer
from decam_snia.training.train_xgboost import assemble, feature_names, fit_xgb, host_matrix_xgb, oof_xgb


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pretrained", default="artifacts/transformer_ssl/pretrained_encoder.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--mc-samples", type=int, default=20)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--skip-scratch", action="store_true")
    ap.add_argument("--skip-trackb", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    seed_everything(args.seed)
    P = Paths()
    out = P.artifacts / "transformer_xgb"
    (out / "models").mkdir(parents=True, exist_ok=True)
    dev = get_device()
    print(f"device: {dev}", flush=True)
    t0 = time.time()
    cat, store = load_data(P)
    vcat = valid_catalog(cat)
    idx = {int(s): i for i, s in enumerate(vcat["snid"])}
    lcs_all = store.get_many(vcat["snid"])
    pre_model, scaler, tcfg = load_transformer(P.root / args.pretrained, dev)
    pre_state = {k: v.detach().cpu() for k, v in pre_model.state_dict().items()}
    fcfg = FinetuneConfig(epochs=3 if args.fast else args.epochs, patience=10)
    xcfg = XGBConfig()
    mc = 3 if args.fast else args.mc_samples
    save_config({"finetune": fcfg, "xgb": xcfg}, out / "config.yaml")

    A = {s: track_a_frame(cat, s) for s in ("train", "val", "test")}
    ia = {s: np.array([idx[int(x)] for x in A[s]["snid"]]) for s in A}
    yA = {s: A[s]["y"].to_numpy() for s in A}
    folds = A["train"]["cv_fold"].to_numpy()
    lA = {s: [lcs_all[i] for i in ia[s]] for s in A}

    # ---------------------------------------------------------------- physical features (all objects)
    G = np.stack([gobs_features(lc) for lc in lcs_all])
    T = np.stack([tabular_features(lc) for lc in lcs_all])
    rng = np.random.default_rng(args.seed)
    H_true = host_matrix_xgb(vcat)
    H_drop = host_matrix_xgb(vcat, rng, 0.5)                  # 50% host-z dropout for *training* rows
    rec = pd.read_parquet(out.parent / "transformer_ssl" / "recon_error.parquet").set_index("snid")
    R = rec.loc[vcat["snid"], "recon_err"].to_numpy()
    print(f"features ready ({time.time() - t0:.0f}s)", flush=True)

    summary, ladder = {}, {}

    def metrics_for(p_all, p_oof=None):
        r = {s: binary_metrics(yA[s], p_all[ia[s]]) for s in ("val", "test")}
        if p_oof is not None:
            r["oof_train"] = binary_metrics(yA["train"], p_oof)
        return {s: {k: r[s][k] for k in ("roc_auc", "pr_auc", "purity_at_eff90", "brier", "ece")} for s in r}

    def register(key, p_all, meta, p_oof=None, extra_cols=None):
        df = pd.DataFrame({"snid": vcat["snid"].to_numpy(), "p_ia": p_all})
        df["p_oof"] = np.nan
        if p_oof is not None:
            df.loc[ia["train"], "p_oof"] = p_oof
        for k, v in (extra_cols or {}).items():
            df[k] = v
        save_predictions(key, df, meta, P)
        summary[key] = metrics_for(p_all, p_oof)
        s = summary[key]
        print(f"  {key}: " + "  ".join(f"{k} AUC={v['roc_auc']:.3f} AP={v['pr_auc']:.3f}" for k, v in s.items()), flush=True)

    def xgb_ladder(tag, Z_tr, Z_all, SZ_tr=None, SZ_all=None, kinds=("z_only", "z_plus_gobs")):
        """Aligned XGB on OOF train latents (Z_tr, Track A Train rows) applied to Z_all (fold-mean)."""
        res = {}
        for kind in kinds:
            def build(rows, Z, SZ, host):
                return assemble(kind, z=Z, gobs=G[rows], sigma_z=SZ, recon=R[rows], tab=T[rows], host=host[rows])
            Xtr = build(ia["train"], Z_tr, SZ_tr, H_drop)
            Xv = build(ia["val"], Z_all[ia["val"]], None if SZ_all is None else SZ_all[ia["val"]], H_true)
            Xall = build(np.arange(len(vcat)), Z_all, SZ_all, H_true)
            names = feature_names(kind)
            m = fit_xgb(Xtr, yA["train"], Xv, yA["val"], names, cfg=xcfg, seed=args.seed)
            p_oof = oof_xgb(Xtr, yA["train"], folds, Xv, yA["val"], names, xcfg, args.seed)
            res[kind] = (m, m.predict_ia(Xall), p_oof, Xall)
            ladder[f"{tag}:{kind}"] = metrics_for(res[kind][1], p_oof)
        return res

    # ================================================================= Frozen SSL control
    print("== Frozen pretrained z + XGBoost (zero-drift control)", flush=True)
    fro = transformer_outputs(pre_model, lcs_all, scaler, dev)
    Zf = fro["z"]
    fr = xgb_ladder("frozen", Zf[ia["train"]], Zf, kinds=("z_only", "z_plus_gobs"))
    m, p, p_oof, _ = fr["z_plus_gobs"]
    m.save(out / "models" / "xgb_frozen_z_plus_gobs")
    register("tfx_frozen_xgb", p, {"name": "Pretrained (Frozen) Transformer + XGBoost", "group": "transformer",
                                   "track": "A", "regime": "phot_only", "control": True,
                                   "predictor": {"type": "transformer_xgb", "folds": [args.pretrained],
                                                 "xgb": "artifacts/transformer_xgb/models/xgb_frozen_z_plus_gobs",
                                                 "kind": "z_plus_gobs"}}, p_oof)
    np.save(out / "z_frozen_all.npy", Zf)
    free_cuda()

    # ================================================================= OOF fine-tuning (pretrained, scratch)
    eval_sets = {"val": lA["val"], "test": lA["test"], "all": lcs_all}
    runs = {"pretrained": pre_state} if args.skip_scratch else {"pretrained": pre_state, "scratch": None}
    oof = {}
    for tag, state in runs.items():
        t1 = time.time()
        print(f"== 5-fold OOF fine-tuning ({tag})", flush=True)
        r = run_oof(lA["train"], yA["train"], folds, lA["val"], yA["val"], eval_sets, scaler, tcfg, state, fcfg, dev,
                    args.seed, mc_samples=mc, mc_sets=("val", "test"), verbose=False)
        fold_paths = []
        for k, fm in enumerate(r["models"]):
            pth = out / "models" / f"{tag}_fold{k}.pt"
            save_transformer(fm, scaler, tcfg, pth, {"fold": k, "init": tag})
            fold_paths.append(str(pth.relative_to(P.root)))
        r["fold_paths"] = fold_paths
        r["minutes"] = (time.time() - t1) / 60
        oof[tag] = r
        save_json({"init": tag, "alignment": r["alignment"],
                   "fold_best_val_pr_auc": [h["best_val_pr_auc"] for h in r["hists"]],
                   "fold_epochs": [len(h["epoch"]) for h in r["hists"]]},
                  out / ("latent_alignment.json" if tag == "pretrained" else f"latent_alignment_{tag}.json"))
        print(f"  alignment mean cos={r['alignment']['mean_offdiag']:.3f} min={r['alignment']['min_offdiag']:.3f}"
              f" ({r['minutes']:.1f} min)", flush=True)
        free_cuda()
    np.savez(out / "oof_latents.npz", **{f"{t}_{k}": oof[t][k] for t in oof for k in ("z_oof", "sigma_z_oof", "p_oof")},
             **{f"{t}_z_mean_all": oof[t]["z_mean_all"] for t in oof}, snid_train=A["train"]["snid"].to_numpy(),
             snid_all=vcat["snid"].to_numpy())

    for tag, r in oof.items():
        num = {"pretrained": 6, "scratch": 4}[tag]
        nice = {"pretrained": "Pretrained", "scratch": "Scratch"}[tag]
        # MC σ_z on all objects is only computed for Val/Test; elsewhere use the OOF σ_z for Train
        # rows and NaN otherwise (XGBoost handles missing natively).
        SZ_all = np.full((len(vcat), 64), np.nan, np.float32)
        SZ_all[ia["val"]] = r["sigma_z_mean_val"]
        SZ_all[ia["test"]] = r["sigma_z_mean_test"]
        kinds = ("z_only", "z_plus_gobs", "z_plus_gobs_unc", "z_plus_tabular", "z_plus_gobs_hostz") \
            if tag == "pretrained" else ("z_plus_gobs",)
        lad = xgb_ladder(tag, r["z_oof"], r["z_mean_all"], r["sigma_z_oof"], SZ_all, kinds)
        m, p, p_oof, _ = lad["z_plus_gobs"]
        m.save(out / "models" / f"xgb_{tag}_aligned_z_plus_gobs")
        register(f"tfx_{tag}_xgb", p, {"name": f"{nice} Transformer + XGBoost", "group": "transformer", "track": "A",
                                       "regime": "phot_only", "model_num": num, "headline": True,
                                       "predictor": {"type": "transformer_xgb", "folds": r["fold_paths"],
                                                     "xgb": f"artifacts/transformer_xgb/models/xgb_{tag}_aligned_z_plus_gobs",
                                                     "kind": "z_plus_gobs"}}, p_oof)
        if tag == "pretrained":
            for kind in kinds:
                if kind == "z_plus_gobs":
                    continue
                mk, pk, pko, _ = lad[kind]
                regime = "phot_plus_hostz" if "hostz" in kind else "phot_only"
                register(f"tfx_pretrained_xgb_{kind}", pk, {"name": f"Pretrained Transformer + XGBoost [{kind}]",
                                                            "group": "ablation", "track": "A", "regime": regime}, pko)
            # ---- (b) paired (FineTuned_k -> XGBoost_k) ensemble
            probs, p_oof_pair, xpaths = [], np.zeros(len(yA["train"])), []
            for k in range(len(r["models"])):
                trk = folds != k
                Zk_tr = r["per_fold_train_z"][k]
                Zk_all = r["per_fold"]["all"][k]["z"]
                Xtr = assemble("z_plus_gobs", z=Zk_tr[trk], gobs=G[ia["train"]][trk])
                Xv = assemble("z_plus_gobs", z=Zk_all[ia["val"]], gobs=G[ia["val"]])
                mk = fit_xgb(Xtr, yA["train"][trk], Xv, yA["val"], feature_names("z_plus_gobs"), cfg=xcfg, seed=args.seed)
                xp = out / "models" / f"xgb_pretrained_paired_fold{k}"
                mk.save(xp)
                xpaths.append(str(xp.relative_to(P.root)))
                probs.append(mk.predict_ia(assemble("z_plus_gobs", z=Zk_all, gobs=G)))
                p_oof_pair[~trk] = mk.predict_ia(assemble("z_plus_gobs", z=Zk_tr[~trk], gobs=G[ia["train"]][~trk]))
            register("tfx_pretrained_xgb_paired", np.mean(probs, 0),
                     {"name": "Pretrained Transformer + XGBoost (paired 5-fold ensemble)", "group": "transformer",
                      "track": "A", "regime": "phot_only",
                      "predictor": {"type": "transformer_xgb_paired", "folds": r["fold_paths"], "xgbs": xpaths,
                                    "kind": "z_plus_gobs"}}, p_oof_pair)
            # ---- M5: linear head (fold-mean probabilities; MC-dropout on Val/Test)
            extra = {}
            p_lin = r["p_mean_all"].copy()
            stats_cols = {c: np.full(len(vcat), np.nan) for c in ("p_std", "entropy", "mi")}
            for s in ("val", "test"):
                st = predictive_stats(r[f"mc_samples_{s}"])
                p_lin[ia[s]] = st["p_mean"]
                stats_cols["p_std"][ia[s]] = st["p_std"]
                stats_cols["entropy"][ia[s]] = st["entropy"]
                stats_cols["mi"][ia[s]] = st["mi"]
            for idxs, samp in r["mc_oof"]:
                if samp is None:
                    continue
                st = predictive_stats(samp)
                rows = ia["train"][idxs]
                for c in ("p_std", "entropy", "mi"):
                    stats_cols[c][rows] = st[{"p_std": "p_std", "entropy": "entropy", "mi": "mi"}[c]]
            extra.update(stats_cols)
            register("tfx_pretrained_linear", p_lin, {"name": "Pretrained Transformer + Linear", "group": "transformer",
                                                      "track": "A", "regime": "phot_only", "model_num": 5, "headline": True,
                                                      "uncertainty": True,
                                                      "predictor": {"type": "transformer_linear", "folds": r["fold_paths"]}},
                     r["p_oof"], extra)
        else:
            register("tfx_scratch_linear", r["p_mean_all"], {"name": "Scratch Transformer + Linear", "group": "ablation",
                                                             "track": "A", "regime": "phot_only",
                                                             "predictor": {"type": "transformer_linear",
                                                                           "folds": r["fold_paths"]}}, r["p_oof"])
        # free fold models
        r["models"] = []
        free_cuda()

    # ================================================================= M7 tabular XGB (+ host-z)
    print("== Tabular summary + XGBoost", flush=True)
    for kind, key, name, regime in (("tabular", "tab_xgb", "Tabular Summary + XGBoost", "phot_only"),
                                    ("tabular_hostz", "tab_xgb_hostz", "Tabular Summary + XGBoost + host-z", "phot_plus_hostz")):
        Xtr = assemble(kind, tab=T[ia["train"]], host=H_drop[ia["train"]])
        Xv = assemble(kind, tab=T[ia["val"]], host=H_true[ia["val"]])
        Xall = assemble(kind, tab=T, host=H_true)
        names = feature_names(kind)
        m = fit_xgb(Xtr, yA["train"], Xv, yA["val"], names, cfg=xcfg, seed=args.seed)
        m.save(out / "models" / f"xgb_{kind}")
        p_oof = oof_xgb(Xtr, yA["train"], folds, Xv, yA["val"], names, xcfg, args.seed)
        meta = {"name": name, "group": "tabular" if kind == "tabular" else "ablation", "track": "A", "regime": regime}
        if kind == "tabular":
            meta.update(model_num=7, headline=True,
                        predictor={"type": "tabular_xgb", "xgb": f"artifacts/transformer_xgb/models/xgb_{kind}", "kind": kind})
        register(key, m.predict_ia(Xall), meta, p_oof)

    # ================================================================= Track B (frozen z + g_obs, tabular)
    if not args.skip_trackb:
        Bval = track_b_frame(cat, "val")
        ibv = np.array([idx[int(x)] for x in Bval["snid"]])
        for label_col in ("label", "label_hd_strict"):
            B = track_b_frame(cat, "train", label_col)
            ib = np.array([idx[int(x)] for x in B["snid"]])
            suffix = "" if label_col == "label" else "_hdstrict"
            for feat, fkey, fname in (("z_plus_gobs", "tfx_frozen", "Frozen Transformer + XGBoost"),
                                      ("tabular", "tab", "Tabular + XGBoost")):
                def X(rows):
                    return assemble(feat, z=Zf[rows], gobs=G[rows], tab=T[rows])
                names = feature_names(feat)
                heads = ("binary", "3class") if label_col == "label" else ("binary",)
                for head in heads:
                    print(f"== Track B {label_col} {head} {fkey}", flush=True)
                    w = B["weight"].to_numpy()
                    if head == "binary":
                        y = B["y_bin"].to_numpy()
                        from decam_snia.data.tracks import class_balanced
                        m = fit_xgb(X(ib), y, X(ia["val"]), yA["val"], names, 2, class_balanced(w, y), xcfg, args.seed)
                        p = m.predict_ia(X(np.arange(len(vcat))))
                        extra = {}
                    else:
                        y3 = B["y3"].to_numpy()
                        from decam_snia.data.tracks import class_balanced
                        from decam_snia.models.xgboost_hybrid import XGBoostClassifierWrapper
                        m = XGBoostClassifierWrapper(3, xcfg, names, args.seed)
                        m.fit(X(ib), y3, X(ibv), Bval["y3"].to_numpy(), sample_weight=class_balanced(w, y3),
                              val_weight=Bval["weight"].to_numpy())
                        P3 = m.predict_proba(X(np.arange(len(vcat))))
                        p = P3[:, 1:].sum(1)
                        extra = {f"p3_{c}": P3[:, c] for c in range(3)}
                    key = f"{fkey}_xgb_trackB_{head}{suffix}"
                    m.save(out / "models" / f"xgb_{key}")
                    register(key, p, {"name": f"{fname} (Track B {head}{suffix})", "group": "trackB", "track": "B",
                                      "head": head, "label_col": label_col, "regime": "phot_only"}, None, extra)

    # ================================================================= Full-Train fine-tuned model (visualization)
    print("== Full-Train fine-tuned Transformer (visualization)", flush=True)
    fm = init_model(tcfg, pre_state, 2, args.seed, fcfg.dropout)
    fm, h = finetune(fm, lA["train"], yA["train"], lA["val"], yA["val"], scaler, fcfg, dev, seed=args.seed)
    save_transformer(fm, scaler, tcfg, out / "models" / "pretrained_fulltrain.pt", {"best_val_pr_auc": h["best_val_pr_auc"]})
    full = transformer_outputs(fm, lcs_all, scaler, dev)
    np.savez(out / "latents_fulltrain.npz", z=full["z"], p_ia=full["p_ia"], snid=vcat["snid"].to_numpy(),
             z_frozen=Zf)
    save_json(summary, out / "summary.json")
    save_json(ladder, out / "feature_ladder.json")
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
