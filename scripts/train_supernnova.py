#!/usr/bin/env python
"""CLI: train the SuperNNova recreation (Baseline BiGRU, MC-Dropout BiGRU, Bayes-by-Backprop BiGRU).

Runs (all photometry-only unless stated):

* **Track A** (spec truth): 5-fold OOF Train predictions + full-Train model for each variant.
* **Track A ablations**: ``global`` normalization; ``phot_plus_hostz`` (host spec-z + MW E(B-V),
  50% redshift dropout during training).
* **Track B**: binary (Ia = {1, 2}) for all variants, 3-class (0/1/2) and ``label_hd_strict`` for the
  baseline, all early-stopped on the spectroscopic Val split.
* **Sim → Real**: Baseline / MC-Dropout trained on the DES SNANA simulation sample and evaluated on the
  real spectroscopic Val/Test sets (+ real-trained → sim holdout).

Outputs: ``artifacts/supernnova/{models,histories}/`` and ``artifacts/predictions/snn_*.parquet``.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from decam_snia.config import Paths, RNNConfig, free_cuda, get_device, save_config, seed_everything
from decam_snia.data.store import load_sim_sample
from decam_snia.data.tracks import track_a_frame, track_b_frame
from decam_snia.evaluation.metrics import binary_metrics
from decam_snia.features.supernnova_features import SuperNNovaFeaturizer, host_context
from decam_snia.io_utils import load_data, save_json, save_predictions, valid_catalog
from decam_snia.training.train_rnn import RNNPredictor, featurize, predict_rnn, train_rnn

VARIANT_NAMES = {"baseline": "SuperNNova Baseline BiGRU", "mcdropout": "SuperNNova MC-Dropout BiGRU",
                 "bbb": "SuperNNova BBB BiGRU"}


def mc_subset(vcat: pd.DataFrame) -> np.ndarray:
    """Objects that get T=50 MC passes: all Val/Test, spec Train, ambiguous spec."""
    spec = vcat["is_spec_ia"] | vcat["is_spec_non_ia"] | vcat["is_ambiguous_spec"]
    return ((vcat["split"] != "train") | spec).to_numpy()


def predict_all(model, X_all, vcat, n_mc: int, variant: str) -> pd.DataFrame:
    det = predict_rnn(model, X_all)
    df = pd.DataFrame({"snid": vcat["snid"].to_numpy(), "p_det": det["p_mean"]})
    if "p3" in det:
        for c in range(3):
            df[f"p3_{c}"] = det["p3"][:, c]
    df["p_ia"] = df["p_det"]
    if variant != "baseline" and n_mc:
        sub = np.flatnonzero(mc_subset(vcat))
        r = predict_rnn(model, [X_all[i] for i in sub], n_samples=n_mc)
        for k in ("p_std", "entropy", "mi"):
            df[k] = np.nan
            df.loc[sub, k] = r[k]
        df.loc[sub, "p_ia"] = r["p_mean"]
    else:
        p = df["p_det"].to_numpy().clip(1e-12, 1 - 1e-12)
        df["entropy"] = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["baseline", "mcdropout", "bbb"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--epochs-trackb", type=int, default=30)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--mc-samples", type=int, default=50)
    ap.add_argument("--skip-oof", action="store_true")
    ap.add_argument("--skip-ablations", action="store_true")
    ap.add_argument("--skip-trackb", action="store_true")
    ap.add_argument("--skip-sim", action="store_true")
    ap.add_argument("--fast", action="store_true", help="tiny smoke run (few epochs)")
    ap.add_argument("--bbb-kl-beta", type=float, default=0.1,
                    help="ELBO KL weight for Track A headline BBB (0.1 = tempered M3; 1.0 = exact ELBO)")
    ap.add_argument("--bbb-kl-beta-trackb", type=float, default=1.0,
                    help="ELBO KL weight for Track B BBB (1.0 = exact ELBO)")
    ap.add_argument("--key-suffix", default="", help="suffix appended to Track A model keys (ablations)")
    ap.add_argument("--only-trackA", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.fast:
        args.epochs, args.epochs_trackb, args.patience, args.mc_samples = 5, 2, 3, 5

    seed_everything(args.seed)
    P = Paths()
    out = P.artifacts / "supernnova"
    (out / "models").mkdir(parents=True, exist_ok=True)
    dev = get_device()
    print(f"device: {dev}", flush=True)
    cat, store = load_data(P)
    vcat = valid_catalog(cat)
    lcs_all = store.get_many(vcat["snid"])
    idx = {int(s): i for i, s in enumerate(vcat["snid"])}
    tr_mask = (vcat["split"] == "train").to_numpy()
    cfg = RNNConfig(kl_beta=args.bbb_kl_beta)
    cfg_trackb = RNNConfig(kl_beta=args.bbb_kl_beta_trackb)
    save_config(cfg, out / f"rnn_config{args.key_suffix}.yaml")
    if args.only_trackA:
        args.skip_ablations = args.skip_trackb = args.skip_sim = True

    t0 = time.time()
    fz = SuperNNovaFeaturizer("cosmo_quantile").fit([lcs_all[i] for i in np.flatnonzero(tr_mask)])
    X_all = featurize(fz, lcs_all)
    print(f"featurized {len(X_all)} LCs in {time.time() - t0:.1f}s (D={X_all[0].shape[1]})", flush=True)

    A = {s: track_a_frame(cat, s) for s in ("train", "val", "test")}
    ia = {s: np.array([idx[int(x)] for x in A[s]["snid"]]) for s in A}
    yA = {s: A[s]["y"].to_numpy() for s in A}
    folds = A["train"]["cv_fold"].to_numpy()
    summary = {}

    def sel(X, s):
        return [X[i] for i in ia[s]]

    def report(key, df):
        d = df.set_index("snid")
        r = {s: binary_metrics(yA[s], d.loc[A[s]["snid"], "p_ia"].to_numpy()) for s in ("val", "test")}
        if "p_oof" in d:
            m = d.loc[A["train"]["snid"], "p_oof"].to_numpy()
            if np.isfinite(m).all():
                r["oof_train"] = binary_metrics(yA["train"], m)
        summary[key] = {s: {k: r[s][k] for k in ("roc_auc", "pr_auc", "brier", "ece")} for s in r}
        print(f"  {key}: " + "  ".join(f"{s} AUC={r[s]['roc_auc']:.3f} AP={r[s]['pr_auc']:.3f}" for s in r), flush=True)

    # ------------------------------------------------------------------ Track A
    for v in args.variants:
        t1 = time.time()
        print(f"== Track A {v}", flush=True)
        p_oof = np.full(len(yA["train"]), np.nan)
        if not args.skip_oof:
            for k in range(5):
                trk = folds != k
                Xtr = [X_all[i] for i in ia["train"][trk]]
                m, _ = train_rnn(v, Xtr, yA["train"][trk], sel(X_all, "val"), yA["val"], cfg, device=dev,
                                 epochs=args.epochs, patience=args.patience, seed=args.seed + k)
                p_oof[~trk] = predict_rnn(m, [X_all[i] for i in ia["train"][~trk]],
                                          n_samples=args.mc_samples if v != "baseline" else None)["p_mean"]
                del m
                free_cuda()
        model, hist = train_rnn(v, sel(X_all, "train"), yA["train"], sel(X_all, "val"), yA["val"], cfg, device=dev,
                                epochs=args.epochs, patience=args.patience, seed=args.seed)
        key = f"snn_{v}_trackA{args.key_suffix}"
        ck = out / "models" / f"{key}.pt"
        RNNPredictor(v, fz, model, model.cfg).save(ck)
        save_json(hist, out / "histories" / f"{key}.json")
        df = predict_all(model, X_all, vcat, args.mc_samples, v)
        df["p_oof"] = np.nan
        df.loc[ia["train"], "p_oof"] = p_oof
        meta = {"name": VARIANT_NAMES[v], "group": "supernnova", "model_num": {"baseline": 1, "mcdropout": 2, "bbb": 3}[v],
                "headline": True}
        if args.key_suffix:
            meta = {"name": f"{VARIANT_NAMES[v]} [{args.key_suffix.strip('_')}]", "group": "ablation"}
        if v == "bbb":
            meta["kl_beta"] = args.bbb_kl_beta
        save_predictions(key, df, {**meta, "track": "A", "regime": "phot_only",
                                   "predictor": {"type": "rnn", "path": ck}, "uncertainty": v != "baseline",
                                   "train_seconds": time.time() - t1}, P)
        report(key, df)
        del model
        free_cuda()

    # ------------------------------------------------------------------ Track A ablations
    if not args.skip_ablations:
        if "bbb" in args.variants and abs(args.bbb_kl_beta - 1.0) > 1e-6:
            print("== Track A ablation: BBB exact ELBO (beta=1.0)", flush=True)
            cfg_b1 = RNNConfig(kl_beta=1.0)
            p_oof_b1 = np.full(len(yA["train"]), np.nan)
            if not args.skip_oof:
                for k in range(5):
                    trk = folds != k
                    m_k, _ = train_rnn("bbb", [X_all[i] for i in ia["train"][trk]], yA["train"][trk],
                                       sel(X_all, "val"), yA["val"], cfg_b1, device=dev,
                                       epochs=args.epochs, patience=args.patience, seed=args.seed + k)
                    p_oof_b1[~trk] = predict_rnn(m_k, [X_all[i] for i in ia["train"][~trk]],
                                                 n_samples=args.mc_samples)["p_mean"]
                    del m_k
                    free_cuda()
            m_b1, h_b1 = train_rnn("bbb", sel(X_all, "train"), yA["train"], sel(X_all, "val"), yA["val"], cfg_b1,
                                   device=dev, epochs=args.epochs, patience=args.patience, seed=args.seed)
            ck_b1 = out / "models" / "snn_bbb_trackA_beta1.pt"
            RNNPredictor("bbb", fz, m_b1, m_b1.cfg).save(ck_b1)
            save_json(h_b1, out / "histories" / "snn_bbb_trackA_beta1.json")
            df_b1 = predict_all(m_b1, X_all, vcat, args.mc_samples, "bbb")
            df_b1["p_oof"] = np.nan
            df_b1.loc[ia["train"], "p_oof"] = p_oof_b1
            save_predictions("snn_bbb_trackA_beta1", df_b1, {
                "name": "SuperNNova BBB BiGRU (exact ELBO beta=1)", "group": "ablation", "track": "A",
                "regime": "phot_only", "kl_beta": 1.0, "uncertainty": True,
                "predictor": {"type": "rnn", "path": ck_b1},
            }, P)
            report("snn_bbb_trackA_beta1", df_b1)
            del m_b1
            free_cuda()

        print("== Track A ablation: global normalization (baseline)", flush=True)
        fzg = SuperNNovaFeaturizer("global").fit([lcs_all[i] for i in np.flatnonzero(tr_mask)])
        Xg = featurize(fzg, lcs_all)
        m, h = train_rnn("baseline", sel(Xg, "train"), yA["train"], sel(Xg, "val"), yA["val"], cfg, device=dev,
                         epochs=args.epochs, patience=args.patience, seed=args.seed)
        ck = out / "models" / "snn_baseline_trackA_global.pt"
        RNNPredictor("baseline", fzg, m, m.cfg).save(ck)
        df = predict_all(m, Xg, vcat, 0, "baseline")
        save_predictions("snn_baseline_trackA_global", df, {"name": "SuperNNova Baseline (global norm)", "group": "ablation",
                                                           "track": "A", "regime": "phot_only",
                                                           "predictor": {"type": "rnn", "path": ck}}, P)
        report("snn_baseline_trackA_global", df)
        del Xg, m
        free_cuda()

        print("== Track A ablation: phot_plus_hostz (baseline, 50% host-z dropout)", flush=True)
        fzh = SuperNNovaFeaturizer("cosmo_quantile", regime="phot_plus_hostz").fit(
            [lcs_all[i] for i in np.flatnonzero(tr_mask)])
        H = host_context(vcat)
        Xh = featurize(fzh, lcs_all, H)
        for v in ("baseline", "mcdropout"):
            m, h = train_rnn(v, sel(Xh, "train"), yA["train"], sel(Xh, "val"), yA["val"], cfg, device=dev,
                             epochs=args.epochs, patience=args.patience, seed=args.seed, hostz_dropout=0.5)
            key = f"snn_{v}_trackA_hostz"
            ck = out / "models" / f"{key}.pt"
            RNNPredictor(v, fzh, m, m.cfg).save(ck)
            df = predict_all(m, Xh, vcat, args.mc_samples, v)
            save_predictions(key, df, {"name": f"{VARIANT_NAMES[v]} + host-z", "group": "ablation", "track": "A",
                                       "regime": "phot_plus_hostz", "predictor": {"type": "rnn", "path": ck}}, P)
            report(key, df)
            del m
            free_cuda()
        del Xh

    # ------------------------------------------------------------------ Track B
    if not args.skip_trackb:
        for label_col, heads in (("label", ("binary", "3class")), ("label_hd_strict", ("binary",))):
            B = track_b_frame(cat, "train", label_col)
            ib = np.array([idx[int(x)] for x in B["snid"]])
            XB = [X_all[i] for i in ib]
            for head in heads:
                for v in (args.variants if (head == "binary" and label_col == "label") else ["baseline"]):
                    t1 = time.time()
                    y = B["y_bin"].to_numpy() if head == "binary" else B["y3"].to_numpy()
                    print(f"== Track B {label_col} {head} {v} (n={len(y)})", flush=True)
                    # Val early stopping on the spectroscopic Val truth (3-class: spec Ia = class 2)
                    yv = yA["val"] if head == "binary" else np.where(yA["val"] == 1, 2, 0)
                    use_cfg = cfg_trackb if v == "bbb" else cfg
                    m, h = train_rnn(v, XB, y, sel(X_all, "val"), yv, use_cfg, w_tr=B["weight"].to_numpy(), device=dev,
                                     epochs=args.epochs_trackb, patience=8, seed=args.seed, y_val_bin=yA["val"])
                    suffix = "" if label_col == "label" else "_hdstrict"
                    key = f"snn_{v}_trackB_{head}{suffix}"
                    ck = out / "models" / f"{key}.pt"
                    RNNPredictor(v, fz, m, m.cfg).save(ck)
                    save_json(h, out / "histories" / f"{key}.json")
                    df = predict_all(m, X_all, vcat, args.mc_samples, v)
                    save_predictions(key, df, {"name": f"{VARIANT_NAMES[v]} (Track B {head}{suffix})", "group": "trackB",
                                               "track": "B", "head": head, "label_col": label_col, "regime": "phot_only",
                                               "predictor": {"type": "rnn", "path": ck}, "train_seconds": time.time() - t1}, P)
                    report(key, df)
                    del m
                    free_cuda()

    # ------------------------------------------------------------------ Sim -> Real
    if not args.skip_sim and P.sim_catalog.exists():
        print("== Sim-trained SuperNNova -> real DES spectroscopic test", flush=True)
        scat, sstore = load_sim_sample(P.sim_catalog, P.sim_lightcurves)
        rng = np.random.default_rng(args.seed)
        s_val = np.zeros(len(scat), bool)
        for lab in (0, 1):
            ii = np.flatnonzero(scat["label_binary"].to_numpy() == lab)
            s_val[rng.choice(ii, int(round(0.2 * len(ii))), replace=False)] = True
        slcs = sstore.get_many(scat["sim_id"])
        ys = scat["label_binary"].to_numpy().astype(int)
        fzs = SuperNNovaFeaturizer("cosmo_quantile").fit([l for l, v in zip(slcs, s_val) if not v])
        Xs = featurize(fzs, slcs)
        X_real_sim = featurize(fzs, lcs_all)          # real LCs through the sim-fit featurizer
        sim_res = {"n_sim_train": int((~s_val).sum()), "n_sim_holdout": int(s_val.sum()),
                   "sim_ia_frac": float(ys.mean())}
        for v in ("baseline", "mcdropout"):
            Xtr = [x for x, h in zip(Xs, s_val) if not h]
            Xho = [x for x, h in zip(Xs, s_val) if h]
            m, h = train_rnn(v, Xtr, ys[~s_val], Xho, ys[s_val], cfg, device=dev, epochs=min(args.epochs, 40),
                             patience=8, seed=args.seed)
            key = f"snn_{v}_sim2real"
            ck = out / "models" / f"{key}.pt"
            RNNPredictor(v, fzs, m, m.cfg).save(ck)
            df = predict_all(m, X_real_sim, vcat, args.mc_samples, v)
            save_predictions(key, df, {"name": f"Sim-trained {VARIANT_NAMES[v]}", "group": "sim2real", "track": "sim",
                                       "regime": "phot_only", "predictor": {"type": "rnn", "path": ck}}, P)
            report(key, df)
            sim_res[f"{v}_sim_holdout"] = binary_metrics(
                ys[s_val], predict_rnn(m, Xho, n_samples=args.mc_samples if v != "baseline" else None)["p_mean"]
            )
            del m
            free_cuda()
        # real-trained (Track A baseline) → sim holdout (reverse domain shift)
        rp = RNNPredictor.load(out / "models" / "snn_baseline_trackA.pt", dev)
        p = rp([l for l, h in zip(slcs, s_val) if h])
        sim_res["real_trackA_baseline_on_sim_holdout"] = binary_metrics(ys[s_val], p)
        save_json(sim_res, out / "sim_transfer.json")
        print("  sim holdout (sim-trained baseline): AUC={:.3f}; real-trained baseline on sim: AUC={:.3f}".format(
            sim_res["baseline_sim_holdout"]["roc_auc"], sim_res["real_trackA_baseline_on_sim_holdout"]["roc_auc"]))

    save_json(summary, out / "summary.json")
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
