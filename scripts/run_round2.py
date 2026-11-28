#!/usr/bin/env python
"""Round 2 end-to-end pipeline (strict fold-decoupled CV, three regimes, blind Test scored once).

Stages (``--stage``; ``all`` runs them in order; intermediate results cached in ``artifacts/round2/``):

``features``   physics-r2.0 (+18 flux-normalized features), sim template bank (zero real rows) + 16
               template-fit features, GP grids, photometric host, des_matched cosmology; Track A,
               sims and unlabeled Track B (``split == "train"`` untyped, ``max_snr > 15``)
``sim_prior``  sim-internal 5-fold 4-class balanced XGB + LGBM + CatBoost ensemble per regime
``tabular``    per regime: 5-class joint GBDTs (subtype + fold-isolated propensity^0.5 sim weights),
               binary joint diversity members, Real+SimPrior GBDTs / logistic / weighted Torch MLP and
               fold-isolated Track B co-training (``ssl_joint5_*``). ``w_sim`` is chosen per regime from
               {1.0, 1.5, 2.0} by inner-OOF AUC (inside ``tr_k`` only).
``neural``     GP-ResNet1D (lc_only / host / des_matched late fusion) and the fixed curriculum
               Transformer (band-fallback pooling, band dropout, pre-peak truncation, fixed epochs +
               SWA, 5× anchor TTA; + late-fusion host variant). BiGRUs are dropped.
``report``     fold-tr_k temperature scaling, the six pre-registered candidate ensembles, selection by
               ``S = (356·OOF_AUC + 76·Val_AUC) / 432`` (tie-break OOF PR-AUC), **then** the single blind
               Test evaluation → ``artifacts/iterations/round_2.json``,
               ``artifacts/predictions/round2_<regime>_<model>.parquet``, ``docs/ITERATION_LOG.md``.

No Test metric is computed anywhere except at the very end of ``report``, after selection.
"""

from __future__ import annotations

import argparse
import warnings
import hashlib
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_round1 import _fmt, _round, scalar, subtype_errors  # noqa: E402

from decam_snia.config import Paths, TransformerConfig, get_device, seed_everything  # noqa: E402
from decam_snia.data.dataset import validate_feature_columns  # noqa: E402
from decam_snia.evaluation.metrics import (  # noqa: E402
    bootstrap_ci,
    paired_bootstrap_delta_auc,
    pr_auc,
    roc_auc,
    tune_threshold_f1,
)
from decam_snia.features.physics_features import HOST_SIM_COMPATIBLE  # noqa: E402
from decam_snia.features.round2_views import (  # noqa: E402
    COSMO_NAMES,
    DESM_SIM_COMPATIBLE,
    SIM4_NAMES,
    build_round2_tables,
    real_5class,
)
from decam_snia.io_utils import load_data, save_json  # noqa: E402
from decam_snia.training.strict_cv import (  # noqa: E402
    FitAudit,
    MemberSpec,
    TrackAData,
    blend_groups,
    blend_logit_mean,
    calibrate_member,
    class_balance_weights,
    fixed_sim_model,
    logit,
    paired_member_from_folds,
    run_member,
    stack_ridge,
    stack_simplex_nested,
)

warnings.filterwarnings("ignore", message=".*eval_set.*")
warnings.filterwarnings("ignore", category=UserWarning)
P = Paths()
OUT = P.artifacts / "round2"
BANK = OUT / "sim_template_bank.npz"
REGIMES = ("lc_only", "phot_all", "des_matched")
N_TR, N_VAL = 356, 76
W_SIM_GRID = (1.0, 1.5, 2.0)
SSL_HI, SSL_LO, SSL_FRAC = 0.97, 0.03, 0.25
STRONG_INNER_AUC = 0.985


def _dump(obj, name):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "wb") as fh:
        pickle.dump(obj, fh)


def _load(name):
    with open(OUT / name, "rb") as fh:
        return pickle.load(fh)


def splits_sha():
    return hashlib.sha256((P.processed / "splits.json").read_bytes()).hexdigest()


def get_tables(verbose=False, n_jobs=18):
    cat, store = load_data(P)
    T = build_round2_tables(cat, store, P.processed, BANK, n_jobs=n_jobs, verbose=verbose)
    return cat, store, T


def labels(T):
    y = T.A["train"]["y"].to_numpy()
    yv = T.A["val"]["y"].to_numpy()
    folds = T.A["train"]["cv_fold"].to_numpy().astype(int)
    return y, yv, folds, real_5class(T.A["train"]), (T.sim_y4 == 0).astype(int)


def _limit_threads(n):
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except Exception:
        pass


# ============================================================================================
# features
# ============================================================================================
def stage_features():
    t = time.time()
    _, _, T = get_tables(verbose=True)
    shapes = {r: {"real": list(T.view("train", r)[0].shape), "joint": list(T.view("train", r, True)[0].shape),
                  "sim": list(T.sim_view(r)[0].shape), "track_b": list(T.trackb_view(r)[0].shape)} for r in REGIMES}
    print(f"[features] {shapes} bank={T.bank_meta['sha256'][:12]} ({time.time() - t:.0f}s)", flush=True)


# ============================================================================================
# sim prior (4-class XGB + LGBM + CatBoost, sim-internal 5-fold)
# ============================================================================================
def _fit_sim4(kind, n_jobs):
    def f(Xa, ya, Xb, yb, seed):
        wa, wb = class_balance_weights(ya), class_balance_weights(yb)
        if kind == "xgb":
            from xgboost import XGBClassifier
            m = XGBClassifier(n_estimators=2000, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                              min_child_weight=2, objective="multi:softprob", eval_metric="mlogloss",
                              early_stopping_rounds=50, tree_method="hist", device="cuda", random_state=seed,
                              verbosity=0)
            m.fit(Xa, ya, sample_weight=wa, eval_set=[(Xb, yb)], sample_weight_eval_set=[wb], verbose=False)
            m.set_params(device="cpu", n_jobs=n_jobs)
        elif kind == "lgbm":
            import lightgbm as lgb
            m = lgb.LGBMClassifier(n_estimators=2000, num_leaves=31, max_depth=7, learning_rate=0.05, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.5, min_child_samples=10, reg_lambda=1.0,
                                   objective="multiclass", random_state=seed, n_jobs=n_jobs, verbose=-1)
            m.fit(Xa, ya, sample_weight=wa, eval_set=[(Xb, yb)], eval_sample_weight=[wb],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        else:
            from catboost import CatBoostClassifier, Pool
            m = CatBoostClassifier(iterations=2000, depth=6, learning_rate=0.08, loss_function="MultiClass",
                                   random_seed=seed, verbose=False, thread_count=n_jobs, allow_writing_files=False)
            m.fit(Pool(Xa, ya, weight=wa), eval_set=Pool(Xb, yb, weight=wb), early_stopping_rounds=60,
                  use_best_model=True)
        return m
    return f


def stage_sim_prior(regimes=REGIMES, n_jobs=16):
    _, _, T = get_tables()
    y, yv, *_ = labels(T)
    out = _load("sim_prior.pkl") if (OUT / "sim_prior.pkl").exists() else {}
    for reg in regimes:
        Xs, ns = T.sim_view(reg)
        Xr = {s: T.view(s, reg, sim_compatible=True) for s in ("train", "val", "test")}
        assert all(Xr[s][1] == ns for s in Xr)
        fam = {}
        for kind in ("xgb", "lgbm", "cat"):
            t = time.time()
            (ptr, pva, pte), sim_oof = fixed_sim_model(_fit_sim4(kind, n_jobs), Xs, T.sim_y4,
                                                       [Xr[s][0] for s in ("train", "val", "test")])
            fam[kind] = {"train": ptr, "val": pva, "test": pte,
                         "sim_oof_auc_ia": roc_auc((T.sim_y4 == 0).astype(int), sim_oof[:, 0]),
                         "sim_oof_acc4": float((sim_oof.argmax(1) == T.sim_y4).mean())}
            print(f"[sim_prior] {reg} {kind}: sim-internal AUC {fam[kind]['sim_oof_auc_ia']:.4f} | zero-shot Train "
                  f"{roc_auc(y, ptr[:, 0]):.4f} Val {roc_auc(yv, pva[:, 0]):.4f} ({time.time() - t:.0f}s)", flush=True)
        ens = {s: np.mean([fam[k][s] for k in fam], 0) for s in ("train", "val", "test")}
        std = {s: np.std([logit(fam[k][s][:, 0]) for k in fam], 0) for s in ("train", "val", "test")}
        out[reg] = {"families": fam, "ens": ens, "std_logit": std, "feature_names": ns}
        print(f"[sim_prior] {reg} ens4: zero-shot Train {roc_auc(y, ens['train'][:, 0]):.4f} "
              f"Val {roc_auc(yv, ens['val'][:, 0]):.4f}", flush=True)
        _dump(out, "sim_prior.pkl")


PRIOR_NAMES = ["p_sim_ia", "logit_sim_ia"] + [f"log_p_sim_{c.lower()}" for c in SIM4_NAMES] + ["std_logit_sim_ia"]


def prior_block(pr, split):
    p4 = pr["ens"][split]
    lp = np.log(np.clip(p4, 1e-6, 1))
    return np.concatenate([p4[:, :1], logit(p4[:, 0])[:, None], lp, pr["std_logit"][split][:, None]], 1).astype(
        np.float32)


# ============================================================================================
# tabular
# ============================================================================================
def make_data(T, reg, view, prior=None):
    y, yv, folds, y5, ysim = labels(T)
    ids = {s: T.A[s]["snid"].to_numpy() for s in ("train", "val", "test")}
    if view == "joint":
        X = {s: T.view(s, reg, sim_compatible=True) for s in ids}
        Xs, ns = T.sim_view(reg)
        assert X["train"][1] == ns
        return TrackAData(X["train"][0], y, folds, ids["train"], X["val"][0], yv, ids["val"], X["test"][0],
                          ids["test"], ns, Xs, ysim, y5_tr=y5, y_sim4=T.sim_y4)
    X = {}
    for s in ids:
        Xv, names = T.view(s, reg)
        X[s] = np.concatenate([Xv, prior_block(prior[reg], s)], 1)
    names = validate_feature_columns(names + PRIOR_NAMES, reg)
    return TrackAData(X["train"], y, folds, ids["train"], X["val"], yv, ids["val"], X["test"], ids["test"], names,
                      y5_tr=y5)


def joint5_specs(w_sim, n_jobs, keep=False):
    base = dict(use_sim=True, w_sim=w_sim, n_classes=5, sim_weighting="subtype", prop_power=0.5, n_jobs=n_jobs)
    return [
        MemberSpec("joint5_xgb", "xgb", dict(max_depth=5, n_estimators=2000, learning_rate=0.05, min_child_weight=1.0,
                                             reg_alpha=0.1, reg_lambda=1.0), **base),
        MemberSpec("joint5_lgbm", "lgbm", dict(num_leaves=31, max_depth=6, n_estimators=2000, learning_rate=0.05,
                                               min_child_samples=5, reg_alpha=0.1, reg_lambda=1.0), keep_models=keep,
                   **base),
        MemberSpec("joint5_cat", "cat", dict(iterations=1500, depth=6, learning_rate=0.08, l2_leaf_reg=3.0),
                   keep_models=keep, **base),
        MemberSpec("joint5_hgb", "hgb", dict(max_iter=300, max_depth=6, learning_rate=0.1, min_samples_leaf=5,
                                             l2_regularization=1.0, max_features=0.5), **base),
    ]


def binary_joint_specs(w_sim, n_jobs):
    base = dict(use_sim=True, w_sim=w_sim, n_classes=2, sim_weighting="subtype", prop_power=0.5, n_jobs=n_jobs)
    return [
        MemberSpec("joint_cat_prop", "cat", dict(iterations=1500, depth=6, learning_rate=0.08, l2_leaf_reg=3.0), **base),
        MemberSpec("joint_lgbm_prop", "lgbm", dict(num_leaves=31, max_depth=6, n_estimators=2000, learning_rate=0.05,
                                                   min_child_samples=5), **base),
    ]


def prior_specs(n_jobs):
    return [
        MemberSpec("prior_lgbm", "lgbm", n_jobs=n_jobs),
        MemberSpec("prior_cat", "cat", n_jobs=n_jobs),
        MemberSpec("prior_xgb", "xgb", n_jobs=n_jobs),
        MemberSpec("prior_logreg", "logreg", dict(C=0.08), early_stop=False),
        MemberSpec("prior_mlp", "torch_mlp", dict(hidden=(128, 64), dropout=0.25, weight_decay=1e-2, epochs=300),
                   early_stop=False),
    ]


def inner_auc(m, y):
    return float(np.mean([roc_auc(y[tr], ip) for tr, ip in m["inner"]]))


def make_ssl_extra(teachers, Xb, snid_b, D, log):
    """Fold-isolated Track B pseudo-labels: for fit (k, j) only the teachers fit on exactly the same
    real rows are used (inner model (k, j) or fold model (k, "fold")); unanimous confident rows only."""
    cache = {}

    def fn(k, j, idx_real):
        key = (k, j)
        if key not in cache:
            P = [t["_models"][key].predict_proba_all(Xb) for t in teachers]
            pia = np.stack([p[:, 0] for p in P])
            hi = (pia > SSL_HI).all(0)
            lo = (pia < SSL_LO).all(0)
            non_cls = 1 + np.mean([p[:, 1:] for p in P], 0).argmax(1)
            yl = np.where(hi, 0, non_cls)
            sel = hi | lo
            w = np.zeros(len(Xb))
            tot = SSL_FRAC * class_balance_weights(D.y_tr[idx_real]).sum()
            for msk in (hi, lo):
                if msk.any():
                    w[msk] = 0.5 * tot / msk.sum()
            cache[key] = (Xb[sel], yl[sel], w[sel], snid_b[sel])
            te = set(D.snid_tr[D.folds == k].tolist())
            sn = set(snid_b[sel].tolist())
            log.append({"fold": int(k), "inner": str(j), "n_pseudo_ia": int(hi.sum()), "n_pseudo_non_ia": int(lo.sum()),
                        "overlap_te_k": len(sn & te), "overlap_val": len(sn & set(D.snid_val.tolist())),
                        "overlap_test": len(sn & set(D.snid_te.tolist())),
                        "overlap_track_a_train": len(sn & set(D.snid_tr.tolist()))})
        return cache[key]
    return fn


def stage_tabular(regimes=REGIMES, only=None, n_jobs=6, w_sim=None):
    _limit_threads(n_jobs)
    _, _, T = get_tables()
    prior = _load("sim_prior.pkl")
    y, yv, folds, *_ = labels(T)
    for reg in regimes:
        fn = f"tabular_{reg}.pkl"
        res = _load(fn) if (only and (OUT / fn).exists()) else {}
        res.pop("_audit", None)
        audit = FitAudit(set(T.A["val"]["snid"]), set(T.A["test"]["snid"]))
        Dj = make_data(T, reg, "joint")
        Dp = make_data(T, reg, "prior", prior)

        def run(spec, D, **kw):
            t = time.time()
            r = run_member(spec, D, audit, **kw)
            r["n_features"] = len(D.names)
            print(f"[tabular] {reg:11s} {spec.name:16s} OOF {roc_auc(y, r['oof']):.4f} Val {roc_auc(yv, r['val']):.4f} "
                  f"innerAUC {inner_auc(r, y):.4f} ({time.time() - t:.0f}s)", flush=True)
            return r

        want = lambda n: only is None or n in only  # noqa: E731
        # ---- w_sim selection on inner-OOF (tr_k only) with joint5_lgbm; the chosen run is kept
        teachers = {}
        if w_sim is None and want("joint5_lgbm"):
            sweep = {}
            for ws in W_SIM_GRID:
                spec = [s for s in joint5_specs(ws, n_jobs, keep=True) if s.name == "joint5_lgbm"][0]
                r = run(spec, Dj)
                sweep[ws] = {"inner_auc": inner_auc(r, y), "run": r}
            best = max(sweep, key=lambda w: (round(sweep[w]["inner_auc"], 5), -w))
            ws_reg = float(best)
            teachers["joint5_lgbm"] = sweep[best]["run"]
            res["_w_sim_sweep"] = {"grid": list(W_SIM_GRID), "inner_auc": {str(w): sweep[w]["inner_auc"] for w in sweep},
                                   "oof_auc": {str(w): roc_auc(y, sweep[w]["run"]["oof"]) for w in sweep},
                                   "chosen": ws_reg, "rule": "argmax mean inner-OOF AUC inside tr_k (tie → smaller)"}
            print(f"[tabular] {reg} w_sim sweep {res['_w_sim_sweep']['inner_auc']} → {ws_reg}", flush=True)
        else:
            ws_reg = float(w_sim if w_sim is not None else res.get("_w_sim_sweep", {}).get("chosen", 1.0))
        for spec in joint5_specs(ws_reg, n_jobs, keep=True):
            if spec.name in teachers or not want(spec.name):
                continue
            teachers[spec.name] = run(spec, Dj)
        for spec in binary_joint_specs(ws_reg, n_jobs):
            if want(spec.name):
                res[spec.name] = run(spec, Dj)
        for spec in prior_specs(n_jobs):
            if want(spec.name):
                res[spec.name] = run(spec, Dp)
        # ---- fold-isolated Track B co-training
        if "joint5_lgbm" in teachers and "joint5_cat" in teachers and (want("ssl_joint5_lgbm") or want("ssl_joint5_cat")):
            Xb, nb = T.trackb_view(reg, sim_compatible=True)
            assert nb == Dj.names
            snid_b = T.B["snid"].to_numpy()
            assert not any(c.startswith("prob") for c in T.B.columns), "Track B frame must not carry DES probabilities"
            tch = [teachers["joint5_lgbm"], teachers["joint5_cat"]]
            ssl_log = {}
            for spec in joint5_specs(ws_reg, n_jobs):
                if spec.name not in ("joint5_lgbm", "joint5_cat"):
                    continue
                spec.name = "ssl_" + spec.name
                if not want(spec.name):
                    continue
                log = []
                res[spec.name] = run(spec, Dj, extra_fn=make_ssl_extra(tch, Xb, snid_b, Dj, log))
                ssl_log[spec.name] = log
            res["_track_b_ssl_audit"] = {
                "n_track_b": int(len(snid_b)), "selection": "split=='train' & Untyped & has_valid_lc & max_snr>15",
                "prob_snn_main_read": False, "thresholds": [SSL_LO, SSL_HI], "total_weight_frac": SSL_FRAC,
                "teachers": ["joint5_lgbm", "joint5_cat"], "per_fit": ssl_log,
                "max_overlap_te_k_val_test": int(max([max(r["overlap_te_k"], r["overlap_val"], r["overlap_test"])
                                                      for lg in ssl_log.values() for r in lg] or [0]))}
        for k, v in teachers.items():
            v = dict(v)
            v.pop("_models", None)
            res[k] = v
        res["_w_sim"] = ws_reg
        audit.assert_clean()
        res["_audit"] = audit.summary()
        _dump(res, f"tabular_{reg}.pkl")


# ============================================================================================
# neural
# ============================================================================================
def stage_neural(seed=42, which=("gpr", "tfm")):
    import torch

    from decam_snia.data.store import load_sim_sample
    from decam_snia.features.normalization import StandardScalerNP
    from decam_snia.training import curriculum as CU

    seed_everything(seed)
    dev = get_device()
    cat, store, T = get_tables()
    y, yv, folds, *_ = labels(T)
    snid_tr = T.A["train"]["snid"].to_numpy()
    y4 = T.sim_y4
    audit = FitAudit(set(T.A["val"]["snid"]), set(T.A["test"]["snid"]))
    res = _load("neural.pkl") if (OUT / "neural.pkl").exists() else {}
    res.pop("_audit", None)

    # ---------------------------------------------------------------- context (late fusion)
    def ctx_block(cols_fn):
        Cs = cols_fn(T.sim_blocks)
        sc = CU.SimContextScaler(Cs)
        return sc, sc.transform(Cs), {s: sc.transform(cols_fn(T.blocks[s])) for s in ("train", "val", "test")}

    host_cols = lambda b: b["host"][list(HOST_SIM_COMPATIBLE)].to_numpy(np.float64)  # noqa: E731
    desm_cols = lambda b: np.concatenate([host_cols(b), b["desm"][list(DESM_SIM_COMPATIBLE)].to_numpy(np.float64),  # noqa: E731
                                          b["cosmo"][list(COSMO_NAMES)].to_numpy(np.float64)], 1)
    validate_feature_columns(list(HOST_SIM_COMPATIBLE), "phot_all")
    validate_feature_columns(list(HOST_SIM_COMPATIBLE) + list(DESM_SIM_COMPATIBLE) + list(COSMO_NAMES), "des_matched")

    if "gpr" in which:
        G = {s: T.grids[s] for s in ("train", "val", "test")}
        Gs = T.grids["sim"]
        for name, reg, cfn in (("gp_resnet1d", "lc_only", None), ("gp_resnet1d_host", "phot_all", host_cols),
                               ("gp_resnet1d_desm", "des_matched", desm_cols)):
            t = time.time()
            if cfn is None:
                cs, C = None, None
                dim = 0
            else:
                _, cs, C = ctx_block(cfn)
                dim = cs.shape[1]
            m2 = CU.gpr_stage2(Gs, y4, cs, dev, epochs=40, seed=seed, ctx_dim=dim)
            st2 = {k: v.detach().cpu() for k, v in m2.state_dict().items()}
            pz = {s: CU.gpr_proba(m2, G[s], None if C is None else C[s], dev)[:, 0] for s in ("train", "val")}
            print(f"[neural] {name} stage2 zero-shot Train {roc_auc(y, pz['train']):.4f} Val {roc_auc(yv, pz['val']):.4f}"
                  f" ({time.time() - t:.0f}s)", flush=True)
            r = CU.stage3_folds_gpr(st2, G["train"], y, folds, G["val"], G["test"], Gs, y4, dev, ctx=C,
                                    ctx_sim=cs, epochs=25, swa_last=6, replay_frac=0.25, n_seeds=3, seed=seed,
                                    audit=audit, snid_tr=snid_tr, name=name, ctx_dim=dim)
            # grids are [10, 65]: training crops 61 points with ±2-index jitter, prediction uses TTA crops
            r |= {"name": name, "regime": reg, "zero_shot_stage2": {"train_auc": roc_auc(y, pz["train"]),
                                                                     "val_auc": roc_auc(yv, pz["val"])}}
            res[name] = r
            print(f"[neural] {name} OOF {roc_auc(y, r['oof']):.4f} Val {roc_auc(yv, r['val']):.4f} "
                  f"innerAUC {inner_auc(r, y):.4f} ({time.time() - t:.0f}s)", flush=True)
            _dump(res, "neural.pkl")
            del m2
            torch.cuda.empty_cache()

    if "tfm" in which:
        sim_cat, sim_store = load_sim_sample(P.processed / "sim_sample_catalog.parquet",
                                             P.processed / "sim_sample_lightcurves.parquet")
        assert (sim_cat["sim_uid"].to_numpy() == T.sim_cat["sim_uid"].to_numpy()).all()
        sim_lcs = sim_store.get_many(sim_cat["sim_id"])
        L = {s: store.get_many(T.A[s]["snid"]) for s in ("train", "val", "test")}
        ck = torch.load(P.artifacts / "round1" / "models" / "stage1_ssl.pt", map_location="cpu", weights_only=False)
        st1, scaler = ck["state_dict"], StandardScalerNP.from_state(ck["gobs_scaler"])
        tcfg = TransformerConfig(n_feat=8, band_pool=True)
        t = time.time()
        m2 = CU.stage2_sim_transformer_r2(st1, tcfg, sim_lcs, y4, scaler, dev, epochs=20, seed=seed, verbose=True)
        st2 = {k: v.detach().cpu() for k, v in m2.state_dict().items()}
        torch.save({"state_dict": st2, "tcfg": tcfg.__dict__ | {"band_fallback": True}},
                   OUT / "stage2_sim_transformer_r2.pt")
        pz = {s: CU.transformer_proba_tta(m2, L[s], scaler, tcfg.n_feat, dev)[:, 0] for s in ("train", "val")}
        zs = {"train_auc": roc_auc(y, pz["train"]), "val_auc": roc_auc(yv, pz["val"])}
        print(f"[neural] transformer stage2-r2 zero-shot Train {zs['train_auc']:.4f} Val {zs['val_auc']:.4f} "
              f"({time.time() - t:.0f}s)", flush=True)
        del m2
        torch.cuda.empty_cache()
        for name, reg, cfn in (("curriculum_transformer", "lc_only", None),
                               ("curriculum_transformer_host", "phot_all", host_cols)):
            t = time.time()
            C, cs = None, None
            if cfn is not None:
                _, cs, C = ctx_block(cfn)
            r = CU.stage3_folds_transformer_r2(st2, tcfg, L["train"], y, folds, L["val"], L["test"], scaler, sim_lcs,
                                               y4, dev, epochs=25, swa_last=6, replay_frac=0.25, n_seeds=3, seed=seed,
                                               audit=audit, snid_tr=snid_tr, name=name, ctx=C, ctx_sim=cs, verbose=True)
            r |= {"name": name, "regime": reg, "zero_shot_stage2": zs}
            res[name] = r
            print(f"[neural] {name} OOF {roc_auc(y, r['oof']):.4f} Val {roc_auc(yv, r['val']):.4f} "
                  f"innerAUC {inner_auc(r, y):.4f} ({time.time() - t:.0f}s)", flush=True)
            _dump(res, "neural.pkl")
    audit.assert_clean()
    prev = res.get("_audit_records", [])
    res["_audit"] = audit.summary()
    res["_audit_records"] = prev + [{"model": r["model"], "fold": r["fold"], "purpose": r["purpose"]}
                                    for r in audit.records]
    _dump(res, "neural.pkl")


# ============================================================================================
# report
# ============================================================================================
NEURAL_FOR = {
    "lc_only": ("gp_resnet1d", "curriculum_transformer"),
    "phot_all": ("gp_resnet1d", "gp_resnet1d_host", "curriculum_transformer", "curriculum_transformer_host"),
    "des_matched": ("gp_resnet1d", "gp_resnet1d_host", "gp_resnet1d_desm", "curriculum_transformer",
                    "curriculum_transformer_host"),
}
#: regime-specific "most informed" neural member of each family (used in the fixed blends)
NEURAL_MAIN = {"lc_only": ("gp_resnet1d", "curriculum_transformer"),
               "phot_all": ("gp_resnet1d_host", "curriculum_transformer_host"),
               "des_matched": ("gp_resnet1d_desm", "curriculum_transformer_host")}
JOINT5 = ("joint5_xgb", "joint5_lgbm", "joint5_cat", "joint5_hgb")
PRIOR_STRONG = ("prior_lgbm", "prior_cat", "prior_xgb", "prior_logreg")
SSL = ("ssl_joint5_lgbm", "ssl_joint5_cat")
ENSEMBLES = ("blend_joint5_logit_mean", "blend_diverse_tab_neural", "blend_joint5_plus_gp_resnet",
             "blend_all_strong_logit_mean", "stack_simplex_nested", "stack_ridge_strong")


def _with_inner(m, folds):
    if "inner" in m:
        return m
    m = dict(m)
    m["inner"] = [(np.flatnonzero(folds != k), m["oof"][folds != k]) for k in range(int(folds.max()) + 1)]
    return m


def regime_members(reg, prior, tab, neu, folds):
    mem = {}
    p = prior[reg]["ens"]
    mem["sim_prior_ens4"] = _with_inner(paired_member_from_folds(
        "sim_prior_ens4", p["train"][:, 0], np.repeat(p["val"][None, :, 0], 5, 0),
        np.repeat(p["test"][None, :, 0], 5, 0)), folds)
    for k, v in tab[reg].items():
        if not k.startswith("_"):
            mem[k] = v
    for k in NEURAL_FOR[reg]:
        if k in neu:
            v = neu[k]
            mem[k] = paired_member_from_folds(k, v["oof"], v["val_folds"], v["test_folds"]) | {"inner": v["inner"]}
    return mem


def build_ensembles(reg, cal, y, folds, audit, snid_tr):
    g = lambda names: [cal[n] for n in names if n in cal]  # noqa: E731
    gp = [n for n in NEURAL_MAIN[reg] if n.startswith("gp_resnet")]
    strong = [n for n in cal if n not in ("sim_prior_ens4",) and inner_auc(cal[n], y) >= STRONG_INNER_AUC]
    ens = {
        "blend_joint5_logit_mean": blend_groups([(1.0, g(JOINT5))]),
        "blend_diverse_tab_neural": blend_groups([(0.45, g(JOINT5)), (0.20, g(PRIOR_STRONG)), (0.15, g(SSL)),
                                                  (0.20, g(NEURAL_MAIN[reg]))]),
        "blend_joint5_plus_gp_resnet": blend_groups([(0.75, g(JOINT5)), (0.25, g(gp))]),
        "blend_all_strong_logit_mean": blend_groups([(1.0, g(strong))]),
        "stack_simplex_nested": stack_simplex_nested(g(strong), y, folds, l2=0.1, audit=audit, snid_tr=snid_tr),
        "stack_ridge_strong": stack_ridge(g(strong), y, folds, C=0.3, audit=audit, snid_tr=snid_tr),
    }
    for k in ens:
        ens[k]["name"] = k
    return ens, strong


def evaluate_trainval(m, T, des):
    A = T.A
    y, yv = A["train"]["y"].to_numpy(), A["val"]["y"].to_numpy()
    tau = tune_threshold_f1(y, m["oof"])
    return {
        "tau_star_from_train_oof": tau,
        "oof_train": scalar(y, m["oof"], tau) | {
            "subtype_errors_tau05": subtype_errors(A["train"], m["oof"]),
            "n_errors_tau05": int(((m["oof"] >= 0.5) != (y == 1)).sum()),
            "oof_logit_std": float(np.std(logit(m["oof"]))),
            "paired_vs_des_prob_snn_main": paired_bootstrap_delta_auc(y, m["oof"], des["train"], n_boot=1000)},
        "val": scalar(yv, m["val"], tau) | {
            "subtype_errors_tau05": subtype_errors(A["val"], m["val"]),
            "n_errors_tau05": int(((m["val"] >= 0.5) != (yv == 1)).sum()),
            "paired_vs_des_prob_snn_main": paired_bootstrap_delta_auc(yv, m["val"], des["val"], n_boot=1000)},
    }


def stage_report(write_docs=True):
    _, _, T = get_tables()
    y, yv, folds, *_ = labels(T)
    prior = _load("sim_prior.pkl")
    tab = {r: _load(f"tabular_{r}.pkl") for r in REGIMES}
    neu = _load("neural.pkl") if (OUT / "neural.pkl").exists() else {}
    des = {s: T.A[s]["prob_snn_main"].to_numpy(np.float64) for s in ("train", "val", "test")}
    snid_tr = T.A["train"]["snid"].to_numpy()
    audit = FitAudit(set(T.A["val"]["snid"]), set(T.A["test"]["snid"]))

    results = {"regimes": {}, "des_prob_snn_main": {}}
    allpreds = {}
    for reg in REGIMES:
        mem = regime_members(reg, prior, tab, neu, folds)
        cal = {n: calibrate_member(m, y, folds, audit, snid_tr) for n, m in mem.items()}
        ens, strong = build_ensembles(reg, cal, y, folds, audit, snid_tr)
        models = {**{n: cal[n] for n in cal}, **ens}
        rr = {}
        for name, m in models.items():
            rr[name] = {"kind": "ensemble" if name in ens else "member"} | evaluate_trainval(m, T, des)
            rr[name]["inner_auc_mean"] = inner_auc(m, y) if "inner" in m else None
            if name in mem:
                rr[name]["raw_uncalibrated"] = {"oof_auc": roc_auc(y, mem[name]["oof"]),
                                                "val_auc": roc_auc(yv, mem[name]["val"]),
                                                "oof_logit_std": float(np.std(logit(mem[name]["oof"])))}
                rr[name]["calib_ab_per_fold"] = cal[name]["calib_ab"]
            if name in ens:
                rr[name]["members"] = m.get("members")
                rr[name]["weights"] = m.get("weights")
                for key in ("coefs", "simplex"):
                    if key in m:
                        rr[name][key] = m[key]
        # ---- pre-registered selection (Train OOF + Val only; Test never consulted)
        S = {n: (N_TR * rr[n]["oof_train"]["roc_auc"] + N_VAL * rr[n]["val"]["roc_auc"]) / (N_TR + N_VAL)
             for n in ens}
        final = max(S, key=lambda n: (S[n], rr[n]["oof_train"]["pr_auc"]))
        results["regimes"][reg] = {
            "models": rr, "final_model": final, "n_weighted_score": S, "strong_members": strong,
            "selection_rule": "argmax over the 6 pre-registered ensembles of S = (356*OOF_AUC + 76*Val_AUC)/432; "
                              "tie-break OOF PR-AUC; computed before any Test metric",
            "w_sim": tab[reg].get("_w_sim"), "w_sim_sweep": tab[reg].get("_w_sim_sweep"),
            "track_b_ssl_audit": tab[reg].get("_track_b_ssl_audit")}
        allpreds[reg] = models
        print(f"[report] {reg}: final = {final} (S {S[final]:.4f}; OOF {rr[final]['oof_train']['roc_auc']:.4f}, "
              f"Val {rr[final]['val']['roc_auc']:.4f})", flush=True)
    audit.assert_clean()
    for s, yy in (("train", y), ("val", yv)):
        results["des_prob_snn_main"][s] = scalar(yy, des[s], 0.5) | {
            "subtype_errors_tau05": subtype_errors(T.A[s], np.nan_to_num(des[s], nan=0.0))}
    results["selection_frozen_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # ================================================================ BLIND TEST (once, scalar only)
    yt = T.A["test"]["y"].to_numpy()
    results["des_prob_snn_main"]["test"] = scalar(yt, des["test"], 0.5) | {
        "ci95": bootstrap_ci(yt, des["test"], 0.5, n_boot=1000)}
    for reg in REGIMES:
        for name, m in allpreds[reg].items():
            tau = results["regimes"][reg]["models"][name]["tau_star_from_train_oof"]
            results["regimes"][reg]["models"][name]["test"] = scalar(yt, m["test"], tau) | {
                "ci95": bootstrap_ci(yt, m["test"], tau, n_boot=1000),
                "paired_vs_des_prob_snn_main": paired_bootstrap_delta_auc(yt, m["test"], des["test"], n_boot=2000)}
    results["test_evaluated_once_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    pdir = P.artifacts / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    for reg in REGIMES:
        for name, m in allpreds[reg].items():
            pd.concat([
                pd.DataFrame({"snid": T.A["train"]["snid"], "split": "train", "cv_fold": folds, "y": y,
                              "p_ia": m["oof"], "is_oof": True}),
                pd.DataFrame({"snid": T.A["val"]["snid"], "split": "val", "cv_fold": -1, "y": yv, "p_ia": m["val"],
                              "is_oof": False}),
                pd.DataFrame({"snid": T.A["test"]["snid"], "split": "test", "cv_fold": -1, "y": yt,
                              "p_ia": m["test"], "is_oof": False}),
            ], ignore_index=True).to_parquet(pdir / f"round2_{reg}_{name}.parquet", index=False)

    results["sim_template_bank_meta"] = T.bank_meta
    results["provenance"] = {
        "splits_json_sha256": splits_sha(),
        "n": {"train": int(len(y)), "val": int(len(yv)), "test": int(len(yt)), "track_b": int(len(T.B)),
              "sims": int(len(T.sim_y4))},
        "sim_prior": {r: {k: {kk: vv for kk, vv in v.items() if kk.startswith("sim_")}
                          for k, v in prior[r]["families"].items()} for r in prior},
        "tabular_audits": {r: tab[r].get("_audit") for r in REGIMES},
        "neural_audit": neu.get("_audit"),
        "neural_stage_info": {k: {kk: vv for kk, vv in v.items() if kk in ("zero_shot_stage2", "regime")}
                              for k, v in neu.items() if not k.startswith("_")},
        "report_audit": audit.summary(),
        "dropped_models": ["curriculum_bigru", "curriculum_bigru_host"],
    }
    path = P.artifacts / "iterations" / "round_2.json"
    R = _round(results)
    save_json(R, path)
    print(f"[report] wrote {path}")
    for reg in REGIMES:
        f = R["regimes"][reg]["final_model"]
        m = R["regimes"][reg]["models"][f]
        print(f"[report] {reg}: {f} OOF {m['oof_train']['roc_auc']} Val {m['val']['roc_auc']} Test {m['test']['roc_auc']}")
    if write_docs:
        write_iteration_log(R)


def write_iteration_log(R):
    def row(reg, name):
        m = R["regimes"][reg]["models"][name]
        o, v, t = m["oof_train"], m["val"], m["test"]
        s = R["regimes"][reg]["n_weighted_score"].get(name)
        return (f"| {reg} | `{name}` | {_fmt(o['roc_auc'])} | {_fmt(v['roc_auc'])} | {_fmt(s)} | "
                f"{_fmt(t['roc_auc'])} [{_fmt(t['ci95']['roc_auc'][0], 3)}, {_fmt(t['ci95']['roc_auc'][1], 3)}] | "
                f"{_fmt(o['pr_auc'])} | {o['n_errors_tau05']} | {v['n_errors_tau05']} |")

    lines = ["", "## Round 2 — 5-class joint GBDTs, propensity sim weights, template bank, GP-ResNet1D, Track B co-training",
             "", f"Generated by `scripts/run_round2.py` (selection frozen {R['selection_frozen_utc']}, blind Test "
             f"scored once at {R['test_evaluated_once_utc']}). `splits.json` SHA-256 "
             f"`{R['provenance']['splits_json_sha256']}` (unchanged). Train OOF n={R['provenance']['n']['train']}, "
             f"Val n={R['provenance']['n']['val']}, blind Test n={R['provenance']['n']['test']}; "
             f"Track B (unlabeled) n={R['provenance']['n']['track_b']}; sims n={R['provenance']['n']['sims']}.", "",
             "**Selection rule (pre-registered):** argmax over the six candidate ensembles of "
             "S = (356·OOF_AUC + 76·Val_AUC)/432, tie-break OOF PR-AUC. All members are fold-`tr_k` "
             "temperature-scaled before blending. BiGRUs dropped.", "",
             f"Template bank: {R['sim_template_bank_meta']['n_templates']} templates from "
             f"{R['sim_template_bank_meta']['n_sims_used']} simulated LCs, SHA-256 "
             f"`{R['sim_template_bank_meta']['sha256'][:16]}…`, zero real SNIDs.", ""]
    for reg in R["regimes"]:
        rr = R["regimes"][reg]
        sw = rr.get("w_sim_sweep") or {}
        lines.append(f"* {reg}: w_sim = {rr.get('w_sim')} (inner-OOF AUC sweep {sw.get('inner_auc')})")
    lines += ["", "### All models (calibrated members + ensembles)", "",
              "| regime | model | Train OOF AUC | Val AUC | S | Test AUC [95% CI] | OOF PR-AUC | OOF err@0.5 | Val err@0.5 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for reg in R["regimes"]:
        for name in R["regimes"][reg]["models"]:
            lines.append(row(reg, name))
    d = R["des_prob_snn_main"]
    lines += ["", f"DES `prob_snn_main` reference: Train {_fmt(d['train']['roc_auc'])}, Val {_fmt(d['val']['roc_auc'])}, "
                  f"Test {_fmt(d['test']['roc_auc'])} [{_fmt(d['test']['ci95']['roc_auc'][0], 3)}, "
                  f"{_fmt(d['test']['ci95']['roc_auc'][1], 3)}].", "", "### Final (pre-registered selection)", ""]
    for reg in R["regimes"]:
        f = R["regimes"][reg]["final_model"]
        m = R["regimes"][reg]["models"][f]
        pv = m["test"]["paired_vs_des_prob_snn_main"]
        lines.append(f"* **{reg}** → `{f}`: S {_fmt(R['regimes'][reg]['n_weighted_score'][f])}, OOF "
                     f"{_fmt(m['oof_train']['roc_auc'])}, Val {_fmt(m['val']['roc_auc'])}, **Test "
                     f"{_fmt(m['test']['roc_auc'])}** [{_fmt(m['test']['ci95']['roc_auc'][0], 3)}, "
                     f"{_fmt(m['test']['ci95']['roc_auc'][1], 3)}]; ΔAUC vs DES on Test {_fmt(pv['delta'])} "
                     f"[{_fmt(pv['lo'])}, {_fmt(pv['hi'])}]")
    subtypes = ("SNIa", "CC_II", "CC_Ibc", "SLSN", "AGN", "M-Star", "TDE")
    lines += ["", "### Remaining Train-OOF / Val errors at τ = 0.5 (final models)", "",
              "| regime | split | " + " | ".join(subtypes) + " |", "|---|---|" + "---|" * len(subtypes)]
    for reg in R["regimes"]:
        f = R["regimes"][reg]["final_model"]
        for sp, key in (("Train OOF", "oof_train"), ("Val", "val")):
            se = R["regimes"][reg]["models"][f][key]["subtype_errors_tau05"]
            cells = ["–" if s not in se else f"{se[s].get('FN', se[s].get('FP'))}/{se[s]['n']}" for s in subtypes]
            lines.append(f"| {reg} | {sp} | " + " | ".join(cells) + " |")
    log = P.root / "docs" / "ITERATION_LOG.md"
    head = log.read_text() if log.exists() else "# Iteration log\n"
    marker = "\n## Round 2 — 5-class"
    if marker in head:
        head = head[: head.index(marker)]
    log.write_text(head.rstrip() + "\n" + "\n".join(lines) + "\n")
    print(f"[report] wrote {log}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["features", "sim_prior", "tabular", "neural", "report", "all"])
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--only", default=None, help="comma-separated tabular member names")
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--w-sim", type=float, default=None, help="skip the inner-OOF w_sim sweep")
    ap.add_argument("--neural", default="gpr,tfm")
    args = ap.parse_args(argv)
    sha0 = splits_sha()
    regs = tuple(args.regimes.split(","))
    only = set(args.only.split(",")) if args.only else None
    if args.stage in ("features", "all"):
        stage_features()
    if args.stage in ("sim_prior", "all"):
        stage_sim_prior(regs)
    if args.stage in ("tabular", "all"):
        stage_tabular(regs, only, args.n_jobs, args.w_sim)
    if args.stage in ("neural", "all"):
        stage_neural(which=tuple(args.neural.split(",")))
    if args.stage in ("report", "all"):
        stage_report()
    assert splits_sha() == sha0, "splits.json changed during the run!"
    return 0


if __name__ == "__main__":
    sys.exit(main())
