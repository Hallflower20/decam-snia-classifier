#!/usr/bin/env python
"""Round 3 end-to-end pipeline (strict fold-decoupled CV, three regimes, blind Test scored once).

Round 2 regression fixes (forensic directive):

1. ``calibrate_member(mode="sd_scale")`` – zero-intercept, ranking-preserving logit standardization
   (σ = 3.5) for every member and family; replaces the per-fold class-balanced Platt.
2. ``tpl-r3.0`` template fits (stretch ∈ [0.45, 1.65], 10% + 0.03 error floors) and the 42-column
   :data:`JOINT_DOMAIN_SHORTCUT_DROP` removed from every sim-compatible view (sim prior, ``joint5_*``,
   neural late-fusion context); ``prop_power = 0``; tighter joint tree regularization.
3. :class:`PrunedKernel` (RBF-SVM / elastic-net / clean logistic, no ``MissingIndicator``) in the
   Real+SimPrior family.
4. Balanced 4-family ensembles over ``[GP-ResNet1D, GP-PatchTransformer, Joint5 GBDTs, Real+Prior
   Kernel+GBDT]``; both GP-grid networks get a Stage-2 SALT2/physics auxiliary head (8 sim truth targets,
   simulations only) and 5 seeds / fold. Raw-token curriculum Transformers, propensity / binary joint
   members, Track B co-training and the Torch MLP are dropped.

Stages (``--stage``; ``all`` runs them in order; cached in ``artifacts/round3/``):
``features`` → ``sim_prior`` → ``tabular`` → ``neural`` → ``report``.

No Test metric is computed anywhere except at the very end of ``report``, after the pre-registered
selection ``argmax S = (356·OOF_AUC + 76·Val_AUC)/432`` (tie-break OOF PR-AUC) has been frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_round1 import _fmt, _round, scalar, subtype_errors  # noqa: E402
from run_round2 import PRIOR_NAMES, _fit_sim4, _limit_threads, inner_auc, prior_block  # noqa: E402

from decam_snia.config import Paths, get_device, seed_everything  # noqa: E402
from decam_snia.data.dataset import validate_feature_columns  # noqa: E402
from decam_snia.evaluation.metrics import (  # noqa: E402
    bootstrap_ci,
    paired_bootstrap_delta_auc,
    roc_auc,
    tune_threshold_f1,
)
from decam_snia.features.physics_features import HOST_SIM_COMPATIBLE  # noqa: E402
from decam_snia.features.round2_views import COSMO_NAMES, DESM_SIM_COMPATIBLE, real_5class  # noqa: E402
from decam_snia.features.round3_views import (  # noqa: E402
    AUX_NAMES,
    JOINT_DOMAIN_SHORTCUT_DROP,
    build_round3_tables,
    load_sim_aux_physics,
)
from decam_snia.io_utils import load_data, save_json  # noqa: E402
from decam_snia.training.strict_cv import (  # noqa: E402
    FitAudit,
    MemberSpec,
    TrackAData,
    blend_groups,
    calibrate_member,
    fixed_sim_model,
    logit,
    paired_member_from_folds,
    run_member,
    stack_ridge,
    stack_simplex_nested,
)

warnings.filterwarnings("ignore", message=".*eval_set.*")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
P = Paths()
OUT = P.artifacts / "round3"
BANK = P.artifacts / "round2" / "sim_template_bank.npz"   # sim-only bank re-used; tpl-r3.0 changes the fit only
AUX_CACHE = OUT / "sim_aux_physics.npz"
RAW_SIM_DIR = P.root / "data" / "raw" / "simulations"
REGIMES = ("lc_only", "phot_all", "des_matched")
N_TR, N_VAL = 356, 76
W_SIM_GRID = (0.5, 1.0, 1.5)
SD = 3.5


def _dump(obj, name):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    tmp.replace(OUT / name)


def _load(name):
    with open(OUT / name, "rb") as fh:
        return pickle.load(fh)


def splits_sha():
    return hashlib.sha256((P.processed / "splits.json").read_bytes()).hexdigest()


def get_tables(verbose=False, n_jobs=18):
    cat, store = load_data(P)
    T = build_round3_tables(cat, store, P.processed, BANK, n_jobs=n_jobs, verbose=verbose)
    return cat, store, T


def labels(T):
    y = T.A["train"]["y"].to_numpy()
    yv = T.A["val"]["y"].to_numpy()
    folds = T.A["train"]["cv_fold"].to_numpy().astype(int)
    return y, yv, folds, real_5class(T.A["train"]), (T.sim_y4 == 0).astype(int)


# ============================================================================================
# features (+ domain-shift diagnostic on Track A *train* features vs sims; no labels used)
# ============================================================================================
def domain_auc(X_real, X_sim, seed=0):
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import StratifiedKFold
    X = np.concatenate([X_real, X_sim])
    d = np.r_[np.ones(len(X_real)), np.zeros(len(X_sim))].astype(int)
    p = np.zeros(len(X))
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, d):
        m = LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=40, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, random_state=seed, n_jobs=8,
                           verbose=-1)
        wd = np.where(d[a] == 1, 0.5 / d[a].mean(), 0.5 / (1 - d[a].mean()))
        m.fit(X[a], d[a], sample_weight=wd)
        p[b] = m.predict_proba(X[b])[:, 1]
    ps = np.clip(p[len(X_real):], 1e-4, 1 - 1e-4)
    o = ps / (1 - ps)
    ess = float(o.sum() ** 2 / (o ** 2).sum() / len(o))
    return roc_auc(d, p), ess


def stage_features():
    t = time.time()
    cat, _, T = get_tables(verbose=True)
    aux = load_sim_aux_physics(T.sim_cat, RAW_SIM_DIR, AUX_CACHE)
    info = {"aux": {"names": list(AUX_NAMES), "n_found": int(aux["n_found"]),
                    "valid_frac": dict(zip(AUX_NAMES, np.asarray(aux["mask"]).mean(0).round(4).tolist()))},
            "shapes": {}, "domain": {}}
    for r in REGIMES:
        Xr, nr = T.view("train", r, sim_compatible=True)
        Xs, ns = T.sim_view(r)
        assert nr == ns and not (set(ns) & set(JOINT_DOMAIN_SHORTCUT_DROP))
        full = T.view("train", r)[1]
        info["shapes"][r] = {"real_full": len(full), "sim_compatible": len(ns),
                             "n_dropped": len(set(JOINT_DOMAIN_SHORTCUT_DROP) & set(full))}
        auc, ess = domain_auc(Xr, Xs)
        info["domain"][r] = {"domain_auc_r3_view": auc, "propensity_ess_frac": ess}
        print(f"[features] {r}: full {len(full)} cols, sim-compatible {len(ns)} cols | Domain AUC {auc:.4f} "
              f"ESS {ess:.2f}", flush=True)
    info["bank"] = T.bank_meta
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "features_info.json").write_text(json.dumps(_round(info), indent=1))
    print(f"[features] done ({time.time() - t:.0f}s)", flush=True)


# ============================================================================================
# sim prior
# ============================================================================================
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


# ============================================================================================
# tabular
# ============================================================================================
def make_data(T, reg, view, prior=None):
    y, yv, folds, y5, ysim = labels(T)
    ids = {s: T.A[s]["snid"].to_numpy() for s in ("train", "val", "test")}
    if view == "joint":
        X = {s: T.view(s, reg, sim_compatible=True) for s in ids}
        Xs, ns = T.sim_view(reg)
        assert X["train"][1] == ns and not (set(ns) & set(JOINT_DOMAIN_SHORTCUT_DROP))
        return TrackAData(X["train"][0], y, folds, ids["train"], X["val"][0], yv, ids["val"], X["test"][0],
                          ids["test"], ns, Xs, ysim, y5_tr=y5, y_sim4=T.sim_y4)
    X = {}
    for s in ids:
        Xv, names = T.view(s, reg)
        X[s] = np.concatenate([Xv, prior_block(prior[reg], s)], 1)
    names = validate_feature_columns(names + PRIOR_NAMES, reg)
    return TrackAData(X["train"], y, folds, ids["train"], X["val"], yv, ids["val"], X["test"], ids["test"], names,
                      y5_tr=y5)


def joint5_specs(w_sim, n_jobs):
    base = dict(use_sim=True, w_sim=w_sim, n_classes=5, sim_weighting="subtype", prop_power=0.0, n_jobs=n_jobs)
    return [
        MemberSpec("joint5_lgbm", "lgbm", dict(num_leaves=15, max_depth=4, n_estimators=2000, learning_rate=0.03,
                                               min_child_samples=12, reg_alpha=0.5, reg_lambda=3.0,
                                               colsample_bytree=0.5, subsample=0.8), **base),
        MemberSpec("joint5_xgb", "xgb", dict(max_depth=4, n_estimators=2000, learning_rate=0.03, min_child_weight=3.0,
                                             reg_alpha=0.5, reg_lambda=3.0, colsample_bytree=0.5, subsample=0.8),
                   **base),
        MemberSpec("joint5_cat", "cat", dict(iterations=1500, depth=5, learning_rate=0.05, l2_leaf_reg=6.0, rsm=0.5),
                   **base),
        MemberSpec("joint5_hgb", "hgb", dict(max_iter=400, max_depth=4, learning_rate=0.04, min_samples_leaf=12,
                                             l2_regularization=2.0, max_features=0.5), **base),
    ]


def prior_specs(n_jobs):
    return [
        MemberSpec("prior_lgbm", "lgbm", dict(num_leaves=15, max_depth=4, min_child_samples=12, reg_lambda=3.0),
                   n_jobs=n_jobs),
        MemberSpec("prior_cat", "cat", dict(depth=4, l2_leaf_reg=6.0), n_jobs=n_jobs),
        MemberSpec("prior_xgb", "xgb", dict(max_depth=4, min_child_weight=3.0, reg_lambda=3.0), n_jobs=n_jobs),
        MemberSpec("prior_rbf_svm", "rbf_svm", dict(top_k=80, C=1.0), early_stop=False),
        MemberSpec("prior_enet", "enet", dict(top_k=80, C=0.05, l1_ratio=0.3), early_stop=False),
        MemberSpec("prior_logreg", "logreg_clean", dict(top_k=80, C=0.03), early_stop=False),
    ]


def stage_tabular(regimes=REGIMES, only=None, n_jobs=6, w_sim=None):
    _limit_threads(n_jobs)
    _, _, T = get_tables()
    prior = _load("sim_prior.pkl")
    y, yv, folds, *_ = labels(T)
    for reg in regimes:
        fn = f"tabular_{reg}.pkl"
        res = _load(fn) if (only and (OUT / fn).exists()) else {}
        audit = FitAudit(set(T.A["val"]["snid"]), set(T.A["test"]["snid"]))
        Dj = make_data(T, reg, "joint")
        Dp = make_data(T, reg, "prior", prior)

        def run(spec, D):
            t = time.time()
            r = run_member(spec, D, audit)
            r["n_features"] = len(D.names)
            print(f"[tabular] {reg:11s} {spec.name:16s} w_sim={spec.w_sim if spec.use_sim else '-'} "
                  f"OOF {roc_auc(y, r['oof']):.4f} Val {roc_auc(yv, r['val']):.4f} "
                  f"innerAUC {inner_auc(r, y):.4f} ({time.time() - t:.0f}s)", flush=True)
            return r

        want = lambda n: only is None or n in only  # noqa: E731
        done = set()
        if w_sim is None and want("joint5_lgbm"):
            sweep = {}
            for ws in W_SIM_GRID:
                spec = [s for s in joint5_specs(ws, n_jobs) if s.name == "joint5_lgbm"][0]
                r = run(spec, Dj)
                sweep[ws] = {"inner_auc": inner_auc(r, y), "run": r}
            best = max(sweep, key=lambda w: (round(sweep[w]["inner_auc"], 5), -w))
            ws_reg = float(best)
            res["joint5_lgbm"] = sweep[best]["run"]
            done.add("joint5_lgbm")
            res["_w_sim_sweep"] = {"grid": list(W_SIM_GRID),
                                   "inner_auc": {str(w): sweep[w]["inner_auc"] for w in sweep},
                                   "chosen": ws_reg, "rule": "argmax mean inner-OOF AUC inside tr_k (tie → smaller)"}
            print(f"[tabular] {reg} w_sim sweep {res['_w_sim_sweep']['inner_auc']} → {ws_reg}", flush=True)
        else:
            ws_reg = float(w_sim if w_sim is not None else res.get("_w_sim_sweep", {}).get("chosen", 1.0))
        for spec in joint5_specs(ws_reg, n_jobs):
            if spec.name not in done and want(spec.name):
                res[spec.name] = run(spec, Dj)
        for spec in prior_specs(n_jobs):
            if want(spec.name):
                res[spec.name] = run(spec, Dp)
        res["_w_sim"] = ws_reg
        res["_n_features"] = {"joint": len(Dj.names), "prior": len(Dp.names)}
        audit.assert_clean()
        prev = res.get("_audit_records", [])
        res["_audit"] = audit.summary() | {"n_fit_records_total": len(prev) + len(audit.records)}
        res["_audit_records"] = prev + [{"model": r["model"], "fold": r["fold"], "purpose": r["purpose"]}
                                        for r in audit.records]
        _dump(res, fn)


# ============================================================================================
# neural (GP-ResNet1D + GP-PatchTransformer, Stage-2 physics aux heads, 5 seeds / fold)
# ============================================================================================
NEURAL = (  # name, arch, regime, ctx kind, aux_w
    ("gp_resnet1d", "resnet", "lc_only", None, 0.15),
    ("gp_resnet1d_host", "resnet", "phot_all", "host", 0.15),
    ("gp_resnet1d_desm", "resnet", "des_matched", "desm", 0.15),
    ("gp_patch_tfm", "patch", "lc_only", None, 0.25),
    ("gp_patch_tfm_host", "patch", "phot_all", "host", 0.25),
    ("gp_patch_tfm_desm", "patch", "des_matched", "desm", 0.25),
)
HOST_CTX = tuple(c for c in HOST_SIM_COMPATIBLE if c not in JOINT_DOMAIN_SHORTCUT_DROP)
DESM_CTX = HOST_CTX + tuple(DESM_SIM_COMPATIBLE) + tuple(COSMO_NAMES)


def stage_neural(seed=42, only=None, n_seeds=5):
    import torch

    from decam_snia.training import curriculum as CU

    seed_everything(seed)
    dev = get_device()
    _, _, T = get_tables()
    y, yv, folds, *_ = labels(T)
    snid_tr = T.A["train"]["snid"].to_numpy()
    y4 = T.sim_y4
    aux = load_sim_aux_physics(T.sim_cat, RAW_SIM_DIR, AUX_CACHE)
    A, M = np.asarray(aux["targets"], np.float32), np.asarray(aux["mask"], bool)
    assert A.shape == (len(y4), len(AUX_NAMES))
    validate_feature_columns(list(HOST_CTX), "phot_all")
    validate_feature_columns(list(DESM_CTX), "des_matched")

    def cols(kind):
        names = list(HOST_CTX) if kind == "host" else list(DESM_CTX)

        def f(b):
            parts = [b["host"][list(HOST_CTX)]]
            if kind == "desm":
                parts += [b["desm"][list(DESM_SIM_COMPATIBLE)], b["cosmo"][list(COSMO_NAMES)]]
            df = pd.concat([p.reset_index(drop=True) for p in parts], axis=1)
            assert list(df.columns) == names
            return df.to_numpy(np.float64)
        return f

    G = {s: T.grids[s] for s in ("train", "val", "test")}
    Gs = T.grids["sim"]
    for name, arch, reg, ckind, aux_w in NEURAL:
        if only and name not in only:
            continue
        audit = FitAudit(set(T.A["val"]["snid"]), set(T.A["test"]["snid"]))
        t = time.time()
        if ckind is None:
            cs, C, dim = None, None, 0
        else:
            sc = CU.SimContextScaler(cols(ckind)(T.sim_blocks))      # fit on simulations only
            cs = sc.transform(cols(ckind)(T.sim_blocks))
            C = {s: sc.transform(cols(ckind)(T.blocks[s])) for s in ("train", "val", "test")}
            dim = cs.shape[1]
        lr2 = 2e-3 if arch == "resnet" else 1e-3
        m2 = CU.gpr_stage2(Gs, y4, cs, dev, epochs=40, seed=seed, ctx_dim=dim, arch=arch, aux_targets=A, aux_mask=M,
                           aux_w=aux_w, lr=lr2)
        st2 = {k: v.detach().cpu() for k, v in m2.state_dict().items()}
        pz = {s: CU.gpr_proba(m2, G[s], None if C is None else C[s], dev)[:, 0] for s in ("train", "val")}
        # stage-2 aux-head quality on simulations (in-sample, diagnostics only)
        with torch.no_grad():
            xb = CU._crop(torch.from_numpy(Gs[:2048]).to(dev), torch.zeros(min(2048, len(Gs)), dtype=torch.long,
                                                                           device=dev))
            cb = None if cs is None else torch.from_numpy(cs[:2048]).to(dev)
            pa = m2(xb, cb, return_aux=True)[1].float().cpu().numpy()
        corr = {AUX_NAMES[j]: float(np.corrcoef(pa[M[:2048, j], j], A[:2048][M[:2048, j], j])[0, 1])
                for j in range(len(AUX_NAMES)) if M[:2048, j].sum() > 10}
        zs = {"train_auc": roc_auc(y, pz["train"]), "val_auc": roc_auc(yv, pz["val"]), "aux_corr_sim_insample": corr}
        print(f"[neural] {name} stage2 zero-shot Train {zs['train_auc']:.4f} Val {zs['val_auc']:.4f} aux r="
              f"{ {k: round(v, 2) for k, v in corr.items()} } ({time.time() - t:.0f}s)", flush=True)
        r = CU.stage3_folds_gpr(st2, G["train"], y, folds, G["val"], G["test"], Gs, y4, dev, ctx=C, ctx_sim=cs,
                                epochs=25, swa_last=6, replay_frac=0.25, n_seeds=n_seeds, seed=seed, audit=audit,
                                snid_tr=snid_tr, name=name, ctx_dim=dim, arch=arch, aux_dim=len(AUX_NAMES),
                                verbose=True)
        audit.assert_clean()
        r |= {"name": name, "regime": reg, "arch": arch, "aux_w": aux_w, "n_seeds": n_seeds,
              "ctx_cols": None if ckind is None else (list(HOST_CTX) if ckind == "host" else list(DESM_CTX)),
              "zero_shot_stage2": zs, "_audit": audit.summary(),
              "_audit_records": [{"model": q["model"], "fold": q["fold"], "purpose": q["purpose"]}
                                 for q in audit.records]}
        res = _load("neural.pkl") if (OUT / "neural.pkl").exists() else {}
        res[name] = r
        _dump(res, "neural.pkl")
        print(f"[neural] {name} OOF {roc_auc(y, r['oof']):.4f} Val {roc_auc(yv, r['val']):.4f} "
              f"innerAUC {inner_auc(r, y):.4f} ({time.time() - t:.0f}s)", flush=True)
        del m2
        torch.cuda.empty_cache()


# ============================================================================================
# report
# ============================================================================================
NEURAL_FOR = {"lc_only": ("gp_resnet1d", "gp_patch_tfm"),
              "phot_all": ("gp_resnet1d_host", "gp_patch_tfm_host"),
              "des_matched": ("gp_resnet1d_desm", "gp_patch_tfm_desm")}
JOINT5 = ("joint5_xgb", "joint5_lgbm", "joint5_cat", "joint5_hgb")
PRIOR_GBDT = ("prior_lgbm", "prior_cat", "prior_xgb")
FAMILIES = ("fam_gp_resnet", "fam_gp_patch", "fam_joint5", "fam_prior_kernel")
ENSEMBLES = ("blend_gp_neural", "blend_balanced_3fam", "blend_gp_heavy_3fam", "blend_gp_plus_joint5_50_50",
             "stack_simplex_fam", "stack_ridge_fam")
#: pre-registered fixed family weights (resnet, patch, joint5, prior_kernel)
FIXED_BLENDS = {
    "blend_gp_neural": (0.60, 0.40, 0.0, 0.0),
    "blend_balanced_3fam": (0.25, 0.15, 0.35, 0.25),
    "blend_gp_heavy_3fam": (0.30, 0.20, 0.30, 0.20),
    "blend_gp_plus_joint5_50_50": (0.30, 0.20, 0.50, 0.0),
}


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
        v = neu[k]
        mem[k] = paired_member_from_folds(k, v["oof"], v["val_folds"], v["test_folds"]) | {"inner": v["inner"]}
    return mem


def _named(m, name):
    m["name"] = name
    return m


def build_families(reg, cal, y, folds, audit, snid_tr):
    """Each family = fixed logit blend of sd-scaled members, itself re-standardized with ``sd_scale``."""
    res_n, patch_n = NEURAL_FOR[reg]
    raw = {
        "fam_gp_resnet": blend_groups([(1.0, [cal[res_n]])]),
        "fam_gp_patch": blend_groups([(1.0, [cal[patch_n]])]),
        "fam_joint5": blend_groups([(1.0, [cal[n] for n in JOINT5])]),
        "fam_prior_kernel": blend_groups([(0.40, [cal[n] for n in PRIOR_GBDT]), (0.35, [cal["prior_rbf_svm"]]),
                                          (0.15, [cal["prior_enet"]]), (0.10, [cal["prior_logreg"]])]),
    }
    return {n: calibrate_member(_named(raw[n], n), y, folds, audit, snid_tr, mode="sd_scale") for n in FAMILIES}


def build_ensembles(fam, y, folds, audit, snid_tr):
    F = [fam[n] for n in FAMILIES]
    ens = {}
    for name, w in FIXED_BLENDS.items():
        ens[name] = blend_groups([(wi, [f]) for wi, f in zip(w, F) if wi > 0])
    ens["stack_simplex_fam"] = stack_simplex_nested(F, y, folds, l2=0.15, audit=audit, snid_tr=snid_tr,
                                                    name="stack_simplex_fam", return_inner=True)
    ens["stack_ridge_fam"] = stack_ridge(F, y, folds, C=0.5, audit=audit, snid_tr=snid_tr, return_inner=True)
    for k in ens:
        ens[k]["name"] = k
    return ens


RANK_KEYS = ("roc_auc", "pr_auc", "purity_at_eff90", "purity_at_eff95")


def _block(df, yy, p_raw, p_cal, tau, des_p=None):
    """Ranking metrics on the (sd-scaled) raw scores; Brier / ECE / thresholded metrics on the
    empirical-prior ``reg_zplatt`` calibrated probabilities."""
    out = scalar(yy, p_cal, tau)
    raw = scalar(yy, p_raw, 0.5)
    for k in RANK_KEYS:
        out[k] = raw[k]
    out["roc_auc_after_prob_calibration"] = roc_auc(yy, p_cal)
    out["brier_uncalibrated"] = raw["brier"]
    out["subtype_errors_tau05"] = subtype_errors(df, p_cal)
    out["n_errors_tau05"] = int(((p_cal >= 0.5) != (yy == 1)).sum())
    if des_p is not None:
        out["paired_vs_des_prob_snn_main"] = paired_bootstrap_delta_auc(yy, p_raw, des_p, n_boot=1000)
    return out


def evaluate_trainval(m, mc, T, des):
    A = T.A
    y, yv = A["train"]["y"].to_numpy(), A["val"]["y"].to_numpy()
    tau = tune_threshold_f1(y, mc["oof"])
    return {"tau_star_from_train_oof": tau,
            "oof_train": _block(A["train"], y, m["oof"], mc["oof"], tau, des["train"]) | {
                "oof_logit_std": float(np.std(logit(m["oof"])))},
            "val": _block(A["val"], yv, m["val"], mc["val"], tau, des["val"])}


def stage_report(write_docs=True):
    _, _, T = get_tables()
    y, yv, folds, *_ = labels(T)
    prior = _load("sim_prior.pkl")
    tab = {r: _load(f"tabular_{r}.pkl") for r in REGIMES}
    neu = _load("neural.pkl")
    des = {s: T.A[s]["prob_snn_main"].to_numpy(np.float64) for s in ("train", "val", "test")}
    snid_tr = T.A["train"]["snid"].to_numpy()
    audit = FitAudit(set(T.A["val"]["snid"]), set(T.A["test"]["snid"]))

    results = {"regimes": {}, "des_prob_snn_main": {}}
    allpreds, allcal = {}, {}
    for reg in REGIMES:
        mem = regime_members(reg, prior, tab, neu, folds)
        cal = {n: calibrate_member(m, y, folds, audit, snid_tr, mode="sd_scale") for n, m in mem.items()}
        fam = build_families(reg, cal, y, folds, audit, snid_tr)
        ens = build_ensembles(fam, y, folds, audit, snid_tr)
        models = {**cal, **fam, **ens}
        pcal = {n: calibrate_member(_named(dict(m), n), y, folds, audit, snid_tr, mode="reg_zplatt")
                for n, m in models.items()}
        rr = {}
        for name, m in models.items():
            kind = "ensemble" if name in ens else ("family" if name in fam else "member")
            rr[name] = {"kind": kind} | evaluate_trainval(m, pcal[name], T, des)
            rr[name]["inner_auc_mean"] = inner_auc(m, y)
            rr[name]["prob_calib_ab_per_fold"] = pcal[name]["calib_ab"]
            rr[name]["prob_calib_auc_drift_oof"] = abs(rr[name]["oof_train"]["roc_auc_after_prob_calibration"]
                                                       - rr[name]["oof_train"]["roc_auc"])
            if name in mem:
                rr[name]["raw_uncalibrated"] = {"oof_auc": roc_auc(y, mem[name]["oof"]),
                                                "val_auc": roc_auc(yv, mem[name]["val"]),
                                                "oof_logit_std": float(np.std(logit(mem[name]["oof"])))}
                rr[name]["sd_scale_per_fold"] = [a for a, _ in cal[name]["calib_ab"]]
            if name in ens:
                for key in ("members", "weights", "coefs", "simplex"):
                    if key in m:
                        rr[name][key] = m[key]
        S = {n: (N_TR * rr[n]["oof_train"]["roc_auc"] + N_VAL * rr[n]["val"]["roc_auc"]) / (N_TR + N_VAL)
             for n in ens}
        final = max(S, key=lambda n: (S[n], rr[n]["oof_train"]["pr_auc"]))
        results["regimes"][reg] = {
            "models": rr, "final_model": final, "n_weighted_score": S, "families": list(FAMILIES),
            "family_members": {"fam_gp_resnet": [NEURAL_FOR[reg][0]], "fam_gp_patch": [NEURAL_FOR[reg][1]],
                               "fam_joint5": list(JOINT5),
                               "fam_prior_kernel": {"0.40": list(PRIOR_GBDT), "0.35": ["prior_rbf_svm"],
                                                    "0.15": ["prior_enet"], "0.10": ["prior_logreg"]}},
            "fixed_blend_family_weights": {k: dict(zip(FAMILIES, v)) for k, v in FIXED_BLENDS.items()},
            "selection_rule": "argmax over the 6 pre-registered ensembles of S = (356*OOF_AUC + 76*Val_AUC)/432; "
                              "tie-break OOF PR-AUC; computed before any Test metric",
            "w_sim": tab[reg].get("_w_sim"), "w_sim_sweep": tab[reg].get("_w_sim_sweep"),
            "n_features": tab[reg].get("_n_features")}
        allpreds[reg], allcal[reg] = models, pcal
        print(f"[report] {reg}: final = {final} (S {S[final]:.4f}; OOF {rr[final]['oof_train']['roc_auc']:.4f}, "
              f"Val {rr[final]['val']['roc_auc']:.4f})", flush=True)
    audit.assert_clean()
    for s, yy in (("train", y), ("val", yv)):
        results["des_prob_snn_main"][s] = scalar(yy, des[s], 0.5) | {
            "subtype_errors_tau05": subtype_errors(T.A[s], np.nan_to_num(des[s], nan=0.0))}
    results["selection_frozen_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    frozen = {reg: results["regimes"][reg]["final_model"] for reg in REGIMES}
    (OUT / "selection_frozen.json").write_text(json.dumps({"final": frozen, "utc": results["selection_frozen_utc"]}))

    # ================================================================ BLIND TEST (once, scalar only)
    yt = T.A["test"]["y"].to_numpy()
    results["des_prob_snn_main"]["test"] = scalar(yt, des["test"], 0.5) | {
        "ci95": bootstrap_ci(yt, des["test"], 0.5, n_boot=1000)}
    for reg in REGIMES:
        for name, m in allpreds[reg].items():
            rec = results["regimes"][reg]["models"][name]
            mc = allcal[reg][name]
            blk = scalar(yt, mc["test"], rec["tau_star_from_train_oof"])
            raw = scalar(yt, m["test"], 0.5)
            for k in RANK_KEYS:
                blk[k] = raw[k]
            blk["n_errors_tau05"] = int(((mc["test"] >= 0.5) != (yt == 1)).sum())
            blk["ci95"] = bootstrap_ci(yt, m["test"], 0.5, n_boot=1000)
            blk["paired_vs_des_prob_snn_main"] = paired_bootstrap_delta_auc(yt, m["test"], des["test"], n_boot=2000)
            rec["test"] = blk
    results["test_evaluated_once_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    assert {reg: results["regimes"][reg]["final_model"] for reg in REGIMES} == frozen

    pdir = P.artifacts / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    for reg in REGIMES:
        for name, m in allpreds[reg].items():
            mc = allcal[reg][name]
            pd.concat([
                pd.DataFrame({"snid": T.A["train"]["snid"], "split": "train", "cv_fold": folds, "y": y,
                              "p_ia": m["oof"], "p_ia_calibrated": mc["oof"], "is_oof": True}),
                pd.DataFrame({"snid": T.A["val"]["snid"], "split": "val", "cv_fold": -1, "y": yv, "p_ia": m["val"],
                              "p_ia_calibrated": mc["val"], "is_oof": False}),
                pd.DataFrame({"snid": T.A["test"]["snid"], "split": "test", "cv_fold": -1, "y": yt,
                              "p_ia": m["test"], "p_ia_calibrated": mc["test"], "is_oof": False}),
            ], ignore_index=True).to_parquet(pdir / f"round3_{reg}_{name}.parquet", index=False)

    finfo = json.loads((OUT / "features_info.json").read_text()) if (OUT / "features_info.json").exists() else {}
    neural_audits = {k: v.get("_audit") for k, v in neu.items() if not k.startswith("_")}
    results["sim_template_bank_meta"] = T.bank_meta
    results["provenance"] = {
        "splits_json_sha256": splits_sha(),
        "n": {"train": int(len(y)), "val": int(len(yv)), "test": int(len(yt)), "sims": int(len(T.sim_y4))},
        "features_info": finfo,
        "joint_domain_shortcut_drop": list(JOINT_DOMAIN_SHORTCUT_DROP),
        "sim_prior": {r: {k: {kk: vv for kk, vv in v.items() if kk.startswith("sim_")}
                          for k, v in prior[r]["families"].items()} for r in prior},
        "tabular_audits": {r: tab[r].get("_audit") for r in REGIMES},
        "neural_audits": neural_audits,
        "neural_stage_info": {k: {kk: vv for kk, vv in v.items() if kk in ("zero_shot_stage2", "regime", "arch",
                                                                          "aux_w", "n_seeds", "ctx_cols")}
                              for k, v in neu.items() if not k.startswith("_")},
        "report_audit": audit.summary(),
        "fit_audit_total_violations": int(sum(len((a or {}).get("violations", [])) for a in
                                              list(neural_audits.values()) + [tab[r].get("_audit") for r in REGIMES])
                                          + len(audit.violations())),
        "dropped_models": ["curriculum_transformer", "curriculum_transformer_host", "joint_cat_prop",
                           "joint_lgbm_prop", "ssl_joint5_lgbm", "ssl_joint5_cat", "prior_mlp"],
        "calibration": {"members_and_families": "sd_scale (sigma=3.5, zero intercept, fold-tr_k inner-OOF std)",
                        "probability_reporting": "reg_zplatt (unweighted, L2 a->3.5 (0.10), b->logit(prior) (0.25)) "
                                                 "for Brier/ECE/tau metrics; ROC/PR AUC on sd-scaled scores"},
    }
    path = P.artifacts / "iterations" / "round_3.json"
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
        return (f"| {reg} | {m['kind']} | `{name}` | {_fmt(o['roc_auc'])} | {_fmt(v['roc_auc'])} | {_fmt(s)} | "
                f"{_fmt(t['roc_auc'])} [{_fmt(t['ci95']['roc_auc'][0], 3)}, {_fmt(t['ci95']['roc_auc'][1], 3)}] | "
                f"{_fmt(o['pr_auc'])} | {_fmt(o['brier'])} | {o['n_errors_tau05']} | {v['n_errors_tau05']} |")

    pv = R["provenance"]
    fi = pv.get("features_info", {})
    lines = ["", "## Round 3 — sd_scale calibration, domain-aligned joint views, PrunedKernel, GP-PatchTransformer, "
             "balanced 4-family ensembles", "",
             f"Generated by `scripts/run_round3.py` (selection frozen {R['selection_frozen_utc']}, blind Test scored "
             f"once at {R['test_evaluated_once_utc']}). `splits.json` SHA-256 `{pv['splits_json_sha256']}` "
             f"(unchanged). Train OOF n={pv['n']['train']}, Val n={pv['n']['val']}, blind Test n={pv['n']['test']}; "
             f"sims n={pv['n']['sims']}. Fit-audit violations: {pv['fit_audit_total_violations']}.", "",
             "**Changes vs Round 2:** every member and family `sd_scale`-standardized (σ = 3.5, zero intercept; "
             "replaces per-fold class-balanced Platt); `tpl-r3.0` template fits (stretch [0.45, 1.65] × 13, 10% + "
             "0.03 error floors); 42 Sim-vs-Real shortcut columns dropped from every sim-compatible view (sim prior, "
             "`joint5_*`, neural context) but kept in the real-only `prior_*` view; `prop_power = 0`; tighter "
             "joint trees; `PrunedKernel` RBF-SVM / elastic-net / logistic (top-80 fold-isolated screening, no "
             "MissingIndicator); GP-ResNet1D + new GP-PatchTransformer with Stage-2 sim physics auxiliary heads, "
             "5 seeds/fold. Dropped: raw-token curriculum Transformers, propensity / binary joint members, Track B "
             "co-training, Torch MLP.", "",
             "**Selection rule (pre-registered):** argmax over the six candidate ensembles of "
             "S = (356·OOF_AUC + 76·Val_AUC)/432, tie-break OOF PR-AUC. ROC/PR-AUC on sd-scaled scores; Brier / "
             "err@0.5 on fold-`tr_k` empirical-prior `reg_zplatt` probabilities.", ""]
    for reg in R["regimes"]:
        rr = R["regimes"][reg]
        sw = rr.get("w_sim_sweep") or {}
        dom = (fi.get("domain") or {}).get(reg, {})
        lines.append(f"* {reg}: w_sim = {rr.get('w_sim')} (inner-OOF AUC sweep {sw.get('inner_auc')}); features "
                     f"{rr.get('n_features')}; Domain AUC (sim-compatible view, Track A train vs sims) "
                     f"{_fmt(dom.get('domain_auc_r3_view'))}, ESS {_fmt(dom.get('propensity_ess_frac'), 2)}")
    lines += ["", "### All models (sd-scaled members, families, ensembles)", "",
              "| regime | kind | model | Train OOF AUC | Val AUC | S | Test AUC [95% CI] | OOF PR-AUC | OOF Brier | "
              "OOF err@0.5 | Val err@0.5 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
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
        p = m["test"]["paired_vs_des_prob_snn_main"]
        lines.append(f"* **{reg}** → `{f}`: S {_fmt(R['regimes'][reg]['n_weighted_score'][f])}, OOF "
                     f"{_fmt(m['oof_train']['roc_auc'])}, Val {_fmt(m['val']['roc_auc'])}, **Test "
                     f"{_fmt(m['test']['roc_auc'])}** [{_fmt(m['test']['ci95']['roc_auc'][0], 3)}, "
                     f"{_fmt(m['test']['ci95']['roc_auc'][1], 3)}]; ΔAUC vs DES on Test {_fmt(p['delta'])} "
                     f"[{_fmt(p['lo'])}, {_fmt(p['hi'])}]; Test Brier {_fmt(m['test']['brier'])}, "
                     f"err@0.5 {m['test']['n_errors_tau05']}")
    subtypes = ("SNIa", "CC_II", "CC_Ibc", "SLSN", "AGN", "M-Star", "TDE")
    lines += ["", "### Remaining Train-OOF / Val errors at τ = 0.5 (final models, calibrated probabilities)", "",
              "| regime | split | " + " | ".join(subtypes) + " |", "|---|---|" + "---|" * len(subtypes)]
    for reg in R["regimes"]:
        f = R["regimes"][reg]["final_model"]
        for sp, key in (("Train OOF", "oof_train"), ("Val", "val")):
            se = R["regimes"][reg]["models"][f][key]["subtype_errors_tau05"]
            cells = ["–" if s not in se else f"{se[s].get('FN', se[s].get('FP'))}/{se[s]['n']}" for s in subtypes]
            lines.append(f"| {reg} | {sp} | " + " | ".join(cells) + " |")
    log = P.root / "docs" / "ITERATION_LOG.md"
    head = log.read_text() if log.exists() else "# Iteration log\n"
    marker = "\n## Round 3 — "
    if marker in head:
        head = head[: head.index(marker)]
    log.write_text(head.rstrip() + "\n" + "\n".join(lines) + "\n")
    print(f"[report] wrote {log}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["features", "sim_prior", "tabular", "neural", "report", "all"])
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--only", default=None, help="comma-separated member names (tabular / neural)")
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--w-sim", type=float, default=None, help="skip the inner-OOF w_sim sweep")
    ap.add_argument("--n-seeds", type=int, default=5)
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
        stage_neural(only=only, n_seeds=args.n_seeds)
    if args.stage in ("report", "all"):
        stage_report()
    assert splits_sha() == sha0, "splits.json changed during the run!"
    return 0


if __name__ == "__main__":
    sys.exit(main())
