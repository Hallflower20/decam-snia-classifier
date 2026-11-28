#!/usr/bin/env python
"""Round 1 end-to-end pipeline (strict fold-decoupled CV, three regimes, blind Test once at the end).

Stages (``--stage``; ``all`` runs them in order, intermediate results are cached in ``artifacts/round1/``):

``features``   GP / Bazin / spike physics + legacy tabular + photometric host views (Track A + sims)
``sim_prior``  sim-internal 5-fold 4-class XGBoost (lc_only, phot_all) → zero-real-label priors
``tabular``    strict 5-fold Joint Sim+Real GBDTs (XGB / LGBM / CatBoost / HGB) and Real+SimPrior
               GBDTs + L2-logistic + MLP for lc_only / phot_all / des_matched
``neural``     3-stage curriculum Transformer (visit/block SSL → sim 4-class → fold-isolated Track A)
               and attention BiGRU (sim 4-class → fold-isolated Track A; + host fusion for phot_all)
``report``     fold-paired stacking / blending, metrics on Train OOF + Val, then the **single** blind
               Test evaluation (scalar metrics + 95% bootstrap CIs) → ``artifacts/iterations/round_1.json``,
               ``artifacts/predictions/round1_*.parquet`` and ``docs/ITERATION_LOG.md``.

Test predictions are produced by every stage (fold-averaged), but **no Test metric is computed
anywhere except in ``report``**, after the final-model selection rule (mean of Train-OOF and Val
ROC-AUC) has been applied without looking at Test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from decam_snia.config import Paths, TransformerConfig, get_device, seed_everything
from decam_snia.data.dataset import validate_feature_columns
from decam_snia.data.store import load_sim_sample
from decam_snia.evaluation.metrics import (
    binary_metrics,
    bootstrap_ci,
    paired_bootstrap_delta_auc,
    roc_auc,
    tune_threshold_f1,
)
from decam_snia.features.physics_features import HOST_SIM_COMPATIBLE
from decam_snia.features.round1_views import SIM4_NAMES, build_tables
from decam_snia.io_utils import load_data, save_json
from decam_snia.training.strict_cv import (
    FitAudit,
    MemberSpec,
    TrackAData,
    blend_logit_mean,
    fixed_sim_model,
    logit,
    paired_member_from_folds,
    run_member,
    stack_ridge,
)

P = Paths()
OUT = P.artifacts / "round1"
REGIMES = ("lc_only", "phot_all", "des_matched")
SUBTYPES = ("SNIa", "CC_II", "CC_Ibc", "SLSN", "AGN", "M-Star", "TDE")
SUMMARY_METRICS = ("roc_auc", "pr_auc", "purity_at_eff90", "purity_at_eff95", "f1_tau05", "brier", "ece")


def _dump(obj, name):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "wb") as fh:
        pickle.dump(obj, fh)


def _load(name):
    with open(OUT / name, "rb") as fh:
        return pickle.load(fh)


def splits_sha():
    return hashlib.sha256((P.processed / "splits.json").read_bytes()).hexdigest()


# ============================================================================================
# Stage: features
# ============================================================================================
def get_tables(verbose=True):
    cat, store = load_data(P)
    T = build_tables(cat, store, P.processed, n_jobs=18, verbose=verbose)
    return cat, store, T


def labels(T):
    y = T.A["train"]["y"].to_numpy()
    yv = T.A["val"]["y"].to_numpy()
    folds = T.A["train"]["cv_fold"].to_numpy().astype(int)
    ysim = (T.sim_y4 == 0).astype(int)
    return y, yv, folds, ysim


def stage_features():
    t = time.time()
    _, _, T = get_tables()
    shapes = {r: list(T.view("train", r)[0].shape) for r in REGIMES}
    print(f"[features] {shapes} sims {T.sim_view('phot_all')[0].shape} ({time.time() - t:.0f}s)")


# ============================================================================================
# Stage: sim prior
# ============================================================================================
def _fit_sim4(Xa, ya, Xb, yb, seed):
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=2000, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                      min_child_weight=2, objective="multi:softprob", eval_metric="mlogloss",
                      early_stopping_rounds=50, tree_method="hist", random_state=seed, n_jobs=16, verbosity=0)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return m


def stage_sim_prior():
    _, _, T = get_tables(False)
    y, yv, folds, ysim = labels(T)
    out = {}
    for reg in ("lc_only", "phot_all"):
        Xs, ns = T.sim_view(reg)
        Xr = {s: T.view(s, reg, sim_compatible=True) for s in ("train", "val", "test")}
        assert all(Xr[s][1] == ns for s in Xr)
        t = time.time()
        (ptr, pva, pte), sim_oof = fixed_sim_model(_fit_sim4, Xs, T.sim_y4, [Xr[s][0] for s in ("train", "val", "test")])
        out[reg] = {"train": ptr, "val": pva, "test": pte, "sim_oof_auc_ia": roc_auc(ysim, sim_oof[:, 0]),
                    "sim_oof_acc4": float((sim_oof.argmax(1) == T.sim_y4).mean())}
        print(f"[sim_prior] {reg}: sim-internal AUC {out[reg]['sim_oof_auc_ia']:.4f} | zero-shot Train "
              f"{roc_auc(y, ptr[:, 0]):.4f} Val {roc_auc(yv, pva[:, 0]):.4f} ({time.time() - t:.0f}s)", flush=True)
    _dump(out, "sim_prior.pkl")


def prior_block(p4):
    lp = np.log(np.clip(p4, 1e-6, 1))
    return np.concatenate([p4[:, :1], logit(p4[:, 0])[:, None], lp], 1).astype(np.float32)


PRIOR_NAMES = ["p_sim_ia", "logit_sim_ia"] + [f"log_p_sim_{c.lower()}" for c in SIM4_NAMES]


# ============================================================================================
# Stage: tabular
# ============================================================================================
def tabular_specs(reg: str) -> list[tuple[MemberSpec, str]]:
    """(spec, data-view) pairs. Views: ``joint`` (sim-compatible features + sims), ``prior`` (full
    regime features + 4-class sim prior)."""
    deep = dict(max_depth=5, n_estimators=2000, learning_rate=0.05)
    specs = []
    if reg in ("lc_only", "phot_all"):
        specs += [
            (MemberSpec("joint_xgb", "xgb", deep, use_sim=True, w_sim=3.0), "joint"),
            (MemberSpec("joint_lgbm", "lgbm", dict(num_leaves=31, max_depth=6, n_estimators=2000, learning_rate=0.05,
                                                    min_child_samples=10), use_sim=True, w_sim=1.0), "joint"),
            (MemberSpec("joint_cat", "cat", dict(iterations=1200, depth=5, learning_rate=0.08), use_sim=True,
                        w_sim=1.0), "joint"),
            (MemberSpec("joint_hgb", "hgb", dict(max_iter=1000, max_depth=6, learning_rate=0.05, min_samples_leaf=10),
                        use_sim=True, w_sim=1.0), "joint"),
        ]
    specs += [
        (MemberSpec("prior_xgb", "xgb"), "prior"),
        (MemberSpec("prior_lgbm", "lgbm"), "prior"),
        (MemberSpec("prior_cat", "cat"), "prior"),
        (MemberSpec("prior_hgb", "hgb"), "prior"),
        (MemberSpec("prior_logreg", "logreg", dict(C=0.02), early_stop=False), "prior"),
        (MemberSpec("prior_mlp", "mlp", dict(alpha=0.1), early_stop=False), "prior"),
    ]
    return specs


def make_data(T, reg, view, prior):
    y, yv, folds, ysim = labels(T)
    ids = {s: T.A[s]["snid"].to_numpy() for s in ("train", "val", "test")}
    if view == "joint":
        X = {s: T.view(s, reg, sim_compatible=True) for s in ids}
        Xs, ns = T.sim_view(reg)
        assert X["train"][1] == ns
        return TrackAData(X["train"][0], y, folds, ids["train"], X["val"][0], yv, ids["val"], X["test"][0],
                          ids["test"], ns, Xs, ysim)
    preg = "phot_all" if reg in ("phot_all", "des_matched") else "lc_only"
    X = {}
    for i, s in enumerate(ids):
        Xv, names = T.view(s, reg)
        X[s] = np.concatenate([Xv, prior_block(prior[preg][s])], 1)
    names = validate_feature_columns(names + PRIOR_NAMES, reg)
    return TrackAData(X["train"], y, folds, ids["train"], X["val"], yv, ids["val"], X["test"], ids["test"], names)


def stage_tabular(regimes=REGIMES, only=None):
    _, _, T = get_tables(False)
    prior = _load("sim_prior.pkl")
    y, yv, folds, _ = labels(T)
    for reg in regimes:
        res = _load(f"tabular_{reg}.pkl") if (only and (OUT / f"tabular_{reg}.pkl").exists()) else {}
        res.pop("_audit", None)
        audit = FitAudit(set(T.A["val"]["snid"]), set(T.A["test"]["snid"]))
        cache = {}
        for spec, view in tabular_specs(reg):
            if only and spec.name not in only:
                continue
            if view not in cache:
                cache[view] = make_data(T, reg, view, prior)
            t = time.time()
            r = run_member(spec, cache[view], audit)
            r["view"], r["n_features"] = view, len(cache[view].names)
            res[spec.name] = r
            print(f"[tabular] {reg:11s} {spec.name:13s} OOF {roc_auc(y, r['oof']):.4f} Val {roc_auc(yv, r['val']):.4f} "
                  f"({time.time() - t:.0f}s)", flush=True)
        audit.assert_clean()
        res["_audit"] = audit.summary()
        _dump(res, f"tabular_{reg}.pkl")


# ============================================================================================
# Stage: neural
# ============================================================================================
def stage_neural(ssl_epochs=40, s2_epochs=25, s3_epochs=30, seed=42, skip_transformer=False):
    import torch

    from decam_snia.training import curriculum as CU
    from decam_snia.training.pretrain_transformer import fit_gobs_scaler, ssl_holdout_mask

    seed_everything(seed)
    dev = get_device()
    cat, store, T = get_tables(False)
    y, yv, folds, _ = labels(T)
    sim_cat, sim_store = load_sim_sample(P.processed / "sim_sample_catalog.parquet",
                                         P.processed / "sim_sample_lightcurves.parquet")
    assert (sim_cat["sim_uid"].to_numpy() == T.sim_cat["sim_uid"].to_numpy()).all()
    sim_lcs = sim_store.get_many(sim_cat["sim_id"])
    y4 = T.sim_y4
    L = {s: store.get_many(T.A[s]["snid"]) for s in ("train", "val", "test")}
    snid_tr = T.A["train"]["snid"].to_numpy()
    audit = FitAudit(set(T.A["val"]["snid"]), set(T.A["test"]["snid"]))
    res = _load("neural.pkl") if (OUT / "neural.pkl").exists() else {}
    mdir = OUT / "models"
    mdir.mkdir(parents=True, exist_ok=True)

    if not skip_transformer:
        tcfg = TransformerConfig(n_feat=8, band_pool=True)
        ssl_snids = cat.loc[(cat["split"] == "train") & cat["has_valid_lc"], "snid"].to_numpy()
        assert not (set(ssl_snids) & (audit.val_snids | audit.test_snids))
        real_lcs = store.get_many(ssl_snids)
        ho_r = ssl_holdout_mask(ssl_snids)
        ho_s = ssl_holdout_mask(sim_cat["sim_id"].to_numpy())
        tr_l = [lc for lc, h in zip(real_lcs, ho_r) if not h] + [lc for lc, h in zip(sim_lcs, ho_s) if not h]
        ho_l = [lc for lc, h in zip(real_lcs, ho_r) if h] + [lc for lc, h in zip(sim_lcs, ho_s) if h]
        scaler = fit_gobs_scaler(tr_l)
        t = time.time()
        p1 = mdir / "stage1_ssl.pt"
        if p1.exists():
            st1 = torch.load(p1, map_location="cpu", weights_only=False)["state_dict"]
            h1 = {"loaded": True}
        else:
            m1, h1 = CU.stage1_ssl(tr_l, ho_l, scaler, tcfg, ssl_epochs, dev, seed)
            st1 = {k: v.detach().cpu() for k, v in m1.state_dict().items()}
            torch.save({"state_dict": st1, "tcfg": tcfg.__dict__, "gobs_scaler": scaler.state_dict()}, p1)
        print(f"[neural] stage1 SSL n_train={len(tr_l)} n_holdout={len(ho_l)} ({time.time() - t:.0f}s)", flush=True)
        t = time.time()
        m2, h2 = CU.stage2_sim_transformer(st1, tcfg, sim_lcs, y4, scaler, dev, s2_epochs, seed, verbose=True)
        st2 = {k: v.detach().cpu() for k, v in m2.state_dict().items()}
        torch.save({"state_dict": st2, "tcfg": tcfg.__dict__}, mdir / "stage2_sim_transformer.pt")
        p_zero = {s: CU.transformer_proba(m2, L[s], scaler, tcfg.n_feat, dev)[:, 0] for s in L}
        print(f"[neural] stage2 sim-4class transformer zero-shot Train {roc_auc(y, p_zero['train']):.4f} "
              f"Val {roc_auc(yv, p_zero['val']):.4f} ({time.time() - t:.0f}s)", flush=True)
        del m2
        torch.cuda.empty_cache()
        t = time.time()
        r = CU.stage3_folds_transformer(st2, tcfg, L["train"], y, folds, L["val"], L["test"], scaler, sim_lcs, y4,
                                        dev, s3_epochs, 0.15, 3, seed, audit, snid_tr, verbose=False)
        r["name"] = "curriculum_transformer"
        r["stage1"] = {k: v for k, v in h1.items() if not isinstance(v, list)}
        r["stage2"] = h2
        r["zero_shot_stage2"] = {"train_auc": roc_auc(y, p_zero["train"]), "val_auc": roc_auc(yv, p_zero["val"])}
        res["curriculum_transformer"] = r
        print(f"[neural] curriculum_transformer OOF {roc_auc(y, r['oof']):.4f} Val {roc_auc(yv, r['val']):.4f} "
              f"({time.time() - t:.0f}s)", flush=True)
        _dump(res, "neural.pkl")

    for name, use_host in (("curriculum_bigru", False), ("curriculum_bigru_host", True)):
        t = time.time()
        Hs = T.sim_host[list(HOST_SIM_COMPATIBLE)].to_numpy(np.float64) if use_host else None
        ri = CU.RNNInputs(sim_lcs, Hs)
        H = {s: T.host[s][list(HOST_SIM_COMPATIBLE)].to_numpy(np.float64) if use_host else None for s in L}
        Xs = ri.transform(sim_lcs, Hs)
        X = {s: ri.transform(L[s], H[s]) for s in L}
        mr, hr = CU.stage2_sim_rnn(Xs, y4, ri.dim, dev, 40, seed, verbose=False)
        st = {k: v.detach().cpu() for k, v in mr.state_dict().items()}
        p_zero = {s: CU.rnn_proba(mr, X[s], dev)[:, 0] for s in X}
        r = CU.stage3_folds_rnn(st, ri.dim, X["train"], y, folds, X["val"], X["test"], Xs, y4, dev, 40, 0.15, 3, seed,
                                audit, snid_tr, name=name)
        r["name"] = name
        r["regime"] = "phot_all" if use_host else "lc_only"
        r["zero_shot_stage2"] = {"train_auc": roc_auc(y, p_zero["train"]), "val_auc": roc_auc(yv, p_zero["val"])}
        res[name] = r
        print(f"[neural] {name} stage2 zero-shot Train {r['zero_shot_stage2']['train_auc']:.4f} | OOF "
              f"{roc_auc(y, r['oof']):.4f} Val {roc_auc(yv, r['val']):.4f} ({time.time() - t:.0f}s)", flush=True)
        _dump(res, "neural.pkl")
    audit.assert_clean()
    res["_audit"] = audit.summary()
    _dump(res, "neural.pkl")


# ============================================================================================
# Stage: report
# ============================================================================================
def _sim_member(prior, reg):
    """Zero-real-label sim prior as a strictly decoupled member (any real row is out-of-sample)."""
    p = prior[reg]
    m = paired_member_from_folds(f"sim_prior_xgb4", p["train"][:, 0], np.repeat(p["val"][None, :, 0], 5, 0),
                                 np.repeat(p["test"][None, :, 0], 5, 0))
    return m


def _with_inner(m, folds):
    if "inner" in m:
        return m
    m = dict(m)
    m["inner"] = [(np.flatnonzero(folds != k), m["oof"][folds != k]) for k in range(int(folds.max()) + 1)]
    return m


def regime_members(reg, prior, tab, neu, folds):
    mem = {}
    preg = "phot_all" if reg in ("phot_all", "des_matched") else "lc_only"
    mem["sim_prior_xgb4"] = _with_inner(_sim_member(prior, preg), folds)
    for k, v in tab[reg].items():
        if not k.startswith("_"):
            mem[k] = v
    if reg == "des_matched":  # joint sim+real members are phot_all models (no host-z for sims)
        for k, v in tab["phot_all"].items():
            if k.startswith("joint_"):
                mem[f"{k}__phot_all"] = v
    for k, v in neu.items():
        if k.startswith("_"):
            continue
        r = v.get("regime", "lc_only")
        if r == "lc_only" or (r == "phot_all" and reg != "lc_only"):
            mem[k] = paired_member_from_folds(k, v["oof"], v["val_folds"], v["test_folds"]) | {"inner": v["inner"]}
    return mem


def subtype_errors(df: pd.DataFrame, p: np.ndarray, tau: float = 0.5) -> dict:
    g = df["spec_subtype_group"].astype(str).to_numpy()
    yy = df["y"].to_numpy()
    out = {}
    for s in SUBTYPES:
        m = g == s
        if not m.any():
            continue
        if s == "SNIa":
            out[s] = {"n": int(m.sum()), "FN": int(((p < tau) & m & (yy == 1)).sum())}
        else:
            out[s] = {"n": int(m.sum()), "FP": int(((p >= tau) & m).sum())}
    peculiar = (df["spec_subtype"].astype(str).to_numpy() == "SNIa-pec")
    if peculiar.any():
        out["SNIa-pec"] = {"n": int(peculiar.sum()), "FN": int(((p < tau) & peculiar).sum())}
    return out


def _round(d, k=5):
    if isinstance(d, dict):
        return {a: _round(b, k) for a, b in d.items()}
    if isinstance(d, (list, tuple)):
        return [_round(b, k) for b in d]
    if isinstance(d, (float, np.floating)):
        return None if not np.isfinite(d) else round(float(d), k)
    if isinstance(d, (np.integer,)):
        return int(d)
    return d


def scalar(y, p, tau_star):
    m = binary_metrics(y, p, tau_star)
    return {k: m[k] for k in ("n", "n_pos", *SUMMARY_METRICS, "f1_tau_star", "purity_tau05", "efficiency_tau05")}


def evaluate_trainval(name, m, T, des):
    A = T.A
    y, yv = A["train"]["y"].to_numpy(), A["val"]["y"].to_numpy()
    tau = tune_threshold_f1(y, m["oof"])
    tier = A["train"]["field_tier"].astype(str).to_numpy()
    res = {
        "tau_star_from_train_oof": tau,
        "oof_train": scalar(y, m["oof"], tau) | {
            "subtype_errors_tau05": subtype_errors(A["train"], m["oof"]),
            "roc_auc_shallow": roc_auc(y[tier == "shallow"], m["oof"][tier == "shallow"]),
            "roc_auc_deep": roc_auc(y[tier == "deep"], m["oof"][tier == "deep"]),
            "n_errors_tau05": int(((m["oof"] >= 0.5) != (y == 1)).sum()),
            "paired_vs_des_prob_snn_main": paired_bootstrap_delta_auc(y, m["oof"], des["train"], n_boot=1000)},
        "val": scalar(yv, m["val"], tau) | {
            "subtype_errors_tau05": subtype_errors(A["val"], m["val"]),
            "n_errors_tau05": int(((m["val"] >= 0.5) != (yv == 1)).sum()),
            "paired_vs_des_prob_snn_main": paired_bootstrap_delta_auc(yv, m["val"], des["val"], n_boot=1000)},
    }
    return res


def build_ensembles(mem, y, folds, audit, snid_tr):
    names = list(mem)
    ens = {}
    ens["blend_all_logit_mean"] = blend_logit_mean([mem[n] for n in names])
    gbdt = [n for n in names if n.startswith(("joint_", "prior_", "sim_prior"))]
    ens["blend_tabular_logit_mean"] = blend_logit_mean([mem[n] for n in gbdt])
    joint = [n for n in names if n.startswith("joint_")]
    if joint:
        ens["blend_joint_logit_mean"] = blend_logit_mean([mem[n] for n in joint])
    sim_inf = [n for n in names if n.startswith(("joint_", "sim_prior")) or n == "curriculum_transformer"]
    ens["blend_sim_informed_logit_mean"] = blend_logit_mean([mem[n] for n in sim_inf])
    ens["stack_ridge_all"] = stack_ridge([mem[n] for n in names], y, folds, C=0.3, audit=audit, snid_tr=snid_tr)
    ens["stack_ridge_tabular"] = stack_ridge([mem[n] for n in gbdt], y, folds, C=0.3, audit=audit, snid_tr=snid_tr)
    return ens


def stage_report(write_docs=True):
    cat, _, T = get_tables(False)
    y, yv, folds, _ = labels(T)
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
        ens = build_ensembles(mem, y, folds, audit, snid_tr)
        models = {**mem, **ens}
        rr = {}
        for name, m in models.items():
            rr[name] = {"kind": "ensemble" if name in ens else "member"} | evaluate_trainval(name, m, T, des)
            if name in ens:
                rr[name]["members"] = m.get("members")
                if "coefs" in m:
                    rr[name]["meta_coefs_per_fold"] = m["coefs"]
        # ---- pre-registered final selection (Train OOF + Val only; Test never consulted)
        score = {n: 0.5 * (rr[n]["oof_train"]["roc_auc"] + rr[n]["val"]["roc_auc"]) for n in ens}
        final = max(score, key=score.get)
        results["regimes"][reg] = {"models": rr, "final_model": final,
                                   "selection_rule": "argmax over ensembles of mean(Train-OOF ROC-AUC, Val ROC-AUC)",
                                   "selection_scores": score}
        allpreds[reg] = models
        print(f"[report] {reg}: final = {final} (OOF {rr[final]['oof_train']['roc_auc']:.4f}, "
              f"Val {rr[final]['val']['roc_auc']:.4f})", flush=True)
    audit.assert_clean()

    # ---- DES reference (Train / Val)
    for s, yy in (("train", y), ("val", yv)):
        results["des_prob_snn_main"][s] = scalar(yy, des[s], 0.5) | {
            "subtype_errors_tau05": subtype_errors(T.A[s], np.nan_to_num(des[s], nan=0.0))}

    # ================================================================ BLIND TEST (once)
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

    # ---- predictions
    pdir = P.artifacts / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    for reg in REGIMES:
        for name, m in allpreds[reg].items():
            df = pd.concat([
                pd.DataFrame({"snid": T.A["train"]["snid"], "split": "train", "cv_fold": folds, "y": y,
                              "p_ia": m["oof"], "is_oof": True}),
                pd.DataFrame({"snid": T.A["val"]["snid"], "split": "val", "cv_fold": -1, "y": yv, "p_ia": m["val"],
                              "is_oof": False}),
                pd.DataFrame({"snid": T.A["test"]["snid"], "split": "test", "cv_fold": -1, "y": yt,
                              "p_ia": m["test"], "is_oof": False}),
            ], ignore_index=True)
            df.to_parquet(pdir / f"round1_{reg}_{name}.parquet", index=False)

    results["provenance"] = {
        "splits_json_sha256": splits_sha(),
        "n": {"train": int(len(y)), "val": int(len(yv)), "test": int(len(yt))},
        "sim_prior": {r: {k: v for k, v in prior[r].items() if k.startswith("sim_")} for r in prior},
        "tabular_audits": {r: tab[r].get("_audit") for r in REGIMES},
        "neural_audit": neu.get("_audit"),
        "neural_stage_info": {k: {kk: vv for kk, vv in v.items() if kk in ("zero_shot_stage2", "stage1", "regime")}
                              for k, v in neu.items() if not k.startswith("_")},
        "report_audit": audit.summary(),
    }
    path = P.artifacts / "iterations" / "round_1.json"
    save_json(_round(results), path)
    print(f"[report] wrote {path}")
    if write_docs:
        write_iteration_log(_round(results))


def _fmt(x, k=4):
    return "–" if x is None else f"{x:.{k}f}"


def write_iteration_log(R):
    def row(reg, name):
        m = R["regimes"][reg]["models"][name]
        o, v, t = m["oof_train"], m["val"], m["test"]
        return (f"| {reg} | `{name}` | {_fmt(o['roc_auc'])} | {_fmt(v['roc_auc'])} | {_fmt(t['roc_auc'])} "
                f"[{_fmt(t['ci95']['roc_auc'][0], 3)}, {_fmt(t['ci95']['roc_auc'][1], 3)}] | {_fmt(o['pr_auc'])} | "
                f"{_fmt(t['purity_at_eff95'], 3)} | {o['n_errors_tau05']} | {v['n_errors_tau05']} |")

    lines = ["", "## Round 1 — strict fold-decoupled CV, physics features, sim-to-real curriculum", "",
             f"Generated by `scripts/run_round1.py` ({R['test_evaluated_once_utc']}). `splits.json` SHA-256 "
             f"`{R['provenance']['splits_json_sha256']}` (unchanged). Train OOF n={R['provenance']['n']['train']}, "
             f"Val n={R['provenance']['n']['val']}, blind Test n={R['provenance']['n']['test']} (evaluated once).", "",
             "### All models", "",
             "| regime | model | Train OOF AUC | Val AUC | Test AUC [95% CI] | OOF PR-AUC | Test purity@eff95 | OOF err@0.5 | Val err@0.5 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for reg in REGIMES:
        for name in R["regimes"][reg]["models"]:
            lines.append(row(reg, name))
    d = R["des_prob_snn_main"]
    lines += ["", f"DES `prob_snn_main` reference: Train {_fmt(d['train']['roc_auc'])}, Val {_fmt(d['val']['roc_auc'])}, "
                  f"Test {_fmt(d['test']['roc_auc'])} [{_fmt(d['test']['ci95']['roc_auc'][0], 3)}, "
                  f"{_fmt(d['test']['ci95']['roc_auc'][1], 3)}].", ""]
    lines += ["### Final (pre-registered selection: max mean(Train-OOF AUC, Val AUC) over ensembles)", ""]
    for reg in REGIMES:
        f = R["regimes"][reg]["final_model"]
        m = R["regimes"][reg]["models"][f]
        lines.append(f"* **{reg}** → `{f}`: OOF {_fmt(m['oof_train']['roc_auc'])}, Val {_fmt(m['val']['roc_auc'])}, "
                     f"Test {_fmt(m['test']['roc_auc'])}; ΔAUC vs DES on Test "
                     f"{_fmt(m['test']['paired_vs_des_prob_snn_main']['delta'])} "
                     f"[{_fmt(m['test']['paired_vs_des_prob_snn_main']['lo'])}, "
                     f"{_fmt(m['test']['paired_vs_des_prob_snn_main']['hi'])}]")
    lines += ["", "### Remaining Train-OOF / Val errors at τ = 0.5 (final models, for Round 2 inspection)", "",
              "| regime | split | " + " | ".join(SUBTYPES) + " |", "|---|---|" + "---|" * len(SUBTYPES)]
    for reg in REGIMES:
        f = R["regimes"][reg]["final_model"]
        for sp, key in (("Train OOF", "oof_train"), ("Val", "val")):
            se = R["regimes"][reg]["models"][f][key]["subtype_errors_tau05"]
            cells = []
            for s in SUBTYPES:
                if s not in se:
                    cells.append("–")
                else:
                    e = se[s].get("FN", se[s].get("FP"))
                    cells.append(f"{e}/{se[s]['n']}")
            lines.append(f"| {reg} | {sp} | " + " | ".join(cells) + " |")
    des_row = []
    for s in SUBTYPES:
        se = d["train"]["subtype_errors_tau05"].get(s)
        des_row.append("–" if se is None else f"{se.get('FN', se.get('FP'))}/{se['n']}")
    lines.append("| DES prob_snn_main | Train | " + " | ".join(des_row) + " |")
    log = P.root / "docs" / "ITERATION_LOG.md"
    head = log.read_text() if log.exists() else "# Iteration log\n"
    marker = "\n## Round 1 — strict"
    if marker in head:
        head = head[: head.index(marker)]
    log.write_text(head.rstrip() + "\n" + "\n".join(lines) + "\n")
    print(f"[report] wrote {log}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["features", "sim_prior", "tabular", "neural", "report", "all"])
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--only", default=None, help="comma-separated tabular member names")
    ap.add_argument("--ssl-epochs", type=int, default=40)
    ap.add_argument("--skip-transformer", action="store_true")
    args = ap.parse_args(argv)
    sha0 = splits_sha()
    regs = tuple(args.regimes.split(","))
    only = set(args.only.split(",")) if args.only else None
    if args.stage in ("features", "all"):
        stage_features()
    if args.stage in ("sim_prior", "all"):
        stage_sim_prior()
    if args.stage in ("tabular", "all"):
        stage_tabular(regs, only)
    if args.stage in ("neural", "all"):
        stage_neural(ssl_epochs=args.ssl_epochs, skip_transformer=args.skip_transformer)
    if args.stage in ("report", "all"):
        stage_report()
    assert splits_sha() == sha0, "splits.json changed during the run!"
    return 0


if __name__ == "__main__":
    sys.exit(main())
