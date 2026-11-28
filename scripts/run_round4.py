#!/usr/bin/env python
"""Round 4 (final) end-to-end pipeline (strict fold-decoupled CV, three regimes, blind Test scored once).

Changes vs Round 3 (final engineering directive):

1. :class:`~decam_snia.features.round4_views.Round4Tables` – 37 further Sim-vs-Real shortcut columns
   (legacy SNR / cadence, survey counts & time-weight moments, raw apparent host magnitudes / surface
   brightnesses) dropped from every sim-compatible view (79 in total); real-only ``prior_*`` keeps all.
   AGN / M-Star out-of-window variability features and GP-grid channel 8 are kept.
2. 3-architecture GP-grid neural family (``GPResNet1D(use_21ch)``, ``GPPatchTransformer``,
   ``GPBiGRUAttn``), Stage-2 sim physics aux heads; ``phot_all`` starts every fold / seed from the
   pure-LC Stage-2 checkpoint wrapped in :class:`ZeroInitResidualHost` (real-only host branch, context
   transform fit inside ``tr_k``); ``des_matched`` uses the 78-d ``DESM_CTX_CLEAN`` sim-fit context.
   4 seeds / fold, batch 48, 3× shift TTA.
3. ``PrunedKernel`` de-correlated: ``prior_logreg`` (all features, C = 0.015), ``prior_rbf_svm`` (all
   features → unsupervised PCA 95% variance, never whitened), ``prior_enet`` (greedy |r| < 0.85 pruning).
4. 5 ``sd_scale`` families (σ = 3.5) × 6 pre-registered candidate ensembles.

Stages (``--stage``; ``all`` runs them in order; cached in ``artifacts/round4/``):
``features`` → ``sim_prior`` → ``tabular`` ∥ ``neural`` → ``report``. With ``--stage all`` the three
per-regime tabular stages run as CPU subprocesses concurrently with the GPU neural stage.

No Test metric is computed anywhere except at the very end of ``report``, after the pre-registered
selection ``argmax S = (356·OOF_AUC + 76·Val_AUC)/432`` (tie-break OOF PR-AUC) has been frozen to
``artifacts/round4/selection_frozen.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_round1 import _fmt, _round, scalar, subtype_errors  # noqa: E402
from run_round2 import PRIOR_NAMES, _fit_sim4, _limit_threads, inner_auc, prior_block  # noqa: E402
from run_round3 import (  # noqa: E402
    RANK_KEYS,
    _named,
    _with_inner,
    domain_auc,
    evaluate_trainval,
    joint5_specs,
)

from decam_snia.config import Paths, get_device, seed_everything  # noqa: E402
from decam_snia.data.dataset import validate_feature_columns  # noqa: E402
from decam_snia.evaluation.metrics import bootstrap_ci, paired_bootstrap_delta_auc, roc_auc  # noqa: E402
from decam_snia.features.round2_views import real_5class  # noqa: E402
from decam_snia.features.round3_views import AUX_NAMES, load_sim_aux_physics  # noqa: E402
from decam_snia.features.round4_views import (  # noqa: E402
    DESM_CTX_CLEAN,
    HOST_CLEAN,
    JOINT_DOMAIN_SHORTCUT_DROP_R4,
    KEPT_VARIABILITY_R4,
    NEW_SHORTCUTS_R4,
    build_round4_tables,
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
    stack_simplex_nested,
)

warnings.filterwarnings("ignore", message=".*eval_set.*")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
P = Paths()
OUT = P.artifacts / "round4"
LOGS = OUT / "logs"
BANK = P.artifacts / "round2" / "sim_template_bank.npz"     # re-used (sim-only bank)
AUX_CACHE = P.artifacts / "round3" / "sim_aux_physics.npz"  # re-used (sim truth targets)
RAW_SIM_DIR = P.root / "data" / "raw" / "simulations"
REGIMES = ("lc_only", "phot_all", "des_matched")
N_TR, N_VAL = 356, 76
W_SIM_GRID = (0.5, 1.0, 1.5)
SPLITS_SHA256 = "6f3149bd58d33a2c9bccf79e0e903a9c3f60695f2d8c9e753d12580b2da1f9d7"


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
    T = build_round4_tables(cat, store, P.processed, BANK, n_jobs=n_jobs, verbose=verbose)
    return cat, store, T


def labels(T):
    y = T.A["train"]["y"].to_numpy()
    yv = T.A["val"]["y"].to_numpy()
    folds = T.A["train"]["cv_fold"].to_numpy().astype(int)
    return y, yv, folds, real_5class(T.A["train"]), (T.sim_y4 == 0).astype(int)


# ============================================================================================
# features (column integrity + domain-shift diagnostic on Track A *train* vs sims; no labels used)
# ============================================================================================
def stage_features():
    t = time.time()
    _, _, T = get_tables(verbose=True)
    aux = load_sim_aux_physics(T.sim_cat, RAW_SIM_DIR, AUX_CACHE)
    info = {"aux": {"names": list(AUX_NAMES), "n_found": int(aux["n_found"])}, "shapes": {}, "domain": {},
            "n_drop_total": len(JOINT_DOMAIN_SHORTCUT_DROP_R4), "n_drop_new_r4": len(NEW_SHORTCUTS_R4),
            "host_clean": list(HOST_CLEAN), "desm_ctx_clean": list(DESM_CTX_CLEAN)}
    for r in REGIMES:
        Xr, nr = T.view("train", r, sim_compatible=True)
        Xs, ns = T.sim_view(r)
        assert nr == ns and not (set(ns) & set(JOINT_DOMAIN_SHORTCUT_DROP_R4))
        full = T.view("train", r)[1]
        kept_var = [c for c in KEPT_VARIABILITY_R4 if c in full]
        assert all(c in ns for c in kept_var), "astrophysical variability features must stay"
        info["shapes"][r] = {"real_full": len(full), "sim_compatible": len(ns),
                             "n_dropped": len(set(JOINT_DOMAIN_SHORTCUT_DROP_R4) & set(full)),
                             "kept_variability": kept_var}
        auc, ess = domain_auc(Xr, Xs)
        info["domain"][r] = {"domain_auc_r4_view": auc, "propensity_ess_frac": ess}
        print(f"[features] {r}: full {len(full)} cols, sim-compatible {len(ns)} cols "
              f"(dropped {info['shapes'][r]['n_dropped']}) | Domain AUC {auc:.4f} ESS {ess:.3f}", flush=True)
    for kind, names in (("host", HOST_CLEAN), ("desm", DESM_CTX_CLEAN)):
        Cs = T.context(T.sim_blocks, kind)
        Cr = T.context(T.blocks["train"], kind)
        auc, ess = domain_auc(Cr, Cs)
        info["domain"][f"ctx_{kind}"] = {"domain_auc": auc, "propensity_ess_frac": ess, "n_cols": len(names)}
        print(f"[features] ctx {kind} ({len(names)} cols): Domain AUC {auc:.4f}", flush=True)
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
        assert not set(ns) & set(JOINT_DOMAIN_SHORTCUT_DROP_R4)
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
        assert X["train"][1] == ns and not (set(ns) & set(JOINT_DOMAIN_SHORTCUT_DROP_R4))
        return TrackAData(X["train"][0], y, folds, ids["train"], X["val"][0], yv, ids["val"], X["test"][0],
                          ids["test"], ns, Xs, ysim, y5_tr=y5, y_sim4=T.sim_y4)
    X = {}
    for s in ids:
        Xv, names = T.view(s, reg)
        X[s] = np.concatenate([Xv, prior_block(prior[reg], s)], 1)
    names = validate_feature_columns(names + PRIOR_NAMES, reg)
    return TrackAData(X["train"], y, folds, ids["train"], X["val"], yv, ids["val"], X["test"], ids["test"], names,
                      y5_tr=y5)


def prior_specs(n_jobs):
    return [
        MemberSpec("prior_lgbm", "lgbm", dict(num_leaves=15, max_depth=4, min_child_samples=12, reg_lambda=3.0),
                   n_jobs=n_jobs),
        MemberSpec("prior_cat", "cat", dict(depth=4, l2_leaf_reg=6.0), n_jobs=n_jobs),
        MemberSpec("prior_xgb", "xgb", dict(max_depth=4, min_child_weight=3.0, reg_lambda=3.0), n_jobs=n_jobs),
        MemberSpec("prior_rbf_svm", "rbf_svm", dict(sel_mode="all", pca_var=0.95, C=1.0), early_stop=False),
        MemberSpec("prior_enet", "enet", dict(sel_mode="corr", max_corr=0.85, top_k=999, C=0.05, l1_ratio=0.2),
                   early_stop=False),
        MemberSpec("prior_logreg", "logreg_clean", dict(sel_mode="all", C=0.015), early_stop=False),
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
# neural: {resnet21, patch, bigru} × {lc_only, phot_all, des_matched}
# ============================================================================================
ARCHS = (  # family name, arch, stage-2 lr, aux_w
    ("gp_resnet21", "resnet21", 2e-3, 0.20),
    ("gp_patch_tfm", "patch", 1e-3, 0.25),
    ("gp_bigru_attn", "bigru", 1.5e-3, 0.20),
)
NEURAL_FOR = {"lc_only": tuple(a for a, *_ in ARCHS),
              "phot_all": tuple(f"{a}_host" for a, *_ in ARCHS),
              "des_matched": tuple(f"{a}_desm" for a, *_ in ARCHS)}
S3 = dict(epochs=25, swa_last=6, replay_frac=0.25, n_inner=3, batch_size=48)


def _stage2(CU, arch, Gs, y4, cs, dim, A, M, aux_w, lr, dev, seed, tag):
    """Stage-2 sim pretraining, cached to ``artifacts/round4/stage2_<tag>.pt``."""
    import torch
    path = OUT / f"stage2_{tag}.pt"
    if path.exists():
        st = torch.load(path, map_location="cpu")
        m = CU._gp_model(arch, dim, len(AUX_NAMES))
        m.load_state_dict(st)
        return m.to(dev).eval(), st
    m = CU.gpr_stage2(Gs, y4, cs, dev, epochs=40, seed=seed, ctx_dim=dim, arch=arch, aux_targets=A, aux_mask=M,
                      aux_w=aux_w, lr=lr)
    st = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(st, path)
    return m, st


def _aux_corr(CU, m2, Gs, cs, A, M, dev):
    import torch
    n = min(2048, len(Gs))
    with torch.no_grad():
        xb = CU._crop(torch.from_numpy(Gs[:n]).to(dev), torch.zeros(n, dtype=torch.long, device=dev))
        cb = None if cs is None else torch.from_numpy(cs[:n]).to(dev)
        pa = m2(xb, cb, return_aux=True)[1].float().cpu().numpy()
    return {AUX_NAMES[j]: float(np.corrcoef(pa[M[:n, j], j], A[:n][M[:n, j], j])[0, 1])
            for j in range(len(AUX_NAMES)) if M[:n, j].sum() > 10}


def stage_neural(seed=42, only=None, n_seeds=4):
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
    G = {s: T.grids[s] for s in ("train", "val", "test")}
    Gs = T.grids["sim"]
    C_host = {s: T.context(T.blocks[s], "host") for s in ("train", "val", "test")}
    sc_desm = CU.SimContextScaler(T.context(T.sim_blocks, "desm"))          # fit on simulations only
    cs_desm = sc_desm.transform(T.context(T.sim_blocks, "desm"))
    C_desm = {s: sc_desm.transform(T.context(T.blocks[s], "desm")) for s in ("train", "val", "test")}
    assert cs_desm.shape[1] == 2 * len(DESM_CTX_CLEAN) == 78

    def save(name, r):
        res = _load("neural.pkl") if (OUT / "neural.pkl").exists() else {}
        res[name] = r
        _dump(res, "neural.pkl")

    def report(name, r, t):
        print(f"[neural] {name} OOF {roc_auc(y, r['oof']):.4f} Val {roc_auc(yv, r['val']):.4f} "
              f"innerAUC {inner_auc(r, y):.4f} ({time.time() - t:.0f}s)", flush=True)

    def meta(r, name, reg, arch, aux_w, ctx_cols, zs, audit, fusion):
        return r | {"name": name, "regime": reg, "arch": arch, "aux_w": aux_w, "n_seeds": n_seeds,
                    "ctx_cols": ctx_cols, "fusion": fusion, "zero_shot_stage2": zs, "_audit": audit.summary(),
                    "_audit_records": [{"model": q["model"], "fold": q["fold"], "purpose": q["purpose"]}
                                       for q in audit.records]}

    for fam, arch, lr2, aux_w in ARCHS:
        names = (fam, f"{fam}_host", f"{fam}_desm")
        if only and not set(names) & set(only):
            continue
        # ---------------- pure-LC Stage 2 (shared by lc_only and phot_all)
        if not only or {fam, f"{fam}_host"} & set(only):
            t = time.time()
            m2, st_lc = _stage2(CU, arch, Gs, y4, None, 0, A, M, aux_w, lr2, dev, seed, f"{arch}_lc")
            pz = {s: CU.gpr_proba(m2, G[s], None, dev)[:, 0] for s in ("train", "val")}
            zs = {"train_auc": roc_auc(y, pz["train"]), "val_auc": roc_auc(yv, pz["val"]),
                  "aux_corr_sim_insample": _aux_corr(CU, m2, Gs, None, A, M, dev)}
            print(f"[neural] {fam} stage2-LC zero-shot Train {zs['train_auc']:.4f} Val {zs['val_auc']:.4f} "
                  f"({time.time() - t:.0f}s)", flush=True)
            del m2
            if not only or fam in only:
                t = time.time()
                audit = FitAudit(set(T.A["val"]["snid"]), set(T.A["test"]["snid"]))
                r = CU.stage3_folds_gpr(st_lc, G["train"], y, folds, G["val"], G["test"], Gs, y4, dev, n_seeds=n_seeds,
                                        seed=seed, audit=audit, snid_tr=snid_tr, name=fam, ctx_dim=0, lr=5e-4,
                                        arch=arch, aux_dim=len(AUX_NAMES), verbose=True, **S3)
                audit.assert_clean()
                save(fam, meta(r, fam, "lc_only", arch, aux_w, None, zs, audit, "none"))
                report(fam, r, t)
            if not only or f"{fam}_host" in only:
                t = time.time()
                nm = f"{fam}_host"
                audit = FitAudit(set(T.A["val"]["snid"]), set(T.A["test"]["snid"]))
                r = CU.stage3_folds_gpr_real_host(st_lc, G["train"], y, folds, G["val"], G["test"], Gs, y4, dev,
                                                  C_host, n_seeds=n_seeds, seed=seed, audit=audit, snid_tr=snid_tr,
                                                  name=nm, arch=arch, aux_dim=len(AUX_NAMES), lr_lc=5e-4,
                                                  wd_lc=1e-2, lr_host=2e-3, wd_host=0.10, ctx_hidden=32,
                                                  ctx_dropout=0.35, verbose=True, **S3)
                audit.assert_clean()
                assert any(q["purpose"] == "ctx_scaler_fit_inner" for q in audit.records)
                save(nm, meta(r, nm, "phot_all", arch, aux_w, list(HOST_CLEAN), zs, audit,
                              "ZeroInitResidualHost (pure-LC Stage-2 init, real-only host, tr_k ctx scaler)"))
                report(nm, r, t)
        # ---------------- des_matched Stage 2 (78-d sim-fit context) + Stage 3
        if not only or f"{fam}_desm" in only:
            t = time.time()
            nm = f"{fam}_desm"
            m2, st_d = _stage2(CU, arch, Gs, y4, cs_desm, cs_desm.shape[1], A, M, aux_w, lr2, dev, seed,
                               f"{arch}_desm")
            pz = {s: CU.gpr_proba(m2, G[s], C_desm[s], dev)[:, 0] for s in ("train", "val")}
            zs = {"train_auc": roc_auc(y, pz["train"]), "val_auc": roc_auc(yv, pz["val"]),
                  "aux_corr_sim_insample": _aux_corr(CU, m2, Gs, cs_desm, A, M, dev)}
            print(f"[neural] {nm} stage2 zero-shot Train {zs['train_auc']:.4f} Val {zs['val_auc']:.4f} "
                  f"({time.time() - t:.0f}s)", flush=True)
            del m2
            audit = FitAudit(set(T.A["val"]["snid"]), set(T.A["test"]["snid"]))
            r = CU.stage3_folds_gpr(st_d, G["train"], y, folds, G["val"], G["test"], Gs, y4, dev, ctx=C_desm,
                                    ctx_sim=cs_desm, n_seeds=n_seeds, seed=seed, audit=audit, snid_tr=snid_tr, name=nm,
                                    ctx_dim=cs_desm.shape[1], lr=5e-4, arch=arch, aux_dim=len(AUX_NAMES),
                                    verbose=True, **S3)
            audit.assert_clean()
            save(nm, meta(r, nm, "des_matched", arch, aux_w, list(DESM_CTX_CLEAN), zs, audit,
                          "late-fusion ctx MLP (sim-fit SimContextScaler, 78-d)"))
            report(nm, r, t)
        torch.cuda.empty_cache()


# ============================================================================================
# report
# ============================================================================================
JOINT5 = ("joint5_xgb", "joint5_lgbm", "joint5_cat", "joint5_hgb")
PRIOR_GBDT = ("prior_lgbm", "prior_cat", "prior_xgb")
FAMILIES = ("fam_gp_resnet21", "fam_gp_patch", "fam_gp_bigru", "fam_joint5", "fam_prior_kernel")
#: pre-registered fixed family weights (resnet21, patch, bigru, joint5, prior_kernel)
FIXED_BLENDS = {
    "blend_gp_neural_3arch": (0.35, 0.30, 0.35, 0.00, 0.00),
    "blend_gp55_3fam": (0.20, 0.15, 0.20, 0.30, 0.15),
    "blend_gp60_3fam": (0.20, 0.20, 0.20, 0.25, 0.15),
    "blend_gp50_3fam": (0.18, 0.14, 0.18, 0.30, 0.20),
    "blend_gp55_plus_joint5": (0.20, 0.15, 0.20, 0.45, 0.00),
}
ENSEMBLES = tuple(FIXED_BLENDS) + ("stack_simplex_fam",)
PRIOR_KERNEL_WEIGHTS = {"gbdt_mean": 0.40, "prior_rbf_svm": 0.25, "prior_logreg": 0.20, "prior_enet": 0.15}
assert all(abs(sum(w) - 1) < 1e-9 for w in FIXED_BLENDS.values()) and len(ENSEMBLES) == 6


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


def build_families(reg, cal, y, folds, audit, snid_tr):
    """Each family = fixed logit blend of sd-scaled members, itself re-standardized with ``sd_scale``."""
    r21, patch, bigru = NEURAL_FOR[reg]
    w = PRIOR_KERNEL_WEIGHTS
    raw = {
        "fam_gp_resnet21": blend_groups([(1.0, [cal[r21]])]),
        "fam_gp_patch": blend_groups([(1.0, [cal[patch]])]),
        "fam_gp_bigru": blend_groups([(1.0, [cal[bigru]])]),
        "fam_joint5": blend_groups([(1.0, [cal[n] for n in JOINT5])]),
        "fam_prior_kernel": blend_groups([(w["gbdt_mean"], [cal[n] for n in PRIOR_GBDT]),
                                          (w["prior_rbf_svm"], [cal["prior_rbf_svm"]]),
                                          (w["prior_logreg"], [cal["prior_logreg"]]),
                                          (w["prior_enet"], [cal["prior_enet"]])]),
    }
    return {n: calibrate_member(_named(raw[n], n), y, folds, audit, snid_tr, mode="sd_scale") for n in FAMILIES}


def build_ensembles(fam, y, folds, audit, snid_tr):
    F = [fam[n] for n in FAMILIES]
    ens = {}
    for name, w in FIXED_BLENDS.items():
        ens[name] = blend_groups([(wi, [f]) for wi, f in zip(w, F) if wi > 0])
    ens["stack_simplex_fam"] = stack_simplex_nested(F, y, folds, l2=0.20, audit=audit, snid_tr=snid_tr,
                                                    name="stack_simplex_fam", return_inner=True)
    for k in ens:
        ens[k]["name"] = k
    assert tuple(ens) == ENSEMBLES
    return ens


def _block(df, yy, p_raw, p_cal, tau, des_p=None):
    from run_round3 import _block as b3
    return b3(df, yy, p_raw, p_cal, tau, des_p)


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
            "family_members": {"fam_gp_resnet21": [NEURAL_FOR[reg][0]], "fam_gp_patch": [NEURAL_FOR[reg][1]],
                               "fam_gp_bigru": [NEURAL_FOR[reg][2]], "fam_joint5": list(JOINT5),
                               "fam_prior_kernel": {"0.40": list(PRIOR_GBDT), "0.25": ["prior_rbf_svm"],
                                                    "0.20": ["prior_logreg"], "0.15": ["prior_enet"]}},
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
    # ================================================================ FREEZE (before any Test metric)
    results["selection_frozen_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    frozen = {reg: results["regimes"][reg]["final_model"] for reg in REGIMES}
    (OUT / "selection_frozen.json").write_text(json.dumps({
        "final": frozen, "utc": results["selection_frozen_utc"], "candidates": list(ENSEMBLES),
        "rule": "argmax S = (356*OOF_AUC + 76*Val_AUC)/432, tie-break OOF PR-AUC",
        "S": {reg: results["regimes"][reg]["n_weighted_score"] for reg in REGIMES}}, indent=1))
    time.sleep(1.0)   # strict ordering: frozen timestamp < test timestamp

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
    assert json.loads((OUT / "selection_frozen.json").read_text())["final"] == frozen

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
            ], ignore_index=True).to_parquet(pdir / f"round4_{reg}_{name}.parquet", index=False)

    finfo = json.loads((OUT / "features_info.json").read_text()) if (OUT / "features_info.json").exists() else {}
    neural_audits = {k: v.get("_audit") for k, v in neu.items() if not k.startswith("_")}
    results["sim_template_bank_meta"] = T.bank_meta
    results["provenance"] = {
        "splits_json_sha256": splits_sha(),
        "n": {"train": int(len(y)), "val": int(len(yv)), "test": int(len(yt)), "sims": int(len(T.sim_y4))},
        "features_info": finfo,
        "joint_domain_shortcut_drop_r4": list(JOINT_DOMAIN_SHORTCUT_DROP_R4),
        "new_shortcuts_r4": list(NEW_SHORTCUTS_R4),
        "kept_variability_r4": list(KEPT_VARIABILITY_R4),
        "host_clean": list(HOST_CLEAN), "desm_ctx_clean": list(DESM_CTX_CLEAN),
        "sim_prior": {r: {k: {kk: vv for kk, vv in v.items() if kk.startswith("sim_")}
                          for k, v in prior[r]["families"].items()} for r in prior},
        "tabular_audits": {r: tab[r].get("_audit") for r in REGIMES},
        "neural_audits": neural_audits,
        "neural_stage_info": {k: {kk: vv for kk, vv in v.items() if kk in ("zero_shot_stage2", "regime", "arch",
                                                                          "aux_w", "n_seeds", "ctx_cols", "fusion")}
                              for k, v in neu.items() if not k.startswith("_")},
        "report_audit": audit.summary(),
        "fit_audit_total_violations": int(sum(len((a or {}).get("violations", [])) for a in
                                              list(neural_audits.values()) + [tab[r].get("_audit") for r in REGIMES])
                                          + len(audit.violations())),
        "calibration": {"members_and_families": "sd_scale (sigma=3.5, zero intercept, fold-tr_k inner-OOF std)",
                        "probability_reporting": "reg_zplatt for Brier/ECE/tau metrics; ROC/PR AUC on sd-scaled "
                                                 "scores"},
    }
    path = P.artifacts / "iterations" / "round_4.json"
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
    lines = ["", "## Round 4 — final: 79-column shortcut drop, 3-architecture GP-grid family, ZeroInitResidualHost, "
             "de-correlated PrunedKernel, 5-family ensembles", "",
             f"Generated by `scripts/run_round4.py` (selection frozen {R['selection_frozen_utc']}, blind Test scored "
             f"once at {R['test_evaluated_once_utc']}). `splits.json` SHA-256 `{pv['splits_json_sha256']}` "
             f"(unchanged). Train OOF n={pv['n']['train']}, Val n={pv['n']['val']}, blind Test n={pv['n']['test']}; "
             f"sims n={pv['n']['sims']}. Fit-audit violations: {pv['fit_audit_total_violations']}.", "",
             "**Changes vs Round 3:** 37 more Sim-vs-Real shortcut columns (legacy SNR/cadence, survey counts & "
             "time-weight moments, raw apparent host mags / surface brightness) dropped from every sim-compatible "
             "view (79 total; real-only `prior_*` keeps all; AGN/M-Star out-of-window variability and GP channel 8 "
             "kept); 21-column scale/distance-invariant `HOST_CLEAN` context; GP-ResNet1D (21ch + attention pool), "
             "GP-PatchTransformer and new GP-BiGRU-Attn, each with a Stage-2 sim physics aux head; `phot_all` "
             "networks start from the pure-LC Stage-2 checkpoint wrapped in `ZeroInitResidualHost` (zero-init "
             "`host_out`, real-only mask, `tr_k`-fit context transform, two AdamW groups); `des_matched` uses the "
             "78-d `DESM_CTX_CLEAN` context; 4 seeds/fold, batch 48; `PrunedKernel` de-correlated (logreg on all "
             "features C=0.015, RBF-SVM on PCA-95% unwhitened, elastic-net on |r|<0.85 greedy pruning).", "",
             "**Selection rule (pre-registered):** argmax over the six candidate ensembles of "
             "S = (356·OOF_AUC + 76·Val_AUC)/432, tie-break OOF PR-AUC. ROC/PR-AUC on sd-scaled scores; Brier / "
             "err@0.5 on fold-`tr_k` `reg_zplatt` probabilities.", ""]
    for reg in R["regimes"]:
        rr = R["regimes"][reg]
        sw = rr.get("w_sim_sweep") or {}
        dom = (fi.get("domain") or {}).get(reg, {})
        lines.append(f"* {reg}: w_sim = {rr.get('w_sim')} (inner-OOF AUC sweep {sw.get('inner_auc')}); features "
                     f"{rr.get('n_features')}; Domain AUC (R4 sim-compatible view, Track A train vs sims) "
                     f"{_fmt(dom.get('domain_auc_r4_view'))}, ESS {_fmt(dom.get('propensity_ess_frac'), 3)}")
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
    marker = "\n## Round 4 — "
    if marker in head:
        head = head[: head.index(marker)]
    log.write_text(head.rstrip() + "\n" + "\n".join(lines) + "\n")
    print(f"[report] wrote {log}")


# ============================================================================================
# orchestration
# ============================================================================================
def _spawn_tabular(regs, n_jobs, w_sim):
    LOGS.mkdir(parents=True, exist_ok=True)
    procs = []
    env = dict(os.environ, OMP_NUM_THREADS=str(n_jobs), PYTHONUNBUFFERED="1")
    for reg in regs:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--stage", "tabular", "--regimes", reg,
               "--n-jobs", str(n_jobs)] + ([] if w_sim is None else ["--w-sim", str(w_sim)])
        fh = open(LOGS / f"tabular_{reg}.log", "w")
        procs.append((reg, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env), fh))
        print(f"[all] spawned tabular {reg} (log {LOGS / f'tabular_{reg}.log'})", flush=True)
    return procs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["features", "sim_prior", "tabular", "neural", "report", "all"])
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--only", default=None, help="comma-separated member names (tabular / neural)")
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--w-sim", type=float, default=None, help="skip the inner-OOF w_sim sweep")
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--sequential", action="store_true", help="--stage all: run tabular before neural")
    args = ap.parse_args(argv)
    sha0 = splits_sha()
    assert sha0 == SPLITS_SHA256, "splits.json differs from the frozen Round 1 split"
    regs = tuple(args.regimes.split(","))
    only = set(args.only.split(",")) if args.only else None
    t0 = time.time()
    if args.stage in ("features", "all"):
        stage_features()
    if args.stage in ("sim_prior", "all"):
        stage_sim_prior(regs)
    if args.stage == "tabular":
        stage_tabular(regs, only, args.n_jobs, args.w_sim)
    if args.stage == "neural":
        stage_neural(only=only, n_seeds=args.n_seeds)
    if args.stage == "all":
        if args.sequential:
            stage_tabular(regs, only, args.n_jobs, args.w_sim)
            stage_neural(only=only, n_seeds=args.n_seeds)
        else:
            procs = _spawn_tabular(regs, max(1, min(args.n_jobs, 5)), args.w_sim)
            stage_neural(only=only, n_seeds=args.n_seeds)
            for reg, p, fh in procs:
                rc = p.wait()
                fh.close()
                print(f"[all] tabular {reg} exited {rc}", flush=True)
                if rc != 0:
                    raise SystemExit(f"tabular {reg} failed (see {LOGS / f'tabular_{reg}.log'})")
    if args.stage in ("report", "all"):
        stage_report()
    assert splits_sha() == sha0, "splits.json changed during the run!"
    print(f"[round4] stage {args.stage} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
