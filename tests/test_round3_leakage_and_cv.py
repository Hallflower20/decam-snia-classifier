"""Round 3 guards: sd_scale / reg_zplatt calibration, PrunedKernel fold isolation, the 42-column
Sim-vs-Real shortcut drop (sim-compatible views only), tpl-r3.0 template fits, GPPatchTransformer /
GP aux heads, sim auxiliary physics targets, FitAudit and splits.json integrity."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from decam_snia.data.dataset import FeatureLeakageError, validate_feature_columns
from decam_snia.features.physics_features import HOST_FEATURE_NAMES, HOST_SIM_COMPATIBLE, PHYSICS_NAMES
from decam_snia.features.round2_views import COSMO_NAMES
from decam_snia.features.round3_views import (
    AUX_NAMES,
    JOINT_DOMAIN_SHORTCUT_DROP,
    TPL_KEPT,
    Round3Tables,
    load_sim_aux_physics,
)
from decam_snia.features.template_features import (
    STRETCH_GRID,
    SYS_FLOOR,
    TEMPLATE_NAMES,
    TEMPLATE_VERSION,
    build_template_bank,
    template_features,
)
from decam_snia.models.gp_resnet import GPPatchTransformer, GPResNet1D, make_21ch_gp_grid
from decam_snia.training.strict_cv import (
    FitAudit,
    MemberSpec,
    PrunedKernel,
    TrackAData,
    calibrate_member,
    logit,
    run_member,
    stack_ridge,
    stack_simplex_nested,
)

REPO = Path(__file__).resolve().parents[1]
PROCESSED = REPO / "data" / "processed"
SPLITS_SHA256 = "6f3149bd58d33a2c9bccf79e0e903a9c3f60695f2d8c9e753d12580b2da1f9d7"


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p)


def _toy(n=120, d=30, seed=0, nan_frac=0.0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.6).astype(int)
    X = rng.normal(size=(n, d))
    X[:, :4] += 1.2 * y[:, None]
    if nan_frac:
        X[rng.random(X.shape) < nan_frac] = np.nan
        X[:, -1] = np.nan                       # a column that is never finite
    folds = np.arange(n) % 5
    nv, nt = 30, 25
    yv = (rng.random(nv) < 0.6).astype(int)
    Xv = rng.normal(size=(nv, d)) + 1.2 * np.c_[np.repeat(yv[:, None], 4, 1), np.zeros((nv, d - 4))]
    Xt = rng.normal(size=(nt, d))
    return TrackAData(X, y, folds, np.arange(n) + 1, Xv, yv, np.arange(nv) + 5000, Xt, np.arange(nt) + 9000,
                      [f"f{i}" for i in range(d)])


# --------------------------------------------------------------------------------------------
# splits integrity
# --------------------------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.skipif(not (PROCESSED / "splits.json").exists(), reason="dataset not built")
def test_splits_json_sha256_unchanged_round3():
    assert hashlib.sha256((PROCESSED / "splits.json").read_bytes()).hexdigest() == SPLITS_SHA256


# --------------------------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------------------------
def _member(D, kind="logreg_clean"):
    audit = FitAudit(set(D.snid_val.tolist()), set(D.snid_te.tolist()))
    spec = MemberSpec(f"m_{kind}", kind, dict(top_k=10), early_stop=False)
    return run_member(spec, D, audit), audit


def test_sd_scale_preserves_fold_ranking_and_has_zero_intercept():
    D = _toy()
    m, audit = _member(D)
    c = calibrate_member(m, D.y_tr, D.folds, audit, D.snid_tr, mode="sd_scale")
    audit.assert_clean()
    for k, (a, b) in enumerate(c["calib_ab"]):
        assert b == 0.0 and a > 0
        tr, ip = m["inner"][k]
        assert np.isclose(np.std(logit(c["inner"][k][1])), 3.5, rtol=1e-3)
        te = D.folds == k
        # within each fold the ranking (and the sign of the logit) is unchanged
        assert np.array_equal(np.argsort(m["oof"][te], kind="stable"), np.argsort(c["oof"][te], kind="stable"))
        assert np.array_equal(np.sign(logit(m["oof"][te])), np.sign(logit(c["oof"][te])))
        assert np.array_equal(np.argsort(m["val_folds"][k], kind="stable"),
                              np.argsort(c["val_folds"][k], kind="stable"))
    assert {r["purpose"] for r in audit.records if r["model"].startswith("calib:")} == {"calib_fit:sd_scale"}


def test_reg_zplatt_is_regularized_and_ranking_safe():
    D = _toy(seed=3)
    m, audit = _member(D)
    s = calibrate_member(m, D.y_tr, D.folds, audit, D.snid_tr, mode="sd_scale")
    c = calibrate_member(s, D.y_tr, D.folds, audit, D.snid_tr, mode="reg_zplatt")
    audit.assert_clean()
    assert all(a > 0 for a, _ in c["calib_ab"])
    for k in range(5):
        te = D.folds == k
        assert np.array_equal(np.argsort(s["oof"][te], kind="stable"), np.argsort(c["oof"][te], kind="stable"))
    assert abs(_auc(D.y_tr, c["oof"]) - _auc(D.y_tr, s["oof"])) < 0.02
    assert abs(_auc(D.y_val, c["val"]) - _auc(D.y_val, s["val"])) < 0.02
    # default mode is still the Round 2 Platt (backward compatible)
    p = calibrate_member(m, D.y_tr, D.folds)
    assert p["calib_mode"] == "platt"
    with pytest.raises(ValueError):
        calibrate_member(m, D.y_tr, D.folds, mode="isotonic")


# --------------------------------------------------------------------------------------------
# PrunedKernel
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["rbf_svm", "enet", "logreg_clean"])
def test_pruned_kernel_fold_isolation_and_finite(kind):
    D = _toy(nan_frac=0.1)
    audit = FitAudit(set(D.snid_val.tolist()), set(D.snid_te.tolist()))
    r = run_member(MemberSpec(f"prior_{kind}", kind, dict(top_k=12), early_stop=False), D, audit)
    audit.assert_clean()
    for rec in audit.records:
        assert rec["snids"] <= set(D.snid_tr[D.folds != rec["fold"]].tolist())
    assert np.isfinite(r["oof"]).all() and np.isfinite(r["val"]).all() and np.isfinite(r["test"]).all()
    assert _auc(D.y_tr, r["oof"]) > 0.8


def test_pruned_kernel_screens_on_fit_rows_only_and_has_no_missing_indicator():
    D = _toy(nan_frac=0.1)
    k = PrunedKernel("rbf_svm", top_k=5).fit(D.X_tr, D.y_tr)
    assert len(k.cols) == 5 and set(k.cols.tolist()) <= set(range(D.X_tr.shape[1] - 1))  # all-NaN column dropped
    assert set(k.cols.tolist()) & {0, 1, 2, 3}                                          # informative columns kept
    assert k._z(D.X_val).shape == (len(D.X_val), 5)                                     # no indicator columns
    assert np.abs(k._z(D.X_val)).max() <= 5.0
    assert not hasattr(k, "ind")
    # screening depends only on the fit rows: changing other rows' values changes nothing
    k2 = PrunedKernel("rbf_svm", top_k=5).fit(D.X_tr[:60], D.y_tr[:60])
    X_mod = D.X_tr.copy()
    X_mod[60:] = 1e6
    k3 = PrunedKernel("rbf_svm", top_k=5).fit(X_mod[:60], D.y_tr[:60])
    assert np.array_equal(k2.cols, k3.cols) and np.allclose(k2.predict(D.X_val), k3.predict(D.X_val))


def test_fold_paired_stacks_return_inner_within_tr_k():
    D = _toy(seed=5)
    a, audit = _member(D, "logreg_clean")
    b, _ = _member(D, "enet")
    ms = [calibrate_member(m, D.y_tr, D.folds, mode="sd_scale") for m in (a, b)]
    for st in (stack_simplex_nested(ms, D.y_tr, D.folds, l2=0.15, return_inner=True),
               stack_ridge(ms, D.y_tr, D.folds, C=0.5, return_inner=True)):
        assert len(st["inner"]) == 5
        for k, (tr, ip) in enumerate(st["inner"]):
            assert np.array_equal(tr, np.flatnonzero(D.folds != k)) and np.isfinite(ip).all()
    assert "inner" not in stack_ridge(ms, D.y_tr, D.folds)          # backward compatible default


# --------------------------------------------------------------------------------------------
# domain-shortcut drop
# --------------------------------------------------------------------------------------------
def test_joint_domain_shortcut_drop_list():
    assert len(JOINT_DOMAIN_SHORTCUT_DROP) == 42 == len(set(JOINT_DOMAIN_SHORTCUT_DROP))
    allowed = set(PHYSICS_NAMES) | set(TEMPLATE_NAMES) | set(HOST_FEATURE_NAMES)
    assert set(JOINT_DOMAIN_SHORTCUT_DROP) <= allowed
    assert not set(TPL_KEPT) & set(JOINT_DOMAIN_SHORTCUT_DROP)
    assert sum(c.startswith("tpl_chi2_") for c in JOINT_DOMAIN_SHORTCUT_DROP) == 8
    assert "host_sb_to_peak_r" in JOINT_DOMAIN_SHORTCUT_DROP
    validate_feature_columns([c for c in JOINT_DOMAIN_SHORTCUT_DROP if c in set(PHYSICS_NAMES) | set(TEMPLATE_NAMES)],
                             "lc_only")


def _fake_tables(n=6):
    rng = np.random.default_rng(0)

    def frame(names):
        return pd.DataFrame(rng.normal(size=(n, len(names))).astype(np.float32), columns=list(names))

    blk = {"leg": frame(["log10_scale", "frac_obs_g"]), "phys": frame(PHYSICS_NAMES), "tpl": frame(TEMPLATE_NAMES),
           "host": frame(HOST_FEATURE_NAMES),
           "desm": frame(["hostgal_specz", "hostgal_specz_err", "hostz_missing", "mwebv"]),
           "cosmo": frame(COSMO_NAMES)}
    return Round3Tables(A={}, blocks={"train": blk}, sim_cat=pd.DataFrame(), sim_blocks=blk, sim_y4=np.zeros(n),
                        B=pd.DataFrame(), B_blocks={}, grids={}, bank_meta={})


def test_round3_views_drop_shortcuts_only_in_sim_compatible_views():
    T = _fake_tables()
    for reg in ("lc_only", "phot_all", "des_matched"):
        _, full = T.view("train", reg)
        _, simc = T.view("train", reg, sim_compatible=True)
        _, sv = T.sim_view(reg)
        assert simc == sv
        assert not set(simc) & set(JOINT_DOMAIN_SHORTCUT_DROP)
        present = set(JOINT_DOMAIN_SHORTCUT_DROP) & set(full)
        assert len(present) == (41 if reg == "lc_only" else 42)       # host_sb_to_peak_r only with host
        assert set(TPL_KEPT) <= set(simc)
        assert "hostgal_specz_err" not in simc
        if reg == "lc_only":
            assert not any(c.startswith(("hostgal", "host_", "abs_mag", "rest_", "mw_corr")) or c == "mwebv"
                           for c in full)
    with pytest.raises(FeatureLeakageError):
        validate_feature_columns(["gp_fwhm_r", "hostgal_specz"], "phot_all")


# --------------------------------------------------------------------------------------------
# tpl-r3.0
# --------------------------------------------------------------------------------------------
def test_tpl_r3_grid_and_floors():
    assert TEMPLATE_VERSION == "tpl-r3.0" and SYS_FLOOR == 0.10
    assert np.isclose(STRETCH_GRID[0], 0.45) and np.isclose(STRETCH_GRID[-1], 1.65) and len(STRETCH_GRID) == 13


def test_tpl_r3_low_z_broad_ia_not_clipped():
    """A broad (stretch 1.6) Ia-like curve built from the bank's own Ia template is fit at stretch > 1.5."""
    from test_round2_leakage_and_cv import _toy_sims
    lcs, y4, ids, snr = _toy_sims()
    bank = build_template_bank(lcs, y4, ids, snr, n_jobs=1)
    j = int(np.flatnonzero(bank["classes"] == 0)[0])
    T = bank["templates"][j]
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(-40, 140, 80))
    b = rng.integers(0, 4, len(t))
    f = np.array([np.interp(tt / 1.6, bank["phases"], T[bb]) for tt, bb in zip(t, b)]) * 500
    e = np.full(len(t), 10.0)
    x = dict(zip(TEMPLATE_NAMES, template_features(t + 60000, b, f + rng.normal(0, 10, len(t)), e,
                                                   bank["templates"], bank["classes"])))
    assert x["best_stretch_Ia"] >= 1.45


# --------------------------------------------------------------------------------------------
# GP neural family
# --------------------------------------------------------------------------------------------
def test_make_21ch_gp_grid_deterministic():
    x = torch.randn(3, 10, 61)
    g = make_21ch_gp_grid(x)
    assert g.shape == (3, 21, 61) and torch.equal(g, make_21ch_gp_grid(x))
    assert torch.equal(g[:, :8], x[:, :8]) and torch.equal(g[:, 19:], x[:, 8:])
    assert (g[:, 15:19] > 0).all() and (g[:, 15:19] <= 1).all()


@pytest.mark.parametrize("cls", [GPResNet1D, GPPatchTransformer])
def test_gp_models_aux_head_and_late_fusion(cls):
    m = cls(ctx_dim=6, aux_dim=len(AUX_NAMES)).eval()
    x, c = torch.randn(4, 10, 61), torch.randn(4, 6)
    lo, au = m(x, c, return_aux=True)
    assert lo.shape == (4, 4) and au.shape == (4, 8)
    assert torch.allclose(m(x, c), lo)
    # an aux-free Stage-3 model of the same architecture loads the Stage-2 state (aux head unused)
    st = m.state_dict()
    m2 = cls(ctx_dim=6, aux_dim=8)
    m2.load_state_dict(st)


def test_patch_transformer_tokens_and_stage2_aux_training():
    from decam_snia.training.curriculum import gpr_proba, gpr_stage2, stage3_folds_gpr

    assert GPPatchTransformer().n_tok == 31
    rng = np.random.default_rng(0)
    n, ns = 30, 64
    X = rng.normal(size=(n, 10, 65)).astype(np.float32)
    y = np.array([1, 0] * (n // 2))
    folds = np.arange(n) % 5
    Xs = rng.normal(size=(ns, 10, 65)).astype(np.float32)
    y4 = np.arange(ns) % 4
    A = rng.normal(size=(ns, 8)).astype(np.float32)
    M = rng.random((ns, 8)) < 0.7
    dev = torch.device("cpu")
    m2 = gpr_stage2(Xs, y4, None, dev, epochs=1, seed=0, arch="patch", aux_targets=A, aux_mask=M, aux_w=0.25)
    assert gpr_proba(m2, X[:4], None, dev).shape == (4, 4)
    st = {k: v.detach().cpu() for k, v in m2.state_dict().items()}
    snid = np.arange(n) + 1
    audit = FitAudit(set(range(5000, 5010)), set(range(9000, 9010)))
    r = stage3_folds_gpr(st, X, y, folds, X[:6], X[:5], Xs, y4, dev, epochs=1, swa_last=1, n_seeds=2, seed=0,
                         audit=audit, snid_tr=snid, arch="patch", aux_dim=8, name="gp_patch_tfm")
    audit.assert_clean()
    for rec in audit.records:
        assert rec["snids"] <= set(snid[folds != rec["fold"]].tolist())
    assert sum(rec["purpose"] == "fold_fit" for rec in audit.records) == 5 * 2
    assert np.isfinite(r["oof"]).all() and r["val_folds"].shape == (5, 6)


# --------------------------------------------------------------------------------------------
# sim auxiliary physics
# --------------------------------------------------------------------------------------------
RAW_SIM = REPO / "data" / "raw" / "simulations"


@pytest.mark.integration
@pytest.mark.skipif(not (PROCESSED / "sim_sample_catalog.parquet").exists() or not RAW_SIM.exists(),
                    reason="simulations not available")
def test_load_sim_aux_physics_joins_every_sim_and_no_real_rows(tmp_path):
    sim_cat = pd.read_parquet(PROCESSED / "sim_sample_catalog.parquet")
    a = load_sim_aux_physics(sim_cat, RAW_SIM, tmp_path / "aux.npz")
    assert a["targets"].shape == (len(sim_cat), 8) == a["mask"].shape and a["names"] == list(AUX_NAMES)
    assert int(a["n_found"]) == len(sim_cat)
    assert np.isfinite(a["targets"]).all()
    M = a["mask"]
    for j in range(8):
        v = a["targets"][M[:, j], j]
        assert abs(v.mean()) < 1e-3 and abs(v.std() - 1) < 1e-2
        assert (a["targets"][~M[:, j], j] == 0).all()
    ia_file = sim_cat["sim_model_file"].astype(str).str.contains("SNIa").to_numpy()
    assert M[~ia_file, 6:].sum() == 0 and M[ia_file, 6:].mean() > 0.99        # SALT2 only for the Ia model
    raw = a["raw"]
    assert np.allclose(raw[:, 0], sim_cat["sim_redshift_cmb"].to_numpy(), equal_nan=False, atol=1e-5)
    # cache round-trip
    b = load_sim_aux_physics(sim_cat, RAW_SIM, tmp_path / "aux.npz")
    assert np.array_equal(a["targets"], b["targets"])
    # no real SNID: the join key is (sim_model_file, snid) inside the sim catalog only
    assert "sim_uid" in a and len(a["sim_uid"]) == len(sim_cat)


# --------------------------------------------------------------------------------------------
# saved Round 3 artifacts (when present)
# --------------------------------------------------------------------------------------------
R3 = REPO / "artifacts" / "iterations" / "round_3.json"


@pytest.mark.integration
@pytest.mark.skipif(not R3.exists(), reason="round 3 not run")
def test_round3_report_zero_fit_audit_violations_and_frozen_selection():
    import json
    R = json.loads(R3.read_text())
    assert R["provenance"]["splits_json_sha256"] == SPLITS_SHA256
    assert R["provenance"]["fit_audit_total_violations"] == 0
    assert R["provenance"]["report_audit"]["violations"] == []
    assert R["selection_frozen_utc"] <= R["test_evaluated_once_utc"]
    ens = ("blend_gp_neural", "blend_balanced_3fam", "blend_gp_heavy_3fam", "blend_gp_plus_joint5_50_50",
           "stack_simplex_fam", "stack_ridge_fam")
    for reg, rr in R["regimes"].items():
        S = rr["n_weighted_score"]
        assert set(S) == set(ens)
        best = max(S, key=lambda n: (S[n], rr["models"][n]["oof_train"]["pr_auc"]))
        assert rr["final_model"] == best
