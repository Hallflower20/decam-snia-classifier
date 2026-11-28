"""Round 1 guards: splits integrity, regime column validation, strict-CV isolation, physics features."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decam_snia.data.catalog import HOST_PHOT_CATALOG_COLUMNS, clean_host_photometry
from decam_snia.data.dataset import FeatureLeakageError, canonical_regime, validate_feature_columns
from decam_snia.features.physics_features import HOST_FEATURE_NAMES, PHYSICS_NAMES, physics_features
from decam_snia.features.tabular_features import TABULAR_NAMES, validate_model_inputs
from decam_snia.training.strict_cv import (
    FitAudit,
    MemberSpec,
    TrackAData,
    blend_logit_mean,
    inner_folds,
    run_member,
    stack_ridge,
)

REPO = Path(__file__).resolve().parents[1]
PROCESSED = REPO / "data" / "processed"
#: SHA-256 of data/processed/splits.json at the start of Round 1 (must never change).
SPLITS_SHA256 = "6f3149bd58d33a2c9bccf79e0e903a9c3f60695f2d8c9e753d12580b2da1f9d7"


# --------------------------------------------------------------------------------------------
# splits integrity
# --------------------------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.skipif(not (PROCESSED / "splits.json").exists(), reason="dataset not built")
def test_splits_json_sha_and_catalog_assignments_preserved():
    p = PROCESSED / "splits.json"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == SPLITS_SHA256
    sp = json.loads(p.read_text())
    cat = pd.read_parquet(PROCESSED / "catalog.parquet")
    for s in ("train", "val", "test"):
        assert sorted(cat.loc[cat["split"] == s, "snid"].astype(int).tolist()) == sp["snids"][s]
    for k, ids in sp["train_cv_folds"].items():
        assert sorted(cat.loc[cat["cv_fold"] == int(k), "snid"].astype(int).tolist()) == ids
    # enrichment added the photometric host columns without touching identity columns
    for c in HOST_PHOT_CATALOG_COLUMNS:
        assert c in cat.columns
    summ = json.loads((PROCESSED / "dataset_summary.json").read_text())
    if "host_photometry_enrichment" in summ:
        assert summ["host_photometry_enrichment"]["splits_json_sha256"] == SPLITS_SHA256


# --------------------------------------------------------------------------------------------
# regimes
# --------------------------------------------------------------------------------------------
PHOT_ALL_REJECT = ["hostgal_specz", "hostgal_specz_err", "hostgal_photoz", "hostgal_logmass", "hostgal_logsfr",
                   "hostgal_logssfr", "hostgal_color", "hostgal_color_err", "hostgal2_logmass", "mwebv", "mwebv_err",
                   "field", "field_tier", "ra", "dec", "ccdnum", "xpix", "ypix", "zeropt", "prob_snn_main",
                   "prob_scone", "prob_snirf_v19", "probcc_beams", "sntype", "label", "label_hd_strict",
                   "in_des_hd_vincenzi24", "in_moller2024", "in_main_classification", "agn_scan", "search_type",
                   "vpec", "lensdmu", "x1", "c", "mb", "redshift_final", "redshift_final_err", "hostgal_objid",
                   "hostgal_ra", "sim_hostlib(logmass_true)"]
PHOT_ALL_ACCEPT = ["hostgal_ddlr", "hostgal_snsep", "hostgal_mag_r", "hostgal_magerr_r", "hostgal_sb_fluxcal_r",
                   "hostgal_nmatch", "hostgal2_ddlr", "hostgal2_present", "delta_m_host_r", "host_g_minus_r",
                   "host_is_hostless", "host_is_nuclear"]


@pytest.mark.parametrize("col", PHOT_ALL_REJECT)
def test_phot_all_rejects_spectroscopic_sed_footprint_and_target_columns(col):
    with pytest.raises(FeatureLeakageError):
        validate_feature_columns(["gp_dm15_r", col], "phot_all")


def test_phot_all_accepts_photometric_host_imaging():
    validate_feature_columns(PHOT_ALL_ACCEPT + list(PHYSICS_NAMES) + list(HOST_FEATURE_NAMES), "phot_all")


@pytest.mark.parametrize("regime", ["lc_only", "phot_only"])
def test_lc_only_rejects_every_host_column(regime):
    validate_feature_columns(list(PHYSICS_NAMES) + list(TABULAR_NAMES), regime)
    for col in PHOT_ALL_ACCEPT + list(HOST_FEATURE_NAMES) + ["hostgal_specz", "mwebv"]:
        with pytest.raises(FeatureLeakageError):
            validate_feature_columns([col], regime)


def test_des_matched_adds_only_hostz_and_mwebv():
    assert canonical_regime("phot_plus_hostz") == "des_matched" and canonical_regime("phot_only") == "lc_only"
    validate_feature_columns(PHOT_ALL_ACCEPT + ["hostgal_specz", "hostgal_specz_err", "hostz_missing", "mwebv"],
                             "des_matched")
    validate_model_inputs(["z00", "hostgal_specz", "mwebv"], "des_matched")
    for col in ("hostgal_logmass", "hostgal_photoz", "mwebv_err", "ra", "prob_snn_main", "redshift_final"):
        with pytest.raises(FeatureLeakageError):
            validate_feature_columns([col], "des_matched")
    with pytest.raises(ValueError):
        validate_feature_columns(["x"], "nonsense")


def test_host_sentinel_cleaning():
    head = pd.DataFrame({
        "HOSTGAL_NMATCH": [1, 0, 2], "HOSTGAL_DDLR": [0.5, -9.0, 95.0], "HOSTGAL_SNSEP": [1.0, -9, 0.2],
        "HOSTGAL_MAG_r": [21.0, -999.0, 999.0], "HOSTGAL_MAG_g": [-10.0, 22.0, 99.0],
        "HOSTGAL_MAGERR_r": [0.01, -10.0, 999.0], "HOSTGAL_SB_FLUXCAL_r": [12.0, -999.0, 2e8],
        "HOSTGAL2_DDLR": [-9.0, 3.0, -9.0],
    })
    h = clean_host_photometry(head)
    assert h["hostgal_ddlr"].tolist()[0] == pytest.approx(0.5) and np.isnan(h["hostgal_ddlr"][1:]).all()
    assert h["hostgal_mag_r"].notna().tolist() == [True, False, False]
    assert h["hostgal_mag_g"].notna().tolist() == [False, True, False]
    assert h["hostgal_magerr_r"].notna().tolist() == [True, False, False]
    assert h["hostgal_sb_fluxcal_r"].notna().tolist() == [True, False, False]
    # row 1: NMATCH = 0; row 2: matched but every imaging measurement is a sentinel
    assert h["hostgal_missing"].tolist() == [False, True, True]
    assert h["hostgal2_present"].tolist() == [False, True, False]
    assert np.isnan(h["hostgal_mag_i"]).all()  # absent columns -> NaN


# --------------------------------------------------------------------------------------------
# physics features
# --------------------------------------------------------------------------------------------
def _toy_lc(kind="ia", seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(np.concatenate([np.arange(-40, 120, 4.0) + rng.uniform(0, 0.2, 40) for _ in range(4)]))
    band = np.tile(np.arange(4), len(t) // 4 + 1)[: len(t)]
    if kind == "ia":
        f = 300 * np.exp(-(t - 0) / 25) / (1 + np.exp(-(t - 0) / 3)) * (1 + 0.3 * (band >= 2) * np.exp(-((t - 28) / 8) ** 2))
    else:
        f = np.where(np.abs(t - 8.1) < 0.5, 500.0, 0.0)  # one-night flare in all bands
    err = np.full(len(t), 8.0)
    return 56000 + t, band, f + rng.normal(0, 8, len(t)), err


def test_physics_features_finite_and_deterministic():
    for kind in ("ia", "spike"):
        x1 = physics_features(*_toy_lc(kind))
        x2 = physics_features(*_toy_lc(kind))
        assert x1.shape == (len(PHYSICS_NAMES),)
        np.testing.assert_array_equal(np.nan_to_num(x1, nan=-1), np.nan_to_num(x2, nan=-1))
        assert not np.isinf(x1).any()
    ia = dict(zip(PHYSICS_NAMES, physics_features(*_toy_lc("ia"))))
    sp = dict(zip(PHYSICS_NAMES, physics_features(*_toy_lc("spike"))))
    assert np.isfinite(ia["gp_dm15_r"]) and np.isfinite(ia["bz_tfall_r"]) and ia["span_snr_gt5"] > 30
    assert sp["span_snr_gt5"] < 1 and sp["imp_peaknight_frac"] > 0.3 and sp["imp_f1_medpos"] > 3 * ia["imp_f1_medpos"]
    assert len(physics_features([], [], [], [])) == len(PHYSICS_NAMES)


# --------------------------------------------------------------------------------------------
# strict CV isolation
# --------------------------------------------------------------------------------------------
def _toy_data(seed=0, with_sim=True):
    rng = np.random.default_rng(seed)
    n, nv, nt, d = 120, 30, 30, 6
    y = (rng.random(n) < 0.6).astype(int)
    X = rng.normal(size=(n, d)) + y[:, None] * 0.8
    X[rng.random(X.shape) < 0.05] = np.nan
    folds = np.arange(n) % 5
    yv = (rng.random(nv) < 0.6).astype(int)
    Xv = rng.normal(size=(nv, d)) + yv[:, None] * 0.8
    Xt = rng.normal(size=(nt, d))
    ys = (rng.random(400) < 0.4).astype(int)
    Xs = rng.normal(size=(400, d)) + ys[:, None] * 0.8
    return TrackAData(X, y, folds, np.arange(n) + 1000, Xv, yv, np.arange(nv) + 5000, Xt, np.arange(nt) + 9000,
                      [f"f{i}" for i in range(d)], Xs if with_sim else None, ys if with_sim else None)


@pytest.mark.parametrize("kind,use_sim", [("xgb", False), ("xgb", True), ("hgb", True), ("logreg", False)])
def test_strict_cv_member_isolation_and_finite_predictions(kind, use_sim):
    D = _toy_data()
    audit = FitAudit(set(D.snid_val.tolist()), set(D.snid_te.tolist()))
    spec = MemberSpec(f"toy_{kind}", kind, {"n_estimators": 60} if kind == "xgb" else
                      ({"max_iter": 60} if kind == "hgb" else {}), use_sim=use_sim, early_stop=kind != "logreg")
    r = run_member(spec, D, audit)
    audit.assert_clean()
    assert len(audit.records) >= 5 * 3
    for rec in audit.records:  # every fit used only tr_k rows of the right fold
        k = rec["fold"]
        allowed = set(D.snid_tr[D.folds != k].tolist())
        assert rec["snids"] <= allowed and not rec["snids"] & set(D.snid_tr[D.folds == k].tolist())
    for key in ("oof", "val", "test"):
        assert np.isfinite(r[key]).all() and ((r[key] >= 0) & (r[key] <= 1)).all()
    assert r["val_folds"].shape == (5, len(D.y_val)) and r["test_folds"].shape == (5, len(D.snid_te))
    for k, (tr, ip) in enumerate(r["inner"]):  # inner-OOF stays inside tr_k
        assert np.array_equal(tr, np.flatnonzero(D.folds != k)) and np.isfinite(ip).all()


def test_audit_detects_leakage():
    D = _toy_data()
    audit = FitAudit(set(D.snid_val.tolist()), set(D.snid_te.tolist()))
    audit.log("bad", 0, "fold_fit", np.concatenate([D.snid_tr[D.folds != 0], D.snid_val[:1]]), D.snid_tr[D.folds == 0])
    with pytest.raises(AssertionError):
        audit.assert_clean()
    audit2 = FitAudit()
    audit2.log("bad", 0, "fold_fit", D.snid_tr, D.snid_tr[D.folds == 0])  # te_k inside training
    assert audit2.violations()


def test_trackadata_rejects_split_overlap():
    D = _toy_data()
    with pytest.raises(AssertionError):
        TrackAData(D.X_tr, D.y_tr, D.folds, D.snid_tr, D.X_val, D.y_val, D.snid_tr[: len(D.y_val)], D.X_te,
                   D.snid_te, D.names)


def test_fold_paired_stacking_and_blend():
    D = _toy_data()
    audit = FitAudit(set(D.snid_val.tolist()), set(D.snid_te.tolist()))
    m1 = run_member(MemberSpec("a", "logreg", early_stop=False), D, audit)
    m2 = run_member(MemberSpec("b", "xgb", {"n_estimators": 50}), D, audit)
    st = stack_ridge([m1, m2], D.y_tr, D.folds, audit=audit, snid_tr=D.snid_tr)
    bl = blend_logit_mean([m1, m2])
    audit.assert_clean()
    for r in (st, bl):
        for key in ("oof", "val", "test"):
            assert np.isfinite(r[key]).all()
    meta = [r for r in audit.records if r["purpose"] == "meta_fit"]
    assert len(meta) == 5 and all(not (r["snids"] & r["te_snids"]) for r in meta)


def test_inner_folds_are_stratified_and_disjoint():
    y = np.array([0] * 20 + [1] * 40)
    sp = inner_folds(y, 3, seed=1)
    seen = np.concatenate([b for _, b in sp])
    assert sorted(seen.tolist()) == list(range(60))
    for a, b in sp:
        assert not set(a) & set(b) and abs(y[b].mean() - 2 / 3) < 0.1
