"""Round 2 guards: splits integrity, des_matched-only cosmology columns, sim template bank, Track B
co-training isolation, nested (unbiased) inner-OOF, GP-ResNet1D / 5-class joint GBDT fold isolation."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from decam_snia.data.dataset import DES_MATCHED_DERIVED_PREFIXES, FeatureLeakageError, validate_feature_columns
from decam_snia.data.store import LightCurve
from decam_snia.features.physics_features import (
    FLUXNORM_NAMES,
    GRID_CHANNELS,
    GRID_PHASES,
    HOST_FEATURE_NAMES,
    PHYSICS_NAMES,
    gp_grid,
    physics_features,
)
from decam_snia.features.round2_views import (
    COSMO_NAMES,
    cosmo_features,
    distance_modulus,
    real_5class,
    track_b_unlabeled_frame,
)
from decam_snia.features.template_features import (
    TEMPLATE_NAMES,
    build_template_bank,
    template_features,
)
from decam_snia.training.strict_cv import (
    FitAudit,
    MemberSpec,
    TrackAData,
    blend_groups,
    calibrate_member,
    inner_folds,
    propensity_odds,
    run_member,
    stack_simplex_nested,
    subtype_balanced_sim_weights,
)

REPO = Path(__file__).resolve().parents[1]
PROCESSED = REPO / "data" / "processed"
SPLITS_SHA256 = "6f3149bd58d33a2c9bccf79e0e903a9c3f60695f2d8c9e753d12580b2da1f9d7"


# --------------------------------------------------------------------------------------------
# splits integrity
# --------------------------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.skipif(not (PROCESSED / "splits.json").exists(), reason="dataset not built")
def test_splits_json_sha256_unchanged():
    assert hashlib.sha256((PROCESSED / "splits.json").read_bytes()).hexdigest() == SPLITS_SHA256


# --------------------------------------------------------------------------------------------
# regimes: des_matched-only cosmology / extinction-derived columns
# --------------------------------------------------------------------------------------------
DERIVED = list(COSMO_NAMES) + ["abs_mag_anything", "rest_gp_rise10_g", "mw_corr_col_iz_p20"]


@pytest.mark.parametrize("regime", ["lc_only", "phot_only", "phot_all"])
@pytest.mark.parametrize("col", DERIVED)
def test_derived_cosmology_columns_rejected_outside_des_matched(regime, col):
    with pytest.raises(FeatureLeakageError):
        validate_feature_columns(["gp_dm15_r", col], regime)


@pytest.mark.parametrize("regime", ["des_matched", "phot_plus_hostz"])
def test_derived_cosmology_columns_accepted_in_des_matched(regime):
    assert DES_MATCHED_DERIVED_PREFIXES == ("abs_mag_", "rest_", "mw_corr_")
    validate_feature_columns(list(PHYSICS_NAMES) + list(TEMPLATE_NAMES) + list(HOST_FEATURE_NAMES)
                             + ["hostgal_specz", "hostgal_specz_err", "hostz_missing", "mwebv"] + DERIVED, regime)


def test_round2_feature_blocks_are_lc_only_clean_and_forbidden_columns_still_rejected():
    validate_feature_columns(list(PHYSICS_NAMES) + list(TEMPLATE_NAMES), "lc_only")
    for col in ("hostgal_specz", "hostgal_photoz", "hostgal_logmass", "hostgal_logsfr", "hostgal_logssfr",
                "hostgal_color", "mwebv", "redshift_final", "ra", "dec", "field", "ccdnum", "xpix", "ypix", "zeropt",
                "prob_snn_main", "prob_scone", "prob_snirf_v19", "probcc_beams", "sntype", "label",
                "in_des_hd_vincenzi24", "in_moller2024", "in_main_classification", "agn_scan", "search_type", "vpec",
                "lensdmu", "x1", "c", "mb"):
        with pytest.raises(FeatureLeakageError):
            validate_feature_columns([col], "phot_all")


def test_cosmo_features_distance_modulus_and_shapes():
    assert distance_modulus([0.1])[0] == pytest.approx(38.31, abs=0.02)
    assert np.isnan(distance_modulus([np.nan, -1.0])).all()
    phys = pd.DataFrame(np.full((3, len(PHYSICS_NAMES)), 20.0), columns=list(PHYSICS_NAMES))
    host = pd.DataFrame({"hostgal_mag_r": [20.0, 21.0, np.nan]})
    c = cosmo_features([0.1, np.nan, 0.3], [0.02, 0.01, 0.0], phys, host)
    assert list(c.columns) == list(COSMO_NAMES)
    assert c["abs_mag_peak_g"][0] == pytest.approx(20.0 - 3.186 * 0.02 - 38.31, abs=0.03)
    assert c.iloc[1][[n for n in COSMO_NAMES if not n.startswith("mw_corr")]].isna().all()
    assert np.isfinite(c["mw_corr_col_gr_p0"]).all()


def test_real_5class_mapping_matches_binary_label():
    df = pd.DataFrame({"spec_subtype_group": ["SNIa", "CC_II", "CC_Ibc", "AGN", "SLSN", "M-Star", "TDE"],
                       "y": [1, 0, 0, 0, 0, 0, 0]})
    assert real_5class(df).tolist() == [0, 1, 2, 4, 4, 4, 4]


# --------------------------------------------------------------------------------------------
# physics r2 features + GP grid
# --------------------------------------------------------------------------------------------
def _toy_lc(kind="ia", seed=0, stretch=1.0, amp=300.0):
    rng = np.random.default_rng(seed)
    t = np.sort(np.concatenate([np.arange(-40, 140, 4.0) + rng.uniform(0, 0.2, 45) for _ in range(4)]))
    band = np.tile(np.arange(4), len(t) // 4 + 1)[: len(t)]
    if kind == "ia":
        f = amp * np.exp(-t / (25 * stretch)) / (1 + np.exp(-t / (3 * stretch))) * \
            (1 + 0.3 * (band >= 2) * np.exp(-((t - 28) / 8) ** 2))
    elif kind == "ii":
        f = amp * 0.8 / (1 + np.exp(-t / 4)) * np.exp(-np.clip(t, 0, None) / 120) * (1 - 0.3 * (band == 0))
    else:
        f = 60 * np.sin(t / 9.0) + 30 * rng.normal(size=len(t))
    err = np.full(len(t), 8.0)
    return 56000 + t, band, f + rng.normal(0, 8, len(t)), err


def test_physics_r2_fluxnorm_features_and_gp_grid():
    names = list(PHYSICS_NAMES)
    assert names[-len(FLUXNORM_NAMES):] == list(FLUXNORM_NAMES) and len(FLUXNORM_NAMES) == 18
    ia = dict(zip(names, physics_features(*_toy_lc("ia"))))
    agn = dict(zip(names, physics_features(*_toy_lc("agn"))))
    for k in ("oow_rms_fn", "all_neg10", "all_min_fn", "post_logslope", "band_det_ent", "pk_rel_pos"):
        assert np.isfinite(ia[k])
    assert agn["all_neg10"] > ia["all_neg10"] and agn["all_min_fn"] < ia["all_min_fn"]
    assert ia["post_logslope"] < 0
    G1, G2 = gp_grid(*_toy_lc("ia")), gp_grid(*_toy_lc("ia"))
    assert G1.shape == (len(GRID_CHANNELS), len(GRID_PHASES)) == (10, 65)
    assert np.array_equal(G1, G2) and np.isfinite(G1).all()
    assert gp_grid([], [], [], []).shape == (10, 65)


# --------------------------------------------------------------------------------------------
# sim template bank
# --------------------------------------------------------------------------------------------
def _toy_sims(n_per=30):
    lcs, y4, ids = [], [], []
    kinds = {0: ("ia", 1.0), 1: ("ii", 1.0), 2: ("ia", 0.6), 3: ("ia", 0.8)}
    for c in range(4):
        for i in range(n_per):
            kind, st = kinds[c]
            mjd, band, f, e = _toy_lc(kind, seed=100 * c + i, stretch=st * (1 + 0.05 * (i % 5)))
            sid = 10_000_000_000 + 1000 * c + i
            lcs.append(LightCurve(sid, mjd, band, f.astype(np.float32), e.astype(np.float32),
                                  np.ones(len(mjd), np.float32), f / e > 5))
            y4.append(c)
            ids.append(sid)
    return lcs, np.asarray(y4), np.asarray(ids), np.full(len(ids), 40.0)


def test_sim_template_bank_uses_only_sims_and_is_deterministic():
    lcs, y4, ids, snr = _toy_sims()
    b1 = build_template_bank(lcs, y4, ids, snr, n_jobs=1)
    b2 = build_template_bank(lcs, y4, ids, snr, n_jobs=1)
    assert b1["sha256"] == b2["sha256"] and b1["templates"].shape == (20, 4, len(b1["phases"]))
    assert set(b1["sim_ids_used"].tolist()) <= set(ids.tolist())
    assert (b1["sim_ids_used"] >= 10_000_000_000).all()  # sim id space; real SNIDs are < 1e10
    assert np.isfinite(b1["templates"]).all() and np.allclose(b1["templates"].max(axis=(1, 2)), 1.0)
    x1 = template_features(*_toy_lc("ia", seed=7), b1["templates"], b1["classes"])
    x2 = template_features(*_toy_lc("ia", seed=7), b1["templates"], b1["classes"])
    assert x1.shape == (len(TEMPLATE_NAMES),) == (16,) and np.isfinite(x1).all() and np.array_equal(x1, x2)
    f = dict(zip(TEMPLATE_NAMES, x1))
    assert f["dlog_II_Ia_fixed"] > 0  # an Ia-like light curve fits the Ia templates better than the II ones
    assert np.isfinite(template_features([], [], [], [], b1["templates"], b1["classes"])).sum() == 0


@pytest.mark.integration
@pytest.mark.skipif(not (REPO / "artifacts" / "round2" / "sim_template_bank.npz").exists(), reason="bank not built")
def test_saved_sim_template_bank_has_zero_real_snids():
    from decam_snia.features.template_features import load_bank
    bank = load_bank(REPO / "artifacts" / "round2" / "sim_template_bank.npz")
    cat = pd.read_parquet(PROCESSED / "catalog.parquet", columns=["snid"])
    assert not set(bank["sim_ids_used"].tolist()) & set(cat["snid"].astype(np.int64).tolist())
    assert hashlib.sha256(bank["templates"].tobytes()).hexdigest() == bank["sha256"]


# --------------------------------------------------------------------------------------------
# strict CV toy data (5-class)
# --------------------------------------------------------------------------------------------
def _toy5(seed=0):
    rng = np.random.default_rng(seed)
    n, d = 150, 6
    y5 = rng.choice([0, 0, 0, 1, 2, 4], n)
    y = (y5 == 0).astype(int)
    X = rng.normal(size=(n, d)) + (y5[:, None] == 0) * 1.2
    folds = np.arange(n) % 5
    y4 = rng.choice([0, 1, 2, 3], 500, p=[0.4, 0.4, 0.15, 0.05])
    Xs = rng.normal(size=(500, d)) + (y4[:, None] == 0) * 1.2 + 0.3
    Xv, Xt = rng.normal(size=(30, d)), rng.normal(size=(20, d))
    return TrackAData(X, y, folds, np.arange(n) + 1000, Xv, (rng.random(30) < 0.6).astype(int), np.arange(30) + 5000,
                      Xt, np.arange(20) + 9000, [f"f{i}" for i in range(d)], Xs, (y4 == 0).astype(int), y5_tr=y5,
                      y_sim4=y4)


def _assert_records_inside_tr_k(audit, D):
    for rec in audit.records:
        if rec["purpose"] == "trackb_pseudo":
            continue
        k = rec["fold"]
        assert rec["snids"] <= set(D.snid_tr[D.folds != k].tolist())


@pytest.mark.parametrize("kind,params", [("lgbm", {"n_estimators": 60, "min_child_samples": 5}),
                                         ("xgb", {"n_estimators": 60}), ("cat", {"iterations": 60}),
                                         ("hgb", {"max_iter": 20, "min_samples_leaf": 5})])
def test_joint5_gbdt_fold_isolation_and_nested_es(kind, params):
    D = _toy5()
    audit = FitAudit(set(D.snid_val.tolist()), set(D.snid_te.tolist()))
    spec = MemberSpec(f"j5_{kind}", kind, params, use_sim=True, n_classes=5, sim_weighting="subtype", prop_power=0.5,
                      n_jobs=2)
    r = run_member(spec, D, audit)
    audit.assert_clean()
    _assert_records_inside_tr_k(audit, D)
    # nested ES: the inner model predicting ip[b] was early-stopped on rows outside b
    es = [rec for rec in audit.records if rec["purpose"] == "inner_es"]
    assert len(es) == 15
    for k in range(5):
        tr = np.flatnonzero(D.folds != k)
        recs = [rec for rec in es if rec["fold"] == k]
        for j, (a, b) in enumerate(inner_folds(D.y_tr[tr], 3, seed=101 * k)):
            assert not recs[j]["snids"] & set(D.snid_tr[tr[b]].tolist())
    for key in ("oof", "val", "test"):
        assert np.isfinite(r[key]).all() and ((r[key] >= 0) & (r[key] <= 1)).all()


def test_subtype_balanced_and_propensity_weights():
    y4 = np.array([0] * 50 + [1] * 30 + [2] * 15 + [3] * 5)
    w = subtype_balanced_sim_weights(y4)
    assert w[y4 == 0].sum() == pytest.approx(w.sum() / 2)
    for c in (1, 2, 3):
        assert w[y4 == c].sum() == pytest.approx(w.sum() / 6)
    rng = np.random.default_rng(0)
    o = propensity_odds(rng.normal(1, 1, (60, 4)), rng.normal(0, 1, (300, 4)), 0.5, n_jobs=1)
    assert o.shape == (300,) and np.isfinite(o).all() and o.mean() == pytest.approx(1.0)
    assert o.max() / o.min() < 1e3


# --------------------------------------------------------------------------------------------
# Track B co-training
# --------------------------------------------------------------------------------------------
def _toy_catalog():
    rng = np.random.default_rng(3)
    n = 60
    return pd.DataFrame({
        "snid": np.arange(n) + 1, "split": np.repeat(["train", "val", "test"], 20),
        "spec_subtype_group": np.tile(["Untyped", "Untyped", "SNIa", "AGN"], 15), "has_valid_lc": True,
        "max_snr": rng.uniform(5, 60, n), "prob_snn_main": rng.random(n), "prob_snn_v19": rng.random(n),
        "hostgal_mag_r": rng.normal(21, 1, n)})


def test_track_b_selection_never_reads_des_probabilities():
    cat = _toy_catalog()
    b1 = track_b_unlabeled_frame(cat)
    poisoned = cat.assign(prob_snn_main=np.nan, prob_snn_v19=-1.0)
    b2 = track_b_unlabeled_frame(poisoned)
    b3 = track_b_unlabeled_frame(cat.drop(columns=["prob_snn_main", "prob_snn_v19"]))
    assert b1["snid"].tolist() == b2["snid"].tolist() == b3["snid"].tolist()
    assert not any(c.startswith("prob") for c in b1.columns)
    assert (b1["split"] == "train").all() and (b1["spec_subtype_group"] == "Untyped").all()
    assert (b1["max_snr"] > 15).all()


def _ssl_run(extra_snids):
    sys.path.insert(0, str(REPO / "scripts"))
    from run_round2 import make_ssl_extra

    D = _toy5(1)
    audit = FitAudit(set(D.snid_val.tolist()), set(D.snid_te.tolist()))
    base = dict(use_sim=True, n_classes=5, sim_weighting="subtype", n_jobs=2)
    t1 = run_member(MemberSpec("t_lgbm", "lgbm", {"n_estimators": 200, "min_child_samples": 5}, keep_models=True,
                               **base), D, audit)
    t2 = run_member(MemberSpec("t_cat", "cat", {"iterations": 300, "learning_rate": 0.2}, keep_models=True, **base), D, audit)
    rng = np.random.default_rng(5)
    Xb = np.concatenate([rng.normal(size=(100, 6)) * 0.3 + 4.0, rng.normal(size=(100, 6)) * 0.3 - 4.0])
    log = []
    r = run_member(MemberSpec("ssl", "lgbm", {"n_estimators": 40, "min_child_samples": 5}, **base), D, audit,
                   extra_fn=make_ssl_extra([t1, t2], Xb, extra_snids, D, log))
    return D, audit, r, log


def test_track_b_cotraining_audit_zero_overlap():
    D, audit, r, log = _ssl_run(np.arange(200) + 50_000)
    audit.assert_clean()
    tb = [rec for rec in audit.records if rec["purpose"] == "trackb_pseudo"]
    assert len(tb) == 20 and sum(x["n_pseudo_ia"] + x["n_pseudo_non_ia"] for x in log) > 0
    for rec in tb:
        assert not rec["snids"] & (rec["te_snids"] | audit.val_snids | audit.test_snids)
        assert not rec["snids"] & set(D.snid_tr.tolist())
    assert all(x["overlap_te_k"] == x["overlap_val"] == x["overlap_test"] == 0 for x in log)
    assert "extra_rows" in r and np.isfinite(r["oof"]).all()


def test_track_b_audit_catches_val_or_test_snids():
    D = _toy5(1)
    bad = np.arange(200) + 50_000
    bad[:30] = D.snid_val  # inject Val SNIDs into "Track B"
    _, audit, _, log = _ssl_run(bad)
    if any(x["overlap_val"] for x in log):
        with pytest.raises(AssertionError):
            audit.assert_clean()


# --------------------------------------------------------------------------------------------
# calibration / simplex stacking
# --------------------------------------------------------------------------------------------
def test_calibration_and_simplex_stacking_are_fold_paired():
    D = _toy5(2)
    audit = FitAudit(set(D.snid_val.tolist()), set(D.snid_te.tolist()))
    ms = [run_member(MemberSpec("lr", "logreg", {"C": 0.08}, early_stop=False), D, audit),
          run_member(MemberSpec("mlp", "torch_mlp", {"epochs": 40, "n_seeds": 2}, early_stop=False), D, audit),
          run_member(MemberSpec("xgb", "xgb", {"n_estimators": 40}), D, audit)]
    cal = [calibrate_member(m, D.y_tr, D.folds, audit, D.snid_tr) for m in ms]
    st = stack_simplex_nested(cal, D.y_tr, D.folds, audit=audit, snid_tr=D.snid_tr)
    bl = blend_groups([(0.7, cal[:2]), (0.3, cal[2:])])
    audit.assert_clean()
    _assert_records_inside_tr_k(audit, D)
    assert len(st["simplex"]) == 5
    for s in st["simplex"]:
        assert min(s["w"]) >= 0 and sum(s["w"]) == pytest.approx(1.0)
    assert bl["weights"] == pytest.approx([0.35, 0.35, 0.3])
    for r in (st, bl, *cal):
        for key in ("oof", "val", "test"):
            assert np.isfinite(r[key]).all()


# --------------------------------------------------------------------------------------------
# neural: GP-ResNet1D fold isolation, transformer band fallback
# --------------------------------------------------------------------------------------------
def test_gp_resnet1d_fold_isolation():
    from decam_snia.training.curriculum import gpr_proba, gpr_stage2, stage3_folds_gpr

    rng = np.random.default_rng(0)
    n, ns = 40, 80
    X = rng.normal(size=(n, 10, 65)).astype(np.float32)
    y = np.array([1, 0] * (n // 2))
    X[y == 1, :4] += 0.5
    folds = np.arange(n) % 5
    Xs = rng.normal(size=(ns, 10, 65)).astype(np.float32)
    y4 = np.arange(ns) % 4
    dev = torch.device("cpu")
    m2 = gpr_stage2(Xs, y4, None, dev, epochs=1, seed=0)
    assert gpr_proba(m2, X[:5], None, dev).shape == (5, 4)
    snid = np.arange(n) + 1000
    audit = FitAudit(set(range(5000, 5010)), set(range(9000, 9010)))
    st = {k: v.detach().cpu() for k, v in m2.state_dict().items()}
    r = stage3_folds_gpr(st, X, y, folds, X[:10], X[:8], Xs, y4, dev, epochs=2, swa_last=1, n_seeds=1, seed=0,
                         audit=audit, snid_tr=snid)
    audit.assert_clean()
    for rec in audit.records:
        assert rec["snids"] <= set(snid[folds != rec["fold"]].tolist())
    assert {rec["purpose"] for rec in audit.records} == {"inner_fit", "fold_fit"}
    assert np.isfinite(r["oof"]).all() and r["val_folds"].shape == (5, 10)
    for k, (tr, ip) in enumerate(r["inner"]):
        assert np.array_equal(tr, np.flatnonzero(folds != k)) and np.isfinite(ip).all()


def test_gp_resnet1d_host_late_fusion_shapes():
    from decam_snia.models.gp_resnet import GPResNet1D
    m = GPResNet1D(ctx_dim=6).eval()
    out = m(torch.randn(3, 10, 61), torch.randn(3, 6))
    assert out.shape == (3, 4)


def test_transformer_band_fallback_backward_compatible():
    from decam_snia.models.transformer import MaskedLightCurveTransformer
    old = MaskedLightCurveTransformer(d_model=32, n_heads=2, n_layers=1, dim_ff=64, n_feat=8, band_pool=True,
                                      num_classes=4)
    new = MaskedLightCurveTransformer(d_model=32, n_heads=2, n_layers=1, dim_ff=64, n_feat=8, band_pool=True,
                                      num_classes=4, band_fallback=True)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert set(missing) == {"W_bp.weight", "W_bp.bias"} and not unexpected
    old.eval(), new.eval()
    L = 12
    batch = {"u": torch.randn(2, L, 8), "dt": torch.linspace(-20, 40, L).repeat(2, 1),
             "band": torch.tensor([[1] * L, [0, 1, 2, 3] * 3]), "valid": torch.ones(2, L, dtype=torch.bool),
             "gobs": torch.randn(2, 12)}
    with torch.no_grad():
        h_cls, H = new.encode(batch)
        h_attn, _ = new.attn_pool(H, batch["valid"])
        # multi-band LC: identical latent to the old model (fallback inactive, W_bp zero-initialized)
        assert torch.allclose(old.encode_latent(batch)[1], new.encode_latent(batch)[1], atol=1e-5)
        # single-band LC: empty-band slots now carry h_attn instead of zeros → latent differs
        assert not torch.allclose(old.encode_latent(batch)[0], new.encode_latent(batch)[0], atol=1e-4)
