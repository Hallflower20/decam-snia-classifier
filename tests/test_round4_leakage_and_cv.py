"""Round 4 guards: the 79-column Sim-vs-Real shortcut drop (sim-compatible views only), HOST_CLEAN /
DESM_CTX_CLEAN context integrity, ZeroInitResidualHost (exact init identity, live gradients, real-only
host branch), GPResNet1D(use_21ch) / GPBiGRUAttn shapes, de-correlated PrunedKernel fold isolation,
splits.json integrity and Round 4 report structure (selection frozen before Test)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from decam_snia.data.dataset import validate_feature_columns
from decam_snia.features.physics_features import HOST_FEATURE_NAMES, HOST_SIM_COMPATIBLE, PHYSICS_NAMES
from decam_snia.features.round1_views import TABULAR_NAMES
from decam_snia.features.round2_views import COSMO_NAMES, DESM_NAMES, DESM_SIM_COMPATIBLE
from decam_snia.features.round3_views import JOINT_DOMAIN_SHORTCUT_DROP
from decam_snia.features.round4_views import (
    DESM_CTX_CLEAN,
    HOST_CLEAN,
    JOINT_DOMAIN_SHORTCUT_DROP_R4,
    KEPT_VARIABILITY_R4,
    LEGACY_SHORTCUTS_R4,
    NEW_SHORTCUTS_R4,
    RAW_APPARENT_HOST_R4,
    SURVEY_COUNTS_MOMENTS_R4,
    Round4Tables,
)
from decam_snia.features.template_features import TEMPLATE_NAMES
from decam_snia.models.gp_resnet import GPBiGRUAttn, GPPatchTransformer, GPResNet1D, make_gp_model
from decam_snia.training import curriculum as CU
from decam_snia.training.strict_cv import FitAudit, MemberSpec, PrunedKernel, TrackAData, run_member

REPO = Path(__file__).resolve().parents[1]
PROCESSED = REPO / "data" / "processed"
SPLITS_SHA256 = "6f3149bd58d33a2c9bccf79e0e903a9c3f60695f2d8c9e753d12580b2da1f9d7"
RAW_HOST_RE = re.compile(r"^(hostgal_mag_[griz]|host_asinh_sb_[griz])$")


# --------------------------------------------------------------------------------------------
# splits integrity
# --------------------------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.skipif(not (PROCESSED / "splits.json").exists(), reason="dataset not built")
def test_splits_json_sha256_unchanged_round4():
    assert hashlib.sha256((PROCESSED / "splits.json").read_bytes()).hexdigest() == SPLITS_SHA256


# --------------------------------------------------------------------------------------------
# column lists
# --------------------------------------------------------------------------------------------
def test_r4_drop_list_composition():
    assert len(LEGACY_SHORTCUTS_R4) == 13 and len(SURVEY_COUNTS_MOMENTS_R4) == 16 and len(RAW_APPARENT_HOST_R4) == 8
    assert len(NEW_SHORTCUTS_R4) == 37 == len(set(NEW_SHORTCUTS_R4))
    assert len(JOINT_DOMAIN_SHORTCUT_DROP_R4) == 79 == len(set(JOINT_DOMAIN_SHORTCUT_DROP_R4))
    assert set(JOINT_DOMAIN_SHORTCUT_DROP) < set(JOINT_DOMAIN_SHORTCUT_DROP_R4)
    assert not set(JOINT_DOMAIN_SHORTCUT_DROP) & set(NEW_SHORTCUTS_R4)
    universe = set(TABULAR_NAMES) | set(PHYSICS_NAMES) | set(TEMPLATE_NAMES) | set(HOST_FEATURE_NAMES)
    assert set(JOINT_DOMAIN_SHORTCUT_DROP_R4) <= universe, "every dropped column must exist in a block"


def test_r4_keeps_astrophysical_variability_and_gp_channel8():
    assert not set(KEPT_VARIABILITY_R4) & set(JOINT_DOMAIN_SHORTCUT_DROP_R4)
    present = set(TABULAR_NAMES) | set(PHYSICS_NAMES)
    assert set(KEPT_VARIABILITY_R4) <= present
    # GP-grid channel 8 (log10 s_peak) is consumed by the networks regardless of the tabular drop
    x = torch.zeros(2, 10, 61)
    x[:, 8] = 1.234
    m = make_gp_model("resnet21").eval()
    x2 = x.clone()
    x2[:, 8] = -1.0
    assert not torch.allclose(m(x), m(x2))


def test_host_clean_and_desm_ctx_clean_are_scale_invariant_and_regime_valid():
    assert len(HOST_CLEAN) == 21 and len(set(HOST_CLEAN)) == 21
    assert len(DESM_CTX_CLEAN) == 39
    assert set(HOST_CLEAN) <= set(HOST_SIM_COMPATIBLE)
    for ctx in (HOST_CLEAN, DESM_CTX_CLEAN):
        assert not [c for c in ctx if RAW_HOST_RE.match(c)]
        assert "host_sb_to_peak_r" not in ctx
    assert not set(HOST_CLEAN) & set(JOINT_DOMAIN_SHORTCUT_DROP_R4)
    validate_feature_columns(list(HOST_CLEAN), "phot_all")
    validate_feature_columns(list(DESM_CTX_CLEAN), "des_matched")
    assert DESM_CTX_CLEAN == HOST_CLEAN + tuple(DESM_SIM_COMPATIBLE) + tuple(COSMO_NAMES)
    assert "hostgal_specz_err" not in DESM_CTX_CLEAN     # not simulated → never in a sim-compatible context


def _fake_block(n=7, seed=0):
    rng = np.random.default_rng(seed)
    mk = lambda names: pd.DataFrame(rng.normal(size=(n, len(names))).astype(np.float32), columns=list(names))  # noqa
    return {"leg": mk(TABULAR_NAMES), "phys": mk(PHYSICS_NAMES), "tpl": mk(TEMPLATE_NAMES),
            "host": mk(HOST_FEATURE_NAMES), "desm": mk(DESM_NAMES), "cosmo": mk(COSMO_NAMES)}


@pytest.mark.parametrize("regime", ["lc_only", "phot_all", "des_matched"])
def test_round4_sim_compatible_views_drop_all_79(regime):
    blk = _fake_block()
    X_s, n_s = Round4Tables._assemble(None, blk, regime, True)
    X_f, n_f = Round4Tables._assemble(None, blk, regime, False)
    assert not set(n_s) & set(JOINT_DOMAIN_SHORTCUT_DROP_R4)
    assert X_s.shape[1] == len(n_s) and X_f.shape[1] == len(n_f)
    assert set(KEPT_VARIABILITY_R4) <= set(n_s)
    # real-only (prior_*) view keeps every regime-valid shortcut column
    present = [c for c in JOINT_DOMAIN_SHORTCUT_DROP_R4 if c in n_f]
    assert len(present) == (70 if regime == "lc_only" else 79)
    if regime == "lc_only":
        assert not [c for c in n_f if c.startswith("host")]
    validate_feature_columns(n_s, regime)
    validate_feature_columns(n_f, regime)


def test_round4_context_columns():
    blk = _fake_block()
    assert Round4Tables.context(None, blk, "host").shape == (7, 21)
    assert Round4Tables.context(None, blk, "desm").shape == (7, 39)


@pytest.mark.integration
@pytest.mark.skipif(not (REPO / "artifacts" / "round4" / "features_info.json").exists(), reason="round 4 not run")
def test_round4_features_info_counts():
    fi = json.loads((REPO / "artifacts" / "round4" / "features_info.json").read_text())
    assert fi["n_drop_total"] == 79 and fi["n_drop_new_r4"] == 37
    assert fi["shapes"]["lc_only"]["n_dropped"] == 70
    assert fi["shapes"]["phot_all"]["n_dropped"] == 79 == fi["shapes"]["des_matched"]["n_dropped"]
    assert fi["host_clean"] == list(HOST_CLEAN)


# --------------------------------------------------------------------------------------------
# GP-grid architectures
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arch", ["resnet21", "patch", "bigru"])
@pytest.mark.parametrize("ctx_dim", [0, 78])
def test_gp_arch_forward_and_aux_shapes(arch, ctx_dim):
    torch.manual_seed(0)
    m = make_gp_model(arch, ctx_dim=ctx_dim, aux_dim=8).eval()
    x = torch.randn(5, 10, 61)
    c = torch.randn(5, ctx_dim) if ctx_dim else None
    logits, aux = m(x, c, return_aux=True)
    assert logits.shape == (5, 4) and aux.shape == (5, 8)
    assert m.embed(x).shape == (5, 128)
    if not ctx_dim:
        assert torch.allclose(m.forward_lc(x), m(x))
    else:
        with pytest.raises(AssertionError):
            m.forward_lc(x)


def test_gpresnet_defaults_backward_compatible():
    m = GPResNet1D(aux_dim=8)
    keys = set(m.state_dict())
    assert not any(k.startswith(("attn_pool", "proj")) for k in keys)
    assert m.stem[0].in_channels == 10 and m.head.in_features == 128 and m.aux_head.in_features == 128
    m21 = GPResNet1D(use_21ch=True, aux_dim=8)
    assert m21.stem[0].in_channels == 21 and "attn_pool.q.weight" in m21.state_dict()
    assert m21.proj[0].in_features == 3 * 64 and m21.proj[0].out_features == 128


def test_gpbigru_structure():
    m = GPBiGRUAttn(aux_dim=8)
    assert m.gru.bidirectional and m.gru.num_layers == 2 and m.gru.hidden_size == 64 and m.gru.dropout == 0.15
    assert m.conv[0].in_channels == 21 and m.conv[0].out_channels == 64 and m.conv[0].kernel_size == (3,)
    assert m.proj[0].in_features == 384 and m.head.out_features == 4
    assert isinstance(GPPatchTransformer(), torch.nn.Module)


# --------------------------------------------------------------------------------------------
# ZeroInitResidualHost
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arch", ["resnet21", "patch", "bigru"])
def test_zero_init_residual_host_identity_live_grads_and_real_only(arch):
    torch.manual_seed(0)
    base = make_gp_model(arch, aux_dim=8)
    base_ref = make_gp_model(arch, aux_dim=8)
    base_ref.load_state_dict(base.state_dict())
    w = CU.ZeroInitResidualHost(base, ctx_dim=42, ctx_hidden=32, ctx_dropout=0.35)
    assert torch.count_nonzero(w.host_out.weight) == 0 and torch.count_nonzero(w.host_out.bias) == 0
    assert not any("gate" in n for n, _ in w.named_parameters())       # no multiplicative 0·0 gate
    x, c = torch.randn(8, 10, 61), torch.randn(8, 42)
    w.eval(), base_ref.eval()
    with torch.no_grad():
        assert torch.equal(w(x, c), base_ref(x))                          # step 0 ≡ pure-LC base
        assert torch.equal(w(x, c, torch.ones(8)), base_ref.forward_lc(x))
    w.train()
    # (a) real rows → non-zero host_out gradient on step 1
    y_real = torch.tensor([10, 11] * 4)
    CU.mixed_loss(w(x, c, (y_real >= CU.REAL_OFFSET).float()), y_real, torch.ones(8)).backward()
    assert w.host_out.weight.grad.abs().sum() > 0 and w.host_out.bias.grad.abs().sum() > 0
    # (b) simulated rows (mask 0) → exactly zero gradient on the whole host branch
    w.zero_grad(set_to_none=False)
    y_sim = torch.tensor([0, 1, 2, 3] * 2)
    CU.mixed_loss(w(x, c, (y_sim >= CU.REAL_OFFSET).float()), y_sim, torch.ones(8)).backward()
    for p in w.host_parameters():
        assert p.grad is not None and torch.count_nonzero(p.grad) == 0
    # (c) mixed batch: host gradient equals that of the real rows alone
    w.eval()
    xm, cm = torch.cat([x[:4], x[4:]]), torch.cat([c[:4], torch.randn(4, 42) * 50])
    ym = torch.tensor([10, 11, 10, 11, 0, 1, 2, 3])
    w.zero_grad()
    with torch.no_grad():
        w.host_out.weight.normal_()
    CU.mixed_loss(w(xm, cm, (ym >= CU.REAL_OFFSET).float()), ym, torch.ones(8)).backward()
    g_mixed = w.host_out.weight.grad.clone()
    w.zero_grad()
    CU.mixed_loss(w(xm[:4], cm[:4], torch.ones(4)), ym[:4], torch.ones(4)).backward()
    assert torch.allclose(g_mixed * 8, w.host_out.weight.grad * 4, atol=1e-6)


def test_zero_init_host_one_step_moves_real_outputs_only():
    torch.manual_seed(1)
    w = CU.ZeroInitResidualHost(make_gp_model("bigru"), ctx_dim=10, ctx_dropout=0.0)
    x, c = torch.randn(6, 10, 61), torch.randn(6, 10)
    opt = torch.optim.SGD(w.host_parameters(), lr=0.5)
    y = torch.tensor([10, 11, 10, 11, 10, 11])
    w.eval()
    before = w(x, c).detach()
    CU.mixed_loss(w(x, c, torch.ones(6)), y, torch.ones(6)).backward()
    opt.step()
    after_real = w(x, c, torch.ones(6)).detach()
    after_sim = w(x, c, torch.zeros(6)).detach()
    assert not torch.allclose(before, after_real)
    assert torch.equal(after_sim, w.base.forward_lc(x).detach())


def _toy_grids(n=50, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.6).astype(int)
    X = rng.normal(size=(n, 10, 65)).astype(np.float32)
    X[:, 0] += y[:, None]
    C = {"train": rng.normal(size=(n, 21)), "val": rng.normal(size=(8, 21)), "test": rng.normal(size=(6, 21))}
    C["train"][rng.random((n, 21)) < 0.1] = np.nan
    return X, y, np.arange(n) % 5, C, rng


def test_stage3_real_host_fold_isolated_ctx_scaler_audit():
    X, y, folds, C, rng = _toy_grids()
    Xs = rng.normal(size=(40, 10, 65)).astype(np.float32)
    y4 = rng.integers(0, 4, 40)
    st = {k: v for k, v in make_gp_model("resnet21", aux_dim=8).state_dict().items()}
    snid = np.arange(len(y)) + 1
    au = FitAudit(set(range(5000, 5008)), set(range(9000, 9006)))
    r = CU.stage3_folds_gpr_real_host(st, X, y, folds, X[:8], X[:6], Xs, y4, torch.device("cpu"), C, epochs=1,
                                      swa_last=1, n_seeds=1, n_inner=2, audit=au, snid_tr=snid, arch="resnet21",
                                      aux_dim=8, batch_size=16)
    au.assert_clean()
    purposes = {q["purpose"] for q in au.records}
    assert {"ctx_scaler_fit", "ctx_scaler_fit_inner", "inner_fit", "fold_fit"} <= purposes
    for q in au.records:
        if q["purpose"].startswith("ctx_scaler_fit"):
            assert not q["snids"] & q["te_snids"]
    assert np.isfinite(r["oof"]).all() and r["val_folds"].shape == (5, 8) and r["test_folds"].shape == (5, 6)
    assert all(np.isfinite(ip).all() for _, ip in r["inner"])


def test_gpr_loop_param_groups_keep_their_lrs():
    m = CU.ZeroInitResidualHost(make_gp_model("resnet21"), ctx_dim=4)
    groups = [{"params": m.lc_parameters(), "lr": 5e-4, "weight_decay": 1e-2},
              {"params": m.host_parameters(), "lr": 2e-3, "weight_decay": 0.10}]
    opt = torch.optim.AdamW(groups)
    assert [g["lr"] for g in opt.param_groups] == [5e-4, 2e-3]
    assert not {id(p) for p in m.lc_parameters()} & {id(p) for p in m.host_parameters()}
    assert len(m.lc_parameters()) + len(m.host_parameters()) == len(list(m.parameters()))


# --------------------------------------------------------------------------------------------
# PrunedKernel (Round 4 selection modes)
# --------------------------------------------------------------------------------------------
def _toy(n=120, d=30, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.6).astype(int)
    X = rng.normal(size=(n, d))
    X[:, :4] += 1.2 * y[:, None]
    X[:, 5] = X[:, 0] + 0.05 * rng.normal(size=n)           # near-duplicate of a strong column
    X[rng.random(X.shape) < 0.05] = np.nan
    X[:, -1] = np.nan
    nv, nt = 30, 25
    yv = (rng.random(nv) < 0.6).astype(int)
    Xv, Xt = rng.normal(size=(nv, d)), rng.normal(size=(nt, d))
    return TrackAData(X, y, np.arange(n) % 5, np.arange(n) + 1, Xv, yv, np.arange(nv) + 5000, Xt,
                      np.arange(nt) + 9000, [f"f{i}" for i in range(d)])


R4_KERNELS = [
    ("prior_logreg", "logreg_clean", dict(sel_mode="all", C=0.015)),
    ("prior_rbf_svm", "rbf_svm", dict(sel_mode="all", pca_var=0.95, C=1.0)),
    ("prior_enet", "enet", dict(sel_mode="corr", max_corr=0.85, top_k=999, C=0.05, l1_ratio=0.2)),
]


@pytest.mark.parametrize("name,kind,params", R4_KERNELS)
def test_prunedkernel_r4_modes_strict_fold_isolation(name, kind, params):
    D = _toy()
    au = FitAudit(set(D.snid_val), set(D.snid_te))
    r = run_member(MemberSpec(name, kind, params, early_stop=False), D, au)
    au.assert_clean()
    assert not au.violations()
    # perturbing fold-0 held-out rows must not change the fold-0 model's Val / Test predictions
    D2 = _toy()
    te0 = np.flatnonzero(D2.folds == 0)
    D2.X_tr[te0] = np.random.default_rng(9).normal(size=D2.X_tr[te0].shape) * 10
    r2 = run_member(MemberSpec(name, kind, params, early_stop=False), D2)
    np.testing.assert_allclose(r["val_folds"][0], r2["val_folds"][0], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(r["test_folds"][0], r2["test_folds"][0], rtol=1e-6, atol=1e-8)
    assert not np.allclose(r["val_folds"][1], r2["val_folds"][1])


def test_prunedkernel_all_mode_uses_every_finite_column():
    D = _toy()
    m = PrunedKernel("logreg_clean", sel_mode="all", C=0.015).fit(D.X_tr, D.y_tr)
    assert len(m.cols) == D.X_tr.shape[1] - 1 and m.screen_auc is None   # only the all-NaN column dropped


def test_prunedkernel_pca_unwhitened_95pct():
    D = _toy()
    m = PrunedKernel("rbf_svm", sel_mode="all", pca_var=0.95).fit(D.X_tr, D.y_tr)
    assert m.pca is not None and m.pca.whiten is False
    assert m.pca.explained_variance_ratio_.sum() >= 0.95 and m.pca.n_components_ < len(m.cols)
    assert m._z(D.X_val).shape == (len(D.X_val), m.pca.n_components_)


def test_prunedkernel_corr_mode_keeps_decorrelated_columns():
    D = _toy()
    m = PrunedKernel("enet", sel_mode="corr", max_corr=0.85, top_k=999).fit(D.X_tr, D.y_tr)
    assert not (0 in m.cols and 5 in m.cols)                               # near-duplicate pruned
    Z = m.qt.transform(m.imp.transform(np.where(np.isfinite(D.X_tr), D.X_tr, np.nan)[:, m.cols]))
    R = np.corrcoef(Z, rowvar=False)
    np.fill_diagonal(R, 0)
    assert np.abs(R).max() < 0.85 + 1e-6


def test_prunedkernel_topk_default_unchanged():
    D = _toy()
    m = PrunedKernel("enet", top_k=10).fit(D.X_tr, D.y_tr)
    assert m.sel_mode == "topk" and m.pca_var is None and m.pca is None and len(m.cols) == 10


# --------------------------------------------------------------------------------------------
# saved Round 4 artifacts
# --------------------------------------------------------------------------------------------
R4 = REPO / "artifacts" / "iterations" / "round_4.json"
FROZEN = REPO / "artifacts" / "round4" / "selection_frozen.json"
ENS = ("blend_gp_neural_3arch", "blend_gp55_3fam", "blend_gp60_3fam", "blend_gp50_3fam", "blend_gp55_plus_joint5",
       "stack_simplex_fam")


@pytest.mark.integration
@pytest.mark.skipif(not R4.exists(), reason="round 4 not run")
def test_round4_report_structure_and_frozen_selection():
    R = json.loads(R4.read_text())
    pv = R["provenance"]
    assert pv["splits_json_sha256"] == SPLITS_SHA256
    assert pv["fit_audit_total_violations"] == 0 and pv["report_audit"]["violations"] == []
    assert len(pv["joint_domain_shortcut_drop_r4"]) == 79 and pv["host_clean"] == list(HOST_CLEAN)
    assert R["selection_frozen_utc"] < R["test_evaluated_once_utc"]
    fz = json.loads(FROZEN.read_text())
    assert fz["utc"] == R["selection_frozen_utc"] and fz["utc"] < R["test_evaluated_once_utc"]
    assert set(R["regimes"]) == {"lc_only", "phot_all", "des_matched"}
    for reg, rr in R["regimes"].items():
        S = rr["n_weighted_score"]
        assert set(S) == set(ENS)
        for n in ENS:
            m = rr["models"][n]
            assert abs(S[n] - (356 * m["oof_train"]["roc_auc"] + 76 * m["val"]["roc_auc"]) / 432) < 1e-3
        best = max(S, key=lambda n: (S[n], rr["models"][n]["oof_train"]["pr_auc"]))
        assert rr["final_model"] == best == fz["final"][reg]
        assert len(rr["families"]) == 5
        for n in rr["models"]:
            assert "test" in rr["models"][n] and "roc_auc" in rr["models"][n]["test"]
    ns = pv["neural_stage_info"]
    for a in ("gp_resnet21", "gp_patch_tfm", "gp_bigru_attn"):
        assert ns[a]["regime"] == "lc_only" and ns[a]["ctx_cols"] is None
        assert ns[f"{a}_host"]["regime"] == "phot_all" and ns[f"{a}_host"]["fusion"].startswith("ZeroInitResidualHost")
        assert ns[f"{a}_host"]["ctx_cols"] == list(HOST_CLEAN)
        assert ns[f"{a}_desm"]["ctx_cols"] == list(DESM_CTX_CLEAN)
        assert ns[a]["n_seeds"] == 4
