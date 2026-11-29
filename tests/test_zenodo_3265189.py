"""Zenodo 3265189 sim-only pipeline: SNTYPE semantics, unique ids, strict 5-fold isolation, on-GPU
featurization parity with the project featurizers, and committed summary / prediction consistency.

Tests that need the large gitignored caches (``data/processed/zenodo_3265189``, ``artifacts/zenodo_3265189``)
skip on a fresh clone; the committed docs files are always checked."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from decam_snia.data.zenodo_3265189 import (
    SNTYPE_MAP,
    LCArrays,
    hostz_block,
    make_uid,
    map_sntype,
    snn_steps,
    tf_tokens,
)
from decam_snia.features.normalization import crop_indices, tokenize
from decam_snia.features.supernnova_features import SuperNNovaFeaturizer
from decam_snia.features.zenodo_gpu import (
    GP_SUMMARY_NAMES,
    TAB_FEATURE_NAMES,
    ChunkedLoader,
    fit_platt,
    gp_summary_features,
    gpu_tokenize,
    grid_augment_fast,
    random_token_mask,
)

ROOT = Path(__file__).resolve().parents[1]
ZD = ROOT / "data" / "processed" / "zenodo_3265189"
ZA = ROOT / "artifacts" / "zenodo_3265189"
SUMMARY = ROOT / "docs" / "zenodo_3265189_summary.json"
PREDS = ROOT / "docs" / "zenodo_3265189_real_des_spec_preds.parquet"
MD = ROOT / "docs" / "ZENODO_3265189_BENCHMARK.md"
SPLITS_SHA = "6f3149bd58d33a2c9bccf79e0e903a9c3f60695f2d8c9e753d12580b2da1f9d7"


# ------------------------------------------------------------------------------------ unit tests
def test_sntype_mapping_101_is_normal_ia():
    known, y, c3, sub = map_sntype([101, 120, 121, 122, 123, 132, 133, 5, 0])
    assert known.tolist() == [True] * 7 + [False, False]
    assert y[:7].tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert c3[:7].tolist() == [0, 1, 1, 1, 1, 2, 2]
    assert sub[0] == "Ia" and sub[5] == "Ib" and sub[6] == "Ic"
    assert SNTYPE_MAP[101][0] == 1, "101 must be a normal SN Ia in Zenodo 3265189 (not the real-data SNIa? code)"


def test_uid_globally_unique_across_kinds_and_shards():
    rows = np.arange(30_000)
    u = np.concatenate([make_uid(kind, s, rows) for kind in ("Ia", "NONIa") for s in (1, 2, 42)])
    assert len(np.unique(u)) == len(u)
    assert make_uid("Ia", 7, [5])[0] == 7_000_005 and make_uid("NONIa", 7, [5])[0] == 107_000_005
    with pytest.raises(ValueError):
        make_uid("Ia", 1, [1_000_000])


def test_hostz_block_matches_host_context_semantics():
    H = hostz_block([0.3, -9.0, np.nan], [5e-4, -9.0, np.nan], [0.02, 0.01, np.nan])
    np.testing.assert_allclose(H[0], [0.3, 5e-4, 0.0, 0.2], rtol=1e-6)
    np.testing.assert_allclose(H[1], [-1.0, -1.0, 1.0, 0.1], rtol=1e-6)
    np.testing.assert_allclose(H[2], [-1.0, -1.0, 1.0, -1.0], rtol=1e-6)


def _toy_lcs(n=24, seed=0):
    rng = np.random.default_rng(seed)
    lcs = []
    for i in range(n):
        m = int(rng.integers(6, 120))
        mjd = np.sort(57000 + rng.uniform(0, 200, m))
        band = rng.integers(0, 4, m)
        t0 = 57000 + rng.uniform(40, 120)
        amp = rng.uniform(20, 2000)
        flux = amp * np.exp(-0.5 * ((mjd - t0) / rng.uniform(8, 30)) ** 2) + rng.normal(0, 5, m)
        err = rng.uniform(2, 10, m)
        lcs.append(LCArrays(mjd, band, flux.astype(np.float32), err.astype(np.float32), flux / err > 5))
    return lcs


def test_gpu_tokenize_matches_cpu_tokenize_full_and_masked():
    lcs = _toy_lcs()
    toks = [tf_tokens(lc) for lc in lcs]
    T = torch.tensor(np.stack([t[0] for t in toks]))
    DT = torch.tensor(np.stack([t[1] for t in toks]))
    BA = torch.tensor(np.stack([t[2] for t in toks]).astype(np.int64))
    LN = torch.tensor([t[3] for t in toks])
    S0 = torch.tensor([t[4] for t in toks])
    mask = random_token_mask(LN, T.shape[1], 0.3, torch.Generator().manual_seed(0))
    for masked in (None, mask):
        out = gpu_tokenize(T, DT, BA, LN, S0, masked)
        for i, lc in enumerate(lcs):
            keep = crop_indices(lc.mjd, lc.flux, lc.fluxerr, 80)
            n = len(keep)
            um = None if masked is None else ~masked[i, :n].numpy()
            tk = tokenize(lc.mjd[keep], lc.band[keep], lc.flux[keep], lc.fluxerr[keep], lc.clean[keep], um)
            np.testing.assert_allclose(out["u"][i, :n].numpy(), tk.u, atol=1e-4)
            np.testing.assert_allclose(out["dt"][i, :n].numpy(), tk.dt, atol=1e-3)
            np.testing.assert_allclose(out["gobs_raw"][i].numpy(), tk.gobs, atol=1e-4)
    # masked tokens: never more than n-2 and at least 1
    k = mask.sum(1)
    assert (k >= 1).all() and (k <= LN - 2).all()


def test_snn_steps_match_supernnova_featurizer():
    lcs = _toy_lcs(12, seed=3)

    class _LC:  # SuperNNovaFeaturizer reads .mjd/.band/.flux/.fluxerr
        def __init__(self, a):
            self.mjd, self.band, self.flux, self.fluxerr = a.mjd, a.band, a.flux, a.fluxerr

    fz = SuperNNovaFeaturizer("cosmo_quantile", max_steps=64).fit([_LC(lc) for lc in lcs])
    for lc in lcs:
        X, S = snn_steps(lc)
        ref = fz.transform(_LC(lc))
        Xc = X[:S].copy()
        Xc[:, 8] = fz.dt_scaler.transform(Xc[:, 8])
        np.testing.assert_allclose(Xc, ref, atol=1e-5)
        assert not X[S:].any()


def test_gp_summary_and_augment_shapes():
    G = np.zeros((5, 10, 65), np.float32)
    G[:, 4:8] = 2.0
    ph = np.arange(-34, 95, 2.0)
    for b in range(4):
        G[:, b] = np.exp(-0.5 * ((ph - 2 * b) / 15) ** 2)
    X = gp_summary_features(G)
    assert X.shape == (5, len(GP_SUMMARY_NAMES)) and len(TAB_FEATURE_NAMES) == 28 + len(GP_SUMMARY_NAMES)
    assert np.allclose(X[:, :4], 1.0, atol=1e-3)
    x = grid_augment_fast(torch.from_numpy(G), torch.Generator().manual_seed(0))
    assert x.shape == (5, 10, 61) and torch.isfinite(x).all()


def test_chunked_loader_covers_every_index_once():
    idx = np.arange(10_007)
    arr = {"a": np.arange(20_000) * 2}
    seen = np.concatenate([b["_idx"] for b in ChunkedLoader(arr, idx, 256, chunk=1000, seed=1)])
    assert np.array_equal(np.sort(seen), idx)
    b = next(iter(ChunkedLoader(arr, idx, 64, chunk=1000, seed=2)))
    assert np.array_equal(b["a"], b["_idx"] * 2)


def test_platt_recovers_scale():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-(0.5 * z + 0.3)))).astype(int)
    a, b = fit_platt(z, y)
    assert abs(a - 0.5) < 0.05 and abs(b - 0.3) < 0.08


# ------------------------------------------------------------------- integration (large caches)
@pytest.fixture(scope="module")
def zcat():
    p = ZD / "catalog.parquet"
    if not p.exists():
        pytest.skip("Zenodo 3265189 processed cache not built (run scripts/build_zenodo_3265189.py)")
    return pd.read_parquet(p, columns=["uid", "raw_snid", "shard_kind", "shard_num", "row_idx", "sntype", "y",
                                       "class3", "cv_fold", "es_holdout"])


@pytest.mark.integration
def test_catalog_uid_unique_and_semantics(zcat):
    assert zcat["uid"].is_unique
    assert len(zcat) > 1_900_000
    assert set(zcat["sntype"].unique()) <= set(SNTYPE_MAP)
    assert (zcat.loc[zcat["sntype"] == 101, "y"] == 1).all() and (zcat.loc[zcat["sntype"] != 101, "y"] == 0).all()
    # raw SNIDs collide across Ia / NONIa shards — the uid must disambiguate them
    flag = np.where(zcat["shard_kind"] == "Ia", 0, 1)
    rebuilt = flag * 100_000_000 + zcat["shard_num"].to_numpy(np.int64) * 1_000_000 + zcat["row_idx"].to_numpy(np.int64)
    assert np.array_equal(rebuilt, zcat["uid"].to_numpy())


@pytest.mark.integration
def test_strict_five_fold_non_overlap(zcat):
    f = zcat["cv_fold"].to_numpy()
    es = zcat["es_holdout"].to_numpy(bool)
    assert set(np.unique(f)) == {0, 1, 2, 3, 4}
    sizes = np.bincount(f)
    assert sizes.max() - sizes.min() <= 5
    for k in range(5):
        fit = (f != k) & ~es
        esk = (f != k) & es
        te = f == k
        assert not (fit & te).any() and not (esk & te).any() and not (fit & esk).any()
        assert 0.04 < esk.sum() / (f != k).sum() < 0.06
    # stratification on SNTYPE: per-fold class fractions within 0.2% of the global fraction
    for s in zcat["sntype"].unique():
        g = (zcat["sntype"] == s).mean()
        for k in range(5):
            assert abs((zcat.loc[f == k, "sntype"] == s).mean() - g) < 0.002


@pytest.mark.integration
def test_oof_predictions_respect_folds(zcat):
    d = ZA / "preds" / "z32_gp_patch_tfm_phot"
    if not (d / "fold0.npz").exists():
        pytest.skip("Zenodo fold predictions not available")
    f = zcat["cv_fold"].to_numpy()
    seen = np.zeros(len(zcat), int)
    for k in range(5):
        z = np.load(d / f"fold{k}.npz")
        assert (f[z["te_idx"]] == k).all() and (f[z["es_idx"]] != k).all()
        seen[z["te_idx"]] += 1
    assert (seen == 1).all()


# ------------------------------------------------------------------- committed docs (always)
def test_committed_summary_and_predictions_consistent():
    if not SUMMARY.exists() or not PREDS.exists():
        pytest.skip("committed Zenodo summary not generated yet")
    from sklearn.metrics import roc_auc_score
    S = json.loads(SUMMARY.read_text())
    P = pd.read_parquet(PREDS)
    assert len(P) == S["dataset"]["n_track_a"] == 508
    assert P["snid"].is_unique
    assert int(P["y"].sum()) == 354
    sn = P["spec_subtype_group"].isin(["SNIa", "SNIa-pec", "CC_II", "CC_Ibc"])
    assert int(sn.sum()) == S["dataset"]["n_sn_only"] == 436
    assert int((P["split"] == "test").sum()) == S["dataset"]["n_test"] == 76
    assert S["dataset"]["n_sims"] > 1_900_000
    for key, m in S["models"].items():
        assert key.startswith("z32_") and key in P.columns
        p = P[key].to_numpy(float)
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        assert abs(roc_auc_score(P["y"], p) - m["real"]["all_spec"]["roc_auc"]) < 1e-4
        t = (P["split"] == "test").to_numpy()
        assert abs(roc_auc_score(P.loc[t, "y"], p[t]) - m["real"]["test"]["roc_auc"]) < 1e-4
        assert abs(roc_auc_score(P.loc[sn, "y"], p[sn.to_numpy()]) - m["real"]["sn_only_ia_vs_cc"]["roc_auc"]) < 1e-4
        assert 0.5 < m["oof"]["roc_auc"] <= 1.0 and m["oof"]["n"] == S["dataset"]["n_sims"]
    for k in ("M1_sim", "M2_sim", "M3_sim", "M1_sim_hostz", "M4_sim", "M5_sim", "M6_sim", "M7_sim", "M8_sim",
              "M10_sim", "M11_sim"):
        assert any(m["short"] == k for m in S["models"].values()), f"missing {k}"
    assert MD.exists() and "Zenodo 3265189" in MD.read_text()


def test_real_des_inputs_untouched():
    import hashlib
    sp = ROOT / "data" / "processed" / "splits.json"
    if not sp.exists():
        pytest.skip("real DES splits not present")
    assert hashlib.sha256(sp.read_bytes()).hexdigest() == SPLITS_SHA
