"""Evaluation unit tests (ARCHITECTURE §7.3): metrics, uncertainty, early-epoch truncation, track masks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from decam_snia.config import RNNConfig, TransformerConfig
from decam_snia.data.store import LightCurve
from decam_snia.data.tracks import ambiguous_snia_frame, track_a_frame, track_a_mask, track_b_frame
from decam_snia.evaluation.early_epoch import truncate_lightcurve
from decam_snia.evaluation.metrics import (
    binary_metrics,
    bootstrap_ci,
    brier,
    ece,
    paired_bootstrap_delta_auc,
    purity_at_efficiency,
    tune_threshold_f1,
)
from decam_snia.evaluation.uncertainty import bald_mutual_information, entropy, ood_auroc, predictive_stats
from decam_snia.features.normalization import StandardScalerNP
from decam_snia.features.supernnova_features import SuperNNovaFeaturizer
from decam_snia.features.tabular_features import gobs_features, tabular_features
from decam_snia.models import build_rnn
from decam_snia.models.transformer import MaskedLightCurveTransformer
from decam_snia.training.finetune_transformer import transformer_outputs
from decam_snia.training.train_rnn import RNNPredictor
from test_models import synth_lc


def test_classification_and_calibration_metrics():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.3, 0.6, 0.2, 0.1, 0.05])
    m = binary_metrics(y, p)
    assert m["roc_auc"] == pytest.approx(15 / 16)
    # AP: precision at each positive = 1, 1, 1, 4/5 (the 0.6 negative ranks 4th) → mean
    assert m["pr_auc"] == pytest.approx((1 + 1 + 1 + 0.8) / 4)
    assert m["purity_tau05"] == pytest.approx(3 / 4) and m["efficiency_tau05"] == pytest.approx(3 / 4)
    assert m["f1_tau05"] == pytest.approx(0.75)
    assert purity_at_efficiency(y, p, 0.90) == pytest.approx(0.8)    # need all 4 → threshold 0.3 → 4/5
    assert purity_at_efficiency(y, p, 0.75) == pytest.approx(1.0)
    assert m["purity_at_eff95"] == pytest.approx(0.8)
    assert brier(y, p) == pytest.approx(np.mean((p - y) ** 2))
    # ECE: perfectly calibrated bins → 0 ; fully overconfident → large
    assert ece(np.array([1, 0]), np.array([1.0, 0.0])) == pytest.approx(0.0)
    assert ece(np.array([0, 1]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    yy = np.r_[np.ones(7), np.zeros(3)]
    assert ece(yy, np.full(10, 0.7)) == pytest.approx(0.0)
    tau = tune_threshold_f1(y, p)
    assert binary_metrics(y, p, tau)["f1_tau_star"] >= m["f1_tau05"]
    ci1 = bootstrap_ci(y, p, n_boot=200, seed=1)
    ci2 = bootstrap_ci(y, p, n_boot=200, seed=1)
    assert ci1 == ci2                                                    # deterministic
    lo, hi = ci1["roc_auc"]
    assert lo <= m["roc_auc"] <= hi and 0 <= lo <= hi <= 1
    p2 = np.array([0.85, 0.75, 0.65, 0.25, 0.55, 0.30, 0.20, np.nan])
    d = paired_bootstrap_delta_auc(y, p, p2, n_boot=200, seed=1)
    assert d["n"] == 7 and np.isfinite(d["delta"]) and d["lo"] <= d["delta"] <= d["hi"]


def test_uncertainty_entropy_and_bald_mi():
    rng = np.random.default_rng(0)
    agree = np.repeat(rng.dirichlet([1, 1], size=(1, 20)), 30, axis=0)  # T=30 identical draws
    assert np.allclose(bald_mutual_information(agree), 0.0, atol=1e-10)
    s = rng.dirichlet([1, 1], size=(30, 20))
    mi = bald_mutual_information(s)
    assert np.all(mi >= 0)
    assert np.all(entropy(s.mean(0)) >= entropy(s).mean(0) - 1e-12)   # H(mean) >= mean(H)
    mild = np.clip(0.5 + rng.normal(0, 0.05, (30, 20)), 0, 1)
    wild = rng.choice([0.01, 0.99], size=(30, 20))
    assert bald_mutual_information(wild).mean() > bald_mutual_information(mild).mean()
    st = predictive_stats(wild)
    assert set(st) == {"p_mean", "p_std", "entropy", "mi"} and st["p_std"].mean() > 0.3
    assert entropy(np.array([0.5, 0.5])) == pytest.approx(np.log(2))
    assert ood_auroc(np.array([0.1, 0.2, 0.9, 0.8]), np.array([0, 0, 1, 1])) == 1.0


def test_early_epoch_prefix_truncation_no_future_leakage():
    lc = synth_lc(11, n_nights=30)
    cutoff = 56550.0 + 5.0
    pre = truncate_lightcurve(lc, cutoff)
    assert len(pre) < len(lc) and np.all(pre.mjd <= cutoff)
    assert len(pre) == int((lc.mjd <= cutoff).sum())
    # tamper with every post-cutoff epoch (huge fluxes) → prefix features bit-for-bit identical
    flux2 = lc.flux.copy()
    flux2[lc.mjd > cutoff] *= 1e3
    lc2 = LightCurve(lc.snid, lc.mjd, lc.band, flux2, lc.fluxerr, lc.clean, lc.detect)
    pre2 = truncate_lightcurve(lc2, cutoff)
    np.testing.assert_array_equal(gobs_features(pre), gobs_features(pre2))
    np.testing.assert_array_equal(tabular_features(pre), tabular_features(pre2))
    train = [synth_lc(i, snid=i) for i in range(5)]
    fz = SuperNNovaFeaturizer().fit(train)
    np.testing.assert_array_equal(fz.transform(pre), fz.transform(pre2))
    # but the *full* light curves do differ (the guard is meaningful)
    assert not np.array_equal(gobs_features(lc), gobs_features(lc2))
    # model predictions identical too (RNN + Transformer)
    torch.manual_seed(0)
    rp = RNNPredictor("baseline", fz, build_rnn("baseline", 13, RNNConfig()).eval(), RNNConfig())
    np.testing.assert_array_equal(rp([pre]), rp([pre2]))
    scaler = StandardScalerNP(np.zeros(12), np.ones(12))
    tm = MaskedLightCurveTransformer(**vars(TransformerConfig()) | {"n_layers": 1}).eval()
    o1 = transformer_outputs(tm, [pre], scaler, torch.device("cpu"))
    o2 = transformer_outputs(tm, [pre2], scaler, torch.device("cpu"))
    np.testing.assert_array_equal(o1["z"], o2["z"])
    np.testing.assert_array_equal(o1["p_ia"], o2["p_ia"])


def _toy_catalog() -> pd.DataFrame:
    rows = []
    specs = [  # sntype, label, is_spec_ia, is_spec_non_ia, is_ambiguous
        (1, 2, True, False, False), (4, 2, True, False, False), (29, 0, False, True, False),
        (129, 0, False, True, False), (80, 0, False, True, False), (5, 1, False, False, True),
        (101, 1, False, False, True), (101, 0, False, False, True), (0, 1, False, False, False),
        (0, 0, False, False, False),
    ]
    sid = 1
    for split in ("train", "val", "test"):
        for st, lab, ia, nia, amb in specs:
            rows.append(dict(snid=sid, split=split, sntype=st, label=lab, label_hd_strict=lab if lab != 1 else 0,
                             is_spec_ia=ia, is_spec_non_ia=nia, is_ambiguous_spec=amb, has_valid_lc=True,
                             prob_snn_main=0.9 if lab == 1 else 0.2))
            sid += 1
    return pd.DataFrame(rows)


def test_track_a_and_track_b_mask_purity():
    cat = _toy_catalog()
    for split in ("train", "val", "test"):
        a = track_a_frame(cat, split)
        assert not (a["sntype"] == 0).any() and not a["sntype"].isin([5, 101]).any()
        assert (a["split"] == split).all() and len(a) == 5
        assert set(a.loc[a["y"] == 1, "sntype"]) == {1, 4}
    b = track_b_frame(cat, "train")
    assert not b["is_ambiguous_spec"].any()
    assert (b["split"] == "train").all()
    spec = b["is_spec_ia"] | b["is_spec_non_ia"]
    assert (b.loc[spec, "weight"] == 1.0).all() and (b.loc[~spec, "weight"] < 1.0).all()
    # Track B is evaluated on the identical spectroscopic Test truth – zero pseudo-labels
    test_truth = track_a_frame(cat, "test")
    assert not (test_truth["sntype"] == 0).any()
    assert test_truth["y"].tolist() == test_truth["is_spec_ia"].astype(int).tolist()
    assert ambiguous_snia_frame(cat)["sntype"].eq(101).all()
    assert not (track_a_mask(cat, "test") & cat["is_ambiguous_spec"]).any()
