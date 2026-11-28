"""Model-level unit tests (ARCHITECTURE §7.2): pivoting, RNN variants, Transformer leakage guards, XGBoost."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from decam_snia.config import RNNConfig, TransformerConfig
from decam_snia.data.store import LightCurve
from decam_snia.features.normalization import StandardScalerNP, lc_scale, tokenize
from decam_snia.features.supernnova_features import SuperNNovaFeaturizer, pivot_nightly
from decam_snia.features.tabular_features import TABULAR_NAMES, tabular_features, validate_model_inputs
from decam_snia.data.dataset import FeatureLeakageError
from decam_snia.models import build_rnn
from decam_snia.models.supernnova_bbb import BayesGRULayer, ScaleMixturePrior, SuperNNovaBBBRNN, elbo_loss
from decam_snia.models.supernnova_rnn import LockedDropout, SuperNNovaBaselineRNN, SuperNNovaMCDropoutRNN
from decam_snia.models.transformer import MaskedLightCurveTransformer
from decam_snia.models.xgboost_hybrid import XGBoostClassifierWrapper
from decam_snia.training.pretrain_transformer import collate_tokens, make_item


def synth_lc(seed: int = 0, n_nights: int = 25, snid: int = 1, peak: float = 300.0) -> LightCurve:
    rng = np.random.default_rng(seed)
    mjd, band, flux, err = [], [], [], []
    for k in range(n_nights):
        t0 = 56500.0 + 4.0 * k + rng.uniform(0, 0.5)
        for b in rng.permutation(4)[: rng.integers(2, 5)]:
            t = t0 + rng.uniform(0, 0.05)
            f = peak * math.exp(-0.5 * ((t - 56550.0) / 15.0) ** 2) + rng.normal(0, 5)
            mjd.append(t), band.append(int(b)), flux.append(f), err.append(rng.uniform(3, 8))
    o = np.argsort(mjd)
    return LightCurve(snid, np.array(mjd)[o], np.array(band)[o], np.array(flux, np.float32)[o],
                      np.array(err, np.float32)[o], np.ones(len(o), np.float32), np.zeros(len(o), bool))


def rnn_batch(B=4, L=12, D=13, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, L, D, generator=g)
    lengths = torch.tensor([L, L - 3, 5, 2][:B])
    return x, lengths


# --------------------------------------------------------------------------------------------
def test_supernnova_pivoting_and_normalizations():
    # two g-band epochs within 0.1 d → keep the minimum FLUXCALERR one; r at a new night
    mjd = np.array([100.00, 100.03, 100.05, 101.50, 101.52])
    band = np.array([0, 0, 1, 1, 3])
    flux = np.array([10.0, -4.0, 7.0, -2.5, 3.0], np.float32)
    err = np.array([3.0, 1.0, 2.0, 1.5, 2.0], np.float32)
    p = pivot_nightly(mjd, band, flux, err)
    assert len(p.t) == 2
    assert p.flux[0, 0] == -4.0 and p.err[0, 0] == 1.0          # min-err tie-break
    np.testing.assert_array_equal(p.obs, [[1, 1, 0, 0], [0, 1, 0, 1]])
    np.testing.assert_allclose(p.dt, [0.0, np.mean([101.5, 101.52]) - np.mean([100.0, 100.03, 100.05])])

    train = [synth_lc(i, snid=i) for i in range(6)]
    neg = LightCurve(99, mjd, band, flux, err, np.ones(5, np.float32), np.zeros(5, bool))
    for mode in ("cosmo_quantile", "cosmo", "global"):
        fz = SuperNNovaFeaturizer(normalization=mode).fit(train)
        X = fz.transform(neg)
        assert X.shape == (2, 13) and np.isfinite(X).all()
        np.testing.assert_array_equal(X[:, 9:], p.obs)            # band-observed indicators
        assert (X[0, [2, 3]] == 0).all() and (X[0, [6, 7]] == 0).all()   # zero-fill unobserved bands
    # global scalers are fit on Train only: transforming an extreme test LC never changes them
    fz = SuperNNovaFeaturizer(normalization="global").fit(train)
    before = fz.state_dict()
    extreme = LightCurve(7, mjd, band, flux * 1e4, err, np.ones(5, np.float32), np.zeros(5, bool))
    fz.transform(extreme)
    assert fz.state_dict() == before
    assert fz.flux_scaler.xmin >= -2000.0
    fz2 = SuperNNovaFeaturizer(normalization="global").fit(train + [extreme])
    assert fz2.flux_scaler.mu != fz.flux_scaler.mu                 # params really depend on the fit set
    # cosmo_quantile vs cosmo scale
    assert lc_scale(flux, err, "cosmo") >= lc_scale(flux, err, "cosmo_quantile")
    # phot_plus_hostz → D = 17
    fzh = SuperNNovaFeaturizer(regime="phot_plus_hostz").fit(train)
    assert fzh.transform(neg, np.array([0.3, 0.01, 0.0, 0.2])).shape == (2, 17)


def test_supernnova_rnn_variants_forward_backward():
    x, lengths = rnn_batch()
    y = torch.tensor([0, 1, 1, 0])
    cfg = RNNConfig()
    for variant in ("baseline", "mcdropout", "bbb"):
        torch.manual_seed(0)
        m = build_rnn(variant, 13, cfg)
        m.train()
        logits = m(x, lengths)
        assert logits.shape == (4, 2)
        loss = torch.nn.functional.cross_entropy(logits, y)
        if variant == "bbb":
            loss = loss + m.kl() / (3 * 4)
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad]
        assert all(g is not None for g in grads)
        assert any(float(g.abs().sum()) > 0 for g in grads)

    # LockedDropout: identical mask across L, different across calls
    ld = LockedDropout(0.5).train()
    ones = torch.ones(3, 20, 8)
    o1 = ld(ones)
    assert torch.equal(o1, o1[:, :1, :].expand_as(o1))
    o2 = ld(ones)
    assert not torch.equal(o1, o2)
    ld.eval()
    assert torch.equal(ld(ones), ones)
    ld.mc = True
    assert not torch.equal(ld(ones), ones)

    mc = SuperNNovaMCDropoutRNN(13, 16, 2, 2, p=0.3)
    r = mc.predict_mc(x, lengths, n_samples=10)
    assert r["samples"].shape == (10, 4, 2)
    assert (r["std"] > 0).any() and (r["mi"] >= 0).all()
    assert not mc.training and all(not d.mc for d in mc.modules() if isinstance(d, LockedDropout))
    base = SuperNNovaBaselineRNN(13, 16)
    base.eval()
    # padding invariance for the packed baseline RNN
    x2 = x.clone()
    x2[2, 5:] = 1e3
    torch.testing.assert_close(base(x, lengths), base(x2, lengths))

    # BBB: finite non-zero KL, Blundell prior, one weight draw per forward reused for all steps
    torch.manual_seed(0)
    bbb = SuperNNovaBBBRNN(13, 16)
    bbb(x, lengths)
    kl = bbb.kl()
    assert torch.isfinite(kl) and float(kl) != 0.0
    layers = [m for m in bbb.modules() if isinstance(m, BayesGRULayer)]
    assert all(m.n_weight_samples == 1 for m in layers)       # L = 12 steps, a single sample
    bbb(x, lengths)
    assert all(m.n_weight_samples == 2 for m in layers)
    prior = ScaleMixturePrior(0.75, -1.0, -7.0)
    w = torch.tensor([0.0, 0.1, -0.5])
    s1, s2 = math.exp(-1.0), math.exp(-7.0)
    manual = sum(math.log(0.75 * math.exp(-0.5 * (v / s1) ** 2) / (s1 * math.sqrt(2 * math.pi))
                          + 0.25 * math.exp(-0.5 * (v / s2) ** 2) / (s2 * math.sqrt(2 * math.pi))) for v in w.tolist())
    assert abs(float(prior.log_prob(w)) - manual) < 1e-4
    # deterministic (posterior-mean) mode reproduces outputs; stochastic mode differs between calls
    bbb.eval()
    a, b = bbb(x, lengths), bbb(x, lengths)
    assert not torch.allclose(a, b)
    bbb.set_stochastic(False)
    torch.testing.assert_close(bbb(x, lengths), bbb(x, lengths))
    bbb.set_stochastic(True)
    # exact 1/(M·B) ELBO scaling
    logits = torch.randn(4, 2)
    loss, ce, scaled = elbo_loss(logits, y, torch.tensor(120.0), n_batches=3, batch_size=4, beta=1.0)
    assert abs(float(scaled) - 120.0 / 12) < 1e-6
    assert abs(float(loss) - (float(ce) + 10.0)) < 1e-5
    out = bbb.predict_mc(x, lengths, n_samples=8)
    assert out["samples"].shape == (8, 4, 2) and (out["mi"] >= 0).all()


def test_transformer_unmasked_only_scaling_no_leakage():
    lc = synth_lc(3, n_nights=30)
    n = len(lc)
    peak = int(np.argmax(lc.flux / lc.fluxerr))
    masked = np.zeros(n, bool)
    masked[[peak, peak - 1, 3, 7]] = True
    tok_a = tokenize(lc.mjd, lc.band, lc.flux, lc.fluxerr, lc.clean, ~masked)
    flux_b = lc.flux.copy()
    flux_b[peak] *= 100.0                                         # boost the *masked* peak 100x
    tok_b = tokenize(lc.mjd, lc.band, flux_b, lc.fluxerr, lc.clean, ~masked)
    assert tok_a.s_lc == tok_b.s_lc
    assert tok_a.t_anchor == tok_b.t_anchor
    np.testing.assert_array_equal(tok_a.u[~masked], tok_b.u[~masked])
    np.testing.assert_array_equal(tok_a.gobs, tok_b.gobs)
    np.testing.assert_array_equal(tok_a.dt, tok_b.dt)
    # (Δt, band) stay visible at masked positions
    assert np.all(tok_a.dt[masked] != 0) and np.all(np.isin(tok_a.band[masked], [0, 1, 2, 3]))
    # whereas the full-visibility tokenization *does* change → the guard is meaningful
    full_a = tokenize(lc.mjd, lc.band, lc.flux, lc.fluxerr, scale_mode="cosmo")
    full_b = tokenize(lc.mjd, lc.band, flux_b, lc.fluxerr, scale_mode="cosmo")
    assert full_a.s_lc != full_b.s_lc
    assert not np.array_equal(tokenize(lc.mjd, lc.band, lc.flux, lc.fluxerr).gobs,
                              tokenize(lc.mjd, lc.band, flux_b, lc.fluxerr).gobs)
    # the model input at masked positions is the learned [MASK] vector, independent of the flux
    scaler = StandardScalerNP(np.zeros(12), np.ones(12))
    lc_b = LightCurve(lc.snid, lc.mjd, lc.band, flux_b, lc.fluxerr, lc.clean, lc.detect)
    ba = collate_tokens([make_item(lc, scaler, masked)])
    bb = collate_tokens([make_item(lc_b, scaler, masked)])
    model = MaskedLightCurveTransformer(n_layers=1).eval()
    with torch.no_grad():
        ea, _ = model.embed(ba)
        eb, _ = model.embed(bb)
    torch.testing.assert_close(ea, eb)


def _token_batch(seed=0, B=3):
    scaler = StandardScalerNP(np.zeros(12), np.ones(12))
    items = [make_item(synth_lc(seed + i, n_nights=10 + 5 * i, snid=i), scaler) for i in range(B)]
    return collate_tokens(items)


def test_transformer_encode_latent_and_gradients():
    torch.manual_seed(0)
    model = MaskedLightCurveTransformer(**vars(TransformerConfig()) | {"n_layers": 2}).eval()
    batch = _token_batch()
    z = model.encode_latent(batch)
    assert z.shape == (3, 64) and z.dtype == torch.float32 and torch.isfinite(z).all()
    # padded garbage must not alter z
    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    pad = ~b2["valid"]
    assert pad.any()
    b2["u"][pad] = 1e4
    b2["dt"][pad] = -9e3
    torch.testing.assert_close(model.encode_latent(b2), z, atol=1e-5, rtol=1e-5)
    logits, z2 = model.forward_classify(batch)
    assert logits.shape == (3, 2)
    torch.testing.assert_close(z2, z)
    zm, zs = model.encode_latent_mc(batch, n_samples=5)
    assert zm.shape == zs.shape == (3, 64) and (zs > 0).any()
    assert not model.training
    # gradients flow to every parameter used by the classifier / reconstruction path
    model.train()
    logits, _ = model.forward_classify(batch)
    f_hat, _ = model.reconstruct({**batch, "masked": batch["valid"] & (torch.rand_like(batch["dt"]) < 0.3)})
    (logits.sum() + f_hat.sum()).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None and "band_emb" not in n]
    assert not missing, missing
    # Fourier basis covers 0.5–500 d
    om = model.time_enc.omega
    assert abs(float(2 * math.pi / om[0]) - 0.5) < 1e-4 and abs(float(2 * math.pi / om[-1]) - 500.0) < 1e-2


def test_xgboost_hybrid_and_treeshap(tmp_path):
    rng = np.random.default_rng(0)
    n, d = 300, 76
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 70] + rng.normal(0, 0.5, n) > 0).astype(int)
    X[rng.random((n, d)) < 0.1] = np.nan                      # native missing values
    names = [f"f{i}" for i in range(d)]
    m = XGBoostClassifierWrapper(2, feature_names=names, seed=0)
    m.fit(X[:200], y[:200], X[200:250], y[200:250])
    m.fit_calibration(X[200:250], y[200:250])
    for cal in (None, "platt", "isotonic"):
        p = m.predict_proba(X[250:], cal)
        assert p.shape == (50,) and np.all((p >= 0) & (p <= 1))
    shap = m.shap_values(X[250:])
    assert shap.shape == (50, d + 1)
    np.testing.assert_allclose(shap.sum(1), m.predict_margin(X[250:]), rtol=1e-4, atol=1e-4)
    imp = np.abs(shap[:, :-1]).mean(0)
    assert imp.argmax() in (0, 70)
    # 3-class head with sample weights
    y3 = np.clip(y + (X[:, 1] > 1).astype(int), 0, 2)
    m3 = XGBoostClassifierWrapper(3, feature_names=names, seed=0)
    m3.fit(X[:200], y3[:200], X[200:250], y3[200:250], sample_weight=rng.uniform(0.1, 1, 200))
    p3 = m3.predict_proba(X[250:])
    assert p3.shape == (50, 3) and np.allclose(p3.sum(1), 1, atol=1e-5)
    assert np.allclose(m3.predict_ia(X[250:]), p3[:, 1:].sum(1))
    # 3-class OVR fallback persistence round-trip
    m_ovr = XGBoostClassifierWrapper(3, feature_names=names, seed=0, device="cpu")
    m_ovr._fit_ovr(X[:200], y3[:200], X[200:250], y3[200:250], sample_weight=None, n_estimators=20)
    ovr_path = tmp_path / "xgb_ovr"
    m_ovr.save(ovr_path)
    m_ovr_loaded = XGBoostClassifierWrapper.load(ovr_path)
    assert np.allclose(m_ovr_loaded.predict_proba(X[250:]), m_ovr.predict_proba(X[250:]), atol=1e-6)
    assert np.allclose(m_ovr_loaded.predict_ia(X[250:]), m_ovr.predict_ia(X[250:]), atol=1e-6)
    # feature-name leakage guard
    validate_model_inputs(TABULAR_NAMES, "phot_only")
    with pytest.raises(FeatureLeakageError):
        validate_model_inputs(list(TABULAR_NAMES) + ["field_tier"], "phot_only")
    with pytest.raises(FeatureLeakageError):
        validate_model_inputs(["hostgal_specz"], "phot_only")
    validate_model_inputs(["z00", "hostgal_specz", "mwebv"], "phot_plus_hostz")
    with pytest.raises(FeatureLeakageError):
        validate_model_inputs(["z00", "ra"], "phot_plus_hostz")
    f = tabular_features(synth_lc(5))
    assert f.shape == (len(TABULAR_NAMES),) == (28,)
    assert np.isfinite(f[:12]).all()
