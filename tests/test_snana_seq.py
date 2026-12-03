"""Variable-length token pipeline for the DECam-v1 sequence model: cropping, augmentation determinism, collate /
bucketing, no truth leakage into inputs, model padding invariance, SNN random-length truncation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from decam_snia.data.dataset import validate_feature_columns
from decam_snia.training.snana_seq import (
    GLOBAL_CHANNELS,
    INPUT_CHANNELS,
    BucketBatchSampler,
    SeqConfig,
    SeqDataset,
    TokenSource,
    balanced_weights,
    collate,
    make_example,
    ssl_mask,
)

ROOT = Path(__file__).resolve().parents[1]


def _lc(n=300, seed=0, t0=57000.0):
    rng = np.random.default_rng(seed)
    t = np.sort(t0 + rng.uniform(0, 600, n))
    band = rng.integers(0, 4, n)
    f = (200 * np.exp(-0.5 * ((t - t0 - 300) / 20) ** 2) + rng.normal(0, 5, n)).astype(np.float32)
    e = np.full(n, 5.0, np.float32)
    return t, band, f, e, f > 25


def _source(k=40, seed=0):
    lcs = [_lc(int(np.random.default_rng(seed + i).integers(5, 400)), seed + i) for i in range(k)]
    off = np.concatenate([[0], np.cumsum([len(l[0]) for l in lcs])]).astype(np.int64)
    cat = lambda j: np.concatenate([l[j] for l in lcs])  # noqa: E731
    return TokenSource(off, cat(0), cat(1).astype(np.int8), cat(2), cat(3), cat(4))


def test_input_channels_are_lc_only():
    validate_feature_columns([c for c in INPUT_CHANNELS + GLOBAL_CHANNELS if c != "band"], "lc_only")


def test_eval_crop_deterministic_and_contains_peak():
    cfg = SeqConfig(max_len=64)
    t, b, f, e, d = _lc()
    a1 = make_example(t, b, f, e, d, cfg, False, None)
    a2 = make_example(t, b, f, e, d, cfg, False, None)
    assert all(np.array_equal(x, y) for x, y in zip(a1[:4], a2[:4])) and a1[4] == 64
    k = int(np.argmax(f / e))
    a = int(np.clip(k - 32, 0, len(t) - 64))
    assert a <= k < a + 64 and np.allclose(a1[0], (t[a:a + 64] - t[a]).astype(np.float32))


def test_no_absolute_time_or_scale_leak():
    """Shifting every MJD leaves the inputs unchanged (no peak / absolute time); scaling the flux leaves the per-epoch
    features unchanged (only the global log-scale entries move)."""
    cfg = SeqConfig(max_len=512)
    t, b, f, e, d = _lc(120)
    x = make_example(t, b, f, e, d, cfg, False, None)
    y = make_example(t + 1234.5, b, f, e, d, cfg, False, None)
    z = make_example(t, b, 7.0 * f, 7.0 * e, d, cfg, False, None)
    assert np.array_equal(x[0], y[0]) and np.array_equal(x[2], y[2]) and np.array_equal(x[3], y[3])
    assert np.allclose(x[2], z[2], atol=1e-5) and np.allclose(x[3][2:], z[3][2:])


def test_train_augmentation_seeded_and_never_empty():
    cfg = SeqConfig(max_len=128, seed=3)
    t, b, f, e, d = _lc(300)
    r = lambda s: make_example(t, b, f, e, d, cfg, True, np.random.default_rng(s))  # noqa: E731
    a, a2, c = r(1), r(1), r(2)
    assert all(np.array_equal(x, y) for x, y in zip(a[:4], a2[:4]))
    assert not np.array_equal(a[2], c[2]) or not np.array_equal(a[0], c[0])
    assert a[4] <= 128
    tiny = _lc(5)
    for s in range(50):
        assert make_example(*tiny, SeqConfig(p_drop=0.9, p_window=1.0, jitter_days=1e4), True,
                            np.random.default_rng(s))[4] >= 4


def test_dataset_epoch_determinism_and_collate():
    src = _source()
    ds = SeqDataset(src, SeqConfig(max_len=96, seed=1), True, y=np.arange(len(src)) % 2)
    i0 = ds[5]
    assert np.array_equal(i0["u"], ds[5]["u"])
    ds.epoch = 1
    assert ds[5]["n"] != i0["n"] or not np.array_equal(ds[5]["u"], i0["u"])
    b = collate([ds[i] for i in range(8)])
    L = b["u"].shape[1]
    assert b["u"].shape == (8, L, 4) and b["valid"].sum(1).tolist() == [ds[i]["n"] for i in range(8)]
    assert (b["band"][~b["valid"]] == 4).all() and (b["u"][~b["valid"]] == 0).all()
    assert set(b) == {"dt", "band", "u", "valid", "g", "y", "cls", "aux", "w", "idx"}


def test_bucket_sampler_deterministic_and_balanced():
    lens = np.random.default_rng(0).integers(5, 400, 5000)
    y = (np.arange(5000) < 1000).astype(int)
    s = BucketBatchSampler(lens, 64, weights=balanced_weights(y), epoch_size=4000, seed=7)
    b1 = list(s)
    assert b1 == list(s) and sum(len(b) for b in b1) == 4000
    s.set_epoch(1)
    assert list(s) != b1
    frac = y[np.concatenate(b1)].mean()
    assert 0.45 < frac < 0.55
    spread = np.median([np.ptp(np.minimum(lens[b], 256)) for b in b1])
    assert spread < 30                                           # length bucketing works
    u = BucketBatchSampler(lens, 100, shuffle=False)
    assert sorted(np.concatenate(list(u)).tolist()) == list(range(5000))


def test_balanced_weights_sqrt_shares():
    y = np.array([1] * 100 + [0] * 900)
    cls = np.array([0] * 100 + [1] * 800 + [7] * 100)
    w = balanced_weights(y, cls)
    assert np.isclose(w[y == 1].sum(), 0.5) and np.isclose(w[cls == 1].sum() / w[cls == 7].sum(), np.sqrt(8))


def test_ssl_mask_properties():
    valid = torch.zeros(6, 10, dtype=torch.bool)
    for i, n in enumerate([1, 2, 3, 5, 8, 10]):
        valid[i, :n] = True
    m = ssl_mask(valid, 0.3, torch.Generator().manual_seed(0))
    assert not (m & ~valid).any()
    for i, n in enumerate([1, 2, 3, 5, 8, 10]):
        if n > 1:
            assert 1 <= int(m[i].sum()) < n


def test_model_padding_invariance_and_heads():
    from decam_snia.models.seq_transformer_v1 import SeqTransformerV1
    torch.manual_seed(0)
    model = SeqTransformerV1(n_layers=2, d_model=32, dim_ff=64).eval()
    src = _source(6)
    ds = SeqDataset(src, SeqConfig(max_len=64), False)
    b = collate([ds[i] for i in range(4)])
    b2 = collate([ds[i] for i in range(4)] + [ds[5]])     # longer batch -> more padding for the first rows
    with torch.no_grad():
        o, o2 = model(b), model(b2)
    assert o["bin"].shape == (4,) and o["cls"].shape == (4, 10) and o["aux"].shape == (4, 8)
    assert torch.allclose(o["bin"], o2["bin"][:4], atol=1e-4)
    m = ssl_mask(b["valid"], 0.3, torch.Generator().manual_seed(1))
    assert model.reconstruct(b, m).shape == b["valid"].shape


def test_snn_randlen():
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_snana_snn import randlen
    L = np.array([1, 3, 4, 10, 64] * 200, np.uint8)
    r = randlen(L, np.random.default_rng(0))
    assert (r <= L).all() and (r[L <= 3] == L[L <= 3]).all() and (r[L > 3] >= 3).all()
    assert r[L == 64].min() < 10 and r[L == 64].max() > 55


def test_real_aug_is_train_only_sim_only_and_never_empties():
    import numpy as np
    from decam_snia.training.snana_seq import REAL_AUG, SeqConfig, make_example
    rng = np.random.default_rng(0)
    t = np.sort(57000 + rng.uniform(0, 300, 120))
    band = rng.integers(0, 4, 120)
    f = (200 * np.exp(-0.5 * ((t - 57100) / 15) ** 2) + rng.normal(0, 5, 120)).astype(np.float32)
    e = np.full(120, 5, np.float32)
    det = f > 25
    on = SeqConfig(**({k: 1.0 for k in REAL_AUG} | dict(p_window=0.0, p_drop=0.0, aug_photflag=False,
                                                         aug_outliers=False, aug_fluxerr=False)))
    ref = make_example(t, band, f, e, det, on, False, None)                      # eval: untouched
    assert ref[4] == 120
    n_aug = [make_example(t, band, f, e, det, on, True, np.random.default_rng(s))[4] for s in range(30)]
    assert max(n_aug) < 120 and min(n_aug) >= on.min_epochs
    real = make_example(t, band, f, e, det, on, True, np.random.default_rng(1), is_sim=False)
    assert real[4] == 120 and np.allclose(real[2], ref[2])                        # real light curves are not altered
    off = make_example(t, band, f, e, det, SeqConfig(p_window=0.0, p_drop=0.0, aug_photflag=False, aug_outliers=False,
                                                     aug_fluxerr=False), True, np.random.default_rng(1))
    assert off[4] == 120 and np.allclose(off[2], ref[2])                          # defaults keep the old behaviour


def test_bright_mask_removes_bright_epochs_only():
    import numpy as np
    from decam_snia.training.snana_seq import SeqConfig, make_example
    off = dict(p_window=0.0, p_drop=0.0, aug_photflag=False, aug_outliers=False, aug_fluxerr=False)
    t = 57000 + np.arange(200.0)
    band = np.arange(200) % 4
    e = np.full(200, 5, np.float32)
    faint = np.full(200, 100, np.float32)                 # mag 22.5: never masked
    bright = np.full(200, 1e5, np.float32)                # mag 15: ~68 % masked
    cfg = SeqConfig(bright_mask=True, **off)
    assert make_example(t, band, faint, e, faint > 0, cfg, True, np.random.default_rng(0))[4] == 200
    n = make_example(t, band, bright, e, bright > 0, cfg, True, np.random.default_rng(0))[4]
    assert 40 <= n <= 90
    assert make_example(t, band, bright, e, bright > 0, cfg, False, None)[4] == 200
