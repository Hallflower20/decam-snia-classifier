"""Variable-length token pipeline for the DECam-v1 sequence model (full light curves from the CSR token store).

Per light curve (all numpy, runs in DataLoader workers):

1. **Epochs** – clean epochs only (``PHOTFLAG & 1016 == 0``; the real evaluation sets contain clean epochs only).
2. **Train-time augmentation** (seeded, never applied to stored arrays):
   * §4.7 photometric realism with the committed real-data rates
     (:class:`decam_snia.data.snana_sim.AugmentConfig`: PHOTFLAG reject-bit injection -> epoch removed, negative
     outliers, FLUXCALERR rescale);
   * **window jitter** – with probability ``p_window`` cut a random 0–``jitter_days`` stretch from the start and the
     end of the light curve (varies the observing window / season coverage);
   * **epoch dropout** – each epoch dropped with probability ``p_drop`` (varies bands-per-night / cadence, two of the
     strongest sim-vs-real domain-classifier features).
3. **Length policy** – no 80-token crop. If more than ``max_len`` epochs remain: train = random contiguous window of
   ``max_len`` epochs; eval = the contiguous ``max_len`` window centred on the highest-S/N epoch (deterministic).
4. **Features** – ``dt`` = days since the first *visible* epoch (no peak / truth time anywhere);
   ``u = [clip(f/s), e/s, asinh(f / 0.05 s), sign(f) log1p(|f|/e)]`` with the per-LC robust scale
   ``s = max(q99(|f| ∪ e), 1e-3)`` over visible epochs; global observables ``g`` (8) = log10 s, log10 median e,
   band fractions (4), log1p n, log1p span. Optional detect flag (``use_detect``, default OFF: detection bits are a
   pipeline artefact and ``n_detect`` is a top domain-classifier feature).

Inputs never contain catalog columns (labels, ``sim_*``, redshift, host); :data:`INPUT_CHANNELS` is checked against
:func:`decam_snia.data.dataset.validate_feature_columns` in ``lc_only``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from decam_snia.data.snana_sim import AugmentConfig, augment_tokens, pack_bandmask, unpack_bandmask

INPUT_CHANNELS = ("dt_days", "band", "flux_over_scale", "fluxerr_over_scale", "asinh_flux", "signed_log_snr")
GLOBAL_CHANNELS = ("log10_scale", "log10_median_fluxerr", "frac_g", "frac_r", "frac_i", "frac_z", "log1p_n",
                   "log1p_span")
N_FEAT, N_GLOBAL = 4, 8
PAD_BAND = 4
FLUX_CLIP = 50.0


# Rates for the augmentations above, set from unlabeled real-vs-sim comparisons (scripts/check_cadence_transplant.py and the off-season pull statistics): real DES
# light curves have ~12 % fewer nights than simulated ones over the same span, heavier off-season pull tails, and
# bright / season-edge objects whose rise or peak is missing.
REAL_AUG = dict(p_night_drop=0.4, p_drop=0.05, p_extra_scatter=0.25, p_band_offset=0.2, p_late_start=0.08, p_peak_gap=0.04)


# Real DES epochs are rejected (PHOTFLAG mask 1016, mostly bit 512) at a rate that rises steeply with brightness, so
# bright low-z SNe lose their peak; the sims never set the bit. (upper magnitude edge, rejection probability), measured
# on real Train+Val epochs (docs/real_ia_low_prob_diagnosis.json); fainter epochs are left to the flat-rate PHOTFLAG
# augmentation.
BRIGHT_MASK = ((18.0, 0.68), (19.0, 0.44), (20.0, 0.28), (21.0, 0.10))


@dataclass
class SeqConfig:
    max_len: int = 256
    min_epochs: int = 4
    use_detect: bool = False
    # augmentation (train only)
    augment: bool = True
    aug_photflag: bool = True
    aug_outliers: bool = True
    aug_fluxerr: bool = True
    p_window: float = 0.5
    jitter_days: float = 60.0
    p_drop: float = 0.1
    # real-DES cadence transplant (needs a RealCadenceLibrary on the dataset; 0 = off)
    p_transplant: float = 0.0
    transplant_dpeak: float = 20.0
    transplant_noise: bool = True
    transplant_tol_days: float = 3.0
    transplant_band_drop: float = 0.08
    # real-data-motivated augmentations for simulated light curves (all off by default; see REAL_AUG)
    p_night_drop: float = 0.0        # P(apply): drop whole nights at a rate ~ U(0, night_drop_max)
    night_drop_max: float = 0.25
    p_extra_scatter: float = 0.0     # P(apply): extra flux scatter, errors unchanged (chi2 ~ U(1, extra_scatter_max))
    extra_scatter_max: float = 4.0
    p_band_offset: float = 0.0       # P(apply): constant per-band flux offset ~ N(0, (band_offset_sig * median err)^2)
    band_offset_sig: float = 0.5
    p_late_start: float = 0.0        # P(apply): light curve starts at peak + U(-5, 25) d (rise not observed)
    p_peak_gap: float = 0.0          # P(apply): gap [peak - U(5, 30), peak + U(5, 40)] d (peak not observed)
    bright_mask: bool = False        # brightness-dependent epoch rejection (real PHOTFLAG bit 512; BRIGHT_MASK)
    seed: int = 0

    def to_json(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------------- sources
class TokenSource:
    """CSR light curves held in RAM: ``off [N+1]``, per-epoch ``t (f64 MJD), band (i8), flux, err (f32), det (bool)``.
    Only clean epochs are kept."""

    def __init__(self, off, t, band, flux, err, det):
        self.off, self.t, self.band, self.flux, self.err, self.det = off, t, band, flux, err, det

    def __len__(self):
        return len(self.off) - 1

    def lengths(self) -> np.ndarray:
        return np.diff(self.off)

    def get(self, i: int):
        a, b = int(self.off[i]), int(self.off[i + 1])
        return self.t[a:b], self.band[a:b], self.flux[a:b], self.err[a:b], self.det[a:b]

    @classmethod
    def from_processed(cls, d, rows=None) -> "TokenSource":
        """From a ``build_snana_sims.py`` directory (or its ``real_des/``); ``rows`` = subset (catalog order)."""
        d = Path(d)
        off = np.load(d / "tok_offsets.npy")
        mjd0 = np.load(d / "tok_mjd0.npy")
        dt = np.load(d / "tok_dt.npy", mmap_mode="r")
        fl = np.load(d / "tok_flux.npy", mmap_mode="r")
        er = np.load(d / "tok_fluxerr.npy", mmap_mode="r")
        bm = np.load(d / "tok_bandmask.npy", mmap_mode="r")
        rows = np.arange(len(off) - 1) if rows is None else np.asarray(rows, np.int64)
        if len(rows) == len(off) - 1 and np.array_equal(rows, np.arange(len(rows))):
            ep_sel = slice(None)
            lens = np.diff(off)
            owner_t0 = np.repeat(mjd0, lens)
            dt_, fl_, er_, bm_ = np.asarray(dt), np.asarray(fl), np.asarray(er), np.asarray(bm)
        else:
            lens = np.diff(off)[rows]
            ep_sel = np.concatenate([np.arange(off[r], off[r + 1]) for r in rows]) if len(rows) else np.zeros(0, int)
            owner_t0 = np.repeat(mjd0[rows], lens)
            dt_, fl_, er_, bm_ = dt[ep_sel], fl[ep_sel], er[ep_sel], bm[ep_sel]
        band, clean, det = unpack_bandmask(bm_)
        t = owner_t0 + np.asarray(dt_, np.float64)
        owner = np.repeat(np.arange(len(lens)), lens)
        keep = clean
        new_lens = np.bincount(owner[keep], minlength=len(lens))
        new_off = np.concatenate([[0], np.cumsum(new_lens)]).astype(np.int64)
        return cls(new_off, t[keep], band[keep].astype(np.int8), np.asarray(fl_, np.float32)[keep],
                   np.asarray(er_, np.float32)[keep], det[keep])

    @classmethod
    def from_lightcurves_parquet(cls, path, exclude_snids=()) -> tuple["TokenSource", np.ndarray]:
        """Real unlabeled light curves (clean epochs) from ``data/processed/lightcurves.parquet`` minus
        ``exclude_snids`` (Val / Locked-Test CIDs). Returns ``(source, snids)``."""
        import pandas as pd
        lc = pd.read_parquet(path, columns=["snid", "mjd", "band_id", "fluxcal", "fluxcalerr", "is_detect"])
        lc = lc[~lc["snid"].isin(set(int(s) for s in exclude_snids))]
        lc = lc.sort_values(["snid", "mjd"], kind="mergesort")
        sn = lc["snid"].to_numpy()
        starts = np.flatnonzero(np.r_[True, sn[1:] != sn[:-1]]) if len(sn) else np.zeros(0, int)
        off = np.r_[starts, len(sn)].astype(np.int64)
        return cls(off, lc["mjd"].to_numpy(np.float64), lc["band_id"].to_numpy(np.int8),
                   lc["fluxcal"].to_numpy(np.float32), lc["fluxcalerr"].to_numpy(np.float32),
                   lc["is_detect"].to_numpy(bool)), sn[starts]


# --------------------------------------------------------------------------------------------- per-LC transform
def robust_scale(f, e) -> float:
    if len(f) == 0:
        return 1.0
    return float(max(np.quantile(np.concatenate([np.abs(f), e]), 0.99), 1e-3))


def make_example(t, band, flux, err, det, cfg: SeqConfig, train: bool, rng: np.random.Generator | None,
                 cadence=None, field_id: int = -1, peak: float = float("nan"), is_sim: bool = True):
    """One light curve -> ``(dt [n], band [n], u [n, F], g [G], n)``; deterministic when ``train`` is False.
    ``cadence`` (RealCadenceLibrary) + ``field_id``/``peak`` enable the real-DES cadence transplant."""
    t = np.asarray(t, np.float64)
    band = np.asarray(band, np.int64)
    f = np.asarray(flux, np.float32)
    e = np.asarray(err, np.float32)
    d = np.asarray(det, bool)
    if train and cfg.augment and len(t):
        ac = AugmentConfig(photflag_bits=cfg.aug_photflag, outliers=cfg.aug_outliers, fluxerr_rescale=cfg.aug_fluxerr)
        bm = pack_bandmask(band, np.ones(len(t), bool), d)
        _, bm, f, e, _ = augment_tokens(np.zeros(len(t)), bm, f, e, ac, rng)
        _, clean, d = unpack_bandmask(bm)
        keep = clean.copy()
        tp = None
        if cadence is not None and cfg.p_transplant > 0 and rng.random() < cfg.p_transplant:
            tp = cadence.transplant(t, band, f, e, field_id, peak, rng, cfg.transplant_dpeak, cfg.min_epochs,
                                    cfg.transplant_noise, cfg.transplant_tol_days, cfg.transplant_band_drop)
        if tp is not None and (keep & tp[0]).sum() < cfg.min_epochs:
            tp = None
        if tp is not None:                       # the real pattern replaces the window / random-drop augmentation
            keep &= tp[0]
            f, e = tp[1], tp[2]
        elif rng.random() < cfg.p_window and len(t):
            lo = t.min() + rng.uniform(0, cfg.jitter_days)
            hi = t.max() - rng.uniform(0, cfg.jitter_days)
            keep &= (t >= lo) & (t <= hi)
        if cfg.p_drop > 0 and tp is None:
            keep &= rng.random(len(t)) >= cfg.p_drop
        if is_sim:
            if cfg.p_night_drop > 0 and rng.random() < cfg.p_night_drop:
                night = np.floor(t + 0.3).astype(np.int64)
                un, inv = np.unique(night, return_inverse=True)
                keep &= (rng.random(len(un)) >= rng.uniform(0, cfg.night_drop_max))[inv]
            if (cfg.p_late_start > 0 or cfg.p_peak_gap > 0) and len(t):
                pk = float(t[int(np.argmax(f / np.maximum(e, 1e-6)))])
                r = rng.random()
                if r < cfg.p_late_start:
                    keep &= t >= pk + rng.uniform(-5, 25)
                elif r < cfg.p_late_start + cfg.p_peak_gap:
                    keep &= (t < pk - rng.uniform(5, 30)) | (t > pk + rng.uniform(5, 40))
            if cfg.bright_mask and len(t):
                with np.errstate(all="ignore"):
                    mag = np.where(f > 0, 27.5 - 2.5 * np.log10(np.maximum(f, 1e-9)), 99.0)
                pr = np.zeros(len(t))
                for edge, prob in reversed(BRIGHT_MASK):
                    pr[mag < edge] = prob
                keep &= rng.random(len(t)) >= pr
            if cfg.p_extra_scatter > 0 and rng.random() < cfg.p_extra_scatter:
                c = rng.uniform(1.0, cfg.extra_scatter_max)
                f = f + (rng.normal(0, 1, len(f)) * e * math.sqrt(c - 1.0)).astype(np.float32)
            if cfg.p_band_offset > 0 and rng.random() < cfg.p_band_offset:
                f = f.copy()
                for b_ in range(4):
                    mb = band == b_
                    if mb.any():
                        f[mb] += np.float32(rng.normal(0, cfg.band_offset_sig) * np.median(e[mb]))
        if keep.sum() < cfg.min_epochs:          # augmentation never empties a light curve
            keep = clean if clean.sum() >= cfg.min_epochs else np.ones(len(t), bool)
        t, band, f, e, d = t[keep], band[keep], f[keep], e[keep], d[keep]
    n = len(t)
    if n > cfg.max_len:
        if train:
            a = int(rng.integers(0, n - cfg.max_len + 1))
        else:
            k = int(np.argmax(f / np.maximum(e, 1e-6)))
            a = int(np.clip(k - cfg.max_len // 2, 0, n - cfg.max_len))
        sl = slice(a, a + cfg.max_len)
        t, band, f, e, d = t[sl], band[sl], f[sl], e[sl], d[sl]
        n = cfg.max_len
    s = robust_scale(f, e)
    with np.errstate(all="ignore"):
        fn = np.clip(f / s, -FLUX_CLIP, FLUX_CLIP)
        en = np.clip(e / s, 1e-6, FLUX_CLIP)
        ash = np.arcsinh(f / (0.05 * s))
        lsnr = np.sign(f) * np.log1p(np.abs(f) / np.maximum(e, 1e-12))
    u = np.stack([fn, en, ash, lsnr], 1).astype(np.float32) if n else np.zeros((0, N_FEAT), np.float32)
    if cfg.use_detect:
        u = np.concatenate([u, d[:, None].astype(np.float32)], 1)
    dt = (t - t[0]).astype(np.float32) if n else np.zeros(0, np.float32)
    g = np.zeros(N_GLOBAL, np.float32)
    if n:
        g[0] = math.log10(s)
        g[1] = math.log10(float(np.median(e)) + 1e-3)
        for b in range(4):
            g[2 + b] = float((band == b).mean())
        g[6] = math.log1p(n)
        g[7] = math.log1p(float(t[-1] - t[0]))
    return dt, band.astype(np.int64), u, g, n


# --------------------------------------------------------------------------------------------- dataset / collate
class SeqDataset:
    """Map-style dataset: ``source`` light curves + optional labels; ``__getitem__((i, epoch))`` is deterministic
    in (seed, epoch, i) so augmentation is reproducible across workers / restarts."""

    def __init__(self, source: TokenSource, cfg: SeqConfig, train: bool, y=None, cls=None, aux=None, weight=None,
                 cadence=None, field_id=None, peak=None, is_sim=None):
        self.src, self.cfg, self.train = source, cfg, train
        n = len(source)
        self.cadence = cadence
        self.is_sim = np.ones(n, bool) if is_sim is None else np.asarray(is_sim, bool)
        self.field_id = np.full(n, -1, np.int16) if field_id is None else np.asarray(field_id, np.int16)
        self.peak = np.full(n, np.nan) if peak is None else np.asarray(peak, np.float64)
        self.y = np.full(n, -1, np.int64) if y is None else np.asarray(y, np.int64)
        self.cls = np.full(n, -1, np.int64) if cls is None else np.asarray(cls, np.int64)
        self.aux = np.full((n, 8), np.nan, np.float32) if aux is None else np.asarray(aux, np.float32)
        self.weight = np.ones(n, np.float32) if weight is None else np.asarray(weight, np.float32)
        self.epoch = 0

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        i = int(i)
        rng = np.random.default_rng((self.cfg.seed, self.epoch, i)) if self.train else None
        dt, band, u, g, n = make_example(*self.src.get(i), self.cfg, self.train, rng, self.cadence,
                                         int(self.field_id[i]), float(self.peak[i]), bool(self.is_sim[i]))
        return {"dt": dt, "band": band, "u": u, "g": g, "n": n, "y": self.y[i], "cls": self.cls[i],
                "aux": self.aux[i], "w": self.weight[i], "idx": i}


def collate(items: list) -> dict:
    """Pad to the batch maximum length (``valid`` mask); everything becomes torch tensors."""
    import torch
    B = len(items)
    L = max(1, max(it["n"] for it in items))
    F = items[0]["u"].shape[1] if items[0]["u"].ndim == 2 else N_FEAT
    dt = np.zeros((B, L), np.float32)
    band = np.full((B, L), PAD_BAND, np.int64)
    u = np.zeros((B, L, F), np.float32)
    valid = np.zeros((B, L), bool)
    for j, it in enumerate(items):
        n = it["n"]
        dt[j, :n], band[j, :n], u[j, :n], valid[j, :n] = it["dt"], it["band"], it["u"], True
    out = {"dt": dt, "band": band, "u": u, "valid": valid, "g": np.stack([it["g"] for it in items]),
           "y": np.array([it["y"] for it in items]), "cls": np.array([it["cls"] for it in items]),
           "aux": np.stack([it["aux"] for it in items]), "w": np.array([it["w"] for it in items], np.float32),
           "idx": np.array([it["idx"] for it in items])}
    return {k: torch.from_numpy(v) for k, v in out.items()}


class BucketBatchSampler:
    """Length-bucketed batches. Each epoch: draw ``epoch_size`` indices (weighted with replacement if ``weights``,
    else a permutation), sort them by length inside chunks of ``bucket_factor * batch_size`` and shuffle the batches.
    Padding waste ~ a few % while batch composition stays random."""

    def __init__(self, lengths, batch_size: int, weights=None, epoch_size: int | None = None, bucket_factor: int = 50,
                 seed: int = 0, shuffle: bool = True, max_len: int = 256):
        self.len = np.minimum(np.asarray(lengths), max_len)
        self.bs, self.w, self.factor, self.seed, self.shuffle = batch_size, weights, bucket_factor, seed, shuffle
        self.epoch_size = epoch_size or len(self.len)
        self.epoch = 0

    def set_epoch(self, e: int):
        self.epoch = e

    def __len__(self):
        return (self.epoch_size + self.bs - 1) // self.bs

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        n = len(self.len)
        if not self.shuffle:
            idx = np.arange(n)
        elif self.w is not None:
            p = np.asarray(self.w, np.float64)
            idx = rng.choice(n, self.epoch_size, replace=True, p=p / p.sum())
        else:
            idx = rng.permutation(n)[: self.epoch_size]
        chunk = self.bs * self.factor
        batches = []
        for a in range(0, len(idx), chunk):
            c = idx[a:a + chunk]
            c = c[np.argsort(self.len[c], kind="stable")]
            batches += [c[s:s + self.bs] for s in range(0, len(c), self.bs)]
        if self.shuffle:
            order = rng.permutation(len(batches))
            batches = [batches[k] for k in order]
        for b in batches:
            yield [int(i) for i in b]


def balanced_weights(y, cls=None, ia_frac: float = 0.5) -> np.ndarray:
    """Sampling weights giving ``ia_frac`` Ia; non-Ia classes weighted by sqrt(count) share (keeps rare contaminants
    visible without letting them dominate)."""
    y = np.asarray(y)
    w = np.zeros(len(y), np.float64)
    ia = y == 1
    w[ia] = ia_frac / max(ia.sum(), 1)
    if cls is None:
        w[~ia] = (1 - ia_frac) / max((~ia).sum(), 1)
    else:
        cls = np.asarray(cls)
        u, cnt = np.unique(cls[~ia], return_counts=True)
        share = np.sqrt(cnt) / np.sqrt(cnt).sum() * (1 - ia_frac)
        for c, n_, sh in zip(u, cnt, share):
            w[(~ia) & (cls == c)] = sh / n_
    return w


def ssl_mask(valid, ratio: float, generator=None):
    """Random token mask (≥ 1 masked and ≥ 1 visible per sequence when possible)."""
    import torch
    r = torch.rand(valid.shape, generator=generator, device=valid.device)
    m = (r < ratio) & valid
    n = valid.sum(1)
    none = (m.sum(1) == 0) & (n > 1)
    if none.any():
        first = valid.float().argmax(1)
        m[none, first[none]] = True
    allm = (m.sum(1) == n) & (n > 1)
    if allm.any():
        m[allm, valid[allm].float().argmax(1)] = False
    return m
