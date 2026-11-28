"""Optional mild DECam robustness augmentation (training only, never applied to Val/Test).

* per-band multiplicative flux scale jitter (1–2%, mimics zero-point / calibration scatter),
* small additive baseline offset (fraction of the median flux error, mimics template-subtraction residuals),
* random epoch drop (mimics weather losses / cadence variation), always keeping >= ``min_keep`` epochs.
"""

from __future__ import annotations

import numpy as np

from decam_snia.data.store import LightCurve


def jitter_lightcurve(lc: LightCurve, rng: np.random.Generator, band_scale: float = 0.02,
                      baseline_sigma: float = 0.1, drop_prob: float = 0.05, min_keep: int = 3) -> LightCurve:
    n = len(lc)
    flux = lc.flux.astype(np.float64).copy()
    if band_scale > 0:
        scale = 1.0 + rng.uniform(-band_scale, band_scale, size=4)
        flux = flux * scale[lc.band]
    if baseline_sigma > 0 and n:
        off = rng.normal(0.0, baseline_sigma, size=4) * float(np.median(lc.fluxerr))
        flux = flux + off[lc.band]
    keep = np.ones(n, bool)
    if drop_prob > 0 and n > min_keep:
        keep = rng.random(n) >= drop_prob
        if keep.sum() < min_keep:
            keep[rng.choice(n, min_keep, replace=False)] = True
    return LightCurve(lc.snid, lc.mjd[keep], lc.band[keep], flux[keep].astype(np.float32), lc.fluxerr[keep],
                      lc.clean[keep], lc.detect[keep])
