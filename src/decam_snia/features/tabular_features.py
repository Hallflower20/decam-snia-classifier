"""Strictly redshift-free photometric summary features.

* :func:`gobs_from_tokens` – the 12-d global observable vector ``g_obs`` (ARCHITECTURE §4.2.2),
  computed from whichever epoch subset it is given (unmasked tokens during SSL, the causal prefix
  during early-epoch evaluation).
* :func:`tabular_features` – 28 interpretable light-curve features ``f_tab = [g_obs(12) | colors(6) |
  morphology(10)]`` with native ``NaN`` for absent bands. Negative fluxes are handled with
  ``asinh`` and positive-part flux ratios – never bare ``log10(FLUXCAL)``.
"""

from __future__ import annotations

import numpy as np

from decam_snia.data.dataset import validate_feature_columns
from decam_snia.features.normalization import lc_scale, scale_flux

BANDS = ("g", "r", "i", "z")
GOBS_NAMES = (
    "log10_scale", "log10_med_err",
    "frac_obs_g", "frac_obs_r", "frac_obs_i", "frac_obs_z",
    "peak_fnorm_g", "peak_fnorm_r", "peak_fnorm_i", "peak_fnorm_z",
    "log1p_nobs", "log1p_baseline_days",
)
COLOR_NAMES = (
    "asinh_peak_g_minus_r", "asinh_peak_r_minus_i", "asinh_peak_i_minus_z", "asinh_peak_g_minus_i",
    "log_intflux_ratio_g_r", "log_intflux_ratio_r_i",
)
MORPH_NAMES = (
    "rise_time", "decline_time", "rise_decline_ratio", "fwhm", "peak_snr", "frac_detect",
    "prepeak_baseline_rms", "postpeak_excess", "von_neumann_eta", "reduced_chi2_const",
)
TABULAR_NAMES = GOBS_NAMES + COLOR_NAMES + MORPH_NAMES
HOSTZ_FEATURE_NAMES = ("hostgal_specz", "hostgal_specz_err", "hostz_missing", "mwebv")

# The phot_only feature names must never collide with forbidden shortcut / target columns.
validate_feature_columns(TABULAR_NAMES, "phot_only")


def validate_model_inputs(columns, regime: str = "phot_only") -> list[str]:
    """Feature-name guard used by every model input builder.

    ``phot_only`` delegates to :func:`validate_feature_columns` (rejects ``field``, ``ra``,
    ``sntype``, ``label``, ``prob_snn*``, ``mwebv``, host-z, …). ``phot_plus_hostz`` additionally
    allows exactly the isolated context columns :data:`HOSTZ_FEATURE_NAMES` (host spec-z is the
    only populated DES host redshift; ``hostgal_photoz`` is all -999 upstream).
    """
    cols = list(columns)
    if regime == "phot_only":
        return validate_feature_columns(cols, "phot_only")
    if regime != "phot_plus_hostz":
        raise ValueError(f"unknown regime {regime!r}")
    rest = [c for c in cols if c not in HOSTZ_FEATURE_NAMES]
    validate_feature_columns(rest, "phot_only")
    return cols


def gobs_from_tokens(mjd: np.ndarray, band: np.ndarray, flux_norm: np.ndarray, fluxerr: np.ndarray,
                     s_lc: float) -> np.ndarray:
    """12-d ``g_obs`` from a token subset (raw, unstandardized)."""
    n = len(mjd)
    out = np.zeros(12, np.float32)
    out[0] = np.log10(s_lc)
    out[1] = np.log10(np.median(fluxerr) + 1e-3) if n else np.log10(1e-3)
    for b in range(4):
        m = band == b
        out[2 + b] = m.sum() / n if n else 0.0
        out[6 + b] = float(flux_norm[m].max()) if m.any() else 0.0
    out[10] = np.log1p(n)
    out[11] = np.log1p(float(mjd.max() - mjd.min())) if n else 0.0
    return out


def gobs_features(lc) -> np.ndarray:
    s = lc_scale(lc.flux, lc.fluxerr, "cosmo_quantile")
    fn, _ = scale_flux(lc.flux, lc.fluxerr, s)
    return gobs_from_tokens(np.asarray(lc.mjd), np.asarray(lc.band), fn, np.asarray(lc.fluxerr), s)


def _half_max_times(t: np.ndarray, f: np.ndarray, k: int) -> tuple[float, float]:
    """Linear-interpolated half-max crossings before/after peak index ``k`` (NaN if not reached)."""
    half = 0.5 * f[k]
    rise = np.nan
    for j in range(k - 1, -1, -1):
        if f[j] < half:
            x0, x1, y0, y1 = t[j], t[j + 1], f[j], f[j + 1]
            rise = t[k] - (x0 + (half - y0) * (x1 - x0) / (y1 - y0 + 1e-12))
            break
    dec = np.nan
    for j in range(k + 1, len(t)):
        if f[j] < half:
            x0, x1, y0, y1 = t[j - 1], t[j], f[j - 1], f[j]
            dec = (x0 + (half - y0) * (x1 - x0) / (y1 - y0 - 1e-12)) - t[k]
            break
    return float(rise), float(dec)


def tabular_features(lc) -> np.ndarray:
    """28 redshift-free features for one light curve (``NaN`` = not measurable)."""
    mjd = np.asarray(lc.mjd, np.float64)
    band = np.asarray(lc.band, np.int64)
    flux = np.asarray(lc.flux, np.float64)
    err = np.asarray(lc.fluxerr, np.float64)
    det = np.asarray(lc.detect, bool)
    out = np.full(len(TABULAR_NAMES), np.nan, np.float32)
    if len(mjd) == 0:
        return out
    s = lc_scale(flux, err, "cosmo_quantile")
    fn = np.clip(flux / s, -50, 50)
    out[:12] = gobs_from_tokens(mjd, band, fn.astype(np.float32), err, s)

    # ---- colors near peak (asinh of per-band peak flux), integrated positive-flux ratios
    ash = np.full(4, np.nan)
    pos = np.zeros(4)
    for b in range(4):
        m = band == b
        if m.any():
            ash[b] = np.arcsinh(flux[m].max() / (0.05 * s))
            pos[b] = np.clip(flux[m], 0, None).sum()
    out[12] = ash[0] - ash[1]
    out[13] = ash[1] - ash[2]
    out[14] = ash[2] - ash[3]
    out[15] = ash[0] - ash[2]
    eps = 1e-3 * s
    has = [(band == b).any() for b in range(4)]
    out[16] = np.log((pos[0] + eps) / (pos[1] + eps)) if has[0] and has[1] else np.nan
    out[17] = np.log((pos[1] + eps) / (pos[2] + eps)) if has[1] and has[2] else np.nan

    # ---- temporal morphology in the band with the highest peak S/N
    snr = flux / err
    kb = int(band[int(np.argmax(snr))])
    m = band == kb
    t, f, e = mjd[m], fn[m], err[m] / s
    k = int(np.argmax(f))
    rise, dec = _half_max_times(t, f, k) if len(t) >= 2 else (np.nan, np.nan)
    out[18] = rise
    out[19] = dec
    out[20] = dec / rise if np.isfinite(rise) and np.isfinite(dec) and rise > 0 else np.nan
    out[21] = rise + dec if np.isfinite(rise) and np.isfinite(dec) else np.nan
    out[22] = float(snr.max())
    out[23] = float(det.mean())
    t_peak = t[k]
    dt_all = mjd - t_peak
    pre = dt_all < -25
    out[24] = float(np.sqrt(np.mean(fn[pre] ** 2))) if pre.sum() >= 2 else np.nan
    post = dt_all > 60
    out[25] = float(np.mean(fn[post])) if post.sum() >= 1 else np.nan
    if len(f) >= 3 and np.var(f) > 0:
        out[26] = float(np.sum(np.diff(f) ** 2) / (len(f) - 1) / np.var(f))
    if len(f) >= 2:
        w = 1.0 / e ** 2
        mu = np.sum(w * f) / np.sum(w)
        out[27] = float(np.sum(w * (f - mu) ** 2) / (len(f) - 1))
    return out


def tabular_matrix(lcs) -> np.ndarray:
    return np.stack([tabular_features(lc) for lc in lcs]).astype(np.float32)


def gobs_matrix(lcs) -> np.ndarray:
    return np.stack([gobs_features(lc) for lc in lcs]).astype(np.float32)
