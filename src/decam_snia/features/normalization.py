"""Flux normalization (``cosmo_quantile`` / ``cosmo`` / ``global``) and leak-free Transformer tokenization.

Key anti-leakage contract (ARCHITECTURE §4.2.1): during masked SSL pretraining the per-light-curve
scale ``s_lc(U)``, the time anchor ``t_anchor(U)`` and the global observable vector ``g_obs(U)``
are computed **only from the unmasked token set U**, so a masked peak epoch can never leak its
amplitude through the normalization denominator.

Negative ``FLUXCAL`` is physical (sky/host subtraction noise); nothing here applies a bare
``log10(FLUXCAL)``. Fluxes are either divided by a positive scale, passed through ``asinh`` or
(in the ``global`` SuperNNova ablation) shifted by a Train-fit minimum before ``log``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NORMALIZATIONS = ("cosmo_quantile", "cosmo", "global")
FLUX_CLIP = 50.0
ERR_MIN = 1e-6
SCALE_FLOOR = 1e-3
TOKEN_FEATURES = ("flux_norm", "fluxerr_norm", "asinh_flux", "log_snr", "clean_flag")
#: Optional 8-d token mode (Round 1): + detection flag, same-band cadence and raw amplitude scale.
TOKEN_FEATURES_8 = TOKEN_FEATURES + ("is_detect", "log1p_dt_intra_band", "log10_absflux_plus_err")


# --------------------------------------------------------------------------------------------
# Per-light-curve scale
# --------------------------------------------------------------------------------------------
def lc_scale(flux: np.ndarray, fluxerr: np.ndarray, mode: str = "cosmo_quantile",
             idx: np.ndarray | None = None) -> float:
    """Robust per-LC scale. ``idx`` restricts the computation to a subset (e.g. unmasked tokens).

    ``cosmo_quantile``: ``max(q99(|f| ∪ σ), 1e-3)``; ``cosmo``: ``max(max(|f| ∪ σ), 1e-3)``.
    """
    f = np.asarray(flux, np.float64)
    e = np.asarray(fluxerr, np.float64)
    if idx is not None:
        f, e = f[idx], e[idx]
    if f.size == 0:
        return 1.0
    vals = np.concatenate([np.abs(f), e])
    if mode == "cosmo_quantile":
        s = float(np.quantile(vals, 0.99))
    elif mode == "cosmo":
        s = float(vals.max())
    else:
        raise ValueError(f"lc_scale mode must be cosmo_quantile|cosmo, got {mode!r}")
    return max(s, SCALE_FLOOR)


def scale_flux(flux: np.ndarray, fluxerr: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    fn = np.clip(np.asarray(flux, np.float64) / s, -FLUX_CLIP, FLUX_CLIP)
    en = np.clip(np.asarray(fluxerr, np.float64) / s, ERR_MIN, FLUX_CLIP)
    return fn.astype(np.float32), en.astype(np.float32)


def time_anchor(mjd: np.ndarray, flux: np.ndarray, fluxerr: np.ndarray, idx: np.ndarray | None = None) -> float:
    """MJD of the highest-S/N epoch (restricted to ``idx`` when given)."""
    mjd = np.asarray(mjd, np.float64)
    snr = np.asarray(flux, np.float64) / np.asarray(fluxerr, np.float64)
    if idx is not None:
        mjd, snr = mjd[idx], snr[idx]
    if mjd.size == 0:
        return 0.0
    return float(mjd[int(np.argmax(snr))])


# --------------------------------------------------------------------------------------------
# Train-fit scalers
# --------------------------------------------------------------------------------------------
@dataclass
class LogDtScaler:
    """Standardizes ``ln(Δt + 1e-5)``; fit strictly on Train."""

    mu: float = 0.0
    sigma: float = 1.0
    fitted: bool = False

    def fit(self, dts: np.ndarray) -> "LogDtScaler":
        x = np.log(np.asarray(dts, np.float64) + 1e-5)
        self.mu, self.sigma = float(x.mean()), float(max(x.std(), 1e-6))
        self.fitted = True
        return self

    def transform(self, dt: np.ndarray) -> np.ndarray:
        return ((np.log(np.asarray(dt, np.float64) + 1e-5) - self.mu) / self.sigma).astype(np.float32)


@dataclass
class GlobalLogScaler:
    """SuperNNova ``global`` mode: ``(ln(max(x, xmin) - xmin + 1e-5) - μ) / σ`` with Train-fit params."""

    xmin: float = 0.0
    mu: float = 0.0
    sigma: float = 1.0
    floor: float | None = None
    fitted: bool = False

    def fit(self, x: np.ndarray) -> "GlobalLogScaler":
        x = np.asarray(x, np.float64)
        xmin = float(x.min())
        if self.floor is not None:
            xmin = max(xmin, self.floor)
        self.xmin = xmin
        y = np.log(np.maximum(x, xmin) - xmin + 1e-5)
        self.mu, self.sigma = float(y.mean()), float(max(y.std(), 1e-6))
        self.fitted = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        y = np.log(np.maximum(np.asarray(x, np.float64), self.xmin) - self.xmin + 1e-5)
        return ((y - self.mu) / self.sigma).astype(np.float32)


@dataclass
class StandardScalerNP:
    """Minimal NaN-aware standard scaler (fit on Train)."""

    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScalerNP":
        X = np.asarray(X, np.float64)
        self.mean = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        self.std = np.where(sd > 1e-8, sd, 1.0)
        self.mean = np.nan_to_num(self.mean)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, np.float64) - self.mean) / self.std).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, d: dict) -> "StandardScalerNP":
        return cls(np.asarray(d["mean"]), np.asarray(d["std"]))


# --------------------------------------------------------------------------------------------
# Transformer tokenization (unmasked-only scaling)
# --------------------------------------------------------------------------------------------
@dataclass
class TokenizedLC:
    dt: np.ndarray          # [L] days relative to t_anchor(U)
    band: np.ndarray        # [L] int
    u: np.ndarray           # [L, 5] continuous token features (computed with s_lc(U))
    gobs: np.ndarray        # [12] raw (unstandardized) global observables from U
    s_lc: float
    t_anchor: float
    unmasked: np.ndarray    # [L] bool
    mjd: np.ndarray = field(default_factory=lambda: np.zeros(0))


def crop_indices(mjd: np.ndarray, flux: np.ndarray, fluxerr: np.ndarray, max_len: int) -> np.ndarray:
    """If ``n > max_len`` keep the ``max_len`` epochs closest to the highest-S/N epoch (sorted by time)."""
    n = len(mjd)
    if n <= max_len:
        return np.arange(n)
    t0 = time_anchor(mjd, flux, fluxerr)
    keep = np.argsort(np.abs(mjd - t0), kind="mergesort")[:max_len]
    return np.sort(keep)


def tokenize(mjd: np.ndarray, band: np.ndarray, flux: np.ndarray, fluxerr: np.ndarray,
             clean: np.ndarray | None = None, unmasked: np.ndarray | None = None,
             anchor_shift: float = 0.0, scale_mode: str = "cosmo_quantile", detect: np.ndarray | None = None,
             n_feat: int = 5) -> TokenizedLC:
    """Build per-token ``u_i`` (5-d) + ``Δt`` + ``g_obs`` using only the unmasked set ``U``.

    ``unmasked`` is a boolean mask over epochs (default: all epochs visible). Masked epochs still
    receive ``(Δt, band)`` — their flux features are computed with ``s_lc(U)`` purely so they can
    serve as *reconstruction targets*; the model replaces them with a learned ``[MASK]`` vector.
    """
    from decam_snia.features.tabular_features import gobs_from_tokens

    mjd = np.asarray(mjd, np.float64)
    flux = np.asarray(flux, np.float64)
    fluxerr = np.asarray(fluxerr, np.float64)
    band = np.asarray(band, np.int64)
    n = len(mjd)
    if clean is None:
        clean = np.ones(n, np.float32)
    U = np.ones(n, bool) if unmasked is None else np.asarray(unmasked, bool)
    idx = np.flatnonzero(U)
    s = lc_scale(flux, fluxerr, scale_mode, idx)
    t_anchor = time_anchor(mjd, flux, fluxerr, idx) + float(anchor_shift)
    fn, en = scale_flux(flux, fluxerr, s)
    asinh_f = np.arcsinh(flux / (0.05 * s)).astype(np.float32)
    log_snr = (np.sign(flux) * np.log1p(np.abs(flux) / fluxerr)).astype(np.float32)
    cols = [fn, en, asinh_f, log_snr, np.asarray(clean, np.float32)]
    if n_feat == 8:
        det = np.zeros(n, np.float32) if detect is None else np.asarray(detect, np.float32)
        dti = np.zeros(n, np.float64)
        for b in np.unique(band):
            m = np.flatnonzero(band == b)
            if len(m) > 1:
                dti[m[1:]] = np.diff(mjd[m])
        cols += [det, np.log1p(np.clip(dti, 0, None)).astype(np.float32),
                 (np.log10(np.abs(flux) + fluxerr + 1e-3) - 2.0).astype(np.float32)]
    elif n_feat != 5:
        raise ValueError("n_feat must be 5 or 8")
    u = np.stack(cols, axis=1).astype(np.float32)
    dt = (mjd - t_anchor).astype(np.float32)
    gobs = gobs_from_tokens(mjd[idx], band[idx], fn[idx], fluxerr[idx], s)
    return TokenizedLC(dt=dt, band=band, u=u, gobs=gobs, s_lc=s, t_anchor=t_anchor, unmasked=U, mjd=mjd)
