"""SuperNNova-style nightly pivoting (Möller & de Boissière 2020) on DES ``griz`` light curves.

* Epochs within ``Δt <= 0.1 d`` of a visit's first epoch form one step; duplicate bands keep the
  minimum-``FLUXCALERR`` measurement.
* Per step (``phot_only``): ``[f_g, f_r, f_i, f_z, σ_g, σ_r, σ_i, σ_z, log_dt, o_g, o_r, o_i, o_z]``
  → ``D_rnn = 13``. Unobserved bands are zero-filled (no forward carry) with ``o_b = 0``.
* ``phot_plus_hostz`` ablation appends static ``(hostgal_specz, hostgal_specz_err, hostz_missing,
  mwebv)`` → ``D_rnn = 17`` (missing values → -1 plus indicator).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from decam_snia.features.normalization import (
    GlobalLogScaler,
    LogDtScaler,
    lc_scale,
    scale_flux,
)

N_BANDS = 4
D_RNN_PHOT = 13
D_RNN_HOSTZ = 17
HOSTZ_COLUMNS = ("hostgal_specz", "hostgal_specz_err", "hostz_missing", "mwebv")


@dataclass
class PivotedLC:
    t: np.ndarray        # [S] mean MJD of each step
    flux: np.ndarray     # [S, 4] (0 where unobserved)
    err: np.ndarray      # [S, 4]
    obs: np.ndarray      # [S, 4] {0,1}

    @property
    def dt(self) -> np.ndarray:
        return np.concatenate([[0.0], np.diff(self.t)]) if len(self.t) else np.zeros(0)


def pivot_nightly(mjd: np.ndarray, band: np.ndarray, flux: np.ndarray, fluxerr: np.ndarray,
                  window: float = 0.1) -> PivotedLC:
    """Group chronologically sorted epochs into visits of width ``<= window`` days."""
    mjd = np.asarray(mjd, np.float64)
    order = np.argsort(mjd, kind="mergesort")
    mjd, band = mjd[order], np.asarray(band, np.int64)[order]
    flux, fluxerr = np.asarray(flux, np.float64)[order], np.asarray(fluxerr, np.float64)[order]
    n = len(mjd)
    step = np.zeros(n, np.int64)
    s, start = 0, mjd[0] if n else 0.0
    for j in range(1, n):
        if mjd[j] - start > window:
            s += 1
            start = mjd[j]
        step[j] = s
    S = s + 1 if n else 0
    F = np.zeros((S, N_BANDS))
    E = np.zeros((S, N_BANDS))
    O = np.zeros((S, N_BANDS))
    best = np.full((S, N_BANDS), np.inf)
    tsum = np.zeros(S)
    tcnt = np.zeros(S)
    for j in range(n):
        k, b = step[j], band[j]
        tsum[k] += mjd[j]
        tcnt[k] += 1
        if fluxerr[j] < best[k, b]:          # min-FLUXCALERR tie-break
            best[k, b] = fluxerr[j]
            F[k, b], E[k, b], O[k, b] = flux[j], fluxerr[j], 1.0
    t = tsum / np.maximum(tcnt, 1)
    return PivotedLC(t=t, flux=F, err=E, obs=O)


def _crop_steps(p: PivotedLC, max_steps: int) -> PivotedLC:
    S = len(p.t)
    if S <= max_steps:
        return p
    # center on the step holding the brightest flux (peak_mjd_flux of the visible LC)
    k = int(np.argmax(np.where(p.obs > 0, p.flux, -np.inf).max(axis=1)))
    a = int(np.clip(k - max_steps // 2, 0, S - max_steps))
    sl = slice(a, a + max_steps)
    return PivotedLC(p.t[sl], p.flux[sl], p.err[sl], p.obs[sl])


@dataclass
class SuperNNovaFeaturizer:
    """Fit-on-Train featurizer producing ``[S, D_rnn]`` step matrices."""

    normalization: str = "cosmo_quantile"
    regime: str = "phot_only"
    max_steps: int = 128
    window: float = 0.1
    dt_scaler: LogDtScaler = field(default_factory=LogDtScaler)
    flux_scaler: GlobalLogScaler = field(default_factory=lambda: GlobalLogScaler(floor=-2000.0))
    err_scaler: GlobalLogScaler = field(default_factory=GlobalLogScaler)
    dt_global: GlobalLogScaler = field(default_factory=GlobalLogScaler)
    fitted: bool = False

    @property
    def dim(self) -> int:
        return D_RNN_HOSTZ if self.regime == "phot_plus_hostz" else D_RNN_PHOT

    def fit(self, lcs) -> "SuperNNovaFeaturizer":
        """``lcs``: iterable of :class:`~decam_snia.data.store.LightCurve` from the **Train** split only."""
        dts, fl, er = [], [], []
        for lc in lcs:
            p = pivot_nightly(lc.mjd, lc.band, lc.flux, lc.fluxerr, self.window)
            dts.append(p.dt)
            m = p.obs > 0
            fl.append(p.flux[m])
            er.append(p.err[m])
        dts = np.concatenate(dts)
        self.dt_scaler.fit(dts)
        self.dt_global.fit(dts)
        if self.normalization == "global":
            self.flux_scaler.fit(np.concatenate(fl))
            self.err_scaler.fit(np.concatenate(er))
        self.fitted = True
        return self

    def transform_pivot(self, p: PivotedLC, host: np.ndarray | None = None) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("SuperNNovaFeaturizer must be fit on the Train split first")
        p = _crop_steps(p, self.max_steps)
        m = p.obs > 0
        if self.normalization in ("cosmo_quantile", "cosmo"):
            s = lc_scale(p.flux[m], p.err[m], self.normalization) if m.any() else 1.0
            fn, en = scale_flux(p.flux, p.err, s)
            fn = np.where(m, fn, 0.0)
            en = np.where(m, en, 0.0)
            ldt = self.dt_scaler.transform(p.dt)
        elif self.normalization == "global":
            fn = np.where(m, self.flux_scaler.transform(p.flux), 0.0)
            en = np.where(m, self.err_scaler.transform(p.err), 0.0)
            ldt = self.dt_global.transform(p.dt)
        else:
            raise ValueError(f"unknown normalization {self.normalization!r}")
        X = np.concatenate([fn, en, ldt[:, None], p.obs], axis=1).astype(np.float32)
        if self.regime == "phot_plus_hostz":
            if host is None:
                host = np.array([-1.0, -1.0, 1.0, -1.0])
            X = np.concatenate([X, np.repeat(np.asarray(host, np.float32)[None], len(X), 0)], axis=1)
        if not np.isfinite(X).all():
            raise FloatingPointError("non-finite SuperNNova features")
        return X

    def transform(self, lc, host: np.ndarray | None = None) -> np.ndarray:
        p = pivot_nightly(lc.mjd, lc.band, lc.flux, lc.fluxerr, self.window)
        return self.transform_pivot(p, host)

    def state_dict(self) -> dict:
        return {
            "normalization": self.normalization, "regime": self.regime, "max_steps": self.max_steps,
            "window": self.window, "dt": vars(self.dt_scaler), "flux": vars(self.flux_scaler),
            "err": vars(self.err_scaler), "dt_global": vars(self.dt_global),
        }

    @classmethod
    def from_state(cls, d: dict) -> "SuperNNovaFeaturizer":
        f = cls(d["normalization"], d["regime"], d["max_steps"], d["window"],
                LogDtScaler(**d["dt"]), GlobalLogScaler(**d["flux"]), GlobalLogScaler(**d["err"]),
                GlobalLogScaler(**d["dt_global"]))
        f.fitted = True
        return f


def host_context(catalog_rows, dropout_rng: np.random.Generator | None = None, p_drop: float = 0.0) -> np.ndarray:
    """``[N, 4]`` (hostgal_specz, hostgal_specz_err, missing, mwebv); missing → -1 + indicator.

    With ``dropout_rng`` and ``p_drop > 0`` the redshift is randomly hidden (SuperNNova-style 50%
    redshift dropout during training) so the model must also work without host-z.
    """
    z = catalog_rows["hostgal_specz"].to_numpy(np.float64)
    ze = catalog_rows["hostgal_specz_err"].to_numpy(np.float64)
    mw = catalog_rows["mwebv"].to_numpy(np.float64)
    miss = ~np.isfinite(z)
    if dropout_rng is not None and p_drop > 0:
        miss = miss | (dropout_rng.random(len(z)) < p_drop)
    z = np.where(miss, -1.0, z)
    ze = np.where(miss | ~np.isfinite(ze), -1.0, ze)
    mw = np.where(np.isfinite(mw), mw * 10.0, -1.0)  # E(B-V) rescaled to O(0.1-1)
    return np.stack([z, ze, miss.astype(float), mw], axis=1).astype(np.float32)
