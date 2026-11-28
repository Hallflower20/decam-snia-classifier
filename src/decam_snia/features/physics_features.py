"""Rich multi-band light-curve physics features (Round 1): 2-D GP, Bazin fits, spike/baseline stats.

Every function here is a **strictly per-object** transform of one light curve (no cross-object
fitting, no catalog metadata), so features can be cached per SNID and computed for Train, Val, Test
and the SNANA simulations identically with zero leakage.

Blocks (``lc_only`` regime):

* **2-D Gaussian process** – Matern-3/2 in ``(t, λ_eff)`` with ``λ_eff(g,r,i,z) = 4720/6415/7835/9260 Å``,
  ``ℓ_λ = 4000 Å`` and ``ℓ_t ∈ {15, 30, 60} d`` (× two amplitudes) selected per object by the exact
  marginal log-likelihood on ``flux / s_peak``. From the posterior mean on a 1-day grid: global peak
  ``t0``, per-band peak times and chromatic lags, phase-matched asinh colors at
  ``Δt ∈ {-10, 0, 10, 20, 30, 45}``, color-evolution slopes, secondary NIR bump/shoulder features in
  ``i``/``z``, rise/decline/FWHM/Δm15 per band, GP χ²_ν, ``ℓ_t*`` and posterior σ at peak / +20 d.
* **Bazin fits** – per band and joint ``r``/``i`` (shared ``t0, τ_rise, τ_fall``) via bounded
  ``least_squares``: ``τ_rise``, ``τ_fall``, ratio, baseline ``c``, χ²_ν and the post-peak
  ``[+15, +45] d`` residual excess (secondary-bump signature).
* **Spike / stellar-flare / AGN / baseline** – impulse ratios, detection durations and night counts,
  max consecutive detection nights, cadence gaps around peak, out-of-window (``Δt < -30`` or
  ``> +100``) reduced χ², |SNR| > 3 / SNR < -3 fractions, Stetson J/K, flux-weighted temporal moments.
* **Unnormalized amplitude** – apparent GP peak magnitude per band (``27.5 - 2.5 log10 f``), raw
  ``log10(peak FLUXCAL)``, peak SNR, number of detected bands.

:func:`host_features` (``phot_all`` only) adds photometric host-imaging and distance-invariant
SN–host contrast features from the catalog's sentinel-cleaned ``hostgal_*`` columns.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares

FEATURE_VERSION = "physics-r2.0"
BANDS = ("g", "r", "i", "z")
LAMBDA_EFF = np.array([4720.0, 6415.0, 7835.0, 9260.0])
ELL_LAMBDA = 4000.0
ELL_T_GRID = (15.0, 30.0, 60.0)
AMP_GRID = (0.5, 1.0)
JITTER = 1e-4
COLOR_PHASES = (-10, 0, 10, 20, 30, 45)
COLOR_PAIRS = (("g", "r"), ("r", "i"), ("i", "z"), ("g", "i"))
SOFT = 0.02  # asinh-magnitude softening in units of s_peak
GP_WINDOW = (-150.0, 250.0)  # days around the observed peak used for the GP
GRID_RANGE = (-60, 120)      # phases around t0 on which the posterior mean is analyzed
ZP = 27.5


# --------------------------------------------------------------------------------------------
# 2-D Matern-3/2 GP
# --------------------------------------------------------------------------------------------
def matern32_2d(t1, l1, t2, l2, ell_t, amp, ell_l=ELL_LAMBDA):
    dt = (t1[:, None] - t2[None, :]) / ell_t
    dl = (l1[:, None] - l2[None, :]) / ell_l
    r = np.sqrt(3.0 * (dt * dt + dl * dl))
    return amp * amp * (1.0 + r) * np.exp(-r)


def gp_fit(t, lam, y, yerr, ell_grid=ELL_T_GRID, amp_grid=AMP_GRID):
    """Select ``(ℓ_t, amp)`` by exact marginal log-likelihood; returns fitted state dict."""
    var = yerr ** 2 + JITTER
    best = None
    n = len(t)
    for ell in ell_grid:
        K0 = matern32_2d(t, lam, t, lam, ell, 1.0)
        for amp in amp_grid:
            K = amp * amp * K0
            K[np.diag_indices(n)] += var
            try:
                cf = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                continue
            alpha = cho_solve(cf, y, check_finite=False)
            ll = -0.5 * y @ alpha - np.log(np.diag(cf[0])).sum() - 0.5 * n * np.log(2 * np.pi)
            if best is None or ll > best["ll"]:
                best = {"ll": ll, "ell": ell, "amp": amp, "cf": cf, "alpha": alpha}
    if best is None:
        return None
    best.update(t=t, lam=lam, y=y, yerr=yerr)
    return best


def gp_predict(st, ts, lams, return_std=False):
    Ks = matern32_2d(ts, lams, st["t"], st["lam"], st["ell"], st["amp"])
    mu = Ks @ st["alpha"]
    if not return_std:
        return mu
    v = cho_solve(st["cf"], Ks.T, check_finite=False)
    var = st["amp"] ** 2 - np.sum(Ks * v.T, axis=1)
    return mu, np.sqrt(np.clip(var, 0, None))


# --------------------------------------------------------------------------------------------
# Bazin
# --------------------------------------------------------------------------------------------
def bazin(t, A, t0, tr, tf, c):
    x = np.clip(-(t - t0) / tr, -60, 60)
    return A * np.exp(np.clip(-(t - t0) / tf, -60, 60)) / (1.0 + np.exp(x)) + c


def _bazin_fit(t, y, e, t0_init, A_init, max_nfev=40):
    lo = [0.0, t0_init - 40.0, 0.3, 1.0, -1.0]
    hi = [max(10.0, 5 * A_init), t0_init + 40.0, 60.0, 300.0, 1.0]
    p0 = np.clip([max(A_init, 0.05) * 1.3, t0_init - 2.0, 3.0, 25.0, 0.0], np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    try:
        r = least_squares(lambda p: (bazin(t, *p) - y) / e, p0, bounds=(lo, hi), max_nfev=max_nfev, method="trf")
    except Exception:
        return None
    return r.x


def _bazin_joint(tb, yb, eb, t0_init, A_init, max_nfev=60):
    """Joint fit with shared ``t0, τ_rise, τ_fall`` and per-band ``A_b, c_b`` (two bands)."""
    lo = [t0_init - 40.0, 0.3, 1.0] + [0.0, -1.0] * 2
    hi = [t0_init + 40.0, 60.0, 300.0] + [max(10.0, 5 * max(A_init)), 1.0] * 2
    p0 = np.array([t0_init - 2.0, 3.0, 25.0, max(A_init[0], 0.05) * 1.3, 0.0, max(A_init[1], 0.05) * 1.3, 0.0])
    p0 = np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)

    def res(p):
        out = []
        for k in range(2):
            out.append((bazin(tb[k], p[3 + 2 * k], p[0], p[1], p[2], p[4 + 2 * k]) - yb[k]) / eb[k])
        return np.concatenate(out)

    try:
        r = least_squares(res, p0, bounds=(lo, hi), max_nfev=max_nfev, method="trf")
    except Exception:
        return None
    return r.x


# --------------------------------------------------------------------------------------------
# Feature names
# --------------------------------------------------------------------------------------------
def _names() -> list[str]:
    n = []
    n += ["gp_ell_t", "gp_amp", "gp_chi2nu", "gp_loglik_per_obs", "gp_sigma_peak", "gp_sigma_p20", "gp_t0_covered"]
    for b in BANDS:
        n += [f"gp_peak_{b}", f"gp_tpeak_{b}", f"gp_rise10_{b}", f"gp_rise50_{b}", f"gp_dec50_{b}", f"gp_dec20_{b}",
              f"gp_dm15_{b}", f"gp_fwhm_{b}", f"gp_asym_{b}"]
    n += ["gp_lag_r_g", "gp_lag_i_r", "gp_lag_z_i"]
    for ph in COLOR_PHASES:
        for a, b in COLOR_PAIRS:
            n.append(f"gp_col_{a}{b}_p{ph:+d}".replace("+", "p").replace("-", "m"))
    n += ["gp_ratio_gr_p0", "gp_ratio_ri_p0", "gp_ratio_gr_p20", "gp_ratio_ri_p20"]
    n += ["gp_dcol_gr_0_15", "gp_dcol_gr_0_30", "gp_dcol_ri_0_20", "gp_dcol_ri_10_30", "gp_dcol_iz_0_25"]
    for b in ("i", "z"):
        n += [f"gp_bump_{b}_25_12", f"gp_bump_{b}_30_0", f"gp_curv_{b}_10_20_30", f"gp_maxslope_{b}_12_40",
              f"gp_frac_{b}_p40"]
    for b in ("g", "r"):
        n += [f"gp_frac_{b}_p30"]
    for b in BANDS:
        n += [f"bz_trise_{b}", f"bz_tfall_{b}", f"bz_ratio_{b}", f"bz_c_{b}", f"bz_chi2nu_{b}", f"bz_excess_{b}",
              f"bz_excess_signed_{b}"]
    n += ["bz_trise_ri", "bz_tfall_ri", "bz_ratio_ri", "bz_chi2nu_ri", "bz_excess_ri", "bz_excess_signed_ri",
          "bz_t0_minus_gp_t0", "bz_amp_ratio_ri"]
    n += ["imp_f1_f2", "imp_f1_f3", "imp_f1_medpos", "imp_peaknight_frac", "imp_f1_f2_band",
          "n_snr_gt5", "n_snr_gt3", "span_snr_gt5", "span_snr_gt3", "n_nights_snr_gt5", "n_nights_snr_gt3",
          "max_consec_detect_nights", "frac_nights_detect_in_span", "has_prepeak", "dt_prepeak_min",
          "dt_postpeak_max", "n_obs_pm30",
          "oow_chi2nu", "oow_frac_abs_snr3", "oow_frac_neg_snr3", "oow_n", "oow_stetson_j", "oow_stetson_k",
          "pre_chi2nu", "post_chi2nu", "all_frac_neg_snr3", "stetson_j_all", "stetson_k_all",
          "tw_mean", "tw_std", "tw_skew", "tw_kurt"]
    for b in BANDS:
        n += [f"m_peak_{b}"]
    n += ["m_peak_min", "log10_peak_fluxcal", "peak_snr_obs", "n_bands_detected", "log10_s_peak",
          "log10_median_err", "n_obs_total", "baseline_days"]
    n += list(FLUXNORM_NAMES)
    return n


#: Round 2: 18 flux-normalized (``f / s_peak``) baseline / tail / slope features. Bright low-z SNe Ia
#: have tiny Co-56 tails that inflate the *unnormalized* ``oow_chi2nu``; AGN / M-stars instead show
#: large *relative* baseline oscillations that go strongly negative.
FLUXNORM_NAMES: tuple[str, ...] = (
    "oow_rms_fn", "pre_rms_fn", "post_rms_fn", "oow_min_fn", "oow_max_fn", "oow_pos_neg", "pre_min_fn",
    "post_neg_frac", "all_neg10", "all_neg05", "all_min_fn", "all_q10_fn", "all_q05_fn", "post_logslope",
    "oow_chi2_rel", "pk_rel_pos", "band_det_ent", "far_max_fn")


PHYSICS_NAMES: tuple[str, ...] = tuple(_names())


def _asinh_mag(f):
    return -2.5 / np.log(10) * np.arcsinh(np.asarray(f) / (2 * SOFT))


def _stetson(f, e, mjd, band):
    """Stetson J/K with per-band weighted means; pairs = observations sharing a night."""
    if len(f) < 4:
        return np.nan, np.nan
    d = np.zeros(len(f))
    for b in range(4):
        m = band == b
        k = m.sum()
        if k < 2:
            continue
        w = 1 / e[m] ** 2
        mu = (w * f[m]).sum() / w.sum()
        d[m] = np.sqrt(k / (k - 1)) * (f[m] - mu) / e[m]
    night = np.floor(mjd + 0.5).astype(np.int64)
    P = []
    for nt in np.unique(night):
        idx = np.flatnonzero(night == nt)
        if len(idx) >= 2:
            P.append(d[idx[0]] * d[idx[1]])
        else:
            P.append(d[idx[0]] ** 2 - 1)
    P = np.asarray(P)
    J = float(np.mean(np.sign(P) * np.sqrt(np.abs(P))))
    K = float(np.mean(np.abs(d)) / np.sqrt(np.mean(d ** 2) + 1e-12))
    return J, K


def _crossing(grid, mu, k, frac, direction, lo_cov, hi_cov):
    """Days from peak index ``k`` to the first ``frac × peak`` crossing (linear interp; NaN if none)."""
    thr = frac * mu[k]
    if direction < 0:
        for j in range(k - 1, -1, -1):
            if grid[j] < lo_cov:
                return np.nan
            if mu[j] < thr:
                x = grid[j] + (thr - mu[j]) * (grid[j + 1] - grid[j]) / (mu[j + 1] - mu[j] + 1e-12)
                return float(grid[k] - x)
    else:
        for j in range(k + 1, len(grid)):
            if grid[j] > hi_cov:
                return np.nan
            if mu[j] < thr:
                x = grid[j - 1] + (thr - mu[j - 1]) * (grid[j] - grid[j - 1]) / (mu[j] - mu[j - 1] - 1e-12)
                return float(x - grid[k])
    return np.nan


def physics_features(mjd, band, flux, fluxerr) -> np.ndarray:
    """All :data:`PHYSICS_NAMES` for one light curve (``NaN`` = not measurable)."""
    F = dict.fromkeys(PHYSICS_NAMES, np.nan)
    mjd = np.asarray(mjd, np.float64)
    band = np.asarray(band, np.int64)
    flux = np.asarray(flux, np.float64)
    err = np.asarray(fluxerr, np.float64)
    n = len(mjd)
    if n == 0:
        return np.array([F[k] for k in PHYSICS_NAMES], np.float32)
    order = np.argsort(mjd, kind="mergesort")
    mjd, band, flux, err = mjd[order], band[order], flux[order], err[order]
    snr = flux / err
    F["n_obs_total"] = n
    F["baseline_days"] = float(mjd[-1] - mjd[0])
    F["log10_median_err"] = float(np.log10(np.median(err) + 1e-3))
    F["peak_snr_obs"] = float(snr.max())
    F["log10_peak_fluxcal"] = float(np.log10(max(flux.max(), 1e-2)))
    F["n_bands_detected"] = int(sum(((band == b) & (snr > 3)).any() for b in range(4)))

    # ---- observed peak + normalization
    det5 = snr > 5
    ipk = int(np.argmax(np.where(snr > 3, flux, -np.inf))) if (snr > 3).any() else int(np.argmax(snr))
    t_obs_peak = mjd[ipk]
    s = max(float(flux[ipk]), 3.0 * float(np.median(err)), 1e-2)
    F["log10_s_peak"] = float(np.log10(s))
    y_all, e_all = flux / s, err / s

    # ---- GP
    win = (mjd >= t_obs_peak + GP_WINDOW[0]) & (mjd <= t_obs_peak + GP_WINDOW[1])
    tw, bw, yw, ew = mjd[win], band[win], y_all[win], e_all[win]
    st = gp_fit(tw - t_obs_peak, LAMBDA_EFF[bw], yw, ew) if len(tw) >= 5 else None
    t0 = t_obs_peak
    mu_grid = None
    if st is not None:
        F["gp_ell_t"], F["gp_amp"] = st["ell"], st["amp"]
        F["gp_loglik_per_obs"] = float(st["ll"] / len(tw))
        pred_obs = gp_predict(st, st["t"], st["lam"])
        F["gp_chi2nu"] = float(np.mean(((pred_obs - yw) / ew) ** 2))
        # global peak: max of the band-summed posterior mean inside the observed span
        lo_c, hi_c = tw.min() - t_obs_peak, tw.max() - t_obs_peak
        cg = np.arange(max(lo_c, -100.0), min(hi_c, 150.0) + 1.0, 1.0)
        if len(cg) < 2:
            cg = np.array([0.0, 1.0])
        tot = sum(gp_predict(st, cg, np.full(len(cg), LAMBDA_EFF[b])) for b in range(4))
        t0 = t_obs_peak + float(cg[int(np.argmax(tot))])
        grid = np.arange(GRID_RANGE[0], GRID_RANGE[1] + 1, 1.0)
        gt = grid + (t0 - t_obs_peak)
        mu_grid = np.stack([gp_predict(st, gt, np.full(len(gt), LAMBDA_EFF[b])) for b in range(4)])
        _, sd0 = gp_predict(st, np.array([t0 - t_obs_peak] * 4), LAMBDA_EFF, return_std=True)
        _, sd20 = gp_predict(st, np.array([t0 - t_obs_peak + 20] * 4), LAMBDA_EFF, return_std=True)
        F["gp_sigma_peak"], F["gp_sigma_p20"] = float(sd0.mean()), float(sd20.mean())
        dt_obs = mjd - t0
        F["gp_t0_covered"] = float((dt_obs < 0).any() and (dt_obs > 0).any())
        lo_cov, hi_cov = float(dt_obs.min()) - 5, float(dt_obs.max()) + 5

        def has_band_near(b, ph, tol=20.0):
            return bool(np.any((band == b) & (np.abs(dt_obs - ph) <= tol)))

        def mu_at(b, ph):
            j = int(round(ph - GRID_RANGE[0]))
            return mu_grid[b, j] if 0 <= j < mu_grid.shape[1] else np.nan

        tpk = {}
        for b, bn in enumerate(BANDS):
            if not (band == b).any():
                continue
            sel = (grid >= -30) & (grid <= 40)
            k = int(np.flatnonzero(sel)[np.argmax(mu_grid[b, sel])])
            pk = mu_grid[b, k]
            F[f"gp_peak_{bn}"] = float(pk)
            if pk <= 0.05 or not has_band_near(b, grid[k], 25):
                continue
            tpk[b] = grid[k]
            F[f"gp_tpeak_{bn}"] = float(grid[k])
            mu = mu_grid[b]
            r10 = _crossing(grid, mu, k, 0.1, -1, lo_cov, hi_cov)
            r50 = _crossing(grid, mu, k, 0.5, -1, lo_cov, hi_cov)
            d50 = _crossing(grid, mu, k, 0.5, +1, lo_cov, hi_cov)
            d20 = _crossing(grid, mu, k, 0.2, +1, lo_cov, hi_cov)
            F[f"gp_rise10_{bn}"], F[f"gp_rise50_{bn}"], F[f"gp_dec50_{bn}"], F[f"gp_dec20_{bn}"] = r10, r50, d50, d20
            if k + 15 < len(mu) and grid[k] + 15 <= hi_cov:
                F[f"gp_dm15_{bn}"] = float(-2.5 * np.log10(max(mu[k + 15], 1e-3 * pk) / pk))
            if np.isfinite(r50) and np.isfinite(d50):
                F[f"gp_fwhm_{bn}"] = r50 + d50
                F[f"gp_asym_{bn}"] = d50 / max(r50, 0.5)
        if 1 in tpk and 0 in tpk:
            F["gp_lag_r_g"] = tpk[1] - tpk[0]
        if 2 in tpk and 1 in tpk:
            F["gp_lag_i_r"] = tpk[2] - tpk[1]
        if 3 in tpk and 2 in tpk:
            F["gp_lag_z_i"] = tpk[3] - tpk[2]
        bid = {bn: b for b, bn in enumerate(BANDS)}

        def color(a, b, ph):
            ia, ib = bid[a], bid[b]
            if not (has_band_near(ia, ph) and has_band_near(ib, ph)):
                return np.nan
            return float(_asinh_mag(mu_at(ia, ph)) - _asinh_mag(mu_at(ib, ph)))

        for ph in COLOR_PHASES:
            for a, b in COLOR_PAIRS:
                F[f"gp_col_{a}{b}_p{ph:+d}".replace("+", "p").replace("-", "m")] = color(a, b, ph)
        for (a, b), ph in ((("g", "r"), 0), (("r", "i"), 0), (("g", "r"), 20), (("r", "i"), 20)):
            if has_band_near(bid[a], ph) and has_band_near(bid[b], ph):
                F[f"gp_ratio_{a}{b}_p{ph}"] = float(np.clip(mu_at(bid[a], ph) / max(mu_at(bid[b], ph), 0.02), -5, 20))
        for key, (a, b, p1, p2) in {"gp_dcol_gr_0_15": ("g", "r", 0, 15), "gp_dcol_gr_0_30": ("g", "r", 0, 30),
                                    "gp_dcol_ri_0_20": ("r", "i", 0, 20), "gp_dcol_ri_10_30": ("r", "i", 10, 30),
                                    "gp_dcol_iz_0_25": ("i", "z", 0, 25)}.items():
            c1, c2 = color(a, b, p1), color(a, b, p2)
            F[key] = c2 - c1 if np.isfinite(c1) and np.isfinite(c2) else np.nan
        for bn in ("i", "z"):
            b = bid[bn]
            if not (band == b).any() or not np.isfinite(F[f"gp_peak_{bn}"]) or F[f"gp_peak_{bn}"] <= 0.05:
                continue
            pk = F[f"gp_peak_{bn}"]
            if has_band_near(b, 25, 15) and has_band_near(b, 12, 15):
                F[f"gp_bump_{bn}_25_12"] = float(np.clip(mu_at(b, 25) / max(mu_at(b, 12), 0.02 * pk), -5, 10))
            if has_band_near(b, 30, 15) and has_band_near(b, 0, 15):
                F[f"gp_bump_{bn}_30_0"] = float(np.clip(mu_at(b, 30) / max(mu_at(b, 0), 0.02 * pk), -5, 10))
            if has_band_near(b, 20, 15):
                F[f"gp_curv_{bn}_10_20_30"] = float((mu_at(b, 30) - 2 * mu_at(b, 20) + mu_at(b, 10)) / pk)
                j0, j1 = int(12 - GRID_RANGE[0]), int(40 - GRID_RANGE[0])
                F[f"gp_maxslope_{bn}_12_40"] = float(np.max(np.diff(mu_grid[b, j0:j1 + 1])) / pk)
            if has_band_near(b, 40, 15):
                F[f"gp_frac_{bn}_p40"] = float(mu_at(b, 40) / pk)
        for bn in ("g", "r"):
            b = bid[bn]
            pk = F[f"gp_peak_{bn}"]
            if np.isfinite(pk) and pk > 0.05 and has_band_near(b, 30, 15):
                F[f"gp_frac_{bn}_p30"] = float(mu_at(b, 30) / pk)
        for b, bn in enumerate(BANDS):
            pk = F[f"gp_peak_{bn}"]
            if np.isfinite(pk):
                F[f"m_peak_{bn}"] = float(ZP - 2.5 * np.log10(max(pk * s, 1e-2)))
        mp = [F[f"m_peak_{bn}"] for bn in BANDS if np.isfinite(F[f"m_peak_{bn}"])]
        F["m_peak_min"] = float(min(mp)) if mp else np.nan

    # ---- Bazin (window around t0)
    bw_mask = (mjd >= t0 - 60) & (mjd <= t0 + 150)
    bz_t0 = {}
    for b, bn in enumerate(BANDS):
        m = bw_mask & (band == b)
        if m.sum() < 6 or (snr[m] > 3).sum() < 3:
            continue
        tb, yb, eb = mjd[m] - t0, y_all[m], e_all[m]
        A0 = float(np.max(yb))
        t_init = float(F[f"gp_tpeak_{bn}"]) if np.isfinite(F[f"gp_tpeak_{bn}"]) else float(tb[np.argmax(yb)])
        p = _bazin_fit(tb, yb, eb, t_init, A0)
        if p is None:
            continue
        A, tb0, tr, tf, c = p
        r = (bazin(tb, *p) - yb) / eb
        F[f"bz_trise_{bn}"], F[f"bz_tfall_{bn}"] = tr, tf
        F[f"bz_ratio_{bn}"] = tf / tr
        F[f"bz_c_{bn}"] = c / max(A0, 1e-3)
        F[f"bz_chi2nu_{bn}"] = float(np.sum(r ** 2) / max(len(r) - 5, 1))
        pw = (tb - tb0 >= 15) & (tb - tb0 <= 45)
        if pw.sum() >= 2:
            F[f"bz_excess_{bn}"] = float(np.mean(r[pw] ** 2))
            F[f"bz_excess_signed_{bn}"] = float(np.mean(r[pw]))
        bz_t0[b] = tb0
    mr, mi = bw_mask & (band == 1), bw_mask & (band == 2)
    if mr.sum() >= 5 and mi.sum() >= 5 and (snr[mr | mi] > 3).sum() >= 4:
        tb = [mjd[mr] - t0, mjd[mi] - t0]
        yb = [y_all[mr], y_all[mi]]
        eb = [e_all[mr], e_all[mi]]
        A0 = [float(np.max(yb[0])), float(np.max(yb[1]))]
        t_init = float(F["gp_tpeak_r"]) if np.isfinite(F["gp_tpeak_r"]) else 0.0
        p = _bazin_joint(tb, yb, eb, t_init, A0)
        if p is not None:
            tj, tr, tf = p[:3]
            rs = np.concatenate([(bazin(tb[k], p[3 + 2 * k], tj, tr, tf, p[4 + 2 * k]) - yb[k]) / eb[k] for k in range(2)])
            tt = np.concatenate(tb)
            F["bz_trise_ri"], F["bz_tfall_ri"], F["bz_ratio_ri"] = tr, tf, tf / tr
            F["bz_chi2nu_ri"] = float(np.sum(rs ** 2) / max(len(rs) - 7, 1))
            pw = (tt - tj >= 15) & (tt - tj <= 45)
            if pw.sum() >= 2:
                F["bz_excess_ri"] = float(np.mean(rs[pw] ** 2))
                F["bz_excess_signed_ri"] = float(np.mean(rs[pw]))
            F["bz_t0_minus_gp_t0"] = float(tj)
            F["bz_amp_ratio_ri"] = float(p[5] / max(p[3], 1e-3))

    # ---- impulse / spike
    fs = np.sort(flux)[::-1]
    eps = float(np.median(err))
    if n >= 3:
        F["imp_f1_f2"] = float(fs[0] / (max(fs[1], 0) + eps))
        F["imp_f1_f3"] = float(fs[0] / (max(fs[2], 0) + eps))
    pos = flux[flux > 0]
    if len(pos):
        F["imp_f1_medpos"] = float(fs[0] / (np.median(pos) + eps))
        night_all = np.floor(mjd + 0.5)
        pk_night = night_all[int(np.argmax(flux))]
        F["imp_peaknight_frac"] = float(np.clip(flux[night_all == pk_night], 0, None).sum() / pos.sum())
    bmax = int(band[int(np.argmax(flux))])
    fb = np.sort(flux[band == bmax])[::-1]
    if len(fb) >= 2:
        F["imp_f1_f2_band"] = float(fb[0] / (max(fb[1], 0) + eps))
    night = np.floor(mjd + 0.5)
    for thr, tag in ((5, "5"), (3, "3")):
        d = snr > thr
        F[f"n_snr_gt{tag}"] = int(d.sum())
        F[f"span_snr_gt{tag}"] = float(mjd[d].max() - mjd[d].min()) if d.sum() >= 1 else 0.0
        F[f"n_nights_snr_gt{tag}"] = int(len(np.unique(night[d])))
    un = np.unique(night)
    det_n = np.isin(un, np.unique(night[snr > 3]))
    run, best = 0, 0
    for v in det_n:
        run = run + 1 if v else 0
        best = max(best, run)
    F["max_consec_detect_nights"] = best
    if (snr > 3).any():
        d3 = night[snr > 3]
        in_span = (un >= d3.min()) & (un <= d3.max())
        F["frac_nights_detect_in_span"] = float(det_n[in_span].mean())
    dt = mjd - t0
    pre = dt[(dt < -1)]
    F["has_prepeak"] = float(np.any((dt >= -30) & (dt < -3) & (snr < 3)) or np.any((dt < -3) & (dt >= -30)))
    F["dt_prepeak_min"] = float(-pre.max()) if len(pre) else np.nan
    post = np.sort(dt[(dt >= 0) & (dt <= 60)])
    F["dt_postpeak_max"] = float(np.max(np.diff(np.concatenate([[0.0], post])))) if len(post) else np.nan
    F["n_obs_pm30"] = int(((dt >= -30) & (dt <= 30)).sum())
    oow = (dt < -30) | (dt > 100)
    F["oow_n"] = int(oow.sum())
    if oow.sum() >= 3:
        F["oow_chi2nu"] = float(np.mean(snr[oow] ** 2))
        F["oow_frac_abs_snr3"] = float(np.mean(np.abs(snr[oow]) > 3))
        F["oow_frac_neg_snr3"] = float(np.mean(snr[oow] < -3))
        F["oow_stetson_j"], F["oow_stetson_k"] = _stetson(flux[oow], err[oow], mjd[oow], band[oow])
    m = dt < -30
    if m.sum() >= 3:
        F["pre_chi2nu"] = float(np.mean(snr[m] ** 2))
    m = dt > 100
    if m.sum() >= 3:
        F["post_chi2nu"] = float(np.mean(snr[m] ** 2))
    F["all_frac_neg_snr3"] = float(np.mean(snr < -3))
    F["stetson_j_all"], F["stetson_k_all"] = _stetson(flux, err, mjd, band)
    w = np.clip(flux, 0, None) / err
    if w.sum() > 0:
        mu_t = float(np.sum(w * dt) / w.sum())
        sd = float(np.sqrt(np.sum(w * (dt - mu_t) ** 2) / w.sum()))
        F["tw_mean"], F["tw_std"] = mu_t, sd
        if sd > 0:
            F["tw_skew"] = float(np.sum(w * ((dt - mu_t) / sd) ** 3) / w.sum())
            F["tw_kurt"] = float(np.sum(w * ((dt - mu_t) / sd) ** 4) / w.sum())
    _fluxnorm_block(F, mjd, band, flux, err, snr, s, t0, t_obs_peak, oow)
    return np.array([F[k] for k in PHYSICS_NAMES], np.float32)


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan


def _fluxnorm_block(F, mjd, band, flux, err, snr, s, t0, t_obs_peak, oow):
    """Round 2 flux-normalized features (see :data:`FLUXNORM_NAMES`); ``F`` is updated in place."""
    fn = flux / s
    dt = mjd - t0
    pre, post = dt < -30, dt > 100
    if oow.sum() >= 3:
        fo = fn[oow]
        F["oow_rms_fn"], F["oow_min_fn"], F["oow_max_fn"] = _rms(fo), float(fo.min()), float(fo.max())
        F["oow_pos_neg"] = float((np.clip(fo, 0, None).sum() - np.clip(-fo, 0, None).sum()) / (np.abs(fo).sum() + 1e-9))
    if pre.sum() >= 3:
        F["pre_rms_fn"], F["pre_min_fn"] = _rms(fn[pre]), float(fn[pre].min())
    if post.sum() >= 3:
        F["post_rms_fn"] = _rms(fn[post])
        F["post_neg_frac"] = float(np.mean(fn[post] < 0))
    F["all_neg10"] = float(np.mean(fn < -0.10))
    F["all_neg05"] = float(np.mean(fn < -0.05))
    F["all_min_fn"] = float(fn.min())
    F["all_q10_fn"] = float(np.quantile(fn, 0.10))
    F["all_q05_fn"] = float(np.quantile(fn, 0.05))
    m = (dt >= 0) & (dt <= 80) & (flux > 0) & (snr > 2)
    if m.sum() >= 3 and np.ptp(dt[m]) >= 5:
        x, yy, w = dt[m], np.log10(fn[m]), snr[m] ** 2
        xm = np.sum(w * x) / w.sum()
        ym = np.sum(w * yy) / w.sum()
        den = np.sum(w * (x - xm) ** 2)
        if den > 0:
            F["post_logslope"] = float(np.sum(w * (x - xm) * (yy - ym)) / den)
    if np.isfinite(F["oow_chi2nu"]):
        F["oow_chi2_rel"] = float(F["oow_chi2nu"] / max(F["peak_snr_obs"], 1.0) ** 2)
    span = mjd[-1] - mjd[0]
    F["pk_rel_pos"] = float((t_obs_peak - mjd[0]) / span) if span > 0 else 0.5
    cnt = np.array([((band == b) & (snr > 3)).sum() for b in range(4)], float)
    if cnt.sum() > 0:
        q = cnt / cnt.sum()
        q = q[q > 0]
        F["band_det_ent"] = float(-(q * np.log(q)).sum() / np.log(4))
    else:
        F["band_det_ent"] = 0.0
    far = (dt < -35) | (dt > 60)
    F["far_max_fn"] = float(fn[far].max()) if far.any() else np.nan


def _limit_threads():
    """Called in every ``ProcessPoolExecutor`` worker: single-threaded BLAS (no thread thrashing)."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:  # pragma: no cover
        pass


def _worker(args):
    out = []
    for mjd, band, flux, err in args:
        with np.errstate(all="ignore"):
            out.append(physics_features(mjd, band, flux, err))
    return out


def physics_matrix(lcs, n_jobs: int | None = None, chunk: int = 64) -> np.ndarray:
    """Parallel (``ProcessPoolExecutor``) feature matrix ``[N, len(PHYSICS_NAMES)]``."""
    items = [(lc.mjd, lc.band, lc.flux, lc.fluxerr) for lc in lcs]
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    if n_jobs == 1 or len(items) <= chunk:
        return np.stack(_worker(items)) if items else np.zeros((0, len(PHYSICS_NAMES)), np.float32)
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    with ProcessPoolExecutor(n_jobs, initializer=_limit_threads) as ex:
        res = list(ex.map(_worker, chunks))
    return np.stack([r for c in res for r in c]).astype(np.float32)


def cached_physics(lcs, ids, cache_path: str | os.PathLike, id_col: str = "snid", n_jobs: int | None = None,
                   verbose: bool = True) -> pd.DataFrame:
    """Per-ID cache (``FEATURE_VERSION``-tagged parquet); only missing IDs are computed."""
    cache_path = Path(cache_path)
    ids = np.asarray(ids, np.int64)
    have = pd.DataFrame()
    if cache_path.exists():
        have = pd.read_parquet(cache_path)
        if have.get("feature_version", pd.Series(dtype=str)).astype(str).ne(FEATURE_VERSION).any() or \
                list(have.columns[2:]) != list(PHYSICS_NAMES):
            have = pd.DataFrame()
    done = set(have[id_col].tolist()) if len(have) else set()
    todo = [i for i, x in enumerate(ids) if int(x) not in done]
    if todo:
        if verbose:
            print(f"[physics] computing {len(todo)} light curves ({cache_path.name})", flush=True)
        X = physics_matrix([lcs[i] for i in todo], n_jobs)
        new = pd.DataFrame(X, columns=list(PHYSICS_NAMES))
        new.insert(0, "feature_version", FEATURE_VERSION)
        new.insert(0, id_col, ids[todo])
        have = pd.concat([have, new], ignore_index=True) if len(have) else new
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        have.to_parquet(cache_path, index=False)
    return have.set_index(id_col).loc[ids].reset_index()


# --------------------------------------------------------------------------------------------
# Host features (phot_all)
# --------------------------------------------------------------------------------------------
HOST_FEATURE_NAMES: tuple[str, ...] = (
    "hostgal_nmatch", "hostgal_nmatch2", "host_is_hostless", "hostgal_ddlr", "host_log1p_ddlr", "hostgal_snsep",
    "host_log1p_snsep", "host_is_nuclear", "hostgal_ddlr_missing", "hostgal_mag_missing",
    "hostgal_mag_g", "hostgal_mag_r", "hostgal_mag_i", "hostgal_mag_z",
    "host_g_minus_r", "host_r_minus_i", "host_i_minus_z", "host_g_minus_i", "host_g_minus_z",
    "delta_m_host_g", "delta_m_host_r", "delta_m_host_i", "delta_m_host_z", "delta_m_host_peak",
    "host_asinh_sb_g", "host_asinh_sb_r", "host_asinh_sb_i", "host_asinh_sb_z",
    "host_sb_g_minus_r", "host_sb_r_minus_i", "host_sb_i_minus_z", "host_sb_to_peak_r",
    "hostgal2_ddlr", "hostgal2_present", "hostgal_magerr_r",
)
#: Subset whose distribution is reproduced by the DES SNANA HOSTLIB simulations (no NMATCH > 1,
#: no second host, no magerr in sims) — used whenever sims enter the training set.
HOST_SIM_COMPATIBLE: tuple[str, ...] = tuple(c for c in HOST_FEATURE_NAMES if c not in (
    "hostgal_nmatch", "hostgal_nmatch2", "hostgal2_ddlr", "hostgal2_present", "hostgal_magerr_r"))


def host_features(rows: pd.DataFrame, phys: pd.DataFrame) -> pd.DataFrame:
    """Photometric host imaging + SN–host contrast (``rows`` and ``phys`` row-aligned)."""
    g = lambda c: rows[c].to_numpy(np.float64) if c in rows else np.full(len(rows), np.nan)  # noqa: E731
    out = pd.DataFrame(index=range(len(rows)))
    nm = g("hostgal_nmatch")
    out["hostgal_nmatch"] = nm
    out["hostgal_nmatch2"] = g("hostgal_nmatch2")
    out["host_is_hostless"] = (np.nan_to_num(nm, nan=0) <= 0).astype(float)
    dd, ss = g("hostgal_ddlr"), g("hostgal_snsep")
    out["hostgal_ddlr"], out["host_log1p_ddlr"] = dd, np.log1p(dd)
    out["hostgal_snsep"], out["host_log1p_snsep"] = ss, np.log1p(ss)
    out["host_is_nuclear"] = np.where(np.isfinite(dd), (dd < 0.3).astype(float), np.nan)
    out["hostgal_ddlr_missing"] = (~np.isfinite(dd)).astype(float)
    mags = {b: g(f"hostgal_mag_{b}") for b in BANDS}
    out["hostgal_mag_missing"] = (~np.isfinite(np.stack(list(mags.values()), 1)).any(1)).astype(float)
    for b in BANDS:
        out[f"hostgal_mag_{b}"] = mags[b]
    out["host_g_minus_r"] = mags["g"] - mags["r"]
    out["host_r_minus_i"] = mags["r"] - mags["i"]
    out["host_i_minus_z"] = mags["i"] - mags["z"]
    out["host_g_minus_i"] = mags["g"] - mags["i"]
    out["host_g_minus_z"] = mags["g"] - mags["z"]
    for b in BANDS:
        out[f"delta_m_host_{b}"] = phys[f"m_peak_{b}"].to_numpy(np.float64) - mags[b]
    dm = np.stack([out[f"delta_m_host_{b}"].to_numpy() for b in BANDS], 1)
    out["delta_m_host_peak"] = np.where(np.isfinite(dm).any(1), np.min(np.where(np.isfinite(dm), dm, np.inf), 1), np.nan)
    sb = {b: g(f"hostgal_sb_fluxcal_{b}") for b in BANDS}
    for b in BANDS:
        out[f"host_asinh_sb_{b}"] = np.arcsinh(sb[b] / 10.0)
    out["host_sb_g_minus_r"] = out["host_asinh_sb_g"] - out["host_asinh_sb_r"]
    out["host_sb_r_minus_i"] = out["host_asinh_sb_r"] - out["host_asinh_sb_i"]
    out["host_sb_i_minus_z"] = out["host_asinh_sb_i"] - out["host_asinh_sb_z"]
    pk_r = 10 ** phys["log10_s_peak"].to_numpy(np.float64) * phys["gp_peak_r"].to_numpy(np.float64)
    out["host_sb_to_peak_r"] = np.arcsinh(sb["r"] / np.maximum(np.abs(pk_r), 1.0))
    out["hostgal2_ddlr"] = g("hostgal2_ddlr")
    out["hostgal2_present"] = np.isfinite(g("hostgal2_ddlr")).astype(float)
    out["hostgal_magerr_r"] = g("hostgal_magerr_r")
    out = out[list(HOST_FEATURE_NAMES)]
    with np.errstate(all="ignore"):
        out = out.replace([np.inf, -np.inf], np.nan)
    return out.astype(np.float32)


# --------------------------------------------------------------------------------------------
# Round 2: GP grid exporter for GP-ResNet1D
# --------------------------------------------------------------------------------------------
GRID_VERSION = "gpgrid-r2.0"
#: Cached phase grid: Δt ∈ [-34, +94] d in 2-d steps (65 points). The model sees the central 61
#: points (Δt ∈ [-30, +90]); the ±2-index margin implements ±4 d phase-shift jitter.
GRID_PHASES = np.arange(-34.0, 94.0 + 1e-9, 2.0)
GRID_CROP = 2
GRID_CHANNELS = ("mu_g", "mu_r", "mu_i", "mu_z", "sd_g", "sd_r", "sd_i", "sd_z", "log10_s_peak", "oow_rms_fn")
GRID_UNKNOWN_SD = 2.0


def gp_grid(mjd, band, flux, fluxerr) -> np.ndarray:
    """``[10, 65]`` GP posterior mean/σ (units of ``s_peak``) on :data:`GRID_PHASES` around the GP
    global peak ``t0`` + constant ``log10(s_peak) - 2`` and ``oow_rms_fn`` channels."""
    G = np.zeros((len(GRID_CHANNELS), len(GRID_PHASES)), np.float32)
    G[4:8] = GRID_UNKNOWN_SD
    mjd = np.asarray(mjd, np.float64)
    if len(mjd) == 0:
        return G
    band = np.asarray(band, np.int64)
    flux = np.asarray(flux, np.float64)
    err = np.asarray(fluxerr, np.float64)
    order = np.argsort(mjd, kind="mergesort")
    mjd, band, flux, err = mjd[order], band[order], flux[order], err[order]
    snr = flux / err
    ipk = int(np.argmax(np.where(snr > 3, flux, -np.inf))) if (snr > 3).any() else int(np.argmax(snr))
    t_obs_peak = mjd[ipk]
    s = max(float(flux[ipk]), 3.0 * float(np.median(err)), 1e-2)
    G[8] = np.log10(s) - 2.0
    win = (mjd >= t_obs_peak + GP_WINDOW[0]) & (mjd <= t_obs_peak + GP_WINDOW[1])
    tw, bw, yw, ew = mjd[win], band[win], flux[win] / s, err[win] / s
    st = gp_fit(tw - t_obs_peak, LAMBDA_EFF[bw], yw, ew) if len(tw) >= 5 else None
    t0 = t_obs_peak
    if st is not None:
        lo_c, hi_c = tw.min() - t_obs_peak, tw.max() - t_obs_peak
        cg = np.arange(max(lo_c, -100.0), min(hi_c, 150.0) + 1.0, 1.0)
        if len(cg) < 2:
            cg = np.array([0.0, 1.0])
        tot = sum(gp_predict(st, cg, np.full(len(cg), LAMBDA_EFF[b])) for b in range(4))
        t0 = t_obs_peak + float(cg[int(np.argmax(tot))])
        gt = GRID_PHASES + (t0 - t_obs_peak)
        for b in range(4):
            mu, sd = gp_predict(st, gt, np.full(len(gt), LAMBDA_EFF[b]), return_std=True)
            G[b] = np.clip(mu, -2.0, 5.0)
            G[4 + b] = np.clip(sd, 0.0, GRID_UNKNOWN_SD)
    dt = mjd - t0
    oow = (dt < -30) | (dt > 100)
    if oow.sum() >= 3:
        G[9] = np.clip(_rms(flux[oow] / s), 0, 5)
    return G


def _grid_worker(args):
    out = []
    for mjd, band, flux, err in args:
        with np.errstate(all="ignore"):
            out.append(gp_grid(mjd, band, flux, err))
    return out


def gp_grid_matrix(lcs, n_jobs: int | None = None, chunk: int = 64) -> np.ndarray:
    """Parallel ``[N, 10, 65]`` GP grids (see :func:`gp_grid`)."""
    items = [(lc.mjd, lc.band, lc.flux, lc.fluxerr) for lc in lcs]
    if not items:
        return np.zeros((0, len(GRID_CHANNELS), len(GRID_PHASES)), np.float32)
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    if n_jobs == 1 or len(items) <= chunk:
        return np.stack(_grid_worker(items))
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    with ProcessPoolExecutor(n_jobs, initializer=_limit_threads) as ex:
        res = list(ex.map(_grid_worker, chunks))
    return np.stack([r for c in res for r in c]).astype(np.float32)


def cached_gp_grid(lcs, ids, cache_path: str | os.PathLike, n_jobs: int | None = None, verbose: bool = True) -> np.ndarray:
    """Per-ID ``.npz`` cache of :func:`gp_grid` (``GRID_VERSION``-tagged); returns rows aligned to ``ids``."""
    cache_path = Path(cache_path)
    ids = np.asarray(ids, np.int64)
    have_ids, have_G = np.zeros(0, np.int64), np.zeros((0, len(GRID_CHANNELS), len(GRID_PHASES)), np.float32)
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        if str(z["version"]) == GRID_VERSION:
            have_ids, have_G = z["ids"], z["grid"]
    pos = {int(i): j for j, i in enumerate(have_ids)}
    todo = [i for i, x in enumerate(ids) if int(x) not in pos]
    if todo:
        if verbose:
            print(f"[gp_grid] computing {len(todo)} light curves ({cache_path.name})", flush=True)
        newG = gp_grid_matrix([lcs[i] for i in todo], n_jobs)
        have_ids = np.concatenate([have_ids, ids[todo]])
        have_G = np.concatenate([have_G, newG])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, ids=have_ids, grid=have_G, version=np.array(GRID_VERSION))
        pos = {int(i): j for j, i in enumerate(have_ids)}
    return have_G[[pos[int(x)] for x in ids]]
