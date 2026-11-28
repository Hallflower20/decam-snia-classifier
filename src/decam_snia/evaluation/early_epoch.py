"""Strict zero-future-leakage early-epoch (partial light-curve) evaluation.

Two horizon families:

* **causal**: ``mjd <= mjd_anchor_causal + Δ`` for ``Δ ∈ {3, 7, 14, 30}`` d – the anchor is the
  DES trigger / first detection (available in real time).
* **peak-relative**: ``mjd <= t_peak + Δ`` for ``Δ ∈ {0, +5, +15}`` d with ``t_peak = peak_mjd``
  (fallback ``peak_mjd_flux``). ``t_peak`` only defines *where* to cut (it is never a model input).

For every horizon the light curve is truncated **first** and every normalization / pivot /
``g_obs`` / tabular feature is recomputed from the prefix only (models receive the truncated
:class:`~decam_snia.data.store.LightCurve`). Objects with fewer than ``min_epochs`` surviving epochs
are counted as *not yet triggered* and reported via ``n_active`` / ``frac_active``.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from decam_snia.data.store import LightCurve, LightCurveStore
from decam_snia.evaluation.metrics import binary_metrics


def truncate_lightcurve(lc: LightCurve, cutoff_mjd: float) -> LightCurve:
    return lc.truncate(cutoff_mjd)


def reference_epochs(cat: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "anchor":
        return cat["mjd_anchor_causal"].to_numpy(np.float64)
    if mode == "peak":
        pk = cat["peak_mjd"].to_numpy(np.float64)
        return np.where(np.isfinite(pk), pk, cat["peak_mjd_flux"].to_numpy(np.float64))
    raise ValueError(mode)


def horizons(anchor_days=(3.0, 7.0, 14.0, 30.0), peak_days=(0.0, 5.0, 15.0)) -> list[tuple[str, float]]:
    return [("anchor", float(d)) for d in anchor_days] + [("peak", float(d)) for d in peak_days] + [("full", np.inf)]


def truncated_lightcurves(store: LightCurveStore, cat: pd.DataFrame, mode: str, delta: float) -> list[LightCurve]:
    if mode == "full":
        return [store.get(s) for s in cat["snid"]]
    ref = reference_epochs(cat, mode)
    return [store.get(s, r + delta) for s, r in zip(cat["snid"], ref)]


def evaluate_early_epoch(predict_fn: Callable[[Sequence[LightCurve]], np.ndarray], store: LightCurveStore,
                         cat: pd.DataFrame, y: np.ndarray, tau_star: float = 0.5, min_epochs: int = 2,
                         hz: list[tuple[str, float]] | None = None) -> pd.DataFrame:
    """Run ``predict_fn`` on prefix-truncated light curves for every horizon → tidy metrics table."""
    hz = hz or horizons()
    rows = []
    for mode, delta in hz:
        lcs = truncated_lightcurves(store, cat, mode, delta)
        n_ep = np.array([len(lc) for lc in lcs])
        act = n_ep >= min_epochs
        p = np.full(len(lcs), np.nan)
        if act.any():
            p[act] = predict_fn([lc for lc, a in zip(lcs, act) if a])
        m = binary_metrics(y[act], p[act], tau_star) if act.sum() > 1 and len(np.unique(y[act])) == 2 else {}
        rows.append({"mode": mode, "delta_days": delta, "n_total": int(len(lcs)), "n_active": int(act.sum()),
                     "frac_active": float(act.mean()), "median_epochs": float(np.median(n_ep[act])) if act.any() else 0,
                     **{k: m.get(k, np.nan) for k in ("roc_auc", "pr_auc", "purity_at_eff90", "f1_tau_star", "brier")}})
    return pd.DataFrame(rows)
