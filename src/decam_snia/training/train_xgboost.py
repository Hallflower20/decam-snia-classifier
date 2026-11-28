"""XGBoost training helpers: feature ladders, OOF Train metrics, calibration and final fits.

Feature-set ladder (all on identical splits)::

    z_only              z                                   (64)
    z_plus_gobs         [z | g_obs]                         (76)   ← headline hybrid
    z_plus_gobs_unc     [z | g_obs | σ_z | r_recon]         (141)
    z_plus_tabular      [z | f_tab]                         (92)
    z_plus_gobs_hostz   [z | g_obs | host-z context]        (80)   ← isolated phot_plus_hostz ablation
    tabular             f_tab                               (28)   ← Model 7
"""

from __future__ import annotations

import numpy as np

from decam_snia.config import XGBConfig
from decam_snia.features.tabular_features import GOBS_NAMES, HOSTZ_FEATURE_NAMES, TABULAR_NAMES, validate_model_inputs
from decam_snia.models.xgboost_hybrid import XGBoostClassifierWrapper

Z_NAMES = tuple(f"z{i:02d}" for i in range(64))
SZ_NAMES = tuple(f"sigma_z{i:02d}" for i in range(64))


def feature_names(kind: str) -> list[str]:
    names = {
        "z_only": Z_NAMES,
        "z_plus_gobs": Z_NAMES + GOBS_NAMES,
        "z_plus_gobs_unc": Z_NAMES + GOBS_NAMES + SZ_NAMES + ("recon_err",),
        "z_plus_tabular": Z_NAMES + TABULAR_NAMES,
        "z_plus_gobs_hostz": Z_NAMES + GOBS_NAMES + HOSTZ_FEATURE_NAMES,
        "tabular": TABULAR_NAMES,
        "tabular_hostz": TABULAR_NAMES + HOSTZ_FEATURE_NAMES,
        "gobs": GOBS_NAMES,
    }[kind]
    regime = "phot_plus_hostz" if "hostz" in kind else "phot_only"
    return validate_model_inputs(list(names), regime)


def host_matrix_xgb(rows, dropout_rng: np.random.Generator | None = None, p_drop: float = 0.0) -> np.ndarray:
    """Host context for XGBoost with native NaN (and optional train-time redshift dropout)."""
    z = rows["hostgal_specz"].to_numpy(np.float64).copy()
    ze = rows["hostgal_specz_err"].to_numpy(np.float64).copy()
    miss = ~np.isfinite(z)
    if dropout_rng is not None and p_drop > 0:
        miss = miss | (dropout_rng.random(len(z)) < p_drop)
    z[miss] = np.nan
    ze[miss] = np.nan
    return np.stack([z, ze, miss.astype(float), rows["mwebv"].to_numpy(np.float64)], 1).astype(np.float32)


def assemble(kind: str, z=None, gobs=None, sigma_z=None, recon=None, tab=None, host=None) -> np.ndarray:
    parts = {
        "z_only": [z], "z_plus_gobs": [z, gobs], "z_plus_gobs_unc": [z, gobs, sigma_z, None if recon is None else recon[:, None]],
        "z_plus_tabular": [z, tab], "z_plus_gobs_hostz": [z, gobs, host], "tabular": [tab],
        "tabular_hostz": [tab, host], "gobs": [gobs],
    }[kind]
    X = np.concatenate([np.asarray(p, np.float32) for p in parts], 1)
    assert X.shape[1] == len(feature_names(kind)), (kind, X.shape)
    return X


def fit_xgb(X_tr, y_tr, X_val, y_val, names, num_classes: int = 2, w_tr=None, cfg: XGBConfig | None = None,
            seed: int = 42, y_val_cal=None, X_val_cal=None) -> XGBoostClassifierWrapper:
    """Fit with Val early stopping, then Platt/isotonic calibration on the (binary) spectroscopic Val."""
    m = XGBoostClassifierWrapper(num_classes, cfg, names, seed,
                                 scale_pos_weight="auto" if w_tr is None else None)
    m.fit(X_tr, y_tr, X_val, y_val, sample_weight=w_tr)
    m.fit_calibration(X_val if X_val_cal is None else X_val_cal, y_val if y_val_cal is None else y_val_cal)
    return m


def oof_xgb(X_tr, y_tr, folds, X_val, y_val, names, cfg: XGBConfig | None = None, seed: int = 42) -> np.ndarray:
    """5-fold OOF Train predictions (each fold model trained on 4/5 of Train, early-stopped on Val)."""
    out = np.full(len(y_tr), np.nan)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        m = XGBoostClassifierWrapper(2, cfg, names, seed)
        m.fit(X_tr[tr], y_tr[tr], X_val, y_val)
        out[te] = m.predict_ia(X_tr[te])
    return out
