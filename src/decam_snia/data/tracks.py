"""Experimental-track masks and Track B confidence weights (ARCHITECTURE §3.3).

* **Track A** (headline): ``split == s & has_valid_lc & (is_spec_ia | is_spec_non_ia)`` with
  ``y = is_spec_ia``. Excludes every ``SNTYPE == 0`` (untyped) and ``SNTYPE ∈ {5, 101}`` (ambiguous) row.
* **Track B** Train: spectroscopic rows (w = 1) + photometric Class 1 / untyped Class 0 rows with
  ``PROB_SNN``-confidence weights; ambiguous ``SNI`` / ``SNIa?`` rows are excluded from training so
  they remain a clean diagnostic. Track B is always *evaluated* on the Track A spectroscopic masks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def spec_mask(cat: pd.DataFrame) -> pd.Series:
    return cat["has_valid_lc"] & (cat["is_spec_ia"] | cat["is_spec_non_ia"])


def track_a_mask(cat: pd.DataFrame, split: str) -> pd.Series:
    return (cat["split"] == split) & spec_mask(cat)


def track_a_frame(cat: pd.DataFrame, split: str) -> pd.DataFrame:
    df = cat[track_a_mask(cat, split)].copy()
    df["y"] = df["is_spec_ia"].astype(int)
    return df


def ambiguous_snia_frame(cat: pd.DataFrame) -> pd.DataFrame:
    """The 59 ``SNIa?`` (SNTYPE 101) objects used as an astrophysics scoring diagnostic."""
    return cat[(cat["sntype"] == 101) & cat["has_valid_lc"]].copy()


def track_b_frame(cat: pd.DataFrame, split: str = "train", label_col: str = "label", w_phot: float = 0.5,
                  w_phot0: float = 0.25) -> pd.DataFrame:
    """Rows + targets + confidence weights for Track B (binary ``y_bin`` and 3-class ``y3``)."""
    df = cat[(cat["split"] == split) & cat["has_valid_lc"] & ~cat["is_ambiguous_spec"]].copy()
    lab = df[label_col].astype(int).to_numpy()
    spec = (df["is_spec_ia"] | df["is_spec_non_ia"]).to_numpy()
    p = df["prob_snn_main"].to_numpy(np.float64)
    w = np.ones(len(df))
    c1 = (lab == 1) & ~spec
    w[c1] = w_phot * np.clip(2 * (np.nan_to_num(p[c1], nan=0.5) - 0.5), 0.2, 1.0)
    c0 = (lab == 0) & ~spec
    w0 = np.where(np.isfinite(p[c0]), np.clip(2 * (0.5 - np.nan_to_num(p[c0], nan=0.5)), 0.1, 1.0), 0.1)
    w[c0] = w_phot0 * w0
    df["weight"] = w
    df["y3"] = lab
    df["y_bin"] = (lab >= 1).astype(int)
    return df


def class_balanced(weights: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rescale sample weights so each class carries equal total weight."""
    w = np.asarray(weights, float).copy()
    classes = np.unique(y)
    tot = w.sum()
    for c in classes:
        m = y == c
        w[m] *= tot / (len(classes) * w[m].sum())
    return w
