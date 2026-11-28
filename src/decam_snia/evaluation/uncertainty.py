"""Predictive uncertainty: MC mean/std, total entropy, epistemic BALD mutual information, OOD AUROC.

For ``T`` stochastic draws ``p^(t)`` (shape ``[T, N, C]``):

* ``H(p̄) = -Σ_c p̄_c ln p̄_c``                (total predictive entropy)
* ``MI  = H(p̄) - (1/T) Σ_t H(p^(t))``        (BALD, epistemic; ≥ 0 by concavity of H)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

OOD_GROUPS = ("AGN", "SLSN", "TDE", "M-Star")
EPS = 1e-12


def as_two_class(samples: np.ndarray) -> np.ndarray:
    s = np.asarray(samples, np.float64)
    if s.ndim == 2:  # [T, N] of P(Ia)
        s = np.stack([1 - s, s], -1)
    return s


def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    p = np.asarray(p, np.float64)
    return -(p * np.log(p + EPS)).sum(axis)


def bald_mutual_information(samples: np.ndarray) -> np.ndarray:
    s = as_two_class(samples)
    return np.clip(entropy(s.mean(0)) - entropy(s).mean(0), 0.0, None)


def predictive_stats(samples: np.ndarray) -> dict:
    """``samples [T, N, C]`` or ``[T, N]`` (P(Ia)) → dict of per-object arrays."""
    s = as_two_class(samples)
    mean = s.mean(0)
    ia = s[..., 1:].sum(-1) if s.shape[-1] > 2 else s[..., 1]
    return {"p_mean": ia.mean(0), "p_std": ia.std(0), "entropy": entropy(mean),
            "mi": bald_mutual_information(s)}


def ood_auroc(score: np.ndarray, is_ood: np.ndarray) -> float:
    """AUROC for separating OOD (positive) from in-distribution objects using ``score``."""
    score, is_ood = np.asarray(score, float), np.asarray(is_ood, bool)
    k = np.isfinite(score)
    if len(np.unique(is_ood[k])) < 2:
        return float("nan")
    return float(roc_auc_score(is_ood[k], score[k]))
