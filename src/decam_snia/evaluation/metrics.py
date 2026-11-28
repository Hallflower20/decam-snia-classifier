"""Classification, cosmology operating-point and calibration metrics + stratified bootstrap CIs."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

HEADLINE_METRICS = ("roc_auc", "pr_auc", "purity_at_eff90", "purity_at_eff95", "f1_tau05", "f1_tau_star",
                    "purity_tau_star", "efficiency_tau_star", "brier", "ece")


def _valid(y, p):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, np.float64)
    k = np.isfinite(p)
    return y[k], p[k]


def roc_auc(y, p) -> float:
    y, p = _valid(y, p)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def pr_auc(y, p) -> float:
    y, p = _valid(y, p)
    return float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")


def confusion_at(y, p, tau: float) -> tuple[int, int, int, int]:
    y, p = _valid(y, p)
    pred = p >= tau
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    return tp, fp, fn, tn


def purity_efficiency_f1(y, p, tau: float = 0.5) -> dict:
    tp, fp, fn, _ = confusion_at(y, p, tau)
    pur = tp / (tp + fp) if tp + fp else float("nan")
    eff = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"purity": pur, "efficiency": eff, "f1": f1}


def purity_at_efficiency(y, p, eff: float = 0.9) -> float:
    """Interpolated precision: max purity over thresholds achieving efficiency >= ``eff``."""
    y, p = _valid(y, p)
    if y.sum() == 0:
        return float("nan")
    prec, rec, _ = precision_recall_curve(y, p)
    ok = rec >= eff - 1e-12
    return float(prec[ok].max()) if ok.any() else float("nan")


def tune_threshold_f1(y, p) -> float:
    """Threshold maximizing F1 (to be called on the **Val** split only)."""
    y, p = _valid(y, p)
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    k = int(np.nanargmax(f1[:-1])) if len(thr) else 0
    return float(thr[k]) if len(thr) else 0.5


def brier(y, p) -> float:
    y, p = _valid(y, p)
    return float(np.mean((p - y) ** 2))


def reliability_curve(y, p, n_bins: int = 10) -> dict:
    y, p = _valid(y, p)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="left") - 1, 0, n_bins - 1)  # bins (lo, hi]
    conf, acc, cnt = np.full(n_bins, np.nan), np.full(n_bins, np.nan), np.zeros(n_bins, int)
    for b in range(n_bins):
        m = idx == b
        cnt[b] = m.sum()
        if cnt[b]:
            conf[b], acc[b] = p[m].mean(), y[m].mean()
    return {"edges": edges, "confidence": conf, "accuracy": acc, "count": cnt}


def ece(y, p, n_bins: int = 10) -> float:
    r = reliability_curve(y, p, n_bins)
    n = r["count"].sum()
    m = r["count"] > 0
    return float(np.sum(r["count"][m] / n * np.abs(r["accuracy"][m] - r["confidence"][m])))


def binary_metrics(y, p, tau_star: float | None = None, n_bins: int = 10) -> dict:
    """All headline metrics. ``tau_star`` must come from the Val split (defaults to 0.5)."""
    y, p = _valid(y, p)
    tau_star = 0.5 if tau_star is None else float(tau_star)
    a = purity_efficiency_f1(y, p, 0.5)
    b = purity_efficiency_f1(y, p, tau_star)
    return {
        "n": int(len(y)), "n_pos": int(y.sum()),
        "roc_auc": roc_auc(y, p), "pr_auc": pr_auc(y, p),
        "purity_tau05": a["purity"], "efficiency_tau05": a["efficiency"], "f1_tau05": a["f1"],
        "tau_star": tau_star,
        "purity_tau_star": b["purity"], "efficiency_tau_star": b["efficiency"], "f1_tau_star": b["f1"],
        "purity_at_eff90": purity_at_efficiency(y, p, 0.90),
        "purity_at_eff95": purity_at_efficiency(y, p, 0.95),
        "brier": brier(y, p), "ece": ece(y, p, n_bins),
    }


def bootstrap_ci(y, p, tau_star: float | None = None, n_boot: int = 1000, ci: float = 0.95, seed: int = 42,
                 metrics=HEADLINE_METRICS) -> dict:
    """Stratified percentile bootstrap (resample positives and negatives separately, fixed seed)."""
    y, p = _valid(y, p)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        r = binary_metrics(y[idx], p[idx], tau_star)
        for m in metrics:
            draws[m].append(r[m])
    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return {m: (float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))) for m, v in draws.items()}


def paired_bootstrap_delta_auc(y, p_a, p_b, n_boot: int = 2000, ci: float = 0.95, seed: int = 42) -> dict:
    """Paired stratified bootstrap for ``ROC-AUC(A) - ROC-AUC(B)`` on common finite SNIDs."""
    y = np.asarray(y).astype(int)
    pa = np.asarray(p_a, np.float64)
    pb = np.asarray(p_b, np.float64)
    k = np.isfinite(pa) & np.isfinite(pb)
    yy, pa, pb = y[k], pa[k], pb[k]
    if len(np.unique(yy)) < 2:
        return {"n": int(len(yy)), "delta": float("nan"), "lo": float("nan"), "hi": float("nan")}
    delta = roc_auc(yy, pa) - roc_auc(yy, pb)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(yy == 1), np.flatnonzero(yy == 0)
    diffs = [
        roc_auc(yy[idx], pa[idx]) - roc_auc(yy[idx], pb[idx])
        for idx in (
            np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
            for _ in range(n_boot)
        )
    ]
    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return {"n": int(len(yy)), "delta": float(delta),
            "lo": float(np.nanpercentile(diffs, lo)), "hi": float(np.nanpercentile(diffs, hi))}


def multiclass_macro_f1(y, p_mat) -> dict:
    from sklearn.metrics import confusion_matrix, f1_score

    pred = np.asarray(p_mat).argmax(1)
    return {"macro_f1": float(f1_score(y, pred, average="macro")),
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}
