"""Matplotlib/Seaborn visualizers shared by scripts and notebooks.

All functions take an optional ``ax`` and return the figure/axes so notebooks can compose them.
Colors: one fixed hue per DECam band and a fixed categorical palette for model families.
"""

from __future__ import annotations

from typing import Sequence

import matplotlib

if matplotlib.get_backend().lower() not in ("module://matplotlib_inline.backend_inline", "inline"):
    try:  # headless scripts
        import os

        if not os.environ.get("DISPLAY") and "ipykernel" not in __import__("sys").modules:
            matplotlib.use("Agg")
    except Exception:  # pragma: no cover
        pass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from decam_snia.evaluation.metrics import reliability_curve

BAND_NAMES = ("g", "r", "i", "z")
BAND_COLORS = {0: "#2a9d8f", 1: "#e76f51", 2: "#9b2226", 3: "#3d405b"}
MODEL_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
                "#bcbd22", "#17becf"]


def model_style(j: int) -> dict:
    """Colour + line style for the j-th model; the palette repeats with dashed lines beyond 10 models."""
    return {"color": MODEL_COLORS[j % len(MODEL_COLORS)], "ls": "-" if j < len(MODEL_COLORS) else "--"}


GROUP_ORDER = ("SNIa", "SNIa-pec", "CC_II", "CC_Ibc", "SLSN", "AGN", "TDE", "M-Star", "SNIa_uncertain", "Untyped")


def set_style() -> None:
    import seaborn as sns

    sns.set_theme(context="notebook", style="whitegrid", font_scale=0.95)
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "axes.titleweight": "bold"})


def _ax(ax, figsize=(6, 4)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    return ax.figure, ax


# --------------------------------------------------------------------------------------------- light curves
def plot_lightcurve(lc, ax=None, title: str | None = None, t0: float | None = None, show_err: bool = True,
                    normalize: str | None = None, markersize: float = 4):
    """Multi-band ``griz`` light curve. ``normalize``: None | 'cosmo_quantile' | 'asinh'."""
    from decam_snia.features.normalization import lc_scale

    fig, ax = _ax(ax, (6.5, 3.6))
    t0 = lc.mjd.min() if t0 is None else t0
    f, e = lc.flux.astype(float), lc.fluxerr.astype(float)
    ylabel = "FLUXCAL"
    if normalize == "cosmo_quantile":
        s = lc_scale(f, e)
        f, e, ylabel = f / s, e / s, "FLUXCAL / s_lc (q99)"
    elif normalize == "asinh":
        s = lc_scale(f, e)
        f, e, ylabel = np.arcsinh(f / (0.05 * s)), None, "asinh(FLUXCAL / 0.05 s_lc)"
    for b in range(4):
        m = lc.band == b
        if not m.any():
            continue
        if show_err and e is not None:
            ax.errorbar(lc.mjd[m] - t0, f[m], yerr=e[m], fmt="o", ms=markersize, color=BAND_COLORS[b], label=BAND_NAMES[b],
                        alpha=0.8, elinewidth=0.8, capsize=0)
        else:
            ax.plot(lc.mjd[m] - t0, f[m], "o", ms=markersize, color=BAND_COLORS[b], label=BAND_NAMES[b], alpha=0.8)
    ax.axhline(0, color="k", lw=0.6, alpha=0.5)
    ax.set_xlabel("MJD − t0 [d]")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    return fig, ax


def lightcurve_gallery(store, cat: pd.DataFrame, groups: dict[str, Sequence[int]], ncols: int = 3, t_ref: str = "peak"):
    n = sum(len(v) for v in groups.values())
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.2 * nrows), squeeze=False)
    k = 0
    c = cat.set_index("snid")
    for name, snids in groups.items():
        for s in snids:
            ax = axes.flat[k]
            lc = store.get(s)
            pk = c.loc[s, "peak_mjd"] if np.isfinite(c.loc[s, "peak_mjd"]) else c.loc[s, "peak_mjd_flux"]
            plot_lightcurve(lc, ax, f"{name} — SNID {s} ({c.loc[s, 'field']})", t0=pk)
            ax.set_xlim(-60, 120)
            k += 1
    for ax in axes.flat[k:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------------- curves
def plot_roc_pr(y, preds: dict[str, np.ndarray], axes=None, title_suffix: str = ""):
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4) if len(preds) <= 10 else (12.5, 5.2))
    fig = axes[0].figure
    for j, (name, p) in enumerate(preds.items()):
        k = np.isfinite(p)
        fpr, tpr, _ = roc_curve(y[k], p[k])
        pr, rc, _ = precision_recall_curve(y[k], p[k])
        st = model_style(j)
        from sklearn.metrics import auc, average_precision_score

        axes[0].plot(fpr, tpr, lw=1.6, label=f"{name} ({auc(fpr, tpr):.3f})", **st)
        axes[1].step(rc, pr, where="post", lw=1.6, label=f"{name} ({average_precision_score(y[k], p[k]):.3f})", **st)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(xlabel="False positive rate (Non-Ia contamination)", ylabel="Efficiency (TPR)", title=f"ROC{title_suffix}")
    axes[1].axhline(np.mean(y), color="k", ls="--", lw=0.8)
    axes[1].axvline(0.9, color="grey", ls=":", lw=0.8)
    axes[1].set(xlabel="Efficiency (recall)", ylabel="Purity (precision)", title=f"Precision–Recall{title_suffix}")
    for ax in axes:
        ax.legend(fontsize=7, loc="lower right" if ax is axes[0] else "lower left")
    fig.tight_layout()
    return fig, axes


def plot_reliability(y, preds: dict[str, np.ndarray], ax=None, n_bins: int = 10):
    fig, ax = _ax(ax, (5, 4.6) if len(preds) <= 8 else (6.2, 5.6))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    for j, (name, p) in enumerate(preds.items()):
        r = reliability_curve(y, p, n_bins)
        m = r["count"] > 0
        from decam_snia.evaluation.metrics import ece

        ax.plot(r["confidence"][m], r["accuracy"][m], marker="o", label=f"{name} (ECE {ece(y, p, n_bins):.3f})", ms=4,
                **model_style(j))
    ax.set(xlabel="Predicted P(Ia)", ylabel="Observed Ia fraction", title="Reliability diagram", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7)
    return fig, ax


def plot_training_curves(histories: dict[str, dict], keys=("loss", "val_pr_auc"), axes=None):
    if axes is None:
        fig, axes = plt.subplots(1, len(keys), figsize=(5.5 * len(keys), 3.8))
    axes = np.atleast_1d(axes)
    for j, (name, h) in enumerate(histories.items()):
        for ax, k in zip(axes, keys):
            if k in h and len(h[k]):
                ax.plot(h["epoch"], h[k], label=name, color=MODEL_COLORS[j % len(MODEL_COLORS)])
                ax.set(xlabel="epoch", ylabel=k)
    axes[0].legend(fontsize=8)
    axes[0].figure.tight_layout()
    return axes[0].figure, axes


def plot_metric_forest(table: pd.DataFrame, metric: str = "roc_auc", ax=None, label_col: str = "model"):
    """Point + 95% CI (columns ``metric``, ``metric_lo``, ``metric_hi``)."""
    fig, ax = _ax(ax, (6.5, 0.45 * len(table) + 1))
    t = table.reset_index(drop=True)
    y = np.arange(len(t))[::-1]
    ax.errorbar(t[metric], y, xerr=[t[metric] - t[f"{metric}_lo"], t[f"{metric}_hi"] - t[metric]], fmt="o",
                color="#1f77b4", ecolor="#7f7f7f", capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(t[label_col], fontsize=8)
    ax.set_xlabel(f"{metric} (Test, 95% bootstrap CI)")
    return fig, ax


def plot_early_epoch(df: pd.DataFrame, metric: str = "roc_auc", axes=None):
    """``df`` columns: model, mode, delta_days, metric, frac_active."""
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    for j, (name, g) in enumerate(df.groupby("model", sort=False)):
        col = MODEL_COLORS[j % len(MODEL_COLORS)]
        for ax, mode in zip(axes, ("anchor", "peak")):
            gg = g[g["mode"] == mode].sort_values("delta_days")
            full = g[g["mode"] == "full"]
            x = list(gg["delta_days"]) + ([gg["delta_days"].max() + (15 if mode == "anchor" else 10)] if len(full) else [])
            yv = list(gg[metric]) + (list(full[metric]) if len(full) else [])
            ax.plot(x, yv, "o-", color=col, label=name, ms=4)
    for ax, mode in zip(axes, ("anchor", "peak")):
        lab = "days after trigger / first detection" if mode == "anchor" else "days relative to peak"
        ax.set(xlabel=f"truncation horizon: {lab} (last point = full LC)", ylabel=metric,
               title=f"Early-epoch {metric} ({'causal' if mode == 'anchor' else 'peak'}-anchored)")
    axes[0].legend(fontsize=7)
    axes[0].figure.tight_layout()
    return axes[0].figure, axes


def plot_uncertainty_by_group(df: pd.DataFrame, value: str = "entropy", group: str = "group", ax=None, order=None):
    import seaborn as sns

    fig, ax = _ax(ax, (8, 4))
    order = order or [g for g in GROUP_ORDER if g in set(df[group])]
    sns.boxplot(data=df, x=group, y=value, order=order, ax=ax, color="#a8dadc", fliersize=2)
    sns.stripplot(data=df, x=group, y=value, order=order, ax=ax, color="#1d3557", size=2.5, alpha=0.6)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
    return fig, ax


def plot_confusion(cm, labels=("0 Non-Ia", "1 Phot Ia", "2 Spec Ia"), ax=None, title="3-class confusion (Test)",
                   normalize: bool = True):
    import seaborn as sns

    fig, ax = _ax(ax, (4.8, 4))
    cm = np.asarray(cm, float)
    show = cm / cm.sum(1, keepdims=True).clip(1) if normalize else cm
    sns.heatmap(show, annot=cm.astype(int), fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    return fig, ax


def plot_shap_bar(shap: np.ndarray, names: Sequence[str], top: int = 20, ax=None, title="Mean |TreeSHAP|"):
    fig, ax = _ax(ax, (6, 0.3 * top + 1))
    imp = np.abs(shap[:, : len(names)]).mean(0)
    o = np.argsort(imp)[::-1][:top][::-1]
    cols = ["#e76f51" if not n.startswith(("z", "sigma_z")) else "#457b9d" for n in np.asarray(names)[o]]
    ax.barh(np.arange(len(o)), imp[o], color=cols)
    ax.set_yticks(np.arange(len(o)))
    ax.set_yticklabels(np.asarray(names)[o], fontsize=8)
    ax.set_title(title + "  (blue = latent z, orange = physical)", fontsize=9)
    return fig, ax


def plot_shap_beeswarm(shap: np.ndarray, X: np.ndarray, names: Sequence[str], top: int = 15, ax=None):
    fig, ax = _ax(ax, (7, 0.35 * top + 1))
    imp = np.abs(shap[:, : len(names)]).mean(0)
    o = np.argsort(imp)[::-1][:top]
    rng = np.random.default_rng(0)
    for r, j in enumerate(o[::-1]):
        x = X[:, j]
        q = np.nanpercentile(x, [5, 95])
        c = np.clip((x - q[0]) / (q[1] - q[0] + 1e-12), 0, 1)
        ax.scatter(shap[:, j], r + rng.uniform(-0.25, 0.25, len(x)), c=np.nan_to_num(c, nan=0.5), cmap="coolwarm", s=8)
    ax.set_yticks(np.arange(len(o)))
    ax.set_yticklabels(np.asarray(names)[o[::-1]], fontsize=8)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("SHAP value (log-odds of SN Ia); color = feature value (blue low → red high)")
    return fig, ax


def plot_embedding_2d(E: np.ndarray, labels: Sequence[str], ax=None, title="", order=None, s=6, alpha=0.7):
    fig, ax = _ax(ax, (6, 5))
    labels = np.asarray(labels)
    order = order or [g for g in GROUP_ORDER if g in set(labels)]
    for j, g in enumerate(order):
        m = labels == g
        ax.scatter(E[m, 0], E[m, 1], s=s if g != "Untyped" else 2, alpha=alpha if g != "Untyped" else 0.15,
                   color="#bbbbbb" if g == "Untyped" else MODEL_COLORS[j % len(MODEL_COLORS)], label=f"{g} ({m.sum()})")
    ax.set_title(title)
    ax.legend(fontsize=7, markerscale=2)
    ax.set_xticks([])
    ax.set_yticks([])
    return fig, ax


def plot_grouped_bars(df: pd.DataFrame, x: str, hue: str, y: str, ax=None, title=""):
    import seaborn as sns

    fig, ax = _ax(ax, (8, 4))
    sns.barplot(data=df, x=x, y=y, hue=hue, ax=ax)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=7)
    return fig, ax


def savefig(fig, path) -> None:
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
