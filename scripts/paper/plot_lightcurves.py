#!/usr/bin/env python
"""Example light curves with classification probability after each night, and early-classification performance.

Reads the tables written by scripts/paper/truncated_predictions.py (artifacts/snana_decam_v1/paper/).

    python scripts/paper/plot_lightcurves.py [--only examples,early]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as S  # noqa: E402
from paper_style import plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TAB = S.ART / "paper"
REAL_GROUP = {"SNIa": ("Ia", "SN Ia"), "CC_II": ("CC_II", "SN II"), "CC_Ibc": ("CC_Ibc", "SN Ibc"),
              "SLSN": ("SLSN", "SLSN-I"), "AGN": ("AGN", "AGN"), "TDE": ("TDE", "TDE")}


def fig_examples(kind: str):
    tr = pd.read_parquet(TAB / "lc_examples_truncated.parquet")
    ep = pd.read_parquet(TAB / "lc_examples_epochs.parquet")
    tr, ep = tr[tr.kind == kind], ep[ep.kind == kind]
    objs = list(dict.fromkeys(tr.obj))
    ncol = 3
    nrow = int(np.ceil(len(objs) / ncol))
    fig = plt.figure(figsize=(7.2, 3.35 * nrow))
    gs = fig.add_gridspec(2 * nrow, ncol, height_ratios=[2.0, 1.25] * nrow, hspace=0.62, wspace=0.42)
    for n, obj in enumerate(objs):
        r, c = divmod(n, ncol)
        axf = fig.add_subplot(gs[2 * r, c])
        axp = fig.add_subplot(gs[2 * r + 1, c], sharex=axf)
        t = tr[tr.obj == obj]
        e = ep[ep.obj == obj]
        peak = float(t.peak_mjd.iloc[0])
        truth = t.truth.iloc[0]
        cls, lab = (truth, S.CLASS_LABEL[truth]) if kind == "sim" else REAL_GROUP[truth]
        ci = S.CLASS_INDEX_ALL.index(cls)
        for b, (bn, col, mk) in S.BANDS.items():
            m = e.band == b
            axf.errorbar(e.mjd[m] - peak, e.flux[m], e.err[m], fmt=mk, ms=2.6, color=col, lw=0.6, capsize=0)
        x = np.r_[t.mjd_last.to_numpy() - peak]
        st = S.MODELS
        axp.step(x, t.tf_pia, where="post", color=st["tf"]["color"], lw=1.6, ls="-")
        if cls != "Ia":
            axp.step(x, t[f"tf_p{ci}"], where="post", color=st["tf"]["color"], lw=1.2, ls=(0, (1.2, 1.2)))
        axp.step(x, t.snn_gru, where="post", color=st["snn_gru"]["color"], lw=1.2, ls=st["snn_gru"]["ls"])
        for ax in (axf, axp):
            ax.axvline(0, color=S.INK2, lw=0.8, ls="--")
            ax.set_xlabel("Days from peak (observer frame)", fontsize=6.5)
            ax.tick_params(labelsize=6.5)
            S.plain(ax)
        axf.set_ylabel("Flux (FLUXCAL)", fontsize=6.5)
        axp.set_ylabel("Probability", fontsize=6.5)
        axp.set_ylim(-0.05, 1.05)
        z = t.z.iloc[0]
        name = f"Simulated {lab}" if kind == "sim" else f"DES {obj}: {lab}"
        extra = ""
        if kind == "real" and obj == 1277971:
            extra = " (rejected)"
        axf.set_title(f"{name}, z = {z:.2f}{extra}", fontsize=7)
        axf.tick_params(labelbottom=True)
    handles = [Line2D([], [], color=col, marker=mk, ls="none", ms=4, label=f"{bn} band")
               for bn, col, mk in S.BANDS.values()]
    handles += [Line2D([], [], color=S.MODELS["tf"]["color"], lw=1.6, label="Transformer P(Ia)"),
                Line2D([], [], color=S.MODELS["tf"]["color"], lw=1.2, ls=(0, (1.2, 1.2)),
                       label="Transformer P(true class), non-Ia only"),
                Line2D([], [], color=S.MODELS["snn_gru"]["color"], lw=1.2, ls=S.MODELS["snn_gru"]["ls"],
                       label="SuperNNova GRU P(Ia)"),
                Line2D([], [], color=S.INK2, lw=0.8, ls="--",
                       label="Peak (AGN: brightest epoch)")]
    fig.legend(handles=handles, loc="upper center", ncols=4, bbox_to_anchor=(0.5, 1.0 + 0.045 / nrow), fontsize=6.5)
    sub = ("simulated spec-like test set" if kind == "sim" else "real DES spectroscopic Train+Val")
    fig.text(0.5, 1.0 + 0.105 / nrow, f"Light curves from the {sub}; probabilities recomputed after each night",
             ha="center", fontsize=7.5)
    S.save(fig, f"lc_examples_{kind}")


def _auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def fig_early():
    d = pd.read_parquet(TAB / "early_classification.parquet")
    d["dkey"] = d.delta.fillna(999)
    keys = sorted(d.dkey.unique())
    xs = np.arange(len(keys))
    xl = [("all" if k == 999 else f"{int(k)}") for k in keys]
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for k in ["tf", "snn_lstm", "snn_gru"]:
        st = S.MODELS[k]
        auc, auc_e, acc, acc_e = [], [], [], []
        for dk in keys:
            g = d[d.dkey == dk]
            y, p = g.binary_ia.to_numpy(), g[k].to_numpy()
            a = _auc(y, p)
            bs = [_auc(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(200))]
            ac = ((p >= 0.5) == (y == 1)).mean()
            auc.append(a)
            auc_e.append(np.std(bs))
            acc.append(ac)
            acc_e.append(np.sqrt(ac * (1 - ac) / len(y)))
        off = {"tf": 0, "snn_lstm": -0.12, "snn_gru": 0.12}[k]
        axs[0].errorbar(xs + off, auc, auc_e, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.5, lw=1.2,
                        capsize=0, label=st["label"])
        axs[1].errorbar(xs + off, acc, acc_e, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.5, lw=1.2,
                        capsize=0, label=st["label"])
    n = [d[d.dkey == dk].groupby("binary_ia").n_nights.median() for dk in keys]
    frac = [len(d[d.dkey == dk]) / len(d[d.dkey == 999]) for dk in keys]
    axs[2].plot(xs, [v.get(1, np.nan) for v in n], color=S.PAIR[0], marker="o", ms=3.5, lw=1.3, label="SN Ia")
    axs[2].plot(xs, [v.get(0, np.nan) for v in n], color=S.PAIR[1], marker="s", ms=3.5, lw=1.3, ls="--", label="Non-Ia")
    axs[0].set_ylabel("ROC AUC (Ia vs non-Ia)")
    axs[1].set_ylabel("Accuracy (P(Ia) >= 0.5)")
    axs[2].set_ylabel("Median nights observed")
    for ax in axs:
        ax.set_xticks(xs, xl)
        ax.set_xlabel("Days from peak (last epoch used)")
        S.plain(ax, "y")
    axs[2].legend(loc="upper left", fontsize=6.5)
    h, l = axs[0].get_legend_handles_labels()
    n_lc = len(d[d.dkey == 999])
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.legend(h, l, loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.0), fontsize=6.5,
               title=f"Simulated spec-like test set, {n_lc:,} light curves (half Ia); light curves with no epoch "
                     f"before the cut are excluded ({100 * (1 - frac[0]):.0f}% at {xl[0]} d)", title_fontsize=6.6)
    S.save(fig, "early_classification")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="examples,early")
    a = ap.parse_args()
    S.setup()
    only = set(a.only.split(","))
    if "examples" in only:
        fig_examples("sim")
        fig_examples("real")
    if "early" in only and (TAB / "early_classification.parquet").exists():
        fig_early()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
