"""Slide-ready presentation figure suite (PNG @ 300 dpi + vector PDF) for the DES-SN5YR SN Ia classifier.

Organized into Baseline Data & Recreation (01-03), the >0.99 ROC-AUC Rounds 1-4 GP-Grid Neural
& Sim-to-Real Models (04-11: M8-M11 and GPResNet1D_21ch / GPPatchTransformer / GPBiGRUAttn) vs. DES
``PROB_SNNTRAINV19_z``, and the Zenodo 3265189 sim-only 5-fold suite evaluated on real DES spectroscopy
(12-14; rendered from the committed ``docs/zenodo_3265189_*`` files). Reads only cached artifacts; nothing
is retrained.

    .venv/bin/python scripts/build_presentation_plots.py [--only 12 13 14]

Every panel goes through :func:`style_presentation_ax` and every legend through :func:`styled_legend`,
and every figure is verified by :func:`check_figure` before it is saved.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decam_snia.data.store import LightCurveStore  # noqa: E402
from decam_snia.data.tracks import track_a_frame  # noqa: E402
from decam_snia.features.physics_features import (  # noqa: E402
    GP_WINDOW,
    GRID_PHASES,
    LAMBDA_EFF,
    gp_fit,
    gp_grid,
    gp_predict,
)
from decam_snia.models.gp_resnet import make_21ch_gp_grid  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
PRED = ARTIFACTS / "predictions"
OUT_DIR = ROOT / "figures" / "presentation"

# ------------------------------------------------------------------------------------------- style
SPINE_COLOR = "#222222"
SPINE_LW = 1.1
LEGEND_KW = dict(frameon=True, facecolor="white", edgecolor="#bbbbbb", framealpha=0.94)
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 13.5, 12.5, 11, 9.8
LW = 2.4

RC = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.titlesize": TITLE_SIZE,
    "axes.titleweight": "bold",
    "axes.labelsize": LABEL_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "lines.linewidth": LW,
    "axes.edgecolor": SPINE_COLOR,
    "axes.linewidth": SPINE_LW,
}
plt.rcParams.update(RC)

# Colorblind-safe identities (Okabe-Ito for recreation, Tol for >0.99 models); fixed per model.
MODELS = {
    "M1": dict(key="snn_baseline_trackA", label="M1 SuperNNova", color="#0072B2"),
    "M2": dict(key="snn_mcdropout_trackA", label="M2 MC-Dropout", color="#56B4E9"),
    "M3": dict(key="snn_bbb_trackA", label="M3 BBB", color="#CC79A7"),
    "M4": dict(key="tfx_scratch_xgb", label="M4 Scratch TF+XGB", color="#E69F00"),
    "M5": dict(key="tfx_pretrained_linear", label="M5 Pretrained TF+Lin", color="#999999"),
    "M6": dict(key="tfx_pretrained_xgb", label="M6 SSL TF+XGB", color="#009E73"),
    "M7": dict(key="tab_xgb", label="M7 Tabular XGB", color="#D55E00"),
    "DES": dict(key="prob_snn_main", label="DES PROB_SNN", color="#222222"),
    "M8": dict(key="r3_blend_gp_heavy_3fam_lc_only", label="M8 lc_only", color="#332288"),
    "M9": dict(key="r3_blend_balanced_3fam_phot_all", label="M9 phot_all", color="#44AA99"),
    "M10": dict(key="r4_blend_gp_neural_3arch_phot_all", label="M10* GP-Neural", color="#CC3311"),
    "M11": dict(key="r4_blend_gp55_plus_joint5_des_matched", label="M11 des_matched", color="#EE3377"),
    "GPP_lc": dict(key="r4_gp_patch_tfm_lc_only", label="GPPatch lc_only", color="#AA7700"),
    "GPP_pa": dict(key="r4_gp_patch_tfm_phot_all", label="GPPatch phot_all", color="#AA7700"),
    "GPP_dm": dict(key="r4_gp_patch_tfm_des_matched", label="GPPatch des_m", color="#664400"),
}
SHORT = {
    "M1": "M1 SuperNNova",
    "M4": "M4 Scratch TF",
    "M6": "M6 SSL TF+XGB",
    "M7": "M7 Tabular",
    "DES": "DES PROB_SNN",
    "M8": "M8 lc_only",
    "M9": "M9 phot_all",
    "M10": "M10* GP-Neural",
    "M11": "M11 des_matched",
    "GPP_lc": "GPPatch lc_only",
    "GPP_pa": "GPPatch phot_all",
    "GPP_dm": "GPPatch des_m",
}
BAND_COLORS = {0: "#009E73", 1: "#D55E00", 2: "#882255", 3: "#222222"}
BAND_NAMES = ("g", "r", "i", "z")
COLOR_CH_COLORS = ("#009E73", "#D55E00", "#882255")
COLOR_CH_NAMES = ("g - r", "r - i", "i - z")
REGIME_COLORS = {"lc_only": MODELS["M8"]["color"], "phot_all": MODELS["M9"]["color"],
                 "des_matched": MODELS["M11"]["color"]}
IA_COLOR, NONIA_COLOR = "#0072B2", "#D55E00"


def style_presentation_ax(ax, xlabel: str, ylabel: str, title: str | None = None):
    """Apply the presentation contract to one panel: 4 dark spines, labeled x/y, subtle grid, white face."""
    if not str(xlabel).strip() or not str(ylabel).strip():
        raise ValueError("every presentation panel needs non-empty xlabel and ylabel")
    ax.set_facecolor("white")
    for side in ("top", "right", "bottom", "left"):
        sp = ax.spines[side]
        sp.set_visible(True)
        sp.set_linewidth(SPINE_LW)
        sp.set_color(SPINE_COLOR)
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    if title:
        ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold", pad=8)
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, direction="out", length=4.5, width=1.0,
                   color=SPINE_COLOR, bottom=True, left=True, top=False, right=False)
    ax.grid(True, alpha=0.30, linewidth=0.7)
    ax.set_axisbelow(True)
    return ax


def styled_legend(ax, *args, **kwargs):
    """``ax.legend`` with an opaque white, bordered box (never frameless)."""
    kw = dict(LEGEND_KW)
    kw.setdefault("fontsize", LEGEND_SIZE)
    kw.update({k: v for k, v in kwargs.items() if k not in LEGEND_KW})
    leg = ax.legend(*args, **kw)
    leg.get_frame().set_linewidth(0.9)
    return leg


def check_figure(fig) -> list[str]:
    """Programmatic contract check; returns a list of violations (empty = pass)."""
    problems = []
    for i, ax in enumerate(fig.axes):
        for side in ("top", "right", "bottom", "left"):
            if not ax.spines[side].get_visible():
                problems.append(f"ax{i}: spine {side} hidden")
        if not ax.get_xlabel().strip():
            problems.append(f"ax{i}: empty xlabel")
        if not ax.get_ylabel().strip():
            problems.append(f"ax{i}: empty ylabel")
        leg = ax.get_legend()
        if leg is not None:
            fr = leg.get_frame()
            if not leg.get_frame_on():
                problems.append(f"ax{i}: legend frame off")
            fc = matplotlib.colors.to_rgba(fr.get_facecolor())
            if fc[:3] != (1.0, 1.0, 1.0) or fc[3] < 0.9:
                problems.append(f"ax{i}: legend face not opaque white {fc}")
            for t in leg.get_texts():
                if len(t.get_text()) > 40:
                    problems.append(f"ax{i}: legend entry too long: {t.get_text()!r}")
    return problems


def new_fig(figsize, ncols=2):
    fig, axes = plt.subplots(1, ncols, figsize=figsize, facecolor="white")
    return fig, np.atleast_1d(axes)


def save(fig, name: str, out_dir: Path = OUT_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.12, facecolor="white", **kw)
        paths.append(p)
    return paths


# -------------------------------------------------------------------------------------------- data
@lru_cache(None)
def catalog() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "catalog.parquet")


@lru_cache(None)
def track_a(split: str) -> pd.DataFrame:
    return track_a_frame(catalog(), split).reset_index(drop=True)


@lru_cache(None)
def summary_all() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS / "benchmarks" / "summary_all.csv").set_index("key")


@lru_cache(None)
def metrics() -> dict:
    return json.loads((ARTIFACTS / "benchmarks" / "metrics.json").read_text())


@lru_cache(None)
def round_report(i: int) -> dict:
    return json.loads((ARTIFACTS / "iterations" / f"round_{i}.json").read_text())


@lru_cache(None)
def _pred(key: str) -> pd.DataFrame:
    return pd.read_parquet(PRED / f"{key}.parquet")


def scores(mid: str, split: str = "test", calibrated: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """``(y, p)`` on a Track A split (``train`` → out-of-fold); rows with missing scores are dropped."""
    key = MODELS[mid]["key"]
    A = track_a(split)
    if key == "prob_snn_main":
        y, p = A["y"].to_numpy(), A["prob_snn_main"].to_numpy(float)
    else:
        d = _pred(key)
        col = "p_oof" if split == "train" else "p_ia"
        if calibrated and "p_ia_calibrated" in d:
            col = "p_ia_calibrated"
        if "split" in d:
            d = d[d["split"] == split]
        m = A[["snid", "y"]].merge(d[["snid", col]], on="snid", how="left")
        y, p = m["y"].to_numpy(), m[col].to_numpy(float)
    ok = np.isfinite(p)
    return y[ok].astype(int), p[ok]


# ---------------------------------------------------------------------------- 01 light curves + GP
SN_IA_EXAMPLE, SN_II_EXAMPLE = 1330031, 1371110


@lru_cache(None)
def _gp_cache():
    g = np.load(PROCESSED / "gp_grid_cache.npz")
    return {int(s): i for i, s in enumerate(g["ids"])}, g["grid"]


@lru_cache(None)
def _store():
    return LightCurveStore.from_path(PROCESSED / "sequences_cache.pt")


def _gp_anchor(lc) -> tuple[float, float]:
    """``(t0, s_peak)`` exactly as :func:`gp_grid` defines them (GP global peak + observed peak scale)."""
    mjd, band = np.asarray(lc.mjd, float), np.asarray(lc.band, int)
    flux, err = np.asarray(lc.flux, float), np.asarray(lc.fluxerr, float)
    o = np.argsort(mjd, kind="mergesort")
    mjd, band, flux, err = mjd[o], band[o], flux[o], err[o]
    snr = flux / err
    ipk = int(np.argmax(np.where(snr > 3, flux, -np.inf))) if (snr > 3).any() else int(np.argmax(snr))
    tpk = mjd[ipk]
    s = max(float(flux[ipk]), 3.0 * float(np.median(err)), 1e-2)
    win = (mjd >= tpk + GP_WINDOW[0]) & (mjd <= tpk + GP_WINDOW[1])
    tw, bw, yw, ew = mjd[win], band[win], flux[win] / s, err[win] / s
    st = gp_fit(tw - tpk, LAMBDA_EFF[bw], yw, ew)
    cg = np.arange(max(tw.min() - tpk, -100.0), min(tw.max() - tpk, 150.0) + 1.0, 1.0)
    tot = sum(gp_predict(st, cg, np.full(len(cg), LAMBDA_EFF[b])) for b in range(4))
    return tpk + float(cg[int(np.argmax(tot))]), s


def _plot_lc(ax, snid: int, title: str):
    pos, grid = _gp_cache()
    G = grid[pos[snid]]
    lc = _store().get(snid)
    with np.errstate(all="ignore"):
        assert np.allclose(gp_grid(lc.mjd, lc.band, lc.flux, lc.fluxerr), G, atol=2e-3), "GP cache mismatch"
    t0, s = _gp_anchor(lc)
    w = (GRID_PHASES >= -30) & (GRID_PHASES <= 90)
    ph = GRID_PHASES[w]
    dt = lc.mjd - t0
    for b in range(4):
        c = BAND_COLORS[b]
        mu, sd = G[b, w], G[4 + b, w]
        ax.fill_between(ph, mu - sd, mu + sd, color=c, alpha=0.16, lw=0)
        ax.plot(ph, mu, color=c, lw=LW, label=f"${BAND_NAMES[b]}$")
        m = (lc.band == b) & (dt >= -30) & (dt <= 90)
        ax.errorbar(dt[m], lc.flux[m] / s, yerr=lc.fluxerr[m] / s, fmt="o", ms=4.6, color=c, mfc=c, mec="white",
                    mew=0.6, elinewidth=1.0, capsize=0, alpha=0.9, zorder=3)
    ax.axhline(0, color="#666666", lw=0.9, ls=":")
    ax.set_xlim(-32, 92)
    ax.set_ylim(-0.18, 1.32)
    style_presentation_ax(ax, "Phase [days]", "Normalized Flux [f / s_peak]", title)
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color="#555555", marker="o", ls="none", ms=5),
                Patch(facecolor="#555555", alpha=0.25)]
    labels += ["Observed", "GP ±1σ"]
    styled_legend(ax, handles, labels, loc="upper right", ncol=2, columnspacing=1.0, handlelength=1.6)


def fig_01():
    fig, (a, b) = new_fig((12.2, 4.8))
    _plot_lc(a, SN_IA_EXAMPLE, "SN Ia Example")
    _plot_lc(b, SN_II_EXAMPLE, "Core-Collapse SN II Example")
    fig.tight_layout(w_pad=2.2)
    return fig


# ------------------------------------------------------------------ 02 recreation ROC & PR (M1-M7)
def _plot_loglog_roc(ax, split: str, mids, title: str, leg_title: str):
    """Plot linear True Positive Rate vs. log-scaled False Positive Rate (semi-log ROC)."""
    A = track_a(split)
    nneg = int((A["y"] == 0).sum())
    x_floor = 0.5 / nneg
    ax.axvline(1.0 / nneg, color="#bbbbbb", ls=":", lw=1.0, zorder=1)
    xs_diag = np.geomspace(x_floor, 1.0, 200)
    ax.plot(xs_diag, xs_diag, color="#999999", ls=":", lw=1.0, zorder=1)
    for mid in mids:
        y, p = scores(mid, split)
        m = MODELS[mid]
        ls = "--" if mid == "DES" else ((0, (4, 1.6)) if mid == "M1" else "-")
        fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
        if len(fpr) > 1 and fpr[0] == 0.0 and tpr[0] == 0.0 and fpr[1] == 0.0 and tpr[1] > 0.0:
            fpr, tpr = fpr[1:], tpr[1:]
        fx = np.where(fpr > 0, fpr, x_floor)
        auc = roc_auc_score(y, p)
        ax.plot(fx, tpr, color=m["color"], ls=ls, lw=LW, drawstyle="steps-post",
                label=f"{SHORT[mid]}  {auc:.3f}", zorder=3)
    ax.set_xscale("log")
    if split == "train":
        xticks = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
        yticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        ax.set_xlim(0.0038, 1.15)
        ax.set_ylim(0.0, 1.02)
    else:
        xticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
        yticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        ax.set_xlim(0.018, 1.15)
        ax.set_ylim(0.50, 1.01)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(xticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(yticks, [f"{v:g}" for v in yticks])
    style_presentation_ax(ax, "False Positive Rate (log scale)", "True Positive Rate", title)
    styled_legend(ax, loc="lower right", ncol=2, columnspacing=0.8, handlelength=1.7,
                  title=leg_title, title_fontsize=9.5, fontsize=8.5)


def fig_02():
    fig, (a, b) = new_fig((12.2, 5.0))
    for mid in ("M1", "M2", "M3", "M4", "M6", "M7", "DES"):
        y, p = scores(mid, "test")
        m = MODELS[mid]
        ls = "--" if mid == "DES" else "-"
        fpr, tpr, _ = roc_curve(y, p)
        auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
        a.plot(fpr, tpr, color=m["color"], ls=ls, lw=LW, drawstyle="steps-post", label=f"{m['label']}  {auc:.3f}")
        pr, rc, _ = precision_recall_curve(y, p)
        b.plot(rc, pr, color=m["color"], ls=ls, lw=LW, drawstyle="steps-post", label=f"{m['label']}  {ap:.3f}")
    a.plot([0, 1], [0, 1], color="#999999", lw=1.0, ls=":")
    a.set_xlim(-0.01, 1.01)
    a.set_ylim(-0.01, 1.01)
    b.set_xlim(-0.01, 1.01)
    b.set_ylim(0.55, 1.01)
    style_presentation_ax(a, "False Positive Rate", "True Positive Rate", "Recreation (M1–M7): Test ROC")
    style_presentation_ax(b, "Recall (Efficiency)", "Precision (Purity)", "Recreation (M1–M7): Test PR")
    styled_legend(a, loc="lower right", title="Test ROC-AUC", title_fontsize=10)
    styled_legend(b, loc="lower center", bbox_to_anchor=(0.55, 0.02), title="Avg. Precision", title_fontsize=10)
    fig.tight_layout(w_pad=2.2)
    return fig


# ------------------------------------------------------------ 03 recreation early-epoch + SSL OOD
def fig_03():
    fig, (a, b) = new_fig((12.2, 4.9))
    ee = pd.read_csv(ARTIFACTS / "benchmarks" / "early_epoch.csv")
    order = [3.0, 7.0, 14.0, 30.0]
    xs = np.arange(len(order) + 1)
    for mid, mk in (("M1", "o"), ("M4", "s"), ("M6", "^"), ("M7", "D")):
        d = ee[ee["key"] == MODELS[mid]["key"]]
        anc = d[d["mode"] == "anchor"].set_index("delta_days").loc[order, "roc_auc"].to_numpy()
        full = d.loc[d["mode"] == "full", "roc_auc"].iloc[0]
        a.plot(xs, np.r_[anc, full], color=MODELS[mid]["color"], marker=mk, ms=7.5, mec="white", mew=1.0, lw=LW,
               label=MODELS[mid]["label"])
    a.set_xticks(xs, ["3", "7", "14", "30", "Full"])
    a.set_ylim(0.76, 1.0)
    style_presentation_ax(a, "Days Since First Detection", "Test ROC-AUC", "Recreation (M1–M7): Early-Epoch")
    styled_legend(a, loc="lower right")

    rec = pd.read_parquet(ARTIFACTS / "transformer_ssl" / "recon_error.parquet")
    vt = pd.concat([track_a("val"), track_a("test")]).merge(rec, on="snid", how="inner")
    groups = [("SNIa", "SN Ia"), ("CC_II", "CC II"), ("CC_Ibc", "CC Ibc"), ("AGN", "AGN"), ("SLSN", "SLSN")]
    rng = np.random.default_rng(0)
    data = [vt.loc[vt["spec_subtype_group"] == g, "recon_err"].to_numpy() for g, _ in groups]
    bp = b.boxplot(data, positions=np.arange(len(groups)), widths=0.55, showfliers=False, patch_artist=True,
                   medianprops=dict(color=SPINE_COLOR, lw=2.2), whiskerprops=dict(color="#444444", lw=1.2),
                   capprops=dict(color="#444444", lw=1.2), boxprops=dict(lw=1.2, edgecolor="#444444"))
    for k, (patch, (g, _)) in enumerate(zip(bp["boxes"], groups)):
        c = IA_COLOR if g == "SNIa" else NONIA_COLOR
        patch.set_facecolor(matplotlib.colors.to_rgba(c, 0.28))
        x = k + rng.uniform(-0.17, 0.17, len(data[k]))
        b.scatter(x, data[k], s=16, color=c, alpha=0.65, lw=0, zorder=3)
    b.set_yscale("log")
    b.set_ylim(0.012, 0.6)
    b.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5]))
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_xticks(np.arange(len(groups)), [f"{lab}\n(n={len(d)})" for (_, lab), d in zip(groups, data)])
    style_presentation_ax(b, "Spectroscopic Class", "Masked Huber Loss", "Recreation (M6): SSL Masked Loss")
    styled_legend(b, [Patch(facecolor=matplotlib.colors.to_rgba(IA_COLOR, 0.45), edgecolor="#444444"),
                      Patch(facecolor=matplotlib.colors.to_rgba(NONIA_COLOR, 0.45), edgecolor="#444444")],
                  ["SN Ia", "Non-Ia"], loc="upper left")
    fig.tight_layout(w_pad=2.2)
    return fig


# ----------------------------------------------------------- 04 21-ch GP colors & temporal slopes
def fig_04():
    pos, grid = _gp_cache()
    w = (GRID_PHASES >= -30) & (GRID_PHASES <= 90)
    ph = GRID_PHASES[w]
    g21_ia = make_21ch_gp_grid(torch.from_numpy(grid[pos[SN_IA_EXAMPLE]][:, w][None]).float())[0].numpy()
    g21_ii = make_21ch_gp_grid(torch.from_numpy(grid[pos[SN_II_EXAMPLE]][:, w][None]).float())[0].numpy()

    fig, (a, b) = new_fig((12.2, 4.9))
    for k, (lab, c) in enumerate(zip(COLOR_CH_NAMES, COLOR_CH_COLORS)):
        a.plot(ph, g21_ia[8 + k], color=c, lw=LW, ls="-", label=lab)
        a.plot(ph, g21_ii[8 + k], color=c, lw=LW - 0.2, ls="--", alpha=0.9)
    a.axhline(0, color="#666666", lw=0.9, ls=":")
    a.set_xlim(-32, 92)
    a.set_ylim(-0.85, 0.70)
    style_presentation_ax(a, "Phase [days]", "Smoothed Asinh Color", "21-Ch GP Input: Asinh Colors")
    ha = [Line2D([], [], color=c, lw=LW) for c in COLOR_CH_COLORS] + [
        Line2D([], [], color="#444444", lw=LW, ls="-"),
        Line2D([], [], color="#444444", lw=LW, ls="--"),
    ]
    la = list(COLOR_CH_NAMES) + ["SN Ia (solid)", "SN II (dashed)"]
    styled_legend(a, ha, la, loc="lower right", ncol=2, columnspacing=1.0)

    for band in range(4):
        c = BAND_COLORS[band]
        b.plot(ph, g21_ia[11 + band], color=c, lw=LW, ls="-", label=f"${BAND_NAMES[band]}$")
        b.plot(ph, g21_ii[11 + band], color=c, lw=LW - 0.2, ls="--", alpha=0.85)
    b.axhline(0, color="#666666", lw=0.9, ls=":")
    b.set_xlim(-32, 92)
    b.set_ylim(-0.52, 0.98)
    style_presentation_ax(b, "Phase [days]", "Scaled Flux Slope [5 · dμ/dt]", "21-Ch GP Input: Rise/Decline Slopes")
    hb = [Line2D([], [], color=BAND_COLORS[i], lw=LW) for i in range(4)] + [
        Line2D([], [], color="#444444", lw=LW, ls="-"),
        Line2D([], [], color="#444444", lw=LW, ls="--"),
    ]
    lb = [f"${n}$" for n in BAND_NAMES] + ["SN Ia (solid)", "SN II (dashed)"]
    styled_legend(b, hb, lb, loc="upper right", ncol=2, columnspacing=1.0)
    fig.tight_layout(w_pad=2.2)
    return fig


# -------------------------------------------------------------------------- 05 round progression
REGIMES = ("lc_only", "phot_all", "des_matched")
STAGES = ["Baseline\n(M6)", "R1", "R2", "R3", "R4"]


def _winner(i, reg):
    R = round_report(i)["regimes"][reg]
    return R["models"][R["final_model"]]


def fig_05():
    fig, (a, b) = new_fig((12.4, 5.0))
    sa = summary_all()
    m6 = sa.loc[MODELS["M6"]["key"]]
    des = round_report(4)["des_prob_snn_main"]
    x = np.arange(len(STAGES))
    markers_r4 = (("M10", 0.16, "D"), ("GPP_pa", -0.16, "s"), ("GPP_dm", 0.0, "^"))
    for ax, split, col in ((a, "oof_train", "oof_roc_auc"), (b, "test", "test_roc_auc")):
        for reg in REGIMES:
            vals = [float(m6[col])] + [_winner(i, reg)[split]["roc_auc"] for i in range(1, 5)]
            ax.plot(x, vals, color=REGIME_COLORS[reg], marker="o", ms=7.2, mec="white", mew=1.0, lw=LW, label=reg)
        for mid, dx, mk in markers_r4:
            ax.plot(x[-1] + dx, float(sa.loc[MODELS[mid]["key"], col]), marker=mk, ms=8.8, ls="none", mfc="white",
                    mec=MODELS[mid]["color"], mew=2.1, label=SHORT[mid], zorder=4)
        ax.set_xticks(x, STAGES)
        ax.set_xlim(-0.35, len(STAGES) - 0.50)
    a.axhline(0.990, color="#777777", ls=":", lw=1.7, label="0.990 Target")
    a.axhline(des["train"]["roc_auc"], color=SPINE_COLOR, ls="--", lw=1.6, label=f"DES ({des['train']['roc_auc']:.3f})")
    b.axhline(0.990, color="#777777", ls=":", lw=1.7, label="0.990 Target")
    b.axhline(des["test"]["roc_auc"], color=SPINE_COLOR, ls="--", lw=1.6, label=f"DES ({des['test']['roc_auc']:.3f})")
    a.set_ylim(0.950, 1.001)
    b.set_ylim(0.974, 1.000)
    style_presentation_ax(a, "Optimization Stage", "Train OOF ROC-AUC", "Rounds 1–4: Train OOF (n=356)")
    style_presentation_ax(b, "Optimization Stage", "Test ROC-AUC", "Rounds 1–4: Locked Test (n=76)")
    styled_legend(a, loc="lower right", ncol=2, columnspacing=1.0)
    styled_legend(b, loc="lower right", ncol=2, columnspacing=1.0)
    fig.tight_layout(w_pad=2.2)
    return fig


# ----------------------------------------------------------- 06 R4 GP-Grid neural suite + family gap
def family_means() -> pd.DataFrame:
    fams = [("GP-Grid\nNeural", lambda k: k.startswith("fam_gp")), ("Sim+Real\nGBDT", lambda k: k == "fam_joint5"),
            ("Real+Prior", lambda k: k == "fam_prior_kernel"), ("Sim-Only", lambda k: k == "sim_prior_ens4")]
    rows = []
    for name, f in fams:
        v = [(m["oof_train"]["roc_auc"], m["val"]["roc_auc"], m["test"]["roc_auc"])
             for i in (3, 4) for R in round_report(i)["regimes"].values() for k, m in R["models"].items() if f(k)]
        v = np.array(v)
        rows.append(dict(family=name, n=len(v), oof=v[:, 0].mean(), val=v[:, 1].mean(), test=v[:, 2].mean(),
                         gap=(v[:, 2] - v[:, 0]).mean()))
    return pd.DataFrame(rows)


def fig_06():
    fig, (a, b) = new_fig((12.4, 5.0))
    r4 = round_report(4)
    des_test = float(r4["des_prob_snn_main"]["test"]["roc_auc"])
    arch_specs = [
        ("fam_gp_resnet21", "GPResNet1D-21ch", "#0072B2"),
        ("fam_gp_patch", "GPPatchTransformer", "#AA7700"),
        ("fam_gp_bigru", "GPBiGRU-Attn", "#44AA99"),
        ("blend_gp_neural_3arch", "3-Arch GP-Neural", "#CC3311"),
    ]
    xr = np.arange(len(REGIMES))
    w = 0.19
    for k, (akey, lab, c) in enumerate(arch_specs):
        vals = [r4["regimes"][reg]["models"][akey]["test"]["roc_auc"] for reg in REGIMES]
        a.bar(xr + (k - 1.5) * w, vals, width=w * 0.90, color=c, label=lab, edgecolor="white", linewidth=0.7)
    a.axhline(0.990, color="#777777", ls=":", lw=1.7, label="0.990 Target")
    a.axhline(des_test, color=SPINE_COLOR, ls="--", lw=1.5, label=f"DES ({des_test:.3f})")
    a.set_xticks(xr, REGIMES)
    a.set_xlim(-0.52, len(REGIMES) - 0.48)
    a.set_ylim(0.972, 1.007)
    style_presentation_ax(a, "Feature Regime", "Test ROC-AUC", "R4 GP-Grid Neural Suite (Test)")
    styled_legend(a, loc="upper left", ncol=2, columnspacing=1.0)

    F = family_means()
    xf = np.arange(len(F))
    wb = 0.26
    for k, (col, lab, c) in enumerate((("oof", "Train OOF", "#0072B2"), ("val", "Val", "#56B4E9"),
                                       ("test", "Test", "#E69F00"))):
        b.bar(xf + (k - 1) * wb, F[col], width=wb * 0.92, color=c, label=lab, edgecolor="white", linewidth=0.6)
    for xi, (_, r) in zip(xf, F.iterrows()):
        b.text(xi, max(r.oof, r.val, r.test) + 0.0012, f"Δ {r.gap:+.3f}", ha="center", va="bottom", fontsize=10.5,
               fontweight="bold", color=SPINE_COLOR)
    b.set_xticks(xf, F["family"])
    b.set_ylim(0.955, 1.009)
    style_presentation_ax(b, "Model Family", "Mean ROC-AUC", "OOF→Test by Family (R3+R4)")
    styled_legend(b, loc="upper center", ncol=3, columnspacing=1.0, borderaxespad=0.35)
    fig.tight_layout(w_pad=2.2)
    return fig


# ------------------------------------------------------- 07 full OOF + Test ROC of >0.99 models
NEW_CURVE_MIDS = ("M1", "M6", "DES", "M8", "M10", "M11", "GPP_pa", "GPP_dm")


def _plot_full_roc(ax, split: str, title: str, leg_title: str):
    for mid in NEW_CURVE_MIDS:
        y, p = scores(mid, split)
        m = MODELS[mid]
        ls = "--" if mid == "DES" else ((0, (4, 1.6)) if mid in ("M1", "M6") else "-")
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax.plot(fpr, tpr, color=m["color"], ls=ls, lw=LW, drawstyle="steps-post",
                label=f"{SHORT[mid]}  {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#999999", lw=1.0, ls=":")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    style_presentation_ax(ax, "False Positive Rate", "True Positive Rate", title)
    styled_legend(ax, loc="lower right", title=leg_title, title_fontsize=10)


def fig_07():
    fig, (a, b) = new_fig((12.4, 5.1))
    _plot_full_roc(a, "train", "5-Fold Train OOF ROC (n=356)", "OOF ROC-AUC")
    _plot_full_roc(b, "test", "Locked Test ROC (n=76)", "Test ROC-AUC")
    fig.tight_layout(w_pad=2.2)
    return fig


def fig_07b():
    fig, (a, b) = new_fig((12.8, 5.2))
    mids = ("M1", "DES", "M8", "M9", "M10", "M11", "GPP_pa", "GPP_dm")
    _plot_loglog_roc(a, "train", mids, "5-Fold Train OOF Semi-Log ROC (n=356)", "OOF ROC-AUC")
    _plot_loglog_roc(b, "test", mids, "Locked Test Semi-Log ROC (n=76)", "Test ROC-AUC")
    fig.tight_layout(w_pad=2.2)
    return fig


# ---------------------------------------------- 08 high-purity Test ROC & PR with legends on BOTH
def fig_08():
    fig, (a, b) = new_fig((12.4, 5.1))
    for mid in NEW_CURVE_MIDS:
        y, p = scores(mid, "test")
        m = MODELS[mid]
        ls = "--" if mid == "DES" else ((0, (4, 1.6)) if mid in ("M1", "M6") else "-")
        fpr, tpr, _ = roc_curve(y, p)
        auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
        a.plot(fpr, tpr, color=m["color"], ls=ls, lw=LW, drawstyle="steps-post",
               label=f"{SHORT[mid]}  {auc:.3f}")
        pr, rc, _ = precision_recall_curve(y, p)
        b.plot(rc, pr, color=m["color"], ls=ls, lw=LW, drawstyle="steps-post",
               label=f"{SHORT[mid]}  {ap:.3f}")
    a.set_xlim(0.0, 0.30)
    a.set_ylim(0.55, 1.006)
    b.set_xlim(0.50, 1.005)
    b.set_ylim(0.74, 1.006)
    style_presentation_ax(a, "False Positive Rate", "True Positive Rate", "High-Purity Test ROC (n=76)")
    style_presentation_ax(b, "Recall (Efficiency)", "Precision (Purity)", "High-Purity Test PR (n=76)")
    styled_legend(a, loc="lower right", ncol=2, columnspacing=0.9, title="Test ROC-AUC", title_fontsize=10,
                  fontsize=9.0)
    styled_legend(b, loc="lower left", ncol=2, columnspacing=0.9, title="Test PR-AUC", title_fontsize=10,
                  fontsize=9.0)
    fig.tight_layout(w_pad=2.2)
    return fig


# ------------------------------------------------------------------ 09 forest + paired Δ vs. DES
FOREST = ["M1", "M4", "M6", "M7", "DES", "M8", "M9", "M10", "M11", "GPP_lc", "GPP_pa", "GPP_dm"]
HOLLOW = {"DES", "M10", "GPP_lc", "GPP_pa", "GPP_dm"}


def fig_09():
    fig, (a, b) = new_fig((13.2, 5.8))
    sa = summary_all()
    yy = np.arange(len(FOREST))[::-1]
    for y, mid in zip(yy, FOREST):
        r = sa.loc[MODELS[mid]["key"]]
        c = MODELS[mid]["color"]
        a.plot([r["test_roc_auc_lo"], r["test_roc_auc_hi"]], [y, y], color=c, lw=2.4, solid_capstyle="round")
        a.plot(r["test_roc_auc"], y, marker="o", ms=9.5, mew=2.2, mec=c, mfc="white" if mid in HOLLOW else c, zorder=3)
    des = float(sa.loc["prob_snn_main", "test_roc_auc"])
    a.axvline(des, color=SPINE_COLOR, ls="--", lw=1.5)
    a.axvline(0.990, color="#777777", ls=":", lw=1.8)
    a.set_yticks(yy, [SHORT[m] for m in FOREST])
    a.set_xlim(0.83, 1.004)
    a.set_ylim(-0.7, len(FOREST) - 0.3)
    style_presentation_ax(a, "Test ROC-AUC", "Model", "Locked Test ROC-AUC [95% CI]")
    styled_legend(a, [Line2D([], [], marker="o", ls="none", ms=9, mfc="#555555", mec="#555555"),
                      Line2D([], [], marker="o", ls="none", ms=9, mfc="white", mec="#555555", mew=2),
                      Line2D([], [], color=SPINE_COLOR, ls="--", lw=1.5),
                      Line2D([], [], color="#777777", ls=":", lw=1.8)],
                  ["Baseline / winner", "Promoted / reference", f"DES ({des:.3f})", "0.990 Target"],
                  loc="lower left")

    pd_ = metrics()["paired_delta_auc_vs_prob_snn_main"]
    rows = ["M6", "M7", "M8", "M9", "M10", "M11", "GPP_dm"]
    yy = np.arange(len(rows))[::-1]
    for split, dy, color, mk, lab in (("oof_train", 0.17, "#0072B2", "o", "Train OOF (n=355)"),
                                       ("test", -0.17, "#E69F00", "s", "Test (n=75)")):
        for k, (y, mid) in enumerate(zip(yy, rows)):
            d = pd_[MODELS[mid]["key"]][split]
            b.plot([d["lo"], d["hi"]], [y + dy, y + dy], color=color, lw=2.4, solid_capstyle="round")
            b.plot(d["delta"], y + dy, marker=mk, ms=8.5, color=color, mec="white", mew=1.0, ls="none",
                   label=lab if k == 0 else None, zorder=3)
    b.axvline(0.0, color=SPINE_COLOR, lw=1.5, ls="--")
    b.set_yticks(yy, [SHORT[m] for m in rows])
    b.set_ylim(-0.7, len(rows) - 0.3)
    style_presentation_ax(b, "Paired ΔROC-AUC vs. DES", "Model", "Paired ΔROC-AUC vs. DES")
    styled_legend(b, loc="lower left")
    fig.tight_layout(w_pad=2.0)
    return fig


# -------------------------------------------------------- 10 calibration + shallow-vs-deep Test AUC
def _reliability(y, p, n_bins=5):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    xs, ys = [], []
    for k in range(n_bins):
        m = idx == k
        if m.sum() >= 2:
            xs.append(p[m].mean())
            ys.append(y[m].mean())
    return np.array(xs), np.array(ys)


def _field_aucs(mid: str) -> tuple[float, float]:
    key = MODELS[mid]["key"]
    A = track_a("test")
    if key == "prob_snn_main":
        m = A[["snid", "y", "field_tier"]].assign(p=A["prob_snn_main"].to_numpy(float))
    else:
        d = _pred(key)
        if "split" in d:
            d = d[d["split"] == "test"]
        m = A[["snid", "y", "field_tier"]].merge(d[["snid", "p_ia"]].rename(columns={"p_ia": "p"}),
                                                 on="snid", how="left")
    m = m[np.isfinite(m["p"])]
    sh = m[m["field_tier"] == "shallow"]
    dp = m[m["field_tier"] == "deep"]
    return float(roc_auc_score(sh["y"], sh["p"])), float(roc_auc_score(dp["y"], dp["p"]))


def fig_10():
    fig, (a, b) = new_fig((12.6, 5.1))
    a.plot([0, 1], [0, 1], color="#888888", lw=1.4, ls="--", label="Perfect")
    cal_specs = (("M1", "o"), ("M6", "^"), ("DES", "P"), ("M10", "D"), ("GPP_pa", "s"))
    for mid, mk in cal_specs:
        y, p = scores(mid, "test", calibrated=False)
        brier = float(np.mean((p - y) ** 2))
        ls = "--" if mid == "DES" else "-"
        x, f = _reliability(y, p)
        a.plot(x, f, color=MODELS[mid]["color"], marker=mk, ms=7.2, mec="white", mew=1.0, lw=LW, ls=ls,
               label=f"{SHORT[mid]} ({brier:.3f})")
    a.set_xlim(-0.02, 1.02)
    a.set_ylim(-0.02, 1.04)
    style_presentation_ax(a, "Mean Predicted P(Ia)", "Observed SN Ia Fraction", "Test Calibration & Brier Score")
    styled_legend(a, loc="lower right", title="Model (Test Brier)", title_fontsize=10, fontsize=9.2)

    field_mids = ["M1", "M7", "M6", "DES", "M8", "M10", "GPP_pa", "GPP_dm"]
    field_tick = {
        "M1": "M1\nSNN", "M7": "M7\nTab", "M6": "M6\nSSL", "DES": "DES\nSNN",
        "M8": "M8\nlc_only", "M10": "M10*\nGP-Net", "GPP_pa": "GPPatch\nphot", "GPP_dm": "GPPatch\ndes_m",
    }
    sh_v, dp_v = zip(*[_field_aucs(mid) for mid in field_mids])
    xf = np.arange(len(field_mids))
    w = 0.36
    b.bar(xf - w / 2, sh_v, width=w * 0.92, color="#0072B2", label="Shallow (n=58)", edgecolor="white", lw=0.7)
    b.bar(xf + w / 2, dp_v, width=w * 0.92, color="#D55E00", label="Deep (n=18)", edgecolor="white", lw=0.7)
    b.axhline(0.990, color="#777777", ls=":", lw=1.6, label="0.990 Target")
    b.set_xticks(xf, [field_tick[m] for m in field_mids], fontsize=9.8)
    b.set_xlim(-0.55, len(field_mids) - 0.45)
    b.set_ylim(0.64, 1.08)
    style_presentation_ax(b, "Model", "Test ROC-AUC", "Shallow vs. Deep Field Test AUC")
    styled_legend(b, loc="upper center", ncol=3, columnspacing=0.9, borderaxespad=0.35)
    fig.tight_layout(w_pad=2.2)
    return fig


# ----------------------------------------------------------- 11 M10* vs. DES + subtype OOF errors
SUBTYPE_CATS = [("SNIa", "SN Ia\nFN"), ("CC_II", "CC II\nFP"), ("CC_Ibc", "CC Ibc\nFP"), ("SLSN", "SLSN\nFP"),
                ("AGN", "AGN\nFP"), ("M-Star", "M-Star\nFP")]
STACK_COLORS = {"SNIa": "#0072B2", "CC_II": "#D55E00", "CC_Ibc": "#E69F00", "SLSN": "#CC79A7", "AGN": "#009E73",
                "M-Star": "#56B4E9", "TDE": "#999999"}
SUBTYPE_MODELS = ["M1", "M6", "DES", "M8", "M9", "M10", "M11"]


def subtype_errors(mid: str) -> dict:
    """Train-OOF errors at τ=0.5 per subtype (Round reports for M8-M11; finite DES rows only)."""
    if mid in ("M8", "M9", "M10", "M11"):
        r, reg = {"M8": (3, "lc_only"), "M9": (3, "phot_all"), "M10": (4, "phot_all"),
                  "M11": (4, "des_matched")}[mid]
        mdl = {"M10": "blend_gp_neural_3arch"}.get(mid)
        R = round_report(r)["regimes"][reg]
        se = R["models"][mdl or R["final_model"]]["oof_train"]["subtype_errors_tau05"]
        return {g: (v.get("FN", v.get("FP", 0)), v["n"]) for g, v in se.items()}
    A = track_a("train")
    if mid == "DES":
        p = A["prob_snn_main"].to_numpy(float)
        ok = np.isfinite(p)
        A, p = A[ok].reset_index(drop=True), p[ok]
    else:
        p = A[["snid"]].merge(_pred(MODELS[mid]["key"])[["snid", "p_oof"]], on="snid", how="left")["p_oof"].to_numpy()
    g, y = A["spec_subtype_group"].astype(str).to_numpy(), A["y"].to_numpy()
    out = {}
    for s in STACK_COLORS:
        m = g == s
        if m.any():
            err = ((p < 0.5) & m & (y == 1)).sum() if s == "SNIa" else ((p >= 0.5) & m).sum()
            out[s] = (int(err), int(m.sum()))
    return out


def fig_11():
    fig, (a, b) = new_fig((12.8, 5.0))
    vt = pd.concat([track_a("val"), track_a("test")], ignore_index=True)
    d10 = _pred(MODELS["M10"]["key"])
    d10 = d10[d10["split"].isin(["val", "test"])][["snid", "p_ia"]]
    m = vt.merge(d10, on="snid", how="inner")
    m = m[np.isfinite(m["prob_snn_main"]) & np.isfinite(m["p_ia"])].reset_index(drop=True)
    cat_groups = [
        ("SN Ia", m["y"] == 1, IA_COLOR, "o", 38, 0.80),
        ("CC II / Ibc", m["spec_subtype_group"].isin(["CC_II", "CC_Ibc"]), NONIA_COLOR, "s", 46, 0.90),
        ("AGN / SLSN", m["spec_subtype_group"].isin(["AGN", "SLSN"]), "#009E73", "^", 56, 0.95),
    ]
    for lab, mask, c, mk, sz, al in cat_groups:
        sub = m[mask]
        a.scatter(sub["prob_snn_main"], sub["p_ia"], c=c, marker=mk, s=sz, alpha=al, edgecolors="white",
                  linewidths=0.6, label=f"{lab} (n={len(sub)})", zorder=3)
    a.axvline(0.5, color="#777777", ls="--", lw=1.2)
    a.axhline(0.5, color="#777777", ls="--", lw=1.2)
    a.set_xlim(-0.04, 1.04)
    a.set_ylim(-0.04, 1.04)
    style_presentation_ax(a, "DES PROB_SNN P(Ia)", "M10* GP-Neural P(Ia)", f"M10* vs. DES (Val+Test, n={len(m)})")
    styled_legend(a, loc="center", bbox_to_anchor=(0.48, 0.27))

    E = {mid: subtype_errors(mid) for mid in SUBTYPE_MODELS}
    xb = np.arange(len(SUBTYPE_MODELS))
    bottom = np.zeros(len(SUBTYPE_MODELS))
    for g, c in STACK_COLORS.items():
        v = np.array([E[mid].get(g, (0, 0))[0] for mid in SUBTYPE_MODELS], float)
        if v.sum() == 0:
            continue
        lab = "SN Ia FN" if g == "SNIa" else f"{g.replace('_', ' ')} FP"
        b.bar(xb, v, bottom=bottom, width=0.62, color=c, label=lab, edgecolor="white", linewidth=1.0)
        bottom += v
    for xi, t in zip(xb, bottom):
        b.text(xi, t + 0.8, f"{int(t)}", ha="center", va="bottom", fontsize=11.0, fontweight="bold")
    err_tick = {
        "M1": "M1\nSNN", "M6": "M6\nSSL TF", "DES": "DES\nSNN",
        "M8": "M8\nlc_only", "M9": "M9\nphot_all", "M10": "M10*\nGP-Net", "M11": "M11\ndes_m",
    }
    b.set_xticks(xb, [err_tick[m] for m in SUBTYPE_MODELS], fontsize=10.0)
    b.set_ylim(0, bottom.max() * 1.15)
    style_presentation_ax(b, "Model", "Train OOF Errors (τ=0.5)", "Train OOF Errors by Subtype")
    styled_legend(b, loc="upper right")
    fig.tight_layout(w_pad=2.2)
    return fig


# ===================================================== 12-14 Zenodo 3265189 sim-only 5-fold suite
ZEN_SUMMARY = ROOT / "docs" / "zenodo_3265189_summary.json"
ZEN_PREDS = ROOT / "docs" / "zenodo_3265189_real_des_spec_preds.parquet"
#: Zenodo sim-only models (key, short label, color, marker); Okabe-Ito-like hues per family
ZEN = {
    "M1s": ("z32_snn_baseline_phot", "M1_sim SNN", "#0072B2", "o"),
    "M2s": ("z32_snn_mcdropout_phot", "M2_sim MC-Drop", "#56B4E9", "o"),
    "M3s": ("z32_snn_bbb_phot", "M3_sim BBB", "#CC79A7", "o"),
    "M1zs": ("z32_snn_baseline_hostz", "M1_sim +host-z", "#004C7A", "o"),
    "M4s": ("z32_tfx_scratch_xgb", "M4_sim Scratch TF", "#E69F00", "s"),
    "M5s": ("z32_tfx_pretrained_linear", "M5_sim SSL TF+Lin", "#999999", "s"),
    "M6s": ("z32_tfx_pretrained_xgb", "M6_sim SSL TF+XGB", "#009E73", "s"),
    "M7s": ("z32_tab_xgb", "M7_sim Tabular", "#D55E00", "s"),
    "GPRs": ("z32_gp_resnet21_phot", "GPResNet21_sim", "#882255", "D"),
    "GPPs": ("z32_gp_patch_tfm_phot", "GPPatch_sim", "#AA7700", "D"),
    "GPBs": ("z32_gp_bigru_phot", "GPBiGRU_sim", "#44AA99", "D"),
    "GBs": ("z32_gp_gbdt_phot", "GP-GBDT_sim", "#117733", "D"),
    "M10s": ("z32_blend_gp_neural_3arch_phot", "M10_sim GP-Neural", "#CC3311", "D"),
    "M8s": ("z32_blend_gp_hybrid_phot", "M8_sim Hybrid", "#332288", "D"),
    "M11s": ("z32_blend_gp_hybrid_hostz", "M11_sim +host-z", "#EE3377", "D"),
}
ZEN_FAMILY_ORDER = ["M1s", "M2s", "M3s", "M1zs", "M4s", "M5s", "M6s", "M7s", "GPRs", "GPPs", "GPBs", "GBs",
                    "M10s", "M8s", "M11s"]
REAL_ADAPTED = {"M8": ("ref_M8", "M8 real-adapted"), "M10": ("ref_M10", "M10* real-adapted"),
                "M11": ("ref_M11", "M11 real-adapted"), "GPPatch": ("ref_GPPatch", "GPPatch real-adapted")}


@lru_cache(None)
def zen_summary() -> dict:
    return json.loads(ZEN_SUMMARY.read_text())


@lru_cache(None)
def zen_preds() -> pd.DataFrame:
    return pd.read_parquet(ZEN_PREDS)


def _zen_present(ids):
    S = zen_summary()["models"]
    return [i for i in ids if ZEN[i][0] in S]


def zen_top_gp() -> str:
    """Zenodo GP-grid family member with the best real All-Spec ROC-AUC (phot-only)."""
    S = zen_summary()["models"]
    cand = [i for i in ("GPRs", "GPPs", "GPBs", "GBs", "M10s", "M8s") if ZEN[i][0] in S]
    return max(cand, key=lambda i: S[ZEN[i][0]]["real"]["all_spec"]["roc_auc"])


def _zen_scores(col: str, mask=None):
    P = zen_preds()
    if mask is not None:
        P = P[mask(P)]
    y, p = P["y"].to_numpy(int), P[col].to_numpy(float)
    ok = np.isfinite(p)
    return y[ok], p[ok]


def fig_12():
    S = zen_summary()
    fig, (a, b) = new_fig((13.4, 6.0))
    ids = _zen_present(ZEN_FAMILY_ORDER)
    yy = np.arange(len(ids))[::-1]
    specs = (("oof", None, "Sim OOF (N≈1.98M)", "o", "#222222", 0.24),
             ("real", "sn_only_ia_vs_cc", "Real Ia vs CC (N=436)", "s", "#0072B2", 0.0),
             ("real", "all_spec", "Real All-Spec (N=508)", "D", "#D55E00", -0.24))
    for blk, sub, lab, mk, c, dy in specs:
        v = [S["models"][ZEN[i][0]][blk]["roc_auc"] if sub is None else S["models"][ZEN[i][0]][blk][sub]["roc_auc"]
             for i in ids]
        a.plot(v, yy + dy, ls="none", marker=mk, ms=7.6, color=c, mec="white", mew=0.8, label=lab, zorder=3)
    for y, i in zip(yy, ids):
        m = S["models"][ZEN[i][0]]
        a.plot([m["real"]["all_spec"]["roc_auc"], m["oof"]["roc_auc"]], [y, y], color="#cccccc", lw=1.0, zorder=1)
    des = S["des_prob_snn"]
    a.axvline(des["all_spec"]["roc_auc"], color=SPINE_COLOR, ls="--", lw=1.4,
              label=f"DES All-Spec ({des['all_spec']['roc_auc']:.3f})")
    a.set_yticks(yy, [ZEN[i][1] for i in ids], fontsize=9.6)
    a.set_ylim(-0.7, len(ids) - 0.3)
    lo = min(min(min(S["models"][ZEN[i][0]]["real"]["all_spec"]["roc_auc"],
                     S["models"][ZEN[i][0]]["real"]["sn_only_ia_vs_cc"]["roc_auc"]) for i in ids), des["all_spec"]["roc_auc"])
    a.set_xlim(max(0.0, np.floor((lo - 0.02) * 20) / 20), 1.004)
    style_presentation_ax(a, "ROC-AUC", "Zenodo 3265189 Model", "Sim OOF vs. Real DES Spectroscopic")
    styled_legend(a, loc="lower left", fontsize=8.8)

    t_ids = _zen_present(["M1s", "M6s", "M7s", "GPPs", "M10s", "M8s", "M11s"])
    rows = [(ZEN[i][1], S["models"][ZEN[i][0]]["real"]["test"], ZEN[i][2], "Sim-only") for i in t_ids]
    rows.append(("DES PROB_SNN", des["test"], "#222222", "DES"))
    for mid, (col, lab) in REAL_ADAPTED.items():
        ref = S["reference_real_adapted"].get(mid)
        if ref:
            rows.append((lab, ref["test"], MODELS.get(mid if mid != "GPPatch" else "GPP_lc", {}).get("color", "#777777"),
                         "Real-adapted"))
    yb = np.arange(len(rows))[::-1]
    mk = {"Sim-only": ("o", True), "DES": ("s", False), "Real-adapted": ("D", False)}
    lo_b = min(min(r[1]["roc_auc"], (r[1].get("roc_auc_ci95") or [1, 1])[0]) for r in rows)
    x0 = max(0.0, np.floor((lo_b - 0.06) * 50) / 50)
    for y, (lab, r, c, cat) in zip(yb, rows):
        ci = r.get("roc_auc_ci95")
        if ci:
            b.plot(ci, [y, y], color=c, lw=2.2, solid_capstyle="round", zorder=2)
        m_, filled = mk[cat]
        b.plot(r["roc_auc"], y, marker=m_, ms=9, mew=2.0, mec=c, mfc=c if filled else "white", ls="none", zorder=3)
        b.text(1.0 + 0.012 * max(1.0 - x0, 0.1) / 0.1, y, f"{r['roc_auc']:.3f}", va="center", ha="left", fontsize=9.4,
               fontweight="bold", color=c)
    if any(r[3] == "Sim-only" for r in rows) and any(r[3] != "Sim-only" for r in rows):
        b.axhline(yb[len([r for r in rows if r[3] == "Sim-only"])] + 0.5, color="#999999", lw=0.9, ls="-")
    b.set_yticks(yb, [r[0] for r in rows], fontsize=9.6)
    b.set_ylim(-0.7, len(rows) - 0.3)
    step = 0.02 if 1.0 - x0 <= 0.12 else (0.05 if 1.0 - x0 <= 0.35 else 0.1)
    x0 = np.floor(x0 / step) * step
    b.set_xlim(x0, 1.0 + 0.16 * (1.0 - x0))
    b.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(np.round(np.arange(x0, 1.0001, step), 2)))
    style_presentation_ax(b, f"Locked Test ROC-AUC [95% CI] (n={S['dataset']['n_test']})", "Model",
                          "Locked Test: Sim-Only vs. Real-Adapted")
    styled_legend(b, [Line2D([], [], marker="o", ls="none", ms=8, mfc="#555555", mec="#555555"),
                      Line2D([], [], marker="s", ls="none", ms=8, mfc="white", mec="#222222", mew=2),
                      Line2D([], [], marker="D", ls="none", ms=8, mfc="white", mec="#555555", mew=2)],
                  ["Zenodo sim-only (5-fold)", "DES PROB_SNN", "Real-adapted (Track A)"], loc="lower left",
                  fontsize=8.8)
    fig.tight_layout(w_pad=2.0)
    return fig


ZEN_CURVE_POOL = ("GPRs", "GPPs", "GPBs", "GBs", "M10s", "M8s", "M11s", "M6s", "M4s", "M7s", "M1zs")


def zen_curve_ids(max_new: int = 5) -> list[str]:
    """ROC focus: the Zenodo models that beat M1_sim SuperNNova on real All-Spec AUC (best ``max_new``),
    followed by the M1_sim SuperNNova baseline."""
    S = zen_summary()["models"]
    base = S[ZEN["M1s"][0]]["real"]["all_spec"]["roc_auc"]
    better = [i for i in _zen_present(ZEN_CURVE_POOL) if S[ZEN[i][0]]["real"]["all_spec"]["roc_auc"] > base]
    better = sorted(better, key=lambda i: -S[ZEN[i][0]]["real"]["all_spec"]["roc_auc"])[:max_new]
    return better + ["M1s"]


def _semilog_x_axis(ax, xticks, xlim, ylim, yticks):
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(xticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(yticks, [f"{v:g}" for v in yticks])


def fig_13():
    """Left: smooth 5-fold OOF semi-log ROC on all 1.98M Zenodo sims (500-point log FPR grid 1e-4..1).
    Right: the same models on the real DES spectroscopic sample (N=508) + DES PROB_SNN. Linear TPR."""
    S = zen_summary()
    fig, (a, b) = new_fig((14.6, 5.3))
    ids = zen_curve_ids()
    styles = {i: (ZEN[i][2], (0, (4, 1.6)) if i == "M1s" else "-") for i in ids}
    grid = np.asarray(S["oof_roc_fpr_grid"])
    a.plot(grid, grid, color="#999999", ls=":", lw=1.0, zorder=1)
    for i in ids:
        m = S["models"][ZEN[i][0]]
        c, ls = styles[i]
        a.plot(grid, m["oof_roc_curve_tpr"], color=c, ls=ls, lw=LW - 0.3, label=f"{ZEN[i][1]}  {m['oof']['roc_auc']:.4f}",
               zorder=3)
    _semilog_x_axis(a, [1e-4, 1e-3, 0.01, 0.1, 1.0], (1e-4, 1.15), (0.0, 1.01), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    style_presentation_ax(a, "False Positive Rate (log scale)", "True Positive Rate",
                          f"Zenodo 5-Fold OOF Semi-Log ROC (N={S['dataset']['n_sims'] / 1e6:.2f}M)")
    styled_legend(a, loc="lower right", title="Sim OOF ROC-AUC", title_fontsize=9.5, fontsize=8.6)

    P = zen_preds()
    nneg = int((P["y"] == 0).sum())
    x_floor = 0.5 / nneg
    curves = [(ZEN[i][0], ZEN[i][1], *styles[i]) for i in ids] + [("prob_snn_main", "DES PROB_SNN", "#222222", "--")]
    b.axvline(1.0 / nneg, color="#bbbbbb", ls=":", lw=1.0, zorder=1)
    xs_diag = np.geomspace(x_floor, 1.0, 200)
    b.plot(xs_diag, xs_diag, color="#999999", ls=":", lw=1.0, zorder=1)
    tpr_at_5pct = []
    for col, lab, c, ls in curves:
        y, p = _zen_scores(col)
        fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
        auc = roc_auc_score(y, p)
        tpr_at_5pct.append(float(tpr[np.searchsorted(fpr, 0.05, side="right") - 1]))
        if len(fpr) > 1 and fpr[0] == 0.0 and tpr[0] == 0.0 and fpr[1] == 0.0 and tpr[1] > 0.0:
            fpr, tpr = fpr[1:], tpr[1:]
        b.plot(np.where(fpr > 0, fpr, x_floor), tpr, color=c, ls=ls, lw=LW - 0.3, drawstyle="steps-post",
               label=f"{lab}  {auc:.3f}", zorder=3)
    if min(tpr_at_5pct) >= 0.6:     # zoom on the high-TPR band only when every curve stays inside it
        ylim_b, yt_b = (0.5, 1.008), [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    else:
        ylim_b, yt_b = (0.0, 1.01), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    _semilog_x_axis(b, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], (x_floor * 0.8, 1.15), ylim_b, yt_b)
    style_presentation_ax(b, "False Positive Rate (log scale)", "True Positive Rate",
                          f"Real DES Spec Semi-Log ROC (N={len(P)})")
    if ylim_b[0] == 0.5:
        styled_legend(b, loc="lower right", title="Real All-Spec ROC-AUC", title_fontsize=9.5, fontsize=8.6)
    else:   # a low reference curve crosses every corner: keep the legend outside the data area
        styled_legend(b, loc="center left", bbox_to_anchor=(1.01, 0.5), title="Real All-Spec\nROC-AUC",
                      title_fontsize=9.5, fontsize=8.6)
    fig.tight_layout(w_pad=2.2)
    return fig


ZEN_SUBTYPE_CATS = [("SNIa", "SN Ia\nFN"), ("CC_II", "CC II\nFP"), ("CC_Ibc", "CC Ibc\nFP"), ("SLSN", "SLSN\nFP"),
                    ("AGN", "AGN\nFP")]


def _err_rate(P: pd.DataFrame, col: str, g: str) -> tuple[float, int]:
    m = P["spec_subtype_group"].isin(["SNIa", "SNIa-pec"]) if g == "SNIa" else P["spec_subtype_group"] == g
    p = P.loc[m, col].to_numpy(float)
    p = p[np.isfinite(p)]
    rate = (p < 0.5).mean() if g == "SNIa" else (p >= 0.5).mean()
    return float(rate), int(len(p))


def fig_14():
    fig, (a, b) = new_fig((13.0, 5.3))
    P = zen_preds()
    top = zen_top_gp()
    bars = [(ZEN["M1s"][0], ZEN["M1s"][1], ZEN["M1s"][2]), (ZEN["M6s"][0], ZEN["M6s"][1], ZEN["M6s"][2]),
            (ZEN[top][0], ZEN[top][1], ZEN[top][2]), ("prob_snn_main", "DES PROB_SNN", "#222222")]
    bars = [bb for bb in bars if bb[0] in P.columns]
    x = np.arange(len(ZEN_SUBTYPE_CATS))
    w = 0.8 / len(bars)
    vmax = 0.0
    for j, (col, lab, c) in enumerate(bars):
        v = [_err_rate(P, col, g)[0] for g, _ in ZEN_SUBTYPE_CATS]
        vmax = max(vmax, max(v))
        a.bar(x + (j - (len(bars) - 1) / 2) * w, v, width=w * 0.92, color=c, label=lab, edgecolor="white", lw=0.7,
              hatch="//" if col == "prob_snn_main" else "")
    ns = [_err_rate(P, bars[0][0], g)[1] for g, _ in ZEN_SUBTYPE_CATS]
    a.set_xticks(x, [f"{lab}\n(n={n})" for (_, lab), n in zip(ZEN_SUBTYPE_CATS, ns)], fontsize=9.6)
    a.axvspan(2.5, len(ZEN_SUBTYPE_CATS) - 0.5, color="#f2f2f2", zorder=0)
    a.set_xlim(-0.55, len(ZEN_SUBTYPE_CATS) - 0.45)
    a.set_ylim(0, max(0.1, vmax * 1.55))
    style_presentation_ax(a, "Spectroscopic Subtype (shaded: not simulated)", "Error Rate (τ = 0.5)",
                          "Real DES Spec Errors by Subtype")
    styled_legend(a, loc="upper left", fontsize=9.0)

    col = ZEN[top][0]
    m = P[np.isfinite(P["prob_snn_main"]) & np.isfinite(P[col])].reset_index(drop=True)
    groups = [("SN Ia", m["y"] == 1, IA_COLOR, "o", 34, 0.75),
              ("CC II / Ibc", m["spec_subtype_group"].isin(["CC_II", "CC_Ibc"]), NONIA_COLOR, "s", 44, 0.9),
              ("AGN / SLSN", m["spec_subtype_group"].isin(["AGN", "SLSN"]), "#009E73", "^", 52, 0.95)]
    for lab, mask, c, mk, sz, al in groups:
        sub = m[mask]
        b.scatter(sub["prob_snn_main"], sub[col], c=c, marker=mk, s=sz, alpha=al, edgecolors="white", linewidths=0.6,
                  label=f"{lab} (n={len(sub)})", zorder=3)
    b.axvline(0.5, color="#777777", ls="--", lw=1.2)
    b.axhline(0.5, color="#777777", ls="--", lw=1.2)
    b.set_xlim(-0.04, 1.04)
    b.set_ylim(-0.04, 1.04)
    style_presentation_ax(b, "DES PROB_SNN P(Ia)", f"{ZEN[top][1]} P(Ia)", f"Zenodo Sim-Only vs. DES (N={len(m)})")
    styled_legend(b, loc="center", bbox_to_anchor=(0.50, 0.50), fontsize=9.2)
    fig.tight_layout(w_pad=2.2)
    return fig


# ------------------------------------------------------------------------------------------- main
FIGURES = {
    "01_lightcurves_and_2d_gp_fit": fig_01,
    "02_recreation_roc_and_pr": fig_02,
    "03_recreation_early_epoch_and_ssl_ood": fig_03,
    "04_21ch_gp_colors_and_slopes": fig_04,
    "05_round1_to_4_progression": fig_05,
    "06_gp_neural_architectures_and_generalization": fig_06,
    "07_new_models_oof_and_test_roc": fig_07,
    "07b_new_models_loglog_roc": fig_07b,
    "08_new_models_high_purity_roc_and_pr": fig_08,
    "09_benchmark_forest_and_delta_des": fig_09,
    "10_new_models_calibration_and_field_depth": fig_10,
    "11_new_models_vs_des_and_subtype_errors": fig_11,
    "12_zenodo_sim_5fold_vs_real_des_spec": fig_12,
    "13_zenodo_models_on_real_des_roc_linear_and_loglog": fig_13,
    "14_zenodo_models_real_des_subtype_and_score_dist": fig_14,
}


def build_all(out_dir: Path | None = OUT_DIR, close: bool = True, only=None) -> dict:
    """Build (and, if ``out_dir``, save) every figure (or those whose name starts with one of ``only``);
    raises if any figure breaks the style contract."""
    figs = {}
    for name, fn in FIGURES.items():
        if only and not any(name.startswith(str(o)) for o in only):
            continue
        fig = fn()
        problems = check_figure(fig)
        if problems:
            raise AssertionError(f"{name}: {problems}")
        if out_dir is not None:
            for p in save(fig, name, out_dir):
                print(f"  wrote {p.relative_to(ROOT)}  ({p.stat().st_size / 1024:.0f} KB)")
        figs[name] = fig
        if close:
            plt.close(fig)
    return figs


if __name__ == "__main__":
    import argparse

    _ap = argparse.ArgumentParser(description="Build the presentation figure suite")
    _ap.add_argument("--only", nargs="+", default=None, help="figure-name prefixes, e.g. --only 12 13 14")
    build_all(only=_ap.parse_args().only)
