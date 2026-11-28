"""Slide-ready presentation figure suite (PNG @ 300 dpi + vector PDF) for the DES-SN5YR SN Ia classifier.

Covers the status of the baseline recreation (M1-M7) and the new version (Rounds 1-4, M8-M11, 2D
Matérn-3/2 GP grids, GP-Grid neural family) against DES ``PROB_SNNTRAINV19_z``. Reads only cached
artifacts; nothing is retrained.

    .venv/bin/python scripts/build_presentation_plots.py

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

PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
PRED = ARTIFACTS / "predictions"
OUT_DIR = ROOT / "figures" / "presentation"

# ------------------------------------------------------------------------------------------- style
SPINE_COLOR = "#222222"
SPINE_LW = 1.1
LEGEND_KW = dict(frameon=True, facecolor="white", edgecolor="#bbbbbb", framealpha=0.94)
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 13.75, 12.75, 11, 10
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

# Colorblind-safe identities (Okabe-Ito for the recreation, Tol for the new version); fixed per model.
MODELS = {
    "M1": dict(key="snn_baseline_trackA", label="M1 SuperNNova", color="#0072B2"),
    "M2": dict(key="snn_mcdropout_trackA", label="M2 MC-Dropout", color="#56B4E9"),
    "M3": dict(key="snn_bbb_trackA", label="M3 BBB", color="#CC79A7"),
    "M4": dict(key="tfx_scratch_xgb", label="M4 Scratch TF+XGB", color="#E69F00"),
    "M5": dict(key="tfx_pretrained_linear", label="M5 Pretrained TF+Lin", color="#999999"),
    "M6": dict(key="tfx_pretrained_xgb", label="M6 SSL TF+XGB", color="#009E73"),
    "M7": dict(key="tab_xgb", label="M7 Tabular XGB", color="#D55E00"),
    "DES": dict(key="prob_snn_main", label="DES PROB_SNN", color="#222222"),
    "M8": dict(key="r3_blend_gp_heavy_3fam_lc_only", label="M8 (lc_only)", color="#332288"),
    "M9": dict(key="r3_blend_balanced_3fam_phot_all", label="M9 (phot_all)", color="#44AA99"),
    "M10": dict(key="r4_blend_gp_neural_3arch_phot_all", label="M10* GP-Neural", color="#CC3311"),
    "M11": dict(key="r4_blend_gp55_plus_joint5_des_matched", label="M11 (des_matched)", color="#EE3377"),
    "GPP_lc": dict(key="r4_gp_patch_tfm_lc_only", label="GPPatchTfm (lc_only)", color="#AA7700"),
    "GPP_pa": dict(key="r4_gp_patch_tfm_phot_all", label="GPPatchTfm (phot_all)", color="#AA7700"),
    "GPP_dm": dict(key="r4_gp_patch_tfm_des_matched", label="GPPatchTfm (des_m)", color="#AA7700"),
}
BAND_COLORS = {0: "#009E73", 1: "#D55E00", 2: "#882255", 3: "#222222"}
BAND_NAMES = ("g", "r", "i", "z")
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
                if len(t.get_text()) > 28:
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


# ------------------------------------------------------------------------------- 01 light curves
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


def _plot_lc(ax, snid: int, title: str, legend: bool):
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
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        handles += [Line2D([], [], color="#555555", marker="o", ls="none", ms=5),
                    Patch(facecolor="#555555", alpha=0.25)]
        labels += ["Observed", "GP ±1σ"]
        styled_legend(ax, handles, labels, loc="upper right", ncol=2, columnspacing=1.0, handlelength=1.6)


def fig_01():
    fig, (a, b) = new_fig((12.2, 4.8))
    _plot_lc(a, SN_IA_EXAMPLE, "SN Ia Example", True)
    _plot_lc(b, SN_II_EXAMPLE, "Core-Collapse SN II Example", True)
    fig.tight_layout(w_pad=2.2)
    return fig


# ------------------------------------------------------------------------- 02 / 05 ROC & PR
def _roc_pr(ax_roc, ax_pr, mids, zoom: bool, title_suffix: str = ""):
    """Test ROC + PR. Zoomed view: one shared legend (ROC-AUC / AP) in the empty PR corner so no box
    covers a curve in the crowded high-purity ROC window."""
    for mid in mids:
        y, p = scores(mid, "test")
        m = MODELS[mid]
        recreation = mid in ("M1", "M2", "M3", "M4", "M5", "M6", "M7")
        ls = "--" if mid == "DES" else ((0, (4, 1.6)) if (zoom and recreation) else "-")
        lw = 2.2 if (zoom and recreation) else LW
        fpr, tpr, _ = roc_curve(y, p)
        auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
        ax_roc.plot(fpr, tpr, color=m["color"], ls=ls, lw=lw, drawstyle="steps-post", label=f"{m['label']}  {auc:.3f}")
        pr, rc, _ = precision_recall_curve(y, p)
        lab = f"{SHORT.get(mid, m['label'])}  {auc:.3f}/{ap:.3f}".replace("0.", ".") if zoom else f"{m['label']}  {ap:.3f}"
        ax_pr.plot(rc, pr, color=m["color"], ls=ls, lw=lw, drawstyle="steps-post", label=lab)
    if zoom:
        ax_roc.set_xlim(0, 0.30)
        ax_roc.set_ylim(0.70, 1.005)
        ax_pr.set_xlim(0.50, 1.005)
        ax_pr.set_ylim(0.75, 1.005)
    else:
        ax_roc.plot([0, 1], [0, 1], color="#999999", lw=1.0, ls=":")
        ax_roc.set_xlim(-0.01, 1.01)
        ax_roc.set_ylim(-0.01, 1.01)
        ax_pr.set_xlim(-0.01, 1.01)
        ax_pr.set_ylim(0.55, 1.01)
    style_presentation_ax(ax_roc, "False Positive Rate", "True Positive Rate", f"Test ROC{title_suffix}")
    style_presentation_ax(ax_pr, "Recall (Efficiency)", "Precision (Purity)", f"Test Precision–Recall{title_suffix}")
    if zoom:
        styled_legend(ax_pr, loc="lower left", title="ROC-AUC / Avg. Precision", title_fontsize=10)
    else:
        styled_legend(ax_roc, loc="lower right", title="ROC-AUC", title_fontsize=10)
        styled_legend(ax_pr, loc="lower center", bbox_to_anchor=(0.55, 0.02), title="Avg. Precision",
                      title_fontsize=10)


def fig_02():
    fig, (a, b) = new_fig((12.2, 5.0))
    _roc_pr(a, b, ["M1", "M2", "M3", "M4", "M6", "M7", "DES"], zoom=False)
    fig.tight_layout(w_pad=2.2)
    return fig


def fig_05():
    fig, (a, b) = new_fig((12.2, 5.0))
    _roc_pr(a, b, ["M1", "M6", "DES", "M8", "M10", "M11", "GPP_pa"], zoom=True, title_suffix=" (High Purity)")
    fig.tight_layout(w_pad=2.2)
    return fig


# --------------------------------------------------------------------- 03 calibration + SSL
def _reliability(y, p, n_bins=5):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    xs, ys, ns = [], [], []
    for k in range(n_bins):
        m = idx == k
        if m.sum() >= 2:
            xs.append(p[m].mean())
            ys.append(y[m].mean())
            ns.append(m.sum())
    return np.array(xs), np.array(ys), np.array(ns)


def fig_03():
    fig, (a, b) = new_fig((12.2, 4.9))
    a.plot([0, 1], [0, 1], color="#888888", lw=1.4, ls="--", label="Perfect")
    markers = {"M1": "o", "M3": "s", "M6": "^", "M10": "D"}
    for mid in ("M1", "M3", "M6", "M10"):
        y, p = scores(mid, "test", calibrated=(mid == "M10"))
        x, f, n = _reliability(y, p)
        a.plot(x, f, color=MODELS[mid]["color"], marker=markers[mid], ms=7.5, mec="white", mew=1.0, lw=LW,
               label=MODELS[mid]["label"])
    a.set_xlim(-0.02, 1.02)
    a.set_ylim(-0.02, 1.02)
    style_presentation_ax(a, "Mean Predicted P(Ia)", "Observed SN Ia Fraction", "Calibration (Test)")
    styled_legend(a, loc="upper left")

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
    style_presentation_ax(b, "Spectroscopic Class", "Masked Huber Loss", "SSL Reconstruction (Val+Test)")
    styled_legend(b, [Patch(facecolor=matplotlib.colors.to_rgba(IA_COLOR, 0.45), edgecolor="#444444"),
                      Patch(facecolor=matplotlib.colors.to_rgba(NONIA_COLOR, 0.45), edgecolor="#444444")],
                  ["SN Ia", "Non-Ia"], loc="upper left")
    fig.tight_layout(w_pad=2.2)
    return fig


# -------------------------------------------------------------------------- 04 round progression
REGIMES = ("lc_only", "phot_all", "des_matched")
STAGES = ["Baseline\n(M6)", "R1", "R2", "R3", "R4"]


def _winner(i, reg):
    R = round_report(i)["regimes"][reg]
    return R["models"][R["final_model"]]


def fig_04():
    fig, (a, b) = new_fig((12.2, 4.9))
    sa = summary_all()
    m6 = sa.loc[MODELS["M6"]["key"]]
    des = round_report(4)["des_prob_snn_main"]
    x = np.arange(len(STAGES))
    for ax, split, col in ((a, "oof_train", "oof_roc_auc"), (b, "test", "test_roc_auc")):
        for reg in REGIMES:
            vals = [float(m6[col])] + [_winner(i, reg)[split]["roc_auc"] for i in range(1, 5)]
            ax.plot(x, vals, color=REGIME_COLORS[reg], marker="o", ms=7.5, mec="white", mew=1.0, lw=LW, label=reg)
        for mid, dx, mk in (("M10", 0.16, "D"), ("GPP_pa", -0.16, "s")):
            ax.plot(x[-1] + dx, float(sa.loc[MODELS[mid]["key"], col]), marker=mk, ms=9, ls="none", mfc="white",
                    mec=MODELS[mid]["color"], mew=2.2, label=MODELS[mid]["label"].replace("GPPatchTfm (phot_all)", "GPPatchTfm phot_all"))
        ax.set_xticks(x, STAGES)
        ax.set_xlim(-0.35, len(STAGES) - 0.55)
    a.axhline(des["train"]["roc_auc"], color=SPINE_COLOR, ls="--", lw=1.6, label=f"DES ({des['train']['roc_auc']:.3f})")
    b.axhline(0.990, color="#777777", ls=":", lw=1.8, label="0.990 Target")
    b.axhline(des["test"]["roc_auc"], color=SPINE_COLOR, ls="--", lw=1.6, label=f"DES ({des['test']['roc_auc']:.3f})")
    a.set_ylim(0.950, 1.0)
    b.set_ylim(0.975, 0.997)
    style_presentation_ax(a, "Optimization Stage", "Train OOF ROC-AUC", "5-Fold Train OOF (n=356)")
    style_presentation_ax(b, "Optimization Stage", "Test ROC-AUC", "Locked Test (n=76)")
    styled_legend(a, loc="lower right", ncol=2, columnspacing=1.0)
    styled_legend(b, loc="lower right", ncol=2, columnspacing=1.0)
    fig.tight_layout(w_pad=2.2)
    return fig


# ------------------------------------------------------------------------- 06 forest + paired Δ
FOREST = ["M1", "M4", "M6", "M7", "DES", "M8", "M9", "M10", "M11", "GPP_lc", "GPP_pa", "GPP_dm"]
HOLLOW = {"DES", "M10", "GPP_lc", "GPP_pa", "GPP_dm"}
SHORT = {"M1": "M1 SuperNNova", "M4": "M4 Scratch TF", "M6": "M6 SSL TF", "M7": "M7 Tabular", "DES": "DES PROB_SNN",
         "M8": "M8 lc_only", "M9": "M9 phot_all", "M10": "M10* GP-Neural", "M11": "M11 des_matched",
         "GPP_lc": "GPPatch lc_only", "GPP_pa": "GPPatch phot_all", "GPP_dm": "GPPatch des_m"}


def fig_06():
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


# -------------------------------------------------------------------------- 07 subtype errors
SUBTYPE_CATS = [("SNIa", "SN Ia\nFN"), ("CC_II", "CC II\nFP"), ("CC_Ibc", "CC Ibc\nFP"), ("SLSN", "SLSN\nFP"),
                ("AGN", "AGN\nFP"), ("M-Star", "M-Star\nFP")]
STACK_COLORS = {"SNIa": "#0072B2", "CC_II": "#D55E00", "CC_Ibc": "#E69F00", "SLSN": "#CC79A7", "AGN": "#009E73",
                "M-Star": "#56B4E9", "TDE": "#999999"}
SUBTYPE_MODELS = ["M1", "M6", "DES", "M8", "M9"]


def subtype_errors(mid: str) -> dict:
    """Train-OOF errors at τ=0.5 per subtype: ``{group: (n_err, n)}`` (Round reports for M8/M9)."""
    if mid in ("M8", "M9"):
        reg = "lc_only" if mid == "M8" else "phot_all"
        se = _winner(3, reg)["oof_train"]["subtype_errors_tau05"]
        return {g: (v.get("FN", v.get("FP", 0)), v["n"]) for g, v in se.items()}
    A = track_a("train")
    if mid == "DES":
        p = np.nan_to_num(A["prob_snn_main"].to_numpy(float), nan=0.0)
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


def fig_07():
    fig, (a, b) = new_fig((12.2, 4.9))
    E = {mid: subtype_errors(mid) for mid in SUBTYPE_MODELS}
    x = np.arange(len(SUBTYPE_CATS))
    w = 0.16
    for k, mid in enumerate(SUBTYPE_MODELS):
        rates = [100 * E[mid].get(g, (0, 1))[0] / E[mid].get(g, (0, 1))[1] for g, _ in SUBTYPE_CATS]
        a.bar(x + (k - 2) * w, rates, width=w * 0.92, color=MODELS[mid]["color"], label=MODELS[mid]["label"],
              edgecolor="white", linewidth=0.6)
    a.set_xticks(x, [lab for _, lab in SUBTYPE_CATS])
    a.set_xlim(-0.55, len(x) - 0.45)
    a.set_ylim(0, 118)
    style_presentation_ax(a, "Spectroscopic Subtype", "Train OOF Error Rate [%]", "Error Rate by Subtype")
    styled_legend(a, loc="upper center", bbox_to_anchor=(0.43, 0.99))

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
        b.text(xi, t + 0.9, f"{int(t)}", ha="center", va="bottom", fontsize=11.5, fontweight="bold")
    b.set_xticks(xb, [MODELS[m]["label"].replace(" (", "\n(").replace("SuperNNova", "SNN").replace("PROB_SNN", "\nPROB_SNN")
                      .replace("SSL TF+XGB", "SSL TF") for m in SUBTYPE_MODELS])
    b.set_ylim(0, bottom.max() * 1.16)
    style_presentation_ax(b, "Model", "Train OOF Errors (of 356)", "Total Errors by Subtype")
    styled_legend(b, loc="upper right")
    fig.tight_layout(w_pad=2.2)
    return fig


# ----------------------------------------------------------- 08 family generalization + early epoch
FAMILIES = [("GP-Grid\nNeural", lambda k: k.startswith("fam_gp")), ("Sim+Real\nGBDT", lambda k: k == "fam_joint5"),
            ("Real+Prior", lambda k: k == "fam_prior_kernel"), ("Sim-Only", lambda k: k == "sim_prior_ens4")]


def family_means() -> pd.DataFrame:
    rows = []
    for name, f in FAMILIES:
        v = [(m["oof_train"]["roc_auc"], m["val"]["roc_auc"], m["test"]["roc_auc"])
             for i in (3, 4) for R in round_report(i)["regimes"].values() for k, m in R["models"].items() if f(k)]
        v = np.array(v)
        rows.append(dict(family=name, n=len(v), oof=v[:, 0].mean(), val=v[:, 1].mean(), test=v[:, 2].mean(),
                         gap=(v[:, 2] - v[:, 0]).mean()))
    return pd.DataFrame(rows)


def fig_08():
    fig, (a, b) = new_fig((12.2, 4.9))
    F = family_means()
    x = np.arange(len(F))
    w = 0.26
    for k, (col, lab, c) in enumerate((("oof", "Train OOF", "#0072B2"), ("val", "Val", "#56B4E9"),
                                       ("test", "Test", "#E69F00"))):
        a.bar(x + (k - 1) * w, F[col], width=w * 0.92, color=c, label=lab, edgecolor="white", linewidth=0.6)
    for xi, (_, r) in zip(x, F.iterrows()):
        a.text(xi, max(r.oof, r.val, r.test) + 0.0012, f"Δ {r.gap:+.3f}", ha="center", va="bottom", fontsize=10.5,
               fontweight="bold", color=SPINE_COLOR)
    a.set_xticks(x, F["family"])
    a.set_ylim(0.955, 1.009)
    style_presentation_ax(a, "Model Family", "Mean ROC-AUC", "OOF→Test by Family (R3+R4)")
    styled_legend(a, loc="upper center", ncol=3, columnspacing=1.0, borderaxespad=0.35)

    ee = pd.read_csv(ARTIFACTS / "benchmarks" / "early_epoch.csv")
    order = [3.0, 7.0, 14.0, 30.0]
    xs = np.arange(len(order) + 1)
    for mid, mk in (("M1", "o"), ("M4", "s"), ("M6", "^"), ("M7", "D")):
        d = ee[ee["key"] == MODELS[mid]["key"]]
        anc = d[d["mode"] == "anchor"].set_index("delta_days").loc[order, "roc_auc"].to_numpy()
        full = d.loc[d["mode"] == "full", "roc_auc"].iloc[0]
        b.plot(xs, np.r_[anc, full], color=MODELS[mid]["color"], marker=mk, ms=7.5, mec="white", mew=1.0, lw=LW,
               label=MODELS[mid]["label"])
    b.set_xticks(xs, ["3", "7", "14", "30", "Full"])
    b.set_ylim(0.76, 1.0)
    style_presentation_ax(b, "Days Since First Detection", "Test ROC-AUC", "Early-Epoch Classification")
    styled_legend(b, loc="lower right")
    fig.tight_layout(w_pad=2.2)
    return fig


# ------------------------------------------------------------------------------------------- main
FIGURES = {
    "01_lightcurves_and_2d_gp_fit": fig_01,
    "02_recreation_roc_and_pr": fig_02,
    "03_recreation_calibration_and_ood": fig_03,
    "04_round1_to_4_progression": fig_04,
    "05_new_version_roc_and_pr": fig_05,
    "06_benchmark_forest_and_delta_des": fig_06,
    "07_subtype_contaminant_rates": fig_07,
    "08_gp_neural_generalization_and_early_epoch": fig_08,
}


def build_all(out_dir: Path | None = OUT_DIR, close: bool = True) -> dict:
    """Build (and, if ``out_dir``, save) every figure; raises if any figure breaks the style contract."""
    figs = {}
    for name, fn in FIGURES.items():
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
    build_all()
