"""Shared matplotlib style, palette and save helper for the paper figures.

Plot contract: all four spines, x and y labels on every panel, opaque white framed legends placed off the data,
plain numeric ticks, PNG at 300 dpi plus PDF with TrueType (fonttype 42) fonts. Semi-log ROC curves put TPR on a
linear y axis and only FPR on a log x axis.

Colours are the validated reference categorical palette (dataviz skill), assigned in fixed order and always paired
with a second encoding (line style or marker) so no identity is carried by colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAPER_FIG = ROOT / "photometric-sn-classifier-paper" / "figures"
ART = ROOT / "artifacts" / "snana_decam_v1"
PROC = ROOT / "data" / "processed" / "snana_decam_v1"

INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"

# Models: fixed slot order (blue, orange, aqua, violet, magenta); validated adjacent-pair CVD dE >= 12.6.
MODELS = {
    "tf": dict(label="Transformer (this work)", color="#257de0", ls="-", lw=2.0, marker="o"),
    "snn_lstm": dict(label="SuperNNova LSTM (retrained on v1)", color="#f47230", ls="--", lw=1.6, marker="s"),
    "snn_gru": dict(label="SuperNNova GRU (retrained on v1)", color="#00b894", ls="-.", lw=1.6, marker="^"),
    "des_snn": dict(label="DES-SN5YR PROB_SNN", color="#6a4ce2", ls=":", lw=2.0, marker="D"),
    "gp_m10": dict(label="GP-grid CNN M10 (frozen, cropped)", color="#ee7fac", ls=(0, (6, 2)), lw=1.6, marker="v"),
}
# Bands: validated all-pairs (worst CVD dE 8.3); always drawn with distinct markers too.
BANDS = {0: ("g", "#008a17", "o"), 1: ("r", "#ec4647", "s"), 2: ("i", "#6a4ce2", "^"), 3: ("z", "#f2a600", "D")}
# Two-sample comparisons (e.g. simulation vs real, train vs spec-like).
PAIR = ("#257de0", "#f47230")

CLASS_ORDER = ["Ia", "CC_II", "CC_Ibc", "Iax", "91bg", "SLSN", "TDE", "AGN"]
CLASS_LABEL = {"Ia": "SN Ia", "CC_II": "SN II", "CC_Ibc": "SN Ibc", "Iax": "SN Iax", "91bg": "SN 91bg",
               "SLSN": "SLSN-I", "TDE": "TDE", "AGN": "AGN", "Mdwarf": "M dwarf", "Other": "Other"}
CLASS_INDEX_ALL = ("Ia", "CC_II", "CC_Ibc", "Iax", "91bg", "SLSN", "TDE", "AGN", "Mdwarf", "Other")


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
        "ytick.right": True, "axes.spines.top": True, "axes.spines.right": True,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": True, "legend.framealpha": 1.0, "legend.facecolor": "white", "legend.edgecolor": INK2,
        "legend.fancybox": False, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.formatter.useoffset": False, "axes.formatter.use_mathtext": False,
    })


def plain(ax, axis="both"):
    """Plain numeric tick labels (no offsets / scientific notation) on linear axes."""
    for a in ("x", "y"):
        if axis in (a, "both"):
            scale = ax.get_xscale() if a == "x" else ax.get_yscale()
            if scale == "linear":
                f = ScalarFormatter(useOffset=False)
                f.set_scientific(False)
                (ax.xaxis if a == "x" else ax.yaxis).set_major_formatter(f)


def save(fig, name: str, out: Path = PAPER_FIG):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out / f"{name}.png")
