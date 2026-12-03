#!/usr/bin/env python
"""Architecture diagram of the light-curve Transformer (SeqTransformerV1 as trained for the paper).

Hyper-parameters are read from a trained checkpoint so the figure cannot drift from the model.

    python scripts/paper/plot_architecture.py [--ckpt artifacts/snana_decam_v1/v1_cv5_f0/finetune_best.pt]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as S  # noqa: E402
from paper_style import plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FILL = {"in": "#eef4fc", "emb": "#fdf0e8", "enc": "#e9f7f3", "pool": "#f3f0fc", "head": "#fbeef4", "note": "#f5f5f5"}
EDGE = {"in": "#257de0", "emb": "#f47230", "enc": "#00a888", "pool": "#6a4ce2", "head": "#e24d8b", "note": "#999999"}


def box(ax, x, y, w, h, text, kind, fs=6.6, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=FILL[kind],
                                ec=EDGE[kind], lw=1.1))
    lines = text.split("\n")
    if bold_first:
        ax.text(x + w / 2, y + h - 1.2, lines[0], ha="center", va="top", fontsize=fs + 0.4, weight="bold",
                color=S.INK)
        if len(lines) > 1:
            ax.text(x + w / 2, y + h - 3.6, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs, color=S.INK,
                    linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=S.INK, linespacing=1.35)


def arrow(ax, p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=1.0, color=S.INK2,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=S.ART / "v1_cv5_f0" / "finetune_best.pt")
    a = ap.parse_args()
    import torch
    c = torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"]
    d, L, H, F, K = c["d_model"], c["n_layers"], c["n_heads"], c["dim_ff"], c["n_freq"]
    S.setup()
    fig = plt.figure(figsize=(7.2, 3.9))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    # 1. input light curve (illustrative Bazin-shaped SN Ia-like curve, regular cadence, Gaussian noise)
    ins = fig.add_axes((0.045, 0.555, 0.15, 0.25))
    rng = np.random.default_rng(4)
    for b, (name, col, mk) in S.BANDS.items():
        t = np.arange(-24, 92, 6.0) + 1.3 * b
        tr, tf = 4.0 + b, 14.0 + 7 * b
        f = (1.0 - 0.12 * b) * np.exp(-t / tf) / (1 + np.exp(-t / tr)) * 1.6
        ins.errorbar(t, f + rng.normal(0, 0.035, len(t)), 0.04, fmt=mk, ms=2.2, color=col, lw=0.5, label=name)
    ins.set_xlabel("Time (d)", fontsize=6, labelpad=1)
    ins.set_ylabel("Flux", fontsize=6, labelpad=1)
    ins.tick_params(labelsize=5, length=2)
    ins.grid(False)
    ins.legend(fontsize=5, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.33), handletextpad=0.1,
               columnspacing=0.6, borderpad=0.3)
    ax.text(11, 52.5, "Input light curve", ha="center", va="top", fontsize=7.2, weight="bold")
    box(ax, 1.5, 4.0, 19, 21.5, "Per-epoch token\n"
        "time since first epoch  $\\Delta t$\nband  $\\in$ {g, r, i, z}\nflux / $s$,  error / $s$\n"
        "asinh(flux / 0.05$s$)\nsigned log(1 + |S/N|)\n\nup to 256 clean epochs,\nall seasons; $s$ = robust\n"
        "flux scale of the light curve", "in")
    arrow(ax, (11, 27.6), (11, 25.9))

    # 2. embeddings
    box(ax, 25, 39.0, 20, 9.0, "Flux features\nMLP 4 $\\to$ %d $\\to$ %d" % (d, d), "emb")
    box(ax, 25, 25.0, 20, 12.0, "Time encoding\n%d log-spaced periods\n0.5 to 1000 d (sin, cos)\n$\\to$ MLP" % K,
        "emb")
    box(ax, 25, 14.5, 20, 8.5, "Band embedding\nlearned, one per filter", "emb")
    box(ax, 25, 1.0, 20, 11.5, "Summary token\nlearned vector + linear map of\n8 globals: log flux scale, log\n"
        "median error, band fractions,\nlog N epochs, log span", "emb", fs=5.6)
    ax.text(47.2, 29.2, "+", fontsize=13, ha="center", va="center", color=S.INK)
    arrow(ax, (45.4, 43.5), (46.6, 30.6))
    arrow(ax, (45.4, 31.0), (46.3, 29.4))
    arrow(ax, (45.4, 18.75), (46.6, 27.9))
    for y in (43.5, 31.0, 18.75, 6.75):
        arrow(ax, (20.9, 14.75), (24.6, y))

    # 3. encoder
    box(ax, 50, 6.0, 19, 42, "Transformer encoder\n$\\times$ %d layers, pre-norm\n\n"
        "multi-head self-attention\n%d heads, width %d\n+ residual\n\n"
        "feed-forward %d, GELU\n+ residual\n\nsummary token + one token\nper epoch; padding masked" % (L, H, d, F),
        "enc")
    arrow(ax, (48.2, 29.2), (49.6, 29.2))
    arrow(ax, (45.4, 6.75), (49.6, 9.0))

    # 4. pooling
    box(ax, 73, 30.0, 12.5, 18, "Pooling\nsummary token\nattention pool\nmean pool\n$\\to$ concatenate\n"
        "$\\to$ MLP (%d)" % d, "pool")
    arrow(ax, (69.4, 39), (72.6, 39))

    # 5. heads
    hy = [40.5, 31.5, 22.5, 12.0]
    labels = ["P(Ia)\nbinary logit,\nPlatt-calibrated", "10-class\nsoftmax",
              "Auxiliary\ntraining only: z, peak\nmags, $A_V$, $x_1$, $c$",
              "Reconstruction\nmasked epochs,\npre-training only"]
    for y, lab in zip(hy, labels):
        box(ax, 88.0, y, 11.2, 8.0, lab, "head", fs=5.5)
    for y in hy[:3]:
        arrow(ax, (85.9, 39), (87.6, y + 4.0))
    arrow(ax, (69.4, 16.0), (87.6, 16.0))
    ax.text(78.5, 16.8, "per-epoch outputs", fontsize=5.6, ha="center", va="bottom", color=S.INK2)
    box(ax, 73, 1.5, 26.2, 7.0, "Final classifier: mean of the calibrated P(Ia)\nof the 5 cross-validation fold models",
        "note", bold_first=False, fs=6.0)
    S.save(fig, "architecture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
