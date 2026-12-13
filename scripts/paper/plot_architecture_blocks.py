#!/usr/bin/env python
"""Block diagram and layer table of the light-curve Transformer, in the style of the DESI Transients Survey II
(CoNNTACT) architecture figure and appendix table.

* figure: one 3-D slab per stage (input -> token embedding -> encoder x L -> LayerNorm -> pooling -> latent -> heads)
  with the tensor shape below each slab, plus zoomed-in views of the token embedding and of one encoder block;
* table: layer / block, configuration, output shape and parameter count (deluxetable for AASTeX).

Every hyper-parameter and parameter count is read from a trained checkpoint, so neither can drift from the model.
Output: photometric-sn-classifier-paper/figures/architecture_blocks.{png,pdf} and
photometric-sn-classifier-paper/tables/transformer_architecture.tex.

    python scripts/paper/plot_architecture_blocks.py [--ckpt artifacts/snana_decam_v1/v1_cv5_f0/finetune_best.pt]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as S  # noqa: E402
from paper_style import plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

ROOT = S.ROOT
sys.path.insert(0, str(ROOT / "src"))

# stage colours: the paper's categorical palette (same hues as the existing architecture figure)
COL = {"in": "#6b7280", "emb": "#f47230", "enc": "#00a888", "ln": "#9ca3af", "pool": "#6a4ce2", "lat": "#257de0",
       "head": "#e24d8b"}
LIGHT = {"emb": "#fdf0e8", "enc": "#e9f7f3", "ln": "#e5e7eb", "attn": "#d9f2ec", "mlp": "#bfe9de", "sum": "#ffffff"}


# --------------------------------------------------------------------------------------------- model numbers
def param_counts(ckpt: Path) -> dict:
    """Parameter count of every block of the trained SeqTransformerV1 (grouped by module name)."""
    import torch
    from decam_snia.models.seq_transformer_v1 import SeqTransformerV1
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = SeqTransformerV1(**cfg)
    m.load_state_dict(ck["state_dict"])
    named = dict(m.named_parameters())

    def n(*prefixes):
        return int(sum(p.numel() for k, p in named.items() if k.startswith(prefixes)))

    L = cfg["n_layers"]
    blk = "encoder.layers.0."
    out = {
        "cfg": cfg,
        "flux_mlp": n("feat."), "time_enc": n("time_enc."), "band_emb": n("band_emb."), "tok_norm": n("tok_norm."),
        "summary": n("cls0", "glob."),
        "attn_sub": n(blk + "self_attn.", blk + "norm1."), "ff_sub": n(blk + "linear1.", blk + "linear2.", blk + "norm2."),
        "encoder": n("encoder."), "final_norm": n("final_norm."), "pool": n("pool."), "latent": n("trunk."),
        "head_bin": n("head_bin."), "head_cls": n("head_cls."), "head_aux": n("head_aux."), "recon": n("recon."),
        "mask_vec": n("mask_vec"),
        "trainable": int(sum(p.numel() for p in m.parameters() if p.requires_grad)),
        "buffers": int(sum(b.numel() for b in m.buffers())),
        "pool_dim": m.pool.W.out_features,
    }
    out["per_block"] = out["attn_sub"] + out["ff_sub"]
    assert out["encoder"] == L * out["per_block"], "encoder blocks differ in size"
    parts = ("flux_mlp", "time_enc", "band_emb", "tok_norm", "summary", "encoder", "final_norm", "pool", "latent",
             "head_bin", "head_cls", "head_aux", "recon", "mask_vec")
    assert sum(out[k] for k in parts) == out["trainable"], "parameter groups do not add up to the model total"
    return out


# --------------------------------------------------------------------------------------------- table
def fmt(k: int) -> str:
    return f"{k:,}".replace(",", "{,}")


def write_table(c: dict, path: Path) -> None:
    g = c["cfg"]
    d, H, F, L, K = g["d_model"], g["n_heads"], g["dim_ff"], g["n_layers"], g["n_freq"]
    rows = [
        ("Input", "$\\Delta t$, band and four flux features per epoch; eight light-curve features $\\mathbf{g}$",
         "$(N, 6)$, $(8)$", "0"),
        ("Flux-feature MLP", f"Linear ${g['n_feat']}\\to{d}$, GELU, linear ${d}\\to{d}$", f"$(N, {d})$",
         fmt(c["flux_mlp"])),
        ("Time encoding", f"{K} log-spaced periods ({g['p_min']:g}--{g['p_max']:g}\\,d), sin/cos; "
         f"MLP ${2 * K}\\to{d}\\to{d}$", f"$(N, {d})$", fmt(c["time_enc"])),
        ("Band embedding", "Learned vector per band", f"$(N, {d})$", fmt(c["band_emb"])),
        ("Token LayerNorm", "Sum of the three embeddings, LayerNorm", f"$(N, {d})$", fmt(c["tok_norm"])),
        ("Summary token", "Learned vector $+$ linear map of $\\mathbf{g}$, prepended", f"$(N{{+}}1, {d})$",
         fmt(c["summary"])),
        (f"Encoder block ($\\times${L})", f"LayerNorm, multi-head self-attention ({H} heads $\\times$ {d // H}), "
         "residual", f"$(N{{+}}1, {d})$", fmt(c["attn_sub"])),
        ("", f"LayerNorm, MLP (${d}\\to{F}\\to{d}$, GELU, dropout {g['dropout']:g}), residual", f"$(N{{+}}1, {d})$",
         fmt(c["ff_sub"])),
        ("", "Per block", "", fmt(c["per_block"])),
        ("Final LayerNorm", f"After all {L} encoder blocks", f"$(N{{+}}1, {d})$", fmt(c["final_norm"])),
        ("Pooling", f"Summary token $\\|$ attention pool (${d}\\to{c['pool_dim']}\\to1$) $\\|$ mean of valid "
         "tokens", f"$({3 * d})$", fmt(c["pool"])),
        ("Latent projection", f"Linear ${3 * d}\\to{d}$, GELU, LayerNorm, dropout {g['head_dropout']:g}", f"$({d})$",
         fmt(c["latent"])),
        ("Binary head", "Linear; SN Ia logit, Platt-calibrated", "$(1)$", fmt(c["head_bin"])),
        ("Multi-class head", f"Linear; softmax over {g['n_classes']} classes", f"$({g['n_classes']})$",
         fmt(c["head_cls"])),
        ("Auxiliary head", f"Linear; {g['n_aux']} regression targets (training only)", f"$({g['n_aux']})$",
         fmt(c["head_aux"])),
        ("Reconstruction head", f"MLP ${d}\\to{d}\\to1$ per epoch token (pre-training only)", "$(N)$",
         fmt(c["recon"])),
        ("Mask vector", "Replaces the flux embedding of masked epochs (pre-training only)", f"$({d})$",
         fmt(c["mask_vec"])),
    ]
    body = "\n".join(f"{a} & {b} & {s} & {p} \\\\" for a, b, s, p in rows)
    tot = c["trainable"] + c["buffers"]
    tex = ("% generated by scripts/paper/plot_architecture_blocks.py from the trained checkpoint\n"
           "\\begin{deluxetable*}{lp{3.45in}cr}\n"
           "\\tabletypesize{\\small}\n"
           "\\tablecaption{Architecture of the Transformer classifier.\\label{tab:architecture}}\n"
           "\\tablehead{\\colhead{Layer / Block} & \\colhead{Details / Configuration} & \\colhead{Output Shape} & "
           "\\colhead{Parameters}}\n"
           "\\startdata\n" + body + "\n\\hline\n"
           f"Total & Trainable: {fmt(c['trainable'])} --- Non-trainable: {fmt(c['buffers'])} & & {fmt(tot)} \\\\\n"
           "\\enddata\n"
           "\\tablecomments{$N \\leq 256$ is the number of clean epochs in the light curve. The "
           f"{c['buffers']} non-trainable values are the fixed frequencies of the time encoding. The reconstruction "
           "head and mask vector are used only in self-supervised pre-training (Section~\\ref{sec:ssl}) and are not "
           "part of the classifier at inference.}\n"
           "\\end{deluxetable*}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tex)
    print("wrote", path)


# --------------------------------------------------------------------------------------------- drawing helpers
def shade(hex_color: str, f: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02x}{:02x}{:02x}".format(*(max(0, min(255, int(v * f))) for v in (r, g, b)))


def slab(ax, xc, yc, w, h, color, depth=0.9, stack=0):
    """3-D slab with its front face centred on (xc, yc); ``stack`` extra copies drawn behind (repeated blocks)."""
    dx, dy = depth, depth * 0.45
    for s in range(stack, -1, -1):
        x0, y0 = xc - w / 2 + s * 0.8, yc - h / 2
        top = [(x0, y0 + h), (x0 + dx, y0 + h + dy), (x0 + w + dx, y0 + h + dy), (x0 + w, y0 + h)]
        side = [(x0 + w, y0), (x0 + w + dx, y0 + dy), (x0 + w + dx, y0 + h + dy), (x0 + w, y0 + h)]
        front = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
        fc = color if s == 0 else shade(color, 0.78)
        for poly, f in ((side, 0.6), (top, 0.8), (front, 1.0)):
            ax.add_patch(Polygon(poly, closed=True, fc=shade(fc, f) if poly is not front else fc,
                                 ec=shade(color, 0.45), lw=0.6, zorder=3 + (stack - s)))


def arrow(ax, p, q, ls="-", color=None, lw=0.8, ms=7, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, ls=ls, color=color or S.INK,
                                 shrinkA=0, shrinkB=0, zorder=2))


def line(ax, xs, ys, lw=0.8):
    ax.plot(xs, ys, color=S.INK, lw=lw, solid_capstyle="butt", zorder=2)


def rbox(ax, x0, x1, yc, h, text, fc, ec, fs=5.9):
    ax.add_patch(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.5", fc=fc,
                                ec=ec, lw=0.8, zorder=3))
    ax.text((x0 + x1) / 2, yc, text, ha="center", va="center", fontsize=fs, color=S.INK, linespacing=1.15, zorder=4)


def plus(ax, x, y, r=0.75):
    ax.add_patch(Circle((x, y), r, fc="white", ec=S.INK, lw=0.8, zorder=3))
    ax.text(x, y - 0.05, "+", ha="center", va="center", fontsize=8, zorder=4)


def zoom_box(ax, x0, x1, y0, y1, title, color, note=""):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8", fc="none",
                                ec=color, lw=0.9, ls=(0, (4, 2)), zorder=1))
    ax.text(x0 + 0.8, y1 - 0.5, title, ha="left", va="top", fontsize=7, weight="bold", color=color)
    if note:
        ax.text(x1 - 0.8, y1 - 0.5, note, ha="right", va="top", fontsize=6, color=S.INK2)


# --------------------------------------------------------------------------------------------- figure
def draw(c: dict) -> None:
    g = c["cfg"]
    d, H, F, L, K = g["d_model"], g["n_heads"], g["dim_ff"], g["n_layers"], g["n_freq"]
    S.setup()
    fig = plt.figure(figsize=(7.2, 4.0))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 72)
    ax.set_ylim(0, 40)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---- top row: one slab per stage -------------------------------------------------------------------------
    yc, y_title, y_desc, y_shape = 27.6, 39.2, 37.75, 20.4
    XP, XL = 50.4, 58.6                       # pooling and latent slab centres
    stages = [  # x, title, description, shape label, (w, h), colour key, stacked copies
        (3.6, "Input", "$\\Delta t$, band, 4 flux\nfeatures per epoch", "$N \\times 6$", (0.9, 8.2), "in", 0),
        (13.6, "Token embedding", "flux MLP + time enc.\n+ band; summary token", f"$(N{{+}}1) \\times {d}$",
         (6.2, 6.6), "emb", 0),
        (29.5, f"Encoder $\\times$ {L}", f"pre-norm, {H} heads\npadding masked", f"$(N{{+}}1) \\times {d}$",
         (6.2, 6.6), "enc", 2),
        (41.6, "LayerNorm", f"after all {L}\nencoder blocks", f"$(N{{+}}1) \\times {d}$", (6.2, 6.6), "ln", 0),
        (XP, "Pooling", "3 pooled vectors,\nconcatenated", f"${3 * d}$", (0.9, 9.0), "pool", 0),
        (XL, "Latent", "linear, GELU,\nLN, dropout", f"${d}$", (0.9, 6.6), "lat", 0),
    ]
    for x, title, desc, shape, (w, h), key, stack in stages:
        slab(ax, x, yc, w, h, COL[key], stack=stack)
        ax.text(x + 0.45, y_title, title, ha="center", va="top", fontsize=7.4, weight="bold")
        ax.text(x + 0.45, y_desc - 0.25, desc, ha="center", va="top", fontsize=6.0, linespacing=1.15, color=S.INK)
        ax.text(x + 0.45, y_shape, shape, ha="center", va="center", fontsize=7.2)
    # arrows between consecutive stages (from right face of one slab to the left face of the next)
    right = {0: 3.6 + 0.45 + 0.9, 1: 13.6 + 3.1 + 0.9, 2: 29.5 + 3.1 + 2 * 0.8 + 0.9, 3: 41.6 + 3.1 + 0.9,
             4: XP + 0.45 + 0.9}
    left = {1: 13.6 - 3.1, 2: 29.5 - 3.1, 3: 41.6 - 3.1, 4: XP - 0.45, 5: XL - 0.45}
    for i in range(5):
        arrow(ax, (right[i] + 0.2, yc), (left[i + 1] - 0.2, yc))

    # output heads: three small slabs
    hx = 66.0
    ax.text(hx + 1.3, y_title, "Output heads", ha="center", va="top", fontsize=7.4, weight="bold")
    ax.text(hx + 1.3, y_desc - 0.25, "binary (Platt), class,\nauxiliary", ha="center", va="top", fontsize=6.0,
            linespacing=1.15)
    heads = [(31.2, 0.5, "P(Ia)"), (27.6, 2.1, f"{g['n_classes']} classes"), (23.9, 1.8, f"{g['n_aux']} aux.")]
    for y, h, lab in heads:
        slab(ax, hx - 1.4, y, 0.9, h, COL["head"], depth=0.6)
        ax.text(hx - 0.2, y, lab, ha="left", va="center", fontsize=6.0)
        arrow(ax, (XL + 0.45 + 0.9 + 0.2, yc), (hx - 1.4 - 0.45 - 0.2, y))
    ax.text(hx + 1.3, y_shape, f"1, {g['n_classes']}, {g['n_aux']}", ha="center", va="center", fontsize=7.2)

    # ---- zoom 1: token embedding ----------------------------------------------------------------------------------
    zx0, zx1, zy0, zy1 = 0.6, 25.6, 0.6, 18.0
    zoom_box(ax, zx0, zx1, zy0, zy1, "Token embedding", COL["emb"], fmt_n(c["flux_mlp"] + c["time_enc"] +
             c["band_emb"] + c["tok_norm"] + c["summary"]) + " parameters")
    arrow(ax, (14.05, y_shape - 1.2), (14.05, zy1 + 0.1), ls=(0, (2, 2)), color=S.INK2, lw=0.7, ms=6)
    lanes = [(14.1, f"Time encoding of $\\Delta t$\n{K} periods $\\to$ MLP"),
             (10.4, f"Flux features $\\mathbf{{u}}$\nMLP {g['n_feat']} $\\to$ {d} $\\to$ {d}"),
             (6.7, "Band embedding\nlearned, per filter")]
    bx0, bx1 = 1.5, 12.0
    for y, txt in lanes:
        rbox(ax, bx0, bx1, y, 3.0, txt, LIGHT["emb"], COL["emb"])
    px, py = 13.6, 10.4
    plus(ax, px, py)
    for y, _ in lanes:
        arrow(ax, (bx1 + 0.1, y), (px - 0.7 * (1 if y == py else 0.75), py + (0.0 if y == py else
                                                                              (0.45 if y > py else -0.45))))
    rbox(ax, 15.2, 18.2, py, 2.6, "Layer\nNorm", LIGHT["ln"], COL["ln"])
    arrow(ax, (px + 0.75, py), (15.1, py))
    # summary token lane joins at a concatenation node
    sy = 2.95
    rbox(ax, bx0, bx1, sy, 3.0, "Summary token\n$\\mathbf{c} + \\mathbf{W}_g \\mathbf{g}$ (8 features)",
         LIGHT["sum"], COL["emb"])
    rbox(ax, 19.3, 24.4, py, 2.6, "Prepend\nsummary", LIGHT["sum"], S.INK2)
    arrow(ax, (18.3, py), (19.2, py))
    cx = 21.85
    line(ax, [bx1 + 0.1, cx], [sy, sy])
    arrow(ax, (cx, sy), (cx, py - 1.35))
    arrow(ax, (24.5, py), (zx1 + 0.05, py))

    # ---- zoom 2: one encoder block ----------------------------------------------------------------------------
    ex0, ex1, ey0, ey1 = 27.0, 71.4, 0.6, 18.0
    zoom_box(ax, ex0, ex1, ey0, ey1, f"Encoder block ($\\times$ {L})", COL["enc"],
             f"{fmt_n(c['per_block'])} parameters per block")
    arrow(ax, (29.95, y_shape - 1.2), (29.95, ey1 + 0.1), ls=(0, (2, 2)), color=S.INK2, lw=0.7, ms=6)
    y = 8.6
    xs = {"in": 27.7, "ln1": (29.4, 33.4), "att": (34.8, 45.8), "p1": 47.5, "ln2": (49.6, 53.6), "mlp": (55.2, 65.9),
          "p2": 68.0, "out": 70.9}
    rbox(ax, *xs["ln1"], y, 3.0, "Layer\nNorm", LIGHT["ln"], COL["ln"])
    rbox(ax, *xs["att"], y, 3.6, f"Multi-head self-attention\n{H} heads $\\times$ {d // H} dims\npadding masked",
         LIGHT["attn"], COL["enc"])
    plus(ax, xs["p1"], y)
    rbox(ax, *xs["ln2"], y, 3.0, "Layer\nNorm", LIGHT["ln"], COL["ln"])
    rbox(ax, *xs["mlp"], y, 3.6, f"MLP\n{d} $\\to$ {F} $\\to$ {d}\nGELU, dropout {g['dropout']:g}", LIGHT["mlp"],
         COL["enc"])
    plus(ax, xs["p2"], y)
    arrow(ax, (xs["in"], y), (xs["ln1"][0] - 0.1, y))
    arrow(ax, (xs["ln1"][1] + 0.1, y), (xs["att"][0] - 0.1, y))
    arrow(ax, (xs["att"][1] + 0.1, y), (xs["p1"] - 0.8, y))
    arrow(ax, (xs["p1"] + 0.8, y), (xs["ln2"][0] - 0.1, y))
    arrow(ax, (xs["ln2"][1] + 0.1, y), (xs["mlp"][0] - 0.1, y))
    arrow(ax, (xs["mlp"][1] + 0.1, y), (xs["p2"] - 0.8, y))
    arrow(ax, (xs["p2"] + 0.8, y), (xs["out"], y))
    # residual connections
    top = 13.6
    s1 = 28.5
    line(ax, [s1, s1, xs["p1"]], [y, top, top])
    arrow(ax, (xs["p1"], top), (xs["p1"], y + 0.8))
    s2 = 48.65
    line(ax, [s2, s2, xs["p2"]], [y, top, top])
    arrow(ax, (xs["p2"], top), (xs["p2"], y + 0.8))
    ax.text((s1 + xs["p1"]) / 2, top + 0.35, "residual", ha="center", va="bottom", fontsize=5.6, color=S.INK2)
    ax.text((s2 + xs["p2"]) / 2, top + 0.35, "residual", ha="center", va="bottom", fontsize=5.6, color=S.INK2)
    S.save(fig, "architecture_blocks")


def fmt_n(k: int) -> str:
    return f"{k:,}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=S.ART / "v1_cv5_f0" / "finetune_best.pt")
    ap.add_argument("--counts", type=Path, default=None,
                    help="read parameter counts from this JSON instead of the checkpoint (fast re-drawing)")
    ap.add_argument("--save-counts", type=Path, default=None, help="also write the parameter counts to this JSON")
    a = ap.parse_args()
    c = json.loads(a.counts.read_text()) if a.counts else param_counts(a.ckpt)
    if a.save_counts:
        a.save_counts.write_text(json.dumps(c, indent=1))
    write_table(c, S.PAPER_FIG.parent / "tables" / "transformer_architecture.tex")
    draw(c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
