#!/usr/bin/env python
"""Slide figures that explain the GP-grid baseline (M10) and the Transformer tokenization.

* ``15_gp_lightcurve_to_grid``    photometry -> 2-D (time x wavelength) Gaussian process -> 10 x 61 network input grid
* ``16_gp_grid_to_probability``   21-channel expansion -> three networks -> calibrated fold/shift average -> M10 P(Ia)
* ``17_transformer_tokenization`` photometry -> one token per epoch -> embedding -> Transformer sequence

Every number in the figures is computed with the production code paths: the GP grid with
``frozen_probe_zenodo.gp_grid_win`` (the ``win_-30_+100`` variant used for M10 in the paper), the M10 member scores with
the frozen Zenodo-3265189 checkpoints, and the tokens with ``snana_seq.make_example`` (evaluation mode). The example
objects are real DES spectroscopic Train+Val objects (the Locked Test is never loaded). Output: ``figures/presentation/``.

    python scripts/paper/plot_model_explainers.py [--only gp1,gp2,tok]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_style as S  # noqa: E402
from paper_style import plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

ROOT = S.ROOT
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "figures" / "presentation"
ZMODELS = ROOT / "artifacts" / "zenodo_3265189" / "models"
M10_PREDS = S.ART / "v1_full" / "frozen" / "M10_sim__win_-30_+100" / "preds" / "real_trainval.parquet"
TF_CKPT = S.ART / "v1_cv5_f0" / "finetune_best.pt"

# real DES spectroscopic Train+Val examples (same objects as the paper's real light-curve figure)
EXAMPLES = (("SN Ia", 1299785), ("SN II", 1776176))
GP_MEMBERS = (("z32_gp_resnet21_phot", "GP-ResNet"), ("z32_gp_patch_tfm_phot", "GP-Patch Transformer"),
              ("z32_gp_bigru_phot", "GP-BiGRU"))
WINDOW = (-30.0, 100.0)            # M10 input: epochs within -30..+100 d of the catalogue PEAKMJD
MU_CMAP, SD_CMAP = "Blues", "Oranges"

FILL = {"in": "#eef4fc", "emb": "#fdf0e8", "enc": "#e9f7f3", "pool": "#f3f0fc", "head": "#fbeef4", "note": "#f5f5f5"}
EDGE = {"in": "#257de0", "emb": "#f47230", "enc": "#00a888", "pool": "#6a4ce2", "head": "#e24d8b", "note": "#999999"}


def slide_style():
    S.setup()
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12.5, "axes.titlesize": 13, "xtick.labelsize": 11,
                         "ytick.labelsize": 11, "legend.fontsize": 11})


def box(ax, x, y, w, h, title, body="", kind="in", fs=11.0, title_fs=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.9", fc=FILL[kind],
                                ec=EDGE[kind], lw=1.4))
    if body:
        ax.text(x + w / 2, y + h - 1.0, title, ha="center", va="top", fontsize=title_fs or fs + 1, weight="bold",
                color=S.INK)
        ax.text(x + w / 2, y + h - 4.2, body, ha="center", va="top", fontsize=fs, color=S.INK, linespacing=1.4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, color=S.INK, linespacing=1.4)


def arrow(ax, p, q, rad=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=lw, color=S.INK2,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def band_handles(ms=7):
    return [Line2D([], [], color=c, marker=m, ls="none", ms=ms, label=f"{n} band") for n, c, m in S.BANDS.values()]


# --------------------------------------------------------------------------------------------- data
def load_examples() -> pd.DataFrame:
    rc = pd.read_parquet(S.PROC / "real_des" / "catalog.parquet")
    rc["row"] = np.arange(len(rc))
    cat = pd.read_parquet(ROOT / "data" / "processed" / "catalog.parquet", columns=["snid", "peak_mjd"])
    ex = rc[rc["snid"].isin([s for _, s in EXAMPLES])].merge(cat, on="snid", how="left").set_index("snid")
    assert len(ex) == len(EXAMPLES), "example object missing"
    # protocol guard: explainer figures may only show Train / Val objects, never the Locked Test
    assert ex["split"].isin(["train", "val"]).all(), ex["split"].to_dict()
    # redshift as quoted in the paper's real light-curve figure
    tr = pd.read_parquet(S.ART / "paper" / "lc_examples_truncated.parquet", columns=["kind", "obj", "z"])
    z = tr[tr["kind"] == "real"].groupby("obj")["z"].first()
    ex["z"] = [float(z.get(s, ex.loc[s, "hostgal_specz"])) for s in ex.index]
    return ex


def gp_explain(lc, peak):
    """``gp_grid_win`` with the fitted GP state kept (for the 2-D surface); the returned grid is the production one."""
    import frozen_probe_zenodo as FP
    from decam_snia.features.physics_features import GP_WINDOW, LAMBDA_EFF, gp_fit
    mjd, band = np.asarray(lc.mjd, np.float64), np.asarray(lc.band, np.int64)
    flux, err = np.asarray(lc.flux, np.float64), np.asarray(lc.fluxerr, np.float64)
    lo, hi = peak + WINDOW[0], peak + WINDOW[1]
    keep = (mjd >= lo) & (mjd <= hi)
    if keep.sum() < 4:
        keep[:] = True
    m, b, f, e = mjd[keep], band[keep], flux[keep], err[keep]
    o = np.argsort(m, kind="mergesort")
    m, b, f, e = m[o], b[o], f[o], e[o]
    snr = f / e
    ipk = int(np.argmax(np.where(snr > 3, f, -np.inf))) if (snr > 3).any() else int(np.argmax(snr))
    t_obs = m[ipk]
    s = max(float(f[ipk]), 3.0 * float(np.median(e)), 1e-2)
    w = (m >= t_obs + GP_WINDOW[0]) & (m <= t_obs + GP_WINDOW[1])
    st = gp_fit(m[w] - t_obs, LAMBDA_EFF[b[w]], f[w] / s, e[w] / s)
    cg = np.arange(max(m[w].min() - t_obs, -100.0), min(m[w].max() - t_obs, 150.0) + 1.0, 1.0)
    from decam_snia.features.physics_features import gp_predict
    tot = sum(gp_predict(st, cg, np.full(len(cg), LAMBDA_EFF[k])) for k in range(4))
    t0 = t_obs + float(cg[int(np.argmax(tot))])
    G = FP.gp_grid_win(lc.mjd, lc.band, lc.flux, lc.fluxerr, lo, hi)

    def ev(phase, lam, std=False):          # GP posterior at phase (days from t0) and wavelength (A)
        return gp_predict(st, np.asarray(phase, float) + (t0 - t_obs), np.asarray(lam, float), return_std=std)

    return dict(mjd=mjd, band=band, flux=flux, err=err, keep=keep, s=s, t0=t0, st=st, G=G, ev=ev)


def gp_member_logits(G: np.ndarray) -> dict:
    """Calibrated binary logits of the three frozen GP networks (5-fold mean, TTA over -1/0/+1 grid shifts) and M10."""
    import torch
    import torch.nn.functional as F
    from decam_snia.features.zenodo_gpu import crop_grid
    from decam_snia.models.gp_resnet import make_gp_model
    x = torch.tensor(np.asarray(G, np.float16).astype(np.float32))   # the production featurizer stores float16
    out = {}
    for key, _ in GP_MEMBERS:
        los = []
        for k in range(5):
            ck = torch.load(ZMODELS / f"{key}_fold{k}.pt", map_location="cpu", weights_only=False)
            assert not ck["hostz"]
            m = make_gp_model(ck["arch"], num_classes=3, ctx_dim=0, aux_dim=8)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            with torch.no_grad():
                lp = torch.stack([F.log_softmax(m(crop_grid(x, o)).float(), -1) for o in (-1, 0, 1)]).mean(0)
                lp = torch.log(F.softmax(lp, -1).clamp_min(1e-12))
                raw = (lp[:, 0] - torch.logsumexp(lp[:, 1:], -1)).numpy()
            a, b = ck["platt"]
            los.append(a * raw + b)
        out[key] = np.mean(los, 0)
    out["M10"] = np.mean([out[k] for k, _ in GP_MEMBERS], 0)
    return out


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


# --------------------------------------------------------------------------------------------- figure 15
def fig_gp_grid(ex, store):
    from decam_snia.features.physics_features import GRID_PHASES, LAMBDA_EFF
    ph = GRID_PHASES[2:-2]                                # the 61 phases the networks see (-30..+90 d)
    fig = plt.figure(figsize=(13.33, 7.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.12, 1.0, 1.0], hspace=0.48, wspace=0.42, left=0.06, right=0.93,
                          top=0.9, bottom=0.155)
    heads = ("1. Fit a 2-D Gaussian process", "2. GP mean in time × wavelength", "3. Network input grid")
    for j, h in enumerate(heads):
        pos = gs[0, j].get_position(fig)
        fig.text((pos.x0 + pos.x1) / 2, 0.965, h, ha="center", va="top", fontsize=13.5, weight="bold")
    lam = np.linspace(4000, 10000, 121)
    phs = np.linspace(-30, 90, 241)
    for i, (lab, snid) in enumerate(EXAMPLES):
        r = ex.loc[snid]
        P = gp_explain(store.get(int(snid)), float(r["peak_mjd"]))
        dtp = P["mjd"] - P["t0"]
        # (a) photometry + per-band GP slices
        ax = fig.add_subplot(gs[i, 0])
        xg = np.linspace(-30, 90, 241)                     # GP drawn over the grid window only
        for b, (bn, col, mk) in S.BANDS.items():
            mu, sd = P["ev"](xg, np.full(len(xg), LAMBDA_EFF[b]), True)
            ax.fill_between(xg, mu - sd, mu + sd, color=col, alpha=0.16, lw=0)
            ax.plot(xg, mu, color=col, lw=1.8)
            m = (P["band"] == b) & P["keep"] & (dtp > -45) & (dtp < 105)
            ax.errorbar(dtp[m], P["flux"][m] / P["s"], P["err"][m] / P["s"], fmt=mk, ms=5, color=col, lw=0.9,
                        mec="white", mew=0.5, capsize=0, zorder=3)
            m = (P["band"] == b) & ~P["keep"] & (dtp > -45) & (dtp < 105)
            ax.plot(dtp[m], P["flux"][m] / P["s"], mk, ms=5, mfc="none", mec=S.INK2, mew=0.9, zorder=3)
        for v in (-30, 90):
            ax.axvline(v, color=S.INK2, lw=1.0, ls=":")
        ax.set_xlim(-45, 105)
        ax.set_xlabel("Days from GP peak (observer frame)")
        ax.set_ylabel("Flux / peak flux")
        ax.set_title(f"{lab}: DES {snid}, z = {r['z']:.2f}", fontsize=12.5)
        S.plain(ax)
        # (b) 2-D posterior mean surface
        ax = fig.add_subplot(gs[i, 1])
        TT, LL = np.meshgrid(phs, lam)
        mu2 = P["ev"](TT.ravel(), LL.ravel()).reshape(TT.shape)
        vmax = float(np.nanmax(P["G"][0:4, 2:-2]))
        norm = Normalize(0.0, vmax)
        im = ax.imshow(mu2, origin="lower", aspect="auto", extent=(phs[0], phs[-1], lam[0], lam[-1]), cmap=MU_CMAP,
                       norm=norm, interpolation="bilinear")
        for b, (bn, col, mk) in S.BANDS.items():
            ax.axhline(LAMBDA_EFF[b], color="white", lw=0.9, ls="--")
            m = (P["band"] == b) & P["keep"] & (dtp >= -30) & (dtp <= 90)
            ax.plot(dtp[m], np.full(m.sum(), LAMBDA_EFF[b]), mk, ms=6, color=col, mec="white", mew=0.8)
        ax.set_xlabel("Days from GP peak (observer frame)")
        ax.set_ylabel("Wavelength (Å)")
        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06)
        cb.set_label("GP mean flux / peak flux", fontsize=11)
        cb.ax.tick_params(labelsize=10)
        S.plain(ax)
        # (c) the network input grid
        ax = fig.add_subplot(gs[i, 2])
        G = P["G"][:, 2:-2]
        ext_mu = (ph[0] - 1, ph[-1] + 1, 4, 8)
        ext_sd = (ph[0] - 1, ph[-1] + 1, 0, 4)
        im1 = ax.imshow(G[0:4], origin="upper", aspect="auto", extent=ext_mu, cmap=MU_CMAP, norm=norm,
                        interpolation="nearest")
        sdmax = max(0.05, float(np.nanmax(G[4:8])))
        im2 = ax.imshow(G[4:8], origin="upper", aspect="auto", extent=ext_sd, cmap=SD_CMAP,
                        norm=Normalize(0.0, sdmax), interpolation="nearest")
        ax.axhline(4, color="white", lw=3)
        ax.set_ylim(0, 8)
        ax.set_yticks(np.arange(7.5, 0, -1))
        ax.set_yticklabels([f"μ {b}" for b in "griz"] + [f"σ {b}" for b in "griz"])
        ax.set_xlabel("Days from GP peak (61 steps of 2 d)")
        ax.set_ylabel("Channel")
        S.plain(ax, "x")
        for im_, yy, name in ((im1, 0.52, "μ"), (im2, 0.02, "σ")):
            cax = ax.inset_axes([1.03, yy, 0.045, 0.46])
            c = fig.colorbar(im_, cax=cax)
            c.ax.tick_params(labelsize=9)
            c.set_label(name, fontsize=11, rotation=0, labelpad=8)
    handles = band_handles() + [
        Patch(fc="#bbbbbb", ec="none", alpha=0.6, label="GP mean ± 1σ"),
        Line2D([], [], marker="o", ls="none", ms=6, mfc="none", mec=S.INK2, label="Outside −30 to +100 d of peak (not used)"),
        Line2D([], [], color=S.INK2, lw=1.0, ls=":", label="Grid window (−30 to +90 d)")]
    fig.legend(handles=handles, loc="lower center", ncols=4, bbox_to_anchor=(0.5, 0.005), fontsize=11)
    S.save(fig, "15_gp_lightcurve_to_grid", out=OUT)


# --------------------------------------------------------------------------------------------- figure 16
def fig_gp_models(ex, store):
    import torch
    from decam_snia.models.gp_resnet import make_21ch_gp_grid
    grids = {snid: gp_explain(store.get(int(snid)), float(ex.loc[snid, "peak_mjd"]))["G"] for _, snid in EXAMPLES}
    Gs = np.stack([grids[s] for _, s in EXAMPLES])
    L = gp_member_logits(Gs)
    ref = pd.read_parquet(M10_PREDS).set_index("snid")
    for j, (_, snid) in enumerate(EXAMPLES):     # must reproduce the paper's stored M10 score
        d = abs(float(ref.loc[snid, "logit"]) - float(L["M10"][j]))
        print(f"M10 logit check DES {snid}: stored {float(ref.loc[snid, 'logit']):.4f}  here {float(L['M10'][j]):.4f}  "
              f"|diff| {d:.2e}")
        assert d < 0.02, "M10 reproduction failed"
    X21 = make_21ch_gp_grid(torch.tensor(Gs[:1, :, 2:-2], dtype=torch.float32))[0].numpy()

    fig = plt.figure(figsize=(13.33, 7.0))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 100)
    ax.set_ylim(4.5, 58)
    ax.axis("off")
    for x, h in ((14.2, "Input"), (46.5, "Three networks, trained separately"),
                 (72.75, "Output of each network"), (91.6, "Ensemble")):
        ax.text(x, 57.6, h, ha="center", va="top", fontsize=13.5, weight="bold")
    ax.text(72.75, 55.3, "mean over grid shifts 0, ±2 d and\n5 folds, each Platt-calibrated", ha="center", va="top",
            fontsize=10, color=S.INK2, linespacing=1.3)
    # 1. the 21-channel expansion (SN Ia example), each row min-max scaled for display
    ins = fig.add_axes((0.045, 0.45, 0.20, 0.36))
    lo, hi = X21.min(1, keepdims=True), X21.max(1, keepdims=True)
    disp = np.where(hi - lo > 1e-9, (X21 - lo) / np.where(hi - lo > 1e-9, hi - lo, 1.0), 0.5)   # constants: mid grey
    ins.imshow(disp, aspect="auto", cmap="Greys", origin="upper", extent=(-31, 91, 21, 0), interpolation="nearest")
    groups = ((0, 4, "μ (4)"), (4, 8, "σ (4)"), (8, 11, "colours (3)"), (11, 15, "slopes dμ/dt (4)"),
              (15, 19, "certainty (4)"), (19, 21, "global (2)"))
    for a, b, _ in groups[1:]:
        ins.axhline(a, color=EDGE["in"], lw=1.2)
    ins.set_yticks([(a + b) / 2 for a, b, _ in groups])
    ins.set_yticklabels([g for _, _, g in groups], fontsize=10)
    ins.set_xlabel("Days from GP peak", fontsize=11)
    ins.set_ylabel("Input channel", fontsize=11)
    ins.tick_params(labelsize=10)
    ins.set_title("21 channels × 61 phases\n(SN Ia example, each row rescaled)", fontsize=11.5)
    box(ax, 1.5, 6.0, 25.5, 14.5, "Fixed expansion of the GP grid",
        "colours: μ$_g$−μ$_r$, μ$_r$−μ$_i$, μ$_i$−μ$_z$\nslopes: change of μ per 2-d step\n"
        "certainty: 1 / (1 + 2σ)\nno learned or fitted statistics", "in", fs=10.5)
    # 2. three networks
    nets = (("GP-ResNet (1-D CNN)", "1×1 convolution stem\n3 residual blocks with parallel\n3-step and 7-step convolutions"),
            ("GP-Patch Transformer", "strided convolution: 31 four-day patches\n+ position embedding\n"
             "3 encoder layers, 4 heads, width 64"),
            ("GP-BiGRU", "convolution 21 → 64 channels\n2-layer bidirectional GRU (64)\n "))
    ys = (38.0, 22.0, 6.0)
    for (t, bdy), y in zip(nets, ys):
        box(ax, 33.0, y, 27.0, 12.8, t, bdy + "\n→ mean, max and attention pooling", "enc", fs=10.5)
        arrow(ax, (27.6, 32.0), (32.6, y + 6.5), rad=0.0)
        arrow(ax, (60.4, y + 6.5), (65.1, y + 6.5))
    # 3. per-network output
    for y, (key, name) in zip(ys, GP_MEMBERS):
        box(ax, 65.5, y, 14.5, 12.8, "3-class softmax", "SN Ia / SN II / SN Ibc\n↓\nbinary logit\n"
            "ln P(Ia) − ln[P(II)+P(Ibc)]", "pool", fs=9.8, title_fs=11)
        arrow(ax, (80.4, y + 6.5), (84.1, 38.0), rad=0.0)
    # 4. M10
    box(ax, 84.5, 31.0, 14.2, 15.0, "M10", "mean of the three\ncalibrated logits\n↓\nP(Ia)", "head", fs=11)
    # example outputs (rows = networks, columns = example objects)

    def fmt(p):
        return "> 0.999" if p >= 0.9995 else ("< 0.001" if p < 0.0005 else f"{p:.3f}")
    ax.text(91.6, 26.5, "P(Ia) for the examples", ha="center", va="top", fontsize=11, weight="bold")
    xs = (83.6, 93.2, 99.4)
    for c_i, (lab, snid) in enumerate(EXAMPLES):
        ax.text(xs[c_i + 1], 22.6, f"{lab}\n{snid}", ha="right", va="center", fontsize=10, linespacing=1.15)
    ax.plot([83.6, 99.4], [20.6, 20.6], color=S.INK2, lw=0.8)
    names = [n.replace("GP-", "").replace(" Transformer", "") for _, n in GP_MEMBERS] + ["M10"]
    keys = [k for k, _ in GP_MEMBERS] + ["M10"]
    for r_i, (nm, k) in enumerate(zip(names, keys)):
        yy = 18.8 - 2.7 * r_i
        wt = "bold" if k == "M10" else "normal"
        ax.text(xs[0], yy, nm, ha="left", va="center", fontsize=10.5, weight=wt)
        for c_i in range(len(EXAMPLES)):
            ax.text(xs[c_i + 1], yy, fmt(float(sigmoid(L[k][c_i]))), ha="right", va="center", fontsize=10.5,
                    weight=wt)
    S.save(fig, "16_gp_grid_to_probability", out=OUT)


# --------------------------------------------------------------------------------------------- figure 17
def fig_tokens(ex):
    import torch
    from decam_snia.training.snana_seq import SeqConfig, TokenSource, make_example, robust_scale
    cfg = torch.load(TF_CKPT, map_location="cpu", weights_only=False)["cfg"]
    lab, snid = EXAMPLES[0]
    r = ex.loc[snid]
    src = TokenSource.from_processed(S.PROC / "real_des", rows=[int(r["row"])])
    t, b, f, e, d = src.get(0)
    dt, band, u, g, n = make_example(t, b, f, e, d, SeqConfig(), False, None)
    assert n == len(t) and n <= SeqConfig().max_len    # no length crop for this object: tokens map 1:1 to epochs
    s = robust_scale(f, e)
    hi = int(np.argmax(f / np.maximum(e, 1e-6)))       # highlighted token: highest S/N epoch
    pk = float(r["peak_mjd"]) - float(t[0])

    fig = plt.figure(figsize=(13.33, 7.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 0.95], hspace=0.36, wspace=0.25,
                          left=0.065, right=0.985, top=0.93, bottom=0.03)
    # (a) light curve in the units the model receives
    ax = fig.add_subplot(gs[0, 0])
    for k, (bn, col, mk) in S.BANDS.items():
        m = band == k
        ax.errorbar(dt[m], f[m], e[m], fmt=mk, ms=5, color=col, lw=0.9, mec="white", mew=0.5, capsize=0,
                    label=f"{bn} band")
    ax.axhline(s, color=S.INK2, lw=1.1, ls="--", label=f"scale $s$ = {s:,.0f}")
    ax.plot(dt[hi], f[hi], "o", ms=15, mfc="none", mec=S.INK, mew=1.6, label=f"token {hi + 1} (shown below)")
    ax.set_xlabel("Δt: days since the first epoch")
    ax.set_ylabel("Flux (FLUXCAL)")
    ax.set_title(f"1. Every epoch becomes one token ({lab}, DES {snid}: {n} epochs)", fontsize=13, loc="left")
    ax.legend(loc="lower left", ncols=2, fontsize=10)
    S.plain(ax)
    # (b) continuous Fourier time encoding
    ax = fig.add_subplot(gs[0, 1])
    K, p0, p1 = cfg["n_freq"], cfg["p_min"], cfg["p_max"]
    periods = p0 * (p1 / p0) ** (np.arange(K) / (K - 1))
    pick = [K - 1, int(round(0.78 * (K - 1))), int(round(0.57 * (K - 1))), int(round(0.35 * (K - 1)))]
    xx = np.linspace(0, dt.max(), 2000)
    for j, kk in enumerate(pick):
        off = 2.6 * (len(pick) - 1 - j)
        P = periods[kk]
        ax.plot(xx, np.sin(2 * np.pi * xx / P) + off, color=S.INK2, lw=1.0)
        ax.plot(dt, np.sin(2 * np.pi * dt / P) + off, "o", ms=4.2, color=S.MODELS["tf"]["color"], mec="white",
                mew=0.4)
    ax.set_yticks([2.6 * (len(pick) - 1 - j) for j in range(len(pick))])
    ax.set_yticklabels([f"P = {periods[kk]:.0f} d" if periods[kk] >= 10 else f"P = {periods[kk]:.1f} d"
                        for kk in pick])
    ax.set_ylim(-1.5, 2.6 * (len(pick) - 1) + 1.5)
    ax.set_xlabel("Δt: days since the first epoch")
    ax.set_ylabel("sin(2π Δt / P); dots = token times")
    ax.set_title(f"2. Time: sin and cos at {K} periods, {p0:g} to {p1:g} d", fontsize=13, loc="left")
    S.plain(ax, "x")
    # (c) token table + embedding
    ax = fig.add_subplot(gs[1, :])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 32)
    ax.axis("off")
    ax.text(0, 31.8, "3. The token values (columns = epochs, in time order)", fontsize=13, weight="bold", va="top")
    show = sorted(set([0, 1] + list(range(max(2, hi - 3), min(n - 1, hi + 4))) + [n - 1]))
    cols, prev = [], None
    for j in show:
        if prev is not None and j > prev + 1:
            cols.append(None)
        cols.append(j)
        prev = j
    names = ["token", "Δt (d)", "band", "flux / s", "error / s", "asinh(flux / 0.05 s)", "sign · ln(1 + |S/N|)"]
    x0, cw, rh, ytop = 15.0, 5.0, 3.55, 27.6
    for i_r, nm in enumerate(names):
        ax.text(x0 - 0.8, ytop - (i_r + 0.5) * rh, nm, ha="right", va="center", fontsize=11,
                weight="bold" if i_r == 0 else "normal")
    for c_i, j in enumerate(cols):
        xc = x0 + c_i * cw
        if j is None:
            ax.text(xc + cw / 2, ytop - 3.5 * rh, "…", ha="center", va="center", fontsize=16)
            continue
        vals = [f"{j + 1}", f"{dt[j]:.1f}", "griz"[band[j]], f"{u[j, 0]:.2f}", f"{u[j, 1]:.3f}", f"{u[j, 2]:.2f}",
                f"{u[j, 3]:.2f}"]
        for i_r, v in enumerate(vals):
            fc = "white"
            if i_r == 2:
                fc = S.BANDS[int(band[j])][1]
            ax.add_patch(Rectangle((xc + 0.15, ytop - (i_r + 1) * rh + 0.15), cw - 0.3, rh - 0.3, fc=fc,
                                   ec="#cccccc", lw=0.8, alpha=0.28 if i_r == 2 else 1.0))
            ax.text(xc + cw / 2, ytop - (i_r + 0.5) * rh, v, ha="center", va="center", fontsize=10.5,
                    weight="bold" if i_r in (0, 2) else "normal")
        if j == hi:
            ax.add_patch(Rectangle((xc, ytop - len(names) * rh), cw, len(names) * rh, fc="none", ec=S.INK, lw=1.8))
    xr = x0 + len(cols) * cw + 1.5
    dm = cfg["d_model"]
    box(ax, xr, 1.0, 100 - xr - 0.3, 29.5, f"4. Token → {dm}-number vector",
        f"flux features → MLP (4 → {dm} → {dm})\n+ time encoding → MLP\n+ learned band vector\n→ layer norm\n\n"
        "Summary token: learned vector\n+ linear map of 8 light-curve totals\n\n"
        f"[summary, token 1, …, token {n}]\n→ {cfg['n_layers']}-layer Transformer",
        "emb", fs=10.3, title_fs=11.5)
    S.save(fig, "17_transformer_tokenization", out=OUT)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="gp1,gp2,tok")
    a = ap.parse_args()
    only = set(a.only.split(","))
    slide_style()
    ex = load_examples()
    store = None
    if only & {"gp1", "gp2"}:
        from decam_snia.data.store import LightCurveStore
        store = LightCurveStore.from_path(ROOT / "data" / "processed" / "sequences_cache.pt")
    if "gp1" in only:
        fig_gp_grid(ex, store)
    if "gp2" in only:
        fig_gp_models(ex, store)
    if "tok" in only:
        fig_tokens(ex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
