#!/usr/bin/env python3
"""Per-class out-of-phase-range sanity check of the SNANA models over the full observing window.

For each GENVERSION directory (one model each) pick N random written LCs and plot the NOISE-FREE model flux
(PHOT column SIM_MAGOBS -> FLUXCAL units, 0 where SNANA reports no flux / mag >= 90) per band against
MJD - SIM_PEAKMJD, over every epoch in the window, with the observed FLUXCAL as faint points. Also computes
quantitative checks per class (written to JSON):

* pre_frac  : median over LCs of max true flux at t_obs < -100 d (pre250: t_obs < -250 d)
              divided by the LC's max true flux  (should be ~0; a clamp-to-edge model gives a plateau > 0)
* plateau   : fraction of LCs whose earliest-epoch true flux exceeds 5% of their peak true flux
* late_frac : median ratio of max true flux at t_obs > +250 d to peak (sensible late decline: small)
* agn: fraction of LCs with significant true-flux variation in >= 2 seasons (AGN must vary across seasons)

Plot contract (validation report §7): 4 spines, x/y labels on every panel, opaque framed legend, plain ticks,
PNG 300 dpi + PDF (fonttype 42).

Usage: python scripts/sims/plot_true_lcs.py OUTDIR GENVERSION_DIR [GENVERSION_DIR ...] [--n 20] [--json OUT]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

BANDS = "griz"
COLORS = {"g": "#2a7ab9", "r": "#3a9a4a", "i": "#c8553d", "z": "#7b4b94"}


def load(gvdir):
    from astropy.io import fits
    head = sorted(glob.glob(str(Path(gvdir) / "*_HEAD.FITS*")))[0]
    with fits.open(head) as hh, fits.open(head.replace("_HEAD", "_PHOT")) as pp:
        H, P = hh[1].data, pp[1].data
        zp = float(hh[0].header.get("ZP_FLUXCAL", 27.5))  # SNANA >= 2026-04 defaults to 31.4
        cols = {k: np.asarray(H[k]) for k in ("SNID", "PTROBS_MIN", "PTROBS_MAX", "SIM_PEAKMJD", "SIM_TYPE_INDEX",
                                               "SIM_REDSHIFT_CMB", "PEAKMJD") if k in H.columns.names}
        cols["SIM_MJD_EXPLODE"] = np.asarray(H["SIM_MJD_EXPLODE"]) if "SIM_MJD_EXPLODE" in H.columns.names else None
        ph = {k: np.asarray(P[k]) for k in ("MJD", "BAND", "FLUXCAL", "FLUXCALERR", "SIM_MAGOBS")}
    ph["BAND"] = np.array([str(b).strip()[-1:] for b in ph["BAND"]])
    ph["FLUXCAL"] = ph["FLUXCAL"] * 10 ** (-0.4 * (zp - 27.5))  # plot everything at ZP 27.5
    cols["ZP_FLUXCAL"] = zp
    return cols, ph


def true_flux(mag):
    m = np.asarray(mag, float)
    return np.where((m > 0) & (m < 90), 10 ** (-0.4 * (m - 27.5)), 0.0)


def analyse(cols, ph, label):
    n = len(cols["SNID"])
    pre, pre250, late, plateau, agn_var = [], [], [], [], []
    for i in range(n):
        s = slice(int(cols["PTROBS_MIN"][i]) - 1, int(cols["PTROBS_MAX"][i]))
        mjd = ph["MJD"][s].astype(float)
        ok = mjd > 0
        t = mjd[ok] - float(cols["SIM_PEAKMJD"][i])
        ft = true_flux(ph["SIM_MAGOBS"][s][ok])
        if ft.size == 0 or ft.max() <= 0:
            continue
        pk = ft.max()
        # fixed observer-frame cuts (SIM_MJD_EXPLODE is not meaningful for every SIMSED/template model)
        early = t < -100.0
        if early.any():
            pre.append(ft[early].max() / pk)
        e2 = t < -250.0
        if e2.any():
            pre250.append(ft[e2].max() / pk)
        o = np.argsort(t)
        plateau.append(ft[o][0] / pk > 0.05)
        if (t > 250).any():
            late.append(ft[t > 250].max() / pk)
        if label == "AGN":
            seas = np.concatenate([[0], np.cumsum(np.diff(np.sort(mjd[ok])) > 100)])
            mo = np.sort(mjd[ok])
            fo = ft[np.argsort(mjd[ok])]
            nvar = 0
            for k in np.unique(seas):
                x = fo[seas == k]
                if x.size >= 3 and (x.max() - x.min()) > 0.05 * max(abs(x).max(), 1e-9):
                    nvar += 1
            agn_var.append(nvar >= 2)
    res = {"n_lc": n, "pre_frac_median": float(np.median(pre)) if pre else None,
           "pre_frac_p95": float(np.percentile(pre, 95)) if pre else None, "n_with_early_epochs": len(pre),
           "pre250_frac_median": float(np.median(pre250)) if pre250 else None,
           "pre250_frac_p99": float(np.percentile(pre250, 99)) if pre250 else None, "n_with_t_lt_-250": len(pre250),
           "plateau_frac": float(np.mean(plateau)) if plateau else None,
           "late_frac_median": float(np.median(late)) if late else None, "n_with_late_epochs": len(late)}
    if agn_var:
        res["agn_varies_in_ge2_seasons_frac"] = float(np.mean(agn_var))
    return res


def plot(cols, ph, label, out, nplot, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["pdf.fonttype"] = 42
    rng = np.random.default_rng(seed)
    n = len(cols["SNID"])
    pick = rng.choice(n, min(nplot, n), replace=False)
    ncol = 5
    nrow = int(np.ceil(len(pick) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.6 * nrow), squeeze=False)
    for ax in axs.ravel()[len(pick):]:
        ax.set_visible(False)
    for ax, i in zip(axs.ravel(), pick):
        s = slice(int(cols["PTROBS_MIN"][i]) - 1, int(cols["PTROBS_MAX"][i]))
        mjd = ph["MJD"][s].astype(float)
        ok = mjd > 0
        t = mjd[ok] - float(cols["SIM_PEAKMJD"][i])
        for b in BANDS:
            m = ph["BAND"][s][ok] == b
            if not m.any():
                continue
            o = np.argsort(t[m])
            ax.plot(t[m][o], true_flux(ph["SIM_MAGOBS"][s][ok][m])[o], "-", color=COLORS[b], lw=1.0, label=f"{b} true")
            ax.plot(t[m], ph["FLUXCAL"][s][ok][m], ".", color=COLORS[b], ms=2, alpha=0.35)
        ax.axhline(0, color="0.6", lw=0.5)
        ax.set_title(f"z={float(cols['SIM_REDSHIFT_CMB'][i]):.2f}", fontsize=8)
        ax.set_xlabel("MJD - SIM_PEAKMJD [d]", fontsize=8)
        ax.set_ylabel("FLUXCAL", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.ticklabel_format(style="plain", useOffset=False)
        for sp in ax.spines.values():
            sp.set_visible(True)
    h, l = axs.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=True, framealpha=1.0, facecolor="white", edgecolor="black",
               fontsize=9, title=f"{label}: noise-free model flux (lines) and observed FLUXCAL (dots)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".png", dpi=300)
    fig.savefig(str(out) + ".pdf")
    plt.close(fig)


CLASS = {1: "Ia", 11: "Iax", 91: "91bg", 20: "CC_V19", 41: "SLSN", 80: "AGN", 81: "TDE"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    allres = {}
    for d in a.dirs:
        cols, ph = load(d)
        g = int(np.median(cols["SIM_TYPE_INDEX"]))
        label = CLASS.get(g, str(g))
        tag = Path(d).name
        if "IBC" in tag:
            label = "CC_V19 (Ibc file)"
        elif "_II" in tag:
            label = "CC_V19 (II file)"
        res = analyse(cols, ph, "AGN" if g == 80 else label)
        res["genversion"] = tag
        allres[label] = res
        plot(cols, ph, label, Path(a.outdir) / f"true_lcs_{tag}", a.n)
        print(label, json.dumps(res))
    if a.json:
        Path(a.json).write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
