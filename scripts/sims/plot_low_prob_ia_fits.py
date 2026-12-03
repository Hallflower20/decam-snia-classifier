#!/usr/bin/env python
"""Plot the diagnose_low_prob_ia.py fits: real LC + SALT3 (fixed z), SALT3 (free z) and best V19 / 91bg / Iax template.

Also plots the fitted (x1, c) and Hubble residual of the targets against real Train+Val spec Ia and DECam v1 train Ia
fitted with the same code. Plot contract: 4 spines, x/y labels, opaque framed legends, PNG 300 dpi + PDF fonttype 42.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnose_low_prob_ia as D  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": True, "legend.framealpha": 1.0,
                     "legend.facecolor": "white", "legend.edgecolor": "0.3", "legend.fontsize": 6})
COL = {0: "tab:green", 1: "tab:red", 2: "tab:brown", 3: "k"}


def save(fig, base):
    fig.savefig(str(base) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(base) + ".pdf", bbox_inches="tight")
    plt.close(fig)


def refit_template(rec, name, path, t0):
    sn = D.G["sncosmo"]
    ph, wv, fl = D._read_sed(path)
    src = sn.TimeSeriesSource(ph, wv, fl, zero_before=True, name=name)
    m = sn.Model(source=src, effects=[sn.CCM89Dust(), sn.CCM89Dust()], effect_names=["host", "mw"],
                 effect_frames=["rest", "obs"])
    m.set(z=rec["z"], mwebv=rec["mwebv"], hostr_v=3.1, hostebv=0.0, t0=t0)
    t, b, f, e = (np.asarray(rec[k]) for k in "tbfe")
    z = rec["z"]
    sel = (t > t0 - 60 * (1 + z)) & (t < t0 + 90 * (1 + z))
    data = D._table(t[sel], b[sel], f[sel], e[sel])
    mf = m.bandflux(data["band"], data["time"], zp=D.ZP, zpsys="ab")
    m.set(amplitude=np.nanmax(data["flux"]) / max(np.nanmax(mf), 1e-30))
    _, fm = sn.fit_lc(data, m, ["t0", "amplitude", "hostebv"], bounds={"hostebv": (0, 1.5),
                      "t0": (t0 - 10, t0 + 10)}, minsnr=0.0, guess_amplitude=False, guess_t0=False)
    return fm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--pylib", required=True)
    ap.add_argument("--salt-dir", required=True)
    ap.add_argument("--sndata", required=True)
    ap.add_argument("--plasticc-models", required=True)
    ap.add_argument("--fitdir", required=True)
    ap.add_argument("--figdir", default=None)
    a = ap.parse_args()
    repo = Path(a.repo)
    figdir = Path(a.figdir) if a.figdir else repo / "figures/sims"
    fd = Path(a.fitdir)
    D._init(a.pylib, a.salt_dir)
    sn = D.G["sncosmo"]
    rf = pd.read_parquet(fd / "real_trainval_salt3_fits.parquet")
    zf = pd.read_parquet(fd / "target_salt3_zfree.parquet")
    tf = pd.read_parquet(fd / "target_template_fits.parquet")
    _, rec = D.real_records(repo)
    tl = {n: p for n, c, p in D.template_list(Path(a.sndata), Path(a.plasticc_models), 10 ** 6)}
    ids = list(zf.key)

    fig, axes = plt.subplots(len(ids), 1, figsize=(7.5, 2.6 * len(ids)))
    for ax, i in zip(np.atleast_1d(axes), ids):
        r = rec[i]
        fx = rf[rf.snid == i].iloc[0]
        t, b, f, e = (np.asarray(r[k]) for k in "tbfe")
        t0 = fx.t0
        w = (t > t0 - 60) & (t < t0 + 160)
        tt = np.linspace(t0 - 40, t0 + 150, 400)
        for bb in range(4):
            s = w & (b == bb)
            ax.errorbar(t[s] - t0, f[s], e[s], fmt="o", ms=2.5, color=COL[bb], label=D.BANDS[bb], lw=0.6)
        models = []
        m = D._salt_model(r["z"], r["mwebv"])
        m.set(t0=fx.t0, x0=fx.x0, x1=fx.x1, c=fx.c)
        models.append((m, "-", f"SALT3 z={r['z']:.3f} x1={fx.x1:.1f} c={fx.c:.2f} chi2/dof={fx.chisq:.0f}/{fx.ndof}"))
        z2 = zf[zf.key == i].iloc[0]
        if z2.ok:
            m2 = D._salt_model(z2.z, r["mwebv"])
            m2.set(t0=z2.t0, x0=z2.x0, x1=z2.x1, c=z2.c)
            models.append((m2, "--", f"SALT3 free z={z2.z:.2f} chi2/dof={z2.chisq:.0f}/{z2.ndof}"))
        g = tf[(tf.snid == i) & tf.ok]
        best = g.loc[g.chisq.idxmin()]
        try:
            fm = refit_template(r, best["name"], tl[best["name"]], best.t0)
            models.append((fm, ":", f"best non-Ia {best['name']} ({best.cls}) chi2/dof={best.chisq:.0f}/{best.ndof}"))
        except Exception as ex:  # noqa: BLE001
            print("template refit failed", i, ex)
        for mm, ls, lab in models:
            for bb in range(4):
                try:
                    ok = (tt > mm.mintime()) & (tt < mm.maxtime())
                    ax.plot(tt[ok] - t0, mm.bandflux(D.BANDS[bb], tt[ok], zp=D.ZP, zpsys="ab"), ls, color=COL[bb],
                            lw=0.8, label=lab if bb == 0 else None)
                except Exception:
                    pass
        ax.set_title(f"SNID {i}", fontsize=8)
        ax.set_xlabel("MJD - t0(SALT3, fixed z) [d]")
        ax.set_ylabel("FLUXCAL (ZP 27.5)")
        ax.legend(loc="upper right", ncol=2)
        for sp in ax.spines.values():
            sp.set_visible(True)
    fig.tight_layout()
    save(fig, figdir / "low_prob_ia_fits")

    # population comparison
    sf = pd.read_parquet(fd / "sim_v1_train_ia_salt3_fits.parquet")
    rf["rchi2"] = rf.chisq / rf.ndof.clip(lower=1)
    sf["rchi2"] = sf.chisq / sf.ndof.clip(lower=1)
    ria = rf[rf.ok & rf.is_spec_ia.fillna(False) & ~rf.snid.isin(ids)]
    sfo = sf[sf.ok]
    tgt = rf[rf.snid.isin(ids)]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].scatter(sfo.x1, sfo.c, s=2, c="0.6", label="DECam v1 train Ia (fitted)")
    ax[0].scatter(ria.x1, ria.c, s=5, c="tab:blue", label="real spec Ia Train+Val")
    ax[0].scatter(tgt.x1, tgt.c, s=30, c="tab:red", marker="*", label="six low-P real Ia")
    for _, o in tgt.iterrows():
        ax[0].annotate(str(o.snid), (o.x1, o.c), fontsize=5)
    ax[0].set_xlabel("fitted x1")
    ax[0].set_ylabel("fitted c")
    ax[1].scatter(sfo.z, sfo.rchi2, s=2, c="0.6", label="DECam v1 train Ia")
    ax[1].scatter(ria.z, ria.rchi2, s=5, c="tab:blue", label="real spec Ia")
    ax[1].scatter(tgt.z, tgt.rchi2, s=30, c="tab:red", marker="*", label="six low-P real Ia")
    ax[1].set_yscale("log")
    ax[1].set_ylim(0.05, 1e4)  # a few degenerate sim fits (chi2 ~ 0) fall below and are not shown
    ax[1].set_xlabel("redshift")
    ax[1].set_ylabel("SALT3 chi2 / dof (no model error)")
    ax[2].scatter(sfo.z, sfo.MB_raw + D.ALPHA * sfo.x1 - D.BETA * sfo.c, s=2, c="0.6", label="DECam v1 train Ia")
    ax[2].scatter(ria.z, ria.MB_raw + D.ALPHA * ria.x1 - D.BETA * ria.c, s=5, c="tab:blue", label="real spec Ia")
    ax[2].scatter(tgt.z, tgt.MB_raw + D.ALPHA * tgt.x1 - D.BETA * tgt.c, s=30, c="tab:red", marker="*",
                  label="six low-P real Ia")
    ax[2].set_xlabel("redshift")
    ax[2].set_ylabel("m_B - mu(z) + a x1 - b c [mag]")
    ax[2].set_ylim(-22, -16)
    for x in ax:
        x.legend(loc="best")
        for sp in x.spines.values():
            sp.set_visible(True)
    fig.tight_layout()
    save(fig, figdir / "low_prob_ia_salt_population")


if __name__ == "__main__":
    main()
