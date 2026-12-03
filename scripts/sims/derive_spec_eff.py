#!/usr/bin/env python3
"""§4.6: class-independent spectroscopic-selection efficiency P(spec-typed | observed peak mag) from REAL DES data.

* Indicator: SNTYPE != 0 in the real DES-SN5YR HEAD (spec-typed of any class; never the class itself).
* Population: all 19,706 real candidates EXCLUDING the Locked-Test and Val SNIDs of data/processed/splits.json
  (read-only; SHA-256 checked against the locked value).
* Observable: measured peak magnitude in band B (default i) = 27.5 - 2.5 log10(max FLUXCAL) over clean epochs
  ((PHOTFLAG & 1016) == 0) with S/N > 3; objects with no such epoch get +inf (efficiency 0).
  The same estimator must be applied to the simulations (it is: post-hoc acceptance, see below), so the noisy-max bias
  cancels; a SNANA SEARCHEFF_SPEC_FILE (true peak mag) is also written for convenience but is NOT the default.
* Fit: eff(m) = eps_max / (1 + exp((m - m50) / w)) by maximum likelihood (Bernoulli), bootstrap errors.

Outputs: sims/snana/decam_v1/spec_eff/SPEC_EFF_DECAM_V1_{B}.json (+ SEARCHEFF_SPEC_DECAM_V1_{B}.DAT) and a plot
figures/sims/spec_eff_{B}.png/.pdf.

Usage: python scripts/sims/derive_spec_eff.py [--band i] [--real-head ...] [--splits ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SPLITS_SHA = "6f3149bd58d33a2c9bccf79e0e903a9c3f60695f2d8c9e753d12580b2da1f9d7"


def measured_peak_mag(head, phot, band: str) -> np.ndarray:
    from astropy.io import fits
    with fits.open(head) as hh, fits.open(phot) as pp:
        H, P = hh[1].data, pp[1].data
        lo = np.asarray(H["PTROBS_MIN"], np.int64) - 1
        hi = np.asarray(H["PTROBS_MAX"], np.int64)
        b = np.char.strip(np.asarray(P["BAND"]).astype(str))
        isb = np.array([x.endswith(band) for x in b])
        m = np.asarray(P["MJD"], float)
        f = np.asarray(P["FLUXCAL"], float)
        e = np.asarray(P["FLUXCALERR"], float)
        pf = np.asarray(P["PHOTFLAG"], np.int64)
        ok = isb & (m > 0) & np.isfinite(f) & (e > 0) & ((pf & 1016) == 0) & (f / np.where(e > 0, e, 1) > 3)
        out = np.full(len(H), np.inf)
        for i in range(len(H)):
            s = slice(lo[i], hi[i])
            if ok[s].any():
                out[i] = 27.5 - 2.5 * np.log10(f[s][ok[s]].max())
        snid = np.char.strip(np.asarray(H["SNID"]).astype(str))
        sntype = np.asarray(H["SNTYPE"], int)
    return snid, sntype, out


def eff_model(m, p):
    emax, m50, w = p
    return emax / (1.0 + np.exp((m - m50) / w))


def fit(m, y, p0=(0.8, 21.0, 0.4)):
    from scipy.optimize import minimize
    fin = np.isfinite(m)
    mm, yy = m[fin], y[fin]

    def nll(q):
        emax = 1 / (1 + np.exp(-q[0]))
        w = np.exp(q[2])
        p = np.clip(eff_model(mm, (emax, q[1], w)), 1e-9, 1 - 1e-9)
        return -np.sum(yy * np.log(p) + (1 - yy) * np.log(1 - p))
    q0 = (np.log(p0[0] / (1 - p0[0])), p0[1], np.log(p0[2]))
    r = minimize(nll, q0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
    return np.array([1 / (1 + np.exp(-r.x[0])), r.x[1], np.exp(r.x[2])])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", default="i")
    ap.add_argument("--real-head", default=str(REPO / "data/raw/main/DES-SN5YR_DES_HEAD.FITS.gz"))
    ap.add_argument("--splits", default=str(REPO / "data/processed/splits.json"))
    ap.add_argument("--outdir", default=str(REPO / "sims/snana/decam_v1/spec_eff"))
    ap.add_argument("--figdir", default=str(REPO / "figures/sims"))
    ap.add_argument("--nboot", type=int, default=200)
    a = ap.parse_args(argv)
    sha = hashlib.sha256(Path(a.splits).read_bytes()).hexdigest()
    if sha != SPLITS_SHA:
        raise SystemExit(f"splits.json SHA mismatch {sha}")
    sp = json.loads(Path(a.splits).read_text())
    excl = {str(s) for s in sp["snids"]["test"]} | {str(s) for s in sp["snids"]["val"]}
    snid, sntype, mag = measured_peak_mag(a.real_head, a.real_head.replace("_HEAD", "_PHOT"), a.band)
    use = np.array([s not in excl for s in snid])
    y = (sntype != 0).astype(float)
    m, yy = mag[use], y[use]
    p = fit(m, yy)
    rng = np.random.default_rng(46)
    boots = []
    for _ in range(a.nboot):
        k = rng.integers(0, len(m), len(m))
        boots.append(fit(m[k], yy[k], p0=tuple(p)))
    boots = np.array(boots)
    edges = np.arange(16.0, 26.01, 0.25)
    cen = 0.5 * (edges[1:] + edges[:-1])
    idx = np.digitize(m, edges) - 1
    binned = []
    for j in range(len(cen)):
        s = idx == j
        n = int(s.sum())
        k_ = int(yy[s].sum())
        binned.append({"mag": float(cen[j]), "n": n, "n_spec": k_, "frac": (k_ / n) if n else None})
    res = {"band": a.band, "indicator": "SNTYPE != 0", "population": "real DES-SN5YR minus splits.json val+test SNIDs",
           "n_used": int(use.sum()), "n_spec_used": int(yy.sum()), "n_no_detection_in_band": int(np.sum(~np.isfinite(m))),
           "n_spec_no_detection_in_band": int(np.sum(~np.isfinite(m) & (yy > 0))),
           "model": "eff(m) = eps_max / (1 + exp((m - m50)/w)), m = 27.5 - 2.5 log10(max FLUXCAL, clean, S/N>3)",
           "params": {"eps_max": float(p[0]), "m50": float(p[1]), "w": float(p[2])},
           "params_boot_sd": {"eps_max": float(boots[:, 0].std()), "m50": float(boots[:, 1].std()), "w": float(boots[:, 2].std())},
           "binned": binned, "splits_sha256": sha,
           "application": ("post-hoc acceptance on simulations using the SAME measured-peak-mag estimator (default); "
                           "never applied to train/val. SEARCHEFF_SPEC file provided for reference only (SNANA evaluates "
                           "it on the noise-free peak mag, which differs from the measured max-flux mag).")}
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"SPEC_EFF_DECAM_V1_{a.band}.json").write_text(json.dumps(res, indent=1))
    grid = np.arange(16.0, 26.01, 0.1)
    with open(out / f"SEARCHEFF_SPEC_DECAM_V1_{a.band}.DAT", "w") as f:
        f.write("DOCUMENTATION:\n    PURPOSE: class-independent DES spec-typing efficiency vs measured peak "
                f"{a.band} mag (DECam-ELAsTiCC v1, sec 4.6)\n    USAGE_KEY: SEARCHEFF_SPEC_FILE\n    USAGE_CODE: snlc_sim.exe\n"
                "    NOTES:\n    - derived by scripts/sims/derive_spec_eff.py from real DES-SN5YR (SNTYPE!=0), val+test excluded\n"
                f"    - eps_max={p[0]:.4f} m50={p[1]:.3f} w={p[2]:.3f}\n    - REFERENCE ONLY: default application is post-hoc\n"
                f"DOCUMENTATION_END:\n\nVARNAMES: {a.band} SPECEFF\n")
        for g in grid:
            f.write(f"SPECEFF: {g:.1f} {eff_model(g, p):.5f}\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(6, 4))
    bm = np.array([b["mag"] for b in binned])
    bf = np.array([b["frac"] if b["frac"] is not None else np.nan for b in binned])
    bn = np.array([b["n"] for b in binned])
    err = np.sqrt(np.clip(bf * (1 - bf), 1e-4, None) / np.maximum(bn, 1))
    ax.errorbar(bm, bf, yerr=err, fmt="o", ms=3, color="k", label="real (train split), binned")
    ax.plot(grid, eff_model(grid, p), "-", color="C3", label=f"fit: m50={p[1]:.2f}, w={p[2]:.2f}, max={p[0]:.2f}")
    ax.set_xlabel(f"measured peak {a.band} mag")
    ax.set_ylabel("P(spec-typed)")
    ax.set_xlim(16, 25.5)
    ax.set_ylim(-0.02, 1.02)
    for s in ax.spines.values():
        s.set_visible(True)
    ax.legend(frameon=True, framealpha=1, facecolor="white", edgecolor="black", loc="upper right")
    fig.tight_layout()
    Path(a.figdir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(a.figdir) / f"spec_eff_{a.band}.png", dpi=300)
    fig.savefig(Path(a.figdir) / f"spec_eff_{a.band}.pdf")
    print(json.dumps({k: res[k] for k in ("n_used", "n_spec_used", "params", "params_boot_sd")}, indent=1))


if __name__ == "__main__":
    main()
