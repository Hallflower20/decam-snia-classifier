#!/usr/bin/env python3
"""Compare simulated AGN light curves with REAL spectroscopic DES AGN (SNTYPE 80) of the splits.json TRAIN split only.

Per-LC statistics on clean epochs (MJD>0, (PHOTFLAG & 1016)==0), FLUXCAL at ZP 27.5:
  frac_neg3  fraction of epochs with S/N < -3        frac_pos3  fraction with S/N > 3
  snr_max    max S/N                                 amp        (p95 - p5) of FLUXCAL / median FLUXCALERR
  span, multi-season (gap > 100 d), g-r at brightest night (S/N>3 in both), mean S/N
Usage: python scripts/sims/agn_compare.py SIM_GENVERSION_DIR_GLOB [...] [--json OUT] [--label NAME]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def lc_stats(mjd, band, f, e):
    o = np.argsort(mjd)
    mjd, band, f, e = mjd[o], band[o], f[o], e[o]
    snr = f / e
    nt = mjd[np.concatenate([[True], np.diff(mjd) > 0.5])]
    gaps = np.diff(nt)
    nid = np.cumsum(np.concatenate([[True], np.diff(mjd) > 0.5])) - 1
    gr = np.nan
    good = snr > 3
    if good.any():
        k = np.argmax(np.where(good, f, -np.inf))
        s = nid == nid[k]
        fg, fr = f[s & (band == "g") & good], f[s & (band == "r") & good]
        if fg.size and fr.size:
            gr = -2.5 * np.log10(fg.max() / fr.max())
    return {"frac_neg3": float(np.mean(snr < -3)), "frac_pos3": float(np.mean(snr > 3)), "snr_max": float(snr.max()),
            "amp": float((np.percentile(f, 95) - np.percentile(f, 5)) / np.median(e)), "span": float(mjd[-1] - mjd[0]),
            "multi": float((gaps > 100).any()) if gaps.size else 0.0, "gr": float(gr), "mean_snr": float(snr.mean()),
            "nep": int(len(f))}


def read(head, select=None):
    from astropy.io import fits
    out = []
    with fits.open(head) as hh, fits.open(head.replace("_HEAD", "_PHOT")) as pp:
        zs = 10 ** (-0.4 * (float(hh[0].header.get("ZP_FLUXCAL", 27.5)) - 27.5))
        H, P = hh[1].data, pp[1].data
        if len(H) == 0:
            return out
        b = np.array([str(x).strip()[-1:] for x in P["BAND"]])
        m, f, e, pf = (np.asarray(P["MJD"], float), np.asarray(P["FLUXCAL"], float) * zs,
                       np.asarray(P["FLUXCALERR"], float) * zs, np.asarray(P["PHOTFLAG"], int))
        for i in range(len(H)):
            if select is not None and not select(H, i):
                continue
            s = slice(int(H["PTROBS_MIN"][i]) - 1, int(H["PTROBS_MAX"][i]))
            ok = (m[s] > 0) & (e[s] > 0) & ((pf[s] & 1016) == 0)
            if ok.sum() >= 5:
                r = lc_stats(m[s][ok], b[s][ok], f[s][ok], e[s][ok])
                if "SIM_REDSHIFT_CMB" in H.columns.names:
                    r["z"] = float(H["SIM_REDSHIFT_CMB"][i])
                out.append(r)
    return out


def summarize(rows):
    if not rows:
        return {"n": 0}
    out = {"n": len(rows)}
    for k in ("frac_neg3", "frac_pos3", "snr_max", "amp", "span", "gr", "mean_snr", "nep"):
        x = np.array([r[k] for r in rows], float)
        x = x[np.isfinite(x)]
        out[k] = {"p5": float(np.percentile(x, 5)), "median": float(np.median(x)), "p95": float(np.percentile(x, 95))} if x.size else None
    out["multi_season"] = float(np.mean([r["multi"] for r in rows]))
    out["frac_lc_neg3_gt_0.1"] = float(np.mean([r["frac_neg3"] > 0.1 for r in rows]))
    return out


def real_rows():
    sp = json.loads((REPO / "data/processed/splits.json").read_text())
    train = {str(s) for s in sp["snids"]["train"]}
    sel = lambda H, i: int(H["SNTYPE"][i]) == 80 and str(H["SNID"][i]).strip() in train  # noqa: E731
    return read(str(REPO / "data/raw/main/DES-SN5YR_DES_HEAD.FITS.gz"), sel)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("globs", nargs="*")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = {"real_spec_agn_train": summarize(real_rows())}
    for g in a.globs:
        rows = []
        for d in sorted(glob.glob(g)):
            for h in glob.glob(str(Path(d) / "*_HEAD.FITS*")):
                rows += read(h)
        res[g.rstrip("/").split("/")[-1]] = summarize(rows)
    for k, v in res.items():
        if v["n"] == 0:
            print(k, "n=0"); continue
        print(f"{k:40s} n={v['n']:5d} neg3 med={v['frac_neg3']['median']:.3f} p95={v['frac_neg3']['p95']:.3f} "
              f">0.1:{v['frac_lc_neg3_gt_0.1']:.2f} | pos3 med={v['frac_pos3']['median']:.3f} | snrmax med={v['snr_max']['median']:.1f} "
              f"| amp med={v['amp']['median']:.1f} | span med={v['span']['median']:.0f} multi={v['multi_season']:.2f} "
              f"| g-r med={v['gr']['median'] if v['gr'] else float('nan'):.2f} | nep {v['nep']['median']:.0f}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
