#!/usr/bin/env python3
"""Post-hoc §4.6 spectroscopic acceptance for DECam v1 test_speclike GENVERSIONs.

SNANA pre-selected every SPECLIKE event with a loose envelope eff_env(m_true_i) (APPLY_SEARCHEFF_OPT 3,
SEARCHEFF_SPEC_DECAM_V1_ENVELOPE_i.DAT, m_true_i = SIM_PEAKMAG_i, noise-free). The target efficiency was fit on
real data as a function of the MEASURED peak i mag (max clean S/N>3 FLUXCAL; derive_spec_eff.py). This tool
computes, per written event, the same measured estimator and the acceptance weight

    w = eff_target(m_meas_i) / eff_env(m_true_i)      (clipped to [0, 1]; clip rate reported)

and a seeded Bernoulli draw ``accept`` (seed = crc32(GENVERSION)). Output next to the sim output:
<GENVERSION>/<GENVERSION>.SPECLIKE_ACCEPT.csv with columns
SNID, m_true_i, m_meas_i, eff_env, eff_target, weight, clipped, accept.
Rows with accept == 1 form the test_speclike sample (weights may be used instead of the draw).

Usage: python scripts/sims/speclike_acceptance.py GENVERSION_DIR [...] [--summary JSON]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SPEC = REPO / "sims/snana/decam_v1/spec_eff/SPEC_EFF_DECAM_V1_i.json"
ENVELOPE_SHIFT = 0.7  # mag; must match SEARCHEFF_SPEC_DECAM_V1_ENVELOPE_i.DAT


def main(argv=None):
    from astropy.io import fits
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--summary", default=None)
    a = ap.parse_args(argv)
    p = json.loads(SPEC.read_text())["params"]
    target = lambda m: p["eps_max"] / (1 + np.exp((m - p["m50"]) / p["w"]))  # noqa: E731
    env = lambda m: 1 / (1 + np.exp((m - (p["m50"] + ENVELOPE_SHIFT)) / p["w"]))  # noqa: E731
    summ = {}
    for d in a.dirs:
        d = Path(d)
        gv = d.name
        rows = []
        for head in sorted(glob.glob(str(d / "*_HEAD.FITS*"))):
            with fits.open(head) as hh, fits.open(head.replace("_HEAD", "_PHOT")) as pp:
                zscale = 10 ** (-0.4 * (float(hh[0].header.get("ZP_FLUXCAL", 27.5)) - 27.5))
                H, P = hh[1].data, pp[1].data
                b = np.char.strip(np.asarray(P["BAND"]).astype(str))
                isi = np.char.endswith(b, "i")
                f = np.asarray(P["FLUXCAL"], float) * zscale
                e = np.asarray(P["FLUXCALERR"], float) * zscale
                ok = isi & (np.asarray(P["MJD"]) > 0) & (e > 0) & ((np.asarray(P["PHOTFLAG"]) & 1016) == 0) & (f > 3 * e)
                for i in range(len(H)):
                    s = slice(int(H["PTROBS_MIN"][i]) - 1, int(H["PTROBS_MAX"][i]))
                    mm = 27.5 - 2.5 * np.log10(f[s][ok[s]].max()) if ok[s].any() else np.inf
                    rows.append((str(H["SNID"][i]).strip(), float(H["SIM_PEAKMAG_i"][i]), mm))
        rng = np.random.default_rng(zlib.crc32(gv.encode()))
        mt = np.array([r[1] for r in rows])
        mm = np.array([r[2] for r in rows])
        ee, tt = env(mt), np.where(np.isfinite(mm), target(mm), 0.0)
        w_raw = np.where(ee > 0, tt / np.maximum(ee, 1e-12), 0.0)
        clipped = w_raw > 1
        w = np.clip(w_raw, 0, 1)
        acc = (rng.random(len(w)) < w).astype(int)
        out = d / f"{gv}.SPECLIKE_ACCEPT.csv"
        with open(out, "w", newline="") as fh:
            cw = csv.writer(fh)
            cw.writerow(["SNID", "m_true_i", "m_meas_i", "eff_env", "eff_target", "weight", "clipped", "accept"])
            for k, r in enumerate(rows):
                cw.writerow([r[0], f"{mt[k]:.4f}", f"{mm[k]:.4f}", f"{ee[k]:.5f}", f"{tt[k]:.5f}", f"{w[k]:.5f}",
                             int(clipped[k]), acc[k]])
        summ[gv] = {"n_written": len(rows), "n_accept": int(acc.sum()), "sum_weight": float(w.sum()),
                    "clip_frac": float(clipped.mean()) if len(rows) else None,
                    "clipped_weight_excess": float((w_raw[clipped] - 1).sum()) if clipped.any() else 0.0}
        print(gv, summ[gv])
    if a.summary:
        Path(a.summary).write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
