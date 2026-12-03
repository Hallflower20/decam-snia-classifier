#!/usr/bin/env python
"""Measure the §4.7 photometric-realism augmentation defaults from real DES data vs a SNANA sim ingest.

Real side: every object of the release HEAD/PHOT whose SNID is NOT in the Val or Locked-Test lists of
``data/processed/splits.json`` (opened read-only). Sim side: a processed sim directory (default: the DECam v1
production ingest), all splits. Writes ``src/decam_snia/data/snana_augment_defaults.json`` which
:class:`decam_snia.data.snana_sim.AugmentConfig` uses as its default rates (augmentations stay OFF by default and
are never applied to stored arrays).

Measured quantities
* per-bit PHOTFLAG epoch rates over all non-sentinel real epochs (bits 2048 / 4096 = trigger / detection are
  measured but excluded from injection: they are model-determined, not artefacts);
* fraction of epochs rejected by ``PHOTFLAG & 1016`` (real) – the injected reject bits reproduce it;
* pooled fraction of clean epochs with S/N < -3, real vs sim -> the extra per-epoch outlier rate to inject;
* sky-limited FLUXCALERR (median over clean epochs with |S/N| < 2), real / sim -> ``fluxerr_scale``.

    python scripts/calibrate_snana_augment.py [--sim-dir DIR]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decam_snia.data.snana_sim import FitsTableStream, read_head_table, unpack_bandmask  # noqa: E402

OUT = ROOT / "src" / "decam_snia" / "data" / "snana_augment_defaults.json"
NON_ARTEFACT_BITS = (2048, 4096)


def real_stats(raw_main: Path, splits_json: Path) -> dict:
    sp = json.loads(splits_json.read_text())          # read-only
    excl = set(int(x) for k in ("val", "test") for x in sp["snids"][k])
    H = read_head_table(raw_main / "DES-SN5YR_DES_HEAD.FITS.gz", numeric=("PTROBS_MIN", "PTROBS_MAX"),
                        strings=("SNID",), extra_host=False)
    with FitsTableStream(raw_main / "DES-SN5YR_DES_PHOT.FITS.gz") as s:
        P = s.read(s.nrows)
        mjd = s.column(P, "MJD", np.float64)
        flag = s.column(P, "PHOTFLAG", np.int64)
        flux = s.column(P, "FLUXCAL", np.float64)
        err = s.column(P, "FLUXCALERR", np.float64)
    owner = np.full(len(mjd), -1, np.int64)
    snid = H["SNID"].astype(np.int64)
    for i, (a, b) in enumerate(zip(H["PTROBS_MIN"].astype(int) - 1, H["PTROBS_MAX"].astype(int))):
        owner[a:b] = snid[i]
    use = (mjd > 0) & (owner >= 0) & ~np.isin(owner, list(excl))
    with np.errstate(all="ignore"):
        sane = use & (err > 0) & np.isfinite(flux) & np.isfinite(err) & (np.abs(flux) < 1e6)
    fl = flag[sane]
    clean = (fl & 1016) == 0
    snr = flux[sane] / err[sane]
    bits = {str(1 << i): float(((fl >> i) & 1).mean()) for i in range(17) if ((fl >> i) & 1).any()}
    sc = snr[clean]
    return {"n_objects": int(len(np.unique(owner[use]))), "n_epochs": int(sane.sum()),
            "excluded_val_test_snids": len(excl), "photflag_bit_frac": bits,
            "reject_frac_mask1016": float((~clean).mean()),
            "snr_lt_m3_frac_clean": float((sc < -3).mean()),
            "skylim_fluxerr_median": float(np.median(err[sane][clean][np.abs(sc) < 2]))}


def sim_stats(sim_dir: Path, split: str = "test_datalike") -> dict:
    """Pooled epoch statistics of the rate-realistic ``split`` (falls back to all rows if absent)."""
    import pandas as pd
    cat = pd.read_parquet(sim_dir / "catalog.parquet", columns=["split_sim"])
    rows = np.flatnonzero(cat["split_sim"].astype(str).to_numpy() == split)
    used = split
    if not len(rows):
        rows, used = np.arange(len(cat)), "all"
    off = np.load(sim_dir / "tok_offsets.npy")
    ep = np.concatenate([np.arange(off[r], off[r + 1]) for r in rows])
    f = np.asarray(np.load(sim_dir / "tok_flux.npy", mmap_mode="r")[ep], np.float64)
    e = np.asarray(np.load(sim_dir / "tok_fluxerr.npy", mmap_mode="r")[ep], np.float64)
    _, clean, _ = unpack_bandmask(np.load(sim_dir / "tok_bandmask.npy", mmap_mode="r")[ep])
    snr = f[clean] / e[clean]
    return {"split_used": used, "n_lc": int(len(rows)), "n_epochs": int(len(ep)),
            "reject_frac_mask1016": float(1 - clean.mean()), "snr_lt_m3_frac_clean": float((snr < -3).mean()),
            "skylim_fluxerr_median": float(np.median(e[clean][np.abs(snr) < 2]))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim-dir", type=Path,
                    default=ROOT / "data" / "processed" / "snana_decam_v1")
    ap.add_argument("--raw-main", type=Path, default=ROOT / "data" / "raw" / "main")
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "processed" / "splits.json")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    R = real_stats(args.raw_main, args.splits)
    S = sim_stats(args.sim_dir)
    inj = {b: r for b, r in R["photflag_bit_frac"].items() if int(b) not in NON_ARTEFACT_BITS}
    extra_out = max(0.0, R["snr_lt_m3_frac_clean"] - S["snr_lt_m3_frac_clean"])
    out = {
        "_doc": "Default rates for decam_snia.data.snana_sim.AugmentConfig (augmentations OFF by default). Produced by "
                "scripts/calibrate_snana_augment.py; real = release objects excluding Val/Locked-Test SNIDs.",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "sim_dir": str(args.sim_dir), "real": R, "sim": S,
        "augmentation_calibration": {
            "photflag_bit_rates": inj,
            "expected_reject_frac": 1 - float(np.prod([1 - r for b, r in inj.items() if int(b) & 1016])),
            "outlier_epoch_frac": extra_out,
            "fluxerr_scale": R["skylim_fluxerr_median"] / S["skylim_fluxerr_median"],
        },
    }
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["augmentation_calibration"], indent=1), json.dumps({"real": R, "sim": S}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
