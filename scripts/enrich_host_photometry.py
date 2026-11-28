#!/usr/bin/env python
"""Append sentinel-cleaned *photometric* host-imaging columns to the processed catalogs in place.

* ``data/processed/catalog.parquet`` (+ ``catalog.csv``) from ``data/raw/main/DES-SN5YR_DES_HEAD.FITS.gz``
* ``data/processed/sim_sample_catalog.parquet`` from the five simulation ``*_HEAD.FITS.gz`` files

``splits.json`` is never written. Its SHA-256 and the exact ``snid -> (split, cv_fold, label,
sntype)`` mapping are recorded before and asserted identical afterwards. The SHA-256 entries of the
rewritten catalog files in ``dataset_summary.json`` are refreshed so the manifest stays consistent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from decam_snia.data import catalog as C
from decam_snia.data.download import SIM_PROVENANCE, sha256_file

IDENTITY_COLS = ["snid", "split", "cv_fold", "label", "sntype"]


def identity_digest(cat: pd.DataFrame) -> str:
    import hashlib

    df = cat[IDENTITY_COLS].sort_values("snid").reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--processed", default="data/processed")
    args = ap.parse_args(argv)
    raw, proc = Path(args.raw), Path(args.processed)
    splits_path = proc / "splits.json"
    sha_before = sha256_file(splits_path)

    # ---------------------------------------------------------------- real catalog
    cat = pd.read_parquet(proc / "catalog.parquet")
    ident_before = identity_digest(cat)
    snapshot = cat[IDENTITY_COLS].copy()
    cols_before = list(cat.columns)
    host = C.read_host_photometry(raw / "main/DES-SN5YR_DES_HEAD.FITS.gz")
    new = C.attach_host_photometry(cat, host)
    assert list(new.columns[: len(cols_before)]) == [c for c in cols_before if c not in C.HOST_PHOT_CATALOG_COLUMNS] \
        or set(cols_before) <= set(new.columns)
    pd.testing.assert_frame_equal(new[IDENTITY_COLS].reset_index(drop=True), snapshot.reset_index(drop=True))
    assert identity_digest(new) == ident_before
    new.to_parquet(proc / "catalog.parquet", index=False)
    new.to_csv(proc / "catalog.csv", index=False)

    # ---------------------------------------------------------------- simulation catalog
    sim_path = proc / "sim_sample_catalog.parquet"
    sim_report = None
    if sim_path.exists():
        sim = pd.read_parquet(sim_path)
        frames = []
        for shard, provenance in SIM_PROVENANCE.items():
            for hp in sorted((raw / "simulations" / provenance / shard).glob("*_HEAD.FITS.gz")):
                model = hp.name[: -len("_HEAD.FITS.gz")]
                h = C.read_host_photometry(hp)
                h.insert(0, "sim_uid", [f"{shard}/{model}:{s}" for s in h["snid"]])
                frames.append(h.drop(columns="snid"))
        sh = pd.concat(frames, ignore_index=True)
        assert sh["sim_uid"].is_unique and set(sim["sim_uid"]) <= set(sh["sim_uid"])
        sim_new = C.attach_host_photometry(sim, sh, key="sim_uid")
        assert (sim_new["sim_uid"].to_numpy() == sim["sim_uid"].to_numpy()).all()
        assert (sim_new["label"].to_numpy() == sim["label"].to_numpy()).all()
        sim_new.to_parquet(sim_path, index=False)
        sim_report = {c: float(np.isfinite(sim_new[c].to_numpy(np.float64)).mean())
                      for c in C.HOST_PHOT_CATALOG_COLUMNS if c not in C.HOST_PHOT_FLAG_COLUMNS}

    sha_after = sha256_file(splits_path)
    assert sha_before == sha_after, "splits.json changed!"
    recheck = pd.read_parquet(proc / "catalog.parquet")
    assert identity_digest(recheck) == ident_before

    # ---------------------------------------------------------------- manifest refresh
    summ_path = proc / "dataset_summary.json"
    if summ_path.exists():
        summ = json.loads(summ_path.read_text())
        for name in ("catalog.parquet", "catalog.csv", "sim_sample_catalog.parquet"):
            if name in summ.get("output_files", {}):
                p = proc / name
                summ["output_files"][name].update(bytes=p.stat().st_size, sha256=sha256_file(p))
        summ["host_photometry_enrichment"] = {
            "columns": list(C.HOST_PHOT_CATALOG_COLUMNS),
            "splits_json_sha256": sha_after,
            "identity_digest_snid_split_cvfold_label_sntype": ident_before,
            "real_coverage": {c: float(np.isfinite(recheck[c].to_numpy(np.float64)).mean())
                              for c in C.HOST_PHOT_CATALOG_COLUMNS if c not in C.HOST_PHOT_FLAG_COLUMNS},
            "sim_coverage": sim_report,
            "note": "photometric DECam host imaging only (no SED fits, no redshifts); sentinels -> NaN",
        }
        summ_path.write_text(json.dumps(summ, indent=2))
    print(json.dumps({"splits_sha256_before": sha_before, "splits_sha256_after": sha_after,
                      "identity_digest": ident_before, "n_real": len(recheck),
                      "n_sim": None if sim_report is None else int(len(pd.read_parquet(sim_path)))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
