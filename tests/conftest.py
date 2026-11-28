"""Synthetic SNANA FITS fixtures (fast, offline)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

SENTINEL = -777.0


def write_snana_pair(tmp: Path, objects: list[dict], *, band_style: str = "DES", prefix: str = "SYN") -> tuple[Path, Path]:
    """Write HEAD/PHOT ``.FITS.gz`` with 1-based inclusive pointers and a -777 sentinel after each LC.

    Each object dict: ``snid, sntype, epochs`` where epochs is a list of
    ``(mjd, band, fluxcal, fluxcalerr, photflag, field)`` tuples.
    """
    rows, head = [], []
    for obj in objects:
        start = len(rows) + 1  # 1-based
        for mjd, band, f, fe, pf, field in obj["epochs"]:
            b = f"DES-{band}" if band_style == "DES" else band
            rows.append((mjd, b, field, pf, f, fe))
        end = len(rows)  # 1-based inclusive
        rows.append((SENTINEL, "-", "XXXX", 0, 0.0, 0.0))
        head.append((f"{obj['snid']}".ljust(16), obj["sntype"], end - start + 1, start, end, 0.01, 56500.0, 56490.0))
    hcols = fits.ColDefs([
        fits.Column("SNID", "16A", array=[h[0] for h in head]),
        fits.Column("SNTYPE", "J", array=[h[1] for h in head]),
        fits.Column("NOBS", "J", array=[h[2] for h in head]),
        fits.Column("PTROBS_MIN", "J", array=[h[3] for h in head]),
        fits.Column("PTROBS_MAX", "J", array=[h[4] for h in head]),
        fits.Column("MWEBV", "E", array=[h[5] for h in head]),
        fits.Column("MJD_TRIGGER", "E", array=[h[6] for h in head]),
        fits.Column("MJD_DETECT_FIRST", "E", array=[h[7] for h in head]),
    ])
    pcols = fits.ColDefs([
        fits.Column("MJD", "D", array=[r[0] for r in rows]),
        fits.Column("BAND", "20A", array=[r[1].ljust(20) for r in rows]),
        fits.Column("FIELD", "12A", array=[r[2] for r in rows]),
        fits.Column("PHOTFLAG", "J", array=[r[3] for r in rows]),
        fits.Column("FLUXCAL", "E", array=[r[4] for r in rows]),
        fits.Column("FLUXCALERR", "E", array=[r[5] for r in rows]),
    ])
    hp, pp = tmp / f"{prefix}_HEAD.FITS.gz", tmp / f"{prefix}_PHOT.FITS.gz"
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(hcols, name="Header")]).writeto(hp, overwrite=True)
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(pcols, name="Photometry")]).writeto(pp, overwrite=True)
    return hp, pp


@pytest.fixture
def synthetic_objects() -> list[dict]:
    return [
        {"snid": 1001, "sntype": 1, "epochs": [
            (56500.1, "g", 10.0, 2.0, 4096, "C3"),
            (56500.1, "r", -3.5, 2.0, 0, "C3"),       # valid negative flux
            (56503.2, "i", 50.0, 3.0, 6144, "C3"),
            (56505.0, "z", 40.0, 0.0, 0, "C3"),       # fluxcalerr <= 0 -> dropped
        ]},
        {"snid": 1002, "sntype": 29, "epochs": [
            (56600.0, "r", 5.0, 1.0, 8, "S1"),        # PHOTFLAG bit 3 -> dropped
            (56601.0, "g", -1.0, 1.0, 1, "S1"),       # bit 0 is NOT in 1016 -> kept
            (56602.0, "z", 2e6, 1.0, 0, "S1"),        # |flux| >= 1e6 -> dropped
            (56603.0, "i", float("nan"), 1.0, 0, "S1"),  # NaN -> dropped
            (56604.0, "g", 3.0, 1.0, 512, "S1"),      # bit 9 -> dropped
        ]},
        {"snid": 1003, "sntype": 0, "epochs": [
            (56700.0, "g", 1.0, 1.0, 0, "X1"),
        ]},
    ]


@pytest.fixture
def synthetic_snana(tmp_path, synthetic_objects):
    return write_snana_pair(tmp_path, synthetic_objects)
