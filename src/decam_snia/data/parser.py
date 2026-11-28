"""SNANA HEAD/PHOT FITS parsing with strict pointer, sentinel and band checks.

Rules (``docs/ARCHITECTURE.md`` §2.2):

* ``PTROBS_MIN`` / ``PTROBS_MAX`` are **1-based inclusive**: ``phot[ptrobs_min - 1 : ptrobs_max]``.
* SNANA writes one ``MJD == -777.0`` sentinel row immediately after every light curve; the row at
  0-based index ``ptrobs_max`` must be a sentinel and no sentinel/negative-MJD row may fall inside a
  slice.
* ``BAND`` is right-padded fixed-width ASCII; ``'DES-g   '`` and ``'g'`` both normalize to ``g``.
* Epoch quality: ``is_clean = (photflag & 1016 == 0) & (fluxcalerr > 0) & isfinite(fluxcal)
  & isfinite(fluxcalerr) & (|fluxcal| < 1e6)`` (plus ``mjd > 0``). Negative ``FLUXCAL`` is valid
  baseline/sky noise and is preserved; no logarithm of flux is ever taken here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from astropy.io import fits

SENTINEL_MJD = -777.0
PHOTFLAG_REJECT_MASK = 1016  # bits 3..9
PHOTFLAG_DETECT = 4096
PHOTFLAG_TRIGGER = 2048
MAX_ABS_FLUXCAL = 1e6

BAND_TO_ID: dict[str, int] = {"g": 0, "r": 1, "i": 2, "z": 3}
ID_TO_BAND: dict[int, str] = {v: k for k, v in BAND_TO_ID.items()}

#: Default PHOT columns loaded (photometry-only + quality columns needed for cleaning / field).
DEFAULT_PHOT_COLUMNS: tuple[str, ...] = ("MJD", "BAND", "FIELD", "PHOTFLAG", "FLUXCAL", "FLUXCALERR")


class SNANAFormatError(ValueError):
    """Raised when an SNANA FITS table violates pointer / sentinel / band invariants."""


# --------------------------------------------------------------------------------------------
# Normalization helpers
# --------------------------------------------------------------------------------------------
def _decode(x) -> str:
    if isinstance(x, bytes):
        return x.decode("ascii", errors="strict")
    return str(x)


def normalize_band(band) -> str:
    """``'DES-g   '`` / ``b'g'`` / ``'G'`` -> ``'g'``; anything outside ``griz`` raises ``ValueError``."""
    s = _decode(band).strip()
    if s.upper().startswith("DES-"):
        s = s[4:]
    s = s.strip().lower()
    if s not in BAND_TO_ID:
        raise ValueError(f"unexpected DECam band string {band!r}")
    return s


def normalize_bands(values: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized band normalization -> (band str array, band_id int8 array)."""
    arr = np.asarray(values)
    uniq, inv = np.unique(arr, return_inverse=True)
    names = np.array([normalize_band(u) for u in uniq], dtype=object)
    ids = np.array([BAND_TO_ID[n] for n in names], dtype=np.int8)
    return names[inv].astype(str), ids[inv]


def normalize_snid(x) -> int:
    """Whitespace-padded ASCII ``SNID`` (``b'1246275         '``) -> ``int64``."""
    return int(_decode(x).strip())


def _strip_str_array(values) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind == "S":
        arr = np.char.decode(arr, "ascii")
    return np.char.strip(arr.astype(str))


def _native(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype.byteorder not in ("=", "|"):
        a = a.astype(a.dtype.newbyteorder("="))
    return a


# --------------------------------------------------------------------------------------------
# FITS readers
# --------------------------------------------------------------------------------------------
def read_fits_table(path: str | os.PathLike, columns: Iterable[str] | None = None, hdu: int = 1) -> pd.DataFrame:
    """Read a FITS binary table into a native-endian DataFrame with stripped ``str`` columns."""
    with fits.open(path, memmap=False) as hdul:
        data = hdul[hdu].data
        names = list(data.columns.names)
        cols = names if columns is None else [c for c in columns if c in names]
        missing = [] if columns is None else [c for c in columns if c not in names]
        if missing:
            raise KeyError(f"{path}: missing FITS columns {missing}")
        out = {}
        for c in cols:
            v = np.asarray(data[c])
            if v.dtype.kind in "SU":
                out[c] = _strip_str_array(v)
            else:
                out[c] = _native(v).copy()
    return pd.DataFrame(out)


def read_head(path: str | os.PathLike, columns: Iterable[str] | None = None) -> pd.DataFrame:
    head = read_fits_table(path, columns)
    if "SNID" in head:
        head["SNID"] = head["SNID"].map(normalize_snid).astype(np.int64)
    return head


def read_phot(path: str | os.PathLike, columns: Iterable[str] | None = DEFAULT_PHOT_COLUMNS) -> pd.DataFrame:
    return read_fits_table(path, columns)


# --------------------------------------------------------------------------------------------
# Pointer slicing + sentinel guard
# --------------------------------------------------------------------------------------------
def slice_lightcurve(phot: pd.DataFrame, ptrobs_min: int, ptrobs_max: int, nobs: int | None = None) -> pd.DataFrame:
    """Return one light curve using 1-based inclusive SNANA pointers, with strict guards."""
    start, end = int(ptrobs_min) - 1, int(ptrobs_max)
    if start < 0 or end > len(phot) or end <= start:
        raise SNANAFormatError(f"invalid pointers PTROBS_MIN={ptrobs_min} PTROBS_MAX={ptrobs_max} (n={len(phot)})")
    if nobs is not None and end - start != int(nobs):
        raise SNANAFormatError(f"pointer span {end - start} != NOBS {nobs}")
    lc = phot.iloc[start:end]
    if not (lc["MJD"].to_numpy() > 0).all():
        raise SNANAFormatError("sentinel / non-positive MJD row leaked into light-curve slice")
    return lc


@dataclass
class PointerAudit:
    head_rows: int
    phot_rows: int
    epochs_in_slices: int
    sentinel_rows_detected: int
    nonpositive_mjd_rows: int
    sentinel_leakage_count: int
    sentinel_follows_every_slice: bool
    rows_outside_slices_non_sentinel: int
    overlapping_slices: int

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def build_row_index(
    phot_mjd: np.ndarray,
    ptrobs_min: np.ndarray,
    ptrobs_max: np.ndarray,
    nobs: np.ndarray | None = None,
    *,
    strict: bool = True,
) -> tuple[np.ndarray, np.ndarray, PointerAudit]:
    """Vectorized 1-based inclusive pointer expansion.

    Returns ``(obj_index, row_index, audit)`` where ``row_index`` are 0-based ``PHOT`` row indices
    belonging to light curves and ``obj_index`` the HEAD row each belongs to.
    """
    phot_mjd = np.asarray(phot_mjd, dtype=np.float64)
    pmin = np.asarray(ptrobs_min, dtype=np.int64)
    pmax = np.asarray(ptrobs_max, dtype=np.int64)
    n = len(phot_mjd)
    start = pmin - 1
    end = pmax  # exclusive
    lengths = end - start
    if (start < 0).any() or (end > n).any() or (lengths <= 0).any():
        raise SNANAFormatError("PTROBS pointers out of range")
    if nobs is not None:
        bad = lengths != np.asarray(nobs, dtype=np.int64)
        if bad.any():
            raise SNANAFormatError(f"{int(bad.sum())} objects have PTROBS_MAX-PTROBS_MIN+1 != NOBS")
    obj_index = np.repeat(np.arange(len(pmin), dtype=np.int64), lengths)
    offsets = np.repeat(start - np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths)
    row_index = np.arange(lengths.sum(), dtype=np.int64) + offsets

    covered = np.zeros(n, dtype=np.int32)
    np.add.at(covered, row_index, 1)
    overlapping = int((covered > 1).sum())

    is_sentinel = phot_mjd == SENTINEL_MJD
    nonpos = phot_mjd <= 0
    leakage = int(nonpos[row_index].sum())
    after = end  # 0-based index of the row right after each slice
    in_bounds = after < n
    follows = bool(in_bounds.all()) and bool(is_sentinel[after].all())
    outside_non_sentinel = int(((covered == 0) & ~is_sentinel).sum())
    audit = PointerAudit(
        head_rows=int(len(pmin)),
        phot_rows=int(n),
        epochs_in_slices=int(len(row_index)),
        sentinel_rows_detected=int(is_sentinel.sum()),
        nonpositive_mjd_rows=int(nonpos.sum()),
        sentinel_leakage_count=leakage,
        sentinel_follows_every_slice=follows,
        rows_outside_slices_non_sentinel=outside_non_sentinel,
        overlapping_slices=overlapping,
    )
    if strict:
        if leakage:
            raise SNANAFormatError(f"{leakage} sentinel / non-positive MJD rows fall inside PTROBS slices")
        if overlapping:
            raise SNANAFormatError(f"{overlapping} PHOT rows are claimed by more than one light curve")
        if not follows:
            raise SNANAFormatError("a light-curve slice is not immediately followed by an MJD=-777 sentinel row")
    return obj_index, row_index, audit


def clean_epoch_mask(mjd, photflag, fluxcal, fluxcalerr) -> np.ndarray:
    """Epoch-level quality mask (no logarithms; negative fluxes are retained)."""
    mjd = np.asarray(mjd, dtype=np.float64)
    photflag = np.asarray(photflag).astype(np.int64)
    fluxcal = np.asarray(fluxcal, dtype=np.float64)
    fluxcalerr = np.asarray(fluxcalerr, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return (
            (mjd > 0)
            & ((photflag & PHOTFLAG_REJECT_MASK) == 0)
            & (fluxcalerr > 0)
            & np.isfinite(fluxcal)
            & np.isfinite(fluxcalerr)
            & (np.abs(fluxcal) < MAX_ABS_FLUXCAL)
        )


# --------------------------------------------------------------------------------------------
# End-to-end SNANA parse
# --------------------------------------------------------------------------------------------
@dataclass
class ParsedSNANA:
    head: pd.DataFrame  # one row per object (native dtypes, SNID int64)
    epochs: pd.DataFrame  # one row per in-slice epoch (all epochs, with is_clean flags)
    audit: dict = field(default_factory=dict)


def parse_snana(
    head_path: str | os.PathLike,
    phot_path: str | os.PathLike,
    *,
    head_columns: Iterable[str] | None = None,
    phot_columns: Iterable[str] = DEFAULT_PHOT_COLUMNS,
    strict: bool = True,
) -> ParsedSNANA:
    """Parse an SNANA HEAD/PHOT pair into an object table and an epoch table.

    The epoch table contains every in-slice epoch (``mjd > 0`` guaranteed) with columns
    ``snid, head_row, mjd, band, band_id, fluxcal, fluxcalerr, photflag, field, is_clean,
    is_detect, reject_photflag, reject_sanity`` and is stably sorted by ``(snid order, mjd, band_id)``.
    """
    head = read_head(head_path, head_columns)
    phot = read_phot(phot_path, phot_columns)
    if head["SNID"].duplicated().any():
        dups = head.loc[head["SNID"].duplicated(), "SNID"].head(5).tolist()
        raise SNANAFormatError(f"duplicate SNIDs in HEAD, e.g. {dups}")
    obj_index, row_index, audit = build_row_index(
        phot["MJD"].to_numpy(), head["PTROBS_MIN"].to_numpy(), head["PTROBS_MAX"].to_numpy(),
        head["NOBS"].to_numpy() if "NOBS" in head else None, strict=strict,
    )
    sub = phot.iloc[row_index].reset_index(drop=True)
    band, band_id = normalize_bands(sub["BAND"].to_numpy())
    photflag = sub["PHOTFLAG"].to_numpy().astype(np.int32)
    fluxcal = sub["FLUXCAL"].to_numpy().astype(np.float64)
    fluxcalerr = sub["FLUXCALERR"].to_numpy().astype(np.float64)
    mjd = sub["MJD"].to_numpy().astype(np.float64)
    reject_pf = (photflag.astype(np.int64) & PHOTFLAG_REJECT_MASK) != 0
    is_clean = clean_epoch_mask(mjd, photflag, fluxcal, fluxcalerr)
    epochs = pd.DataFrame(
        {
            "snid": head["SNID"].to_numpy()[obj_index],
            "head_row": obj_index,
            "mjd": mjd,
            "band": band,
            "band_id": band_id,
            "fluxcal": fluxcal,
            "fluxcalerr": fluxcalerr,
            "photflag": photflag,
            "is_clean": is_clean,
            "is_detect": (photflag.astype(np.int64) & PHOTFLAG_DETECT) != 0,
            "reject_photflag": reject_pf,
            "reject_sanity": (~reject_pf) & (~is_clean),
        }
    )
    if "FIELD" in sub:
        epochs["field"] = sub["FIELD"].to_numpy()
    epochs = epochs.sort_values(["head_row", "mjd", "band_id"], kind="mergesort").reset_index(drop=True)
    assert (epochs["mjd"] > 0).all()
    audit_d = audit.as_dict()
    audit_d.update(
        epochs_dropped_photflag=int(reject_pf.sum()),
        epochs_dropped_sanity=int(epochs["reject_sanity"].sum()),
        epochs_clean=int(is_clean.sum()),
        negative_fluxcal_clean_epochs=int(((fluxcal < 0) & is_clean).sum()),
        band_values_raw=sorted(set(np.unique(sub["BAND"].to_numpy()).tolist())),
    )
    return ParsedSNANA(head=head, epochs=epochs, audit=audit_d)
