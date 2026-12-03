"""Ingest of SNANA simulation products (DECam-ELAsTiCC v1, upstream ``PIP_D5YR_*`` samples, Phase 0b runs).

Generalizes :mod:`decam_snia.data.zenodo_3265189` (re-uses :class:`LCArrays`, :func:`snn_steps`,
:func:`tf_tokens`, :func:`hostz_block`, the GP grid / tabular featurizers and the HEAD/PHOT conventions incl.
the ``MJD == -777`` sentinel) to *arbitrary* SNANA ``GENVERSION`` output directories. Everything is driven by
what is on disk; no class table is hard-coded beyond the documented name/code conventions below.

Products and files
------------------
A *product* is one ``GENVERSION`` directory holding ``<GENVERSION>.README`` (YAML-ish ``DOCUMENTATION`` block
with ``GENTYPE_TO_NAME`` and one ``INPUT_KEYS_<FITS-prefix>`` block per model, incl. the ``NON1A:`` template
table), optionally ``<GENVERSION>.LIST`` (HEAD file names), ``<GENVERSION>.DUMP[.gz]`` and one or more
``*_HEAD.FITS[.gz]`` / ``*_PHOT.FITS[.gz]`` pairs (one pair per model / FITS-prefix).

Truth labels (never from ``SNTYPE``)
------------------------------------
In DES sims ``SNTYPE`` is the *survey* type (spec-typed / photometric), identical for every model. Labels come
from ``SIM_TYPE_INDEX`` (= ``GENTYPE``) and, for template models (``NON1ASED``), from ``SIM_TEMPLATE_INDEX``
looked up in the template table (``NON1A: INDEX WGT MAGOFF MAGSMEAR SNTYPE``) -> template SNTYPE code. Sources,
in priority order:

1. ``label_map.json`` (written next to the sim inputs, e.g. ``sims/snana/decam_v1/label_map.json``).
   Tolerant schema (see :func:`load_label_map_json`)::

       {"gentypes":  {"1": {"name": "SALT3.DOVEKIE", "class": "Ia"}, "11": {"class": "Iax"}, ...},
        "templates": {"20": {"834": {"sntype": 21, "subtype": "IIn"}, ...}},      # keyed by GENTYPE
        "template_sntype_names": {"21": "IIn", "25": "II", ...},                   # optional
        "genversion_split": {"*TRAIN*": "train", ...}}                             # optional

   lists of records (``{"gentype": 20, "index": 834, "sntype": 21}``) are accepted too.
2. The product ``.README`` (``GENTYPE_TO_NAME`` + ``INPUT_KEYS_*`` ``GENTYPE`` / ``GENMODEL`` / ``NON1A``).

Conflicts on the Ia / non-Ia decision between the two sources raise; other conflicts are recorded. Rows whose
label cannot be resolved get ``class_multi = -1`` / ``label_source = "unresolved"`` (kept, but excluded from
folds). Class taxonomy (:data:`CLASS_NAMES`): ``Ia`` (normal SN Ia, the only ``binary_ia = 1`` class), ``CC_II``
(template SNTYPE 20-29, incl. IIb as in the real DES taxonomy), ``CC_Ibc`` (30-39), ``Iax``, ``91bg``, ``SLSN``,
``TDE``, ``AGN``, ``Mdwarf`` and ``Other``.

Ingest contract
---------------
* ``uid`` (int64) = ``crc32(GENVERSION) << 31 | file_idx << 24 | row_idx`` -> unique across GENVERSIONs, models,
  realizations and rows (checked globally at merge time).
* **No epoch cropping**: every sane non-sentinel epoch is stored in a CSR token store (``tok_dt`` f32 relative to
  the first stored epoch ``tok_mjd0`` f64, ``tok_flux`` / ``tok_fluxerr`` f32 raw FLUXCAL, ``tok_bandmask`` u8 =
  ``band | clean << 2 | detect << 3``). ``clean = (PHOTFLAG & 1016) == 0``; the 80-token crop is *not* applied
  (``--legacy-tf80`` additionally writes the old cropped arrays for the existing loaders).
* Fixed-size caches identical to Zenodo (``snn_steps``, ``gp_grid``, ``tab_feats``, ``hostz``) are computed from
  the full clean light curve.
* ``aux_targets``: the 8 Stage-2 sim-truth targets (:data:`AUX_NAMES`), NaN where undefined (x1 / c only for Ia).
* Optional seeded §4.7 augmentations (:class:`AugmentConfig`, :func:`augment_tokens`) operate on copies at
  training time; stored arrays are never augmented.
"""

from __future__ import annotations

import fnmatch
import gzip
import json
import math
import os
import re
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from decam_snia.data.zenodo_3265189 import (
    AUX_NAMES,
    HOSTZ_NAMES,
    MAX_ABS_FLUXCAL,
    MIN_CLEAN_EPOCHS,
    PHOTFLAG_DETECT,
    PHOTFLAG_REJECT_MASK,
    SENTINEL_MJD,
    SNN_DIM,
    SNN_STEPS,
    TF_CH,
    TF_LEN,
    LCArrays,
    _limit_threads,
    hostz_block,
    snn_steps,
    tf_tokens,
)

__all__ = [
    "CLASS_NAMES", "CLASS3_NAMES", "AUX_NAMES", "HOSTZ_NAMES", "LabelMap", "ModelInfo", "SimProduct",
    "AugmentConfig", "FitsTableStream", "make_uid", "split_uid", "discover_products", "parse_readme",
    "load_label_map_json", "build_label_map", "resolve_labels", "assign_split_sim", "process_file",
    "lc_window_summary", "pack_bandmask", "unpack_bandmask", "augment_tokens", "stratified_folds",
    "read_head_table", "read_list", "read_dump", "SUMMARY_NAMES", "featurize_full", "shard_name", "class_from_name",
    "class_from_template_sntype", "LCArrays", "z_bin", "TRUTH_COLUMNS", "SPLIT_RULES", "TEMPLATE_SNTYPE_NAMES",
    "hostz_inputs", "HOSTZ_POLICIES", "zhost_eff_pass", "fluxcal_zero_point", "read_speclike_accept",
    "parse_genversion_tags", "load_augment_defaults", "AUGMENT_DEFAULTS_JSON", "true_flux_onset",
]

# --------------------------------------------------------------------------------------------
# Taxonomy
# --------------------------------------------------------------------------------------------
CLASS_NAMES: tuple[str, ...] = ("Ia", "CC_II", "CC_Ibc", "Iax", "91bg", "SLSN", "TDE", "AGN", "Mdwarf", "Other")
CLASS_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}
CLASS3_NAMES = ("Ia", "CC_II", "CC_Ibc")
#: Names of SNANA/V19 template SNTYPE codes, used only for the ``subtype`` string (class comes from the
#: code range); ``label_map.json`` ``template_sntype_names`` overrides them.
TEMPLATE_SNTYPE_NAMES: dict[int, str] = {
    20: "II", 21: "IIn", 22: "IIL", 23: "IIb", 24: "IIP", 25: "II", 26: "II-87A", 29: "II",
    30: "Ibc", 31: "Ibc", 32: "Ib", 33: "Ic", 34: "Ibc", 35: "Ic-BL", 39: "Ibc",
}
SPLIT_SIM_VALUES = ("train", "val", "test_datalike", "test_speclike", "phase0b", "upstream_datalike", "unassigned")

#: Regex rules mapping a GENVERSION name to ``split_sim`` (first match wins; case-insensitive).
SPLIT_RULES: tuple[tuple[str, str], ...] = (
    ("phase0b", r"phase0b|(^|[_-])p0b([_-]|$)"),
    ("upstream_datalike", r"^pip_"),
    ("test_speclike", r"spec[_-]?like"),
    ("test_datalike", r"data[_-]?like|datadessim"),
    ("val", r"(^|[_-])val(id|idation)?([_-]|$|\d)"),
    ("train", r"(^|[_-])train([_-]|$|\d)"),
)

PHOT_COLUMNS = ("MJD", "BAND", "FLT", "PHOTFLAG", "FLUXCAL", "FLUXCALERR")
#: HEAD columns read for every row (missing ones become NaN / "").
HEAD_NUMERIC = (
    "SNTYPE", "PTROBS_MIN", "PTROBS_MAX", "NOBS", "MWEBV", "MWEBV_ERR", "REDSHIFT_FINAL", "REDSHIFT_FINAL_ERR",
    "HOSTGAL_SPECZ", "HOSTGAL_SPECZ_ERR", "HOSTGAL_PHOTOZ", "HOSTGAL_PHOTOZ_ERR", "HOSTGAL_LOGMASS",
    "HOSTGAL_LOGMASS_ERR", "HOSTGAL_LOGSFR", "HOSTGAL_LOGsSFR", "HOSTGAL_COLOR", "HOSTGAL_OBJID",
    "PEAKMJD", "MJD_TRIGGER", "MJD_DETECT_FIRST", "MJD_DETECT_LAST", "RA", "DEC",
    "SIM_TYPE_INDEX", "SIM_TEMPLATE_INDEX", "SIM_MODEL_INDEX", "SIM_NON1a", "SIM_LIBID", "SIM_REDSHIFT_CMB",
    "SIM_REDSHIFT_HOST", "SIM_DLMU", "SIM_PEAKMJD", "SIM_AV", "SIM_RV", "SIM_SALT2x1", "SIM_SALT2c",
    "SIM_SALT2mB", "SIM_MJD_EXPLODE", "SIM_REDSHIFT_FLAG", "SIM_SEARCHEFF_MASK", "SIM_PEAKMAG_g", "SIM_PEAKMAG_r", "SIM_PEAKMAG_i", "SIM_PEAKMAG_z", "SIM_HOSTLIB_GALID",
)
HEAD_STRINGS = ("SNID", "FIELD", "SIM_TYPE_NAME", "SIM_MODEL_NAME")
#: Catalog columns carrying simulation truth (never features; see validate_feature_columns).
TRUTH_COLUMNS = ("binary_ia", "class_multi", "class_name", "class3", "subtype", "gentype", "template_index",
                 "template_sntype", "label_source", "snana_sntype", "sim_type_name", "sim_model_name")

#: All stored FLUXCAL / FLUXCALERR are on this zero point (``FLUXCAL = 10**(-0.4 (m - 27.5))``).
FLUXCAL_ZP_TARGET = 27.5
#: Products without a ``ZP_FLUXCAL`` primary-header keyword that are known to be on 27.5 (released upstream
#: PIP_* samples written by older SNANA). Anything else without the keyword is an error.
KNOWN_ZP_WITHOUT_HEADER: dict[str, float] = {"PIP_*": 27.5}
#: SNANA ``SIM_SEARCHEFF_MASK`` bit for "zSpec from host found" (APPLYMASK_SEARCHEFF_zHOST in
#: SNANA src/sntools_trigger.h; manual §"search efficiency": += 4 unconfirmed with host redshift).
SEARCHEFF_ZHOST_BIT = 4
SEASON_GAP_DAYS = 100.0     # consecutive-night gap starting a new observing season
NIGHT_GAP_DAYS = 0.5        # epochs closer than this belong to the same night / visit
FLUXCAL_ZP = 27.5


# --------------------------------------------------------------------------------------------
# uid
# --------------------------------------------------------------------------------------------
_UID_ROW_BITS, _UID_FILE_BITS = 24, 7


def genversion_key(genversion: str) -> int:
    return zlib.crc32(genversion.encode()) & 0xFFFFFFFF


def make_uid(genversion: str, file_idx: int, row_idx) -> np.ndarray:
    """``crc32(genversion) << 31 | file_idx << 24 | row_idx`` (int64, non-negative)."""
    r = np.asarray(row_idx, np.int64)
    if not (0 <= int(file_idx) < (1 << _UID_FILE_BITS)):
        raise ValueError(f"file_idx {file_idx} out of range (< {1 << _UID_FILE_BITS} HEAD files per GENVERSION)")
    if r.size and (r.min() < 0 or r.max() >= (1 << _UID_ROW_BITS)):
        raise ValueError(f"row_idx out of range (< {1 << _UID_ROW_BITS} rows per HEAD file)")
    hi = np.int64(genversion_key(genversion)) << np.int64(_UID_ROW_BITS + _UID_FILE_BITS)
    return hi | (np.int64(file_idx) << np.int64(_UID_ROW_BITS)) | r


def split_uid(uid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.asarray(uid, np.int64)
    return (u >> (_UID_ROW_BITS + _UID_FILE_BITS), (u >> _UID_ROW_BITS) & ((1 << _UID_FILE_BITS) - 1),
            u & ((1 << _UID_ROW_BITS) - 1))


# --------------------------------------------------------------------------------------------
# Streaming FITS binary-table reader (bounded memory for multi-GB gzipped PHOT tables)
# --------------------------------------------------------------------------------------------
_TFORM = {"L": "i1", "B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8", "C": ">c8", "M": ">c16"}


def _read_header_blocks(f) -> str:
    out = []
    while True:
        blk = f.read(2880)
        if len(blk) < 2880:
            raise EOFError("truncated FITS header")
        s = blk.decode("ascii", errors="replace")
        out.append(s)
        for i in range(0, 2880, 80):
            if s[i:i + 8] == "END     ":
                return "".join(out)


def _hdr_dict(text: str) -> dict:
    d = {}
    for i in range(0, len(text), 80):
        card = text[i:i + 80]
        key = card[:8].strip()
        if key == "HIERARCH" and "=" in card:          # long keywords, e.g. "HIERARCH ZP_FLUXCAL = 27.5"
            key, val = card[9:].split("=", 1)
            key = key.strip()
        elif key in ("", "COMMENT", "HISTORY", "END") or card[8:10] != "= ":
            continue
        else:
            val = card[10:]
        if val.lstrip().startswith("'"):
            m = re.match(r"\s*'((?:[^']|'')*)'", val)
            d[key] = m.group(1).replace("''", "'").rstrip() if m else val.strip()
        else:
            v = val.split("/")[0].strip()
            try:
                d[key] = int(v)
            except ValueError:
                try:
                    d[key] = float(v)
                except ValueError:
                    d[key] = {"T": True, "F": False}.get(v, v)
    return d


class FitsTableStream:
    """Sequential reader of the first BINTABLE extension of a (gzipped) FITS file.

    Only fixed-width columns are supported (``L B I J K E D C M A`` with repeat counts, which is all SNANA
    writes). Rows are returned as a big-endian structured array; :meth:`column` converts to native dtypes and
    applies ``TSCAL``/``TZERO``.
    """

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        op = gzip.open if self.path.suffix == ".gz" else open
        self.f = op(self.path, "rb")
        h0 = _hdr_dict(_read_header_blocks(self.f))
        self.primary = h0
        nax = int(h0.get("NAXIS", 0))
        if nax:
            n = abs(int(h0["BITPIX"])) // 8 * int(np.prod([h0[f"NAXIS{i}"] for i in range(1, nax + 1)]))
            self._skip_bytes(int(math.ceil(n / 2880.0)) * 2880)
        h1 = _hdr_dict(_read_header_blocks(self.f))
        if h1.get("XTENSION", "").strip() != "BINTABLE":
            raise ValueError(f"{path}: first extension is not a BINTABLE")
        self.header = h1
        self.nrows, self.rowlen = int(h1["NAXIS2"]), int(h1["NAXIS1"])
        names, fmts, self.scale = [], [], {}
        for i in range(1, int(h1["TFIELDS"]) + 1):
            name = str(h1[f"TTYPE{i}"]).strip()
            m = re.match(r"^\s*(\d*)([A-Z])", str(h1[f"TFORM{i}"]))
            rep, code = int(m.group(1) or 1), m.group(2)
            if code == "A":
                fmt = f"S{rep}"
            elif code == "X":
                fmt = ("u1", (int(math.ceil(rep / 8)),))
            elif code in _TFORM:
                fmt = _TFORM[code] if rep == 1 else (_TFORM[code], (rep,))
            else:
                raise ValueError(f"{path}: unsupported TFORM {h1[f'TFORM{i}']!r} for {name}")
            names.append(name)
            fmts.append(fmt)
            if f"TSCAL{i}" in h1 or f"TZERO{i}" in h1:
                self.scale[name] = (float(h1.get(f"TSCAL{i}", 1.0)), float(h1.get(f"TZERO{i}", 0.0)))
        self.dtype = np.dtype({"names": names, "formats": fmts})
        if self.dtype.itemsize != self.rowlen:
            raise ValueError(f"{path}: row length {self.rowlen} != parsed dtype size {self.dtype.itemsize}")
        self.names = names
        self._upper = {n.upper(): n for n in names}
        self.pos = 0

    def _skip_bytes(self, n: int):
        while n > 0:
            b = self.f.read(min(n, 1 << 24))
            if not b:
                raise EOFError("unexpected EOF")
            n -= len(b)

    def has(self, name: str) -> bool:
        return name.upper() in self._upper

    def name(self, name: str) -> str | None:
        return self._upper.get(name.upper())

    def skip(self, n: int):
        if n < 0:
            raise ValueError("cannot seek backwards in a FitsTableStream")
        n = min(n, self.nrows - self.pos)
        self._skip_bytes(n * self.rowlen)
        self.pos += n

    def read(self, n: int) -> np.ndarray:
        n = max(0, min(n, self.nrows - self.pos))
        buf = self.f.read(n * self.rowlen)
        if len(buf) != n * self.rowlen:
            raise EOFError(f"{self.path}: truncated table data")
        self.pos += n
        return np.frombuffer(buf, dtype=self.dtype)

    def column(self, rows: np.ndarray, name: str, dtype=None) -> np.ndarray:
        real = self.name(name)
        v = rows[real]
        if v.dtype.kind == "S":
            return np.char.strip(np.char.decode(v, "ascii", errors="replace"))
        v = v.astype(v.dtype.newbyteorder("=")) if v.dtype.byteorder == ">" else np.asarray(v)
        if real in self.scale:
            s, z = self.scale[real]
            v = v * s + z
        return v.astype(dtype) if dtype is not None else v

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def read_head_table(path: str | os.PathLike, numeric=HEAD_NUMERIC, strings=HEAD_STRINGS,
                    extra_host: bool = True, chunk: int = 200_000) -> dict:
    """Selected HEAD columns (streamed in chunks; absent columns -> NaN / ""). Also returns ``_columns``."""
    from decam_snia.data.catalog import HOST_PHOT_HEAD_COLUMNS

    want_num = list(numeric) + (list(HOST_PHOT_HEAD_COLUMNS) if extra_host else [])
    with FitsTableStream(path) as s:
        cols = {c: [] for c in want_num + list(strings)}
        while s.pos < s.nrows:
            rows = s.read(chunk)
            for c in want_num:
                cols[c].append(s.column(rows, c, np.float64) if s.has(c) else np.full(len(rows), np.nan))
            for c in strings:
                cols[c].append(s.column(rows, c) if s.has(c) else np.full(len(rows), "", dtype="U1"))
        n = s.nrows
        present = list(s.names)
    out = {c: (np.concatenate(v) if v else np.zeros(0)) for c, v in cols.items()}
    out["_n"] = n
    out["_columns"] = present
    return out


# --------------------------------------------------------------------------------------------
# README / LIST / DUMP parsing
# --------------------------------------------------------------------------------------------
@dataclass
class ModelInfo:
    prefix: str                     # FITS prefix (e.g. "NONIaMODEL02"); "" if the product has one model only
    gentype: int | None = None
    name: str = ""                  # transient name from GENTYPE_TO_NAME
    ia_flag: str = ""               # "Ia" / "nonIa" column of GENTYPE_TO_NAME
    genmodel: str = ""
    ranseed: int | None = None
    non1a_keys: list = field(default_factory=list)
    non1a: dict = field(default_factory=dict)       # template INDEX -> template SNTYPE


def _parse_value(v: str) -> str:
    return v.split("#")[0].strip()


def parse_readme(path: str | os.PathLike) -> dict:
    """Parse an SNANA sim ``.README`` (``DOCUMENTATION`` YAML-ish block and/or legacy ``KEY: value`` lines).

    Returns ``{"genversion", "snana_version", "stat_summary", "input_files", "models": {prefix: ModelInfo},
    "keys": {flat last-seen key -> value}}``. Robust to missing blocks (fields left empty).
    """
    text = Path(path).read_text(errors="replace").splitlines()
    out = {"genversion": None, "snana_version": None, "stat_summary": {}, "input_files": [], "models": {},
           "keys": {}, "readme": str(path)}
    g2n: dict[int, tuple[str, str, str]] = {}
    section, cur, in_non1a = None, None, False
    for raw in text:
        line = raw.rstrip()
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^\s*([A-Za-z0-9_]+):\s*(.*)$", line)
        indent = len(line) - len(line.lstrip())
        if m and indent <= 2:
            key, val = m.group(1), _parse_value(m.group(2))
            in_non1a = False
            section, cur = key, None
            if key == "GENVERSION":
                out["genversion"] = val
            elif key == "SNANA_VERSION":
                out["snana_version"] = val
            elif key.startswith("INPUT_KEYS"):
                prefix = key[len("INPUT_KEYS"):].lstrip("_")
                cur = out["models"].setdefault(prefix, ModelInfo(prefix=prefix))
            out["keys"].setdefault(key, val)
            continue
        mk = re.match(r"^\s*(GENVERSION|SNANA_VERSION):\s*(\S+)", line)
        if mk:
            fld = "genversion" if mk.group(1) == "GENVERSION" else "snana_version"
            out[fld] = out[fld] or mk.group(2)
        if section == "OUTPUT_SUMMARY":   # direct snana.exe READMEs (no STAT_SUMMARY block)
            mm = re.match(r"^\s*(NGENLC_TOT|NGENLC_WRITE|NGENSPEC_WRITE|CPU_MINUTES):\s*([\d.]+)", line)
            if mm:
                tot = out["stat_summary"].setdefault("TOTAL", {})
                key = {"NGENLC_TOT": "NLC_GEN", "NGENLC_WRITE": "NLC_WRITE", "NGENSPEC_WRITE": "NSPEC_WRITE",
                       "CPU_MINUTES": "CPU_MIN"}[mm.group(1)]
                tot[key] = float(mm.group(2)) if key == "CPU_MIN" else int(float(mm.group(2)))
            continue
        if section == "GENTYPE_TO_NAME":
            mm = re.match(r"^\s*(-?\d+)\s*:\s*(\S+)\s+(\S+)\s*(\S*)", line)
            if mm:
                g2n[int(mm.group(1))] = (mm.group(2), mm.group(3), mm.group(4))
            continue
        if section == "STAT_SUMMARY":
            mm = re.match(r"^\s*-\s*(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)", line)
            if mm:
                out["stat_summary"][mm.group(1)] = {"NLC_GEN": int(mm.group(2)), "NLC_WRITE": int(mm.group(3)),
                                                    "NSPEC_WRITE": int(mm.group(4)), "CPU_MIN": float(mm.group(5))}
            continue
        if section == "INPUT_FILES":
            mm = re.match(r"^\s*-\s*(\S+)\s+(\S+)", line)
            if mm:
                out["input_files"].append([mm.group(1), mm.group(2)])
            continue
        if section and section.startswith("INPUT_KEYS") and cur is not None:
            if in_non1a and re.match(r"^\s*-\s*[-\d.eE+\s]+$", line):
                vals = line.strip()[1:].split()
                keys = cur.non1a_keys or ["INDEX", "WGT", "MAGOFF", "MAGSMEAR", "SNTYPE"]
                rec = dict(zip([k.upper() for k in keys], vals))
                if "INDEX" in rec and "SNTYPE" in rec:
                    cur.non1a[int(float(rec["INDEX"]))] = int(float(rec["SNTYPE"]))
                continue
            mm = re.match(r"^\s*([A-Za-z0-9_]+):\s*(.*)$", line)
            if not mm:
                continue
            k, v = mm.group(1), _parse_value(mm.group(2))
            in_non1a = k == "NON1A"
            if k == "GENTYPE":
                try:
                    cur.gentype = int(v.split()[0])
                except (ValueError, IndexError):
                    pass
            elif k == "GENMODEL":
                cur.genmodel = v
            elif k == "RANSEED":
                try:
                    cur.ranseed = int(v.split()[0])
                except (ValueError, IndexError):
                    pass
            elif k == "NON1A_KEYS":
                cur.non1a_keys = v.split()[1:]
            elif k == "NON1A" and v:   # inline "NON1A: INDEX WGT ..." legacy form
                vals = v.split()
                keys = cur.non1a_keys or ["INDEX", "WGT", "MAGOFF", "MAGSMEAR", "SNTYPE"]
                rec = dict(zip([kk.upper() for kk in keys], vals))
                if "INDEX" in rec and "SNTYPE" in rec:
                    cur.non1a[int(float(rec["INDEX"]))] = int(float(rec["SNTYPE"]))
            out["keys"].setdefault(k, v)
    # legacy (non-DOCUMENTATION) READMEs: flat "GENTYPE: 20" + "NON1A: idx wgt ..." lines
    if not out["models"]:
        legacy = ModelInfo(prefix="")
        for raw in text:
            mm = re.match(r"^\s*(GENTYPE|GENMODEL|RANSEED|NON1A_KEYS|NON1A):\s*(.*)$", raw)
            if not mm:
                continue
            k, v = mm.group(1), _parse_value(mm.group(2))
            if k == "GENTYPE" and v:
                legacy.gentype = int(v.split()[0])
            elif k == "GENMODEL":
                legacy.genmodel = v
            elif k == "RANSEED" and v:
                legacy.ranseed = int(v.split()[0])
            elif k == "NON1A_KEYS":
                legacy.non1a_keys = v.split()[1:]
            elif k == "NON1A" and v:
                vals = v.split()
                keys = legacy.non1a_keys or ["INDEX", "WGT", "MAGOFF", "MAGSMEAR", "SNTYPE"]
                rec = dict(zip([kk.upper() for kk in keys], vals))
                if "INDEX" in rec and "SNTYPE" in rec:
                    legacy.non1a[int(float(rec["INDEX"]))] = int(float(rec["SNTYPE"]))
        if legacy.gentype is not None or legacy.non1a:
            out["models"][""] = legacy
    for gt, (iaflag, name, prefix) in g2n.items():
        hits = [mi for p, mi in out["models"].items() if prefix and p == prefix]
        if not hits:
            hits = [mi for mi in out["models"].values() if mi.gentype == gt and not mi.name]
        if not hits and prefix:
            hits = [out["models"].setdefault(prefix, ModelInfo(prefix=prefix, gentype=gt))]
        for mi in hits:
            mi.gentype = gt if mi.gentype is None else mi.gentype
            mi.name, mi.ia_flag = name, iaflag
    out["gentype_to_name"] = {str(k): list(v) for k, v in g2n.items()}
    return out


def read_list(path: str | os.PathLike) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def read_dump(path: str | os.PathLike, usecols=None):
    """SIMGEN ``.DUMP[.gz]`` (``VARNAMES:`` / ``SN:`` rows) -> pandas DataFrame."""
    import pandas as pd
    op = gzip.open if str(path).endswith(".gz") else open
    names, rows = None, []
    with op(path, "rt") as f:
        for ln in f:
            if ln.startswith("VARNAMES:"):
                names = ln.split()[1:]
            elif ln.startswith("SN:") and names:
                rows.append(ln.split()[1:])
    df = pd.DataFrame(rows, columns=names)
    if usecols is not None:
        df = df[[c for c in usecols if c in df]]
    return df.apply(pd.to_numeric, errors="ignore")


# --------------------------------------------------------------------------------------------
# Product discovery
# --------------------------------------------------------------------------------------------
@dataclass
class SimFile:
    file_idx: int
    head: str
    phot: str
    prefix: str


@dataclass
class SimProduct:
    genversion: str
    directory: str
    readme: str | None
    dump: str | None
    list_file: str | None
    files: list = field(default_factory=list)       # list[SimFile]
    missing: list = field(default_factory=list)     # problems found (missing PHOT, ...)


def _resolve_fits(d: Path, name: str) -> Path | None:
    for cand in (d / name, d / (name + ".gz"), d / name.replace(".gz", "")):
        if cand.exists():
            return cand
    return None


def _is_placeholder(p: Path) -> bool:
    if p.stat().st_size == 0:
        return True
    if p.stat().st_size > 2048:
        return False
    with open(p, "rb") as f:
        return f.read(64).startswith(b"version https://git-lfs")


def _prefix_of(head_name: str, prefixes) -> str:
    hits = [p for p in prefixes if p and re.search(rf"(^|_){re.escape(p)}([_-]|$)", head_name)]
    return max(hits, key=len) if hits else ""


def discover_products(roots, pattern: str = "*", include_incomplete: bool = False) -> list[SimProduct]:
    """Find every GENVERSION directory (contains ``*_HEAD.FITS[.gz]``) below ``roots``; sorted by name.

    Directories without any HEAD file are skipped; PHOT files that are missing / LFS pointers (< 1 kB) are
    recorded in ``SimProduct.missing`` and those HEAD files are not scheduled. Products whose README lacks the
    end-of-job statistics (snana.exe still running) are skipped unless ``include_incomplete``.
    """
    roots = [Path(r) for r in ([roots] if isinstance(roots, (str, Path)) else roots)]
    dirs = set()
    for r in roots:
        if not r.exists():
            continue
        for hp in list(r.rglob("*_HEAD.FITS.gz")) + list(r.rglob("*_HEAD.FITS")):
            dirs.add(hp.parent)
    prods = []
    for d in sorted(dirs):
        gv = d.name
        readmes = sorted(d.glob("*.README"))
        rd = next((p for p in readmes if p.stem == gv), readmes[0] if len(readmes) == 1 else None)
        if rd is None and readmes:
            rd = readmes[0]
        if rd is not None:
            try:
                g2 = parse_readme(rd)["genversion"]
                gv = g2 or gv
            except Exception:  # pragma: no cover - unreadable README -> keep dir name
                pass
        if not fnmatch.fnmatch(gv, pattern):
            continue
        lst = d / f"{d.name}.LIST"
        dump = next((p for p in (d / f"{d.name}.DUMP.gz", d / f"{d.name}.DUMP") if p.exists()), None)
        if dump is None:
            dumps = sorted(d.glob("*.DUMP*"))
            dump = dumps[0] if dumps else None
        listed = read_list(lst) if lst.exists() else []
        if listed:
            heads = [_resolve_fits(d, n) for n in listed]
            heads = [h for h in heads if h is not None]
        else:   # missing or empty .LIST (direct snana.exe runs) -> glob
            heads = sorted(set(d.glob("*_HEAD.FITS.gz")) | set(d.glob("*_HEAD.FITS")))
        parsed = parse_readme(rd) if rd is not None else None
        prefixes = list(parsed["models"]) if parsed else []
        p = SimProduct(gv, str(d), str(rd) if rd else None, str(dump) if dump else None,
                       str(lst) if lst.exists() else None)
        if parsed is not None and not parsed["stat_summary"] and not include_incomplete:
            p.missing.append("job not finished (README has no end-of-job STAT_SUMMARY / OUTPUT_SUMMARY) -> skipped")
            prods.append(p)
            continue
        for hp in heads:
            pname = hp.name.replace("_HEAD.FITS", "_PHOT.FITS")
            pp = hp.with_name(pname)
            if not pp.exists():
                alt = _resolve_fits(d, pname.replace(".gz", ""))
                pp = alt if alt is not None else pp
            if not pp.exists():
                p.missing.append(f"missing PHOT for {hp.name}")
                continue
            if _is_placeholder(hp) or _is_placeholder(pp):
                p.missing.append(f"{hp.name}: HEAD/PHOT is a git-LFS pointer or empty")
                continue
            p.files.append(SimFile(len(p.files), str(hp), str(pp), _prefix_of(hp.name, prefixes)))
        prods.append(p)
    return prods


# --------------------------------------------------------------------------------------------
# Label map
# --------------------------------------------------------------------------------------------
def class_from_name(name) -> str | None:
    """Deterministic keyword map from an explicit model / class name to :data:`CLASS_NAMES` (None = ambiguous)."""
    if name is None:
        return None
    raw = str(name).strip()
    if raw in CLASS_INDEX:
        return raw
    s = raw.lower().replace(" ", "").replace("_", "-")
    if not s:
        return None
    if "91bg" in s:
        return "91bg"
    if "iax" in s:
        return "Iax"
    if "slsn" in s:
        return "SLSN"
    if re.search(r"(^|[^a-z])tde([^a-z]|$)", s) or s.startswith("tde"):
        return "TDE"
    if re.search(r"agn|qso|quasar|drw", s):
        return "AGN"
    if re.search(r"m-?dwarf|mdwarf|dwarf|flare|m-?star", s):
        return "Mdwarf"
    if re.search(r"kilonova|(^|[^a-z])kn([^a-z]|$)|pisn|ilot|cart|other", s):
        return "Other"
    parts = [p for p in re.split(r"[+/,]", s) if p]
    kinds = set()
    for p in parts:
        p2 = p[2:] if p.startswith("sn") else p
        if re.fullmatch(r"(cc-)?ii[a-z-]*|ii", p2) or p2 in ("cc-ii", "ii"):
            kinds.add("CC_II")
        elif re.fullmatch(r"(cc-)?i[bc][a-z-]*", p2):
            kinds.add("CC_Ibc")
        elif re.fullmatch(r"ia(-norm(al)?)?|salt[0-9a-z.-]*|ia-salt[0-9a-z.-]*", p2) or p2.startswith("salt"):
            kinds.add("Ia")
        else:
            kinds.add("?")
    if len(kinds) == 1 and "?" not in kinds:
        return kinds.pop()
    return None


def class_from_template_sntype(code: int) -> str | None:
    c = int(code)
    base = c - 100 if c >= 100 else c
    if base in (1,):
        return "Ia"
    if 20 <= base <= 29:
        return "CC_II"
    if 30 <= base <= 39:
        return "CC_Ibc"
    if 40 <= base <= 49 or 60 <= base <= 69:
        return "SLSN"
    return None


@dataclass
class LabelMap:
    """GENTYPE -> class and (GENTYPE, template index) -> template SNTYPE tables with provenance."""
    gentypes: dict = field(default_factory=dict)       # int -> {"class": str|None, "name": str, "source": str}
    templates: dict = field(default_factory=dict)      # int gentype (or -1 = any) -> {int index: int sntype}
    template_names: dict = field(default_factory=dict) # int sntype -> name
    template_classes: dict = field(default_factory=dict)  # int sntype -> class (explicit, from json)
    split_rules: dict = field(default_factory=dict)    # glob -> split_sim
    sources: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)

    def to_json(self) -> dict:
        return {"gentypes": {str(k): v for k, v in sorted(self.gentypes.items())},
                "templates": {str(g): {str(i): s for i, s in sorted(t.items())} for g, t in sorted(self.templates.items())},
                "template_names": {str(k): v for k, v in sorted(self.template_names.items())},
                "template_classes": {str(k): v for k, v in sorted(self.template_classes.items())},
                "split_rules": self.split_rules, "sources": self.sources, "conflicts": self.conflicts}

    @classmethod
    def from_json(cls, d: dict) -> "LabelMap":
        return cls(gentypes={int(k): v for k, v in d.get("gentypes", {}).items()},
                   templates={int(g): {int(i): int(s) for i, s in t.items()} for g, t in d.get("templates", {}).items()},
                   template_names={int(k): v for k, v in d.get("template_names", {}).items()},
                   template_classes={int(k): v for k, v in d.get("template_classes", {}).items()},
                   split_rules=d.get("split_rules", {}), sources=d.get("sources", []),
                   conflicts=d.get("conflicts", []))

    # -- mutation helpers ------------------------------------------------------------------------
    def add_gentype(self, gentype: int, cls_name: str | None, name: str, source: str):
        cur = self.gentypes.get(int(gentype))
        if cur is None:
            self.gentypes[int(gentype)] = {"class": cls_name, "name": name, "source": source}
            return
        if cls_name and cur.get("class") and cls_name != cur["class"]:
            ia_conflict = (cls_name == "Ia") != (cur["class"] == "Ia")
            msg = (f"GENTYPE {gentype}: class {cur['class']!r} ({cur['source']}) vs {cls_name!r} ({source})")
            if ia_conflict:
                raise ValueError("Ia / non-Ia label conflict: " + msg)
            self.conflicts.append(msg)
        if not cur.get("class") and cls_name:
            cur["class"], cur["source"] = cls_name, source
        if not cur.get("name") and name:
            cur["name"] = name

    def add_template(self, gentype: int | None, index: int, sntype: int, source: str):
        g = -1 if gentype is None else int(gentype)
        t = self.templates.setdefault(g, {})
        if int(index) in t and t[int(index)] != int(sntype):
            raise ValueError(f"template {index} (GENTYPE {g}): SNTYPE {t[int(index)]} vs {sntype} ({source})")
        t[int(index)] = int(sntype)

    def template_lookup(self, gentype: int, index: int) -> int | None:
        for g in (int(gentype), -1):
            t = self.templates.get(g)
            if t and int(index) in t:
                return t[int(index)]
        return None

    def template_name(self, code: int) -> str:
        return self.template_names.get(int(code), TEMPLATE_SNTYPE_NAMES.get(int(code), f"sntype{int(code)}"))

    def template_class(self, code: int) -> str | None:
        return self.template_classes.get(int(code)) or class_from_template_sntype(code)


def _intlike(k) -> bool:
    try:
        int(str(k))
        return True
    except ValueError:
        return False


def _rec_class(v) -> tuple[str | None, str]:
    if isinstance(v, str):
        return class_from_name(v), v
    if not isinstance(v, dict):
        return None, ""
    name = str(v.get("name") or v.get("model") or v.get("transient_name") or v.get("label") or "")
    for k in ("class", "class_name", "class_multi", "classname", "category", "type"):
        if isinstance(v.get(k), str):
            c = class_from_name(v[k])
            if c:
                return c, name
    if isinstance(v.get("is_ia"), bool) and v["is_ia"] and not name:
        return "Ia", name
    return class_from_name(name), name


def load_label_map_json(path: str | os.PathLike, lm: LabelMap | None = None) -> LabelMap:
    """Merge a ``label_map.json`` (tolerant schema, see module doc) into ``lm``."""
    lm = lm or LabelMap()
    d = json.loads(Path(path).read_text())
    src = f"label_map.json:{path}"
    lm.sources.append(src)

    def walk(obj, ctx: str):
        if isinstance(obj, list):
            for rec in obj:
                if not isinstance(rec, dict):
                    continue
                low = {str(k).lower(): v for k, v in rec.items()}
                idx = low.get("index", low.get("template_index", low.get("non1a_index")))
                gt = low.get("gentype", low.get("sim_type_index"))
                if idx is not None and ("sntype" in low or "template_sntype" in low):
                    lm.add_template(None if gt is None else int(gt), int(idx),
                                    int(low.get("sntype", low.get("template_sntype"))), src)
                    if low.get("subtype"):
                        lm.template_names.setdefault(int(low.get("sntype", low.get("template_sntype"))),
                                                     str(low["subtype"]))
                elif gt is not None:
                    c, name = _rec_class(rec)
                    lm.add_gentype(int(gt), c, name, src)
            return
        if not isinstance(obj, dict):
            return
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in ("genversion_split", "split_rules", "split_sim", "genversion_to_split") and isinstance(v, dict):
                lm.split_rules.update({str(a): str(b) for a, b in v.items()})
            elif ("templ" in kl and "name" in kl) or kl in ("template_sntype_names", "sntype_names"):
                if isinstance(v, dict):
                    for a, b in v.items():
                        if _intlike(a):
                            if isinstance(b, dict):
                                if b.get("name") or b.get("subtype"):
                                    lm.template_names[int(a)] = str(b.get("name") or b.get("subtype"))
                                c = _rec_class(b)[0]
                                if c:
                                    lm.template_classes[int(a)] = c
                            else:
                                lm.template_names[int(a)] = str(b)
            elif "templ" in kl or "non1a" in kl:
                if isinstance(v, list):
                    walk(v, "templates")
                elif isinstance(v, dict):
                    for a, b in v.items():
                        if isinstance(b, dict) and _intlike(a) and all(_intlike(x) for x in b):
                            for i, s in b.items():  # {gentype: {index: sntype|{sntype:..}}}
                                code = s.get("sntype", s.get("template_sntype")) if isinstance(s, dict) else s
                                lm.add_template(int(a), int(i), int(code), src)
                                if isinstance(s, dict) and s.get("subtype"):
                                    lm.template_names.setdefault(int(code), str(s["subtype"]))
                        elif _intlike(a) and (isinstance(b, (int, str)) and _intlike(b)):
                            lm.add_template(None, int(a), int(b), src)   # {index: sntype}
                        elif _intlike(a) and isinstance(b, dict) and ("sntype" in b or "template_sntype" in b):
                            code = int(b.get("sntype", b.get("template_sntype")))
                            gt = b.get("gentype")
                            lm.add_template(None if gt is None else int(gt), int(a), code, src)
                            if b.get("subtype"):
                                lm.template_names.setdefault(code, str(b["subtype"]))
                        elif isinstance(b, (dict, list)):
                            walk({f"templates_{a}": b} if isinstance(b, dict) else b, "templates")
            elif "gentype" in kl or kl in ("classes_by_gentype", "types"):
                if isinstance(v, list):
                    walk(v, "gentypes")
                elif isinstance(v, dict):
                    for a, b in v.items():
                        if _intlike(a):
                            c, name = _rec_class(b)
                            lm.add_gentype(int(a), c, name, src)
                            if isinstance(b, dict):
                                tt = b.get("templates") or b.get("non1a")
                                if isinstance(tt, dict):
                                    for i, s in tt.items():
                                        code = s.get("sntype") if isinstance(s, dict) else s
                                        lm.add_template(int(a), int(i), int(code), src)
            elif isinstance(v, (dict, list)):
                walk(v, kl)

    walk(d, "")
    return lm


def build_label_map(products: list[SimProduct], label_map_json: str | os.PathLike | None = None) -> LabelMap:
    """label_map.json first (if given and present), then every product README; conflicts recorded/raised."""
    lm = LabelMap()
    if label_map_json and Path(label_map_json).exists():
        load_label_map_json(label_map_json, lm)
    for p in products:
        if not p.readme:
            continue
        r = parse_readme(p.readme)
        src = f"README:{p.genversion}"
        lm.sources.append(src)
        for mi in r["models"].values():
            if mi.gentype is None:
                continue
            template_model = bool(mi.non1a) or "NON1A" in mi.genmodel.upper()
            c = None
            if not template_model:
                c = class_from_name(mi.name) or class_from_name(Path(mi.genmodel).name)
                if c is None and mi.ia_flag.lower() == "ia":
                    c = "Ia"
            lm.add_gentype(mi.gentype, c, mi.name or Path(mi.genmodel).name, src)
            for i, s in mi.non1a.items():
                lm.add_template(mi.gentype, i, s, src)
    return lm


def resolve_labels(lm: LabelMap, gentype, template_index) -> dict:
    """Vectorized truth labels for rows with ``SIM_TYPE_INDEX = gentype`` and ``SIM_TEMPLATE_INDEX``."""
    g = np.asarray(gentype, np.float64)
    t = np.asarray(template_index, np.float64)
    n = len(g)
    cm = np.full(n, -1, np.int8)
    tsn = np.full(n, -1, np.int16)
    sub = np.full(n, "", dtype=object)
    src = np.full(n, "unresolved", dtype=object)
    gi = np.where(np.isfinite(g), g, -999).astype(np.int64)
    ti = np.where(np.isfinite(t), t, -999).astype(np.int64)
    pairs, inv = np.unique(np.stack([gi, ti], 1), axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    for k, (gg, tt) in enumerate(pairs):
        m = inv == k
        info = lm.gentypes.get(int(gg))
        code = lm.template_lookup(int(gg), int(tt)) if tt != -999 else None
        cls_name, s_name, how = None, "", "unresolved"
        if code is not None and lm.template_class(code) and (info is None or not info.get("class")):
            cls_name, s_name, how = lm.template_class(code), lm.template_name(code), "gentype+template_table"
            tsn[m] = code
        elif info is not None and info.get("class"):
            cls_name, s_name, how = info["class"], info["class"], "gentype"
            if code is not None:
                tsn[m] = code
        if cls_name is not None:
            cm[m] = CLASS_INDEX[cls_name]
            sub[m] = s_name or cls_name
            src[m] = how
    c3 = np.full(n, -1, np.int8)
    for j, c in enumerate(CLASS3_NAMES):
        c3[cm == CLASS_INDEX[c]] = j
    return {"class_multi": cm, "binary_ia": np.where(cm < 0, -1, (cm == CLASS_INDEX["Ia"]).astype(np.int8)).astype(np.int8),
            "class3": c3, "template_sntype": tsn, "subtype": sub.astype(str), "label_source": src.astype(str),
            "class_name": np.array([CLASS_NAMES[c] if c >= 0 else "unresolved" for c in cm], dtype=object).astype(str)}


def assign_split_sim(genversion: str, overrides: dict | None = None) -> str:
    """``split_sim`` for a GENVERSION: explicit glob overrides (CLI / label_map.json) first, then :data:`SPLIT_RULES`."""
    for pat, val in (overrides or {}).items():
        if fnmatch.fnmatch(genversion, pat) or fnmatch.fnmatch(genversion.lower(), pat.lower()):
            return val
    for val, rx in SPLIT_RULES:
        if re.search(rx, genversion, flags=re.IGNORECASE):
            return val
    return "unassigned"


# --------------------------------------------------------------------------------------------
# Per-light-curve summaries (shared with the validation script, real data use identical code)
# --------------------------------------------------------------------------------------------
SUMMARY_NAMES = ("n_clean", "t_first_rel", "t_last_rel", "span", "n_season", "n_nights", "max_gap", "med_night_dt",
                 "bands_per_night", "snr_max", "log10_fpk", "err_faint_med", "frac_neg3", "n_detect",
                 "color_gr_peak", "peak_mag")


def lc_window_summary(mjd, band, flux, err, detect, peakmjd: float) -> np.ndarray:
    """Per-LC window / noise metrics on *clean* epochs (definitions of the gap-doc §5 table)."""
    out = np.full(len(SUMMARY_NAMES), np.nan)
    n = len(mjd)
    out[0] = n
    if n == 0:
        return out
    o = np.argsort(mjd, kind="mergesort")
    t, b, f, e = (np.asarray(mjd, np.float64)[o], np.asarray(band)[o], np.asarray(flux, np.float64)[o],
                  np.asarray(err, np.float64)[o])
    pk = float(peakmjd) if peakmjd is not None and np.isfinite(peakmjd) and peakmjd > 40000 else np.nan
    out[1], out[2], out[3] = t[0] - pk, t[-1] - pk, t[-1] - t[0]
    night_start = np.concatenate([[True], np.diff(t) > NIGHT_GAP_DAYS])
    nid = np.cumsum(night_start) - 1
    nt = t[night_start]
    gaps = np.diff(nt)
    out[4] = 1 + int((gaps > SEASON_GAP_DAYS).sum())
    out[5] = len(nt)
    out[6] = gaps.max() if gaps.size else 0.0
    out[7] = np.median(gaps) if gaps.size else np.nan
    nb = np.zeros(len(nt))
    for bb in range(4):
        nb += np.bincount(nid[b == bb], minlength=len(nt)) > 0
    out[8] = nb.mean()
    with np.errstate(all="ignore"):
        snr = f / e
    out[9] = np.nanmax(snr)
    good = snr > 3
    if good.any():
        fp = f[good].max()
        out[10] = np.log10(fp)
        out[15] = FLUXCAL_ZP - 2.5 * np.log10(fp)
    faint = np.abs(snr) < 2
    out[11] = np.median(e[faint]) if faint.any() else np.nan
    out[12] = float((snr < -3).mean())
    out[13] = float(np.asarray(detect, bool)[o].sum())
    # g - r at the brightest night (both bands detected at S/N > 3 within that night)
    k = int(np.argmax(np.where(good, f, -np.inf))) if good.any() else -1
    if k >= 0:
        sel = nid == nid[k]
        fg = f[sel & (b == 0) & good]
        fr = f[sel & (b == 1) & good]
        if fg.size and fr.size:
            out[14] = -2.5 * np.log10(fg.max() / fr.max())
    return out


# --------------------------------------------------------------------------------------------
# Token store helpers + §4.7 augmentations (training-time only; OFF in stored arrays)
# --------------------------------------------------------------------------------------------
def pack_bandmask(band, clean, detect) -> np.ndarray:
    return (np.asarray(band, np.uint8) & 3) | (np.asarray(clean, np.uint8) << 2) | (np.asarray(detect, np.uint8) << 3)


def unpack_bandmask(bm) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bm = np.asarray(bm, np.uint8)
    return (bm & 3).astype(np.int64), ((bm >> 2) & 1).astype(bool), ((bm >> 3) & 1).astype(bool)


#: Real per-bit PHOTFLAG epoch rates (gap doc §5, real Track A); used only if no calibration file is given.
REAL_PHOTFLAG_BIT_RATES = {1: 0.5013, 2: 0.0106, 8: 0.0004, 32: 0.0041, 256: 0.0082, 512: 0.0124, 1024: 0.0522,
                           2048: 0.1129, 8192: 0.3314, 16384: 0.0087}


AUGMENT_DEFAULTS_JSON = Path(__file__).with_name("snana_augment_defaults.json")


def load_augment_defaults(path: str | os.PathLike | None = None) -> dict:
    """``augmentation_calibration`` block of the committed calibration JSON (written by
    ``scripts/calibrate_snana_augment.py`` from real DES minus Val/Test vs the v1 pilot); built-in fallback if absent."""
    p = Path(path) if path is not None else AUGMENT_DEFAULTS_JSON
    if p.exists():
        d = json.loads(p.read_text()).get("augmentation_calibration", {})
        if d:
            return {"photflag_bit_rates": {int(k): float(v) for k, v in d["photflag_bit_rates"].items()},
                    "outlier_epoch_frac": float(d["outlier_epoch_frac"]), "fluxerr_scale": float(d["fluxerr_scale"])}
    return {"photflag_bit_rates": {k: v for k, v in REAL_PHOTFLAG_BIT_RATES.items() if k not in (2048, 4096)},
            "outlier_epoch_frac": 0.005, "fluxerr_scale": 1.0}


_AUG_DEFAULTS = load_augment_defaults()


@dataclass
class AugmentConfig:
    """Seeded photometric-realism augmentations (§4.7). Every flag defaults to OFF; the *rates* default to the
    committed real-data calibration (:data:`AUGMENT_DEFAULTS_JSON`)."""
    seed: int = 0
    photflag_bits: bool = False
    photflag_bit_rates: dict = field(default_factory=lambda: dict(_AUG_DEFAULTS["photflag_bit_rates"]))
    outliers: bool = False
    outlier_epoch_frac: float = _AUG_DEFAULTS["outlier_epoch_frac"]   # per-epoch prob. of an extra S/N < -3 outlier
    outlier_snr_range: tuple = (3.0, 8.0)
    fluxerr_rescale: bool = False
    fluxerr_scale: float = _AUG_DEFAULTS["fluxerr_scale"]            # real / sim sky-limited FLUXCALERR
    fluxerr_add_noise: bool = True           # inflate flux noise consistently when scale > 1

    def any(self) -> bool:
        return self.photflag_bits or self.outliers or self.fluxerr_rescale

    @classmethod
    def from_json(cls, path_or_dict) -> "AugmentConfig":
        d = path_or_dict if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text())
        d = d.get("augmentation_calibration", d)
        kw = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "photflag_bit_rates" in kw:
            kw["photflag_bit_rates"] = {int(k): float(v) for k, v in kw["photflag_bit_rates"].items()}
        return cls(**kw)


def augment_tokens(dt, bandmask, flux, fluxerr, cfg: AugmentConfig, rng: np.random.Generator | None = None,
                   photflag=None):
    """Return augmented *copies* of one light curve's token arrays (inputs are never modified).

    * ``photflag_bits``: each real PHOTFLAG bit is set independently at its real per-epoch rate; an epoch
      whose injected bits hit ``PHOTFLAG_REJECT_MASK`` (1016) gets ``clean = 0``.
    * ``outliers``: a Bernoulli(``outlier_epoch_frac``) subset of epochs is replaced by negative-flux outliers
      ``flux = -U(snr_range) * fluxerr`` (real S/N < -3 epoch fraction).
    * ``fluxerr_rescale``: ``fluxerr *= scale`` (and flux noise inflated by ``sqrt(scale^2 - 1) * fluxerr``
      when ``scale > 1``).
    Returns ``(dt, bandmask, flux, fluxerr, photflag)``.
    """
    dt = np.array(dt, copy=True)
    bm = np.array(bandmask, np.uint8, copy=True)
    f = np.array(flux, np.float32, copy=True)
    e = np.array(fluxerr, np.float32, copy=True)
    pf = None if photflag is None else np.array(photflag, np.int64, copy=True)
    if not cfg.any():
        return dt, bm, f, e, pf
    rng = rng if rng is not None else np.random.default_rng(cfg.seed)
    n = len(f)
    if cfg.photflag_bits:
        inj = np.zeros(n, np.int64)
        for bit, rate in sorted(cfg.photflag_bit_rates.items()):
            inj |= np.where(rng.random(n) < float(rate), int(bit), 0)
        pf = inj if pf is None else (pf | inj)
        rej = (inj & PHOTFLAG_REJECT_MASK) != 0
        bm = np.where(rej, bm & np.uint8(0b11111011), bm).astype(np.uint8)
    if cfg.outliers and n:
        m = rng.random(n) < cfg.outlier_epoch_frac
        lo, hi = cfg.outlier_snr_range
        f = np.where(m, -rng.uniform(lo, hi, n) * e, f).astype(np.float32)
    if cfg.fluxerr_rescale and cfg.fluxerr_scale != 1.0:
        s = float(cfg.fluxerr_scale)
        if s > 1 and cfg.fluxerr_add_noise:
            f = (f + rng.normal(0.0, 1.0, n) * e * math.sqrt(s * s - 1.0)).astype(np.float32)
        e = (e * s).astype(np.float32)
    return dt, bm, f, e, pf


# --------------------------------------------------------------------------------------------
# Aux targets
# --------------------------------------------------------------------------------------------
def aux_targets(H: dict, class_multi: np.ndarray) -> np.ndarray:
    """``[n, 8]`` raw Stage-2 targets (:data:`AUX_NAMES`), NaN where undefined; x1 / c only for class Ia."""
    n = len(class_multi)
    A = np.full((n, len(AUX_NAMES)), np.nan, np.float32)
    z = H["SIM_REDSHIFT_CMB"]
    ok = np.isfinite(z) & (z > 0) & (z < 3)
    A[ok, 0] = z[ok]
    dl = H["SIM_DLMU"]
    for j, b in enumerate("griz"):
        pm = H[f"SIM_PEAKMAG_{b}"]
        with np.errstate(all="ignore"):
            am = pm - dl
            ok = (np.isfinite(pm) & (pm > 5) & (pm < 40) & np.isfinite(dl) & (dl > 20) & (am > -25) & (am < -5))
        A[ok, 1 + j] = am[ok]
    av = H["SIM_AV"]
    with np.errstate(all="ignore"):
        ok = np.isfinite(av) & (av >= 0) & (av < 10)
    A[ok, 5] = av[ok]
    is_ia = class_multi == CLASS_INDEX["Ia"]
    x1, c = H["SIM_SALT2x1"], H["SIM_SALT2c"]
    with np.errstate(all="ignore"):
        ok = np.isfinite(x1) & (np.abs(x1) < 6) & is_ia
        A[ok, 6] = x1[ok]
        ok = np.isfinite(c) & (c > -1) & (c < 2) & is_ia
    A[ok, 7] = c[ok]
    return A


# --------------------------------------------------------------------------------------------
# Per-file worker (restartable per row chunk)
# --------------------------------------------------------------------------------------------
def _band_ids(s: np.ndarray) -> np.ndarray:
    s = np.char.upper(np.char.strip(np.asarray(s).astype(str)))
    s = np.char.replace(s, "DES-", "")
    out = np.full(len(s), -1, np.int64)
    for i, b in enumerate("GRIZ"):
        out[s == b] = i
    return out


def zhost_eff_pass(mask) -> np.ndarray:
    """int8: 1 = SNANA zHOST efficiency passed (``SIM_SEARCHEFF_MASK & 4``), 0 = failed, -1 = mask absent."""
    m = np.asarray(mask, np.float64)
    ok = np.isfinite(m)
    return np.where(ok, (np.nan_to_num(m).astype(np.int64) & SEARCHEFF_ZHOST_BIT) > 0, -1).astype(np.int8)


def true_flux_onset(mjd, band, magobs, window: float = 30.0) -> tuple[float, float]:
    """Truth diagnostics from per-epoch ``SIM_MAGOBS`` (>= 90 = no model flux): MJD of the first epoch with model
    flux (``sim_t_model_start``) and how much the model brightens within ``window`` days after its first non-zero
    epoch, median over bands (``sim_onset_rise_mag``; ~0 = flat start = clamp signature, > 0 = rising)."""
    m = np.asarray(magobs, np.float64)
    nz = np.isfinite(m) & (m < 90)
    if not nz.any():
        return np.nan, np.nan
    t = np.asarray(mjd, np.float64)
    b = np.asarray(band)
    rises = []
    for bb in np.unique(b[nz]):
        sel = nz & (b == bb)
        t0, m0 = t[sel][0], m[sel][0]
        nxt = sel & (t > t0) & (t <= t0 + window)
        if nxt.any():
            rises.append(m0 - m[nxt].min())
    return float(t[nz][0]), (float(np.median(rises)) if rises else np.nan)


def fluxcal_zero_point(stream: "FitsTableStream", genversion: str, assume: float | None = None) -> float:
    """``ZP_FLUXCAL`` from the PHOT primary header; else a documented default; else raise."""
    zp = stream.primary.get("ZP_FLUXCAL")
    if zp is not None:
        return float(zp)
    if assume is not None:
        return float(assume)
    for pat, val in KNOWN_ZP_WITHOUT_HEADER.items():
        if fnmatch.fnmatch(genversion, pat):
            return float(val)
    raise ValueError(f"{stream.path}: no ZP_FLUXCAL in the primary header and GENVERSION {genversion!r} is not a known "
                     f"27.5-ZP product ({list(KNOWN_ZP_WITHOUT_HEADER)}); pass assume_zp_fluxcal explicitly")


def read_speclike_accept(product_dir, genversion: str):
    """``<GV>/<GV>.SPECLIKE_ACCEPT.csv`` (SNID, weight, accept, ...) as a DataFrame keyed by stripped SNID, or None."""
    import pandas as pd
    p = Path(product_dir) / f"{genversion}.SPECLIKE_ACCEPT.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"snid", "weight", "accept"} <= set(df.columns):
        raise ValueError(f"{p}: expected columns SNID, weight, accept (got {list(df.columns)})")
    df["snid"] = df["snid"].astype(str).str.strip()
    if df["snid"].duplicated().any():
        raise ValueError(f"{p}: duplicated SNID")
    return df.set_index("snid")[["weight", "accept"]]


def parse_genversion_tags(genversion: str) -> dict:
    """Observing-window variant and DATALIKE realization from a GENVERSION name.

    v1b naming: ``DV1_<SPLIT>_<MODEL>[_Pnnn][_Rr][_Txx]-NNNN``. ``sim_window`` = ``"main"`` (no suffix) or
    ``"P230"/"P270"/"P310"/"P350"`` (385-day previous-season windows); the legacy ``_W2`` suffix -> ``"W2"``.
    ``datalike_realization`` = ``r`` from ``_Rr`` (AGN: ``DV1_DATALIKE_AGN[_Pnnn]_Rr_Txx``), else -1.
    """
    m = re.search(r"_(P\d{3})(_|-|$)", genversion)
    win = m.group(1) if m else ("W2" if re.search(r"_W2(_|-|$)", genversion) else "main")
    m = re.search(r"_R(\d+)(_|-|$)", genversion)
    return {"sim_window": win, "datalike_realization": int(m.group(1)) if m else -1}


def shard_name(genversion: str, file_idx: int, chunk: int, tag: str = "") -> str:
    """Shard file name; ``tag`` (e.g. ``"acc"`` for spec-like accepted-only filtering) keeps differently-filtered
    shards of the same rows apart so a restart never mixes them."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", genversion)
    return f"{safe}__f{file_idx:03d}__c{chunk:05d}{'__' + tag if tag else ''}.npz"


def featurize_full(lc: LCArrays, legacy_tf80: bool, with_grid: bool = True) -> dict:
    """SNN steps, GP grid and 28 tabular features on the full (uncropped) clean light curve."""
    from decam_snia.features.physics_features import GRID_CHANNELS, GRID_PHASES, gp_grid
    from decam_snia.features.tabular_features import tabular_features

    with np.errstate(all="ignore"):
        X, S = snn_steps(lc)
        out = {"snn": X, "snn_len": S, "tab": tabular_features(lc)}
        out["grid"] = (gp_grid(lc.mjd, lc.band, lc.flux, lc.fluxerr) if with_grid
                       else np.full((len(GRID_CHANNELS), len(GRID_PHASES)), np.nan, np.float32))
        if legacy_tf80:
            tok, dt, band, n, s0, t0 = tf_tokens(lc)
            out.update(tok=tok, tok_dt=dt, tok_band=band, tok_len=n, tok_s0_80=s0, tok_t0=t0)
    return out


def process_file(job: dict) -> dict:
    """Ingest one HEAD/PHOT pair in row chunks of ``job['rows_per_shard']``; each chunk -> one shard ``.npz``.

    Restartable: finished chunks are skipped (the PHOT stream is fast-forwarded). Peak memory is bounded by
    one chunk's photometry + features.
    """
    import time

    from decam_snia.features.normalization import lc_scale

    _limit_threads()
    t_start = time.time()
    lm = LabelMap.from_json(job["label_map"])
    out_dir = Path(job["shard_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    gv, fidx, rps = job["genversion"], int(job["file_idx"]), int(job["rows_per_shard"])
    H = read_head_table(job["head"])
    n = int(H["_n"])
    nchunks = max(1, int(math.ceil(n / rps))) if n else 0
    keep = job.get("keep_snids")              # spec-like accepted-only: SNIDs (str) to ingest; None = all
    keep = None if keep is None else set(str(x).strip() for x in keep)
    names = [shard_name(gv, fidx, c, "acc" if keep is not None else "") for c in range(nchunks)]
    c_lo, c_hi = job.get("chunks") or (0, nchunks)
    c_hi = min(c_hi, nchunks)
    mine = list(range(c_lo, c_hi))
    todo = [c for c in mine if not (out_dir / names[c]).exists()]
    stats = {"genversion": gv, "file_idx": fidx, "head": job["head"], "n_head": n, "n_chunks": nchunks,
             "chunks": [c_lo, c_hi], "chunks_done_before": len(mine) - len(todo), "shards": names, "seconds": 0.0,
             "n_written": 0, "head_columns": H["_columns"]}
    if not todo:
        stats["cached"] = True
        return stats
    pmin = H["PTROBS_MIN"].astype(np.int64)
    pmax = H["PTROBS_MAX"].astype(np.int64)
    if n and (np.any(pmax < pmin - 1) or np.any(np.diff(pmin) <= 0)):
        raise ValueError(f"{job['head']}: PTROBS pointers are not strictly increasing / consistent")
    gt = H["SIM_TYPE_INDEX"]
    if not np.isfinite(gt).all():
        raise ValueError(f"{job['head']}: SIM_TYPE_INDEX missing -> truth labels impossible (SNTYPE is NOT a label)")
    exp_gt = job.get("expected_gentype")
    if exp_gt is not None and not (gt == exp_gt).all():
        bad = np.unique(gt[gt != exp_gt])
        raise ValueError(f"{job['head']}: SIM_TYPE_INDEX {bad.tolist()} != model GENTYPE {exp_gt} from README")
    tmpl = H["SIM_TEMPLATE_INDEX"]
    if not np.isfinite(tmpl).any() and np.isfinite(H["SIM_NON1a"]).any():
        tmpl = H["SIM_NON1a"]
    L = resolve_labels(lm, gt, tmpl)
    A = aux_targets(H, L["class_multi"])
    from decam_snia.data.catalog import HOST_PHOT_HEAD_COLUMNS, clean_host_photometry
    import pandas as pd
    host = clean_host_photometry(pd.DataFrame({c: H[c] for c in HOST_PHOT_HEAD_COLUMNS}))
    uid_all = make_uid(gv, fidx, np.arange(n))

    stream = FitsTableStream(job["phot"])
    try:
        zp = fluxcal_zero_point(stream, gv, job.get("assume_zp_fluxcal"))
        zp_scale = 10.0 ** (-0.4 * (zp - FLUXCAL_ZP_TARGET))
        stats["zp_fluxcal"] = zp
        bandcol = "BAND" if stream.has("BAND") else ("FLT" if stream.has("FLT") else None)
        if bandcol is None:
            raise ValueError(f"{job['phot']}: no BAND/FLT column")
        for c in todo:
            a, b = c * rps, min(n, (c + 1) * rps)
            lo = int(pmin[a]) - 1
            hi = int(pmax[a:b].max())               # 0-based exclusive end of the last LC
            if lo > stream.pos:
                stream.skip(lo - stream.pos)
            elif lo < stream.pos:
                raise ValueError("PHOT pointer regression")
            nread = min(hi + 1, stream.nrows) - lo  # +1: include the trailing sentinel row
            P = stream.read(nread)
            mjd_all = stream.column(P, "MJD", np.float64)
            band_all = _band_ids(stream.column(P, bandcol))
            flag_all = stream.column(P, "PHOTFLAG", np.int64)
            # per-epoch true magnitude: read ONLY to derive two per-LC truth diagnostics (never stored per epoch)
            magobs_all = stream.column(P, "SIM_MAGOBS", np.float64) if stream.has("SIM_MAGOBS") else None
            flux_all = stream.column(P, "FLUXCAL", np.float64) * zp_scale
            err_all = stream.column(P, "FLUXCALERR", np.float64) * zp_scale
            rows, offs, dts, fls, ers, bms = [], [0], [], [], [], []
            feats, summ, mjd0, s0s, nsent_bad = [], [], [], [], 0
            truth_diag = []
            n_short = 0
            n_filtered = 0
            bitcount = np.zeros(17, np.int64)   # PHOTFLAG bit usage over sane epochs (ingested LCs)
            n_sane = 0
            for r in range(a, b):
                if keep is not None and H["SNID"][r] not in keep:
                    n_filtered += 1
                    continue
                i0, i1 = int(pmin[r]) - 1 - lo, int(pmax[r]) - lo
                mjd = mjd_all[i0:i1]
                if (mjd == SENTINEL_MJD).any():
                    raise ValueError(f"{job['phot']}: MJD=-777 sentinel inside LC row {r} (pointer bug)")
                if i1 < len(mjd_all) and mjd_all[i1] != SENTINEL_MJD:
                    nsent_bad += 1
                band, flag = band_all[i0:i1], flag_all[i0:i1]
                flux, err = flux_all[i0:i1], err_all[i0:i1]
                with np.errstate(all="ignore"):
                    sane = ((mjd > 0) & (band >= 0) & (err > 0) & np.isfinite(mjd) & np.isfinite(flux)
                            & np.isfinite(err) & (np.abs(flux) < MAX_ABS_FLUXCAL))
                clean = sane & ((flag & PHOTFLAG_REJECT_MASK) == 0)
                if clean.sum() < MIN_CLEAN_EPOCHS:
                    n_short += 1
                    continue
                fs = flag[sane]
                bitcount += ((fs[:, None] >> np.arange(17)) & 1).sum(0)
                n_sane += int(sane.sum())
                o = np.argsort(mjd[sane], kind="mergesort")
                t_s, b_s = mjd[sane][o], band[sane][o]
                f_s, e_s = flux[sane][o].astype(np.float32), err[sane][o].astype(np.float32)
                c_s = clean[sane][o]
                d_s = (flag[sane][o] & PHOTFLAG_DETECT) > 0
                lc = LCArrays(t_s[c_s], b_s[c_s], f_s[c_s], e_s[c_s], d_s[c_s])
                feats.append(featurize_full(lc, job.get("legacy_tf80", False), job.get("with_grid", True)))
                summ.append(lc_window_summary(lc.mjd, lc.band, lc.flux, lc.fluxerr, lc.detect, H["PEAKMJD"][r]))
                truth_diag.append(true_flux_onset(t_s, b_s, magobs_all[i0:i1][sane][o]) if magobs_all is not None
                                  else (np.nan, np.nan))
                s0s.append(lc_scale(lc.flux, lc.fluxerr, "cosmo_quantile"))
                mjd0.append(t_s[0])
                dts.append((t_s - t_s[0]).astype(np.float32))
                fls.append(f_s)
                ers.append(e_s)
                bms.append(pack_bandmask(b_s, c_s, d_s))
                offs.append(offs[-1] + len(t_s))
                rows.append(r)
            rows = np.asarray(rows, np.int64)
            k = len(rows)
            sh = {"uid": uid_all[rows], "row_idx": rows, "file_idx": np.full(k, fidx, np.int16),
                  "n_head_chunk": np.int64(b - a), "n_short": np.int64(n_short), "n_filtered_speclike": np.int64(n_filtered), "n_sentinel_missing": np.int64(nsent_bad),
                  "photflag_bitcount": bitcount, "n_sane_epochs": np.int64(n_sane), "zp_fluxcal_raw": np.float64(zp),
                  "zhost_eff_pass": zhost_eff_pass(H["SIM_SEARCHEFF_MASK"][rows]),
                  "raw_snid": H["SNID"][rows].astype("U24"), "snana_sntype": H["SNTYPE"][rows],
                  "gentype": gt[rows], "template_index": tmpl[rows], "aux": A[rows],
                  "hostz": hostz_block(H["HOSTGAL_SPECZ"][rows], H["HOSTGAL_SPECZ_ERR"][rows], H["MWEBV"][rows]),
                  "tok_offsets": np.asarray(offs, np.int64), "tok_mjd0": np.asarray(mjd0, np.float64),
                  "tok_s0": np.asarray(s0s, np.float32),
                  "tok_dt": np.concatenate(dts) if dts else np.zeros(0, np.float32),
                  "tok_flux": np.concatenate(fls) if fls else np.zeros(0, np.float32),
                  "tok_fluxerr": np.concatenate(ers) if ers else np.zeros(0, np.float32),
                  "tok_bandmask": np.concatenate(bms) if bms else np.zeros(0, np.uint8),
                  "summary": np.asarray(summ, np.float64).reshape(k, len(SUMMARY_NAMES)),
                  "sim_t_model_start": np.asarray([x[0] for x in truth_diag], np.float64),
                  "sim_onset_rise_mag": np.asarray([x[1] for x in truth_diag], np.float64)}
            for key in ("class_multi", "binary_ia", "class3", "template_sntype"):
                sh[key] = L[key][rows]
            for key in ("subtype", "label_source", "class_name"):
                sh[key] = L[key][rows].astype("U32")
            for col in HEAD_NUMERIC:
                if col not in ("SNTYPE", "PTROBS_MIN", "PTROBS_MAX", "SIM_TYPE_INDEX", "SIM_TEMPLATE_INDEX"):
                    sh["head__" + col] = H[col][rows]
            for col in ("FIELD", "SIM_TYPE_NAME", "SIM_MODEL_NAME"):
                sh["head__" + col] = H[col][rows].astype("U32")
            for col in host.columns:
                sh["host__" + col] = host[col].to_numpy()[rows]
            if k:
                for key in feats[0]:
                    v0 = feats[0][key]
                    sh["f__" + key] = (np.stack([f[key] for f in feats]) if np.ndim(v0)
                                       else np.asarray([f[key] for f in feats]))
            part = out_dir / (names[c] + ".part.npz")
            np.savez_compressed(part, **sh)
            os.replace(part, out_dir / names[c])
            stats["n_written"] += k
    finally:
        stream.close()
    stats["seconds"] = time.time() - t_start
    stats["cached"] = False
    return stats


# --------------------------------------------------------------------------------------------
# Folds
# --------------------------------------------------------------------------------------------
Z_BIN_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 100.0)


def stratified_folds(class_multi, z, group=None, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """``StratifiedKFold`` on ``class x z-bin`` (within each ``group``, e.g. ``split_sim``); unresolved rows -> -1.

    Strata with fewer than ``n_splits`` members are pooled per class (then globally) before splitting.
    """
    from sklearn.model_selection import StratifiedKFold

    cm = np.asarray(class_multi, np.int64)
    zz = np.asarray(z, np.float64)
    zb = np.where(np.isfinite(zz), np.digitize(zz, Z_BIN_EDGES[1:-1]), len(Z_BIN_EDGES))
    grp = np.zeros(len(cm), np.int64) if group is None else np.unique(np.asarray(group).astype(str), return_inverse=True)[1]
    folds = np.full(len(cm), -1, np.int8)
    for gval in np.unique(grp):
        idx = np.where((grp == gval) & (cm >= 0))[0]
        if len(idx) < n_splits:
            folds[idx] = np.arange(len(idx)) % n_splits
            continue
        strata = cm[idx] * 100 + zb[idx]
        u, cnt = np.unique(strata, return_counts=True)
        small = np.isin(strata, u[cnt < n_splits])
        strata = np.where(small, cm[idx] * 100 + 99, strata)
        u, cnt = np.unique(strata, return_counts=True)
        strata = np.where(np.isin(strata, u[cnt < n_splits]), -1, strata)
        if (np.unique(strata, return_counts=True)[1] < n_splits).any():
            strata = np.zeros(len(idx), np.int64)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for k, (_, te) in enumerate(skf.split(np.zeros(len(idx)), strata)):
            folds[idx[te]] = k
    return folds


def z_bin(z) -> np.ndarray:
    zz = np.asarray(z, np.float64)
    return np.where(np.isfinite(zz), np.digitize(zz, Z_BIN_EDGES[1:-1]), -1).astype(np.int8)


# --------------------------------------------------------------------------------------------
# Host-z policy (training-time choice; never baked into stored arrays)
# --------------------------------------------------------------------------------------------
HOSTZ_POLICIES = ("as_simulated", "all_available", "missing_at_random")


def hostz_inputs(cat, policy: str = "as_simulated", rate: float = 0.0, seed: int = 0,
                 return_missing: bool = False):
    """``des_matched`` host-z inputs ``[n, 4]`` = (hostgal_specz, hostgal_specz_err, missing, 10·mwebv), the layout
    of ``hostz.npy`` / :func:`hostz_block`, under a chosen missingness policy.

    ``cat`` is the sim catalog (needs ``hostgal_specz``, ``hostgal_specz_err``, ``mwebv`` and, for the non-default
    policies, ``sim_redshift_host`` + ``hostless``).

    * ``as_simulated``  – exactly what SNANA wrote: missing iff ``HOSTGAL_SPECZ <= 0`` (SEARCHEFF_zHOST failures,
      hostless). Note: in the v1 pilot ~42% of Ia are missing, which is z/class-correlated -> a shortcut.
    * ``all_available`` – every object with a host gets a host z: the observed ``HOSTGAL_SPECZ`` when present
      (keeps wrong-host matches, ``SIM_REDSHIFT_FLAG = 4``), else the true host redshift ``SIM_REDSHIFT_HOST``
      with the median observed spec-z error. Only hostless objects (``HOSTGAL_NMATCH == 0``) stay missing.
    * ``missing_at_random`` – ``all_available`` followed by dropping each row independently with probability
      ``rate`` (seeded, independent of class, z and brightness), e.g. ``rate = 0.012`` for real Track A.

    The true host z only *fills* inputs; it is never itself a feature (``sim_*`` is rejected by
    :func:`decam_snia.data.dataset.validate_feature_columns`).
    """
    if policy not in HOSTZ_POLICIES:
        raise ValueError(f"policy must be one of {HOSTZ_POLICIES}")
    z = np.asarray(cat["hostgal_specz"], np.float64).copy()
    ze = np.asarray(cat["hostgal_specz_err"], np.float64).copy()
    mw = np.asarray(cat["mwebv"], np.float64)
    if policy != "as_simulated":
        zt = np.asarray(cat["sim_redshift_host"], np.float64)
        hostless = np.asarray(cat["hostless"], bool)
        obs = np.isfinite(z) & (z > 0)
        fill = ~obs & ~hostless & np.isfinite(zt) & (zt > 0)
        err0 = float(np.nanmedian(ze[obs])) if obs.any() else 1e-4
        z = np.where(fill, zt, z)
        ze = np.where(fill, err0, ze)
        if policy == "missing_at_random":
            if not (0.0 <= rate <= 1.0):
                raise ValueError("rate must be in [0, 1]")
            drop = np.random.default_rng(seed).random(len(z)) < rate
            z = np.where(drop, -9.0, z)
            ze = np.where(drop, -9.0, ze)
    out = hostz_block(z, ze, mw)
    return (out, out[:, 2] > 0) if return_missing else out
