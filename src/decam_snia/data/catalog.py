"""Metadata parsers, empirical ``SNTYPE`` audit, ``0 / 1 / 2`` taxonomy and catalog assembly.

Label contract (orchestrator confirmation C1, supersedes ``ARCHITECTURE.md`` §2.3 where they differ):

=========================================  =====  ==========  ==============  =================
Condition                                  label  is_spec_ia  is_spec_non_ia  is_ambiguous_spec
=========================================  =====  ==========  ==============  =================
``SNTYPE in {1, 4}`` (4 -> is_peculiar_ia)  2      True        False           False
``SNTYPE in {5, 101}`` (SNI, SNIa?)         1/0*   False       False           True
``SNTYPE in 20..89`` (strict non-Ia)        0      False       True (strict)   False
``SNTYPE in 120..189`` (``?`` non-Ia)       0      False       True            False
``SNTYPE == 0`` (untyped)                   1/0*   False       False           False
=========================================  =====  ==========  ==============  =================

``*`` = ``1`` if ``PROB_SNNTRAINV19_z_TRAINDES_V19 >= 0.5`` else ``0`` (NaN -> ``0``).
``label_hd_strict`` additionally requires ``in_des_hd_vincenzi24 | in_des_hd_dovekie`` for ``1``.
Any other non-zero ``SNTYPE`` raises :class:`UnreconciledSNTypeError` unless explicitly allowed.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROB_THRESHOLD = 0.5
DEEP_FIELDS = frozenset({"C3", "X3"})

# Known names (README + SNANA conventions). Codes 100+base are the uncertain ("?") variants.
SNTYPE_NAMES: dict[int, str] = {
    0: "NO_TYPE",
    1: "SNIa",
    4: "SNIa-pec",
    5: "SNI",
    101: "SNIa?",
    20: "SNII-P",
    21: "SNII-L",
    22: "SNIIn",
    23: "SNIIb",
    29: "SNII",
    32: "SNIb",
    33: "SNIc",
    39: "SNIbc",
    41: "SLSN-I",
    66: "SLSN-II",
    80: "AGN",
    81: "TDE",
    82: "M-Star",
    122: "SNIIn?",
    129: "SNII?",
    139: "SNIbc?",
    141: "SLSN-I?",
    180: "AGN?",
}

SPEC_IA_CODES = frozenset({1, 4})
AMBIGUOUS_CODES = frozenset({5, 101})


class UnreconciledSNTypeError(ValueError):
    """Raised when HEAD contains SNTYPE codes outside the explicit taxonomy."""


def sntype_name(code: int) -> str:
    code = int(code)
    if code in SNTYPE_NAMES:
        return SNTYPE_NAMES[code]
    if 120 <= code <= 189 and (code - 100) in SNTYPE_NAMES:
        return SNTYPE_NAMES[code - 100] + "?"
    return f"SNTYPE_{code}"


def sntype_category(code: int) -> str | None:
    """Return one of ``untyped, spec_ia, ambiguous, non_ia_strict, non_ia_uncertain`` or ``None``."""
    code = int(code)
    if code == 0:
        return "untyped"
    if code in SPEC_IA_CODES:
        return "spec_ia"
    if code in AMBIGUOUS_CODES:
        return "ambiguous"
    if 20 <= code <= 89:
        return "non_ia_strict"
    if 120 <= code <= 189:
        return "non_ia_uncertain"
    return None


def spec_subtype_group(code: int) -> str:
    code = int(code)
    if code == 0:
        return "Untyped"
    if code == 1:
        return "SNIa"
    if code == 4:
        return "SNIa-pec"
    if code == 5:
        return "SNI_ambig"
    if code == 101:
        return "SNIa_uncertain"
    base = code - 100 if code >= 100 else code
    if 20 <= base <= 29:
        return "CC_II"
    if 30 <= base <= 39:
        return "CC_Ibc"
    if 40 <= base <= 49 or 60 <= base <= 69:
        return "SLSN"
    if base == 80:
        return "AGN"
    if base == 81:
        return "TDE"
    if base == 82:
        return "M-Star"
    return "Other"


# --------------------------------------------------------------------------------------------
# README SNTYPE table + empirical audit
# --------------------------------------------------------------------------------------------
def parse_readme_sntype_table(path: str | os.PathLike) -> tuple[dict[int, dict], int | None]:
    """Parse the ``SNTYPE:`` block of ``DES-SN5YR_DES.README`` -> ({code: {name, count}}, NEVT_ALL)."""
    text = Path(path).read_text()
    nevt = re.search(r"NEVT_ALL\s*=\s*(\d+)", text)
    table: dict[int, dict] = {}
    in_block = False
    for line in text.splitlines():
        if re.match(r"\s*SNTYPE:\s*#", line):
            in_block = True
            continue
        if in_block:
            m = re.match(r"\s*(\d+):\s+(\S+)\s+(\d+)", line)
            if m:
                table[int(m.group(1))] = {"name": m.group(2), "count": int(m.group(3))}
            elif line.strip() and not line.strip().startswith("#"):
                break
    return table, int(nevt.group(1)) if nevt else None


def audit_sntypes(
    sntype: np.ndarray,
    snid: np.ndarray,
    readme_path: str | os.PathLike | None = None,
    *,
    strict: bool = True,
) -> dict:
    """Complete empirical SNTYPE census reconciled against the README table.

    Raises :class:`UnreconciledSNTypeError` for unmapped non-zero codes when ``strict``.
    """
    sntype = np.asarray(sntype).astype(np.int64)
    snid = np.asarray(snid)
    codes, counts = np.unique(sntype, return_counts=True)
    readme, nevt_all = ({}, None)
    if readme_path is not None and Path(readme_path).exists():
        readme, nevt_all = parse_readme_sntype_table(readme_path)
    census: dict[str, dict] = {}
    unmapped: dict[str, dict] = {}
    for code, cnt in zip(codes.tolist(), counts.tolist()):
        cat = sntype_category(code)
        entry = {
            "name": sntype_name(code),
            "count": int(cnt),
            "category": cat or "UNMAPPED",
            "assigned_label": _assigned_label_desc(cat),
            "readme_count": readme.get(code, {}).get("count"),
        }
        entry["readme_diff"] = None if entry["readme_count"] is None else int(cnt) - entry["readme_count"]
        census[str(code)] = entry
        if cat is None:
            unmapped[str(code)] = {"count": int(cnt), "sample_snids": snid[sntype == code][:10].tolist()}
    for code, r in readme.items():
        if str(code) not in census:
            census[str(code)] = {"name": r["name"], "count": 0, "category": sntype_category(code) or "UNMAPPED",
                                 "assigned_label": _assigned_label_desc(sntype_category(code)),
                                 "readme_count": r["count"], "readme_diff": -r["count"]}
    readme_sum = int(sum(r["count"] for r in readme.values())) if readme else None
    discrepancies = {k: {"name": v["name"], "empirical": v["count"], "readme": v["readme_count"]}
                     for k, v in census.items() if v["readme_count"] != v["count"]}
    out = {
        "total_rows": int(len(sntype)),
        "nevt_all_readme": nevt_all,
        "readme_table_sum": readme_sum,
        "readme_sum_diff": None if readme_sum is None else int(len(sntype)) - readme_sum,
        "census": dict(sorted(census.items(), key=lambda kv: int(kv[0]))),
        "discrepancies_vs_readme": discrepancies,
        "unmapped_sntypes": unmapped,
    }
    if unmapped:
        table = "\n".join(f"  SNTYPE={k:>4}  n={v['count']:>5}  e.g. SNIDs {v['sample_snids']}" for k, v in unmapped.items())
        msg = f"Unreconciled SNTYPE codes found in HEAD (not in explicit taxonomy):\n{table}"
        if strict:
            raise UnreconciledSNTypeError(
                msg + "\nVerify against DES-SN5YR conventions and extend catalog.sntype_category, or rerun "
                "with --allow-unknown-sntype-as-ambiguous."
            )
        print("WARNING:", msg)
    return out


def _assigned_label_desc(cat: str | None) -> str:
    return {
        "spec_ia": "2",
        "ambiguous": "1 if prob_snn_main>=0.5 else 0 (is_ambiguous_spec)",
        "non_ia_strict": "0",
        "non_ia_uncertain": "0",
        "untyped": "1 if prob_snn_main>=0.5 else 0",
        None: "1 if prob_snn_main>=0.5 else 0 (unmapped -> is_ambiguous_spec)",
    }[cat]


# --------------------------------------------------------------------------------------------
# Taxonomy
# --------------------------------------------------------------------------------------------
def assign_labels(
    sntype: np.ndarray,
    prob_snn_main: np.ndarray,
    in_hd: np.ndarray | None = None,
    *,
    threshold: float = PROB_THRESHOLD,
    allow_unknown_as_ambiguous: bool = False,
) -> pd.DataFrame:
    """Vectorized C1 mapping -> DataFrame of label/provenance columns (same row order)."""
    sntype = np.asarray(sntype).astype(np.int64)
    prob = np.asarray(prob_snn_main, dtype=np.float64)
    in_hd = np.zeros(len(sntype), bool) if in_hd is None else np.asarray(in_hd, bool)
    cats = np.array([sntype_category(c) for c in sntype], dtype=object)
    unknown = np.array([c is None for c in cats])
    if unknown.any() and not allow_unknown_as_ambiguous:
        bad = sorted(set(sntype[unknown].tolist()))
        raise UnreconciledSNTypeError(f"unmapped SNTYPE codes {bad}")
    is_spec_ia = cats == "spec_ia"
    is_peculiar = sntype == 4
    strict = cats == "non_ia_strict"
    uncertain = cats == "non_ia_uncertain"
    is_spec_non_ia = strict | uncertain
    is_ambig = (cats == "ambiguous") | unknown
    phot_pos = np.nan_to_num(prob, nan=-1.0) >= threshold
    photo_like = (cats == "untyped") | is_ambig
    label = np.zeros(len(sntype), np.int8)
    label[is_spec_ia] = 2
    label[photo_like & phot_pos] = 1
    label_hd = np.where(label == 2, 2, np.where((label == 1) & in_hd, 1, 0)).astype(np.int8)
    if (is_spec_ia & is_spec_non_ia).any() or (is_spec_ia & is_ambig).any() or (is_spec_non_ia & is_ambig).any():
        raise AssertionError("taxonomy flags are not mutually exclusive")
    source = np.where(is_spec_ia, "spec_ia", np.where(is_spec_non_ia, "spec_non_ia",
                      np.where(is_ambig, "ambiguous_spec+prob_snn", np.where(np.isnan(prob), "untyped_no_prob",
                               "untyped+prob_snn"))))
    return pd.DataFrame(
        {
            "label": label,
            "label_hd_strict": label_hd,
            "is_spec_ia": is_spec_ia,
            "is_peculiar_ia": is_peculiar,
            "is_spec_non_ia": is_spec_non_ia,
            "is_spec_non_ia_strict": strict,
            "is_ambiguous_spec": is_ambig,
            "is_spec_labeled": is_spec_ia | is_spec_non_ia,
            "label_source": source,
        }
    )


# --------------------------------------------------------------------------------------------
# Metadata parsers
# --------------------------------------------------------------------------------------------
def read_main_classification(path: str | os.PathLike) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"SNID": "snid", "PROB_SNNTRAINV19_z_TRAINDES_V19": "prob_snn_main"})
    df["snid"] = df["snid"].astype(np.int64)
    _assert_unique(df, "snid", path)
    return df[["snid", "prob_snn_main"]]


def read_tag_classification(path: str | os.PathLike) -> pd.DataFrame:
    """Tag-1.3 5-classifier CSV. NB the upstream README swaps DESCC/J17 text; columns are authoritative."""
    df = pd.read_csv(path)
    df["snid"] = df["CIDint"].astype(np.int64)
    df = df.rename(columns={
        "PROB_SNNV19": "prob_snn_v19", "PROB_SNNJ17": "prob_snn_j17", "PROB_SNNDESCC": "prob_snn_descc",
        "PROB_SCONE": "prob_scone", "PROB_SNIRFV19": "prob_snirf_v19",
    })
    _assert_unique(df, "snid", path)
    return df[["snid", "prob_snn_v19", "prob_snn_j17", "prob_snn_descc", "prob_scone", "prob_snirf_v19"]]


def read_moller2024(path: str | os.PathLike) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df["snid"] = df["CID"].astype(np.int64)
    df = df.rename(columns={"PROB_SNN_noz_singlemodel": "prob_snn_noz_single",
                            "PROB_SNN_noz_ensemble": "prob_snn_noz_ens"})
    _assert_unique(df, "snid", path)
    return df[["snid", "prob_snn_noz_single", "prob_snn_noz_ens"]]


def read_hd_metadata(path: str | os.PathLike) -> pd.DataFrame:
    """Vincenzi+24 ``DES-SN5YR_HD+MetaData.csv`` filtered to DES (``IDSURVEY == 10``)."""
    df = pd.read_csv(path)
    df = df[df["IDSURVEY"] == 10].copy()
    df["snid"] = df["CIDint"].astype(np.int64)
    _assert_unique(df, "snid", path)
    return df


def read_snana_varnames_table(path: str | os.PathLike) -> pd.DataFrame:
    """Whitespace-delimited SNANA table with a ``VARNAMES:`` header and ``SN:`` row prefixes."""
    names: list[str] | None = None
    rows: list[list[str]] = []
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("VARNAMES:"):
                names = s[len("VARNAMES:"):].split()
            elif s.startswith("SN:"):
                if names is None:
                    raise ValueError(f"{path}:{lineno}: SN: row before VARNAMES:")
                tok = s[len("SN:"):].split()
                if len(tok) != len(names):
                    raise ValueError(f"{path}:{lineno}: {len(tok)} values for {len(names)} VARNAMES")
                rows.append(tok)
    if names is None:
        raise ValueError(f"{path}: no VARNAMES: line")
    df = pd.DataFrame(rows, columns=names)
    for c in df.columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().all():
            df[c] = conv
    return df


def read_dovekie_metadata(path: str | os.PathLike) -> pd.DataFrame:
    df = read_snana_varnames_table(path)
    df = df[df["IDSURVEY"].astype(int) == 10].copy()
    df["snid"] = pd.to_numeric(df["CID"]).astype(np.int64)
    _assert_unique(df, "snid", path)
    return df


def _assert_unique(df: pd.DataFrame, col: str, path) -> None:
    if df[col].duplicated().any():
        raise ValueError(f"{path}: duplicate {col} values, e.g. {df.loc[df[col].duplicated(), col].head().tolist()}")


# --------------------------------------------------------------------------------------------
# Per-object light-curve summaries
# --------------------------------------------------------------------------------------------
def summarize_lightcurves(epochs: pd.DataFrame, n_objects: int) -> pd.DataFrame:
    """Per-HEAD-row summary stats from the full (raw in-slice) epoch table (``head_row`` indexed)."""
    hr = epochs["head_row"].to_numpy()
    clean = epochs["is_clean"].to_numpy()
    out = pd.DataFrame(index=pd.RangeIndex(n_objects, name="head_row"))
    out["nobs_slice"] = np.bincount(hr, minlength=n_objects).astype(np.int32)
    out["nobs_clean"] = np.bincount(hr[clean], minlength=n_objects).astype(np.int32)
    out["nobs_rejected_photflag"] = np.bincount(hr[epochs["reject_photflag"].to_numpy()], minlength=n_objects).astype(np.int32)
    out["nobs_rejected_sanity"] = np.bincount(hr[epochs["reject_sanity"].to_numpy()], minlength=n_objects).astype(np.int32)
    ce = epochs.loc[clean]
    chr_ = ce["head_row"].to_numpy()
    out["nobs_detect"] = np.bincount(chr_[ce["is_detect"].to_numpy()], minlength=n_objects).astype(np.int32)
    for b, bid in (("g", 0), ("r", 1), ("i", 2), ("z", 3)):
        out[f"nobs_clean_{b}"] = np.bincount(chr_[ce["band_id"].to_numpy() == bid], minlength=n_objects).astype(np.int32)
    g = ce.groupby("head_row", sort=True)
    out["mjd_first_clean"] = g["mjd"].min()
    out["mjd_last_clean"] = g["mjd"].max()
    out["duration_clean"] = out["mjd_last_clean"] - out["mjd_first_clean"]
    snr = ce["fluxcal"].to_numpy() / ce["fluxcalerr"].to_numpy()
    ce2 = ce.assign(_snr=snr)
    idx_peak = ce2.groupby("head_row")["fluxcal"].idxmax()
    pk = ce2.loc[idx_peak.to_numpy()]
    out.loc[pk["head_row"].to_numpy(), "peak_mjd_flux"] = pk["mjd"].to_numpy()
    out.loc[pk["head_row"].to_numpy(), "peak_fluxcal"] = pk["fluxcal"].to_numpy()
    out.loc[pk["head_row"].to_numpy(), "peak_band"] = pk["band"].to_numpy()
    out["max_snr"] = ce2.groupby("head_row")["_snr"].max()
    out["n_snr_gt5"] = np.bincount(chr_[snr > 5], minlength=n_objects).astype(np.int32)
    detected = ce.loc[ce["is_detect"]]
    gd = detected.groupby("head_row")["mjd"]
    out["mjd_detect_first_clean"] = gd.min()
    out["has_valid_lc"] = out["nobs_clean"] > 0
    if "field" in epochs:
        cnt = epochs.groupby(["head_row", "field"], sort=True).size().rename("n").reset_index()
        cnt = cnt.sort_values(["head_row", "n", "field"], ascending=[True, False, True], kind="mergesort")
        dom = cnt.drop_duplicates("head_row").set_index("head_row")["field"]
        out["field"] = dom
        out["n_fields"] = cnt.groupby("head_row").size().reindex(out.index, fill_value=0).astype(np.int32)
    return out


# --------------------------------------------------------------------------------------------
# Catalog assembly
# --------------------------------------------------------------------------------------------
def _pos_or_nan(x, minimum: float = 0.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x > minimum, x, np.nan)


#: Lower bound for a plausible DES-era MJD (PEAKMJD uses 0.01 as a "no peak" placeholder).
MIN_VALID_MJD = 50000.0

CATALOG_HEAD_COLUMNS = (
    "SNID", "SNTYPE", "NOBS", "PTROBS_MIN", "PTROBS_MAX", "RA", "DEC", "MWEBV", "MWEBV_ERR",
    "REDSHIFT_FINAL", "REDSHIFT_FINAL_ERR", "HOSTGAL_PHOTOZ", "HOSTGAL_PHOTOZ_ERR", "HOSTGAL_SPECZ",
    "HOSTGAL_SPECZ_ERR", "PEAKMJD", "MJD_TRIGGER", "MJD_DETECT_FIRST", "MJD_DETECT_LAST", "PRIVATE(AGN_SCAN)",
)


def build_catalog(
    head: pd.DataFrame,
    lc_summary: pd.DataFrame,
    *,
    main_clf: pd.DataFrame,
    tag_clf: pd.DataFrame | None = None,
    moller: pd.DataFrame | None = None,
    hd_vincenzi: pd.DataFrame | None = None,
    hd_dovekie: pd.DataFrame | None = None,
    threshold: float = PROB_THRESHOLD,
    allow_unknown_as_ambiguous: bool = False,
) -> pd.DataFrame:
    """Assemble the one-row-per-SNID catalog (row order = HEAD order)."""
    n = len(head)
    cat = pd.DataFrame({"snid": head["SNID"].astype(np.int64).to_numpy()})
    st = head["SNTYPE"].astype(np.int32).to_numpy()
    cat["sntype"] = st
    cat["sntype_int"] = st  # explicit alias preserved for ambiguous-code audits
    cat["spec_subtype"] = [sntype_name(c) for c in st]
    cat["spec_subtype_group"] = [spec_subtype_group(c) for c in st]

    def merge_left(df: pd.DataFrame | None, cols: list[str]) -> pd.DataFrame:
        if df is None:
            return pd.DataFrame({c: np.full(n, np.nan) for c in cols})
        m = cat[["snid"]].merge(df[["snid"] + cols], on="snid", how="left", validate="one_to_one")
        return m[cols]

    probs = merge_left(main_clf, ["prob_snn_main"])
    cat["prob_snn_main"] = probs["prob_snn_main"].astype(np.float32).to_numpy()
    cat["in_main_classification"] = cat["snid"].isin(main_clf["snid"]).to_numpy()
    in_v24 = cat["snid"].isin(hd_vincenzi["snid"]) if hd_vincenzi is not None else pd.Series(False, index=cat.index)
    in_dov = cat["snid"].isin(hd_dovekie["snid"]) if hd_dovekie is not None else pd.Series(False, index=cat.index)
    labels = assign_labels(st, cat["prob_snn_main"].to_numpy(), (in_v24 | in_dov).to_numpy(), threshold=threshold,
                           allow_unknown_as_ambiguous=allow_unknown_as_ambiguous)
    for c in labels.columns:
        cat[c] = labels[c].to_numpy()

    # --- light-curve summary + field ---------------------------------------------------------
    lc = lc_summary.reset_index(drop=True)
    cat["field"] = lc["field"].fillna("UNKNOWN").astype(str).to_numpy() if "field" in lc else "UNKNOWN"
    cat["field_tier"] = np.where(cat["field"].isin(DEEP_FIELDS), "deep", "shallow")
    cat["n_fields"] = lc["n_fields"].fillna(0).astype(np.int32).to_numpy() if "n_fields" in lc else 1
    cat["nobs_raw"] = head["NOBS"].astype(np.int32).to_numpy()
    for c in lc.columns:
        if c in ("field", "n_fields"):
            continue
        cat[c] = lc[c].to_numpy()
    cat["has_valid_lc"] = cat["has_valid_lc"].astype(bool)

    # --- time anchors (C5) --------------------------------------------------------------------
    peak_raw = head["PEAKMJD"].astype(np.float64).to_numpy()
    cat["peakmjd"] = peak_raw  # raw HEAD value (0.01 placeholder where undefined)
    cat["peak_mjd"] = np.where(peak_raw > MIN_VALID_MJD, peak_raw, np.nan)
    cat["mjd_trigger"] = head["MJD_TRIGGER"].astype(np.float64).to_numpy()  # raw (<= 0 means undefined)
    cat["mjd_detect_first"] = head["MJD_DETECT_FIRST"].astype(np.float64).to_numpy()
    cat["mjd_detect_last"] = head["MJD_DETECT_LAST"].astype(np.float64).to_numpy()
    trig, det, first_clean = cat["mjd_trigger"].to_numpy(), cat["mjd_detect_first"].to_numpy(), cat["mjd_first_clean"].to_numpy()
    anchor = np.where(trig > 0, trig, np.where(det > 0, det, first_clean))
    cat["mjd_anchor_causal"] = anchor
    cat["mjd_anchor_source"] = np.where(trig > 0, "mjd_trigger", np.where(det > 0, "mjd_detect_first",
                                        np.where(np.isfinite(first_clean), "mjd_first_clean", "none")))

    # --- isolated metadata (C4: never read by phot_only feature builders) ----------------------
    cat["ra"] = head["RA"].astype(np.float64).to_numpy()
    cat["dec"] = head["DEC"].astype(np.float64).to_numpy()
    cat["mwebv"] = head["MWEBV"].astype(np.float32).to_numpy()
    cat["mwebv_err"] = head["MWEBV_ERR"].astype(np.float32).to_numpy()
    cat["hostgal_photoz"] = _pos_or_nan(head["HOSTGAL_PHOTOZ"]).astype(np.float32)
    cat["hostgal_photoz_err"] = _pos_or_nan(head["HOSTGAL_PHOTOZ_ERR"]).astype(np.float32)
    cat["hostgal_specz"] = _pos_or_nan(head["HOSTGAL_SPECZ"]).astype(np.float32)
    cat["hostgal_specz_err"] = _pos_or_nan(head["HOSTGAL_SPECZ_ERR"]).astype(np.float32)
    cat["redshift_final"] = _pos_or_nan(head["REDSHIFT_FINAL"]).astype(np.float32)
    cat["redshift_final_err"] = _pos_or_nan(head["REDSHIFT_FINAL_ERR"]).astype(np.float32)
    if "PRIVATE(AGN_SCAN)" in head:
        cat["agn_scan"] = head["PRIVATE(AGN_SCAN)"].astype(np.float32).to_numpy()
    if hd_dovekie is not None and "HOST_ZPHOT" in hd_dovekie:
        dz = merge_left(hd_dovekie.assign(dovekie_host_zphot=hd_dovekie["HOST_ZPHOT"]), ["dovekie_host_zphot"])
        cat["dovekie_host_zphot"] = _pos_or_nan(dz["dovekie_host_zphot"]).astype(np.float32)

    # --- benchmark probabilities ----------------------------------------------------------------
    for col in ["prob_snn_v19", "prob_snn_j17", "prob_snn_descc", "prob_scone", "prob_snirf_v19"]:
        cat[col] = merge_left(tag_clf, [col])[col].astype(np.float32).to_numpy()
    for col in ["prob_snn_noz_single", "prob_snn_noz_ens"]:
        cat[col] = merge_left(moller, [col])[col].astype(np.float32).to_numpy()
    cat["in_des_hd_vincenzi24"] = in_v24.to_numpy()
    cat["in_des_hd_dovekie"] = in_dov.to_numpy()
    cat["in_moller2024"] = cat["snid"].isin(moller["snid"]).to_numpy() if moller is not None else False

    if cat["snid"].duplicated().any():
        raise AssertionError("duplicate snid in catalog")
    return cat


# --------------------------------------------------------------------------------------------
# Photometric host-galaxy imaging (``phot_all`` regime; zero spectroscopy)
# --------------------------------------------------------------------------------------------
#: HEAD columns that are pure DECam *imaging* measurements of the matched host(s). SED fits
#: (LOGMASS / LOGSFR / LOGsSFR / COLOR) and every redshift are deliberately excluded: in DES-SN5YR
#: they are tied to the host spectroscopic redshift. ELLIPTICITY / SQRADIUS / CONFUSION / PHOTOZ are
#: 100% sentinel in the released HEAD and are not extracted.
HOST_PHOT_BANDS = ("g", "r", "i", "z")
HOST_PHOT_HEAD_COLUMNS: tuple[str, ...] = (
    ("HOSTGAL_NMATCH", "HOSTGAL_NMATCH2", "HOSTGAL_SNSEP", "HOSTGAL_DDLR")
    + tuple(f"HOSTGAL_MAG_{b}" for b in HOST_PHOT_BANDS)
    + tuple(f"HOSTGAL_MAGERR_{b}" for b in HOST_PHOT_BANDS)
    + tuple(f"HOSTGAL_SB_FLUXCAL_{b}" for b in HOST_PHOT_BANDS)
    + ("HOSTGAL2_SNSEP", "HOSTGAL2_DDLR")
    + tuple(f"HOSTGAL2_MAG_{b}" for b in HOST_PHOT_BANDS)
    + tuple(f"HOSTGAL2_MAGERR_{b}" for b in HOST_PHOT_BANDS)
)
HOST_PHOT_FLAG_COLUMNS = ("hostgal_missing", "hostgal_ddlr_missing", "hostgal_mag_missing", "hostgal2_present")
#: Output catalog column names (lower-case HEAD name) + explicit missing flags.
HOST_PHOT_CATALOG_COLUMNS: tuple[str, ...] = tuple(c.lower() for c in HOST_PHOT_HEAD_COLUMNS) + HOST_PHOT_FLAG_COLUMNS


def _clean_range(x, lo: float, hi: float, lo_inclusive_bad: bool = True) -> np.ndarray:
    x = np.asarray(x, np.float64).copy()
    bad = ~np.isfinite(x) | (x >= hi) | ((x <= lo) if lo_inclusive_bad else (x < lo))
    x[bad] = np.nan
    return x


def clean_host_photometry(head: pd.DataFrame) -> pd.DataFrame:
    """Sentinel-cleaned photometric host columns (``NaN`` for -9 / -10 / -999 / 99 / 999 sentinels).

    Rules: magnitudes ``<= 0`` or ``>= 50``; magerrs ``< 0`` or ``>= 50``; ``ddlr`` / ``snsep``
    ``< 0`` or ``>= 90``; ``sb_fluxcal`` ``<= -90`` or ``>= 1e8``. Columns absent from ``head`` are
    returned as all-``NaN`` (e.g. minimal synthetic fixtures). Row order follows ``head``.
    """
    n = len(head)
    out = pd.DataFrame(index=range(n))
    for c in HOST_PHOT_HEAD_COLUMNS:
        x = head[c].to_numpy(np.float64) if c in head else np.full(n, np.nan)
        lc = c.lower()
        if "_magerr_" in lc:
            x = _clean_range(x, 0.0, 50.0, lo_inclusive_bad=False)
        elif "_mag_" in lc:
            x = _clean_range(x, 0.0, 50.0)
        elif lc.endswith(("_ddlr", "_snsep")):
            x = _clean_range(x, 0.0, 90.0, lo_inclusive_bad=False)
        elif "_sb_fluxcal_" in lc:
            x = _clean_range(x, -90.0, 1e8)
        elif "nmatch" in lc:
            x = np.where(np.isfinite(x) & (x >= 0), x, np.nan)
        out[lc] = x.astype(np.float32)
    mags = out[[f"hostgal_mag_{b}" for b in HOST_PHOT_BANDS]].to_numpy()
    out["hostgal_mag_missing"] = ~np.isfinite(mags).any(1)
    out["hostgal_ddlr_missing"] = ~np.isfinite(out["hostgal_ddlr"].to_numpy())
    nm = out["hostgal_nmatch"].to_numpy()
    out["hostgal_missing"] = (np.nan_to_num(nm, nan=0.0) <= 0) | (out["hostgal_ddlr_missing"] & out["hostgal_mag_missing"])
    out["hostgal2_present"] = np.isfinite(out["hostgal2_ddlr"].to_numpy()) | np.isfinite(
        out[[f"hostgal2_mag_{b}" for b in HOST_PHOT_BANDS]].to_numpy()).any(1)
    return out


def read_host_photometry(head_path: str | os.PathLike) -> pd.DataFrame:
    """Read ``SNID`` + every available :data:`HOST_PHOT_HEAD_COLUMNS` from an SNANA HEAD file."""
    from astropy.io import fits

    from decam_snia.data.parser import read_head

    with fits.open(head_path, memmap=False) as hdul:
        names = set(hdul[1].data.columns.names)
    cols = ["SNID"] + [c for c in HOST_PHOT_HEAD_COLUMNS if c in names]
    head = read_head(head_path, cols)
    out = clean_host_photometry(head)
    out.insert(0, "snid", head["SNID"].astype(np.int64).to_numpy())
    return out


def attach_host_photometry(cat: pd.DataFrame, host: pd.DataFrame, key: str = "snid") -> pd.DataFrame:
    """Left-merge host photometry onto ``cat`` by ``key`` preserving row order and every other column."""
    cols = [c for c in HOST_PHOT_CATALOG_COLUMNS if c in host]
    base = cat.drop(columns=[c for c in cols if c in cat])
    m = base[[key]].merge(host[[key] + cols], on=key, how="left", validate="one_to_one")
    for c in cols:
        base[c] = m[c].to_numpy()
    for c in HOST_PHOT_FLAG_COLUMNS:
        if c in base:
            v = base[c]
            base[c] = v.fillna(c != "hostgal2_present").astype(bool) if v.dtype == object else v.astype(bool)
    return base
