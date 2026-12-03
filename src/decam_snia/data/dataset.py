"""CSR sequence cache, photometry-only PyTorch ``Dataset`` and padding ``collate_fn``.

Anti-leakage (C4): the ``phot_only`` regime reads **only** ``mjd, band_id, fluxcal, fluxcalerr,
clean_flag`` (+ ``is_detect``) from the sequence cache. Catalog metadata such as ``mwebv``,
redshifts or footprint coordinates are never touched; :func:`validate_feature_columns` rejects
them for any downstream feature builder.

Causal early-epoch truncation (C5): :func:`causal_anchor` returns ``mjd_trigger`` when it is
positive, else ``mjd_detect_first`` (if positive), else the first clean MJD. ``truncate_days``
keeps only epochs with ``mjd <= anchor + delta``.
"""

from __future__ import annotations

import os
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

CACHE_FORMAT_VERSION = "1.0"

PHOT_ONLY_COLUMNS: frozenset[str] = frozenset({"mjd", "band_id", "fluxcal", "fluxcalerr", "clean_flag", "is_detect"})

FORBIDDEN_SHORTCUT_COLUMNS: frozenset[str] = frozenset({
    "field", "field_tier", "ra", "dec", "ccdnum", "xpix", "ypix", "zeropt", "zeropt_err", "imgnum",
    "sky_sig", "gain",
})
FORBIDDEN_TARGET_COLUMNS: frozenset[str] = frozenset({
    "sntype", "sntype_int", "spec_subtype", "spec_subtype_group", "label", "label_hd_strict", "label_source",
    "is_spec_ia", "is_peculiar_ia", "is_spec_non_ia", "is_spec_non_ia_strict", "is_ambiguous_spec",
    "is_spec_labeled", "in_des_hd_vincenzi24", "in_des_hd_dovekie", "in_moller2024", "in_main_classification",
    "agn_scan", "search_type", "probcc_beams", "x0", "x1", "c", "mb", "fitprob", "mu", "split", "cv_fold",
})
#: Allowed only in the isolated ``phot_plus_hostz`` ablation, never in ``phot_only``.
METADATA_ABLATION_COLUMNS: frozenset[str] = frozenset({
    "mwebv", "mwebv_err", "hostgal_photoz", "hostgal_photoz_err", "dovekie_host_zphot",
    "hostgal_specz", "hostgal_specz_err", "hostz_missing",
})
REDSHIFT_DIAGNOSTIC_COLUMNS: frozenset[str] = frozenset({
    "redshift_final", "redshift_final_err",
})


class FeatureLeakageError(ValueError):
    pass


# --------------------------------------------------------------------------------------------
# Regimes
# --------------------------------------------------------------------------------------------
#: Canonical regimes. ``lc_only``: pure light-curve features (no host, no MW E(B-V), no redshift).
#: ``phot_all``: ``lc_only`` + photometric DECam host *imaging* (zero spectroscopy).
#: ``des_matched``: ``phot_all`` + host spec-z context + MW E(B-V) (secondary diagnostic only).
REGIMES = ("lc_only", "phot_all", "des_matched")
REGIME_ALIASES = {"phot_only": "lc_only", "phot_plus_hostz": "des_matched"}

#: Exactly the extra context columns ``des_matched`` allows on top of ``phot_all``.
DES_MATCHED_EXTRA_COLUMNS: frozenset[str] = frozenset({"hostgal_specz", "hostgal_specz_err", "hostz_missing", "mwebv"})

#: Round 2: cosmology / extinction-derived features (distance modulus from ``hostgal_specz``, MW
#: E(B-V) corrections, rest-frame time scales). Allowed **only** in ``des_matched``.
DES_MATCHED_DERIVED_PREFIXES = ("abs_mag_", "rest_", "mw_corr_")

#: Host-derived quantities that are NOT pure imaging (SED fits tied to spec-z, redshifts, IDs, astrometry).
FORBIDDEN_HOST_SUBSTRINGS = ("specz", "photoz", "zphot", "redshift", "logmass", "logsfr", "logssfr",
                             "objid", "ellipticity", "sqradius", "confusion", "hostgal_ra", "hostgal_dec",
                             "hostgal2_ra", "hostgal2_dec", "hostgal_flag", "hostgal2_flag")
FORBIDDEN_HOST_PREFIXES = ("hostgal_color", "hostgal2_color", "sim_hostlib", "sim_redshift")
FORBIDDEN_DES_PREFIXES = ("prob_snn", "prob_scone", "prob_snirf", "probcc", "label", "in_des_hd", "mwebv",
                          "redshift_final", "field", "sim_type", "sim_model", "salt", "vpec", "lensdmu")
#: SNANA simulation truth / bookkeeping columns (``decam_snia.data.snana_sim`` catalogs): never features in any
#: regime. Every ``SIM_*`` HEAD column is covered by :data:`FORBIDDEN_SIM_PREFIXES`; ``SNTYPE`` (the survey type in
#: sims) is already a target column.
FORBIDDEN_SIM_TRUTH_COLUMNS: frozenset[str] = frozenset({
    "gentype", "sim_type_index", "template_index", "template_sntype", "non1a_index", "binary_ia", "class_multi",
    "class_name", "class3", "subtype", "label_source", "snana_sntype", "split_sim", "genversion", "model_prefix",
    "uid", "raw_snid", "cid", "libid", "genz", "galztrue", "es_holdout", "es_u", "zhost_eff_pass",
    "speclike_weight", "speclike_accept", "datalike_realization", "zp_fluxcal_raw",
})
FORBIDDEN_SIM_PREFIXES = ("sim_",)
FORBIDDEN_EXACT_EXTRA: frozenset[str] = frozenset({
    "in_moller2024", "in_main_classification", "agn_scan", "search_type", "vpec", "lensdmu", "x0", "x1",
    "x0err", "x1err", "c", "cerr", "mb", "mberr", "fitprob", "fitchi2", "mu", "muerr", "pkmjd", "pkmjderr",
})


def canonical_regime(regime: str) -> str:
    r = REGIME_ALIASES.get(regime, regime)
    if r not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}; expected one of {REGIMES} (aliases {REGIME_ALIASES})")
    return r


def is_host_feature(name: str) -> bool:
    """Any column derived from host-galaxy measurements (forbidden in ``lc_only``)."""
    n = name.lower()
    return "host" in n or n.startswith(("delta_m_host", "is_hostless", "is_nuclear"))


def _always_forbidden(n: str) -> bool:
    return (n in FORBIDDEN_SHORTCUT_COLUMNS or n in FORBIDDEN_TARGET_COLUMNS or n in REDSHIFT_DIAGNOSTIC_COLUMNS
            or n in FORBIDDEN_EXACT_EXTRA or n.startswith(FORBIDDEN_DES_PREFIXES)
            or n in FORBIDDEN_SIM_TRUTH_COLUMNS or n.startswith(FORBIDDEN_SIM_PREFIXES))


def _forbidden_host(n: str) -> bool:
    return any(s in n for s in FORBIDDEN_HOST_SUBSTRINGS) or n.startswith(FORBIDDEN_HOST_PREFIXES)


def validate_feature_columns(columns: Iterable[str], regime: str = "phot_only") -> list[str]:
    """Raise :class:`FeatureLeakageError` if any column is forbidden for ``regime``.

    * every regime: footprint (``ra``, ``dec``, ``field*``, ``ccdnum``, ``xpix``, ``ypix``, ``zeropt``),
      targets / labels / ``sntype``, DES probabilities (``prob_snn*``, ``prob_scone``, ``prob_snirf*``,
      ``probcc*``), ``in_des_hd_*``, ``agn_scan``, SALT fit parameters, ``redshift_final*``, and every SNANA
      simulation truth / bookkeeping column (``sim_*``, ``gentype``, ``template_index``, ``class_multi``,
      ``binary_ia``, ``split_sim``, ``uid``, ... :data:`FORBIDDEN_SIM_TRUTH_COLUMNS`);
    * ``lc_only`` (alias ``phot_only``): additionally every host-derived column and ``mwebv*``;
    * ``phot_all``: host imaging allowed, but spec-z / photo-z / SED fits (``logmass``, ``logsfr``,
      ``logssfr``, ``hostgal_color*``), host IDs/astrometry and ``mwebv*`` are rejected;
    * ``des_matched``: ``phot_all`` + exactly ``hostgal_specz, hostgal_specz_err, hostz_missing, mwebv``
      + the cosmology/extinction-derived ``abs_mag_*``, ``rest_*``, ``mw_corr_*`` features
      (:data:`DES_MATCHED_DERIVED_PREFIXES`, rejected in ``lc_only`` and ``phot_all``).
      The legacy alias ``phot_plus_hostz`` additionally tolerates the null-signal context columns
      ``mwebv_err, hostgal_photoz(_err), dovekie_host_zphot`` for backward compatibility.
    """
    cols = [c for c in columns]
    r = canonical_regime(regime)
    legacy = regime == "phot_plus_hostz"
    bad = []
    for c in cols:
        n = c.lower()
        if n.startswith(DES_MATCHED_DERIVED_PREFIXES):
            if r != "des_matched":
                bad.append(c)
            continue
        if r == "des_matched" and (n in DES_MATCHED_EXTRA_COLUMNS or (legacy and n in METADATA_ABLATION_COLUMNS)):
            continue
        if _always_forbidden(n):
            bad.append(c)
        elif n in METADATA_ABLATION_COLUMNS:
            bad.append(c)
        elif is_host_feature(n):
            if r == "lc_only" or _forbidden_host(n):
                bad.append(c)
    if bad:
        raise FeatureLeakageError(f"forbidden feature columns for regime={regime}: {sorted(set(bad))}")
    return cols


# --------------------------------------------------------------------------------------------
# Sequence cache
# --------------------------------------------------------------------------------------------
def build_sequence_cache(lightcurves: pd.DataFrame, snids: Sequence[int]) -> dict:
    """CSR cache aligned to ``snids`` (typically ``catalog[has_valid_lc].snid`` in catalog order).

    ``lightcurves`` must be the cleaned epoch table sorted by ``(snid order, mjd, band_id)``.
    """
    snids = np.asarray(snids, dtype=np.int64)
    pos = pd.Series(np.arange(len(snids)), index=snids)
    lc = lightcurves[lightcurves["snid"].isin(snids)].copy()
    lc["_k"] = pos.reindex(lc["snid"].to_numpy()).to_numpy()
    lc = lc.sort_values(["_k", "mjd", "band_id"], kind="mergesort")
    counts = np.bincount(lc["_k"].to_numpy(), minlength=len(snids))
    if (counts == 0).any():
        raise ValueError(f"{int((counts == 0).sum())} requested snids have zero clean epochs")
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return {
        "format_version": CACHE_FORMAT_VERSION,
        "snids": torch.from_numpy(snids.copy()),
        "offsets": torch.from_numpy(offsets),
        "mjd": torch.from_numpy(lc["mjd"].to_numpy(np.float64, copy=True)),
        "band_id": torch.from_numpy(lc["band_id"].to_numpy(np.int8, copy=True)),
        "fluxcal": torch.from_numpy(lc["fluxcal"].to_numpy(np.float32, copy=True)),
        "fluxcalerr": torch.from_numpy(lc["fluxcalerr"].to_numpy(np.float32, copy=True)),
        "clean_flag": torch.from_numpy(lc["clean_flag"].to_numpy(np.float32, copy=True)),
        "is_detect": torch.from_numpy(lc["is_detect"].to_numpy(bool, copy=True)),
    }


def save_sequence_cache(cache: dict, path: str | os.PathLike) -> None:
    torch.save(cache, path)


def load_sequence_cache(path: str | os.PathLike) -> dict:
    cache = torch.load(path, map_location="cpu", weights_only=True)
    if cache.get("format_version") != CACHE_FORMAT_VERSION:
        raise ValueError(f"unsupported cache format {cache.get('format_version')!r}")
    return cache


def causal_anchor(catalog: pd.DataFrame) -> np.ndarray:
    """``mjd_trigger`` if > 0 else ``mjd_detect_first`` if > 0 else ``mjd_first_clean``."""
    trig = catalog["mjd_trigger"].to_numpy(np.float64)
    det = catalog["mjd_detect_first"].to_numpy(np.float64)
    first = catalog["mjd_first_clean"].to_numpy(np.float64)
    return np.where(trig > 0, trig, np.where(det > 0, det, first))


# --------------------------------------------------------------------------------------------
# Dataset + collate
# --------------------------------------------------------------------------------------------
class LightCurveSequenceDataset(Dataset):
    """Photometry-only irregular token sequences ``(t, band, flux, fluxerr, clean, detect)``.

    Parameters
    ----------
    cache : dict from :func:`build_sequence_cache` / :func:`load_sequence_cache`.
    catalog : catalog DataFrame (must contain ``snid``; plus ``label_col`` and anchor columns if used).
    snids : subset of snids to expose (default: every cached snid present in ``catalog``).
    label_col : catalog column returned as ``label`` (``None`` -> -1, e.g. for SSL).
    truncate_days : if not ``None``, keep only epochs with ``mjd <= causal_anchor + truncate_days``.
    max_len : optional cap; keeps the first ``max_len`` epochs (causal) after truncation.
    time_reference : ``"anchor"`` (t = mjd - causal anchor) or ``"first"`` (t = mjd - first epoch).
    """

    def __init__(
        self,
        cache: dict,
        catalog: pd.DataFrame,
        snids: Sequence[int] | None = None,
        *,
        label_col: str | None = "label",
        truncate_days: float | None = None,
        max_len: int | None = None,
        time_reference: str = "anchor",
    ) -> None:
        self.cache = cache
        cache_snids = cache["snids"].numpy()
        self._pos = pd.Series(np.arange(len(cache_snids)), index=cache_snids)
        cat = catalog.set_index("snid", drop=False)
        if snids is None:
            snids = [s for s in cache_snids if s in cat.index]
        snids = np.asarray(snids, dtype=np.int64)
        missing = ~np.isin(snids, cache_snids)
        if missing.any():
            raise KeyError(f"{int(missing.sum())} snids not in sequence cache (has_valid_lc == False?)")
        self.snids = snids
        self.labels = (cat.loc[snids, label_col].to_numpy().astype(np.int64) if label_col
                       else np.full(len(snids), -1, np.int64))
        need_anchor = truncate_days is not None or time_reference == "anchor"
        self.anchor = causal_anchor(cat.loc[snids]) if need_anchor else None
        self.truncate_days = truncate_days
        self.max_len = max_len
        if time_reference not in ("anchor", "first"):
            raise ValueError("time_reference must be 'anchor' or 'first'")
        self.time_reference = time_reference

    def __len__(self) -> int:
        return len(self.snids)

    def __getitem__(self, i: int) -> dict:
        k = int(self._pos[self.snids[i]])
        a, b = int(self.cache["offsets"][k]), int(self.cache["offsets"][k + 1])
        mjd = self.cache["mjd"][a:b]
        sl = slice(None)
        if self.truncate_days is not None:
            keep = mjd <= float(self.anchor[i]) + float(self.truncate_days)
            idx = torch.nonzero(keep, as_tuple=False).flatten()
            sl = idx
        mjd = mjd[sl]
        band = self.cache["band_id"][a:b][sl].long()
        flux = self.cache["fluxcal"][a:b][sl]
        ferr = self.cache["fluxcalerr"][a:b][sl]
        clean = self.cache["clean_flag"][a:b][sl]
        det = self.cache["is_detect"][a:b][sl]
        if self.max_len is not None and len(mjd) > self.max_len:
            mjd, band, flux, ferr, clean, det = (x[: self.max_len] for x in (mjd, band, flux, ferr, clean, det))
        if self.time_reference == "anchor":
            ref = float(self.anchor[i])
        else:
            ref = float(mjd[0]) if len(mjd) else 0.0
        t = (mjd - ref).float()
        return {
            "snid": int(self.snids[i]),
            "t": t,
            "band_id": band,
            "fluxcal": flux,
            "fluxcalerr": ferr,
            "clean_flag": clean,
            "is_detect": det,
            "label": int(self.labels[i]),
            "length": int(len(t)),
        }


def collate_sequences(batch: list[dict], pad_value: float = 0.0) -> dict:
    """Pad a list of variable-length items -> dense ``[B, L]`` tensors + boolean ``mask``."""
    B = len(batch)
    L = max(1, max(item["length"] for item in batch))
    out = {
        "t": torch.full((B, L), pad_value, dtype=torch.float32),
        "band_id": torch.zeros((B, L), dtype=torch.long),
        "fluxcal": torch.full((B, L), pad_value, dtype=torch.float32),
        "fluxcalerr": torch.ones((B, L), dtype=torch.float32),
        "clean_flag": torch.zeros((B, L), dtype=torch.float32),
        "is_detect": torch.zeros((B, L), dtype=torch.bool),
        "mask": torch.zeros((B, L), dtype=torch.bool),
    }
    for j, item in enumerate(batch):
        n = item["length"]
        for key in ("t", "band_id", "fluxcal", "fluxcalerr", "clean_flag", "is_detect"):
            out[key][j, :n] = item[key]
        out["mask"][j, :n] = True
    out["lengths"] = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    out["label"] = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    out["snid"] = torch.tensor([item["snid"] for item in batch], dtype=torch.long)
    return out
