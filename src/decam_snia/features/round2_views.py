"""Round 2 feature views for Track A, the SNANA simulations and unlabeled Track B objects.

Blocks (each validated against its regime with :func:`validate_feature_columns`):

* ``LEG``   – legacy 28-d tabular features
* ``PHYS``  – ``physics-r2.0`` (Round 1 GP / Bazin / spike + 18 flux-normalized baseline features)
* ``TPL``   – 16 empirical sim-template-bank fit features (:mod:`~decam_snia.features.template_features`)
* ``HOST``  – photometric host imaging (``phot_all`` and ``des_matched``)
* ``DESM``  – ``hostgal_specz, hostgal_specz_err, hostz_missing, mwebv`` (``des_matched`` only)
* ``COSMO`` – :func:`cosmo_features` ``abs_mag_*``, ``rest_*``, ``mw_corr_*`` (``des_matched`` only)

Simulations carry ``sim_redshift_cmb`` and ``mwebv``; in ``des_matched`` the sim redshift plays the
role of ``hostgal_specz`` with a deterministic 3% random missingness (≈ Track A host-z missing rate),
and ``hostgal_specz_err`` (not simulated) is excluded from every sim-compatible view.

Track B (:func:`track_b_unlabeled_frame`): ``split == "train"`` untyped objects with
``max_snr > 15``. Selection reads only ``split``, ``spec_subtype_group``, ``has_valid_lc`` and
``max_snr``; every DES probability column (``prob_*``) is dropped before any feature is built.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from decam_snia.data.dataset import canonical_regime, validate_feature_columns
from decam_snia.data.store import LightCurveStore, load_sim_sample
from decam_snia.data.tracks import track_a_frame
from decam_snia.features.physics_features import (
    HOST_FEATURE_NAMES,
    HOST_SIM_COMPATIBLE,
    PHYSICS_NAMES,
    cached_gp_grid,
    cached_physics,
    host_features,
)
from decam_snia.features.round1_views import SIM4_NAMES, _leg, sim_4class
from decam_snia.features.template_features import (
    TEMPLATE_NAMES,
    bank_meta,
    build_template_bank,
    cached_templates,
    load_bank,
    save_bank,
)

DESM_NAMES = ("hostgal_specz", "hostgal_specz_err", "hostz_missing", "mwebv")
DESM_SIM_COMPATIBLE = ("hostgal_specz", "hostz_missing", "mwebv")
R_BAND = {"g": 3.186, "r": 2.140, "i": 1.569, "z": 1.196}
H0, OM = 70.0, 0.3
C_KMS = 299792.458
COSMO_NAMES: tuple[str, ...] = (
    "abs_mag_peak_g", "abs_mag_peak_r", "abs_mag_peak_i", "abs_mag_peak_z", "abs_mag_peak_min", "abs_mag_ia_dev",
    "abs_mag_host_r", "rest_gp_fwhm_r", "rest_gp_rise50_r", "rest_gp_dec50_r", "rest_gp_fwhm_i", "rest_gp_dec50_i",
    "rest_bz_tfall_ri", "mw_corr_col_gr_p0", "mw_corr_col_ri_p0",
)
REAL5_NAMES = ("SNIa", "CC_II", "CC_Ibc", "PecIa", "Real_Other_NonIa")
SIM_Z_MISSING_FRAC = 0.03
TRACK_B_MIN_SNR = 15.0


# --------------------------------------------------------------------------------------------
# Cosmology (des_matched only)
# --------------------------------------------------------------------------------------------
_ZG = np.linspace(0.0, 4.0, 4001)
_DC = np.concatenate([[0.0], np.cumsum(np.diff(_ZG) * 0.5 * (
    1 / np.sqrt(OM * (1 + _ZG[1:]) ** 3 + 1 - OM) + 1 / np.sqrt(OM * (1 + _ZG[:-1]) ** 3 + 1 - OM)))]) * C_KMS / H0


def distance_modulus(z) -> np.ndarray:
    """Flat ΛCDM (H0 = 70, Ωm = 0.3) distance modulus; NaN for missing / non-positive z."""
    z = np.asarray(z, np.float64)
    ok = np.isfinite(z) & (z > 0)
    dl = (1 + np.where(ok, z, 0.1)) * np.interp(np.where(ok, z, 0.1), _ZG, _DC)  # Mpc
    mu = 5 * np.log10(np.maximum(dl, 1e-6)) + 25
    return np.where(ok, mu, np.nan)


def cosmo_features(z, mwebv, phys: pd.DataFrame, host: pd.DataFrame | None) -> pd.DataFrame:
    """``des_matched``-only distance / extinction / time-dilation corrected features (row-aligned)."""
    z = np.asarray(z, np.float64)
    ebv = np.nan_to_num(np.asarray(mwebv, np.float64), nan=0.0)
    mu = distance_modulus(z)
    out = pd.DataFrame(index=range(len(z)))
    am = []
    for b in ("g", "r", "i", "z"):
        out[f"abs_mag_peak_{b}"] = phys[f"m_peak_{b}"].to_numpy(np.float64) - R_BAND[b] * ebv - mu
        am.append(out[f"abs_mag_peak_{b}"].to_numpy())
    am = np.stack(am, 1)
    ok = np.isfinite(am).any(1)
    out["abs_mag_peak_min"] = np.where(ok, np.min(np.where(np.isfinite(am), am, np.inf), 1), np.nan)
    out["abs_mag_ia_dev"] = np.abs(out["abs_mag_peak_min"] + 19.1)
    hr = host["hostgal_mag_r"].to_numpy(np.float64) if host is not None else np.full(len(z), np.nan)
    out["abs_mag_host_r"] = hr - R_BAND["r"] * ebv - mu
    td = 1.0 + np.where(np.isfinite(z) & (z > 0), z, np.nan)
    for c in ("gp_fwhm_r", "gp_rise50_r", "gp_dec50_r", "gp_fwhm_i", "gp_dec50_i", "bz_tfall_ri"):
        out[f"rest_{c}"] = phys[c].to_numpy(np.float64) / td
    out["mw_corr_col_gr_p0"] = phys["gp_col_gr_pp0"].to_numpy(np.float64) - (R_BAND["g"] - R_BAND["r"]) * ebv
    out["mw_corr_col_ri_p0"] = phys["gp_col_ri_pp0"].to_numpy(np.float64) - (R_BAND["r"] - R_BAND["i"]) * ebv
    with np.errstate(all="ignore"):
        out = out.replace([np.inf, -np.inf], np.nan)
    return out[list(COSMO_NAMES)].astype(np.float32)


def desm_frame(z, z_err, mwebv) -> pd.DataFrame:
    z = np.asarray(z, np.float64)
    return pd.DataFrame({"hostgal_specz": z, "hostgal_specz_err": np.asarray(z_err, np.float64),
                         "hostz_missing": (~np.isfinite(z)).astype(float),
                         "mwebv": np.asarray(mwebv, np.float64)}).astype(np.float32)


def sim_redshift_with_missing(sim_cat: pd.DataFrame, frac: float = SIM_Z_MISSING_FRAC, seed: int = 0) -> np.ndarray:
    z = sim_cat["sim_redshift_cmb"].to_numpy(np.float64).copy()
    miss = np.random.default_rng(seed).random(len(z)) < frac
    z[miss] = np.nan
    return z


# --------------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------------
def real_5class(rows: pd.DataFrame) -> np.ndarray:
    """Real Track A subtype → 5-class joint label (training rows only; never an input feature).

    ``SNIa`` (incl. SNIa-pec) → 0, ``CC_II`` → 1, ``CC_Ibc`` → 2, other non-Ia (AGN, SLSN, M-Star,
    TDE) → 4. Derived from the spectroscopic ``sntype`` via ``spec_subtype_group``.
    """
    g = rows["spec_subtype_group"].astype(str).to_numpy()
    y = np.full(len(g), 4, np.int64)
    y[g == "SNIa"] = 0
    y[g == "CC_II"] = 1
    y[g == "CC_Ibc"] = 2
    assert ((y == 0) == (rows["y"].to_numpy() == 1)).all(), "5-class map disagrees with binary label"
    return y


def track_b_unlabeled_frame(cat: pd.DataFrame, min_snr: float = TRACK_B_MIN_SNR) -> pd.DataFrame:
    """Untyped ``split == "train"`` objects with ``max_snr > min_snr``; DES probabilities dropped."""
    sel = ((cat["split"] == "train") & (cat["spec_subtype_group"].astype(str) == "Untyped") & cat["has_valid_lc"]
           & (cat["max_snr"] > min_snr))
    df = cat.loc[sel].drop(columns=[c for c in cat.columns if c.startswith("prob")]).reset_index(drop=True)
    assert (df["split"] == "train").all()
    return df


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------
@dataclass
class Round2Tables:
    A: dict
    blocks: dict            # split -> {"leg","phys","tpl","host","desm","cosmo"} DataFrames
    sim_cat: pd.DataFrame
    sim_blocks: dict
    sim_y4: np.ndarray
    B: pd.DataFrame
    B_blocks: dict
    grids: dict             # split / "sim" -> [N, 10, 65]
    bank_meta: dict

    def _assemble(self, blk: dict, regime: str, sim_compatible: bool) -> tuple[np.ndarray, list[str]]:
        r = canonical_regime(regime)
        parts = [blk["leg"], blk["phys"], blk["tpl"]]
        if r in ("phot_all", "des_matched"):
            parts.append(blk["host"][list(HOST_SIM_COMPATIBLE if sim_compatible else HOST_FEATURE_NAMES)])
        if r == "des_matched":
            parts.append(blk["desm"][list(DESM_SIM_COMPATIBLE if sim_compatible else DESM_NAMES)])
            parts.append(blk["cosmo"])
        df = pd.concat([p.reset_index(drop=True) for p in parts], axis=1)
        names = validate_feature_columns(list(df.columns), r)
        return df.to_numpy(np.float32), names

    def view(self, split: str, regime: str, sim_compatible: bool = False):
        return self._assemble(self.blocks[split], regime, sim_compatible)

    def sim_view(self, regime: str):
        return self._assemble(self.sim_blocks, regime, True)

    def trackb_view(self, regime: str, sim_compatible: bool = True):
        return self._assemble(self.B_blocks, regime, sim_compatible)


def _blocks(rows, lcs, ids, processed, prefix, bank, z, z_err, mwebv, n_jobs, verbose, id_col="snid"):
    P = cached_physics(lcs, ids, processed / f"{prefix}physics_features_cache.parquet", id_col, n_jobs, verbose)
    T = cached_templates(lcs, ids, bank, processed / f"{prefix}template_features_cache.parquet", id_col, n_jobs,
                         verbose)
    phys = P[list(PHYSICS_NAMES)].reset_index(drop=True)
    host = host_features(rows.reset_index(drop=True), phys)
    return {"leg": _leg(lcs), "phys": phys, "tpl": T[list(TEMPLATE_NAMES)].reset_index(drop=True), "host": host,
            "desm": desm_frame(z, z_err, mwebv), "cosmo": cosmo_features(z, mwebv, phys, host)}


def build_round2_tables(cat: pd.DataFrame, store: LightCurveStore, processed: Path, bank_path: Path,
                        n_jobs: int | None = None, verbose: bool = True, with_track_b: bool = True,
                        with_grids: bool = True) -> Round2Tables:
    processed = Path(processed)
    sim_cat, sim_store = load_sim_sample(processed / "sim_sample_catalog.parquet",
                                         processed / "sim_sample_lightcurves.parquet")
    sim_lcs = sim_store.get_many(sim_cat["sim_id"])
    y4 = sim_4class(sim_cat)
    bank_path = Path(bank_path)
    if bank_path.exists():
        bank = load_bank(bank_path)
    else:
        bank = build_template_bank(sim_lcs, y4, sim_cat["sim_id"].to_numpy(), sim_cat["max_snr"].to_numpy(), n_jobs)
        save_bank(bank, bank_path)
    real_ids = set(cat["snid"].astype(np.int64).tolist())
    assert not (set(bank["sim_ids_used"].tolist()) & real_ids), "template bank touched a real SNID"

    A = {s: track_a_frame(cat, s).reset_index(drop=True) for s in ("train", "val", "test")}
    blocks, grids = {}, {}
    all_ids = np.concatenate([A[s]["snid"].to_numpy() for s in A])
    all_lcs = store.get_many(all_ids)
    pos = 0
    for s in ("train", "val", "test"):
        n = len(A[s])
        rows, lcs = A[s], all_lcs[pos:pos + n]
        ids = rows["snid"].to_numpy()
        blocks[s] = _blocks(rows, lcs, ids, processed, "", bank, rows["hostgal_specz"], rows["hostgal_specz_err"],
                            rows["mwebv"], n_jobs, verbose)
        if with_grids:
            grids[s] = cached_gp_grid(lcs, ids, processed / "gp_grid_cache.npz", n_jobs, verbose)
        pos += n
    zs = sim_redshift_with_missing(sim_cat)
    sim_blocks = _blocks(sim_cat, sim_lcs, sim_cat["sim_id"].to_numpy(), processed, "sim_", bank, zs,
                         np.full(len(zs), np.nan), sim_cat["mwebv"], n_jobs, verbose, id_col="sim_id")
    if with_grids:
        grids["sim"] = cached_gp_grid(sim_lcs, sim_cat["sim_id"].to_numpy(), processed / "sim_gp_grid_cache.npz",
                                      n_jobs, verbose)
    B, B_blocks = pd.DataFrame(), {}
    if with_track_b:
        B = track_b_unlabeled_frame(cat)
        assert not (set(B["snid"]) & set().union(*[set(A[s]["snid"]) for s in A]))
        lcs_b = store.get_many(B["snid"])
        B_blocks = _blocks(B, lcs_b, B["snid"].to_numpy(), processed, "", bank, B["hostgal_specz"],
                           B["hostgal_specz_err"], B["mwebv"], n_jobs, verbose)
    return Round2Tables(A, blocks, sim_cat, sim_blocks, y4, B, B_blocks, grids, bank_meta(bank))


__all__ = ["Round2Tables", "build_round2_tables", "cosmo_features", "distance_modulus", "real_5class",
           "track_b_unlabeled_frame", "COSMO_NAMES", "DESM_NAMES", "REAL5_NAMES", "SIM4_NAMES"]
