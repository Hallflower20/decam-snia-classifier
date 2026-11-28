"""Round 3 feature views: domain-aligned sim-compatible views + Stage-2 sim auxiliary physics targets.

Round 2 forensics (Domain AUC 0.9908, propensity ESS 51%) showed that 42 columns let the joint
sim+real GBDTs split on *Sim-vs-Real* survey / SNR / χ² artefacts rather than on SN physics.

* :data:`JOINT_DOMAIN_SHORTCUT_DROP` – the 42 shortcut columns. They are removed **only** from the
  ``sim_compatible=True`` views (``sim_view`` / the real rows of the ``joint5_*`` members / the sim
  prior). The real-only ``prior_*`` view keeps every regime-valid feature (the shortcut columns are
  harmless when no simulation row is in the fit).
* :func:`load_sim_aux_physics` – 8 standardized SNANA truth targets per simulation, joined on
  ``(sim_model_file, snid)`` from the 5 raw ``*_HEAD.FITS.gz`` files. They are used **only** as Stage-2
  auxiliary regression targets on simulations; no real object and no inference-time input ever
  carries a redshift / SALT2 truth value.

Every view is validated with :func:`validate_feature_columns` against its regime.
"""

from __future__ import annotations

import glob
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from decam_snia.data.dataset import canonical_regime, validate_feature_columns
from decam_snia.features.physics_features import HOST_FEATURE_NAMES, HOST_SIM_COMPATIBLE
from decam_snia.features.round2_views import (
    COSMO_NAMES,
    DESM_NAMES,
    DESM_SIM_COMPATIBLE,
    Round2Tables,
    build_round2_tables,
)

TPL_SHORTCUTS = (
    "tpl_chi2_fixed_ia", "tpl_chi2_fixed_ii", "tpl_chi2_fixed_ibc", "tpl_chi2_fixed_pec",
    "tpl_chi2_free_ia", "tpl_chi2_free_ii", "tpl_chi2_free_ibc", "tpl_chi2_free_pec",
)
SURVEY_SHORTCUTS = (
    "baseline_days", "peak_snr_obs", "log10_s_peak", "log10_peak_fluxcal", "log10_median_err", "n_obs_total",
    "m_peak_g", "m_peak_r", "m_peak_i", "m_peak_z", "m_peak_min", "stetson_j_all", "gp_loglik_per_obs",
    "gp_sigma_peak", "gp_sigma_p20", "bz_chi2nu_g", "bz_chi2nu_r", "bz_chi2nu_i", "bz_chi2nu_z", "bz_chi2nu_ri",
    "bz_excess_g", "bz_excess_r", "bz_excess_i", "bz_excess_z", "bz_excess_ri",
)
FLUXNORM_SHORTCUTS = (
    "post_rms_fn", "post_neg_frac", "pre_min_fn", "all_neg05", "all_neg10", "all_q05_fn", "all_min_fn",
    "band_det_ent",
)
HOST_SHORTCUTS = ("host_sb_to_peak_r",)
JOINT_DOMAIN_SHORTCUT_DROP: tuple[str, ...] = TPL_SHORTCUTS + SURVEY_SHORTCUTS + FLUXNORM_SHORTCUTS + HOST_SHORTCUTS
assert len(JOINT_DOMAIN_SHORTCUT_DROP) == 42 == len(set(JOINT_DOMAIN_SHORTCUT_DROP))
#: template-fit columns that stay in every view (relative χ² / shape parameters)
TPL_KEPT = ("dlog_minCC_Ia_fixed", "dlog_Ibc_Ia_fixed", "dlog_II_Ia_fixed", "dlog_minCC_Ia_free", "dlog_Ibc_Ia_free",
            "best_stretch_Ia", "best_dt0_Ia", "tpl_ia_cosine_sim")

AUX_NAMES = ("sim_redshift_cmb", "sim_abs_peakmag_g", "sim_abs_peakmag_r", "sim_abs_peakmag_i", "sim_abs_peakmag_z",
             "sim_av", "sim_salt2x1", "sim_salt2c")
N_AUX = len(AUX_NAMES)


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------
@dataclass
class Round3Tables(Round2Tables):
    """:class:`Round2Tables` whose ``sim_compatible`` views drop :data:`JOINT_DOMAIN_SHORTCUT_DROP`."""

    def _assemble(self, blk: dict, regime: str, sim_compatible: bool) -> tuple[np.ndarray, list[str]]:
        r = canonical_regime(regime)
        parts = [blk["leg"], blk["phys"], blk["tpl"]]
        if r in ("phot_all", "des_matched"):
            parts.append(blk["host"][list(HOST_SIM_COMPATIBLE if sim_compatible else HOST_FEATURE_NAMES)])
        if r == "des_matched":
            parts.append(blk["desm"][list(DESM_SIM_COMPATIBLE if sim_compatible else DESM_NAMES)])
            parts.append(blk["cosmo"][list(COSMO_NAMES)])
        df = pd.concat([p.reset_index(drop=True) for p in parts], axis=1)
        if sim_compatible:
            df = df.drop(columns=[c for c in JOINT_DOMAIN_SHORTCUT_DROP if c in df.columns])
        names = validate_feature_columns(list(df.columns), r)
        return df.to_numpy(np.float32), names


def build_round3_tables(cat: pd.DataFrame, store, processed: Path, bank_path: Path, n_jobs: int | None = None,
                        verbose: bool = True, with_grids: bool = True) -> Round3Tables:
    """Round 2 blocks recomputed with ``tpl-r3.0`` template fits (bank re-used; Track B not built –
    Round 3 drops Track B co-training)."""
    T2 = build_round2_tables(cat, store, processed, bank_path, n_jobs=n_jobs, verbose=verbose, with_track_b=False,
                             with_grids=with_grids)
    return Round3Tables(**{f: getattr(T2, f) for f in T2.__dataclass_fields__})


# --------------------------------------------------------------------------------------------
# Stage-2 auxiliary physics targets (simulations only)
# --------------------------------------------------------------------------------------------
def _head_files(raw_sim_dir) -> list[Path]:
    raw_sim_dir = Path(raw_sim_dir)
    fs = sorted(glob.glob(str(raw_sim_dir / "**" / "*_HEAD.FITS.gz"), recursive=True))
    return [Path(f) for f in fs]


def _read_head(path: Path) -> pd.DataFrame:
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        cols = set(d.columns.names)

        def col(name):
            return np.asarray(d[name], np.float64) if name in cols else np.full(len(d), np.nan)

        sn = np.asarray([int(str(x).strip()) for x in d["SNID"]], np.int64)
        dlmu = col("SIM_DLMU")
        out = {"snid": sn, "sim_redshift_cmb": col("SIM_REDSHIFT_CMB")}
        for b in "griz":
            out[f"sim_abs_peakmag_{b}"] = col(f"SIM_PEAKMAG_{b}") - dlmu
            out[f"_peakmag_{b}"] = col(f"SIM_PEAKMAG_{b}")
        out["sim_av"] = col("SIM_AV")
        out["sim_salt2x1"] = col("SIM_SALT2x1")
        out["sim_salt2c"] = col("SIM_SALT2c")
        out["_dlmu"] = dlmu
    df = pd.DataFrame(out)
    df.insert(0, "sim_model_file", path.name.replace("_HEAD.FITS.gz", ""))
    return df


def _valid_mask(df: pd.DataFrame) -> np.ndarray:
    M = np.zeros((len(df), N_AUX), bool)
    z = df["sim_redshift_cmb"].to_numpy()
    M[:, 0] = np.isfinite(z) & (z > 0) & (z < 3)
    dl = df["_dlmu"].to_numpy()
    for j, b in enumerate("griz"):
        pm = df[f"_peakmag_{b}"].to_numpy()
        am = df[f"sim_abs_peakmag_{b}"].to_numpy()
        M[:, 1 + j] = np.isfinite(pm) & (pm > 5) & (pm < 40) & np.isfinite(dl) & (dl > 20) & np.isfinite(am) \
            & (am > -25) & (am < -5)
    av = df["sim_av"].to_numpy()
    M[:, 5] = np.isfinite(av) & (av >= 0) & (av < 10)
    x1, c = df["sim_salt2x1"].to_numpy(), df["sim_salt2c"].to_numpy()
    M[:, 6] = np.isfinite(x1) & (np.abs(x1) < 6)
    M[:, 7] = np.isfinite(c) & (c > -1) & (c < 2)
    return M


def load_sim_aux_physics(sim_cat: pd.DataFrame, raw_sim_dir, cache_path=None) -> dict:
    """Standardized ``[N_sim, 8]`` Stage-2 auxiliary targets (:data:`AUX_NAMES`) + validity mask.

    Join key ``(sim_model_file, snid)`` against the raw SNANA ``*_HEAD.FITS.gz`` files under
    ``raw_sim_dir``. Standardization moments are computed on the valid simulation entries only.
    Invalid / missing targets (e.g. SALT2 ``x1``/``c`` for core-collapse sims) have ``mask = False``
    and value 0. Only simulation rows exist in the output: no real SNID is read.
    """
    key = pd.DataFrame({"sim_model_file": sim_cat["sim_model_file"].astype(str).to_numpy(),
                        "snid": sim_cat["snid"].astype(np.int64).to_numpy()})
    sig = hashlib.sha256(pd.util.hash_pandas_object(key, index=False).values.tobytes()).hexdigest()
    if cache_path is not None and Path(cache_path).exists():
        z = np.load(cache_path, allow_pickle=False)
        if str(z["key_sha256"]) == sig:
            return {k: (str(z[k]) if z[k].dtype.kind == "U" else z[k]) for k in z.files} | {"names": list(AUX_NAMES)}
    files = _head_files(raw_sim_dir)
    want = set(key["sim_model_file"])
    heads = [_read_head(f) for f in files if f.name.replace("_HEAD.FITS.gz", "") in want]
    H = pd.concat(heads, ignore_index=True)
    assert not H.duplicated(["sim_model_file", "snid"]).any(), "duplicate (sim_model_file, snid) in HEAD files"
    J = key.merge(H, on=["sim_model_file", "snid"], how="left", validate="one_to_one")
    assert len(J) == len(sim_cat)
    found = J["_dlmu"].notna().to_numpy() | J["sim_redshift_cmb"].notna().to_numpy()
    M = _valid_mask(J) & found[:, None]
    raw = J[list(AUX_NAMES)].to_numpy(np.float64)
    mu = np.array([raw[M[:, j], j].mean() if M[:, j].any() else 0.0 for j in range(N_AUX)])
    sd = np.array([raw[M[:, j], j].std() + 1e-6 if M[:, j].any() else 1.0 for j in range(N_AUX)])
    Y = np.where(M, (np.nan_to_num(raw) - mu) / sd, 0.0).astype(np.float32)
    out = {"targets": Y, "mask": M, "raw": np.where(M, raw, np.nan).astype(np.float32), "mean": mu, "std": sd,
           "n_found": np.int64(found.sum()), "key_sha256": np.array(sig),
           "sim_uid": np.asarray(sim_cat["sim_uid"].astype(str).tolist() if "sim_uid" in sim_cat else [], dtype=str)}
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **{k: v for k, v in out.items()})
    return out | {"names": list(AUX_NAMES)}


__all__ = ["JOINT_DOMAIN_SHORTCUT_DROP", "TPL_KEPT", "AUX_NAMES", "N_AUX", "Round3Tables", "build_round3_tables",
           "load_sim_aux_physics"]
