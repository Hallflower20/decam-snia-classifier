"""Round 4 feature views: 37 further Sim-vs-Real shortcut columns + scale/distance-invariant host context.

Round 3 forensics showed the joint sim+real GBDTs and the sim prior still separating simulations from
real light curves through survey-cadence counts, SNR / χ² moments and *apparent* host brightness. Round 4
extends :data:`~decam_snia.features.round3_views.JOINT_DOMAIN_SHORTCUT_DROP` (42) with 37 columns
(:data:`JOINT_DOMAIN_SHORTCUT_DROP_R4`, 79 in total). As in Round 3 they are removed **only** from the
``sim_compatible=True`` views (``sim_view`` / real rows of ``joint5_*`` / sim prior); the real-only
``prior_*`` view keeps every regime-valid feature.

Deliberately **kept** (genuine astrophysical discriminants – AGN / M-Star out-of-window variability):
``oow_chi2nu, pre_chi2nu, post_chi2nu, oow_stetson_j, oow_stetson_k, oow_frac_abs_snr3, oow_chi2_rel,
von_neumann_eta, gp_chi2nu``; the GP grid keeps channel 8 (``log10_s_peak - 2``).

Neural context:

* :data:`HOST_CLEAN` – 21 scale / distance-invariant photometric host columns (colours, SN–host
  contrasts, separations, flags; no apparent magnitudes / surface brightnesses).
* :data:`DESM_CTX_CLEAN` – ``HOST_CLEAN + DESM_SIM_COMPATIBLE + COSMO_NAMES`` (39 raw → 78-d after
  :class:`~decam_snia.training.curriculum.SimContextScaler`).

All feature caches (``physics-r2.0``, ``tpl-r3.0``, ``gpgrid-r2.0``) and the Round 2 / Round 3 bank /
aux-physics files are re-used unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from decam_snia.data.dataset import canonical_regime, validate_feature_columns
from decam_snia.features.physics_features import HOST_FEATURE_NAMES, HOST_SIM_COMPATIBLE
from decam_snia.features.round2_views import COSMO_NAMES, DESM_NAMES, DESM_SIM_COMPATIBLE
from decam_snia.features.round3_views import JOINT_DOMAIN_SHORTCUT_DROP, Round3Tables, build_round3_tables

LEGACY_SHORTCUTS_R4 = (
    "peak_snr", "log1p_baseline_days", "reduced_chi2_const", "log10_scale", "log10_med_err",
    "log1p_nobs", "frac_detect", "frac_obs_g", "frac_obs_r", "frac_obs_i", "frac_obs_z",
    "prepeak_baseline_rms", "postpeak_excess",
)  # 13 cols
SURVEY_COUNTS_MOMENTS_R4 = (
    "n_snr_gt5", "n_snr_gt3", "span_snr_gt5", "span_snr_gt3",
    "n_nights_snr_gt5", "n_nights_snr_gt3", "max_consec_detect_nights", "frac_nights_detect_in_span",
    "n_obs_pm30", "dt_prepeak_min", "dt_postpeak_max", "oow_n",
    "tw_mean", "tw_std", "tw_skew", "tw_kurt",
)  # 16 cols
RAW_APPARENT_HOST_R4 = (
    "hostgal_mag_g", "hostgal_mag_r", "hostgal_mag_i", "hostgal_mag_z",
    "host_asinh_sb_g", "host_asinh_sb_r", "host_asinh_sb_i", "host_asinh_sb_z",
)  # 8 cols
NEW_SHORTCUTS_R4: tuple[str, ...] = LEGACY_SHORTCUTS_R4 + SURVEY_COUNTS_MOMENTS_R4 + RAW_APPARENT_HOST_R4
JOINT_DOMAIN_SHORTCUT_DROP_R4: tuple[str, ...] = JOINT_DOMAIN_SHORTCUT_DROP + NEW_SHORTCUTS_R4
assert len(NEW_SHORTCUTS_R4) == 37 == len(set(NEW_SHORTCUTS_R4))
assert len(JOINT_DOMAIN_SHORTCUT_DROP_R4) == 79 == len(set(JOINT_DOMAIN_SHORTCUT_DROP_R4))

#: astrophysical variability columns that must stay in every view (AGN / M-Star discriminants)
KEPT_VARIABILITY_R4 = ("oow_chi2nu", "pre_chi2nu", "post_chi2nu", "oow_stetson_j", "oow_stetson_k",
                       "oow_frac_abs_snr3", "oow_chi2_rel", "von_neumann_eta", "gp_chi2nu")
assert not set(KEPT_VARIABILITY_R4) & set(JOINT_DOMAIN_SHORTCUT_DROP_R4)

HOST_CLEAN: tuple[str, ...] = tuple(c for c in HOST_SIM_COMPATIBLE
                                    if c not in RAW_APPARENT_HOST_R4 and c != "host_sb_to_peak_r")
DESM_CTX_CLEAN: tuple[str, ...] = HOST_CLEAN + tuple(DESM_SIM_COMPATIBLE) + tuple(COSMO_NAMES)
assert len(HOST_CLEAN) == 21 and len(DESM_CTX_CLEAN) == 39


@dataclass
class Round4Tables(Round3Tables):
    """:class:`Round3Tables` whose ``sim_compatible`` views drop :data:`JOINT_DOMAIN_SHORTCUT_DROP_R4`."""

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
            df = df.drop(columns=[c for c in JOINT_DOMAIN_SHORTCUT_DROP_R4 if c in df.columns])
        names = validate_feature_columns(list(df.columns), r)
        return df.to_numpy(np.float32), names

    def context(self, blk: dict, kind: str) -> np.ndarray:
        """Raw neural late-fusion context (``kind`` ∈ {``host``, ``desm``}) as float64, row-aligned."""
        parts = [blk["host"][list(HOST_CLEAN)]]
        if kind == "desm":
            parts += [blk["desm"][list(DESM_SIM_COMPATIBLE)], blk["cosmo"][list(COSMO_NAMES)]]
        df = pd.concat([p.reset_index(drop=True) for p in parts], axis=1)
        assert list(df.columns) == list(HOST_CLEAN if kind == "host" else DESM_CTX_CLEAN)
        validate_feature_columns(list(df.columns), "phot_all" if kind == "host" else "des_matched")
        return df.to_numpy(np.float64)


def build_round4_tables(cat: pd.DataFrame, store, processed: Path, bank_path: Path, n_jobs: int | None = None,
                        verbose: bool = True, with_grids: bool = True) -> Round4Tables:
    """Round 3 tables (all caches re-used) re-typed as :class:`Round4Tables`."""
    T3 = build_round3_tables(cat, store, processed, bank_path, n_jobs=n_jobs, verbose=verbose, with_grids=with_grids)
    return Round4Tables(**{f: getattr(T3, f) for f in T3.__dataclass_fields__})


__all__ = ["LEGACY_SHORTCUTS_R4", "SURVEY_COUNTS_MOMENTS_R4", "RAW_APPARENT_HOST_R4", "NEW_SHORTCUTS_R4",
           "JOINT_DOMAIN_SHORTCUT_DROP_R4", "KEPT_VARIABILITY_R4", "HOST_CLEAN", "DESM_CTX_CLEAN", "Round4Tables",
           "build_round4_tables"]
