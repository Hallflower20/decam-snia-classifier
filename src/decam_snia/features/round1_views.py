"""Round 1 feature views for Track A + the SNANA simulation sample.

* ``LEG``   – legacy 28-d :func:`~decam_snia.features.tabular_features.tabular_features`
* ``PHYS``  – :data:`~decam_snia.features.physics_features.PHYSICS_NAMES` (GP / Bazin / spike / baseline)
* ``HOST``  – :func:`~decam_snia.features.physics_features.host_features` (``phot_all`` only)
* ``DESM``  – ``hostgal_specz, hostgal_specz_err, hostz_missing, mwebv`` (``des_matched`` only)

Every view is validated against its regime with :func:`validate_feature_columns` before use.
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
    cached_physics,
    host_features,
)
from decam_snia.features.tabular_features import TABULAR_NAMES, tabular_features

DESM_NAMES = ("hostgal_specz", "hostgal_specz_err", "hostz_missing", "mwebv")
SIM4_NAMES = ("SNIa", "CC_II", "CC_Ibc", "PecIa")


def sim_4class(sim_cat: pd.DataFrame) -> np.ndarray:
    """0 = SNIa (GENTYPE 1), 1 = CC_II (II / IIb / IIn), 2 = CC_Ibc (Ib / Ic / Ic-BL), 3 = PecIa (Iax, 91bg)."""
    t = sim_cat["sim_type_index"].to_numpy()
    name = sim_cat["sim_type_name"].astype(str).to_numpy()
    y = np.full(len(t), -1, np.int64)
    y[t == 1] = 0
    y[np.isin(t, (11, 91))] = 3
    cc = t == 20
    y[cc & np.isin(name, ("II", "IIb", "IIn"))] = 1
    y[cc & np.isin(name, ("Ib", "Ic", "Ic-BL"))] = 2
    assert (y >= 0).all(), "unmapped sim type"
    return y


@dataclass
class Round1Tables:
    A: dict                 # split -> Track A frame (catalog rows)
    phys: dict              # split -> DataFrame PHYS
    leg: dict               # split -> DataFrame LEG
    host: dict              # split -> DataFrame HOST
    sim_cat: pd.DataFrame
    sim_phys: pd.DataFrame
    sim_leg: pd.DataFrame
    sim_host: pd.DataFrame
    sim_y4: np.ndarray

    def view(self, split: str, regime: str, sim_compatible: bool = False) -> tuple[np.ndarray, list[str]]:
        r = canonical_regime(regime)
        parts = [self.leg[split], self.phys[split]]
        if r in ("phot_all", "des_matched"):
            parts.append(self.host[split][list(HOST_SIM_COMPATIBLE if sim_compatible else HOST_FEATURE_NAMES)])
        if r == "des_matched":
            parts.append(desm_frame(self.A[split]))
        df = pd.concat([p.reset_index(drop=True) for p in parts], axis=1)
        names = validate_feature_columns(list(df.columns), r)
        return df.to_numpy(np.float32), names

    def sim_view(self, regime: str) -> tuple[np.ndarray, list[str]]:
        r = canonical_regime(regime)
        if r == "des_matched":
            raise ValueError("simulations are never used with des_matched host-z context")
        parts = [self.sim_leg, self.sim_phys]
        if r == "phot_all":
            parts.append(self.sim_host[list(HOST_SIM_COMPATIBLE)])
        df = pd.concat([p.reset_index(drop=True) for p in parts], axis=1)
        return df.to_numpy(np.float32), validate_feature_columns(list(df.columns), r)


def desm_frame(rows: pd.DataFrame) -> pd.DataFrame:
    z = rows["hostgal_specz"].to_numpy(np.float64)
    return pd.DataFrame({"hostgal_specz": z, "hostgal_specz_err": rows["hostgal_specz_err"].to_numpy(np.float64),
                         "hostz_missing": (~np.isfinite(z)).astype(float),
                         "mwebv": rows["mwebv"].to_numpy(np.float64)}).astype(np.float32)


def _leg(lcs) -> pd.DataFrame:
    with np.errstate(all="ignore"):
        X = np.stack([tabular_features(lc) for lc in lcs]).astype(np.float32)
    return pd.DataFrame(X, columns=list(TABULAR_NAMES))


def build_tables(cat: pd.DataFrame, store: LightCurveStore, processed: Path, n_jobs: int | None = None,
                 verbose: bool = True) -> Round1Tables:
    processed = Path(processed)
    A = {s: track_a_frame(cat, s).reset_index(drop=True) for s in ("train", "val", "test")}
    all_snids = np.concatenate([A[s]["snid"].to_numpy() for s in A])
    lcs_all = store.get_many(all_snids)
    P = cached_physics(lcs_all, all_snids, processed / "physics_features_cache.parquet", "snid", n_jobs, verbose)
    P = P.set_index("snid")
    pos = 0
    phys, leg, host = {}, {}, {}
    for s in ("train", "val", "test"):
        n = len(A[s])
        lcs = lcs_all[pos:pos + n]
        pos += n
        phys[s] = P.loc[A[s]["snid"].to_numpy(), list(PHYSICS_NAMES)].reset_index(drop=True)
        leg[s] = _leg(lcs)
        host[s] = host_features(A[s], phys[s])
    sim_cat, sim_store = load_sim_sample(processed / "sim_sample_catalog.parquet",
                                         processed / "sim_sample_lightcurves.parquet")
    sim_lcs = sim_store.get_many(sim_cat["sim_id"])
    SP = cached_physics(sim_lcs, sim_cat["sim_id"].to_numpy(), processed / "sim_physics_features_cache.parquet",
                        "sim_id", n_jobs, verbose)
    sim_phys = SP[list(PHYSICS_NAMES)].reset_index(drop=True)
    sim_leg = _leg(sim_lcs)
    sim_host = host_features(sim_cat, sim_phys)
    return Round1Tables(A, phys, leg, host, sim_cat, sim_phys, sim_leg, sim_host, sim_4class(sim_cat))
