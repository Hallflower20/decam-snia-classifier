"""In-memory light-curve store on top of the CSR ``sequences_cache.pt`` (read-only helper).

Gives NumPy access to each light curve by ``snid`` (``mjd, band_id, flux, fluxerr, clean, detect``),
optional causal prefix truncation (``mjd <= cutoff``) and a loader for the isolated SNANA
simulation sample. Only photometry columns are exposed (``phot_only`` regime).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from decam_snia.data.dataset import load_sequence_cache


@dataclass
class LightCurve:
    snid: int
    mjd: np.ndarray       # float64 [n]
    band: np.ndarray      # int64 [n] in {0:g,1:r,2:i,3:z}
    flux: np.ndarray      # float32 [n] FLUXCAL (signed)
    fluxerr: np.ndarray   # float32 [n] > 0
    clean: np.ndarray     # float32 [n]
    detect: np.ndarray    # bool [n]

    def __len__(self) -> int:
        return len(self.mjd)

    def truncate(self, cutoff_mjd: float | None) -> "LightCurve":
        """Strict causal prefix: keep only epochs with ``mjd <= cutoff_mjd`` (copy)."""
        if cutoff_mjd is None or not np.isfinite(cutoff_mjd):
            return self
        k = self.mjd <= cutoff_mjd
        return LightCurve(self.snid, self.mjd[k].copy(), self.band[k].copy(), self.flux[k].copy(),
                          self.fluxerr[k].copy(), self.clean[k].copy(), self.detect[k].copy())


class LightCurveStore:
    """Random access to cached light curves by snid."""

    def __init__(self, cache: dict):
        self.snids = cache["snids"].numpy().astype(np.int64)
        self.offsets = cache["offsets"].numpy().astype(np.int64)
        self.mjd = cache["mjd"].numpy().astype(np.float64)
        self.band = cache["band_id"].numpy().astype(np.int64)
        self.flux = cache["fluxcal"].numpy().astype(np.float32)
        self.fluxerr = cache["fluxcalerr"].numpy().astype(np.float32)
        self.clean = cache["clean_flag"].numpy().astype(np.float32)
        self.detect = cache["is_detect"].numpy().astype(bool)
        self._pos = {int(s): i for i, s in enumerate(self.snids)}

    @classmethod
    def from_path(cls, path: str | Path) -> "LightCurveStore":
        return cls(load_sequence_cache(path))

    @classmethod
    def from_lightcurves(cls, lc: pd.DataFrame, id_col: str = "snid") -> "LightCurveStore":
        """Build from an epoch table (e.g. the simulation sample). ``id_col`` must be int-castable."""
        lc = lc.sort_values([id_col, "mjd", "band_id"], kind="mergesort")
        ids = lc[id_col].to_numpy()
        uniq, start = np.unique(ids, return_index=True)
        order = np.argsort(start)
        uniq, start = uniq[order], start[order]
        offsets = np.concatenate([start, [len(lc)]]).astype(np.int64)
        import torch

        cache = {
            "snids": torch.from_numpy(uniq.astype(np.int64)),
            "offsets": torch.from_numpy(offsets),
            "mjd": torch.from_numpy(lc["mjd"].to_numpy(np.float64, copy=True)),
            "band_id": torch.from_numpy(lc["band_id"].to_numpy(np.int8, copy=True)),
            "fluxcal": torch.from_numpy(lc["fluxcal"].to_numpy(np.float32, copy=True)),
            "fluxcalerr": torch.from_numpy(lc["fluxcalerr"].to_numpy(np.float32, copy=True)),
            "clean_flag": torch.from_numpy(lc["clean_flag"].to_numpy(np.float32, copy=True)),
            "is_detect": torch.from_numpy(lc["is_detect"].to_numpy(bool, copy=True)),
        }
        return cls(cache)

    def __contains__(self, snid: int) -> bool:
        return int(snid) in self._pos

    def __len__(self) -> int:
        return len(self.snids)

    def get(self, snid: int, cutoff_mjd: float | None = None) -> LightCurve:
        k = self._pos[int(snid)]
        a, b = self.offsets[k], self.offsets[k + 1]
        lc = LightCurve(int(snid), self.mjd[a:b], self.band[a:b], self.flux[a:b], self.fluxerr[a:b],
                        self.clean[a:b], self.detect[a:b])
        return lc.truncate(cutoff_mjd)

    def get_many(self, snids: Iterable[int], cutoffs: Sequence[float] | None = None) -> list[LightCurve]:
        snids = list(snids)
        if cutoffs is None:
            return [self.get(s) for s in snids]
        return [self.get(s, c) for s, c in zip(snids, cutoffs)]


def load_catalog(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_sim_sample(cat_path: str | Path, lc_path: str | Path) -> tuple[pd.DataFrame, LightCurveStore]:
    """Simulation sample keyed by a synthetic integer id ``sim_id`` (sim snids collide across shards)."""
    cat = pd.read_parquet(cat_path).reset_index(drop=True)
    cat["sim_id"] = np.arange(len(cat), dtype=np.int64) + 10_000_000_000
    lc = pd.read_parquet(lc_path)
    key = dict(zip(cat["sim_uid"], cat["sim_id"]))
    lc = lc[lc["sim_uid"].isin(key)].copy()
    lc["sim_id"] = lc["sim_uid"].map(key).astype(np.int64)
    cat = cat[cat["has_valid_lc"]].reset_index(drop=True)
    return cat, LightCurveStore.from_lightcurves(lc, "sim_id")
