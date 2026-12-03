"""Adapter: expose a processed SNANA sim directory (``build_snana_sims.py`` output) through the exact interface of
``scripts/train_zenodo_3265189.py::ZData`` so the existing training entry points (``run_gp``, ``run_tf_finetune``,
``run_ssl``, ``run_snn``, ``load_tab``/``run_gbdt``) run unchanged on DECam v1 sims.

What the adapter does (nothing is written to disk; the Zenodo path is untouched):

* **Rows**: only ``split_sim`` in ``splits`` (default ``("train",)``) with a resolved label; ``cv_fold`` /
  ``es_holdout`` from the catalog give ``split(k)`` exactly as ``ZData``.
* **Labels**: ``y = binary_ia``; ``class3`` for the 3-class heads = 0 Ia, 1 CC_II, 2 every other non-Ia class
  (CC_Ibc, Iax, 91bg, SLSN, TDE, AGN, ...) – ``class3_policy="ia_ii_rest"``. The Zenodo binary logit
  ``log p0 - logsumexp(p1, p2)`` is therefore unchanged in meaning (Ia vs non-Ia).
* **Arrays present on disk** (``gp_grid``, ``aux_targets``, ``snn_lens`` ...) are memory-mapped and row-mapped.
* **Arrays skipped at build time are computed on the fly from the full-LC token store** with the *same* project
  featurizers used at ingest: ``snn_steps`` (:func:`snn_steps`), ``tab_feats`` (28 :func:`tabular_features` +
  73 :func:`gp_summary_features` of the stored GP grid) and the token arrays ``tf_tokens/tf_dt/tf_band/tf_len/tf_s0``
  (:func:`tf_tokens` crop around the highest-S/N epoch; ``tf_len = 80`` reproduces the Zenodo arrays bit-for-bit,
  larger ``tf_len`` keeps more of the multi-season light curve – the Transformer has no positional length limit).
* **hostz** follows a chosen missingness policy (:func:`decam_snia.data.snana_sim.hostz_inputs`).

On-the-fly cost is ~1 ms per light curve per array request (CPU); for full production training, materialize the
arrays once (build without ``--skip-arrays``) or cache them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from decam_snia.data.snana_sim import CLASS_INDEX, hostz_inputs, unpack_bandmask
from decam_snia.data.zenodo_3265189 import SNN_DIM, SNN_STEPS, TF_CH, TF_LEN, LCArrays, snn_steps, tf_tokens

SIM_ARRAYS = ("snn_steps", "snn_lens", "hostz", "tf_tokens", "tf_dt", "tf_band", "tf_len", "tf_s0", "gp_grid",
              "aux_targets", "tab_feats")


class TokenStore:
    """Row access to the CSR full-light-curve token store of a processed directory."""

    def __init__(self, d: Path):
        self.off = np.load(d / "tok_offsets.npy", mmap_mode="r")
        self.mjd0 = np.load(d / "tok_mjd0.npy", mmap_mode="r")
        self.dt = np.load(d / "tok_dt.npy", mmap_mode="r")
        self.flux = np.load(d / "tok_flux.npy", mmap_mode="r")
        self.err = np.load(d / "tok_fluxerr.npy", mmap_mode="r")
        self.bm = np.load(d / "tok_bandmask.npy", mmap_mode="r")

    def lc(self, g: int) -> LCArrays:
        a, b = int(self.off[g]), int(self.off[g + 1])
        band, clean, det = unpack_bandmask(self.bm[a:b])
        t = self.mjd0[g] + np.asarray(self.dt[a:b], np.float64)
        return LCArrays(t[clean], band[clean], np.asarray(self.flux[a:b], np.float32)[clean],
                        np.asarray(self.err[a:b], np.float32)[clean], det[clean])


def tf_tokens_len(lc: LCArrays, L: int):
    """:func:`tf_tokens` with a configurable length (``L == 80`` delegates to the original)."""
    if L == TF_LEN:
        return tf_tokens(lc)
    from decam_snia.features.normalization import crop_indices, lc_scale, time_anchor
    keep = crop_indices(lc.mjd, lc.flux, lc.fluxerr, L)
    mjd = np.asarray(lc.mjd, np.float64)[keep]
    flux = np.asarray(lc.flux, np.float64)[keep]
    err = np.asarray(lc.fluxerr, np.float64)[keep]
    n = len(keep)
    s0 = lc_scale(flux, err, "cosmo_quantile")
    t0 = time_anchor(mjd, flux, err)
    tok = np.zeros((L, TF_CH), np.float32)
    dt = np.zeros(L, np.float32)
    band = np.full(L, 4, np.uint8)
    tok[:n, 0], tok[:n, 1] = flux / s0, err / s0
    tok[:n, 2] = np.asarray(lc.clean, np.float32)[keep]
    tok[:n, 3] = np.asarray(lc.detect, np.float32)[keep]
    dt[:n] = mjd - t0
    band[:n] = np.asarray(lc.band, np.int64)[keep]
    return tok, dt, band, n, float(s0), float(t0)


class _Lazy:
    """Array-like whose rows are produced on demand (supports ``x[int_array]``, ``x[a:b]``, ``np.asarray(x)``)."""

    def __init__(self, n: int, row_shape: tuple, dtype, fn):
        self.shape = (n, *row_shape)
        self.dtype = np.dtype(dtype)
        self._fn = fn                      # fn(local_idx: np.ndarray) -> np.ndarray [len, *row_shape]

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows, rest = key[0], key[1:]
            return self[rows][(slice(None), *rest)]
        if isinstance(key, slice):
            key = np.arange(self.shape[0])[key]
        idx = np.asarray(key, np.int64)
        scalar = idx.ndim == 0
        out = np.asarray(self._fn(np.atleast_1d(idx)), self.dtype)
        return out[0] if scalar else out

    def __array__(self, dtype=None, copy=None):
        out = self[np.arange(self.shape[0])]
        return out if dtype is None else out.astype(dtype)


class _TokenCrop:
    """Shared cache so the five ``tf_*`` arrays requested with the same index set are computed once."""

    def __init__(self, store: TokenStore, rows: np.ndarray, L: int):
        self.store, self.rows, self.L = store, rows, L
        self._key, self._val = None, None

    def get(self, idx: np.ndarray) -> dict:
        key = (len(idx), idx.tobytes()[:64], int(idx.sum()) if len(idx) else 0)
        if key != self._key:
            tok = np.zeros((len(idx), self.L, TF_CH), np.float16)
            dt = np.zeros((len(idx), self.L), np.float32)
            band = np.full((len(idx), self.L), 4, np.uint8)
            ln = np.zeros(len(idx), np.int64)
            s0 = np.zeros(len(idx), np.float32)
            with np.errstate(all="ignore"):
                for j, i in enumerate(idx):
                    t, d, b, n, s, _ = tf_tokens_len(self.store.lc(int(self.rows[i])), self.L)
                    tok[j], dt[j], band[j], ln[j], s0[j] = t, d, b, n, s
            self._key, self._val = key, {"tf_tokens": tok, "tf_dt": dt, "tf_band": band,
                                         "tf_len": ln.astype(np.uint8 if self.L < 256 else np.int32), "tf_s0": s0}
        return self._val


def _array_set(d: Path, rows: np.ndarray, cat_rows: pd.DataFrame | None, tf_len: int, hostz_policy: str,
               hostz_kw: dict) -> dict:
    store = TokenStore(d)
    n = len(rows)
    out = {}

    def mapped(name):
        mm = np.load(d / f"{name}.npy", mmap_mode="r")
        return _Lazy(n, mm.shape[1:], mm.dtype, lambda idx, mm=mm: mm[rows[idx]])

    for name in ("gp_grid", "aux_targets", "snn_lens"):
        if (d / f"{name}.npy").exists():
            out[name] = mapped(name)
    if cat_rows is not None and hostz_policy != "stored":
        hz = hostz_inputs(cat_rows, hostz_policy, **hostz_kw).astype(np.float32)
        out["hostz"] = _Lazy(n, (4,), np.float32, lambda idx: hz[idx])
    else:
        out["hostz"] = mapped("hostz")
    if (d / "snn_steps.npy").exists():
        out["snn_steps"] = mapped("snn_steps")
    else:
        def snn_fn(idx):
            X = np.zeros((len(idx), SNN_STEPS, SNN_DIM), np.float16)
            with np.errstate(all="ignore"):
                for j, i in enumerate(idx):
                    X[j] = snn_steps(store.lc(int(rows[i])))[0]
            return X
        out["snn_steps"] = _Lazy(n, (SNN_STEPS, SNN_DIM), np.float16, snn_fn)
    if (d / "tab_feats.npy").exists():
        out["tab_feats"] = mapped("tab_feats")
    else:
        from decam_snia.features.tabular_features import tabular_features
        from decam_snia.features.zenodo_gpu import TAB_FEATURE_NAMES, gp_summary_features
        grid = np.load(d / "gp_grid.npy", mmap_mode="r")

        def tab_fn(idx):
            T = np.zeros((len(idx), len(TAB_FEATURE_NAMES)), np.float32)
            with np.errstate(all="ignore"):
                for j, i in enumerate(idx):
                    T[j, :28] = tabular_features(store.lc(int(rows[i])))
                T[:, 28:] = gp_summary_features(np.asarray(grid[rows[idx]], np.float16).astype(np.float32))
            return T
        out["tab_feats"] = _Lazy(n, (len(TAB_FEATURE_NAMES),), np.float32, tab_fn)
    if tf_len == TF_LEN and (d / "tf_tokens.npy").exists():
        for name in ("tf_tokens", "tf_dt", "tf_band", "tf_len", "tf_s0"):
            out[name] = mapped(name)
    else:
        crop = _TokenCrop(store, rows, tf_len)
        shapes = {"tf_tokens": ((tf_len, TF_CH), np.float16), "tf_dt": ((tf_len,), np.float32),
                  "tf_band": ((tf_len,), np.uint8), "tf_len": ((), np.uint8 if tf_len < 256 else np.int32),
                  "tf_s0": ((), np.float32)}
        for name, (shp, dt_) in shapes.items():
            out[name] = _Lazy(n, shp, dt_, lambda idx, name=name: crop.get(idx)[name])
    return out


class SnanaZData:
    """Drop-in replacement for ``train_zenodo_3265189.ZData`` reading a processed SNANA sim directory."""

    SIM_ARRAYS = SIM_ARRAYS

    def __init__(self, proc_dir, splits=("train",), class3_policy: str = "ia_ii_rest", tf_len: int = TF_LEN,
                 hostz_policy: str = "as_simulated", hostz_kw: dict | None = None, max_rows: int | None = None,
                 seed: int = 0):
        d = Path(proc_dir)
        cat = pd.read_parquet(d / "catalog.parquet")
        sel = cat["split_sim"].astype(str).isin(splits).to_numpy() & (cat["class_multi"].to_numpy() >= 0)
        rows = np.flatnonzero(sel)
        if max_rows is not None and len(rows) > max_rows:
            rows = np.sort(np.random.default_rng(seed).choice(rows, max_rows, replace=False))
        self.rows = rows
        c = cat.iloc[rows].reset_index(drop=True)
        cm = c["class_multi"].to_numpy(np.int64)
        if class3_policy != "ia_ii_rest":
            raise ValueError("only class3_policy='ia_ii_rest' is implemented")
        c3 = np.where(cm == CLASS_INDEX["Ia"], 0, np.where(cm == CLASS_INDEX["CC_II"], 1, 2))
        c = c.assign(y=c["binary_ia"].astype(np.int64), class3=c3, sntype=c["snana_sntype"])
        keep = ["uid", "sntype", "y", "class3", "subtype", "cv_fold", "es_holdout", "class_name", "split_sim"]
        self.cat = c[keep + [x for x in ("speclike_accept",) if x in c]]
        self.N = len(c)
        self.y = c["y"].to_numpy(np.int64)
        self.c3 = c3.astype(np.int64)
        self.fold = c["cv_fold"].to_numpy(np.int64)
        self.es = c["es_holdout"].to_numpy(bool)
        self.mm = _array_set(d, rows, c, tf_len, hostz_policy, hostz_kw or {})
        rd = d / "real_des"
        if (rd / "catalog.parquet").exists():
            self.rcat = pd.read_parquet(rd / "catalog.parquet")
            self.n_real = len(self.rcat)
            real = _array_set(rd, np.arange(self.n_real), None, tf_len, "stored", {})
            self.real = {k: np.asarray(v) for k, v in real.items()}   # small: materialize like ZData
        else:                                                           # built with --no-real
            self.rcat, self.n_real, self.real = pd.DataFrame(), 0, {}

    def split(self, k: int):
        other = self.fold != k
        return (np.flatnonzero(other & ~self.es), np.flatnonzero(other & self.es), np.flatnonzero(self.fold == k))

    def sim(self, names, extra=None):
        d = {n: self.mm[n] for n in names}
        return d | (extra or {})

    def realset(self, names):
        return {n: self.real[n] for n in names}
