"""Zenodo 3265189 (SuperNNova DES simulations; Möller & de Boissière 2020) parsing + per-LC featurization.

The record holds 42 ``DES_Ia-XXXX`` and 42 ``DES_NONIa-XXXX`` SNANA ``HEAD``/``PHOT`` FITS pairs plus a
``FITOPT000.FITRES`` table (~1.98M simulated light curves). Schema differences vs. the real DES-SN5YR
release that this module handles explicitly:

* ``SNID`` strings are **reused** across the ``Ia`` and ``NONIa`` shards → globally unique
  ``uid = kind_flag * 1e8 + shard_num * 1e6 + row_idx`` (``kind_flag = 0`` for Ia, ``1`` for NONIa).
* ``SNTYPE`` is the *simulated* type: ``101`` is a **normal SN Ia** (not the real-data ``SNIa?`` code),
  ``120-123`` are Type II (IIP / IIn / IIL1 / IIL2) and ``132-133`` Type Ibc (Ib / Ic).
* The band column is ``FLT`` (``'g' 'r' 'i' 'z'``; ``'-'`` on the ``MJD == -777`` sentinel rows).

Every per-LC transform reuses the project featurizers (``pivot_nightly`` / ``lc_scale`` / ``scale_flux``,
``crop_indices`` / ``time_anchor``, :func:`~decam_snia.features.physics_features.gp_grid`,
:func:`~decam_snia.features.tabular_features.tabular_features`) so simulated and real DES light curves
get bit-identical input definitions. Fold-dependent statistics (``LogDtScaler``, ``g_obs`` scaler,
aux-target moments) are *not* applied here: raw ``Δt`` / raw ``g_obs`` / raw aux targets are stored and
standardized inside each training fold.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from decam_snia.features.normalization import crop_indices, lc_scale, scale_flux, time_anchor
from decam_snia.features.supernnova_features import _crop_steps, pivot_nightly

RECORD_ID = "3265189"
N_SHARDS = 42
KINDS = ("Ia", "NONIa")
PHOTFLAG_REJECT_MASK = 1016
PHOTFLAG_DETECT = 4096
SENTINEL_MJD = -777.0
MAX_ABS_FLUXCAL = 1e6
MIN_CLEAN_EPOCHS = 4
BAND_TO_ID = {"g": 0, "r": 1, "i": 2, "z": 3}

#: SNTYPE → (binary y, class3, subtype name). 101 is a *normal SN Ia* in these simulations.
SNTYPE_MAP: dict[int, tuple[int, int, str]] = {
    101: (1, 0, "Ia"),
    120: (0, 1, "IIP"), 121: (0, 1, "IIn"), 122: (0, 1, "IIL1"), 123: (0, 1, "IIL2"),
    132: (0, 2, "Ib"), 133: (0, 2, "Ic"),
}
CLASS3_NAMES = ("Ia", "CC_II", "CC_Ibc")

# cache geometry
SNN_STEPS = 64
SNN_DIM = 13          # [f_g..f_z, σ_g..σ_z, raw Δt (ch 8), o_g..o_z]
SNN_DT_CH = 8
TF_LEN = 80
TF_CH = 4             # [flux / s0, fluxerr / s0, clean, detect]; Δt (float32) and band stored separately
AUX_NAMES = ("sim_redshift_cmb", "sim_abs_peakmag_g", "sim_abs_peakmag_r", "sim_abs_peakmag_i",
             "sim_abs_peakmag_z", "sim_av", "sim_salt2x1", "sim_salt2c")
HOSTZ_NAMES = ("hostgal_specz", "hostgal_specz_err", "hostz_missing", "mwebv")


def make_uid(kind: str, shard_num: int, row_idx) -> np.ndarray:
    """Globally unique int64 id: ``(0 if Ia else 1) * 1e8 + shard_num * 1e6 + row_idx``."""
    flag = 0 if kind == "Ia" else 1
    r = np.asarray(row_idx, np.int64)
    if (r >= 1_000_000).any() or not (1 <= shard_num <= 99):
        raise ValueError("row_idx must be < 1e6 and 1 <= shard_num <= 99")
    return np.int64(flag) * 100_000_000 + np.int64(shard_num) * 1_000_000 + r


def map_sntype(sntype) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized SNTYPE → ``(known, y, class3, subtype)``; unknown codes get ``known = False``."""
    s = np.asarray(sntype, np.int64)
    known = np.isin(s, list(SNTYPE_MAP))
    y = np.full(len(s), -1, np.int64)
    c3 = np.full(len(s), -1, np.int64)
    sub = np.full(len(s), "", dtype=object)
    for code, (yy, cc, name) in SNTYPE_MAP.items():
        m = s == code
        y[m], c3[m], sub[m] = yy, cc, name
    return known, y, c3, sub


def shard_files(raw_dir: Path, kind: str, num: int) -> tuple[Path, Path]:
    stem = f"DES_{kind}-{num:04d}"
    return raw_dir / f"{stem}_HEAD.FITS.gz", raw_dir / f"{stem}_PHOT.FITS.gz"


# --------------------------------------------------------------------------------------------
# Per-light-curve featurization (shared by simulations and real DES)
# --------------------------------------------------------------------------------------------
@dataclass
class LCArrays:
    mjd: np.ndarray
    band: np.ndarray
    flux: np.ndarray
    fluxerr: np.ndarray
    detect: np.ndarray
    clean: np.ndarray | None = None

    def __post_init__(self):
        if self.clean is None:
            self.clean = np.ones(len(self.mjd), np.float32)

    def __len__(self):
        return len(self.mjd)


def snn_steps(lc: LCArrays) -> tuple[np.ndarray, int]:
    """SuperNNova nightly pivot (``Δt <= 0.1 d``, min-σ tie-break) → ``[SNN_STEPS, 13]`` with
    ``cosmo_quantile`` fluxes and the **raw** ``Δt`` in channel 8 (LogDtScaler is fit per fold)."""
    p = pivot_nightly(lc.mjd, lc.band, lc.flux, lc.fluxerr, 0.1)
    p = _crop_steps(p, SNN_STEPS)
    m = p.obs > 0
    s = lc_scale(p.flux[m], p.err[m], "cosmo_quantile") if m.any() else 1.0
    fn, en = scale_flux(p.flux, p.err, s)
    fn = np.where(m, fn, 0.0)
    en = np.where(m, en, 0.0)
    X = np.zeros((SNN_STEPS, SNN_DIM), np.float32)
    S = len(p.t)
    X[:S] = np.concatenate([fn, en, p.dt[:, None], p.obs], axis=1)
    return X, S


def tf_tokens(lc: LCArrays) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float]:
    """``TF_LEN`` epochs closest to the highest-S/N epoch (``crop_indices``), stored scale-free.

    Returns ``(tok [TF_LEN, 4], dt [TF_LEN] float32, band [TF_LEN] uint8, n, s0, t0)`` where
    ``tok = [flux/s0, fluxerr/s0, clean, detect]``, ``s0 = lc_scale(all cropped)`` and ``dt = mjd - t0``
    with ``t0 = time_anchor(all cropped)``. :func:`decam_snia.features.zenodo_gpu.gpu_tokenize` rebuilds the
    exact :func:`~decam_snia.features.normalization.tokenize` features (optionally from an unmasked subset).
    """
    keep = crop_indices(lc.mjd, lc.flux, lc.fluxerr, TF_LEN)
    mjd = np.asarray(lc.mjd, np.float64)[keep]
    flux = np.asarray(lc.flux, np.float64)[keep]
    err = np.asarray(lc.fluxerr, np.float64)[keep]
    n = len(keep)
    s0 = lc_scale(flux, err, "cosmo_quantile")
    t0 = time_anchor(mjd, flux, err)
    tok = np.zeros((TF_LEN, TF_CH), np.float32)
    dt = np.zeros(TF_LEN, np.float32)
    band = np.full(TF_LEN, 4, np.uint8)
    tok[:n, 0] = flux / s0
    tok[:n, 1] = err / s0
    tok[:n, 2] = np.asarray(lc.clean, np.float32)[keep]
    tok[:n, 3] = np.asarray(lc.detect, np.float32)[keep]
    dt[:n] = mjd - t0
    band[:n] = np.asarray(lc.band, np.int64)[keep]
    return tok, dt, band, n, float(s0), float(t0)


def featurize_lc(lc: LCArrays) -> dict:
    """All per-LC caches for one light curve (SNN steps, TF tokens, GP grid, 28 tabular features)."""
    from decam_snia.features.physics_features import gp_grid
    from decam_snia.features.tabular_features import tabular_features

    with np.errstate(all="ignore"):
        X, S = snn_steps(lc)
        tok, dt, band, n, s0, t0 = tf_tokens(lc)
        G = gp_grid(lc.mjd, lc.band, lc.flux, lc.fluxerr)
        T = tabular_features(lc)
    return {"snn": X, "snn_len": S, "tok": tok, "tok_dt": dt, "tok_band": band, "tok_len": n, "tok_s0": s0,
            "tok_t0": t0, "grid": G, "tab": T}


def featurize_many(lcs) -> dict:
    rows = [featurize_lc(lc) for lc in lcs]
    out = {}
    for k in rows[0]:
        out[k] = np.stack([r[k] for r in rows]) if np.ndim(rows[0][k]) else np.asarray([r[k] for r in rows])
    return out


# --------------------------------------------------------------------------------------------
# Shard parsing
# --------------------------------------------------------------------------------------------
def _limit_threads():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:  # pragma: no cover
        pass


def _col(d, name, n, dtype=np.float64):
    return np.asarray(d[name], dtype) if name in d.columns.names else np.full(n, np.nan)


def read_head_arrays(path: Path) -> dict:
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        n = len(d)
        out = {
            "raw_snid": np.char.strip(np.asarray(d["SNID"]).astype(str)),
            "sntype": np.asarray(d["SNTYPE"], np.int64),
            "ptrobs_min": np.asarray(d["PTROBS_MIN"], np.int64),
            "ptrobs_max": np.asarray(d["PTROBS_MAX"], np.int64),
            "hostgal_specz": _col(d, "HOSTGAL_SPECZ", n),
            "hostgal_specz_err": _col(d, "HOSTGAL_SPECZ_ERR", n),
            "mwebv": _col(d, "MWEBV", n),
            "redshift_final": _col(d, "REDSHIFT_FINAL", n),
            "peakmjd": _col(d, "PEAKMJD", n),
        }
        for c in ("SIM_REDSHIFT_CMB", "SIM_DLMU", "SIM_AV", "SIM_SALT2x1", "SIM_SALT2c", "SIM_PEAKMAG_g",
                  "SIM_PEAKMAG_r", "SIM_PEAKMAG_i", "SIM_PEAKMAG_z", "SIM_TYPE_INDEX", "SIM_TEMPLATE_INDEX"):
            out[c.lower()] = _col(d, c, n)
    return out


def aux_raw(H: dict) -> np.ndarray:
    """``[n, 8]`` raw Stage-2 targets (:data:`AUX_NAMES`) with NaN where invalid (as Round 3 ``_valid_mask``)."""
    n = len(H["sntype"])
    A = np.full((n, len(AUX_NAMES)), np.nan, np.float32)
    z = H["sim_redshift_cmb"]
    ok = np.isfinite(z) & (z > 0) & (z < 3)
    A[ok, 0] = z[ok]
    dl = H["sim_dlmu"]
    for j, b in enumerate("griz"):
        pm = H[f"sim_peakmag_{b}"]
        am = pm - dl
        ok = np.isfinite(pm) & (pm > 5) & (pm < 40) & np.isfinite(dl) & (dl > 20) & np.isfinite(am) & (am > -25) \
            & (am < -5)
        A[ok, 1 + j] = am[ok]
    av = H["sim_av"]
    ok = np.isfinite(av) & (av >= 0) & (av < 10)
    A[ok, 5] = av[ok]
    x1, c = H["sim_salt2x1"], H["sim_salt2c"]
    ok = np.isfinite(x1) & (np.abs(x1) < 6) & (H["sntype"] == 101)
    A[ok, 6] = x1[ok]
    ok = np.isfinite(c) & (c > -1) & (c < 2) & (H["sntype"] == 101)
    A[ok, 7] = c[ok]
    return A


def hostz_block(z, z_err, mwebv) -> np.ndarray:
    """``[n, 4]`` (hostgal_specz, hostgal_specz_err, missing, 10·mwebv) exactly as
    :func:`~decam_snia.features.supernnova_features.host_context` (missing → -1 + indicator)."""
    z = np.asarray(z, np.float64)
    ze = np.asarray(z_err, np.float64)
    mw = np.asarray(mwebv, np.float64)
    miss = ~np.isfinite(z) | (z <= 0)          # SNANA writes -9 for "no host spec-z"
    z = np.where(miss, -1.0, z)
    ze = np.where(miss | ~np.isfinite(ze) | (ze < 0), -1.0, ze)
    mw = np.where(np.isfinite(mw) & (mw >= 0), mw * 10.0, -1.0)
    return np.stack([z, ze, miss.astype(float), mw], 1).astype(np.float32)


def process_shard(args) -> dict:
    """Parse + clean + featurize one ``(kind, num)`` shard; writes ``<tmp_dir>/<kind>_<num>.npz``."""
    raw_dir, tmp_dir, kind, num = args
    _limit_threads()
    import time

    from astropy.io import fits
    t0 = time.time()
    raw_dir, tmp_dir = Path(raw_dir), Path(tmp_dir)
    out_path = tmp_dir / f"{kind}_{num:04d}.npz"
    if out_path.exists():
        z = np.load(out_path, allow_pickle=False)
        return {"kind": kind, "num": num, "n_head": int(z["n_head"]), "n_valid": int(len(z["row_idx"])),
                "seconds": 0.0, "cached": True}
    hp, pp = shard_files(raw_dir, kind, num)
    H = read_head_arrays(hp)
    with fits.open(pp, memmap=False) as h:
        d = h[1].data
        mjd_all = np.asarray(d["MJD"], np.float64)
        flt_all = np.char.strip(np.asarray(d["FLT"]).astype(str))
        flag_all = np.asarray(d["PHOTFLAG"], np.int64)
        flux_all = np.asarray(d["FLUXCAL"], np.float64)
        err_all = np.asarray(d["FLUXCALERR"], np.float64)
    band_all = np.full(len(flt_all), -1, np.int64)
    for b, i in BAND_TO_ID.items():
        band_all[flt_all == b] = i
    n_head = len(H["sntype"])
    known, y, c3, sub = map_sntype(H["sntype"])
    rows, feats, nclean = [], [], []
    for r in range(n_head):
        if not known[r]:
            continue
        a, b = int(H["ptrobs_min"][r]) - 1, int(H["ptrobs_max"][r])
        mjd, band = mjd_all[a:b], band_all[a:b]
        flux, err, flag = flux_all[a:b], err_all[a:b], flag_all[a:b]
        with np.errstate(all="ignore"):
            ok = (mjd != SENTINEL_MJD) & (mjd > 0) & (band >= 0) & ((flag & PHOTFLAG_REJECT_MASK) == 0) & (err > 0) \
                & np.isfinite(mjd) & np.isfinite(flux) & np.isfinite(err) & (np.abs(flux) < MAX_ABS_FLUXCAL)
        if ok.sum() < MIN_CLEAN_EPOCHS:
            continue
        o = np.argsort(mjd[ok], kind="mergesort")
        lc = LCArrays(mjd[ok][o], band[ok][o], flux[ok][o].astype(np.float32), err[ok][o].astype(np.float32),
                      ((flag[ok][o] & PHOTFLAG_DETECT) > 0))
        feats.append(featurize_lc(lc))
        rows.append(r)
        nclean.append(int(ok.sum()))
    rows = np.asarray(rows, np.int64)
    F = {k: (np.stack([f[k] for f in feats]) if np.ndim(feats[0][k]) else np.asarray([f[k] for f in feats]))
         for k in feats[0]}
    A = aux_raw(H)[rows]
    Hz = hostz_block(H["hostgal_specz"][rows], H["hostgal_specz_err"][rows], H["mwebv"][rows])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.name + ".part.npz")
    np.savez(part, n_head=np.int64(n_head), row_idx=rows, raw_snid=H["raw_snid"][rows].astype("U16"),
             sntype=H["sntype"][rows], y=y[rows], class3=c3[rows], subtype=sub[rows].astype("U8"),
             n_clean=np.asarray(nclean, np.int64), aux=A, hostz=Hz,
             redshift_final=H["redshift_final"][rows], sim_redshift_cmb=H["sim_redshift_cmb"][rows],
             peakmjd=H["peakmjd"][rows],
             snn=F["snn"].astype(np.float16), snn_len=F["snn_len"].astype(np.uint8),
             tok=F["tok"].astype(np.float16), tok_dt=F["tok_dt"].astype(np.float32),
             tok_band=F["tok_band"].astype(np.uint8), tok_len=F["tok_len"].astype(np.uint8),
             tok_s0=F["tok_s0"].astype(np.float32), tok_t0=F["tok_t0"].astype(np.float64),
             grid=F["grid"].astype(np.float16), tab=F["tab"].astype(np.float32))
    os.replace(part, out_path)
    return {"kind": kind, "num": num, "n_head": n_head, "n_valid": int(len(rows)), "seconds": time.time() - t0,
            "cached": False}
