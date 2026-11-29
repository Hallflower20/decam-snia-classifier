#!/usr/bin/env python
"""Build contiguous memmap caches + a stratified 5-fold catalog for the Zenodo 3265189 DES simulations.

Inputs : ``data/raw/zenodo_3265189/DES_{Ia,NONIa}-00XX_{HEAD,PHOT}.FITS.gz`` (see ``download_zenodo_3265189.py``)
Outputs: ``data/processed/zenodo_3265189/`` (never touches any other processed file)

* ``catalog.parquet`` – ``uid`` (globally unique), ``raw_snid``, ``shard_kind``, ``shard_num``, ``row_idx``,
  ``sntype``, ``y`` (1 = Ia), ``class3`` (0 Ia / 1 CC_II / 2 CC_Ibc), ``subtype``, ``n_clean``, ``cv_fold``
  (``StratifiedKFold(5, shuffle=True, random_state=42)`` on ``sntype``) and ``es_holdout`` (deterministic
  5% flag; for fold ``k`` the early-stopping / calibration rows are ``cv_fold != k & es_holdout``).
* ``snn_steps.npy`` f16 ``[N, 64, 13]`` (raw Δt in ch 8) + ``snn_lens.npy`` u8 ``[N]``
* ``hostz.npy`` f32 ``[N, 4]`` (hostgal_specz, hostgal_specz_err, missing, 10·mwebv)
* ``tf_tokens.npy`` f16 ``[N, 80, 4]`` (flux/s0, fluxerr/s0, clean, detect) + ``tf_dt.npy`` f32 ``[N, 80]``
  + ``tf_band.npy`` u8 ``[N, 80]`` + ``tf_len.npy`` u8 ``[N]`` + ``tf_s0.npy`` f32 + ``tf_t0.npy`` f64
* ``gp_grid.npy`` f16 ``[N, 10, 65]`` (models see the central 61 phases −30…+90 d; ±2-index margin = jitter/TTA)
* ``aux_targets.npy`` f32 ``[N, 8]`` raw Stage-2 sim targets (NaN = invalid; standardized per fold)
* ``tab_feats.npy`` f32 ``[N, 101]`` = 28 tabular (incl. the 12 ``g_obs``) + 73 GP-grid summary features
* ``real_des/`` – the identical arrays for the 508 Track A spectroscopic + 59 ``SNIa?`` real DES objects
* ``meta.json``

    OMP_NUM_THREADS=1 .venv/bin/python scripts/build_zenodo_3265189.py [--workers 18]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decam_snia.data.zenodo_3265189 import (  # noqa: E402
    AUX_NAMES,
    HOSTZ_NAMES,
    KINDS,
    N_SHARDS,
    SNN_DIM,
    SNN_STEPS,
    TF_CH,
    TF_LEN,
    LCArrays,
    _limit_threads,
    featurize_many,
    hostz_block,
    process_shard,
)
from decam_snia.features.physics_features import GRID_CHANNELS, GRID_PHASES  # noqa: E402
from decam_snia.features.zenodo_gpu import TAB_FEATURE_NAMES, gp_summary_features  # noqa: E402

RAW = ROOT / "data" / "raw" / "zenodo_3265189"
OUT = ROOT / "data" / "processed" / "zenodo_3265189"
REAL_PROCESSED = ROOT / "data" / "processed"
ES_FRAC = 0.05

ARRAYS = {  # name -> (shard key, dtype, per-row shape)
    "snn_steps": ("snn", np.float16, (SNN_STEPS, SNN_DIM)),
    "snn_lens": ("snn_len", np.uint8, ()),
    "hostz": ("hostz", np.float32, (4,)),
    "tf_tokens": ("tok", np.float16, (TF_LEN, TF_CH)),
    "tf_dt": ("tok_dt", np.float32, (TF_LEN,)),
    "tf_band": ("tok_band", np.uint8, (TF_LEN,)),
    "tf_len": ("tok_len", np.uint8, ()),
    "tf_s0": ("tok_s0", np.float32, ()),
    "tf_t0": ("tok_t0", np.float64, ()),
    "gp_grid": ("grid", np.float16, (len(GRID_CHANNELS), len(GRID_PHASES))),
    "aux_targets": ("aux", np.float32, (len(AUX_NAMES),)),
}


def _open(path: Path, dtype, shape):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def build_sims(workers: int) -> dict:
    tmp = OUT / "shards"
    tmp.mkdir(parents=True, exist_ok=True)
    jobs = [(str(RAW), str(tmp), kind, num) for kind in KINDS for num in range(1, N_SHARDS + 1)]
    missing = [j for j in jobs if not (RAW / f"DES_{j[2]}-{j[3]:04d}_PHOT.FITS.gz").exists()
               or not (RAW / f"DES_{j[2]}-{j[3]:04d}_HEAD.FITS.gz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} shards missing in {RAW}; run scripts/download_zenodo_3265189.py first")
    t0 = time.time()
    stats = []
    with ProcessPoolExecutor(workers, initializer=_limit_threads) as ex:
        futs = [ex.submit(process_shard, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            stats.append(r)
            print(f"[{i:2d}/{len(jobs)}] {r['kind']:5s}-{r['num']:04d} head={r['n_head']:6d} valid={r['n_valid']:6d} "
                  f"{r['seconds']:5.0f}s  (elapsed {time.time() - t0:5.0f}s)", flush=True)
    t_feat = time.time() - t0

    order = [(k, n) for k in KINDS for n in range(1, N_SHARDS + 1)]
    counts = {(s["kind"], s["num"]): s["n_valid"] for s in stats}
    N = int(sum(counts.values()))
    print(f"total valid light curves N = {N}", flush=True)
    mm = {name: _open(OUT / f"{name}.npy", dt, (N, *shp)) for name, (_, dt, shp) in ARRAYS.items()}
    tab = _open(OUT / "tab_feats.npy", np.float32, (N, len(TAB_FEATURE_NAMES)))
    cats = []
    a = 0
    for kind, num in order:
        z = np.load(tmp / f"{kind}_{num:04d}.npz", allow_pickle=False)
        n = len(z["row_idx"])
        sl = slice(a, a + n)
        for name, (key, _, _) in ARRAYS.items():
            mm[name][sl] = z[key]
        tab[sl, :28] = z["tab"]
        tab[sl, 28:] = gp_summary_features(z["grid"].astype(np.float32))
        flag = 0 if kind == "Ia" else 1
        cats.append(pd.DataFrame({
            "uid": np.int64(flag) * 100_000_000 + np.int64(num) * 1_000_000 + z["row_idx"].astype(np.int64),
            "raw_snid": z["raw_snid"].astype(str), "shard_kind": kind, "shard_num": np.int16(num),
            "row_idx": z["row_idx"].astype(np.int32), "sntype": z["sntype"].astype(np.int16),
            "y": z["y"].astype(np.int8), "class3": z["class3"].astype(np.int8), "subtype": z["subtype"].astype(str),
            "n_clean": z["n_clean"].astype(np.int16), "snn_len": z["snn_len"], "tf_len": z["tok_len"],
            "redshift_final": z["redshift_final"].astype(np.float32),
            "sim_redshift_cmb": z["sim_redshift_cmb"].astype(np.float32),
            "hostz_missing": z["hostz"][:, 2].astype(np.int8),
        }))
        a += n
    assert a == N
    for v in list(mm.values()) + [tab]:
        v.flush()
    cat = pd.concat(cats, ignore_index=True)
    assert cat["uid"].is_unique, "uid collision"

    from sklearn.model_selection import StratifiedKFold
    folds = np.full(N, -1, np.int8)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for k, (_, te) in enumerate(skf.split(np.zeros(N), cat["sntype"].to_numpy())):
        folds[te] = k
    assert (folds >= 0).all()
    cat["cv_fold"] = folds
    cat["es_u"] = np.random.default_rng(20193265).random(N).astype(np.float32)
    cat["es_holdout"] = cat["es_u"] < ES_FRAC
    cat.to_parquet(OUT / "catalog.parquet", index=False)
    return {"N": N, "feature_seconds": round(t_feat, 1), "shards": sorted(stats, key=lambda s: (s["kind"], s["num"])),
            "n_head_total": int(sum(s["n_head"] for s in stats))}


def build_real() -> dict:
    """Identical arrays for the real DES Track A spectroscopic (508) + SNIa? (59) objects (read-only inputs)."""
    from decam_snia.data.store import LightCurveStore
    from decam_snia.data.tracks import ambiguous_snia_frame, spec_mask

    cat = pd.read_parquet(REAL_PROCESSED / "catalog.parquet")
    rows = cat[spec_mask(cat) | ((cat["sntype"] == 101) & cat["has_valid_lc"])].copy()
    rows["is_track_a"] = spec_mask(rows).to_numpy()
    rows["is_snia_q"] = rows["snid"].isin(ambiguous_snia_frame(cat)["snid"]).to_numpy()
    rows["y"] = np.where(rows["is_track_a"], rows["is_spec_ia"].astype(int), -1)
    rows = rows.reset_index(drop=True)
    store = LightCurveStore.from_path(REAL_PROCESSED / "sequences_cache.pt")
    lcs = [store.get(int(s)) for s in rows["snid"]]
    F = featurize_many([LCArrays(l.mjd, l.band, l.flux, l.fluxerr, l.detect, l.clean) for l in lcs])
    F["hostz"] = hostz_block(rows["hostgal_specz"], rows["hostgal_specz_err"], rows["mwebv"])
    F["aux"] = np.full((len(rows), len(AUX_NAMES)), np.nan, np.float32)
    d = OUT / "real_des"
    d.mkdir(parents=True, exist_ok=True)
    for name, (key, dt, _) in ARRAYS.items():
        np.save(d / f"{name}.npy", np.asarray(F[key]).astype(dt))
    T = np.concatenate([F["tab"], gp_summary_features(F["grid"].astype(np.float16).astype(np.float32))], 1)
    np.save(d / "tab_feats.npy", T.astype(np.float32))
    # consistency with the existing (read-only) real-DES GP grid cache
    g = np.load(REAL_PROCESSED / "gp_grid_cache.npz")
    pos = {int(s): i for i, s in enumerate(g["ids"])}
    have = [i for i, s in enumerate(rows["snid"]) if int(s) in pos]
    diff = float(np.abs(F["grid"][have] - g["grid"][[pos[int(rows['snid'][i])] for i in have]]).max()) if have else None
    keep = ["snid", "split", "cv_fold", "y", "is_track_a", "is_snia_q", "sntype", "spec_subtype", "spec_subtype_group",
            "is_spec_ia", "is_spec_non_ia", "is_spec_non_ia_strict", "is_ambiguous_spec", "prob_snn_main",
            "field_tier", "hostgal_specz", "hostgal_specz_err", "mwebv", "nobs_clean"]
    rows[keep].to_parquet(d / "catalog.parquet", index=False)
    return {"n_rows": len(rows), "n_track_a": int(rows["is_track_a"].sum()), "n_snia_q": int(rows["is_snia_q"].sum()),
            "gp_grid_max_abs_diff_vs_gp_grid_cache": diff, "n_compared": len(have)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--keep-shards", action="store_true", help="keep the per-shard temporary npz files")
    ap.add_argument("--real-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = json.loads((OUT / "meta.json").read_text()) if (OUT / "meta.json").exists() else {}
    if not args.real_only:
        meta["sims"] = build_sims(args.workers)
    meta["real_des"] = build_real()
    meta.update({
        "record_id": "3265189", "built_seconds": round(time.time() - t0, 1), "es_frac": ES_FRAC,
        "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on sntype",
        "arrays": {n: {"dtype": np.dtype(dt).name, "row_shape": list(s)} for n, (_, dt, s) in ARRAYS.items()}
        | {"tab_feats": {"dtype": "float32", "row_shape": [len(TAB_FEATURE_NAMES)]}},
        "snn_channels": ["f_g", "f_r", "f_i", "f_z", "s_g", "s_r", "s_i", "s_z", "dt_raw", "o_g", "o_r", "o_i", "o_z"],
        "tf_channels": ["flux_over_s0", "fluxerr_over_s0", "clean", "detect"],
        "grid_channels": list(GRID_CHANNELS), "grid_phases": GRID_PHASES.tolist(), "aux_names": list(AUX_NAMES),
        "hostz_names": list(HOSTZ_NAMES), "tab_feature_names": list(TAB_FEATURE_NAMES),
    })
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    if not args.real_only and not args.keep_shards:
        shutil.rmtree(OUT / "shards", ignore_errors=True)
    print(json.dumps({k: v for k, v in meta.items() if k in ("built_seconds", "real_des")}
                     | {"N": meta.get("sims", {}).get("N")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
