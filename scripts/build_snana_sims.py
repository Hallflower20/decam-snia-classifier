#!/usr/bin/env python
"""Ingest SNANA simulation products into contiguous memmaps + catalog + manifest (mirrors build_zenodo_3265189.py).

Inputs : every GENVERSION directory (``*_HEAD.FITS[.gz]`` + ``*_PHOT.FITS[.gz]`` + ``.README`` [+ ``.LIST``/``.DUMP``])
         below ``--sim-root`` (default ``$DATA/snana/SIMOUT``), labels from ``--label-map`` (default
         ``sims/snana/decam_v1/label_map.json`` if present) + each product README (never from SNTYPE).
Outputs: ``--out`` (default ``data/processed/snana_decam_v1/``); nothing else under data/processed is touched.

* ``catalog.parquet`` – one row per ingested LC: ``uid`` (unique across GENVERSIONs/models/rows), ``genversion``,
  ``model_prefix``, ``file_idx``, ``row_idx``, ``raw_snid``, ``split_sim``; truth: ``binary_ia`` (= ``y``),
  ``class_multi``/``class_name``, ``class3``, ``subtype``, ``gentype``, ``template_index``, ``template_sntype``,
  ``label_source``, ``sim_*``; observables: ``peakmjd``, ``mwebv``, ``hostgal_*`` (spec-z + photometric host imaging),
  ``mjd_trigger``...; per-LC window/noise summaries (``n_clean``, ``span``, ``n_season``, ``snr_max``...);
  ``tok_len``, ``cv_fold`` (StratifiedKFold(5) on class x z-bin within each split_sim; -1 = unresolved label),
  ``es_holdout`` (deterministic 5%).
* Full-LC CSR token store (no 80-token truncation): ``tok_offsets`` i64 [N+1], ``tok_dt`` f32 / ``tok_flux`` f32 /
  ``tok_fluxerr`` f32 / ``tok_bandmask`` u8 [E] (band | clean<<2 | detect<<3), ``tok_mjd0`` f64 [N], ``tok_s0`` f32 [N].
* Zenodo-compatible fixed caches from the full clean LC: ``snn_steps`` f16 [N,64,13], ``snn_lens`` u8, ``gp_grid`` f16
  [N,10,65], ``tab_feats`` f32 [N,101], ``hostz`` f32 [N,4], ``aux_targets`` f32 [N,8]; ``--legacy-tf80`` adds
  ``tf_tokens``/``tf_dt``/``tf_band``/``tf_len``/``tf_s0``/``tf_t0`` (the old 80-epoch crop).
* ``real_des/`` – identical arrays for real DES Track A + SNIa? objects (read-only inputs from data/processed).
* ``manifest.json`` (input SHA-256s, SNANA version/git SHA, SNDATA_ROOT version, seeds, counts, token-length
  distribution, bytes/LC) + ``meta.json`` (array schema) + ``label_map_resolved.json``.

Restartable: per-(file, row-chunk) shards in ``<out>/shards/`` are reused; ``--merge-only`` re-merges.

    OMP_NUM_THREADS=1 python scripts/build_snana_sims.py --workers 8
    python scripts/build_snana_sims.py --sim-root data/raw/simulations --out data/processed/snana_pip_d5yr_sim_v2 \
        --sample-tag pip_d5yr_sim_v2 --workers 8
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decam_snia.data.dataset import validate_feature_columns  # noqa: E402
from decam_snia.data.snana_sim import (  # noqa: E402
    AUX_NAMES,
    CLASS_NAMES,
    HEAD_NUMERIC,
    HOSTZ_NAMES,
    SNN_DIM,
    SNN_STEPS,
    SUMMARY_NAMES,
    TF_CH,
    TF_LEN,
    LabelMap,
    _limit_threads,
    assign_split_sim,
    build_label_map,
    discover_products,
    parse_genversion_tags,
    parse_readme,
    process_file,
    read_speclike_accept,
    stratified_folds,
)
from decam_snia.features.physics_features import GRID_CHANNELS, GRID_PHASES  # noqa: E402
from decam_snia.features.zenodo_gpu import TAB_FEATURE_NAMES, gp_summary_features  # noqa: E402

DATA_ROOT = Path(os.environ.get("DECAM_SIM_DATA", "/hildafs/projects/phy220048p/xhall/sn-classifier"))
DEFAULT_SIM_ROOT = DATA_ROOT / "snana" / "SIMOUT"
DEFAULT_OUT = ROOT / "data" / "processed" / "snana_decam_v1"
DEFAULT_LABEL_MAP = ROOT / "sims" / "snana" / "decam_v1" / "label_map.json"
DEFAULT_SIM_INPUTS = ROOT / "sims" / "snana" / "decam_v1"
DEFAULT_PHASE0B = DATA_ROOT / "snana" / "reports" / "phase0b.json"
REAL_PROCESSED = ROOT / "data" / "processed"
ES_FRAC = 0.05

FIXED = {  # name -> (shard key, dtype, row shape)
    "snn_steps": ("f__snn", np.float16, (SNN_STEPS, SNN_DIM)),
    "snn_lens": ("f__snn_len", np.uint8, ()),
    "gp_grid": ("f__grid", np.float16, (len(GRID_CHANNELS), len(GRID_PHASES))),
    "hostz": ("hostz", np.float32, (len(HOSTZ_NAMES),)),
    "aux_targets": ("aux", np.float32, (len(AUX_NAMES),)),
    "tok_mjd0": ("tok_mjd0", np.float64, ()),
    "tok_s0": ("tok_s0", np.float32, ()),
}
LEGACY = {
    "tf_tokens": ("f__tok", np.float16, (TF_LEN, TF_CH)),
    "tf_dt": ("f__tok_dt", np.float32, (TF_LEN,)),
    "tf_band": ("f__tok_band", np.uint8, (TF_LEN,)),
    "tf_len": ("f__tok_len", np.uint8, ()),
    "tf_s0": ("f__tok_s0_80", np.float32, ()),
    "tf_t0": ("f__tok_t0", np.float64, ()),
}
EPOCH = {"tok_dt": np.float32, "tok_flux": np.float32, "tok_fluxerr": np.float32, "tok_bandmask": np.uint8}
TRUTH_HEAD = {"SIM_REDSHIFT_CMB", "SIM_REDSHIFT_HOST", "SIM_DLMU", "SIM_PEAKMJD", "SIM_AV", "SIM_RV", "SIM_SALT2x1",
              "SIM_SALT2c", "SIM_SALT2mB", "SIM_PEAKMAG_g", "SIM_PEAKMAG_r", "SIM_PEAKMAG_i", "SIM_PEAKMAG_z",
              "SIM_HOSTLIB_GALID", "SIM_MODEL_INDEX", "SIM_NON1a", "SIM_LIBID", "SIM_MJD_EXPLODE"}


# --------------------------------------------------------------------------------------------- provenance
def sha256(path: Path, cache: dict) -> str:
    st = path.stat()
    key = f"{path}|{st.st_size}|{int(st.st_mtime)}"
    if key not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 22), b""):
                h.update(blk)
        cache[key] = h.hexdigest()
    return cache[key]


def snana_provenance() -> dict:
    out = {}
    sd = Path(os.environ.get("SNANA_DIR", DATA_ROOT / "snana" / "SNANA"))
    if (sd / ".git").exists():
        try:
            out["snana_git_sha"] = subprocess.run(["git", "-C", str(sd), "rev-parse", "HEAD"], capture_output=True,
                                                  text=True, timeout=20).stdout.strip() or None
            out["snana_git_describe"] = subprocess.run(["git", "-C", str(sd), "describe", "--tags", "--always"],
                                                       capture_output=True, text=True, timeout=20).stdout.strip() or None
        except Exception as e:  # pragma: no cover
            out["snana_git_error"] = repr(e)
    out["snana_dir"] = str(sd) if sd.exists() else None
    sr = Path(os.environ.get("SNDATA_ROOT", DATA_ROOT / "snana" / "SNDATA_ROOT"))
    if sr.exists():
        out["sndata_root"] = str(sr)
        out["sndata_root_resolved"] = str(sr.resolve())
        marks = sorted([p.name for p in sr.iterdir() if "VERSION" in p.name.upper() or p.name.upper().startswith("README")])[:5]
        out["sndata_root_markers"] = marks
        for m in marks:
            try:
                txt = (sr / m).read_text(errors="replace").strip().splitlines()
                if txt:
                    out.setdefault("sndata_root_version_line", txt[0][:200])
                    break
            except Exception:
                pass
        dl = DATA_ROOT / "snana" / "downloads"
        if dl.exists():
            out["sndata_root_tarballs"] = sorted(p.name for p in dl.glob("SNDATA_ROOT*"))
    return out


# --------------------------------------------------------------------------------------------- shards
def make_jobs(products, lm: LabelMap, shard_dir: Path, rows_per_shard: int, legacy: bool, with_grid: bool,
              chunks_per_job: int, assume_zp: float | None = None, speclike_accepted_only: bool = False,
              split_overrides: dict | None = None, log=print):
    """One job per (HEAD file, contiguous chunk range); large files are split so several workers share them
    (each worker fast-forwards the gzip PHOT stream once to its first chunk)."""
    from decam_snia.data.snana_sim import read_head_table

    jobs = []
    lmj = lm.to_json()
    for p in products:
        models = parse_readme(p.readme)["models"] if p.readme else {}
        keep = None
        if speclike_accepted_only and assign_split_sim(p.genversion, split_overrides) == "test_speclike":
            acc = read_speclike_accept(p.directory, p.genversion)
            if acc is None:
                raise SystemExit(f"--speclike-accepted-only: {p.genversion} has no {p.genversion}.SPECLIKE_ACCEPT.csv")
            keep = sorted(acc.index[acc["accept"] == 1])
        for f in p.files:
            mi = models.get(f.prefix) or (next(iter(models.values())) if len(models) == 1 else None)
            n = int(read_head_table(f.head, numeric=("PTROBS_MIN",), strings=(), extra_host=False)["_n"])
            nch = max(1, -(-n // rows_per_shard)) if n else 0
            base = {"genversion": p.genversion, "file_idx": f.file_idx, "head": f.head, "phot": f.phot,
                    "prefix": f.prefix, "shard_dir": str(shard_dir), "rows_per_shard": rows_per_shard,
                    "label_map": lmj, "legacy_tf80": legacy, "with_grid": with_grid, "n_head": n,
                    "assume_zp_fluxcal": assume_zp, "keep_snids": keep,
                    "expected_gentype": (mi.gentype if mi is not None else None)}
            for c0 in range(0, max(nch, 1), chunks_per_job):
                jobs.append(base | {"chunks": [c0, min(nch, c0 + chunks_per_job)]})
    return jobs


def run_jobs(jobs, workers: int, log) -> tuple[list, list]:
    stats, failures = [], []
    t0 = time.time()
    if workers <= 1:
        for i, j in enumerate(jobs, 1):
            try:
                r = process_file(j)
                stats.append(r)
                log(f"[{i}/{len(jobs)}] {r['genversion']} f{r['file_idx']:03d} head={r['n_head']} written={r['n_written']} "
                    f"{r['seconds']:.0f}s")
            except Exception as e:
                failures.append({"genversion": j["genversion"], "head": j["head"], "error": repr(e),
                                 "traceback": traceback.format_exc()})
                log(f"FAILED {j['head']}: {e!r}")
        return stats, failures
    with ProcessPoolExecutor(workers, initializer=_limit_threads) as ex:
        futs = {ex.submit(process_file, j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            try:
                r = f.result()
                stats.append(r)
                log(f"[{i}/{len(jobs)}] {r['genversion']} f{r['file_idx']:03d} head={r['n_head']} written={r['n_written']} "
                    f"{r['seconds']:.0f}s (elapsed {time.time() - t0:.0f}s){' cached' if r.get('cached') else ''}")
            except Exception as e:
                failures.append({"genversion": j["genversion"], "head": j["head"], "error": repr(e)})
                log(f"FAILED {j['head']}: {e!r}")
    return stats, failures


# --------------------------------------------------------------------------------------------- merge
def _open(path: Path, dtype, shape):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def merge(out: Path, shard_dir: Path, stats: list, products, split_overrides: dict, legacy: bool, log,
          skip=()) -> dict:
    by_gv = {p.genversion: p for p in products}
    files = {}
    for s in stats:  # several chunk-range jobs per file -> one entry per file
        files.setdefault((s["genversion"], s["file_idx"]), s)
    complete = [s for k, s in sorted(files.items()) if all((shard_dir / n).exists() for n in s["shards"])]
    incomplete = [s["head"] for k, s in sorted(files.items()) if s not in complete]
    shards = [(s, shard_dir / n) for s in complete for n in s["shards"]]
    # pass 1: sizes
    N, E = 0, 0
    sizes = []
    for s, path in shards:
        with np.load(path, allow_pickle=False) as z:
            k, e = len(z["uid"]), int(z["tok_offsets"][-1])
        sizes.append((k, e))
        N += k
        E += e
    log(f"merge: {len(shards)} shards from {len(complete)} files -> N={N} LCs, E={E} epochs")
    arrays = {k: v for k, v in (dict(FIXED) | (dict(LEGACY) if legacy else {})).items() if k not in skip}
    for k in skip:
        (out / f"{k}.npy").unlink(missing_ok=True)
    mm = {name: _open(out / f"{name}.npy", dt, (N, *shp)) for name, (_, dt, shp) in arrays.items()}
    write_tab = "tab_feats" not in skip
    if write_tab:
        tab = _open(out / "tab_feats.npy", np.float32, (N, len(TAB_FEATURE_NAMES)))
    else:
        (out / "tab_feats.npy").unlink(missing_ok=True)
    em = {name: _open(out / f"{name}.npy", dt, (E,)) for name, dt in EPOCH.items()}
    offsets = np.zeros(N + 1, np.int64)
    cats = []
    speclike, speclike_missing_rows, speclike_absent = {}, {}, []
    for s_ in complete:
        gv = s_["genversion"]
        if gv in speclike:
            continue
        acc = read_speclike_accept(by_gv[gv].directory, gv)
        if acc is not None:
            speclike[gv] = acc
        elif assign_split_sim(gv, split_overrides) == "test_speclike":
            speclike_absent.append(gv)
    if speclike_absent:
        log(f"WARNING: test_speclike products without SPECLIKE_ACCEPT.csv: {speclike_absent}")
    a, ea = 0, 0
    agg = {"n_short": 0, "n_sentinel_missing": 0, "n_head": 0, "n_filtered_speclike": 0}
    per_gv = {}
    bits, n_sane = np.zeros(17, np.int64), 0
    for (s, path), (k, e) in zip(shards, sizes):
        with np.load(path, allow_pickle=False) as z:
            agg["n_short"] += int(z["n_short"])
            agg["n_sentinel_missing"] += int(z["n_sentinel_missing"])
            agg["n_head"] += int(z["n_head_chunk"])
            g_ = per_gv.setdefault(s["genversion"], {"written": 0, "ingested": 0, "dropped_not_accepted": 0})
            g_["written"] += int(z["n_head_chunk"])
            g_["ingested"] += int(k)
            if "n_filtered_speclike" in z.files:
                agg["n_filtered_speclike"] += int(z["n_filtered_speclike"])
                g_["dropped_not_accepted"] += int(z["n_filtered_speclike"])
            if "photflag_bitcount" in z.files:
                bits += z["photflag_bitcount"]
                n_sane += int(z["n_sane_epochs"])
            if k == 0:
                continue
            sl = slice(a, a + k)
            for name, (key, _, _) in arrays.items():
                mm[name][sl] = z[key]
            if write_tab:
                tab[sl, :28] = z["f__tab"]
                tab[sl, 28:] = gp_summary_features(z["f__grid"].astype(np.float16).astype(np.float32))
            for name in EPOCH:
                em[name][ea:ea + e] = z[name]
            offsets[a + 1:a + k + 1] = ea + z["tok_offsets"][1:]
            gv = s["genversion"]
            d = {"uid": z["uid"], "genversion": gv, "model_prefix": next((f.prefix for f in by_gv[gv].files
                                                                           if f.file_idx == s["file_idx"]), ""),
                 "file_idx": z["file_idx"], "row_idx": z["row_idx"].astype(np.int32), "raw_snid": z["raw_snid"],
                 "split_sim": assign_split_sim(gv, split_overrides),
                 "binary_ia": z["binary_ia"], "y": z["binary_ia"], "class_multi": z["class_multi"],
                 "class_name": z["class_name"], "class3": z["class3"], "subtype": z["subtype"],
                 "gentype": z["gentype"].astype(np.int16), "template_index": np.nan_to_num(z["template_index"], nan=-1).astype(np.int32),
                 "template_sntype": z["template_sntype"], "label_source": z["label_source"],
                 "snana_sntype": np.nan_to_num(z["snana_sntype"], nan=-1).astype(np.int16)}
            for col in HEAD_NUMERIC:
                key = "head__" + col
                if key in z.files:
                    name = col.lower()
                    v = z[key]
                    d[name] = v.astype(np.float64 if name in ("peakmjd", "sim_peakmjd", "mjd_trigger", "mjd_detect_first",
                                                              "mjd_detect_last", "ra", "dec", "hostgal_objid", "sim_mjd_explode",
                                                              "sim_hostlib_galid") else np.float32)
            d["field"] = z["head__FIELD"]
            d["sim_type_name"] = z["head__SIM_TYPE_NAME"]
            d["sim_model_name"] = z["head__SIM_MODEL_NAME"]
            for key in z.files:
                if key.startswith("host__"):
                    d[key[6:]] = z[key]
            S = z["summary"]
            for j, nm in enumerate(SUMMARY_NAMES):
                d[nm] = S[:, j].astype(np.float32)
            d["tok_len"] = np.diff(z["tok_offsets"]).astype(np.int32)
            for key in ("sim_t_model_start", "sim_onset_rise_mag"):
                d[key] = z[key] if key in z.files else np.full(k, np.nan)
            d["hostless"] = (np.nan_to_num(d.get("hostgal_nmatch", np.ones(k)), nan=1.0) == 0).astype(np.int8)
            d["zhost_eff_pass"] = z["zhost_eff_pass"] if "zhost_eff_pass" in z.files else np.full(k, -1, np.int8)
            d["zp_fluxcal_raw"] = np.full(k, float(z["zp_fluxcal_raw"]) if "zp_fluxcal_raw" in z.files else np.nan,
                                          np.float32)
            tags = parse_genversion_tags(gv)
            d["sim_window"] = tags["sim_window"]
            d["datalike_realization"] = np.full(k, tags["datalike_realization"], np.int8)
            acc = speclike.get(gv)
            if acc is not None:
                j = acc.reindex(pd.Index(np.char.strip(z["raw_snid"].astype(str))))
                d["speclike_weight"] = j["weight"].to_numpy(np.float32)
                d["speclike_accept"] = j["accept"].fillna(-1).to_numpy().astype(np.int8)
                speclike_missing_rows[gv] = int(j["accept"].isna().sum())
            else:
                d["speclike_weight"] = np.full(k, np.nan, np.float32)
                d["speclike_accept"] = np.full(k, -1, np.int8)
            d["snn_len"] = z["f__snn_len"]
            d["hostz_missing"] = z["hostz"][:, 2].astype(np.int8)
            df = pd.DataFrame(d)
            for c in ("genversion", "model_prefix", "split_sim", "class_name", "subtype", "label_source", "field",
                      "sim_type_name", "sim_model_name", "sim_window"):
                df[c] = df[c].astype("category")
            cats.append(df)
        a += k
        ea += e
    assert a == N and ea == E
    for v in list(mm.values()) + ([tab] if write_tab else []) + list(em.values()):
        v.flush()
    np.save(out / "tok_offsets.npy", offsets)
    cat = pd.concat(cats, ignore_index=True) if cats else pd.DataFrame()
    for c in ("genversion", "model_prefix", "split_sim", "class_name", "subtype", "label_source", "field",
              "sim_type_name", "sim_model_name", "sim_window"):
        if c in cat:
            cat[c] = cat[c].astype(str).astype("category")
    if N:
        if not cat["uid"].is_unique:
            raise AssertionError("uid collision across GENVERSIONs/files/rows")
        if not (cat["tok_len"].to_numpy() == np.diff(offsets)).all():
            raise AssertionError("CSR offsets inconsistent with catalog")
        cat["cv_fold"] = stratified_folds(cat["class_multi"], cat["sim_redshift_cmb"], cat["split_sim"].astype(str))
        cat["es_u"] = np.random.default_rng(20261201).random(N).astype(np.float32)
        cat["es_holdout"] = cat["es_u"] < ES_FRAC
    cat.to_parquet(out / "catalog.parquet", index=False)
    agg["photflag_bit_frac"] = {str(1 << i): round(float(bits[i]) / n_sane, 5) for i in range(17) if bits[i]} if n_sane else {}
    n_rej = 0
    bm = em["tok_bandmask"]
    for i in range(0, E, 50_000_000):
        n_rej += int(((bm[i:i + 50_000_000] >> 2) & 1 == 0).sum())
    agg["photflag_reject_frac"] = round(n_rej / E, 6) if E else None   # stored epochs with (PHOTFLAG & 1016) != 0
    return {"N": N, "E": E, "n_shards": len(shards), "n_files_complete": len(complete), **agg,
            "files_incomplete": incomplete, "skipped_arrays": sorted(skip), "rows_by_genversion": per_gv,
            "speclike_accept_files": sorted(speclike), "speclike_rows_without_accept_entry": speclike_missing_rows,
            "speclike_products_missing_accept_csv": speclike_absent,
            "zp_fluxcal_raw_by_genversion": {s_["genversion"]: s_.get("zp_fluxcal") for s_ in stats if "zp_fluxcal" in s_}}


# --------------------------------------------------------------------------------------------- real DES
def build_real(out: Path, legacy: bool, log) -> dict:
    """Identical arrays (incl. the full-LC token store) for real DES Track A + SNIa? objects."""
    if not (REAL_PROCESSED / "catalog.parquet").exists() or not (REAL_PROCESSED / "sequences_cache.pt").exists():
        return {"skipped": "data/processed/catalog.parquet or sequences_cache.pt missing"}
    from decam_snia.data.snana_sim import LCArrays, featurize_full, lc_window_summary, pack_bandmask
    from decam_snia.data.store import LightCurveStore
    from decam_snia.data.tracks import ambiguous_snia_frame, spec_mask
    from decam_snia.data.zenodo_3265189 import hostz_block
    from decam_snia.features.normalization import lc_scale

    cat = pd.read_parquet(REAL_PROCESSED / "catalog.parquet")
    rows = cat[spec_mask(cat) | ((cat["sntype"] == 101) & cat["has_valid_lc"])].copy()
    rows["is_track_a"] = spec_mask(rows).to_numpy()
    rows["is_snia_q"] = rows["snid"].isin(ambiguous_snia_frame(cat)["snid"]).to_numpy()
    rows["y"] = np.where(rows["is_track_a"], rows["is_spec_ia"].astype(int), -1)
    rows = rows.reset_index(drop=True)
    store = LightCurveStore.from_path(REAL_PROCESSED / "sequences_cache.pt")
    feats, summ, offs, dts, fls, ers, bms, mjd0, s0 = [], [], [0], [], [], [], [], [], []
    pk = rows["peakmjd"].to_numpy(np.float64) if "peakmjd" in rows else np.full(len(rows), np.nan)
    for i, s in enumerate(rows["snid"]):
        l = store.get(int(s))
        lc = LCArrays(np.asarray(l.mjd, np.float64), np.asarray(l.band, np.int64), np.asarray(l.flux, np.float32),
                      np.asarray(l.fluxerr, np.float32), np.asarray(l.detect, bool),
                      np.asarray(l.clean, np.float32))
        feats.append(featurize_full(lc, legacy))
        summ.append(lc_window_summary(lc.mjd, lc.band, lc.flux, lc.fluxerr, lc.detect, pk[i]))
        s0.append(lc_scale(lc.flux, lc.fluxerr, "cosmo_quantile"))
        mjd0.append(lc.mjd[0])
        dts.append((lc.mjd - lc.mjd[0]).astype(np.float32))
        fls.append(lc.flux.astype(np.float32))
        ers.append(lc.fluxerr.astype(np.float32))
        bms.append(pack_bandmask(lc.band, np.asarray(lc.clean) > 0, lc.detect))
        offs.append(offs[-1] + len(lc))
    d = out / "real_des"
    d.mkdir(parents=True, exist_ok=True)
    F = {k: (np.stack([f[k] for f in feats]) if np.ndim(feats[0][k]) else np.asarray([f[k] for f in feats]))
         for k in feats[0]}
    F = {"f__" + k: v for k, v in F.items()}
    F["hostz"] = hostz_block(rows["hostgal_specz"], rows["hostgal_specz_err"], rows["mwebv"])
    F["aux"] = np.full((len(rows), len(AUX_NAMES)), np.nan, np.float32)
    F["tok_mjd0"], F["tok_s0"] = np.asarray(mjd0), np.asarray(s0, np.float32)
    arrays = dict(FIXED) | (dict(LEGACY) if legacy else {})
    for name, (key, dt, _) in arrays.items():
        np.save(d / f"{name}.npy", np.asarray(F[key]).astype(dt))
    T = np.concatenate([F["f__tab"], gp_summary_features(F["f__grid"].astype(np.float16).astype(np.float32))], 1)
    np.save(d / "tab_feats.npy", T.astype(np.float32))
    np.save(d / "tok_offsets.npy", np.asarray(offs, np.int64))
    for name, arr in (("tok_dt", dts), ("tok_flux", fls), ("tok_fluxerr", ers), ("tok_bandmask", bms)):
        np.save(d / f"{name}.npy", np.concatenate(arr).astype(EPOCH[name]))
    keep = [c for c in ["snid", "split", "cv_fold", "y", "is_track_a", "is_snia_q", "sntype", "spec_subtype",
                        "spec_subtype_group", "is_spec_ia", "is_spec_non_ia", "is_spec_non_ia_strict",
                        "is_ambiguous_spec", "prob_snn_main", "field_tier", "hostgal_specz", "hostgal_specz_err",
                        "mwebv", "nobs_clean", "peakmjd"] if c in rows]
    rc = rows[keep].copy()
    S = np.asarray(summ)
    for j, nm in enumerate(SUMMARY_NAMES):
        rc["lc_" + nm] = S[:, j].astype(np.float32)
    rc["tok_len"] = np.diff(np.asarray(offs)).astype(np.int32)
    rc.to_parquet(d / "catalog.parquet", index=False)
    log(f"real_des: {len(rows)} objects")
    return {"n_rows": len(rows), "n_track_a": int(rows["is_track_a"].sum()), "n_snia_q": int(rows["is_snia_q"].sum())}


# --------------------------------------------------------------------------------------------- main
def dir_bytes(d: Path, exclude=("shards",)) -> int:
    tot = 0
    for p in d.rglob("*"):
        if p.is_file() and not any(x in p.relative_to(d).parts for x in exclude):
            tot += p.stat().st_size
    return tot


def leakage_check() -> dict:
    """Every stored feature-array channel name must pass validate_feature_columns for its regime."""
    from decam_snia.data.catalog import HOST_PHOT_CATALOG_COLUMNS
    tok_channels = ["tok_dt", "tok_flux", "tok_fluxerr", "tok_band", "tok_clean", "tok_detect"]
    snn = ["f_g", "f_r", "f_i", "f_z", "s_g", "s_r", "s_i", "s_z", "dt_raw", "o_g", "o_r", "o_i", "o_z"]
    validate_feature_columns(list(TAB_FEATURE_NAMES) + snn + list(GRID_CHANNELS) + list(SUMMARY_NAMES), "lc_only")
    validate_feature_columns(["mjd", "band_id", "fluxcal", "fluxcalerr", "clean_flag", "is_detect"], "phot_only")
    host_imaging = [c for c in HOST_PHOT_CATALOG_COLUMNS if "magerr" not in c]
    validate_feature_columns(host_imaging, "phot_all")
    validate_feature_columns(list(HOSTZ_NAMES), "des_matched")
    return {"lc_only": len(TAB_FEATURE_NAMES) + len(snn) + len(GRID_CHANNELS) + len(SUMMARY_NAMES),
            "token_channels": tok_channels, "phot_all_host_columns": host_imaging, "des_matched": list(HOSTZ_NAMES)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim-root", action="append", default=None, help="root(s) searched for GENVERSION dirs")
    ap.add_argument("--pattern", default="*", help="GENVERSION glob filter")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--label-map", type=Path, default=DEFAULT_LABEL_MAP)
    ap.add_argument("--sim-inputs", type=Path, default=DEFAULT_SIM_INPUTS, help="dir of SNANA input files to hash")
    ap.add_argument("--phase0b-json", type=Path, default=DEFAULT_PHASE0B)
    ap.add_argument("--sample-tag", default="decam_v1", help="label of the sample (decam_v1, pip_d5yr_sim_v2, ...)")
    ap.add_argument("--split-map", action="append", default=[], help="GLOB=SPLIT override for split_sim")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rows-per-shard", type=int, default=20000)
    ap.add_argument("--chunks-per-job", type=int, default=5, help="row chunks per worker job (splits big files)")
    ap.add_argument("--skip-arrays", default="", help="comma list of fixed arrays NOT written at merge "
                    "(e.g. snn_steps,gp_grid) to bound the footprint; the token store is always written")
    ap.add_argument("--legacy-tf80", action="store_true", help="also write the 80-epoch cropped tf_* arrays")
    ap.add_argument("--no-grid", action="store_true", help="skip the GP grid (gp_grid = NaN; ~10x faster)")
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--no-merge", action="store_true", help="only produce shards (e.g. inside a Slurm array)")
    ap.add_argument("--delete-shards", action="store_true", help="delete shards after a successful full merge")
    ap.add_argument("--no-hash", action="store_true", help="skip SHA-256 of raw FITS inputs")
    ap.add_argument("--speclike-accepted-only", action="store_true",
                    help="drop test_speclike rows with SPECLIKE_ACCEPT accept != 1 before featurizing (footprint)")
    ap.add_argument("--assume-zp-fluxcal", type=float, default=None,
                    help="ZP for PHOT files lacking the ZP_FLUXCAL header (only PIP_* has a built-in 27.5 default)")
    ap.add_argument("--include-incomplete", action="store_true",
                    help="also ingest products whose README has no end-of-job statistics (snana.exe still running)")
    args = ap.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    shard_dir = out / "shards"
    logf = open(out / "build.log", "a")

    def log(msg):
        line = f"{_dt.datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    roots = [Path(r) for r in (args.sim_root or [DEFAULT_SIM_ROOT])]
    t0 = time.time()
    products = discover_products(roots, args.pattern, args.include_incomplete)
    log(f"discovered {len(products)} products under {[str(r) for r in roots]}")
    for p in products:
        log(f"  {p.genversion}: {len(p.files)} HEAD/PHOT pairs, README={'yes' if p.readme else 'no'}"
            + (f", problems={p.missing}" if p.missing else ""))
    if not any(p.files for p in products):
        log("no ingestible products found; nothing to do")
        (out / "manifest.json").write_text(json.dumps({"status": "no_products", "roots": [str(r) for r in roots],
                                                       "products": [p.genversion for p in products]}, indent=2))
        return 0
    lm = build_label_map(products, args.label_map)
    overrides = dict(lm.split_rules)
    for s in args.split_map:
        k, v = s.split("=", 1)
        overrides[k] = v
    (out / "label_map_resolved.json").write_text(json.dumps(lm.to_json(), indent=2))
    skip = tuple(x for x in args.skip_arrays.split(",") if x)
    bad = [x for x in skip if x not in FIXED and x not in LEGACY and x != "tab_feats"]
    if bad:
        raise SystemExit(f"--skip-arrays: unknown {bad}; choose from {sorted(FIXED)}")
    jobs = make_jobs(products, lm, shard_dir, args.rows_per_shard, args.legacy_tf80, not args.no_grid,
                     args.chunks_per_job, args.assume_zp_fluxcal, args.speclike_accepted_only, overrides, log)
    failures = []
    t_feat0 = time.time()
    if args.merge_only:
        # stats from shard names on disk only
        stats = []
        for j in jobs:
            from decam_snia.data.snana_sim import shard_name
            n = j["n_head"]
            nch = max(1, -(-n // args.rows_per_shard)) if n else 0
            stats.append({"genversion": j["genversion"], "file_idx": j["file_idx"], "head": j["head"], "n_head": n,
                          "shards": [shard_name(j["genversion"], j["file_idx"], c,
                                                "acc" if j.get("keep_snids") is not None else "") for c in range(nch)],
                          "seconds": 0.0, "cached": True, "n_written": 0})
    else:
        stats, failures = run_jobs(jobs, args.workers, log)
    t_feat = time.time() - t_feat0
    n_new = int(sum(s["n_written"] for s in stats if not s.get("cached")))
    cpu_s = float(sum(s["seconds"] for s in stats if not s.get("cached")))
    log(f"featurization: {len(stats)} files ok, {len(failures)} failed, {n_new} new LCs in {t_feat:.0f}s wall "
        f"({cpu_s:.0f} worker-s; {n_new / max(cpu_s, 1e-9):.1f} LC/worker-s)")
    if args.no_merge:
        return 1 if failures else 0
    res = merge(out, shard_dir, stats, products, overrides, args.legacy_tf80, log, skip)
    real = {"skipped": "--no-real"} if args.no_real else build_real(out, args.legacy_tf80, log)
    leak = leakage_check()

    cache_p = out / "hash_cache.json"
    hcache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    prov_products = []
    for p in products:
        r = parse_readme(p.readme) if p.readme else {"models": {}, "stat_summary": {}, "snana_version": None,
                                                     "input_files": []}
        ent = {"genversion": p.genversion, "directory": p.directory, "split_sim": assign_split_sim(p.genversion, overrides),
               "snana_version": r.get("snana_version"), "stat_summary": r.get("stat_summary"),
               "input_files": r.get("input_files"), "problems": p.missing,
               "models": {k: {"gentype": m.gentype, "name": m.name, "genmodel": m.genmodel, "ranseed": m.ranseed,
                              "n_templates": len(m.non1a)} for k, m in r["models"].items()},
               "files": {}}
        aux_files = [x for x in (p.readme, p.dump, p.list_file) if x]
        for fpath in aux_files + [f.head for f in p.files] + [f.phot for f in p.files]:
            fp = Path(fpath)
            ent["files"][fp.name] = {"bytes": fp.stat().st_size,
                                     "sha256": None if (args.no_hash and "FITS" in fp.name) else sha256(fp, hcache)}
        prov_products.append(ent)
    cache_p.write_text(json.dumps(hcache))
    sim_inputs = {}
    if args.sim_inputs.exists():
        for fp in sorted(args.sim_inputs.rglob("*")):
            if fp.is_file() and fp.stat().st_size < 50_000_000:
                sim_inputs[str(fp.relative_to(args.sim_inputs))] = sha256(fp, hcache)
    cat = pd.read_parquet(out / "catalog.parquet") if res["N"] else pd.DataFrame()
    counts = {}
    if len(cat):
        counts = {
            "by_split_sim": {str(k): int(v) for k, v in cat["split_sim"].value_counts().items()},
            "by_class": {str(k): int(v) for k, v in cat["class_name"].value_counts().items()},
            "by_split_and_class": {f"{a}|{b}": int(v) for (a, b), v in
                                   cat.groupby(["split_sim", "class_name"], observed=True).size().items()},
            "by_genversion": {str(k): int(v) for k, v in cat["genversion"].value_counts().items()},
            "by_label_source": {str(k): int(v) for k, v in cat["label_source"].value_counts().items()},
            "by_gentype_subtype": {f"{a}|{b}": int(v) for (a, b), v in
                                   cat.groupby(["gentype", "subtype"], observed=True).size().items()},
            "cv_fold": {str(k): int(v) for k, v in cat["cv_fold"].value_counts().sort_index().items()},
            "unresolved_label_rows": int((cat["class_multi"] < 0).sum()),
        }
        tl = cat["tok_len"].to_numpy()
        nc = cat["n_clean"].to_numpy()
        counts["token_length_pct"] = dict(zip(["p5", "p25", "p50", "p75", "p95", "max"],
                                              [float(x) for x in np.percentile(tl, [5, 25, 50, 75, 95, 100])]))
        counts["n_clean_pct"] = dict(zip(["p5", "p25", "p50", "p75", "p95", "max"],
                                         [float(x) for x in np.percentile(nc, [5, 25, 50, 75, 95, 100])]))
        counts["frac_tok_len_gt_80"] = float((tl > 80).mean())
    nbytes = dir_bytes(out)
    per_array = {p.name: p.stat().st_size for p in sorted(out.glob("*.npy"))}
    per_array["catalog.parquet"] = (out / "catalog.parquet").stat().st_size
    manifest = {
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "sample_tag": args.sample_tag, "sim_roots": [str(r) for r in roots], "pattern": args.pattern,
        "label_map_json": str(args.label_map) if args.label_map.exists() else None,
        "label_map_json_sha256": sha256(args.label_map, hcache) if args.label_map.exists() else None,
        "label_sources": lm.sources, "label_conflicts": lm.conflicts,
        "phase0b_json": str(args.phase0b_json) if args.phase0b_json.exists() else None,
        "sim_inputs_dir": str(args.sim_inputs) if args.sim_inputs.exists() else None, "sim_inputs_sha256": sim_inputs,
        "provenance": snana_provenance(), "products": prov_products,
        "seeds": {"cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on class_multi x z-bin within split_sim",
                  "es_holdout_rng": 20261201, "es_frac": ES_FRAC,
                  "ranseed_by_product_model": {e["genversion"]: {k: m["ranseed"] for k, m in e["models"].items()}
                                               for e in prov_products}},
        "counts": counts, "merge": res, "failures": failures, "real_des": real, "feature_leakage_check": leak,
        "throughput": {"files": len(stats), "new_lcs": n_new, "wall_seconds": round(t_feat, 1),
                       "worker_seconds": round(cpu_s, 1), "workers": args.workers,
                       "lc_per_worker_second": round(n_new / cpu_s, 2) if cpu_s else None,
                       "with_grid": not args.no_grid},
        "footprint": {"processed_bytes_excl_shards": nbytes,
                      "bytes_per_lc": round(nbytes / res["N"], 1) if res["N"] else None,
                      "per_array_bytes": per_array,
                      "shard_bytes": dir_bytes(shard_dir, exclude=()) if shard_dir.exists() else 0},
        "build_seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    meta = {
        "sample_tag": args.sample_tag, "class_names": list(CLASS_NAMES), "aux_names": list(AUX_NAMES),
        "hostz_names": list(HOSTZ_NAMES), "summary_names": list(SUMMARY_NAMES),
        "snn_channels": ["f_g", "f_r", "f_i", "f_z", "s_g", "s_r", "s_i", "s_z", "dt_raw", "o_g", "o_r", "o_i", "o_z"],
        "grid_channels": list(GRID_CHANNELS), "grid_phases": GRID_PHASES.tolist(),
        "tab_feature_names": list(TAB_FEATURE_NAMES),
        "token_store": {"offsets": "tok_offsets.npy int64 [N+1]", "dt": "tok_dt.npy f32 = mjd - tok_mjd0",
                        "flux": "tok_flux.npy f32 FLUXCAL", "fluxerr": "tok_fluxerr.npy f32 FLUXCALERR",
                        "bandmask": "tok_bandmask.npy u8 = band(0..3 griz) | clean<<2 | detect<<3",
                        "clean": "(PHOTFLAG & 1016) == 0", "detect": "PHOTFLAG & 4096",
                        "truncation": "none (full light curve, sane non-sentinel epochs)"},
        "arrays": {n: {"dtype": np.dtype(dt).name, "row_shape": list(s)}
                   for n, (_, dt, s) in (dict(FIXED) | (dict(LEGACY) if args.legacy_tf80 else {})).items()
                   if n not in skip}
        | ({} if "tab_feats" in skip else {"tab_feats": {"dtype": "float32", "row_shape": [len(TAB_FEATURE_NAMES)]}}),
        "truth_columns_never_features": ["binary_ia", "y", "class_multi", "class_name", "class3", "subtype", "gentype",
                                         "template_index", "template_sntype", "label_source", "snana_sntype",
                                         "zhost_eff_pass", "speclike_weight", "speclike_accept", "sim_window",
                                         "datalike_realization", "zp_fluxcal_raw",
                                         "sim_*", "split_sim", "genversion", "model_prefix", "uid", "raw_snid"],
        "augmentation": "none in stored arrays; see decam_snia.data.snana_sim.AugmentConfig (training-time, seeded)",
        "fluxcal_zero_point": "all tok_flux / tok_fluxerr / features on ZP 27.5 (raw ZP_FLUXCAL kept in zp_fluxcal_raw)",
        "hostz": "hostz.npy = as-simulated (HOSTGAL_SPECZ <= 0 -> missing); choose a policy at training time with "
                 "decam_snia.data.snana_sim.hostz_inputs(cat, policy=as_simulated|all_available|missing_at_random)",
        "speclike": "speclike_weight / speclike_accept from <GV>.SPECLIKE_ACCEPT.csv (NaN / -1 for other products)",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    if args.delete_shards and not failures and not res["files_incomplete"]:
        shutil.rmtree(shard_dir, ignore_errors=True)
    log(json.dumps({"N": res["N"], "E": res["E"], "bytes_per_lc": manifest["footprint"]["bytes_per_lc"],
                    "failures": len(failures), "build_seconds": manifest["build_seconds"]}))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
