#!/usr/bin/env python
"""Frozen Zenodo-trained baselines (GPResNet21_sim, M10_sim, M6_sim) as prediction files in the v1 evaluation format.

Same inference path as ``frozen_probe_zenodo.py`` (validated against the published real numbers). Sets: real Track A
**Train + Val** (Locked Test never loaded) and sim ``test_speclike`` accepted rows. Variants: ``full`` and
``win_-30_+100``. Writes ``<out-root>/<run-name>/frozen/<model>__<variant>/preds/{real_trainval,sim_test_speclike}.parquet``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proc-dir", type=Path, required=True)
    ap.add_argument("--run-name", default="tfv1")
    ap.add_argument("--out-root", type=Path, default=ROOT / "artifacts" / "snana_decam_v1")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-sim-rows", type=int, default=0)
    a = ap.parse_args()
    import torch
    import frozen_probe_zenodo as FP
    from decam_snia.data.snana_loader import TokenStore
    from decam_snia.data.store import LightCurveStore
    T = FP.load_T()
    if T.DEV.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.3)
    out = a.out_root / a.run_name / "frozen"
    rc = pd.read_parquet(a.proc_dir / "real_des" / "catalog.parquet")
    cat = pd.read_parquet(ROOT / "data" / "processed" / "catalog.parquet", columns=["snid", "peak_mjd"])
    rc = rc.merge(cat, on="snid", how="left")
    rc = rc[rc["is_track_a"] & rc["split"].isin(["train", "val"])].reset_index(drop=True)   # Locked Test dropped
    store = LightCurveStore.from_path(ROOT / "data" / "processed" / "sequences_cache.pt")
    rl = [store.get(int(s)) for s in rc["snid"]]
    sc = pd.read_parquet(a.proc_dir / "catalog.parquet")
    m = (sc["split_sim"].astype(str) == "test_speclike").to_numpy().copy()
    if "speclike_accept" in sc:
        m &= (sc["speclike_accept"] == 1).to_numpy()
    rows = np.flatnonzero(m)
    if a.max_sim_rows and len(rows) > a.max_sim_rows:
        rows = np.sort(np.random.default_rng(0).choice(rows, a.max_sim_rows, replace=False))
    ts = TokenStore(a.proc_dir)
    sl = []
    for g in rows:
        l = ts.lc(int(g))
        l.clean = np.ones(len(l), np.float32)
        sl.append(l)
    sets = {"real_trainval": (rl, rc["peak_mjd"].to_numpy(np.float64),
                              rc[["snid", "split", "y", "spec_subtype_group", "prob_snn_main"]]),
            "sim_test_speclike": (sl, sc["peakmjd"].to_numpy(np.float64)[rows],
                                  sc.iloc[rows][["uid", "binary_ia", "class_name"]])}
    for vname, win in FP.WINDOWS.items():
        for sname, (lcs, pk, keys) in sets.items():
            if not len(lcs):
                continue
            S = FP.score_all(T, FP.featurize(lcs, pk, win, a.workers))
            for mname, lo in S.items():
                d = out / f"{mname}__{vname}" / "preds"
                d.mkdir(parents=True, exist_ok=True)
                df = keys.reset_index(drop=True).copy()
                df["logit"] = lo
                df["prob"] = 1 / (1 + np.exp(-lo))
                df.to_parquet(d / f"{sname}.parquet", index=False)
            print(vname, sname, len(lcs), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
