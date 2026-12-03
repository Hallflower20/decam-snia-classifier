#!/usr/bin/env python
"""Plain-mean ensemble of SeqTransformerV1 runs (rule fixed before any real-data score was seen).

Averages the calibrated ``prob`` (and class probabilities) of every listed run, row-aligned on the id
column, and writes a run directory that ``scripts/eval_snana_v1.py`` can read. Baselines (``snn_*``,
``frozen``) are symlinked from ``--baselines`` so one evaluation covers everything.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FILES = {"sim_val.parquet": "uid", "sim_test_speclike.parquet": "uid", "real_trainval.parquet": "snid"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baselines", type=Path, default=None)
    a = ap.parse_args()
    (a.out / "preds").mkdir(parents=True, exist_ok=True)
    for fn, key in FILES.items():
        dfs = [pd.read_parquet(r / "preds" / fn).set_index(key) for r in a.runs]
        base = dfs[0].copy()
        num = ["prob"] + [c for c in base.columns if c.startswith("p_cls")]
        for d in dfs[1:]:
            assert d.index.equals(base.index) or set(d.index) == set(base.index), fn
        for c in num:
            base[c] = np.mean([d.loc[base.index, c].to_numpy(float) for d in dfs], axis=0)
        p = base["prob"].clip(1e-7, 1 - 1e-7)
        base["logit"] = np.log(p / (1 - p))
        base["logit_raw"] = base["logit"]
        base.reset_index().to_parquet(a.out / "preds" / fn)
        print(fn, len(base), "rows,", len(dfs), "runs")
    if a.baselines:
        for d in list(a.baselines.glob("snn_*")) + [a.baselines / "frozen"]:
            link = a.out / d.name
            if d.exists() and not link.exists():
                link.symlink_to(d.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
