#!/usr/bin/env python
"""CLI: download (if needed) + parse DES-SN5YR, reconcile SNTYPE, build data/processed/ outputs."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from decam_snia.data.build import build_dataset
from decam_snia.data.download import download_all


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw", type=Path)
    ap.add_argument("--out-dir", default="data/processed", type=Path)
    ap.add_argument("--include-sim-sample", action="store_true",
                    help="fetch + parse 1 SN Ia and 1 Non-Ia simulation shard from Zenodo 12720778")
    ap.add_argument("--skip-download", action="store_true", help="use files already in --raw-dir")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prob-threshold", type=float, default=0.5)
    ap.add_argument("--allow-unknown-sntype-as-ambiguous", action="store_true",
                    help="mark unmapped non-zero SNTYPE codes ambiguous instead of failing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    t0 = time.time()
    if not args.skip_download:
        download_all(args.raw_dir, include_sim_sample=args.include_sim_sample)
    summary = build_dataset(
        args.raw_dir, args.out_dir, include_sim_sample=args.include_sim_sample, seed=args.seed,
        threshold=args.prob_threshold, strict_sntype_audit=not args.allow_unknown_sntype_as_ambiguous,
    )
    lc = summary["label_counts"]
    print(json.dumps({
        "total": lc["total"], "label": lc["label"], "label_hd_strict": lc["label_hd_strict"],
        "is_spec_ia": lc["is_spec_ia"], "is_spec_non_ia": lc["is_spec_non_ia"],
        "is_ambiguous_spec": lc["is_ambiguous_spec"], "splits": summary["split_counts"],
        "readme_sum_diff": summary["sntype_reconciliation"]["readme_sum_diff"],
        "sim_sample": None if summary["sim_sample_summary"] is None else {
            k: summary["sim_sample_summary"][k] for k in ("ia_count", "non_ia_count")},
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
