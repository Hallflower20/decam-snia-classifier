#!/usr/bin/env python
"""CLI: download all DES-SN5YR raw products into data/raw/ (+ optional simulation sample)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from decam_snia.data.download import download_all


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw", type=Path)
    ap.add_argument("--include-sim-sample", action="store_true",
                    help="also extract 1 SN Ia + 1 Non-Ia simulation shard from Zenodo 12720778")
    ap.add_argument("--verify-tag-against-zenodo", action="store_true",
                    help="cross-check tag-1.3 CSVs against Zenodo v1.2 members (CRC32)")
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rep = download_all(args.raw_dir, include_sim_sample=args.include_sim_sample, force=args.force,
                       verify_tag_against_zenodo=args.verify_tag_against_zenodo)
    print(f"fetched {len(rep.fetched)} files, {len(rep.cached)} cached (manifest: {args.raw_dir}/download_manifest.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
