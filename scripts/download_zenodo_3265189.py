#!/usr/bin/env python
"""Download the full Zenodo 3265189 DES simulated training set (169 files, ~5.14 GB).

Files are streamed to ``<name>.part`` with retry/backoff, verified against the Zenodo
``md5:`` checksum, then atomically renamed. Existing files with a matching MD5 are skipped.

Usage::

    .venv/bin/python scripts/download_zenodo_3265189.py [--out data/raw/zenodo_3265189] [--workers 8]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

RECORD_ID = "3265189"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
# Browser-like User-Agents trigger HTTP 403 on Zenodo; use a generic client name.
HEADERS = {"User-Agent": "generic-client"}
ROOT = Path(__file__).resolve().parents[1]


def md5_of(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch_record() -> dict:
    for attempt in range(6):
        try:
            r = requests.get(API_URL, headers=HEADERS, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # pragma: no cover - network
            wait = 2 ** attempt
            print(f"[record] attempt {attempt + 1} failed: {exc}; retry in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("could not fetch Zenodo record metadata")


def download_one(entry: dict, out_dir: Path, retries: int = 6) -> dict:
    name = entry["key"]
    size = int(entry["size"])
    md5 = entry["checksum"].split(":", 1)[1]
    url = entry["links"]["self"]
    dest = out_dir / name
    if dest.exists() and dest.stat().st_size == size and md5_of(dest) == md5:
        return {"name": name, "size": size, "md5": md5, "status": "skipped"}
    part = dest.with_name(dest.name + ".part")
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                h = hashlib.md5()
                with open(part, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
                            h.update(chunk)
            got = h.hexdigest()
            if got != md5 or part.stat().st_size != size:
                raise IOError(f"checksum/size mismatch for {name}: md5={got} size={part.stat().st_size}")
            part.replace(dest)
            return {"name": name, "size": size, "md5": md5, "status": "downloaded"}
        except Exception as exc:  # pragma: no cover - network
            last_exc = exc
            wait = min(60, 2 ** attempt)
            print(f"[{name}] attempt {attempt + 1} failed: {exc}; retry in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"failed to download {name}: {last_exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "zenodo_3265189"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rec = fetch_record()
    files = sorted(rec["files"], key=lambda f: -int(f["size"]))  # big first for balance
    total = sum(int(f["size"]) for f in files)
    print(f"Zenodo {RECORD_ID}: {len(files)} files, {total / 1e9:.3f} GB -> {out_dir}", flush=True)

    t0 = time.time()
    results = []
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, f, out_dir): f for f in files}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            done_bytes += res["size"]
            el = time.time() - t0
            print(f"[{i:3d}/{len(files)}] {res['status']:10s} {res['name']:32s} "
                  f"{done_bytes / 1e9:6.2f}/{total / 1e9:.2f} GB  {el:6.0f}s", flush=True)

    manifest = {
        "record_id": RECORD_ID,
        "doi": rec.get("doi"),
        "title": rec.get("metadata", {}).get("title"),
        "api_url": API_URL,
        "n_files": len(results),
        "total_bytes": total,
        "files": sorted(results, key=lambda r: r["name"]),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done in {time.time() - t0:.0f}s; manifest written to {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
