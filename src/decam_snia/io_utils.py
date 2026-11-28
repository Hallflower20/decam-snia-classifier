"""Shared artifact I/O: data loading, standardized prediction files and the model registry.

Every trained model writes ``artifacts/predictions/<key>.parquet`` with one row per valid light
curve (``snid``, ``p_ia`` and optional ``p_oof`` / ``p_std`` / ``entropy`` / ``mi`` / ``p3_*``) and
registers itself in ``artifacts/predictions/registry.json`` (display name, track, regime and how
to rebuild a predictor for early-epoch evaluation). ``run_benchmarks.py`` consumes only these.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from decam_snia.config import Paths
from decam_snia.data.store import LightCurveStore


def load_data(paths: Paths | None = None) -> tuple[pd.DataFrame, LightCurveStore]:
    paths = paths or Paths()
    cat = pd.read_parquet(paths.catalog)
    store = LightCurveStore.from_path(paths.cache)
    return cat, store


def valid_catalog(cat: pd.DataFrame) -> pd.DataFrame:
    return cat[cat["has_valid_lc"]].reset_index(drop=True)


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jsonable))


def load_json(path: str | Path):
    return json.loads(Path(path).read_text())


def predictions_dir(paths: Paths | None = None) -> Path:
    d = (paths or Paths()).artifacts / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def relativize_paths(obj, root: Path):
    """Recursively convert Path objects and repo-prefixed path strings to repo-relative strings."""
    root_resolved = root.resolve()
    root_prefix = str(root).rstrip("/") + "/"
    root_resolved_prefix = str(root_resolved).rstrip("/") + "/"
    if isinstance(obj, Path):
        try:
            return str(obj.resolve().relative_to(root_resolved))
        except ValueError:
            return str(obj)
    if isinstance(obj, str):
        if obj.startswith(root_prefix):
            return obj[len(root_prefix):]
        if obj.startswith(root_resolved_prefix):
            return obj[len(root_resolved_prefix):]
        return obj
    if isinstance(obj, dict):
        return {k: relativize_paths(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [relativize_paths(v, root) for v in obj]
    return obj


def save_predictions(key: str, df: pd.DataFrame, meta: dict, paths: Paths | None = None) -> Path:
    """Write ``<key>.parquet`` and upsert ``meta`` into the registry."""
    paths = paths or Paths()
    d = predictions_dir(paths)
    assert "snid" in df and "p_ia" in df, "prediction frames need snid + p_ia"
    out = d / f"{key}.parquet"
    df.to_parquet(out, index=False)
    reg_path = d / "registry.json"
    reg = load_json(reg_path) if reg_path.exists() else {}
    meta = relativize_paths(dict(meta), paths.root)
    meta.setdefault("key", key)
    meta["file"] = str(out.relative_to(paths.root))
    meta["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    reg[key] = meta
    save_json(reg, reg_path)
    return out


def load_registry(paths: Paths | None = None) -> dict:
    p = predictions_dir(paths) / "registry.json"
    return load_json(p) if p.exists() else {}


def load_predictions(key: str, paths: Paths | None = None) -> pd.DataFrame:
    return pd.read_parquet(predictions_dir(paths) / f"{key}.parquet")
