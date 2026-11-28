"""Deterministic SNID-level stratified 70/15/15 split + train-internal stratified K-fold.

Stratum key (C2): ``(label, is_spec_non_ia, field_tier)``. Strata with fewer than
``min_stratum_size`` objects fall back to the coarse key ``(label, is_spec_non_ia)``; the
fallback is reported so it can be logged in ``dataset_summary.json``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

SPLIT_NAMES = ("train", "val", "test")
DEFAULT_FRACTIONS = (0.70, 0.15, 0.15)
STRATUM_COLUMNS = ("label", "is_spec_non_ia", "field_tier")


@dataclass
class SplitResult:
    split: pd.Series  # indexed like the input catalog
    cv_fold: pd.Series
    strata: pd.Series
    fallbacks: list[dict] = field(default_factory=list)
    seed: int = 42
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS


def stratum_keys(cat: pd.DataFrame, min_stratum_size: int = 7) -> tuple[pd.Series, list[dict]]:
    fine = (
        cat["label"].astype(int).astype(str)
        + "|" + cat["is_spec_non_ia"].astype(bool).astype(int).astype(str)
        + "|" + cat["field_tier"].astype(str)
    )
    coarse = cat["label"].astype(int).astype(str) + "|" + cat["is_spec_non_ia"].astype(bool).astype(int).astype(str) + "|*"
    sizes = fine.map(fine.value_counts())
    tiny = sizes < min_stratum_size
    fallbacks = [
        {"stratum": k, "n": int(v), "fallback_to": k.rsplit("|", 1)[0] + "|*"}
        for k, v in fine[tiny].value_counts().sort_index().items()
    ]
    return fine.where(~tiny, coarse), fallbacks


def _allocate(n: int, fractions: tuple[float, float, float]) -> tuple[int, int, int]:
    n_val = int(round(n * fractions[1]))
    n_test = int(round(n * fractions[2]))
    n_train = n - n_val - n_test
    return n_train, n_val, n_test


def make_splits(
    cat: pd.DataFrame,
    *,
    seed: int = 42,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
    n_folds: int = 5,
    min_stratum_size: int = 7,
) -> SplitResult:
    """Assign every unique ``snid`` to exactly one of train/val/test, deterministically."""
    if cat["snid"].duplicated().any():
        raise ValueError("catalog snids must be unique")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    strata, fallbacks = stratum_keys(cat, min_stratum_size)
    split = pd.Series("", index=cat.index, dtype=object)
    rng = np.random.default_rng(seed)
    for key in sorted(strata.unique()):
        idx = cat.index[strata == key]
        # Sort by snid first so the assignment is independent of input row order.
        idx = idx[np.argsort(cat.loc[idx, "snid"].to_numpy(), kind="mergesort")]
        perm = idx[rng.permutation(len(idx))]
        n_tr, n_va, _ = _allocate(len(perm), fractions)
        split.loc[perm[:n_tr]] = "train"
        split.loc[perm[n_tr:n_tr + n_va]] = "val"
        split.loc[perm[n_tr + n_va:]] = "test"
    assert (split != "").all()

    cv = pd.Series(-1, index=cat.index, dtype=np.int8)
    tr = cat.index[split == "train"]
    tr = tr[np.argsort(cat.loc[tr, "snid"].to_numpy(), kind="mergesort")]
    y = strata.loc[tr].to_numpy()
    # Strata smaller than n_folds inside train are merged into a shared bucket for CV only.
    vc = pd.Series(y).value_counts()
    y = np.where(pd.Series(y).map(vc).to_numpy() < n_folds, "__rare__", y)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val_idx) in enumerate(skf.split(np.zeros(len(tr)), y)):
        cv.loc[tr[val_idx]] = k
    return SplitResult(split=split, cv_fold=cv, strata=strata, fallbacks=fallbacks, seed=seed, fractions=fractions)


def assert_disjoint(cat: pd.DataFrame) -> None:
    sets = {s: set(cat.loc[cat["split"] == s, "snid"]) for s in SPLIT_NAMES}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if sets[a] & sets[b]:
            raise AssertionError(f"SNID overlap between {a} and {b}")
    if sum(len(v) for v in sets.values()) != cat["snid"].nunique():
        raise AssertionError("not every snid is assigned to exactly one split")


def split_breakdown(cat: pd.DataFrame) -> dict:
    tab = (
        cat.groupby(["label", "is_spec_non_ia", "field_tier", "split"]).size().unstack("split", fill_value=0)
        .reindex(columns=list(SPLIT_NAMES), fill_value=0)
    )
    out = {}
    for (lab, sn, tier), row in tab.iterrows():
        key = f"label={int(lab)}|is_spec_non_ia={bool(sn)}|field_tier={tier}"
        tot = int(row.sum())
        out[key] = {s: int(row[s]) for s in SPLIT_NAMES} | {
            "total": tot, "train_frac": round(float(row["train"]) / tot, 4) if tot else None,
        }
    return out


def save_splits_json(cat: pd.DataFrame, res: SplitResult, path: str | os.PathLike) -> dict:
    payload = {
        "seed": res.seed,
        "fractions": dict(zip(SPLIT_NAMES, res.fractions)),
        "stratify_on": list(STRATUM_COLUMNS),
        "stratum_fallbacks": res.fallbacks,
        "n_folds": int(cat.loc[cat["cv_fold"] >= 0, "cv_fold"].nunique()),
        "counts": {s: int((cat["split"] == s).sum()) for s in SPLIT_NAMES},
        "snids": {s: sorted(cat.loc[cat["split"] == s, "snid"].astype(int).tolist()) for s in SPLIT_NAMES},
        "train_cv_folds": {
            str(k): sorted(cat.loc[cat["cv_fold"] == k, "snid"].astype(int).tolist())
            for k in sorted(cat.loc[cat["cv_fold"] >= 0, "cv_fold"].unique())
        },
    }
    Path(path).write_text(json.dumps(payload))
    return payload


def load_splits_json(path: str | os.PathLike) -> dict:
    return json.loads(Path(path).read_text())
