#!/usr/bin/env python
"""CLI: register the Round 3/4 flagship predictions (M8–M11 + key references) for ``run_benchmarks.py``.

No model is retrained. Each source file ``artifacts/predictions/round{3,4}_<regime>_<model>.parquet``
(written by ``scripts/run_round{3,4}.py``; 508 Track A rows: 356 Train OOF + 76 Val + 76 Test) is
copied into the standard prediction schema used by :class:`decam_snia.evaluation.benchmarks.Evaluator`:

* ``p_ia``            – the **raw** blend probability (Train rows = out-of-fold). ROC/PR-AUC in
  ``round_{3,4}.json`` are computed on this column, so the benchmark AUCs match those files exactly.
* ``p_oof``           – ``p_ia`` on Train rows (strict 5-fold OOF), NaN on Val/Test.
* ``p_ia_calibrated`` – the round's per-fold ``reg_zplatt`` calibrated probability. Brier/ECE in
  ``round_{3,4}.json`` are computed on this column; ``run_benchmarks.py`` reports both.

The source files are never modified. Legacy registry entries (M1–M7 + ablations) are left untouched.
Every AUC / calibrated-Brier is checked against the round JSON before registering.

Selection provenance (stored in each entry's ``selection`` field, see ``docs/ITERATION_LOG.md``):

* **M8, M9, M11** are the *pre-registered* ``argmax S = (356·OOF + 76·Val)/432`` winners of their round
  and regime (frozen before that round's single Test evaluation).
* **M10** is *not* an S-winner: it is the highest-Val-AUC ensemble of R4 ``phot_all`` (the 3-architecture
  pure GP-Grid neural blend). Promoting it to a headline slot was decided after R4 Test was revealed.
* The choice of which round (R3 vs R4) supplies the ``lc_only``/``phot_all`` headline slots was also made
  after both Test sets were seen; the R4 pre-registered winners are registered as references so that
  nothing is hidden.

Usage: ``python scripts/register_round_models.py``
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from decam_snia.config import Paths
from decam_snia.io_utils import load_json, load_registry, save_predictions

PRE_REG = "pre-registered argmax S=(356*OOF_AUC+76*Val_AUC)/432 winner (frozen before Test)"

# key -> (round, regime, source model, model_num, headline, name, selection note)
ENTRIES = {
    "r3_blend_gp_heavy_3fam_lc_only": (
        3, "lc_only", "blend_gp_heavy_3fam", 8, True, "R3 GP+Sim5 Hybrid blend_gp_heavy_3fam (lc_only)",
        f"R3 lc_only {PRE_REG}"),
    "r3_blend_balanced_3fam_phot_all": (
        3, "phot_all", "blend_balanced_3fam", 9, True, "R3 GP+Sim5 Hybrid blend_balanced_3fam (phot_all)",
        f"R3 phot_all {PRE_REG}"),
    "r4_blend_gp_neural_3arch_phot_all": (
        4, "phot_all", "blend_gp_neural_3arch", 10, True, "R4 3-Arch GP-Neural blend_gp_neural_3arch (phot_all)",
        "R4 phot_all highest-Val-AUC ensemble (pure 3-architecture GP-Grid neural); NOT the S-winner "
        "(that is r4_blend_gp50_3fam_phot_all); promoted to headline after R4 Test was revealed"),
    "r4_blend_gp55_plus_joint5_des_matched": (
        4, "des_matched", "blend_gp55_plus_joint5", 11, True, "R4 GP+Sim5 Hybrid blend_gp55_plus_joint5 (des_matched)",
        f"R4 des_matched {PRE_REG}"),
    "r4_gp_patch_tfm_lc_only": (
        4, "lc_only", "gp_patch_tfm", None, False, "R4 GPPatchTransformer single model (lc_only)",
        "R4 single neural family member (reference, not selected)"),
    "r4_gp_patch_tfm_phot_all": (
        4, "phot_all", "gp_patch_tfm_host", None, False, "R4 GPPatchTransformer + host fusion (phot_all)",
        "R4 single neural family member (reference, not selected)"),
    "r4_gp_patch_tfm_des_matched": (
        4, "des_matched", "gp_patch_tfm_desm", None, False, "R4 GPPatchTransformer + DES-matched (des_matched)",
        "R4 single neural family member (reference, not selected)"),
    "r4_blend_gp55_3fam_lc_only": (
        4, "lc_only", "blend_gp55_3fam", None, False, "R4 GP+Sim5 Hybrid blend_gp55_3fam (lc_only)",
        f"R4 lc_only {PRE_REG}"),
    "r4_blend_gp50_3fam_phot_all": (
        4, "phot_all", "blend_gp50_3fam", None, False, "R4 GP+Sim5 Hybrid blend_gp50_3fam (phot_all)",
        f"R4 phot_all {PRE_REG}"),
    "r4_blend_gp_neural_3arch_des_matched": (
        4, "des_matched", "blend_gp_neural_3arch", None, False, "R4 3-Arch GP-Neural blend_gp_neural_3arch (des_matched)",
        "R4 des_matched pure 3-architecture GP-Grid neural ensemble (reference, not selected)"),
}
JSON_SPLIT = {"train": "oof_train", "val": "val", "test": "test"}


def standardize(src: pd.DataFrame) -> pd.DataFrame:
    need = {"snid", "split", "y", "p_ia", "p_ia_calibrated", "is_oof"}
    assert need <= set(src.columns), f"unexpected columns {list(src.columns)}"
    assert src.loc[src["split"] == "train", "is_oof"].all() and not src.loc[src["split"] != "train", "is_oof"].any()
    df = src[["snid", "split", "cv_fold", "y", "p_ia", "p_ia_calibrated"]].copy()
    df["p_oof"] = np.where(df["split"] == "train", df["p_ia"], np.nan)
    return df


def verify(df: pd.DataFrame, J: dict, tol: float = 6e-6) -> dict:
    out = {}
    for s, js in JSON_SPLIT.items():
        d = df[df["split"] == s]
        auc = roc_auc_score(d["y"], d["p_ia"])
        br = brier_score_loss(d["y"], d["p_ia_calibrated"])
        assert abs(auc - J[js]["roc_auc"]) < tol, (s, auc, J[js]["roc_auc"])
        assert abs(br - J[js]["brier"]) < tol, (s, br, J[js]["brier"])
        out[js] = {"n": int(len(d)), "roc_auc": J[js]["roc_auc"], "pr_auc": J[js]["pr_auc"],
                   "brier_calibrated": J[js]["brier"], "ece_calibrated": J[js]["ece"]}
    return out


def main() -> int:
    P = Paths()
    legacy = {k: v for k, v in load_registry(P).items() if k not in ENTRIES}
    rounds = {r: load_json(P.artifacts / "iterations" / f"round_{r}.json") for r in (3, 4)}
    for key, (rn, regime, model, num, headline, name, sel) in ENTRIES.items():
        R = rounds[rn]["regimes"][regime]
        J = R["models"][model]
        src_rel = f"artifacts/predictions/round{rn}_{regime}_{model}.parquet"
        df = standardize(pd.read_parquet(P.root / src_rel))
        checked = verify(df, J)
        meta = {"name": name, "group": f"round{rn}", "track": "A", "regime": regime, "model_num": num,
                "headline": headline, "predictor": None, "uncertainty": False, "round": rn,
                "source_model": model, "source_file": src_rel, "source_kind": J.get("kind"),
                "is_round_final_model": R.get("final_model") == model, "selection": sel,
                "selection_rule": R.get("selection_rule"), "n_weighted_score": (R.get("n_weighted_score") or {}).get(model),
                "round_json_metrics": checked,
                "note": "p_ia = raw blend prob (AUC source); p_ia_calibrated = per-fold reg_zplatt (round Brier/ECE source)"}
        out = save_predictions(key, df, meta, P)
        print(f"{'M%-2s' % num if num else 'ref':4s} {key:42s} <- {src_rel}  "
              f"OOF {checked['oof_train']['roc_auc']:.5f} Val {checked['val']['roc_auc']:.5f} Test {checked['test']['roc_auc']:.5f}"
              f"  -> {out.relative_to(P.root)}")
    after = load_registry(P)
    assert all(after[k] == v for k, v in legacy.items()), "legacy registry entries changed!"
    nums = sorted(m["model_num"] for m in after.values() if m.get("headline"))
    assert nums == list(range(1, 12)), nums
    print(f"registry: {len(after)} entries, headline model_num {nums}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
