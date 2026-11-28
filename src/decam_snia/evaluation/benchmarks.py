"""Benchmark assembly: Track A/B metrics, bootstrap CIs, calibration, stratification, OOD, DES concordance.

Inputs are the standardized prediction files (``artifacts/predictions/*.parquet`` + registry). Every
Test metric uses ``τ*`` tuned on the spectroscopic **Val** split; calibrators (Platt / isotonic) are
also fit on Val only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from decam_snia.config import Paths, get_device
from decam_snia.data.tracks import track_a_frame
from decam_snia.evaluation.metrics import binary_metrics, bootstrap_ci, multiclass_macro_f1, tune_threshold_f1
from decam_snia.evaluation.uncertainty import OOD_GROUPS, ood_auroc

DES_REFERENCES = {
    "prob_snn_main": "DES SuperNNova (PROB_SNNTRAINV19_z_TRAINDES_V19, sim-trained, host-z)",
    "prob_snn_v19": "DES SuperNNova V19 (tag 1.3, host-z)",
    "prob_scone": "DES SCONE (tag 1.3)",
    "prob_snirf_v19": "DES SNIRF V19 (tag 1.3)",
    "prob_snn_noz_ens": "Möller+2024 SuperNNova no-z ensemble",
}
TABLE_METRICS = ("roc_auc", "pr_auc", "purity_at_eff90", "purity_at_eff95", "f1_tau05", "f1_tau_star", "brier", "ece")


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrate_on_val(p_val, y_val, p_test) -> dict:
    out = {"raw": p_test}
    if len(np.unique(y_val)) == 2:
        pl = LogisticRegression(C=1e4).fit(_logit(p_val)[:, None], y_val)
        out["platt"] = pl.predict_proba(_logit(p_test)[:, None])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_val, y_val)
        out["isotonic"] = iso.predict(p_test)
    return out


class Evaluator:
    """Holds the catalog + Track A frames and evaluates any ``snid → p_ia`` prediction frame."""

    def __init__(self, cat: pd.DataFrame, n_boot: int = 1000, seed: int = 42):
        self.cat = cat
        self.c = cat.set_index("snid")
        self.A = {s: track_a_frame(cat, s) for s in ("train", "val", "test")}
        self.n_boot, self.seed = n_boot, seed

    def p(self, pred: pd.DataFrame, split: str, col: str = "p_ia") -> np.ndarray:
        d = pred.set_index("snid")
        return d.reindex(self.A[split]["snid"])[col].to_numpy(np.float64)

    def evaluate(self, pred: pd.DataFrame, with_ci: bool = True) -> dict:
        yv, yt = self.A["val"]["y"].to_numpy(), self.A["test"]["y"].to_numpy()
        pv, pt = self.p(pred, "val"), self.p(pred, "test")
        tau = tune_threshold_f1(yv, pv) if np.isfinite(pv).all() else 0.5
        res = {"tau_star": tau, "val": binary_metrics(yv, pv, tau), "test": binary_metrics(yt, pt, tau)}
        if with_ci:
            res["test_ci"] = bootstrap_ci(yt, pt, tau, self.n_boot, seed=self.seed)
        if "p_oof" in pred:
            po = self.p(pred, "train", "p_oof")
            if np.isfinite(po).all():
                yo = self.A["train"]["y"].to_numpy()
                res["oof_train"] = binary_metrics(yo, po, tune_threshold_f1(yo, po))
        cal = calibrate_on_val(pv, yv, pt)
        res["calibration"] = {k: {"brier": binary_metrics(yt, v, tau)["brier"], "ece": binary_metrics(yt, v, tau)["ece"]}
                              for k, v in cal.items()}
        # stratification + sensitivity subsets on Test
        T = self.A["test"]
        res["strata"] = {}
        for name, mask in (("shallow", T["field_tier"] == "shallow"), ("deep", T["field_tier"] == "deep"),
                           ("strict_non_ia", T["is_spec_ia"] | T["is_spec_non_ia_strict"]),
                           ("normal_ia_only", ~T["is_peculiar_ia"])):
            m = mask.to_numpy()
            if len(np.unique(yt[m])) == 2:
                r = binary_metrics(yt[m], pt[m], tau)
                res["strata"][name] = {k: r[k] for k in ("n", "n_pos", "roc_auc", "pr_auc", "f1_tau_star",
                                                         "purity_at_eff90", "brier")}
        return res

    # ------------------------------------------------------------------ diagnostics
    def ambiguous_snia(self, pred: pd.DataFrame) -> dict:
        """How the model scores the 59 ``SNIa?`` (SNTYPE 101) objects excluded from Track A truth."""
        amb = self.cat[(self.cat["sntype"] == 101) & self.cat["has_valid_lc"]]
        p = pred.set_index("snid").reindex(amb["snid"])["p_ia"].to_numpy()
        snn = amb["prob_snn_main"].to_numpy()
        ok = np.isfinite(snn)
        return {"n": int(len(amb)), "mean_p_ia": float(np.nanmean(p)), "median_p_ia": float(np.nanmedian(p)),
                "frac_p_gt_0.5": float(np.nanmean(p > 0.5)), "frac_p_gt_0.9": float(np.nanmean(p > 0.9)),
                "des_snn_frac_gt_0.5": float(np.mean(snn[ok] > 0.5)), "n_des_snn": int(ok.sum()),
                "agreement_with_des_snn_at_0.5": float(np.mean((p[ok] > 0.5) == (snn[ok] > 0.5))) if ok.any() else None,
                "by_split": {s: float(np.nanmean(p[(amb["split"] == s).to_numpy()]))
                             for s in ("train", "val", "test")}}

    def ood(self, pred: pd.DataFrame, extra_scores: dict | None = None) -> dict:
        """OOD AUROC on Test: rare/non-SN spec classes (AGN/SLSN/TDE/M-Star) vs SNIa + CC SNe, and
        untyped ``label == 0`` Test transients vs SNIa + CC (pooled Val+Test also reported)."""
        d = pred.set_index("snid")
        out = {}
        for pool in (("test",), ("val", "test")):
            c = self.cat[self.cat["split"].isin(pool) & self.cat["has_valid_lc"]]
            grp = c["spec_subtype_group"].to_numpy()
            ind = np.isin(grp, ["SNIa", "SNIa-pec", "CC_II", "CC_Ibc"])
            rare = np.isin(grp, OOD_GROUPS)
            untyped0 = (grp == "Untyped") & (c["label"].to_numpy() == 0)
            scores = {k: d.reindex(c["snid"])[k].to_numpy() for k in ("entropy", "mi", "p_std") if k in d}
            for k, v in (extra_scores or {}).items():
                scores[k] = v.reindex(c["snid"]).to_numpy()
            r = {}
            for k, s in scores.items():
                if not np.isfinite(s[ind | rare]).any():
                    continue
                m1 = ind | rare
                m2 = ind | untyped0
                with np.errstate(all="ignore"):
                    pass
                r[k] = {"auroc_rare_vs_id": ood_auroc(s[m1], rare[m1]), "auroc_untyped0_vs_id": ood_auroc(s[m2], untyped0[m2]),
                        "median_id": float(np.nanmedian(s[ind])), "median_rare": float(np.nanmedian(s[rare])),
                        "median_untyped0": float(np.nanmedian(s[untyped0])) if np.isfinite(s[untyped0]).any() else None, "n_rare": int(rare.sum()), "n_id": int(ind.sum())}
            out["+".join(pool)] = r
        return out

    def concordance(self, pred: pd.DataFrame) -> dict:
        """Agreement with DES PROB_SNN* / Möller+24 over all Test objects with both probabilities."""
        c = self.cat[(self.cat["split"] == "test") & self.cat["has_valid_lc"]]
        p = pred.set_index("snid").reindex(c["snid"])["p_ia"].to_numpy()
        out = {}
        for col in ("prob_snn_main", "prob_snn_noz_ens", "prob_scone"):
            q = c[col].to_numpy(np.float64)
            ok = np.isfinite(q) & np.isfinite(p)
            if ok.sum() < 5:
                continue
            out[col] = {"n": int(ok.sum()), "pearson": float(pearsonr(p[ok], q[ok])[0]),
                        "spearman": float(spearmanr(p[ok], q[ok])[0]),
                        "agree_at_0.5": float(np.mean((p[ok] > 0.5) == (q[ok] > 0.5)))}
        return out

    def three_class(self, pred: pd.DataFrame) -> dict | None:
        if "p3_0" not in pred:
            return None
        c = self.cat[(self.cat["split"] == "test") & self.cat["has_valid_lc"] & ~self.cat["is_ambiguous_spec"]]
        d = pred.set_index("snid").reindex(c["snid"])
        P3 = d[["p3_0", "p3_1", "p3_2"]].to_numpy()
        r = multiclass_macro_f1(c["label"].to_numpy(), P3)
        r["n"] = int(len(c))
        return r

    def des_reference_rows(self) -> dict:
        """Metrics of the official DES probabilities on the overlapping spectroscopic Test (and Val) objects."""
        out = {}
        for col, name in DES_REFERENCES.items():
            r = {}
            for s in ("val", "test"):
                A = self.A[s]
                q = A[col].to_numpy(np.float64)
                ok = np.isfinite(q)
                if ok.sum() < 10:
                    continue
                yy = A["y"].to_numpy()[ok]
                if len(np.unique(yy)) < 2:
                    # tag-1.3 / Möller+24 files only cover Hubble-diagram (Ia-like) objects: AUC undefined
                    r[s] = {"coverage": f"{int(ok.sum())}/{len(A)} (Ia only)", "n": int(ok.sum()),
                            "efficiency_at_0.5_on_covered_ia": float(np.mean(q[ok][yy == 1] > 0.5)) if (yy == 1).any() else None}
                    continue
                r[s] = binary_metrics(yy, q[ok], 0.5)
                r[s]["coverage"] = f"{int(ok.sum())}/{len(A)}"
            if r:
                out[col] = {"name": name, **r}
        return out


# ---------------------------------------------------------------------------------------------- predictors
def load_predictor(entry: dict, paths: Paths | None = None, device=None):
    """Rebuild ``lcs -> P(Ia)`` from a registry ``predictor`` entry (used for early-epoch evaluation)."""
    import torch

    from decam_snia.evaluation.uncertainty import predictive_stats
    from decam_snia.features.tabular_features import gobs_features, tabular_features
    from decam_snia.models.xgboost_hybrid import XGBoostClassifierWrapper
    from decam_snia.training.finetune_transformer import transformer_outputs
    from decam_snia.training.pretrain_transformer import load_transformer
    from decam_snia.training.train_rnn import RNNPredictor
    from decam_snia.training.train_xgboost import assemble

    paths = paths or Paths()
    device = device or get_device()
    pr = entry["predictor"]
    root = paths.root
    use_mc = bool(entry.get("uncertainty"))

    def R(p):
        return root / p if not Path(p).is_absolute() else Path(p)

    if pr["type"] == "rnn":
        rp = RNNPredictor.load(R(pr["path"]), device)
        if not use_mc:
            return rp

        def rnn_mc(lcs):
            torch.manual_seed(42)
            return rp(lcs, n_samples=50)

        return rnn_mc
    if pr["type"] == "tabular_xgb":
        m = XGBoostClassifierWrapper.load(R(pr["xgb"]))
        return lambda lcs: m.predict_ia(assemble(pr["kind"], tab=np.stack([tabular_features(lc) for lc in lcs])))
    folds = [load_transformer(R(p), device) for p in pr["folds"]]

    def latents(lcs, mc_samples: int = 0):
        return [transformer_outputs(mod, lcs, sc, device, mc_samples=mc_samples) for mod, sc, _ in folds]

    if pr["type"] == "transformer_linear":
        if not use_mc:
            return lambda lcs: np.mean([o["p_ia"] for o in latents(lcs)], 0)

        def tf_lin_mc(lcs):
            torch.manual_seed(42)
            samp = np.concatenate([o["mc_samples"] for o in latents(lcs, mc_samples=20)], axis=0)
            return predictive_stats(samp)["p_mean"]

        return tf_lin_mc
    if pr["type"] == "transformer_xgb":
        m = XGBoostClassifierWrapper.load(R(pr["xgb"]))

        def f(lcs):
            z = np.mean([o["z"] for o in latents(lcs)], 0)
            G = np.stack([gobs_features(lc) for lc in lcs])
            return m.predict_ia(assemble(pr["kind"], z=z, gobs=G))
        return f
    if pr["type"] == "transformer_xgb_paired":
        ms = [XGBoostClassifierWrapper.load(R(p)) for p in pr["xgbs"]]

        def g(lcs):
            G = np.stack([gobs_features(lc) for lc in lcs])
            return np.mean([m.predict_ia(assemble(pr["kind"], z=o["z"], gobs=G)) for m, o in zip(ms, latents(lcs))], 0)
        return g
    raise ValueError(pr["type"])


def flatten_row(name: str, key: str, res: dict, extra: dict | None = None) -> dict:
    row = {"model": name, "key": key, **(extra or {})}
    for m in TABLE_METRICS:
        row[f"test_{m}"] = res["test"][m]
        if "test_ci" in res and m in res["test_ci"]:
            row[f"test_{m}_lo"], row[f"test_{m}_hi"] = res["test_ci"][m]
        if "oof_train" in res:
            row[f"oof_{m}"] = res["oof_train"][m]
        row[f"val_{m}"] = res["val"][m]
    row["tau_star"] = res["tau_star"]
    for k in ("platt", "isotonic"):
        if k in res.get("calibration", {}):
            row[f"test_brier_{k}"] = res["calibration"][k]["brier"]
            row[f"test_ece_{k}"] = res["calibration"][k]["ece"]
    for s in ("shallow", "deep"):
        if s in res.get("strata", {}):
            row[f"test_roc_auc_{s}"] = res["strata"][s]["roc_auc"]
            row[f"test_pr_auc_{s}"] = res["strata"][s]["pr_auc"]
    return row
