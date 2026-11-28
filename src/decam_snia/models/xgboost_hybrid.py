"""XGBoost classifier wrapper (xgboost >= 3) for latent ``z``, ``g_obs`` and tabular features.

* binary (``binary:logistic`` / ``aucpr``) and 3-class (``multi:softprob`` / ``mlogloss``)
* ``scale_pos_weight`` (binary) and/or per-sample weights (Track B)
* early stopping on an explicit validation set (Val split, never Test) using logloss (aucpr also logged)
* Platt and isotonic calibration fit strictly on Val
* exact TreeSHAP via ``Booster.predict(..., pred_contribs=True)``
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from decam_snia.config import XGBConfig


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class XGBoostClassifierWrapper:
    def __init__(self, num_classes: int = 2, config: XGBConfig | None = None, feature_names=None,
                 seed: int = 42, scale_pos_weight: float | str | None = "auto", device: str = "cpu"):
        self.num_classes = num_classes
        self.cfg = config or XGBConfig()
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.seed = seed
        self.scale_pos_weight = scale_pos_weight
        self.device = device
        self.booster: xgb.Booster | None = None
        self.platt: LogisticRegression | None = None
        self.isotonic: IsotonicRegression | None = None
        self.best_iteration: int | None = None

    # ------------------------------------------------------------------ params
    def params(self, y: np.ndarray | None = None) -> dict:
        c = self.cfg
        p = {
            "tree_method": c.tree_method, "max_depth": c.max_depth, "eta": c.learning_rate,
            "subsample": c.subsample, "colsample_bytree": c.colsample_bytree,
            "min_child_weight": c.min_child_weight, "alpha": c.reg_alpha, "lambda": c.reg_lambda,
            "seed": self.seed, "device": self.device, "nthread": 4,
        }
        if self.num_classes == 2:
            # aucpr is logged, but early stopping uses the *last* metric (logloss): on a 76-object Val set
            # aucpr saturates within a few trees and stops training far too early (see report caveats).
            p.update(objective="binary:logistic", eval_metric=["aucpr", "logloss"])
            spw = self.scale_pos_weight
            if spw == "auto" and y is not None:
                pos = max(int((y == 1).sum()), 1)
                spw = float((y == 0).sum()) / pos
            if isinstance(spw, (int, float)):
                p["scale_pos_weight"] = float(spw)
        else:
            p.update(objective="multi:softprob", eval_metric="mlogloss", num_class=self.num_classes)
        return p

    def _dm(self, X, y=None, w=None) -> xgb.DMatrix:
        return xgb.DMatrix(np.asarray(X, np.float32), label=y, weight=w, missing=np.nan,
                           feature_names=self.feature_names)

    # ------------------------------------------------------------------ fit / predict
    def fit(self, X, y, X_val=None, y_val=None, sample_weight=None, val_weight=None,
            n_estimators: int | None = None) -> "XGBoostClassifierWrapper":
        y = np.asarray(y)
        dtr = self._dm(X, y, sample_weight)
        evals = [(dtr, "train")]
        es = None
        if X_val is not None:
            evals.append((self._dm(X_val, y_val, val_weight), "val"))
            es = self.cfg.early_stopping_rounds
        try:
            self.booster = xgb.train(self.params(y), dtr, num_boost_round=n_estimators or self.cfg.n_estimators,
                                     evals=evals, early_stopping_rounds=es, verbose_eval=False)
        except xgb.core.XGBoostError:
            if self.num_classes == 2:
                raise
            # xgboost's CUDA build can fail for multi:softprob on hosts with a CUDA driver but no
            # visible device; fall back to one-vs-rest binary boosters (normalized) on CPU.
            return self._fit_ovr(X, y, X_val, y_val, sample_weight, n_estimators)
        self.best_iteration = getattr(self.booster, "best_iteration", None)
        return self

    def _fit_ovr(self, X, y, X_val, y_val, sample_weight, n_estimators):
        self.ovr = []
        for c in range(self.num_classes):
            m = XGBoostClassifierWrapper(2, self.cfg, self.feature_names, self.seed, None, self.device)
            m.fit(X, (y == c).astype(int), X_val, None if y_val is None else (np.asarray(y_val) == c).astype(int),
                  sample_weight=sample_weight, n_estimators=n_estimators)
            self.ovr.append(m)
        self.booster = self.ovr[0].booster
        return self

    def _range(self):
        return (0, self.best_iteration + 1) if self.best_iteration is not None else (0, 0)

    def predict_raw(self, X) -> np.ndarray:
        if getattr(self, "ovr", None):
            P = np.stack([m.predict_raw(X) for m in self.ovr], 1)
            return P / P.sum(1, keepdims=True).clip(1e-12)
        p = self.booster.predict(self._dm(X), iteration_range=self._range())
        return p

    def predict_proba(self, X, calibration: str | None = None) -> np.ndarray:
        """Binary → ``P(Ia)`` vector; 3-class → ``[N, 3]`` softmax. ``calibration`` ∈ {None, platt, isotonic}."""
        p = self.predict_raw(X)
        if self.num_classes != 2 or calibration is None:
            return p
        if calibration == "platt":
            return self.platt.predict_proba(_logit(p)[:, None])[:, 1]
        if calibration == "isotonic":
            return self.isotonic.predict(p)
        raise ValueError(calibration)

    def predict_ia(self, X, calibration: str | None = None) -> np.ndarray:
        """Merged Ia probability (binary P(Ia), or ``P(1) + P(2)`` for the 3-class head)."""
        p = self.predict_proba(X, calibration)
        return p if p.ndim == 1 else p[:, 1:].sum(1)

    def fit_calibration(self, X_val, y_val) -> "XGBoostClassifierWrapper":
        """Fit Platt + isotonic on the **Val** split raw probabilities (binary only)."""
        p = self.predict_raw(X_val)
        if p.ndim > 1:
            p = p[:, 1:].sum(1)
        y_val = np.asarray(y_val)
        self.platt = LogisticRegression(C=1e4).fit(_logit(p)[:, None], y_val)
        self.isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y_val)
        return self

    # ------------------------------------------------------------------ TreeSHAP
    def shap_values(self, X) -> np.ndarray:
        """Exact TreeSHAP ``[N, F+1]`` (last column = bias) in margin (log-odds) space."""
        return self.booster.predict(self._dm(X), pred_contribs=True, iteration_range=self._range())

    def predict_margin(self, X) -> np.ndarray:
        return self.booster.predict(self._dm(X), output_margin=True, iteration_range=self._range())

    def feature_importance(self, kind: str = "total_gain") -> dict:
        return self.booster.get_score(importance_type=kind)

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ovr = getattr(self, "ovr", None)
        is_ovr = bool(ovr)
        if is_ovr:
            for c, m in enumerate(ovr):
                m.booster.save_model(str(path.with_name(f"{path.stem}.ovr_{c}.json")))
        else:
            self.booster.save_model(str(path.with_suffix(".json")))
        meta = {
            "num_classes": self.num_classes,
            "cfg": asdict(self.cfg),
            "feature_names": self.feature_names,
            "seed": self.seed,
            "best_iteration": self.best_iteration,
            "is_ovr": is_ovr,
            "ovr_best_iterations": [m.best_iteration for m in ovr] if is_ovr else None,
        }
        path.with_suffix(".meta.json").write_text(json.dumps(meta))
        with open(path.with_suffix(".calib.pkl"), "wb") as fh:
            pickle.dump({"platt": self.platt, "isotonic": self.isotonic}, fh)

    @classmethod
    def load(cls, path: str | Path) -> "XGBoostClassifierWrapper":
        path = Path(path)
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        obj = cls(meta["num_classes"], XGBConfig(**meta["cfg"]), meta["feature_names"], meta["seed"])
        if meta.get("is_ovr"):
            obj.ovr = []
            best_iters = meta.get("ovr_best_iterations") or [None] * obj.num_classes
            for c in range(obj.num_classes):
                m = cls(2, obj.cfg, obj.feature_names, obj.seed, None, obj.device)
                m.booster = xgb.Booster()
                m.booster.load_model(str(path.with_name(f"{path.stem}.ovr_{c}.json")))
                m.best_iteration = best_iters[c]
                obj.ovr.append(m)
            obj.booster = obj.ovr[0].booster
        else:
            obj.booster = xgb.Booster()
            obj.booster.load_model(str(path.with_suffix(".json")))
        obj.best_iteration = meta["best_iteration"]
        cp = path.with_suffix(".calib.pkl")
        if cp.exists():
            with open(cp, "rb") as fh:
                d = pickle.load(fh)
            obj.platt, obj.isotonic = d["platt"], d["isotonic"]
        return obj


def oof_predict_xgb(X: np.ndarray, y: np.ndarray, folds: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
                    num_classes: int = 2, config: XGBConfig | None = None, feature_names=None,
                    sample_weight: np.ndarray | None = None, seed: int = 42) -> np.ndarray:
    """K-fold OOF Ia probabilities on the Train rows (each fold model never sees its fold)."""
    out = np.full(len(y), np.nan)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        m = XGBoostClassifierWrapper(num_classes, config, feature_names, seed)
        m.fit(X[tr], y[tr], X_val, y_val, sample_weight=None if sample_weight is None else sample_weight[tr])
        out[te] = m.predict_ia(X[te])
    return out
