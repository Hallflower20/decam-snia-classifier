"""Strict, fold-decoupled 5-fold CV harness for Track A (Round 1).

Contract
--------
* Outer folds are the fixed ``cv_fold ∈ {0..4}`` of Track A ``split == "train"`` (n = 356).
* Inside fold ``k``: ``tr_k = folds != k`` and ``te_k = folds == k``. **Everything** that is fit –
  scalers / imputers / quantile transforms, early-stopping iteration counts (inner stratified
  K-fold *inside* ``tr_k``), hyper-parameter choices and stacking meta-learners – sees only
  ``tr_k`` rows (+ simulations, which contain zero real SNIDs). ``te_k``, ``Val`` and ``Test`` are
  only ever *predicted*.
* Stacking is strictly fold-paired: the fold-``k`` meta-learner is trained on inner-OOF member
  predictions computed *inside* ``tr_k`` and applied to the fold-``k`` member predictions of
  ``te_k`` / ``Val`` / ``Test``. Stage-1 OOF predictions of other folds are never used.
* ``Val`` / ``Test`` predictions are the mean over the five fold models (probability space).

Every fit is logged in a :class:`FitAudit` (SNIDs used for fitting / early stopping) and
:func:`FitAudit.assert_clean` proves zero overlap with ``te_k`` / ``Val`` / ``Test``.

Round 2 additions
-----------------
* **Unbiased inner-OOF** (``MemberSpec.nested_es``, default on): the inner model that predicts
  ``ip[b]`` is early-stopped on an inner-inner split carved from ``tr_k \ b`` – never on ``b``.
* **5-class joint models** (``n_classes=5``): ``0 SNIa, 1 CC_II, 2 CC_Ibc, 3 PecIa`` (sims) and
  ``4 Real_Other_NonIa`` (real ``tr_k`` rows only). Real CC rows share the sim CC heads.
  ``predict`` always returns ``p_Ia`` (class 0 in 5-class, class 1 in binary).
* **Sim weights** (``sim_weighting="subtype"``): SNIa = 1/2 of the sim weight, each present non-Ia
  subtype an equal share of the other half; optional fold-isolated **propensity** factor
  ``odds^p`` from a cross-fitted domain classifier (fit rows of this fit vs sims, zero target labels),
  clipped to ``[p5, p95]`` and renormalized inside each subtype.
* **Extra rows hook** (``extra_fn``) for fold-isolated Track B pseudo-labels; every extra SNID is
  logged in the audit (purpose ``trackb_pseudo``).
* :class:`TorchMLP` (sample-weighted), :func:`calibrate_member` (fold-``tr_k`` Platt / temperature
  scaling on inner-OOF logits), :func:`stack_simplex_nested` (SLSQP simplex meta-learner) and
  :func:`blend_groups`.

Round 3 additions
-----------------
* :func:`calibrate_member` ``mode="sd_scale"``: zero-intercept, fold-``tr_k`` logit standardization
  ``z_cal = (σ_target / sd_k) · z`` with ``sd_k`` the std of the member's inner-OOF logits inside
  ``tr_k`` (no intercept drift, sign/ranking of every fold preserved, every family at ``σ = 3.5``).
  ``mode="reg_zplatt"``: empirical-prior (unweighted) strongly L2-regularized Platt scaling on the
  inner-OOF-standardized logit, used only for post-ensemble probability reporting (Brier / ECE / τ=0.5).
  ``mode="platt"`` (default) is the unchanged Round 2 class-balanced Platt.
* :class:`PrunedKernel` (``rbf_svm`` / ``enet`` / ``logreg_clean``): fold-isolated univariate top-k
  screening → median impute → ``QuantileTransformer(normal)`` → ``StandardScaler`` → clip ±5 (no
  ``MissingIndicator``) → RBF-SVM / elastic-net / L2 logistic.
* ``stack_ridge`` / ``stack_simplex_nested`` ``return_inner=True``: in-``tr_k`` meta predictions on the
  inner-OOF logits (used only to fit the post-ensemble probability calibration inside ``tr_k``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.model_selection import StratifiedKFold

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


# --------------------------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------------------------
@dataclass
class FitAudit:
    """Record of which real SNIDs touched each fit (training, scaling or early stopping)."""

    val_snids: set = field(default_factory=set)
    test_snids: set = field(default_factory=set)
    records: list = field(default_factory=list)

    def log(self, model: str, fold: int, purpose: str, snids, te_snids) -> None:
        self.records.append({"model": model, "fold": int(fold), "purpose": purpose,
                             "snids": set(int(s) for s in np.asarray(snids).tolist()),
                             "te_snids": set(int(s) for s in np.asarray(te_snids).tolist())})

    def violations(self) -> list[dict]:
        bad = []
        for r in self.records:
            leak = r["snids"] & (r["te_snids"] | self.val_snids | self.test_snids)
            if leak:
                bad.append({"model": r["model"], "fold": r["fold"], "purpose": r["purpose"], "n_leak": len(leak)})
        return bad

    def assert_clean(self) -> None:
        v = self.violations()
        if v:
            raise AssertionError(f"strict-CV leakage detected: {v[:5]}")

    def summary(self) -> dict:
        return {"n_fit_records": len(self.records), "violations": self.violations(),
                "models": sorted({r["model"] for r in self.records})}


# --------------------------------------------------------------------------------------------
# Data container
# --------------------------------------------------------------------------------------------
@dataclass
class TrackAData:
    """Row-aligned Track A matrices for one feature view."""

    X_tr: np.ndarray
    y_tr: np.ndarray
    folds: np.ndarray
    snid_tr: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    snid_val: np.ndarray
    X_te: np.ndarray
    snid_te: np.ndarray
    names: list
    X_sim: np.ndarray | None = None
    y_sim: np.ndarray | None = None
    w_sim: np.ndarray | None = None
    y5_tr: np.ndarray | None = None      # real 5-class labels (training rows only, never a feature)
    y_sim4: np.ndarray | None = None     # sim 4-class labels 0..3

    def __post_init__(self):
        assert len(self.X_tr) == len(self.y_tr) == len(self.folds) == len(self.snid_tr)
        assert not (set(self.snid_tr) & set(self.snid_val)) and not (set(self.snid_tr) & set(self.snid_te))
        assert not (set(self.snid_val) & set(self.snid_te))
        self._prop_cache = {}


def inner_folds(y: np.ndarray, n_splits: int = 3, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified inner splits of ``tr_k`` (indices relative to ``tr_k``)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def class_balance_weights(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    w = np.ones(len(y))
    for c in np.unique(y):
        w[y == c] = len(y) / (2.0 * (y == c).sum())
    return w


# --------------------------------------------------------------------------------------------
# Model factories
# --------------------------------------------------------------------------------------------
GBDT_DEFAULTS = {
    "xgb": dict(n_estimators=600, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5,
                min_child_weight=2.0, reg_alpha=0.5, reg_lambda=3.0),
    "lgbm": dict(n_estimators=600, num_leaves=7, max_depth=3, learning_rate=0.03, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.5, min_child_samples=8, reg_alpha=0.5, reg_lambda=3.0),
    "cat": dict(iterations=800, depth=4, learning_rate=0.04, l2_leaf_reg=5.0, rsm=0.5),
    "hgb": dict(max_iter=400, max_depth=3, learning_rate=0.04, l2_regularization=1.0, min_samples_leaf=8,
                max_features=0.5),
}


def _n_iter_key(kind):
    return {"xgb": "n_estimators", "lgbm": "n_estimators", "cat": "iterations", "hgb": "max_iter"}[kind]


class GBDT:
    """Thin uniform wrapper (XGBoost / LightGBM / CatBoost / sklearn HGB) with optional early stopping.

    ``n_classes == 2``: binary, ``predict`` = P(y = 1). ``n_classes > 2``: multi-class softmax with
    class 0 = SNIa, ``predict`` = P(class 0) and :meth:`predict_proba_all` the full matrix.
    """

    def __init__(self, kind: str, params: dict | None = None, seed: int = 0, n_jobs: int = 8, n_classes: int = 2):
        self.kind = kind
        self.params = {**GBDT_DEFAULTS[kind], **(params or {})}
        self.seed, self.n_jobs, self.n_classes = seed, n_jobs, n_classes
        self.model = None
        self.best_iter = None

    @property
    def multi(self):
        return self.n_classes > 2

    def _make(self, n_iter=None):
        p = dict(self.params)
        if n_iter is not None:
            p[_n_iter_key(self.kind)] = int(max(n_iter, 10))
        if self.kind == "xgb":
            from xgboost import XGBClassifier
            obj = dict(objective="multi:softprob", num_class=self.n_classes, eval_metric="mlogloss") if self.multi \
                else dict(objective="binary:logistic", eval_metric="logloss")
            return XGBClassifier(**p, **obj, tree_method="hist", random_state=self.seed, n_jobs=self.n_jobs,
                                 verbosity=0)
        if self.kind == "lgbm":
            from lightgbm import LGBMClassifier
            obj = dict(objective="multiclass", num_class=self.n_classes) if self.multi else dict(objective="binary")
            return LGBMClassifier(**p, **obj, random_state=self.seed, n_jobs=self.n_jobs, verbose=-1)
        if self.kind == "cat":
            from catboost import CatBoostClassifier
            return CatBoostClassifier(**p, loss_function="MultiClass" if self.multi else "Logloss",
                                      random_seed=self.seed, verbose=False, thread_count=self.n_jobs,
                                      allow_writing_files=False)
        if self.kind == "hgb":
            from sklearn.ensemble import HistGradientBoostingClassifier
            return HistGradientBoostingClassifier(**p, early_stopping=False, random_state=self.seed)
        raise ValueError(self.kind)

    def fit(self, X, y, w=None, X_es=None, y_es=None, w_es=None) -> "GBDT":
        m = self._make()
        if X_es is None:
            self._fit_plain(m, X, y, w)
            self.model = m
            return self
        if self.kind == "xgb":
            m.set_params(early_stopping_rounds=60)
            m.fit(X, y, sample_weight=w, eval_set=[(X_es, y_es)], sample_weight_eval_set=[w_es], verbose=False)
            self.best_iter = int(m.best_iteration) + 1
        elif self.kind == "lgbm":
            import lightgbm as lgb
            m.fit(X, y, sample_weight=w, eval_set=[(X_es, y_es)], eval_sample_weight=[w_es],
                  callbacks=[lgb.early_stopping(60, verbose=False)])
            self.best_iter = int(m.best_iteration_ or m.n_estimators)
        elif self.kind == "cat":
            from catboost import Pool
            m.fit(X, y, sample_weight=w, eval_set=Pool(X_es, y_es, weight=w_es), early_stopping_rounds=80,
                  use_best_model=True)
            self.best_iter = int(m.get_best_iteration()) + 1
        elif self.kind == "hgb":
            # staged (weighted) log-loss on the early-stopping split
            self._fit_plain(m, X, y, w)
            from sklearn.metrics import log_loss
            labels = list(range(self.n_classes))
            losses = [log_loss(y_es, p if self.multi else p[:, 1], sample_weight=w_es, labels=labels if self.multi
                               else [0, 1]) for p in m.staged_predict_proba(X_es)]
            self.best_iter = int(np.argmin(losses)) + 1
        self.model = m
        return self

    def _fit_plain(self, m, X, y, w):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X, y, sample_weight=w)

    def refit(self, X, y, w, n_iter) -> "GBDT":
        m = self._make(n_iter)
        self._fit_plain(m, X, y, w)
        self.model = m
        self.best_iter = n_iter
        return self

    def predict_proba_all(self, X) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = np.asarray(self.model.predict_proba(X), np.float64)
        if self.multi and p.shape[1] < self.n_classes:  # a class absent from training
            full = np.zeros((len(p), self.n_classes))
            full[:, np.asarray(self.model.classes_, int)] = p
            p = full
        return p

    def predict(self, X) -> np.ndarray:
        p = self.predict_proba_all(X)
        if self.multi:
            return p[:, 0] / np.clip(p.sum(1), 1e-12, None)
        return p[:, 1]


class LinearOrMLP:
    """``MissingIndicator`` + median imputation + ``QuantileTransformer(normal)`` → L2-logistic or MLP.

    Every transform is fit on the rows passed to :meth:`fit` (``tr_k`` only).
    """

    def __init__(self, kind: str = "logreg", C: float = 0.05, seed: int = 0, hidden=(64, 32), alpha: float = 1e-2):
        self.kind, self.C, self.seed, self.hidden, self.alpha = kind, C, seed, hidden, alpha

    def fit(self, X, y, w=None, **_):
        from sklearn.impute import SimpleImputer, MissingIndicator
        from sklearn.preprocessing import QuantileTransformer, StandardScaler
        X = np.asarray(X, np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        self.keep = np.isfinite(X).mean(0) > 0.05
        Xk = X[:, self.keep]
        self.ind = MissingIndicator(features="missing-only", error_on_new=False).fit(Xk)
        self.imp = SimpleImputer(strategy="median").fit(Xk)
        self.qt = QuantileTransformer(n_quantiles=min(200, len(X)), output_distribution="normal",
                                      random_state=self.seed).fit(self.imp.transform(Xk))
        Z = self._z(X, fit_scaler=True)
        if self.kind == "logreg":
            from sklearn.linear_model import LogisticRegression
            # ``w`` already carries the class balance (class_balance_weights) -> no class_weight here
            self.m = LogisticRegression(C=self.C, max_iter=4000, class_weight=None if w is not None else "balanced")
            self.m.fit(Z, y, sample_weight=w)
        else:
            from sklearn.neural_network import MLPClassifier
            ms = []
            for s in range(5):
                m = MLPClassifier(hidden_layer_sizes=self.hidden, alpha=self.alpha, max_iter=600,
                                  early_stopping=True, validation_fraction=0.2, n_iter_no_change=30,
                                  random_state=self.seed + s, learning_rate_init=1e-3)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m.fit(Z, y)
                ms.append(m)
            self.m = ms
        return self

    def _z(self, X, fit_scaler=False):
        from sklearn.preprocessing import StandardScaler
        X = np.asarray(X, np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        Xk = X[:, self.keep]
        Z = np.concatenate([self.qt.transform(self.imp.transform(Xk)), self.ind.transform(Xk).astype(float)], 1)
        if fit_scaler:
            self.sc = StandardScaler().fit(Z)
        return np.clip(self.sc.transform(Z), -6, 6)

    def predict(self, X):
        Z = self._z(X)
        if self.kind == "logreg":
            return self.m.predict_proba(Z)[:, 1]
        return sigmoid(np.mean([logit(m.predict_proba(Z)[:, 1]) for m in self.m], 0))


class TorchMLP(LinearOrMLP):
    """Sample-weighted PyTorch tabular MLP (same tr_k-fit preprocessing as :class:`LinearOrMLP`).

    2 hidden layers + dropout, AdamW (weight decay) with cosine LR decay, a fixed number of
    full-batch epochs (no early stopping) and a 5-seed logit average.
    """

    def __init__(self, hidden=(128, 64), dropout: float = 0.25, weight_decay: float = 1e-2, lr: float = 3e-3,
                 epochs: int = 300, n_seeds: int = 5, seed: int = 0, **_):
        super().__init__("mlp", seed=seed)
        self.hidden, self.dropout, self.wd, self.lr, self.epochs, self.n_seeds = hidden, dropout, weight_decay, lr, \
            epochs, n_seeds

    def fit(self, X, y, w=None, **_):
        import torch
        import torch.nn as nn
        X = np.asarray(X, np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        from sklearn.impute import MissingIndicator, SimpleImputer
        from sklearn.preprocessing import QuantileTransformer
        self.keep = np.isfinite(X).mean(0) > 0.05
        Xk = X[:, self.keep]
        self.ind = MissingIndicator(features="missing-only", error_on_new=False).fit(Xk)
        self.imp = SimpleImputer(strategy="median").fit(Xk)
        self.qt = QuantileTransformer(n_quantiles=min(200, len(X)), output_distribution="normal",
                                      random_state=self.seed).fit(self.imp.transform(Xk))
        Z = torch.tensor(self._z(X, fit_scaler=True), dtype=torch.float32)
        yt = torch.tensor(np.asarray(y), dtype=torch.float32)
        wt = torch.tensor(np.ones(len(y)) if w is None else np.asarray(w), dtype=torch.float32)
        wt = wt / wt.mean()
        self.nets = []
        for s in range(self.n_seeds):
            torch.manual_seed(self.seed * 100 + s)
            layers, d = [], Z.shape[1]
            for h in self.hidden:
                layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(self.dropout)]
                d = h
            net = nn.Sequential(nn.Dropout(0.1), *layers, nn.Linear(d, 1))
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs, eta_min=self.lr * 0.01)
            for _ in range(self.epochs):
                net.train()
                loss = (nn.functional.binary_cross_entropy_with_logits(net(Z).squeeze(-1), yt, reduction="none")
                        * wt).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
            self.nets.append(net.eval())
        self.kind = "torch_mlp"
        return self

    def predict(self, X):
        import torch
        Z = torch.tensor(self._z(X), dtype=torch.float32)
        with torch.no_grad():
            lg = np.mean([net(Z).squeeze(-1).numpy() for net in self.nets], 0)
        return sigmoid(lg)


class PrunedKernel:
    """Round 3 kernel / linear member without ``MissingIndicator`` blow-up.

    Every statistic is fit on the rows passed to :meth:`fit` (``tr_k`` or an inner split of it):
    drop columns with finite fraction ``<= 0.05``; keep the ``top_k`` columns by univariate
    ``max(AUC, 1 - AUC)`` on their finite values; ``SimpleImputer(median)`` →
    ``QuantileTransformer(normal)`` → ``StandardScaler`` → ``clip(-5, 5)``.

    ``kind``: ``rbf_svm`` (``SVC(C, rbf)``, class-balanced sample weights; probability
    ``σ(2.5 · (d - μ_fit) / sd_fit)`` with the decision-function moments of the fit rows),
    ``enet`` (elastic-net logistic, ``l1_ratio``, saga) or ``logreg_clean`` (L2 logistic).

    Round 4 column selection (``sel_mode``; every statistic still fit on the :meth:`fit` rows only):

    * ``"topk"`` (default, Round 3) – univariate top-``top_k`` screening;
    * ``"all"`` – every column with finite fraction ``> 0.05`` (no supervised screening);
    * ``"corr"`` – greedy de-correlation: columns visited in descending univariate AUC, a column is
      kept only if ``|r| < max_corr`` (Pearson on the quantile-normal transformed fit rows) with every
      already kept column; at most ``top_k`` columns.

    ``pca_var`` (e.g. ``0.95``): unsupervised ``PCA(n_components=pca_var, whiten=False)`` on the
    standardized fit rows, applied after selection (never whitened).
    """

    KINDS = ("rbf_svm", "enet", "logreg_clean")
    SEL_MODES = ("topk", "all", "corr")

    def __init__(self, kind: str = "rbf_svm", top_k: int = 80, C: float | None = None, l1_ratio: float = 0.3,
                 seed: int = 0, gamma="scale", sel_mode: str = "topk", max_corr: float = 0.85,
                 pca_var: float | None = None):
        assert kind in self.KINDS, kind
        assert sel_mode in self.SEL_MODES, sel_mode
        self.kind, self.top_k, self.l1_ratio, self.seed, self.gamma = kind, int(top_k), l1_ratio, seed, gamma
        self.C = C if C is not None else {"rbf_svm": 1.0, "enet": 0.05, "logreg_clean": 0.03}[kind]
        self.sel_mode, self.max_corr, self.pca_var = sel_mode, float(max_corr), pca_var
        self.pca = None

    @staticmethod
    def univariate_auc(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """``max(AUC, 1 - AUC)`` per column on its finite values (0.5 when undefined)."""
        from scipy.stats import rankdata
        y = np.asarray(y).astype(int)
        out = np.full(X.shape[1], 0.5)
        for j in range(X.shape[1]):
            f = np.isfinite(X[:, j])
            yj = y[f]
            n1 = int(yj.sum())
            n0 = len(yj) - n1
            if n1 == 0 or n0 == 0:
                continue
            r = rankdata(X[f, j])
            auc = (r[yj == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
            out[j] = max(auc, 1.0 - auc)
        return out

    def fit(self, X, y, w=None, **_):
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import QuantileTransformer, StandardScaler
        X = np.asarray(X, np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        y = np.asarray(y).astype(int)
        ok = np.flatnonzero(np.isfinite(X).mean(0) > 0.05)
        if self.sel_mode == "all":
            self.cols = ok
            self.screen_auc = None
        else:
            score = self.univariate_auc(X[:, ok], y)
            if self.sel_mode == "topk":
                order = np.argsort(-score, kind="stable")[: min(self.top_k, len(ok))]
            else:
                order = self._corr_prune(X[:, ok], np.argsort(-score, kind="stable"))
            self.cols = np.sort(ok[order])
            self.screen_auc = score[order]
        Xk = X[:, self.cols]
        self.imp = SimpleImputer(strategy="median").fit(Xk)
        Xi = self.imp.transform(Xk)
        self.qt = QuantileTransformer(n_quantiles=min(200, len(X)), output_distribution="normal",
                                      random_state=42).fit(Xi)
        self.sc = StandardScaler().fit(self.qt.transform(Xi))
        self.pca = None
        if self.pca_var is not None:
            from sklearn.decomposition import PCA
            self.pca = PCA(n_components=float(self.pca_var), whiten=False, svd_solver="full",
                           random_state=self.seed).fit(self._z(X))
        Z = self._z(X)
        sw = class_balance_weights(y) if w is None else np.asarray(w, np.float64)
        sw = sw / sw.mean()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.kind == "rbf_svm":
                from sklearn.svm import SVC
                self.m = SVC(C=self.C, kernel="rbf", gamma=self.gamma, random_state=self.seed)
                self.m.fit(Z, y, sample_weight=sw)
                d = self.m.decision_function(Z)
                self.mu_fit, self.sd_fit = float(np.mean(d)), float(np.std(d))
            else:
                from sklearn.linear_model import LogisticRegression
                if self.kind == "enet":
                    self.m = LogisticRegression(l1_ratio=self.l1_ratio, solver="saga", C=self.C, max_iter=4000,
                                                random_state=self.seed)
                else:
                    self.m = LogisticRegression(C=self.C, max_iter=2000)
                self.m.fit(Z, y, sample_weight=sw)
        return self

    def _corr_prune(self, Xok: np.ndarray, order: np.ndarray) -> np.ndarray:
        """Greedy ``|r| < max_corr`` selection along ``order`` (indices into ``Xok`` columns)."""
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import QuantileTransformer
        Xi = SimpleImputer(strategy="median").fit_transform(Xok)
        Zq = QuantileTransformer(n_quantiles=min(200, len(Xok)), output_distribution="normal",
                                 random_state=42).fit_transform(Xi)
        Zq = Zq - Zq.mean(0)
        nrm = np.linalg.norm(Zq, axis=0)
        keep = []
        for j in order:
            if nrm[j] < 1e-9:
                continue
            if keep:
                r = (Zq[:, keep].T @ Zq[:, j]) / (nrm[keep] * nrm[j])
                if np.max(np.abs(r)) >= self.max_corr:
                    continue
            keep.append(int(j))
            if len(keep) >= self.top_k:
                break
        return np.asarray(keep, int)

    def _z(self, X):
        X = np.asarray(X, np.float64)
        X = np.where(np.isfinite(X), X, np.nan)[:, self.cols]
        Z = np.clip(self.sc.transform(self.qt.transform(self.imp.transform(X))), -5.0, 5.0)
        if getattr(self, "pca", None) is not None:
            Z = self.pca.transform(Z)
        return Z

    def predict(self, X):
        Z = self._z(X)
        if self.kind == "rbf_svm":
            d = self.m.decision_function(Z)
            return sigmoid(2.5 * (d - self.mu_fit) / (self.sd_fit + 1e-6))
        return self.m.predict_proba(Z)[:, 1]


# --------------------------------------------------------------------------------------------
# Member runner
# --------------------------------------------------------------------------------------------
@dataclass
class MemberSpec:
    """One strictly-CV'd member: ``kind`` ∈ {xgb, lgbm, cat, hgb, logreg, mlp, torch_mlp, rbf_svm, enet,
    logreg_clean}.

    ``use_sim``: add the simulation rows to every fit, total weight ``w_sim`` × real weight.
    ``sim_weighting``: ``"class"`` (binary class balance, Round 1) or ``"subtype"`` (SNIa 1/2, each
    non-Ia sim subtype an equal share of 1/2). ``prop_power > 0`` multiplies sim weights by the
    fold-isolated propensity odds ``^prop_power``. ``n_classes``: 2 (binary) or 5 (joint 5-class).
    ``nested_es``: early-stop inner models on a split carved from ``tr_k \\ b`` (unbiased ``ip[b]``).
    ``cols``: column indices of the view to use (``None`` = all).
    """

    name: str
    kind: str
    params: dict = field(default_factory=dict)
    use_sim: bool = False
    w_sim: float = 1.0
    w_real: float = 1.0
    cols: np.ndarray | None = None
    inner_splits: int = 3
    early_stop: bool = True
    seed: int = 0
    n_classes: int = 2
    sim_weighting: str = "class"
    prop_power: float = 0.0
    nested_es: bool = True
    n_jobs: int = 8
    keep_models: bool = False


def _make_member(spec: MemberSpec, seed: int):
    if spec.kind in GBDT_DEFAULTS:
        return GBDT(spec.kind, spec.params, seed, n_jobs=spec.n_jobs, n_classes=spec.n_classes)
    if spec.kind in ("logreg", "mlp"):
        return LinearOrMLP(spec.kind, seed=seed, **spec.params)
    if spec.kind == "torch_mlp":
        return TorchMLP(seed=seed, **spec.params)
    if spec.kind in PrunedKernel.KINDS:
        return PrunedKernel(spec.kind, seed=seed, **spec.params)
    raise ValueError(spec.kind)


def subtype_balanced_sim_weights(y4: np.ndarray) -> np.ndarray:
    """SNIa (class 0) carries 1/2 of the total; each present non-Ia sim subtype an equal share of 1/2."""
    y4 = np.asarray(y4)
    w = np.zeros(len(y4))
    non = [c for c in np.unique(y4) if c != 0]
    if (y4 == 0).any():
        w[y4 == 0] = 0.5 / (y4 == 0).sum()
    for c in non:
        w[y4 == c] = 0.5 / len(non) / (y4 == c).sum()
    return w * len(y4)


def propensity_odds(X_real: np.ndarray, X_sim: np.ndarray, power: float = 0.5, seed: int = 0,
                    n_jobs: int = 8) -> np.ndarray:
    """Cross-fitted (3-fold) domain classifier real-vs-sim on features only (zero target labels).

    Returns ``odds(real | x_sim) ** power`` for every sim row, clipped to its [p5, p95] range and
    normalized to mean 1.
    """
    from lightgbm import LGBMClassifier

    X = np.concatenate([X_real, X_sim])
    d = np.concatenate([np.ones(len(X_real)), np.zeros(len(X_sim))]).astype(int)
    p = np.zeros(len(X))
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, d):
        m = LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=40, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, random_state=seed,
                           n_jobs=n_jobs, verbose=-1)
        wd = np.where(d[a] == 1, 0.5 / d[a].mean(), 0.5 / (1 - d[a].mean()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[a], d[a], sample_weight=wd)
            p[b] = m.predict_proba(X[b])[:, 1]
    ps = np.clip(p[len(X_real):], 1e-4, 1 - 1e-4)
    o = (ps / (1 - ps)) ** power
    lo, hi = np.percentile(o, [5, 95])
    o = np.clip(o, lo, hi)
    return o / o.mean()


def _sim_weights(spec: MemberSpec, D: TrackAData, idx_real: np.ndarray, key) -> np.ndarray:
    c = spec.cols if spec.cols is not None else slice(None)
    if spec.sim_weighting == "subtype":
        y4 = D.y_sim4 if D.y_sim4 is not None else (1 - D.y_sim)
        ws = subtype_balanced_sim_weights(y4)
    else:
        ws = class_balance_weights(D.y_sim)
    if D.w_sim is not None:
        ws = ws * D.w_sim
    if spec.prop_power > 0:
        ck = (key, spec.prop_power, None if spec.cols is None else tuple(np.asarray(spec.cols).tolist()))
        if ck not in D._prop_cache:
            D._prop_cache[ck] = propensity_odds(D.X_tr[idx_real][:, c], D.X_sim[:, c], spec.prop_power,
                                                seed=17, n_jobs=spec.n_jobs)
        o = D._prop_cache[ck]
        groups = D.y_sim4 if (spec.sim_weighting == "subtype" and D.y_sim4 is not None) else D.y_sim
        new = ws * o
        for g in np.unique(groups):  # propensity re-weights only *within* each (sub)class
            m = groups == g
            new[m] *= ws[m].sum() / new[m].sum()
        ws = new
    return ws


def _train_rows(spec: MemberSpec, D: TrackAData, idx_real: np.ndarray, key=None):
    """Training matrix for real rows ``idx_real`` (+ simulations if ``use_sim``)."""
    c = spec.cols if spec.cols is not None else slice(None)
    Xr = D.X_tr[idx_real][:, c]
    yb = D.y_tr[idx_real]
    wr = class_balance_weights(yb) * spec.w_real
    if spec.n_classes > 2:
        assert D.y5_tr is not None, "5-class member needs real 5-class labels"
        yr = D.y5_tr[idx_real]
    else:
        yr = yb
    if not spec.use_sim:
        return Xr, yr, wr
    Xs = D.X_sim[:, c]
    ys = D.y_sim4 if spec.n_classes > 2 else D.y_sim
    ws = _sim_weights(spec, D, idx_real, key)
    ws = ws / ws.sum() * wr.sum() * spec.w_sim
    return np.concatenate([Xr, Xs]), np.concatenate([yr, ys]), np.concatenate([wr, ws])


def _carve_es(y: np.ndarray, seed: int, frac: float = 0.25):
    """Stratified (fit, es) split of the rows ``y`` (relative indices)."""
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(1, test_size=frac, random_state=seed)
    a, b = next(sss.split(np.zeros(len(y)), y))
    return np.sort(a), np.sort(b)


def run_member(spec: MemberSpec, D: TrackAData, audit: FitAudit | None = None, verbose: bool = False,
               extra_fn: Callable | None = None) -> dict:
    """Strict 5-fold CV of one member. Returns OOF / per-fold Val & Test / inner-OOF predictions.

    ``extra_fn(k, j, idx_real) -> (X, y, w, snids) | None`` adds extra (e.g. Track B pseudo-labelled)
    rows to fit ``(k, j)`` (``j = "fold"`` for the fold model); their SNIDs are audited.
    """
    c = spec.cols if spec.cols is not None else slice(None)
    n = len(D.y_tr)
    K = int(D.folds.max()) + 1
    oof = np.full(n, np.nan)
    val_f, te_f, inner = [], [], []
    iters, models, extra_info = [], {}, []
    is_gbdt = spec.kind in GBDT_DEFAULTS

    def rows(idx, k, j):
        X, y, w = _train_rows(spec, D, idx, key=(k, j))
        if extra_fn is not None:
            ex = extra_fn(k, j, idx)
            if ex is not None:
                Xe, ye, we, se = ex
                if audit is not None:  # logged even when empty: every Track B call is audited
                    audit.log(spec.name, k, "trackb_pseudo", se, D.snid_tr[D.folds == k])
                extra_info.append({"fold": k, "inner": str(j), "n": int(len(ye))})
                if len(ye):
                    X, y, w = np.concatenate([X, Xe[:, c]]), np.concatenate([y, ye]), np.concatenate([w, we])
        return X, y, w

    def yfit(idx):
        return D.y5_tr[idx] if spec.n_classes > 2 else D.y_tr[idx]

    for k in range(K):
        tr = np.flatnonzero(D.folds != k)
        te = np.flatnonzero(D.folds == k)
        ytr = D.y_tr[tr]
        inner_pred = np.full(len(tr), np.nan)
        n_iter = None
        splits = inner_folds(ytr, spec.inner_splits, seed=spec.seed + 101 * k)
        bests = []
        for j, (a, b) in enumerate(splits):
            m = _make_member(spec, spec.seed + 7 * k + j)
            if is_gbdt and spec.early_stop:
                if spec.nested_es:  # ES rows carved from tr_k \ b: ip[b] never influenced ES
                    af, ae = _carve_es(ytr[a], spec.seed + 13 * k + j)
                    fit_idx, es_idx = tr[a][af], tr[a][ae]
                else:
                    fit_idx, es_idx = tr[a], tr[b]
                X, y, w = rows(fit_idx, k, j)
                m.fit(X, y, w, D.X_tr[es_idx][:, c], yfit(es_idx), class_balance_weights(D.y_tr[es_idx]))
                bests.append(m.best_iter)
                if audit is not None:
                    audit.log(spec.name, k, "inner_es", D.snid_tr[es_idx], D.snid_tr[te])
                    audit.log(spec.name, k, "inner_fit", D.snid_tr[fit_idx], D.snid_tr[te])
                    if spec.nested_es:
                        assert not set(es_idx) & set(tr[b])
            else:
                X, y, w = rows(tr[a], k, j)
                m.fit(X, y, w)
                if audit is not None:
                    audit.log(spec.name, k, "inner_fit", D.snid_tr[tr[a]], D.snid_tr[te])
            inner_pred[b] = m.predict(D.X_tr[tr[b]][:, c])
            if spec.keep_models:
                models[(k, j)] = m
        X, y, w = rows(tr, k, "fold")
        m = _make_member(spec, spec.seed + 7 * k + 99)
        if is_gbdt and spec.early_stop:
            n_iter = int(np.median(bests) * 1.15)
            m.refit(X, y, w, n_iter)
            iters.append(n_iter)
        else:
            m.fit(X, y, w)
        if spec.keep_models:
            models[(k, "fold")] = m
        if audit is not None:
            audit.log(spec.name, k, "fold_fit", D.snid_tr[tr], D.snid_tr[te])
        oof[te] = m.predict(D.X_tr[te][:, c])
        val_f.append(m.predict(D.X_val[:, c]))
        te_f.append(m.predict(D.X_te[:, c]))
        inner.append((tr, inner_pred))
        if verbose:
            print(f"  [{spec.name}] fold {k} n_iter={n_iter}", flush=True)
    out = {"name": spec.name, "oof": oof, "val_folds": np.stack(val_f), "test_folds": np.stack(te_f),
           "val": np.mean(val_f, 0), "test": np.mean(te_f, 0), "inner": inner, "n_iter": iters}
    if extra_info:
        out["extra_rows"] = extra_info
    if spec.keep_models:
        out["_models"] = models
    for key in ("oof", "val", "test"):
        assert np.isfinite(out[key]).all(), f"{spec.name}: non-finite {key}"
    for _, ip in inner:
        assert np.isfinite(ip).all(), f"{spec.name}: non-finite inner-OOF"
    return out


# --------------------------------------------------------------------------------------------
# Fold-paired stacking / blending
# --------------------------------------------------------------------------------------------
def blend_logit_mean(members: list[dict], weights=None) -> dict:
    """Fixed (no-fit) weighted logit average; per-fold Val/Test paired then fold-averaged."""
    w = np.ones(len(members)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    f = lambda key: sigmoid(sum(wi * logit(m[key]) for wi, m in zip(w, members)))  # noqa: E731
    vf = np.stack([sigmoid(sum(wi * logit(m["val_folds"][k]) for wi, m in zip(w, members)))
                   for k in range(members[0]["val_folds"].shape[0])])
    tf = np.stack([sigmoid(sum(wi * logit(m["test_folds"][k]) for wi, m in zip(w, members)))
                   for k in range(members[0]["test_folds"].shape[0])])
    return {"oof": f("oof"), "val": vf.mean(0), "test": tf.mean(0), "val_folds": vf, "test_folds": tf,
            "weights": w.tolist(), "members": [m["name"] for m in members]}


def stack_ridge(members: list[dict], y_tr: np.ndarray, folds: np.ndarray, C: float = 0.3,
                audit: FitAudit | None = None, snid_tr=None, return_inner: bool = False) -> dict:
    """Fold-paired L2-logistic meta-learner on member logits.

    Fold ``k``'s meta-learner is fit on the *inner-OOF* member predictions inside ``tr_k`` (every
    member must come from :func:`run_member`, which stores them) and applied to fold-``k`` member
    predictions on ``te_k`` / Val / Test. Non-negative weights are enforced by refitting without
    members that receive negative coefficients.
    """
    from sklearn.linear_model import LogisticRegression

    K = int(folds.max()) + 1
    oof = np.full(len(y_tr), np.nan)
    vf, tf, coefs, inner_out = [], [], [], []
    for k in range(K):
        tr, inner_list = None, []
        for m in members:
            trk, ip = m["inner"][k]
            tr = trk if tr is None else tr
            assert np.array_equal(tr, trk)
            inner_list.append(logit(ip))
        Z = np.stack(inner_list, 1)
        y = y_tr[tr]
        active = np.arange(len(members))
        for _ in range(len(members)):
            lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Z[:, active], y)
            neg = lr.coef_[0] < 0
            if not neg.any():
                break
            active = active[~neg]
        coef = np.zeros(len(members))
        coef[active] = lr.coef_[0]
        coefs.append(coef.tolist())
        if audit is not None and snid_tr is not None:
            audit.log("stack_ridge", k, "meta_fit", snid_tr[tr], snid_tr[folds == k])
        te = np.flatnonzero(folds == k)
        zt = np.stack([logit(m["oof"][te]) for m in members], 1)[:, active]
        oof[te] = lr.predict_proba(zt)[:, 1]
        vf.append(lr.predict_proba(np.stack([logit(m["val_folds"][k]) for m in members], 1)[:, active])[:, 1])
        tf.append(lr.predict_proba(np.stack([logit(m["test_folds"][k]) for m in members], 1)[:, active])[:, 1])
        if return_inner:  # in-tr_k meta predictions (meta-learner fit on these rows; tr_k only)
            inner_out.append((tr, lr.predict_proba(Z[:, active])[:, 1]))
    out = {"oof": oof, "val": np.mean(vf, 0), "test": np.mean(tf, 0), "val_folds": np.stack(vf),
           "test_folds": np.stack(tf), "coefs": coefs, "members": [m["name"] for m in members]}
    if return_inner:
        out["inner"] = inner_out
    return out


def paired_member_from_folds(name: str, oof: np.ndarray, val_folds: np.ndarray, test_folds: np.ndarray) -> dict:
    """Wrap externally produced strictly fold-paired predictions (e.g. neural fold models)."""
    out = {"name": name, "oof": np.asarray(oof, float), "val_folds": np.asarray(val_folds, float),
           "test_folds": np.asarray(test_folds, float)}
    out["val"], out["test"] = out["val_folds"].mean(0), out["test_folds"].mean(0)
    for key in ("oof", "val", "test"):
        assert np.isfinite(out[key]).all(), f"{name}: non-finite {key}"
    return out


def fixed_sim_model(fit_fn: Callable, X_sim, y_sim, X_list: list[np.ndarray], n_splits: int = 5, seed: int = 0):
    """Sim-internal K-fold ensemble (zero real SNIDs) → averaged predictions on each real matrix."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = [[] for _ in X_list]
    sim_oof = None
    for k, (a, b) in enumerate(skf.split(np.zeros(len(y_sim)), y_sim)):
        m = fit_fn(X_sim[a], y_sim[a], X_sim[b], y_sim[b], seed + k)
        pb = m.predict_proba(X_sim[b])
        if sim_oof is None:
            sim_oof = np.zeros((len(y_sim), pb.shape[1]))
        sim_oof[b] = pb
        for i, X in enumerate(X_list):
            preds[i].append(m.predict_proba(X))
    return [np.mean(p, 0) for p in preds], sim_oof


# --------------------------------------------------------------------------------------------
# Round 2: calibration, grouped blends, simplex stacking
# --------------------------------------------------------------------------------------------
def _platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Class-balanced 1-d logistic fit ``y ~ σ(a z + b)`` (a >= 0.05)."""
    from scipy.optimize import minimize

    w = class_balance_weights(y)

    def f(p):
        a, b = p
        t = a * z + b
        return float(np.sum(w * (np.logaddexp(0, t) - y * t)) / w.sum() + 1e-4 * (a - 1) ** 2)

    r = minimize(f, x0=[1.0, 0.0], method="L-BFGS-B", bounds=[(0.05, 20.0), (-20, 20)])
    return float(r.x[0]), float(r.x[1])


SD_TARGET = 3.5


def _reg_zplatt(zs: np.ndarray, y: np.ndarray, a0: float = SD_TARGET, lam_a: float = 0.10,
                lam_b: float = 0.25) -> tuple[float, float]:
    """Unweighted (empirical-prior) L2-regularized Platt on a standardized logit ``zs``:
    ``mean(BCE(a zs + b, y)) + lam_a (a - a0)² + lam_b (b - logit(mean y))²`` (a >= 0.05)."""
    from scipy.optimize import minimize

    y = np.asarray(y, np.float64)
    b0 = float(logit(np.clip(y.mean(), 1e-3, 1 - 1e-3)))

    def f(p):
        a, b = p
        t = a * zs + b
        return float(np.mean(np.logaddexp(0, t) - y * t) + lam_a * (a - a0) ** 2 + lam_b * (b - b0) ** 2)

    r = minimize(f, x0=[a0, b0], method="L-BFGS-B", bounds=[(0.05, 20.0), (-20, 20)])
    return float(r.x[0]), float(r.x[1])


def calibrate_member(m: dict, y_tr: np.ndarray, folds: np.ndarray, audit: FitAudit | None = None,
                     snid_tr=None, mode: str = "platt", sd_target: float = SD_TARGET) -> dict:
    """Fold-``tr_k`` logit recalibration fit on the member's inner-OOF predictions inside ``tr_k`` and
    applied to its fold-``k`` ``te_k`` / Val / Test / inner predictions.

    ``mode``:

    * ``"platt"`` (Round 2 default): class-balanced Platt ``a_k · z + b_k``.
    * ``"sd_scale"`` (Round 3): ``z_cal = (sd_target / sd_k) · z`` with ``sd_k = std(inner-OOF logits)``;
      zero intercept, every fold's ranking and sign preserved, families aligned at ``σ = sd_target``.
    * ``"reg_zplatt"``: ``z_s = (z - μ_k) / sd_k`` (inner-OOF moments) then the unweighted, strongly
      regularized Platt of :func:`_reg_zplatt`. For probability reporting (Brier / ECE / τ = 0.5).

    ``calib_ab`` holds the per-fold affine map ``z_cal = a_k · z + b_k`` in raw-logit units.
    """
    if mode not in ("platt", "sd_scale", "reg_zplatt"):
        raise ValueError(mode)
    K = int(folds.max()) + 1
    oof = np.full(len(y_tr), np.nan)
    vf, tf, inner, ab = [], [], [], []
    for k in range(K):
        tr, ip = m["inner"][k]
        zi = logit(ip)
        if mode == "platt":
            a, b = _platt(zi, y_tr[tr])
        elif mode == "sd_scale":
            a, b = sd_target / (float(np.std(zi)) + 1e-6), 0.0
        else:
            mu, sd = float(np.mean(zi)), float(np.std(zi)) + 1e-6
            a_s, b_s = _reg_zplatt((zi - mu) / sd, y_tr[tr])
            a, b = a_s / sd, b_s - a_s * mu / sd
        ab.append((float(a), float(b)))
        if audit is not None and snid_tr is not None:
            audit.log(f"calib:{m['name']}", k, f"calib_fit:{mode}", snid_tr[tr], snid_tr[folds == k])
        te = np.flatnonzero(folds == k)
        oof[te] = sigmoid(a * logit(m["oof"][te]) + b)
        vf.append(sigmoid(a * logit(m["val_folds"][k]) + b))
        tf.append(sigmoid(a * logit(m["test_folds"][k]) + b))
        inner.append((tr, sigmoid(a * zi + b)))
    out = {"name": m["name"], "oof": oof, "val_folds": np.stack(vf), "test_folds": np.stack(tf),
           "val": np.mean(vf, 0), "test": np.mean(tf, 0), "inner": inner, "calib_ab": ab, "calib_mode": mode}
    return out


def blend_groups(groups: list[tuple[float, list[dict]]]) -> dict:
    """Fixed grouped logit blend: each group's weight is split equally among its members; also
    blends the inner-OOF predictions so the result can itself be calibrated / stacked."""
    members, weights = [], []
    for gw, ms in groups:
        if not ms:
            continue
        for m in ms:
            members.append(m)
            weights.append(gw / len(ms))
    out = blend_logit_mean(members, weights)
    if all("inner" in m for m in members):
        w = np.asarray(out["weights"])
        out["inner"] = [(members[0]["inner"][k][0],
                         sigmoid(sum(wi * logit(m["inner"][k][1]) for wi, m in zip(w, members))))
                        for k in range(len(members[0]["inner"]))]
    return out


def stack_simplex_nested(members: list[dict], y_tr: np.ndarray, folds: np.ndarray, l2: float = 0.1,
                         audit: FitAudit | None = None, snid_tr=None, name: str = "stack_simplex_nested",
                         return_inner: bool = False) -> dict:
    """Fold-paired SLSQP simplex meta-learner: ``p = σ(a · Σ_m w_m z_m + c)`` with ``w`` on the simplex,
    minimizing class-balanced log-loss on the (unbiased) inner-OOF logits inside ``tr_k`` plus
    ``l2 · ||w - 1/M||²`` shrinkage toward uniform weights."""
    from scipy.optimize import minimize

    K = int(folds.max()) + 1
    M = len(members)
    oof = np.full(len(y_tr), np.nan)
    vf, tf, W, inner_out = [], [], [], []
    u = np.full(M, 1.0 / M)
    for k in range(K):
        tr = members[0]["inner"][k][0]
        Z = np.stack([logit(m["inner"][k][1]) for m in members], 1)
        for m in members:
            assert np.array_equal(m["inner"][k][0], tr)
        y = y_tr[tr]
        cw = class_balance_weights(y)

        def loss(p):
            w, a, c = p[:M], p[M], p[M + 1]
            t = a * (Z @ w) + c
            return float(np.sum(cw * (np.logaddexp(0, t) - y * t)) / cw.sum() + l2 * np.sum((w - u) ** 2))

        x0 = np.concatenate([u, [1.0, 0.0]])
        cons = [{"type": "eq", "fun": lambda p: np.sum(p[:M]) - 1.0}]
        bounds = [(0.0, 1.0)] * M + [(0.05, 20.0), (-20.0, 20.0)]
        r = minimize(loss, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 500})
        w, a, c = r.x[:M], r.x[M], r.x[M + 1]
        w = np.clip(w, 0, None)
        w = w / w.sum()
        W.append({"w": w.tolist(), "a": float(a), "c": float(c)})
        if audit is not None and snid_tr is not None:
            audit.log(name, k, "meta_fit", snid_tr[tr], snid_tr[folds == k])
        te = np.flatnonzero(folds == k)
        f = lambda arrs: sigmoid(a * (np.stack([logit(x) for x in arrs], 1) @ w) + c)  # noqa: E731
        oof[te] = f([m["oof"][te] for m in members])
        vf.append(f([m["val_folds"][k] for m in members]))
        tf.append(f([m["test_folds"][k] for m in members]))
        if return_inner:
            inner_out.append((tr, sigmoid(a * (Z @ w) + c)))
    out = {"name": name, "oof": oof, "val": np.mean(vf, 0), "test": np.mean(tf, 0), "val_folds": np.stack(vf),
           "test_folds": np.stack(tf), "simplex": W, "members": [m["name"] for m in members]}
    if return_inner:
        out["inner"] = inner_out
    return out
