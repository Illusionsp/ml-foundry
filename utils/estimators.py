"""Small scikit-learn-compatible estimators shared by multiple modules."""
from __future__ import annotations

from typing import Any

import numpy as np
import statsmodels.api as sm
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

from .data_loader import RANDOM_STATE


class SMQuantileRegressor(BaseEstimator, RegressorMixin):
    """Statsmodels QuantReg wrapper with a scikit-learn estimator API.

    Fits a linear conditional quantile ``Q_tau(y | x) = x^T beta(tau)`` by
    minimising the pinball loss.  Wrapping statsmodels keeps the estimator
    picklable and pipeline-compatible while using its fast interior-point /
    IRLS quantile-regression implementation instead of a large LP.
    """

    def __init__(self, quantile: float = 0.5, max_iter: int = 2000) -> None:
        self.quantile = quantile
        self.max_iter = max_iter

    def fit(self, X: Any, y: Any) -> "SMQuantileRegressor":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        if X_arr.ndim != 2:
            raise ValueError("X must be a 2-D array")
        if not 0.0 < self.quantile < 1.0:
            raise ValueError("quantile must lie strictly between 0 and 1")
        exog = sm.add_constant(X_arr, has_constant="add")
        result = sm.QuantReg(y_arr, exog).fit(q=self.quantile, max_iter=self.max_iter)
        self.params_ = np.asarray(result.params, dtype=float).ravel()
        self.n_features_in_ = X_arr.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "params_"):
            raise RuntimeError("SMQuantileRegressor must be fitted before predict")
        X_arr = np.asarray(X, dtype=float)
        exog = sm.add_constant(X_arr, has_constant="add")
        return np.asarray(exog @ self.params_, dtype=float).ravel()


class PLSRegressionTransformer(BaseEstimator, TransformerMixin):
    """PLS regression used as a supervised sklearn transformer.

    ``PLSRegression.fit_transform`` returns a tuple ``(X_scores, y_scores)``,
    which breaks ``Pipeline.fit``; this wrapper implements ``fit`` + ``transform``
    and returns only the X scores so it composes safely inside a Pipeline.
    """

    def __init__(self, n_components: int = 2, scale: bool = False, max_iter: int = 500) -> None:
        self.n_components = n_components
        self.scale = scale
        self.max_iter = max_iter

    def fit(self, X: Any, y: Any = None) -> "PLSRegressionTransformer":
        self.pls_ = PLSRegression(n_components=self.n_components, scale=self.scale, max_iter=self.max_iter)
        self.pls_.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        if not hasattr(self, "pls_"):
            raise RuntimeError("PLSRegressionTransformer must be fitted before transform")
        return np.asarray(self.pls_.transform(np.asarray(X, dtype=float)), dtype=float)

    def inverse_transform(self, X: Any) -> np.ndarray:
        if not hasattr(self, "pls_"):
            raise RuntimeError("PLSRegressionTransformer must be fitted before inverse_transform")
        return np.asarray(self.pls_.inverse_transform(np.asarray(X, dtype=float)), dtype=float)


class BetaCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """Cross-validated beta calibration around any probabilistic classifier.

    Beta calibration transforms a base probability ``p`` with a logistic model
    on two sufficient statistics ``log(p)`` and ``-log(1 - p)``.  Out-of-fold
    base predictions are used to fit the calibrator without optimistic leakage;
    the base learner is then refitted on all training rows for inference.
    """

    def __init__(
        self,
        estimator: Any,
        cv: int = 5,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.estimator = estimator
        self.cv = cv
        self.random_state = random_state

    @staticmethod
    def _beta_features(prob: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(prob, dtype=float).ravel(), 1e-6, 1.0 - 1e-6)
        return np.column_stack([np.log(p), -np.log1p(-p)])

    def fit(self, X: Any, y: Any) -> "BetaCalibratedClassifier":
        X_arr = np.asarray(X)
        y_arr = np.asarray(y).ravel()
        n_splits = int(min(self.cv, np.min(np.unique(y_arr, return_counts=True)[1])))
        if n_splits < 2:
            raise ValueError("Beta calibration requires at least two observations per class")
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        oof = np.zeros(len(y_arr), dtype=float)
        for train_idx, valid_idx in splitter.split(X_arr, y_arr):
            fold_model = clone(self.estimator)
            fold_model.fit(X_arr[train_idx], y_arr[train_idx])
            oof[valid_idx] = fold_model.predict_proba(X_arr[valid_idx])[:, 1]
        self.calibrator_ = LogisticRegression(max_iter=1000, random_state=self.random_state)
        self.calibrator_.fit(self._beta_features(oof), y_arr)
        self.estimator_ = clone(self.estimator).fit(X_arr, y_arr)
        self.classes_ = getattr(self.estimator_, "classes_", np.array([0, 1]))
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        if not hasattr(self, "estimator_"):
            raise RuntimeError("BetaCalibratedClassifier must be fitted before predict_proba")
        raw = self.estimator_.predict_proba(np.asarray(X))[:, 1]
        calibrated = self.calibrator_.predict_proba(self._beta_features(raw))[:, 1]
        return np.column_stack([1.0 - calibrated, calibrated])

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        return np.asarray(self.classes_)[np.argmax(proba, axis=1)]


__all__ = ["SMQuantileRegressor", "PLSRegressionTransformer", "BetaCalibratedClassifier"]
