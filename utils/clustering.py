"""Small reusable estimators shared across ml-foundry pipelines."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClusterMixin

from .data_loader import RANDOM_STATE


class FuzzyCMeans(BaseEstimator, ClusterMixin):
    """Compact, dependency-free Fuzzy C-Means (Bezdek) implementation.

    Minimises ``sum_i sum_k u_ik^m ||x_i - c_k||^2`` with membership
    constraints ``sum_k u_ik = 1`` and ``u_ik >= 0``.  ``m > 1`` controls
    fuzziness: values near 1 approach hard K-Means, larger values give softer
    overlapping memberships.
    """

    def __init__(
        self,
        n_clusters: int = 5,
        m: float = 2.0,
        max_iter: int = 150,
        tol: float = 1e-4,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _memberships(self, X: np.ndarray) -> np.ndarray:
        distances = cdist(X, self.cluster_centers_, metric="euclidean") ** 2
        distances = np.maximum(distances, 1e-12)
        u = 1.0 / (distances ** (1.0 / (self.m - 1.0)))
        u = np.maximum(u, 1e-300)
        return u / u.sum(axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: Any = None) -> "FuzzyCMeans":
        X_arr = np.asarray(X, dtype=float)
        n = len(X_arr)
        if self.n_clusters < 2:
            raise ValueError("n_clusters must be >= 2")
        if self.m <= 1.0:
            raise ValueError("m must be > 1")
        rng = np.random.default_rng(self.random_state)
        init_idx = rng.choice(n, size=self.n_clusters, replace=False)
        self.cluster_centers_ = X_arr[init_idx].copy()
        for _ in range(self.max_iter):
            u = self._memberships(X_arr)
            weights = u ** self.m
            new_centers = (weights.T @ X_arr) / np.maximum(weights.sum(axis=0)[:, None], 1e-12)
            shift = float(np.linalg.norm(new_centers - self.cluster_centers_))
            self.cluster_centers_ = new_centers
            if shift <= self.tol:
                break
        self.u_ = self._memberships(X_arr)
        self.labels_ = np.argmax(self.u_, axis=1).astype(int)
        self.inertia_ = float(np.sum(self.u_ ** self.m * cdist(X_arr, self.cluster_centers_) ** 2))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self._memberships(np.asarray(X, dtype=float)), axis=1).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._memberships(np.asarray(X, dtype=float))

    def fit_predict(self, X: np.ndarray, y: Any = None) -> np.ndarray:
        return self.fit(X, y).labels_
