"""Two regressors implemented in NumPy only (no scikit-learn).

1. RidgeRegression: closed-form ridge on standardised features.
2. BaggedTreesRegressor: a random-forest-style ensemble. Each tree is a
   small CART regression tree trained on a bootstrap sample with a random
   subset of features considered at every split. Predictions average the
   trees. This mirrors how a random forest works without using sklearn.
"""

from __future__ import annotations

import numpy as np


class RidgeRegression:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0.0] = 1.0
        Xs = (X - self.mean_) / self.scale_
        self.y_mean_ = float(y.mean())
        yc = y - self.y_mean_
        n_features = X.shape[1]
        penalty = self.alpha * np.eye(n_features)
        self.coef_ = np.linalg.solve(Xs.T @ Xs + penalty, Xs.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean_) / self.scale_
        return self.y_mean_ + Xs @ self.coef_


class _TreeNode:
    __slots__ = ("value", "feature", "threshold", "left", "right")

    def __init__(self, value: float):
        self.value = value
        self.feature = -1
        self.threshold = 0.0
        self.left: _TreeNode | None = None
        self.right: _TreeNode | None = None


class DecisionTreeRegressor:
    """CART regression tree with exact best-split search."""

    def __init__(
        self,
        max_depth: int = 8,
        min_samples_leaf: int = 10,
        max_features: int | None = None,
        seed: int = 0,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeRegressor":
        self.rng_ = np.random.default_rng(self.seed)
        self.n_features_ = X.shape[1]
        self.root_ = self._build(X, y, depth=0)
        return self

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        node = _TreeNode(value=float(y.mean()))
        if (
            depth >= self.max_depth
            or len(y) < 2 * self.min_samples_leaf
            or np.all(y == y[0])
        ):
            return node

        n_features = self.n_features_
        if self.max_features is not None and self.max_features < n_features:
            features = self.rng_.choice(n_features, size=self.max_features, replace=False)
        else:
            features = np.arange(n_features)

        best_gain = 0.0
        best: tuple[int, float] | None = None
        parent_sse = float(np.sum((y - y.mean()) ** 2))

        # Exact best split per feature using sorted cumulative sums, so every
        # candidate threshold is scored in O(n log n) instead of rescanning.
        total_sum = float(y.sum())
        total_sq = float(np.sum(y**2))
        for feature in features:
            column = X[:, feature]
            order = np.argsort(column)
            sorted_col = column[order]
            sorted_y = y[order]
            cum_sum = np.cumsum(sorted_y)
            cum_sq = np.cumsum(sorted_y**2)
            n_left_all = np.arange(1, len(y))
            valid = (
                (sorted_col[:-1] < sorted_col[1:])
                & (n_left_all >= self.min_samples_leaf)
                & (len(y) - n_left_all >= self.min_samples_leaf)
            )
            if not np.any(valid):
                continue
            left_sum = cum_sum[:-1]
            left_sq = cum_sq[:-1]
            right_sum = total_sum - left_sum
            right_sq = total_sq - left_sq
            n_right_all = len(y) - n_left_all
            sse_all = (left_sq - left_sum**2 / n_left_all) + (
                right_sq - right_sum**2 / n_right_all
            )
            sse_all = np.where(valid, sse_all, np.inf)
            best_pos = int(np.argmin(sse_all))
            gain = parent_sse - float(sse_all[best_pos])
            if gain > best_gain:
                best_gain = gain
                threshold = float(
                    (sorted_col[best_pos] + sorted_col[best_pos + 1]) / 2.0
                )
                best = (int(feature), threshold)

        if best is None:
            return node

        feature, threshold = best
        left_mask = X[:, feature] <= threshold
        node.feature = feature
        node.threshold = threshold
        node.left = self._build(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build(X[~left_mask], y[~left_mask], depth + 1)
        return node

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_one(row, self.root_) for row in X])

    def _predict_one(self, row: np.ndarray, node: _TreeNode) -> float:
        while node.feature >= 0:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.value


class BaggedTreesRegressor:
    """Bootstrap-aggregated trees with per-split feature subsampling."""

    def __init__(
        self,
        n_estimators: int = 60,
        max_depth: int = 8,
        min_samples_leaf: int = 10,
        max_features: int = 5,
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggedTreesRegressor":
        rng = np.random.default_rng(self.seed)
        n = len(y)
        self.trees_: list[DecisionTreeRegressor] = []
        for i in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)  # bootstrap sample
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                seed=self.seed + i,
            )
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        predictions = np.column_stack([tree.predict(X) for tree in self.trees_])
        return predictions.mean(axis=1)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residuals = y_true - y_pred
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "r2": 1.0 - ss_res / ss_tot,
        "mae_months": float(np.mean(np.abs(residuals))),
        "rmse_months": float(np.sqrt(np.mean(residuals**2))),
    }


def permutation_importance(
    model, X: np.ndarray, y: np.ndarray, seed: int = 7
) -> np.ndarray:
    """Drop in R2 when each feature column is shuffled (higher = more used)."""
    rng = np.random.default_rng(seed)
    base_r2 = regression_metrics(y, model.predict(X))["r2"]
    importances = np.zeros(X.shape[1])
    for feature in range(X.shape[1]):
        shuffled = X.copy()
        shuffled[:, feature] = rng.permutation(shuffled[:, feature])
        importances[feature] = base_r2 - regression_metrics(y, model.predict(shuffled))["r2"]
    return importances
