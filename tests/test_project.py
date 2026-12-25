import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import FEATURE_NAMES, generate_dataset, train_test_split
from src.models import (
    BaggedTreesRegressor,
    DecisionTreeRegressor,
    RidgeRegression,
    regression_metrics,
)


class TestData(unittest.TestCase):
    def test_dataset_shape_and_positive_target(self):
        X, y = generate_dataset(n_samples=500, seed=42)
        self.assertEqual(X.shape, (500, len(FEATURE_NAMES)))
        self.assertEqual(y.shape, (500,))
        self.assertTrue(np.all(y > 0))
        self.assertTrue(np.all(np.isfinite(X)))

    def test_dataset_is_deterministic(self):
        X1, y1 = generate_dataset(n_samples=200, seed=42)
        X2, y2 = generate_dataset(n_samples=200, seed=42)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_split_sizes_and_no_overlap_loss(self):
        X, y = generate_dataset(n_samples=1000, seed=1)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_fraction=0.2, seed=1)
        self.assertEqual(len(y_train), 800)
        self.assertEqual(len(y_test), 200)
        self.assertEqual(X_train.shape[1], X_test.shape[1])


class TestModels(unittest.TestCase):
    def test_ridge_recovers_linear_relationship(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 3))
        y = 5.0 + 3.0 * X[:, 0] - 2.0 * X[:, 1] + rng.normal(0, 0.1, 400)
        model = RidgeRegression(alpha=0.1).fit(X, y)
        metrics = regression_metrics(y, model.predict(X))
        self.assertGreater(metrics["r2"], 0.98)
        self.assertGreater(model.coef_[0], 0)
        self.assertLess(model.coef_[1], 0)

    def test_tree_ensemble_beats_ridge_on_nonlinear_data(self):
        X, y = generate_dataset(n_samples=2000, seed=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, seed=42)
        ridge = RidgeRegression(alpha=1.0).fit(X_train, y_train)
        ensemble = BaggedTreesRegressor(n_estimators=40, max_depth=10, min_samples_leaf=4, max_features=6, seed=42).fit(X_train, y_train)
        ridge_r2 = regression_metrics(y_test, ridge.predict(X_test))["r2"]
        ensemble_r2 = regression_metrics(y_test, ensemble.predict(X_test))["r2"]
        self.assertGreater(ensemble_r2, ridge_r2)
        self.assertGreater(ensemble_r2, 0.7)

    def test_single_tree_predicts_expected_shape(self):
        X, y = generate_dataset(n_samples=300, seed=3)
        tree = DecisionTreeRegressor(max_depth=4, seed=3).fit(X, y)
        predictions = tree.predict(X[:17])
        self.assertEqual(predictions.shape, (17,))
        self.assertTrue(np.all(np.isfinite(predictions)))

    def test_metrics_perfect_prediction(self):
        y = np.array([10.0, 20.0, 30.0, 40.0])
        metrics = regression_metrics(y, y.copy())
        self.assertEqual(metrics["r2"], 1.0)
        self.assertEqual(metrics["mae_months"], 0.0)
        self.assertEqual(metrics["rmse_months"], 0.0)


if __name__ == "__main__":
    unittest.main()
