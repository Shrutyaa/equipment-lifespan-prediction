"""End-to-end pipeline: generate synthetic data, train both models, save results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import FEATURE_NAMES, TARGET_NAME, generate_dataset, train_test_split
from .models import (
    BaggedTreesRegressor,
    RidgeRegression,
    permutation_importance,
    regression_metrics,
)

SEED = 42
N_SAMPLES = 4000


def run_pipeline(output_path: Path | None = None) -> dict:
    X, y = generate_dataset(n_samples=N_SAMPLES, seed=SEED)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_fraction=0.2, seed=SEED)

    ridge = RidgeRegression(alpha=1.0).fit(X_train, y_train)
    ensemble = BaggedTreesRegressor(
        n_estimators=120, max_depth=11, min_samples_leaf=4, max_features=6, seed=SEED
    ).fit(X_train, y_train)

    ridge_metrics = regression_metrics(y_test, ridge.predict(X_test))
    ensemble_metrics = regression_metrics(y_test, ensemble.predict(X_test))

    importances = permutation_importance(ensemble, X_test, y_test, seed=7)
    importance_ranking = sorted(
        (
            {"feature": name, "r2_drop_when_shuffled": round(float(value), 4)}
            for name, value in zip(FEATURE_NAMES, importances)
        ),
        key=lambda item: item["r2_drop_when_shuffled"],
        reverse=True,
    )
    ridge_coefficients = sorted(
        (
            {"feature": name, "standardised_coefficient": round(float(value), 3)}
            for name, value in zip(FEATURE_NAMES, ridge.coef_)
        ),
        key=lambda item: abs(item["standardised_coefficient"]),
        reverse=True,
    )

    results = {
        "project": "equipment-lifespan-prediction",
        "data": "synthetic, generated in src/data.py with a fixed seed; no real equipment data",
        "seed": SEED,
        "n_samples": N_SAMPLES,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "features": FEATURE_NAMES,
        "target": TARGET_NAME,
        "target_test_mean_months": round(float(y_test.mean()), 2),
        "models": {
            "ridge_regression_numpy": {
                "description": "Closed-form ridge (alpha=1.0) on standardised features, NumPy only",
                "test_r2": round(ridge_metrics["r2"], 4),
                "test_mae_months": round(ridge_metrics["mae_months"], 3),
                "test_rmse_months": round(ridge_metrics["rmse_months"], 3),
                "standardised_coefficients_ranked": ridge_coefficients,
            },
            "bagged_trees_numpy": {
                "description": (
                    "Random-forest-style ensemble: 120 CART trees, bootstrap samples, "
                    "6 features considered per split, max depth 11, min leaf 4, NumPy only"
                ),
                "test_r2": round(ensemble_metrics["r2"], 4),
                "test_mae_months": round(ensemble_metrics["mae_months"], 3),
                "test_rmse_months": round(ensemble_metrics["rmse_months"], 3),
                "permutation_importance_ranked": importance_ranking,
            },
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    results = run_pipeline(root / "outputs" / "results.json")
    for name, model in results["models"].items():
        print(
            f"{name}: test R2={model['test_r2']}, "
            f"MAE={model['test_mae_months']} months, "
            f"RMSE={model['test_rmse_months']} months"
        )
    print(f"Saved {root / 'outputs' / 'results.json'}")


if __name__ == "__main__":
    main()
