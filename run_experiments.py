"""Evaluates machine learning classifiers on the generated QFS datasets (Section 4.2).

Runs 10-fold cross-validation using Random Forest, K-Nearest Neighbours, and Logistic
Regression across all five experimental degradation suites (`pulse-error-data`,
`spam-error-data`, `noise-scaling-data`, `shot_data`, and `combined-error-data`) for
both classification tasks:
1. Binary stationarity classification (`stationarity`: 0 vs. 1)
2. 3-class spectral noise profile classification (`noise_type`: 0, 1, or 2)

Saves the resulting mean and standard deviation accuracies to `classifier_results.csv`.
"""

import os
from typing import Any, Dict, List, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def evaluate_target(
    X: np.ndarray, y: pd.Series, kf: KFold, model: ClassifierMixin
) -> Tuple[float, float]:
    """Runs K-Fold cross-validation for a classifier and target label series.

    Args:
        X: Feature matrix of 9-dimensional QFS vectors of shape (num_samples, 9).
        y: Target integer class labels of shape (num_samples,).
        kf: Configured `KFold` cross-validator instance.
        model: Scikit-learn classifier implementing `fit` and `score`.

    Returns:
        Tuple `(mean_accuracy, std_accuracy)` across the K folds.
    """
    accuracies: List[float] = []

    for train_index, test_index in kf.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        model.fit(X_train, y_train)
        accuracies.append(float(model.score(X_test, y_test)))

    return float(np.mean(accuracies)), float(np.std(accuracies))


def main() -> None:
    """Evaluates all classifiers across all experimental datasets and saves `classifier_results.csv`."""
    base_dir = "csv-files-for-ML-models"
    output_file = "classifier_results.csv"

    datasets: Dict[str, Dict[str, Any]] = {
        "combined-error-data": {
            "tiers": [0.0, 0.5, 1.0, 1.5, 2.0],
            "pattern": "tier_{}_data.csv",
        },
        "noise-scaling-data": {
            "tiers": [0.25, 0.5, 1.0, 1.5, 2.0],
            "pattern": "noise_scale_{}_data.csv",
        },
        "pulse-error-data": {
            "tiers": [0.0, 0.5, 1.0, 1.5, 2.0],
            "pattern": "tier_{}_data.csv",
        },
        "spam-error-data": {
            "tiers": [0.0, 0.5, 1.0, 1.5, 2.0],
            "pattern": "spam_tier_{}_data.csv",
        },
        "shot_data": {
            "tiers": [256, 512, 1024, 2048, 4096],
            "pattern": "shot_data_{}.csv",
        },
    }

    models: Dict[str, ClassifierMixin] = {
        "RandomForest": RandomForestClassifier(random_state=42),
        "KNeighbors": KNeighborsClassifier(),
        "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000),
    }

    targets = ["stationarity", "noise_type"]
    n_splits = 10
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    results: List[Dict[str, Any]] = []

    print("Starting experiments...")

    for folder, config in datasets.items():
        print(f"\nProcessing folder: {folder}")
        folder_path = os.path.join(base_dir, folder)

        for tier in config["tiers"]:
            file_name = config["pattern"].format(tier)
            file_path = os.path.join(folder_path, file_name)

            if not os.path.exists(file_path):
                print(f"  Warning: File not found: {file_path}")
                continue

            df = pd.read_csv(file_path)
            X = df.drop(columns=targets).to_numpy()

            for target in targets:
                y = df[target]

                for model_name, model in models.items():
                    mean_acc, std_acc = evaluate_target(X, y, kf, model)

                    results.append(
                        {
                            "folder": folder,
                            "tier": tier,
                            "target": target,
                            "model": model_name,
                            "mean_accuracy": mean_acc,
                            "std_accuracy": std_acc,
                        }
                    )
            print(f"  Processed tier: {tier}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False)
    print(f"\nExperiments completed. Results saved to {output_file}")


if __name__ == "__main__":
    main()
