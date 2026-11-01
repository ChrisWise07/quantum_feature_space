"""Generates publication figures of classifier accuracy across degradation tiers (Section 4.2).

Reads `classifier_results.csv` produced by `run_experiments.py` and plots the 10-fold
cross-validation mean accuracy and standard deviation error bars for each experiment,
saving PDF figures to `qfs_paper/figures/`.
"""

import os
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    """Reads `classifier_results.csv` and saves performance PDF plots to `qfs_paper/figures/`."""
    input_file = "classifier_results.csv"
    output_dir = "qfs_paper/figures"

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_file):
        print(f"File not found: {input_file}. Please run run_experiments.py first.")
        return

    df = pd.read_csv(input_file)

    titles: Dict[str, str] = {
        "combined-error-data": "Model Performance versus Increasing Experimental Error",
        "noise-scaling-data": "Model Performance versus Increasing Noise Energy",
        "pulse-error-data": "Model Performance versus Increasing Pulse Error",
        "shot_data": "Model Performance versus Increasing Number of Realisations",
        "spam-error-data": "Model Performance versus Increasing Measurement Error",
    }

    colors: Dict[str, str] = {
        "RandomForest": "#1f77b4",  # Blue
        "KNeighbors": "#ff7f0e",  # Orange
        "LogisticRegression": "#2ca02c",  # Green
    }

    line_styles: Dict[str, str] = {
        "stationarity": "-",  # Solid line
        "noise_type": "--",  # Dashed line
    }

    markers: Dict[str, str] = {
        "stationarity": "o",  # Circle marker
        "noise_type": "s",  # Square marker
    }

    x_labels: Dict[str, str] = {
        "combined-error-data": "Error Scale",
        "noise-scaling-data": "Noise Scale",
        "pulse-error-data": "Pulse Error Scale",
        "shot_data": "Shots",
        "spam-error-data": "Measurement Error Scale",
    }

    for folder, title in titles.items():
        folder_data = df[df["folder"] == folder]
        if folder_data.empty:
            print(f"No data found for folder: {folder}")
            continue

        plt.figure(figsize=(10, 6))

        for model in colors.keys():
            for target in line_styles.keys():
                subset = folder_data[
                    (folder_data["model"] == model) & (folder_data["target"] == target)
                ]

                if subset.empty:
                    continue

                subset = subset.sort_values(by="tier")

                target_name = (
                    "Stationarity" if target == "stationarity" else "Noise Profile"
                )
                label = f"{model} ({target_name})"

                plt.errorbar(
                    subset["tier"],
                    subset["mean_accuracy"],
                    yerr=subset["std_accuracy"],
                    fmt=markers[target] + line_styles[target],
                    color=colors[model],
                    label=label,
                    capsize=4,
                    markersize=6,
                    linewidth=1.5,
                )

        plt.title(title, fontsize=14)
        plt.xlabel(x_labels.get(folder, "Tier"), fontsize=12)

        if folder == "shot_data":
            plt.xscale("log", base=2)
            tiers = sorted(folder_data["tier"].unique())
            plt.xticks(tiers, labels=[str(int(t)) for t in tiers])
        else:
            tiers = sorted(folder_data["tier"].unique())
            plt.xticks(tiers, labels=[str(t) for t in tiers])

        plt.ylabel("Model Performance (Accuracy)", fontsize=12)
        plt.grid(True, linestyle=":", alpha=0.7)

        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=10)
        plt.tight_layout()

        output_file = os.path.join(output_dir, f"{folder}.pdf")
        plt.savefig(output_file, format="pdf", bbox_inches="tight")
        plt.close()

        print(f"Saved figure: {output_file}")


if __name__ == "__main__":
    main()
