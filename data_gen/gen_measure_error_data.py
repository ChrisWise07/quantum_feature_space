"""Generates QFS datasets across increasing SPAM readout error tiers (Experiment 2).

Applies the analytical asymmetric readout misclassification transformation (Section 4.1,
Table 2) across levels {0.0, 0.5, 1.0, 1.5, 2.0} to the ideal baseline QFS dataset
(`tier_0.0_data.csv`), saving the resulting datasets to
`./csv-files-for-ML-models/spam-error-data/`.
"""

import os

import pandas as pd

from .data_gen_sim_constants import MEASUREMENT_ERROR_TIER_PARAMETERS
from .utils import apply_spam_errors


def main() -> None:
    """Applies SPAM error tiers to the baseline Tier 0.0 dataset and saves to CSV."""
    ideal_data_path = "./csv-files-for-ML-models/pulse-error-data/tier_0.0_data.csv"
    output_dir = "./csv-files-for-ML-models/spam-error-data"
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading ideal baseline data from: {ideal_data_path}\n")
    df_ideal = pd.read_csv(ideal_data_path)

    for tier, (eps_0, eps_1) in MEASUREMENT_ERROR_TIER_PARAMETERS.items():
        print(f"Applying SPAM Tier {tier} (eps_0={eps_0}, eps_1={eps_1})...")

        df_tier = df_ideal.copy()
        qfs_cols = [
            c for c in df_ideal.columns if c not in ("stationarity", "noise_type")
        ]
        df_tier[qfs_cols] = apply_spam_errors(df_ideal[qfs_cols], eps_0, eps_1)

        out_file = os.path.join(output_dir, f"spam_tier_{tier}_data.csv")
        df_tier.to_csv(out_file, index=False)
        print(f"Saved -> {out_file}\n")


if __name__ == "__main__":
    main()
