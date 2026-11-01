"""Demonstrates black-box noise diagnosis and spectral bump localisation in QFS space (Section 4.3).

Trains Random Forest classifiers on the compound Level 1.0 QFS dataset to diagnose an
unseen stationary 1/f + bump target noise profile with resonance frequency mu = 15.0,
and then identifies the unknown spectral bump frequency by minimising the Euclidean
distance ||F(mu) - F_target||_2 across 21 candidate frequencies mu in {5.0, 6.0, ..., 25.0}.
"""

from typing import List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import torch

from data_gen.data_gen_sim_constants import (
    CLASS_TARGET_ENERGIES,
    MEASUREMENT_ERROR_TIER_PARAMETERS,
    STANDARD_QUBIT_SIM,
)
from data_gen.utils import apply_spam_errors, generate_tier_control_pulses
from qubit_sim.constants import DEVICE
from qubit_sim.noise_gen_classes import (
    CombinedNoiseGenerator,
    OneOnFNoiseWithBumpNoiseGenerator,
)
from qubit_sim.noise_gen_funcs import normalize_noise_ensemble_per_profile


def main() -> None:
    """Runs the two-stage QFS noise diagnosis and spectral bump frequency sweep."""
    print("Loading Tier 1.0 Data...")
    df = pd.read_csv("csv-files-for-ML-models/combined-error-data/tier_1.0_data.csv")
    X_raw = df.drop(columns=["stationarity", "noise_type"]).to_numpy()

    y_noise = df["noise_type"]
    print("Training Noise Type ML model (full dataset)...")
    rfc_noise = RandomForestClassifier(n_estimators=100)
    rfc_noise.fit(X_raw, y_noise)

    y_stat = df["stationarity"]
    print("Training Stationarity ML model (full dataset)...")
    rfc_stat = RandomForestClassifier(n_estimators=100)
    rfc_stat.fit(X_raw, y_stat)

    tier = 1.0
    num_shots = 1024
    print(f"\n--- Using {num_shots} Shots ---")
    target_mu = 15.0

    # 1. Generate Level 1.0 control pulses once
    torch.manual_seed(12345)
    control_pulses = generate_tier_control_pulses(tier, num_shots=num_shots).to(DEVICE)

    print(f"\nSimulating Target Profile (freq={target_mu})...")

    torch.manual_seed(42)  # Fixed seed for noise realisation

    target_generator = OneOnFNoiseWithBumpNoiseGenerator(
        number_of_noise_realisations=num_shots,
        total_num_examples=1,
        alpha=torch.tensor([[1.0]], device=DEVICE),
        mu=torch.tensor([[target_mu]], device=DEVICE),
        device=DEVICE,
    )
    target_noise = CombinedNoiseGenerator(
        x_noise_generator=target_generator
    ).precomputed_noise_combined_noise
    target_noise_norm = normalize_noise_ensemble_per_profile(
        target_noise, target_energy=CLASS_TARGET_ENERGIES["1/f + Bump (Stat)"]
    )

    target_qfs_raw = STANDARD_QUBIT_SIM.compute_expectations_from_noise_and_control(
        control_pulse_time_series=control_pulses, noise=target_noise_norm * tier
    )
    target_qfs = apply_spam_errors(
        target_qfs_raw, *MEASUREMENT_ERROR_TIER_PARAMETERS[tier]
    )
    target_np = target_qfs.view(1, 9).cpu().numpy()

    pred_noise = rfc_noise.predict(target_np)[0]
    pred_stat = rfc_stat.predict(target_np)[0]

    output_text = f"Target Diagnosis (freq={target_mu}):\n"
    output_text += f"  Noise Type Predicted: {pred_noise}\n"
    output_text += f"  Stationarity Predicted: {pred_stat}\n\n"

    print(output_text, end="")

    freqs = np.arange(5.0, 26.0)
    candidates_qfs_list: List[np.ndarray] = []

    print("Simulating 21 Candidates...")
    for f in freqs:
        torch.manual_seed(42)  # Use same seed so only the bump frequency changes

        cand_gen = OneOnFNoiseWithBumpNoiseGenerator(
            number_of_noise_realisations=num_shots,
            total_num_examples=1,
            alpha=torch.tensor([[1.0]], device=DEVICE),
            mu=torch.tensor([[f]], device=DEVICE),
            device=DEVICE,
        )
        cand_noise = CombinedNoiseGenerator(
            x_noise_generator=cand_gen
        ).precomputed_noise_combined_noise
        cand_noise_norm = normalize_noise_ensemble_per_profile(
            cand_noise, target_energy=CLASS_TARGET_ENERGIES["1/f + Bump (Stat)"]
        )

        cand_qfs_raw = STANDARD_QUBIT_SIM.compute_expectations_from_noise_and_control(
            control_pulse_time_series=control_pulses,
            noise=cand_noise_norm * tier,
        )
        cand_qfs = apply_spam_errors(
            cand_qfs_raw, *MEASUREMENT_ERROR_TIER_PARAMETERS[tier]
        )
        candidates_qfs_list.append(cand_qfs.view(9).cpu().numpy())

    candidates_qfs = np.array(candidates_qfs_list)

    diff = candidates_qfs - target_np[0]
    distances = np.linalg.norm(diff, axis=1)

    closest_idx = int(np.argmin(distances))
    closest_freq = freqs[closest_idx]

    print("Results:")
    for f, d in zip(freqs, distances):
        marker = "<-- CLOSEST" if f == closest_freq else ""
        print(f"  Freq: {f:6.1f} | Distance: {d:.6f} {marker}")

    conclusion = f"\nConclusion: Target was freq={target_mu}. Closest candidate was freq={closest_freq:.1f}.\n"
    print(conclusion, end="")


if __name__ == "__main__":
    main()
