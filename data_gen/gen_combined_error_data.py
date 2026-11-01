"""Generates QFS datasets under simultaneous compound hardware degradation (Experiment 5).

Simulates all four imperfection sources compounded simultaneously across degradation levels
{0.0, 0.5, 1.0, 1.5, 2.0} (Section 4.1, Table 2):
- Degraded CPMG-10 control pulse width and amplitude/timing jitter
- Reduced ensemble shot counts K in {4096, 2048, 1024, 512, 256}
- Increasing noise energy multipliers {0.25x, 0.5x, 1.0x, 1.5x, 2.0x}
- Asymmetric SPAM readout misclassification errors (epsilon_0, epsilon_1)

Saves the resulting QFS datasets to `./csv-files-for-ML-models/combined-error-data/`.
"""

import glob
import os

import torch

from qubit_sim.constants import DEVICE

from .data_gen_sim_constants import (
    CONTROL_PULSE_TIER_PARAMETERS,
    MEASUREMENT_ERROR_TIER_PARAMETERS,
)
from .utils import generate_tier_control_pulses, simulate_and_save_qfs_dataset


def main() -> None:
    """Simulates and saves QFS datasets for each compound hardware degradation tier."""
    data_dir = "precomputed_4096_shots"
    output_dir = "./csv-files-for-ML-models/combined-error-data"
    os.makedirs(output_dir, exist_ok=True)

    metadata = torch.load(os.path.join(data_dir, "master_metadata.pt"))
    s_ns_flags = metadata["flags"]
    noise_types = metadata["types"]

    chunk_files = sorted(glob.glob(os.path.join(data_dir, "chunk_*.pt")))

    for tier, num_shots, noise_str in zip(
        CONTROL_PULSE_TIER_PARAMETERS.keys(),
        [4096, 2048, 1024, 512, 256],
        [0.25, 0.5, 1.0, 1.5, 2.0],
    ):
        print(f"\n--- Starting Tier {tier} Simulation ---")

        torch.manual_seed(42)
        tier_control_pulses = generate_tier_control_pulses(
            tier, num_shots=num_shots
        ).to(DEVICE)

        out_file = os.path.join(output_dir, f"tier_{tier}_data.csv")
        simulate_and_save_qfs_dataset(
            chunk_files=chunk_files,
            s_ns_flags=s_ns_flags,
            noise_types=noise_types,
            control_pulses=tier_control_pulses,
            output_csv_path=out_file,
            num_shots=num_shots,
            noise_scale=noise_str,
            spam_error_params=MEASUREMENT_ERROR_TIER_PARAMETERS[tier],
        )


if __name__ == "__main__":
    main()
