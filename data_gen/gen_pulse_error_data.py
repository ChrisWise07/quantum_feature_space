"""Generates QFS datasets across increasing control pulse error tiers (Experiment 1).

Evaluates the 600 precomputed noise profiles under CPMG-10 control sequences with
increasing pulse width and dynamic amplitude/timing jitter across degradation levels
{0.0, 0.5, 1.0, 1.5, 2.0} (Section 4.1, Table 2), saving the resulting 9-dimensional
QFS feature vectors to `./csv-files-for-ML-models/pulse-error-data/`.
"""

import glob
import os

import torch

from qubit_sim.constants import DEVICE

from .data_gen_sim_constants import CONTROL_PULSE_TIER_PARAMETERS
from .utils import generate_tier_control_pulses, simulate_and_save_qfs_dataset


def main() -> None:
    """Simulates and saves QFS datasets for each control pulse degradation tier."""
    data_dir = "precomputed_4096_shots"
    output_dir = "./csv-files-for-ML-models/pulse-error-data"
    os.makedirs(output_dir, exist_ok=True)

    metadata = torch.load(os.path.join(data_dir, "master_metadata.pt"))
    s_ns_flags = metadata["flags"]
    noise_types = metadata["types"]

    chunk_files = sorted(glob.glob(os.path.join(data_dir, "chunk_*.pt")))

    for tier in CONTROL_PULSE_TIER_PARAMETERS.keys():
        print(f"\n--- Starting Tier {tier} Simulation ---")

        torch.manual_seed(42)
        tier_control_pulses = generate_tier_control_pulses(tier).to(DEVICE)

        out_file = os.path.join(output_dir, f"tier_{tier}_data.csv")
        simulate_and_save_qfs_dataset(
            chunk_files=chunk_files,
            s_ns_flags=s_ns_flags,
            noise_types=noise_types,
            control_pulses=tier_control_pulses,
            output_csv_path=out_file,
        )


if __name__ == "__main__":
    main()
