"""Generates QFS datasets across varying numbers of measurement shots K (Experiment 4).

Evaluates the 600 precomputed noise profiles under ideal CPMG-10 control pulses (Tier 0.0)
using subsets of K in {256, 512, 1024, 2048, 4096} realisations (Section 4.1, Table 2),
saving the resulting QFS feature vectors to `./csv-files-for-ML-models/shot_data/`.
"""

import glob
import os

import torch

from qubit_sim.constants import DEVICE

from .utils import generate_tier_control_pulses, simulate_and_save_qfs_dataset


def main() -> None:
    """Simulates and saves QFS datasets for each ensemble shot count K."""
    data_dir = "precomputed_4096_shots"
    output_dir = "./csv-files-for-ML-models/shot_data"
    os.makedirs(output_dir, exist_ok=True)

    metadata = torch.load(os.path.join(data_dir, "master_metadata.pt"))
    s_ns_flags = metadata["flags"]
    noise_types = metadata["types"]

    chunk_files = sorted(glob.glob(os.path.join(data_dir, "chunk_*.pt")))

    print("Generating Ideal Control Pulses (Tier 0.0)...")
    torch.manual_seed(42)
    ideal_control_pulses = generate_tier_control_pulses(0.0).to(DEVICE)

    for num_shots in [256, 512, 1024, 2048, 4096]:
        print(f"\n--- Starting Simulation with {num_shots} Shots ---")

        ideal_control_pulses_sliced = ideal_control_pulses[:, :num_shots]
        out_file = os.path.join(output_dir, f"shot_data_{num_shots}.csv")

        simulate_and_save_qfs_dataset(
            chunk_files=chunk_files,
            s_ns_flags=s_ns_flags,
            noise_types=noise_types,
            control_pulses=ideal_control_pulses_sliced,
            output_csv_path=out_file,
            num_shots=num_shots,
        )


if __name__ == "__main__":
    main()
