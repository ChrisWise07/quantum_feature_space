"""Generates QFS datasets across increasing noise energy multipliers (Experiment 3).

Evaluates the 600 precomputed noise profiles under ideal CPMG-10 control pulses (Tier 0.0)
while scaling the noise amplitude by {0.25, 0.5, 1.0, 1.5, 2.0} relative to the T2*-calibrated
baseline (Section 4.1, Table 2), saving the resulting QFS feature vectors to
`./csv-files-for-ML-models/noise-scaling-data/`.
"""

import glob
import os

import torch

from qubit_sim.constants import DEVICE

from .utils import generate_tier_control_pulses, simulate_and_save_qfs_dataset


def main() -> None:
    """Simulates and saves QFS datasets for each global noise energy multiplier."""
    data_dir = "precomputed_4096_shots"
    output_dir = "./csv-files-for-ML-models/noise-scaling-data"
    os.makedirs(output_dir, exist_ok=True)

    metadata = torch.load(os.path.join(data_dir, "master_metadata.pt"))
    s_ns_flags = metadata["flags"]
    noise_types = metadata["types"]

    chunk_files = sorted(glob.glob(os.path.join(data_dir, "chunk_*.pt")))

    noise_scales = [0.25, 0.5, 1.0, 1.5, 2.0]

    print("Generating Ideal Control Pulses (Tier 0.0)...")
    torch.manual_seed(42)
    ideal_control_pulses = generate_tier_control_pulses(0.0).to(DEVICE)

    for scale in noise_scales:
        print(f"\n--- Starting Noise Scale {scale}x Simulation ---")

        out_file = os.path.join(output_dir, f"noise_scale_{scale}_data.csv")
        simulate_and_save_qfs_dataset(
            chunk_files=chunk_files,
            s_ns_flags=s_ns_flags,
            noise_types=noise_types,
            control_pulses=ideal_control_pulses,
            output_csv_path=out_file,
            noise_scale=scale,
        )


if __name__ == "__main__":
    main()
