"""Generates and saves the precomputed 600-profile noise ensemble dataset to disk.

Constructs profiles for each of the 6 noise categories (3 spectral classes x 2
stationarity variants, Section 3.1 and Table 1), normalises each profile to its
calibrated T2* energy target (Section 3.2), and streams chunked `.pt` files in float16
format to disk along with `master_metadata.pt`.
"""

import os
from typing import Callable, List, Tuple

import torch

from qubit_sim.constants import DEVICE
from qubit_sim.noise_gen_classes import (
    BaseNoiseGenerator,
    ColouredGaussianNoiseGenerator,
    CombinedNoiseGenerator,
    OneOnFNoiseWithBumpNoiseGenerator,
)
from qubit_sim.noise_gen_funcs import normalize_noise_ensemble_per_profile

from .data_gen_sim_constants import CLASS_TARGET_ENERGIES, IDEAL_NUM_SHOTS

torch.manual_seed(0)


def generate_noise_profiles_to_disk(
    total_num_profiles: int,
    chunk_size: int = 10,
    save_dir: str = "precomputed_4096_shots",
) -> str:
    """Generates, normalises, and saves chunked noise ensembles and metadata to disk.

    Samples physical noise parameters uniformly across the ranges specified in Table 1:
    - 1/f exponent `alpha` in U(0.5, 1.5)
    - Spectral bump centre `mu` in U(5.0, 25.0)
    - Non-stationary Gaussian peak location `c` in U(0.2, 0.8)
    - Coloured Gaussian filter width divisor `d` in {2, 3, 4, 5}

    Interleaves the 6 classes per chunk so every chunk contains a balanced mix of classes,
    normalises each profile to its `CLASS_TARGET_ENERGIES` value, and saves float16 `.pt`
    chunk files alongside `master_metadata.pt`.

    Args:
        total_num_profiles: Total number of profiles to generate across all 6 categories
            (must be a multiple of 6; e.g., 600 gives 100 per category).
        chunk_size: Number of profiles per category generated in each memory chunk
            (each saved chunk file contains `6 * chunk_size` profiles).
        save_dir: Directory path where chunk `.pt` files and `master_metadata.pt` are saved.

    Returns:
        Path to the directory containing the saved dataset chunks.
    """
    n_total = total_num_profiles // 6  # Total variations per class type

    os.makedirs(save_dir, exist_ok=True)

    s_ns_flags: List[int] = []
    noise_types: List[int] = []

    for start_idx in range(0, n_total, chunk_size):
        n_chunk = min(chunk_size, n_total - start_idx)

        # 1. Sample physical noise parameters (Section 3.1, Table 1)
        alphas = torch.empty((n_chunk, 1), device=DEVICE).uniform_(0.5, 1.5)
        mus = torch.empty((n_chunk, 1), device=DEVICE).uniform_(5.0, 25.0)
        centre_points = torch.empty((n_chunk, 1), device=DEVICE).uniform_(0.2, 0.8)
        div_factors = torch.randint(2, 6, (n_chunk,), device=DEVICE)

        # 2. Define sequential builders for the 6 categories to minimise peak VRAM
        #    while preserving the exact RNG draw order across n1..n6.
        category_builders: List[Tuple[Callable[[], BaseNoiseGenerator], float]] = [
            (
                lambda: OneOnFNoiseWithBumpNoiseGenerator(
                    number_of_noise_realisations=IDEAL_NUM_SHOTS,
                    total_num_examples=n_chunk,
                    alpha=alphas,
                    mu=0.0,
                    device=DEVICE,
                ),
                CLASS_TARGET_ENERGIES["1/f (Stat)"],
            ),
            (
                lambda: OneOnFNoiseWithBumpNoiseGenerator(
                    number_of_noise_realisations=IDEAL_NUM_SHOTS,
                    total_num_examples=n_chunk,
                    non_stationary_variant=True,
                    alpha=alphas,
                    mu=0.0,
                    non_stationary_signal_centre_point=centre_points,
                    device=DEVICE,
                ),
                CLASS_TARGET_ENERGIES["1/f (Non-Stat)"],
            ),
            (
                lambda: OneOnFNoiseWithBumpNoiseGenerator(
                    number_of_noise_realisations=IDEAL_NUM_SHOTS,
                    total_num_examples=n_chunk,
                    alpha=alphas,
                    mu=mus,
                    device=DEVICE,
                ),
                CLASS_TARGET_ENERGIES["1/f + Bump (Stat)"],
            ),
            (
                lambda: OneOnFNoiseWithBumpNoiseGenerator(
                    number_of_noise_realisations=IDEAL_NUM_SHOTS,
                    total_num_examples=n_chunk,
                    non_stationary_variant=True,
                    alpha=alphas,
                    mu=mus,
                    non_stationary_signal_centre_point=centre_points,
                    device=DEVICE,
                ),
                CLASS_TARGET_ENERGIES["1/f + Bump (Non-Stat)"],
            ),
            (
                lambda: ColouredGaussianNoiseGenerator(
                    number_of_noise_realisations=IDEAL_NUM_SHOTS,
                    total_num_examples=n_chunk,
                    division_factors=div_factors,
                    device=DEVICE,
                ),
                CLASS_TARGET_ENERGIES["Colored (Stat)"],
            ),
            (
                lambda: ColouredGaussianNoiseGenerator(
                    number_of_noise_realisations=IDEAL_NUM_SHOTS,
                    total_num_examples=n_chunk,
                    non_stationary_variant=True,
                    division_factors=div_factors,
                    device=DEVICE,
                ),
                CLASS_TARGET_ENERGIES["Colored (Non-Stat)"],
            ),
        ]

        # 3. Pre-allocate interleaved float16 chunk tensor on GPU and fill class-by-class
        chunk_tensor = torch.empty(
            (n_chunk, 6, 1024, IDEAL_NUM_SHOTS, 2),
            dtype=torch.float16,
            device=DEVICE,
        )

        for class_idx, (builder, target_energy) in enumerate(category_builders):
            generator = builder()
            combined = CombinedNoiseGenerator(
                x_noise_generator=generator
            ).precomputed_noise_combined_noise
            normalised = normalize_noise_ensemble_per_profile(
                combined, target_energy=target_energy
            )
            chunk_tensor[:, class_idx] = normalised
            del generator, combined, normalised

        chunk_tensor = chunk_tensor.view(n_chunk * 6, 1024, IDEAL_NUM_SHOTS, 2)

        # 4. Track stationarity and noise-type metadata labels
        chunk_flags = [flag for _ in range(n_chunk) for flag in (0, 1, 0, 1, 0, 1)]
        chunk_types = [ntype for _ in range(n_chunk) for ntype in (0, 0, 1, 1, 2, 2)]
        s_ns_flags.extend(chunk_flags)
        noise_types.extend(chunk_types)

        # 5. Save chunk to disk in float16
        file_path = os.path.join(save_dir, f"chunk_{start_idx}.pt")
        torch.save(
            {
                "noise": chunk_tensor.cpu(),
                "flags": chunk_flags,
                "types": chunk_types,
            },
            file_path,
        )

        del chunk_tensor

        print(
            f"Saved {file_path} - Progress: {len(s_ns_flags)} / {total_num_profiles} profiles..."
        )

    # Save the master metadata file
    torch.save(
        {"flags": s_ns_flags, "types": noise_types},
        os.path.join(save_dir, "master_metadata.pt"),
    )
    return save_dir


def main() -> None:
    """Entry point for generating the 600-profile precomputed noise dataset."""
    torch.manual_seed(0)

    num_profiles_to_generate = 600
    print(
        f"Generating {num_profiles_to_generate} profiles with {IDEAL_NUM_SHOTS} shots each..."
    )

    save_directory = generate_noise_profiles_to_disk(
        total_num_profiles=num_profiles_to_generate,
        chunk_size=10,
        save_dir="precomputed_4096_shots",
    )

    print(f"Generation Complete! Dataset saved in the '{save_directory}' folder.")


if __name__ == "__main__":
    main()
