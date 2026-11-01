"""Empirical calibration of target noise energies E_target via free induction decay (FID).

Implements the binary-search calibration routine described in Section 3.2 (Eqs. 11-12)
of the paper to find the ensemble-averaged energy E_target for each of the 6 noise
categories such that an uncontrolled qubit initialized in |+> decays to <sigma_x(T)> = 1/e
at the end of the simulation window T = 1.0.
"""

import torch

from qubit_sim.constants import DEVICE
from qubit_sim.noise_gen_classes import (
    ColouredGaussianNoiseGenerator,
    CombinedNoiseGenerator,
    OneOnFNoiseWithBumpNoiseGenerator,
)

from .data_gen_sim_constants import STANDARD_QUBIT_SIM

# Smaller number of shots used for fast interactive T2* calibration
TEST_SHOTS: int = 1024


def find_physically_calibrated_noise_energy(
    base_noise_profile: torch.Tensor, class_name: str
) -> float:
    """Finds the noise energy required to dephase the qubit to 1/e (T2* time) at t = T.

    Performs a binary search over a global amplitude scaling factor applied to
    `base_noise_profile` until the uncontrolled free induction decay expectation value
    <sigma_x(T)> of the initial state |+> converges to 1/e (~0.368) at the end of the
    simulation window (Section 3.2, Eqs. 11-12).

    Args:
        base_noise_profile: Unnormalised noise tensor of shape
            (1, num_time_steps, num_shots, 2).
        class_name: Human-readable label for the noise category being calibrated.

    Returns:
        The calibrated ensemble-averaged sequence energy E_target.
    """
    # Start qubit in |+> state on the Bloch equator
    initial_state = torch.tensor(
        [1.0, 1.0], dtype=torch.complex64, device=DEVICE
    ) / torch.sqrt(torch.tensor(2.0))

    # Binary search for the scaling multiplier
    low, high = 0.0, 100.0
    target_decay = 0.368  # 1/e
    best_energy = 0.0

    for iteration in range(100):
        mid = (low + high) / 2.0

        # Scale the noise (preserving the [1, Time, Shots, 2] shape)
        scaled_noise = base_noise_profile * mid

        # 1. Compute noise unitary
        noise_hams = STANDARD_QUBIT_SIM.compute_noise_hamiltonians(scaled_noise)
        unitary = STANDARD_QUBIT_SIM.compute_total_unitary(noise_hams)

        final_unitaries = unitary[0]

        # 2. Apply to |+> state
        final_states = torch.matmul(final_unitaries, initial_state)

        # 3. Measure <sigma_x> (off-diagonal coherence: 2 * Re(a * conj(b)))
        x_exp = 2 * torch.real(final_states[:, 0] * torch.conj(final_states[:, 1]))
        avg_x = torch.mean(x_exp).item()

        diff = avg_x - target_decay

        if abs(diff) < 0.00001:
            best_energy = torch.mean(
                torch.sum(torch.abs(scaled_noise) ** 2, dim=(1, 3))
            ).item()
            print(f"It took {iteration} iterations to converge for {class_name}.")
            break
        elif diff > 0:
            # Qubit did not dephase enough -> increase noise multiplier
            low = mid
        else:
            # Qubit dephased too fast -> decrease noise multiplier
            high = mid
            best_energy = torch.mean(
                torch.sum(torch.abs(scaled_noise) ** 2, dim=(1, 3))
            ).item()

    print(f"{class_name:<30} -> Calibrated T2 Energy: {best_energy:.4f}")
    return best_energy


def main() -> None:
    """Generates representative noise profiles for all 6 classes and prints calibrated T2* energies."""
    print("--- Starting T2 Noise Calibration ---")

    # Sample 1 representative parameter set dynamically
    alphas = torch.empty((1, 1), device=DEVICE).uniform_(0.5, 1.5)
    mus = torch.empty((1, 1), device=DEVICE).uniform_(5.0, 25.0)
    centre_points = torch.empty((1, 1), device=DEVICE).uniform_(0.2, 0.8)
    div_factors = torch.randint(2, 6, (1,), device=DEVICE)

    print("Generating raw noise profiles...")

    # Initialize the 6 generators
    n1 = OneOnFNoiseWithBumpNoiseGenerator(
        number_of_noise_realisations=TEST_SHOTS,
        total_num_examples=1,
        alpha=alphas,
        mu=0.0,
        device=DEVICE,
    )
    n2 = OneOnFNoiseWithBumpNoiseGenerator(
        number_of_noise_realisations=TEST_SHOTS,
        total_num_examples=1,
        non_stationary_variant=True,
        alpha=alphas,
        mu=0.0,
        non_stationary_signal_centre_point=centre_points,
        device=DEVICE,
    )
    n3 = OneOnFNoiseWithBumpNoiseGenerator(
        number_of_noise_realisations=TEST_SHOTS,
        total_num_examples=1,
        alpha=alphas,
        mu=mus,
        device=DEVICE,
    )
    n4 = OneOnFNoiseWithBumpNoiseGenerator(
        number_of_noise_realisations=TEST_SHOTS,
        total_num_examples=1,
        non_stationary_variant=True,
        alpha=alphas,
        mu=mus,
        non_stationary_signal_centre_point=centre_points,
        device=DEVICE,
    )
    n5 = ColouredGaussianNoiseGenerator(
        number_of_noise_realisations=TEST_SHOTS,
        total_num_examples=1,
        division_factors=div_factors,
        device=DEVICE,
    )
    n6 = ColouredGaussianNoiseGenerator(
        number_of_noise_realisations=TEST_SHOTS,
        total_num_examples=1,
        non_stationary_variant=True,
        division_factors=div_factors,
        device=DEVICE,
    )

    # Extract raw, unnormalised 2-axis noise profiles
    raw_n1 = CombinedNoiseGenerator(
        x_noise_generator=n1
    ).precomputed_noise_combined_noise
    raw_n2 = CombinedNoiseGenerator(
        x_noise_generator=n2
    ).precomputed_noise_combined_noise
    raw_n3 = CombinedNoiseGenerator(
        x_noise_generator=n3
    ).precomputed_noise_combined_noise
    raw_n4 = CombinedNoiseGenerator(
        x_noise_generator=n4
    ).precomputed_noise_combined_noise
    raw_n5 = CombinedNoiseGenerator(
        x_noise_generator=n5
    ).precomputed_noise_combined_noise
    raw_n6 = CombinedNoiseGenerator(
        x_noise_generator=n6
    ).precomputed_noise_combined_noise

    print("\nFinding physical energy targets (T2 = simulation window)...")
    find_physically_calibrated_noise_energy(raw_n1, "Class 1: 1/f (Stat)")
    find_physically_calibrated_noise_energy(raw_n2, "Class 2: 1/f (Non-Stat)")
    find_physically_calibrated_noise_energy(raw_n3, "Class 3: 1/f + Bump (Stat)")
    find_physically_calibrated_noise_energy(raw_n4, "Class 4: 1/f + Bump (Non-Stat)")
    find_physically_calibrated_noise_energy(raw_n5, "Class 5: Colored (Stat)")
    find_physically_calibrated_noise_energy(raw_n6, "Class 6: Colored (Non-Stat)")


if __name__ == "__main__":
    main()
