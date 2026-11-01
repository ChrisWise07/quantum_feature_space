"""Utility functions for CPMG control pulse generation, SPAM errors, and QFS dataset simulation."""

from typing import List, Optional, Tuple, Union

import pandas as pd
import torch

from qubit_sim.constants import DEVICE

from .data_gen_sim_constants import (
    COLUMN_LABELS,
    CONTROL_PULSE_TIER_PARAMETERS,
    IDEAL_NUM_SHOTS,
    NUM_CONTROL_CHANNELS,
    NUM_PULSES_PER_TRAIN,
    STANDARD_QUBIT_SIM,
    TIME_STEP_VALUES,
    TOTAL_TIME,
)


def generate_gaussian_pulses(
    number_of_channels: int,
    time_range_values: torch.Tensor,
    pulse_parameters: torch.Tensor,
) -> torch.Tensor:
    """Evaluates a multi-pulse Gaussian control sequence across discrete timesteps.

    Computes f(t_m) = sum_{p=1}^{N_p} A_p * exp(-(t_m - tau_p)^2 / (2 * sigma_p^2))
    across all shots in the batch simultaneously (Section 3.3, Eq. 13).

    Args:
        number_of_channels: Number of control channels (e.g., 1 for x-axis control).
        time_range_values: 1D tensor of discrete time points t_m of shape
            (num_time_steps,).
        pulse_parameters: Tensor of per-pulse parameters of shape
            (num_shots, num_pulses, number_of_channels * 3), where the last dimension
            stores (amplitude A_p, centre position tau_p, width sigma_p) for each channel.

    Returns:
        Control pulse time series tensor of shape
        (num_time_steps, num_shots, number_of_channels).
    """
    amplitude = torch.stack(
        [pulse_parameters[:, :, 0 + 3 * i] for i in range(number_of_channels)],
        dim=-1,
    )

    position = torch.stack(
        [pulse_parameters[:, :, 1 + 3 * i] for i in range(number_of_channels)],
        dim=-1,
    )

    std = torch.stack(
        [pulse_parameters[:, :, 2 + 3 * i] for i in range(number_of_channels)],
        dim=-1,
    )

    time_range_expanded = time_range_values[:, None, None, None]

    # Expand parameters to [1, num_shots, num_pulses, num_channels]
    amplitude_expanded = amplitude[None, :, :, :]
    position_expanded = position[None, :, :, :]
    std_expanded = std[None, :, :, :]

    # Broadcast across [num_time_steps, num_shots, num_pulses, num_channels]
    signal = amplitude_expanded * torch.exp(
        -0.5 * ((time_range_expanded - position_expanded) / std_expanded) ** 2
    )

    # Sum over the pulses dimension (dim=2) -> [num_time_steps, num_shots, num_channels]
    return signal.sum(dim=2)


def generate_tier_control_pulses(
    tier: float, num_shots: int = IDEAL_NUM_SHOTS
) -> torch.Tensor:
    """Generates a batch of CPMG-10 Gaussian pi-pulse sequences for a given hardware level.

    Samples dynamic per-pulse amplitude jitter (nu_p) and timing jitter (delta_p)
    according to the degradation level specifications in `CONTROL_PULSE_TIER_PARAMETERS`
    (Section 3.3, Eq. 13 and Table 2). Pulse peak amplitudes A_p are scaled inversely
    with the Gaussian width sigma so that the ideal pulse area equals pi.

    Args:
        tier: Hardware degradation level key in `{0.0, 0.5, 1.0, 1.5, 2.0}`.
        num_shots: Number of stochastic control sequence realisations K to generate.

    Returns:
        Control pulse time series tensor of shape
        (num_time_steps, num_shots, num_control_channels) on `DEVICE`.
    """
    amp_err, time_err, static_width = CONTROL_PULSE_TIER_PARAMETERS[tier]

    # 1. Ideal CPMG-10 pi-pulse parameters (integral of Gaussian A * sigma * sqrt(2*pi) = pi)
    base_area = torch.pi
    base_positions = (torch.arange(1, NUM_PULSES_PER_TRAIN + 1) - 0.5) * (
        TOTAL_TIME / NUM_PULSES_PER_TRAIN
    )

    # 2. Sample dynamic jitter uniformly from [-limit, +limit] across all shots and pulses
    amp_jitter = amp_err * (2 * torch.rand(num_shots, NUM_PULSES_PER_TRAIN, 1) - 1)
    time_jitter = (
        time_err
        * (TOTAL_TIME / NUM_PULSES_PER_TRAIN)
        * (2 * torch.rand(num_shots, NUM_PULSES_PER_TRAIN, 1) - 1)
    )

    # 3. Apply jitter to pulse areas and centre positions
    areas = base_area * (1 + amp_jitter)
    centre_positions = base_positions.view(1, NUM_PULSES_PER_TRAIN, 1) + time_jitter
    std_values = torch.full((num_shots, NUM_PULSES_PER_TRAIN, 1), static_width)

    amplitudes = areas / (std_values * torch.sqrt(torch.tensor(2 * torch.pi)))

    pulse_parameters = torch.cat([amplitudes, centre_positions, std_values], dim=-1)

    control_pulses = generate_gaussian_pulses(
        number_of_channels=NUM_CONTROL_CHANNELS,
        time_range_values=TIME_STEP_VALUES.to(DEVICE),
        pulse_parameters=pulse_parameters.to(DEVICE),
    )

    return control_pulses


def apply_spam_errors(
    expectations: Union[torch.Tensor, pd.DataFrame],
    epsilon_0: float,
    epsilon_1: float,
) -> Union[torch.Tensor, pd.DataFrame]:
    """Applies asymmetric readout misclassification (SPAM) affine transformation.

    Transforms ideal Pauli expectation values E according to Section 4.1:
        E_noisy = E * (1 - epsilon_0 - epsilon_1) + (epsilon_1 - epsilon_0),
    where `epsilon_0 = P(1|0)` and `epsilon_1 = P(0|1)`.

    Args:
        expectations: Ideal expectation values as a `torch.Tensor` or `pd.DataFrame`.
        epsilon_0: Probability of misclassifying state |0> as |1>.
        epsilon_1: Probability of misclassifying state |1> as |0>.

    Returns:
        SPAM-corrupted expectation values of the same type and shape as `expectations`.
    """
    scale = 1.0 - epsilon_0 - epsilon_1
    shift = epsilon_1 - epsilon_0

    return (expectations * scale) + shift


def simulate_and_save_qfs_dataset(
    chunk_files: List[str],
    s_ns_flags: List[int],
    noise_types: List[int],
    control_pulses: torch.Tensor,
    output_csv_path: str,
    num_shots: int = IDEAL_NUM_SHOTS,
    noise_scale: float = 1.0,
    spam_error_params: Optional[Tuple[float, float]] = None,
    sim_batch_size: int = 60,
) -> None:
    """Simulates QFS expectation vectors across precomputed noise chunks and saves to CSV.

    Streams precomputed noise chunks from disk, slices to `num_shots` realisations,
    evaluates the 9-dimensional QFS vectors on the GPU (promoting float16 noise to
    float32 and applying `noise_scale` directly in fused kernel registers), applies
    optional SPAM readout errors, and writes the labelled dataset to `output_csv_path`.

    Args:
        chunk_files: Sorted list of file paths to precomputed `.pt` noise chunks.
        s_ns_flags: List of binary stationarity labels (0 = stationary, 1 = non-stationary)
            for all profiles across the dataset.
        noise_types: List of integer noise class labels (0 = 1/f, 1 = 1/f + bump,
            2 = coloured Gaussian) for all profiles across the dataset.
        control_pulses: Control pulse time series tensor of shape
            (num_time_steps, num_shots, num_control_channels) on `DEVICE`.
        output_csv_path: Destination file path for the generated CSV dataset.
        num_shots: Number of realisations K to slice from each precomputed noise chunk.
        noise_scale: Global amplitude multiplier applied to the noise realisations.
        spam_error_params: Optional tuple `(epsilon_0, epsilon_1)` of SPAM readout
            misclassification rates. If None, no SPAM transformation is applied.
        sim_batch_size: Number of noise profiles simulated per GPU batch (defaults to
            60, processing an entire precomputed chunk in a single pass).
    """
    tier_expectations: List[torch.Tensor] = []

    with torch.no_grad():
        for file_idx, chunk_file in enumerate(chunk_files):
            print(f"Processing chunk {file_idx + 1}/{len(chunk_files)}...")

            chunk_data = torch.load(chunk_file)
            chunk_noise = chunk_data["noise"]

            for start_idx in range(0, len(chunk_noise), sim_batch_size):
                end_idx = start_idx + sim_batch_size
                noise_micro_batch = chunk_noise[start_idx:end_idx, :, :num_shots].to(
                    DEVICE
                )

                batch_expectations = (
                    STANDARD_QUBIT_SIM.compute_expectations_from_noise_and_control(
                        control_pulse_time_series=control_pulses,
                        noise=noise_micro_batch,
                        noise_scale=noise_scale,
                    )
                )

                if spam_error_params is not None:
                    batch_expectations = apply_spam_errors(
                        batch_expectations, *spam_error_params
                    )

                tier_expectations.append(
                    batch_expectations.view(len(noise_micro_batch), 9).cpu()
                )

                del noise_micro_batch, batch_expectations

            del chunk_noise, chunk_data

    all_expectations = torch.cat(tier_expectations, dim=0)

    data_frame = pd.DataFrame(all_expectations.numpy(), columns=COLUMN_LABELS)
    data_frame["stationarity"] = s_ns_flags
    data_frame["noise_type"] = noise_types

    data_frame.to_csv(output_csv_path, index=False)
    print(f"Saved dataset to {output_csv_path}")
