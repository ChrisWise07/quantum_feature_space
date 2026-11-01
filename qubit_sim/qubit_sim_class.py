"""High-level simulator class orchestrating open-system qubit dynamics and QFS extraction."""

from dataclasses import dataclass
from typing import Optional

import torch

from qubit_sim.qubit_sim_funcs import (
    compute_expectations_from_total_unitary,
    compute_total_unitary_2x2,
    compute_unitary_at_timestep,
    compute_unitary_from_pauli_channels,
    construct_hamiltonian_for_each_timestep_noise_realisation_batchwise,
    return_exponentiated_scaled_hamiltonians,
)


@dataclass
class QubitSimulator:
    """Simulates single-qubit evolution under time-dependent control and noise Hamiltonians.

    Implements the open quantum system evolution governed by H(t) = H_ctrl(t) + H_noise(t)
    (Section 2, Eqs. 1-3 and Section 3.4, Eq. 14) and extracts the 9-dimensional
    Quantum Feature Space (QFS) expectation values.

    Attributes:
        delta_t: Discrete simulation timestep duration Delta_t = T / M.
        max_amp: Global amplitude multiplier applied to the control pulse time series.
        noise_dynamic_operators: Pauli operators coupled to the stochastic noise
            channels, of shape (num_noise_channels, system_dimension, system_dimension).
        control_dynamic_operators: Pauli operators coupled to the control pulse
            channels, of shape (system_dimension, system_dimension) or
            (num_control_channels, system_dimension, system_dimension).
        control_static_operators: Optional static drift operators for the control
            Hamiltonian, of shape (num_static_channels, system_dimension, system_dimension).
    """

    delta_t: float
    max_amp: float
    noise_dynamic_operators: torch.Tensor
    control_dynamic_operators: torch.Tensor
    control_static_operators: Optional[torch.Tensor] = None

    def compute_control_hamiltonians(
        self,
        control_pulse_time_series: torch.Tensor,
    ) -> torch.Tensor:
        """Constructs the control Hamiltonian H_ctrl(t_m) across all timesteps and shots.

        Args:
            control_pulse_time_series: Control pulse amplitudes f_j(t_m) of shape
                (num_timesteps, num_shots, num_control_channels) or
                (batch_size, num_timesteps, num_control_channels).

        Returns:
            Control Hamiltonian tensor of shape
            (num_timesteps, num_shots, system_dimension, system_dimension) or
            (batch_size, num_timesteps, system_dimension, system_dimension).
        """
        total_num_examples = control_pulse_time_series.shape[0]

        batched_control_operators = self.control_dynamic_operators.repeat(
            total_num_examples, 1, 1, 1
        )

        if self.control_static_operators is not None:
            batched_static_operators = self.control_static_operators.repeat(
                total_num_examples, 1, 1, 1
            )
        else:
            batched_static_operators = None

        return construct_hamiltonian_for_each_timestep_noise_realisation_batchwise(
            time_evolving_elements=control_pulse_time_series * self.max_amp,
            operators_for_time_evolving_elements=batched_control_operators,
            operators_for_static_elements=batched_static_operators,
        )

    def compute_noise_hamiltonians(
        self,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """Constructs the noise Hamiltonian H_noise(t_m) across all batches, timesteps, and shots.

        Args:
            noise: Stochastic noise realisations beta_j(t_m) of shape
                (batch_size, num_timesteps, num_shots, num_noise_channels).

        Returns:
            Noise Hamiltonian tensor of shape
            (batch_size, num_timesteps, num_shots, system_dimension, system_dimension).
        """
        total_num_examples = noise.shape[0]

        batched_noise_operators = self.noise_dynamic_operators.repeat(
            total_num_examples, 1, 1, 1
        )

        return construct_hamiltonian_for_each_timestep_noise_realisation_batchwise(
            time_evolving_elements=noise,
            operators_for_time_evolving_elements=batched_noise_operators,
        )

    def compute_total_unitary(
        self,
        hamiltonians: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the total time-ordered evolution unitary U(T) from step Hamiltonians.

        Args:
            hamiltonians: Time-dependent Hamiltonian tensor H(t_m) of shape
                (batch_size, num_timesteps, ..., system_dimension, system_dimension).

        Returns:
            Total evolution operator U(T) of shape
            (batch_size, ..., system_dimension, system_dimension).
        """
        if hamiltonians.shape[-1] == 2:
            return compute_total_unitary_2x2(
                hamiltonians=hamiltonians,
                delta_T=self.delta_t,
            )

        scaled_exponentiated_hamiltonians = return_exponentiated_scaled_hamiltonians(
            hamiltonians=hamiltonians,
            delta_T=self.delta_t,
        )

        return compute_unitary_at_timestep(
            exponential_hamiltonians=scaled_exponentiated_hamiltonians,
        )

    def compute_expectations_from_noise_and_control(
        self,
        control_pulse_time_series: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        noise_scale: float = 1.0,
    ) -> torch.Tensor:
        """Simulates the noisy control sequence and returns the 3x3 QFS expectation matrix.

        Constructs H(t_m) = H_ctrl(t_m) + H_noise(t_m), integrates the Lie-Trotter
        evolution operator U(T), and averages the 9 Pauli expectations over all
        stochastic realisations (Section 3.4).

        For 2x2 single-qubit systems, uses `compute_unitary_from_pauli_channels` to
        integrate the evolution directly in real SU(2) quaternion space without
        allocating intermediate (B, M, K, 2, 2) complex64 Hamiltonian tensors.

        Args:
            control_pulse_time_series: Control pulse tensor of shape
                (num_timesteps, num_shots, num_control_channels).
            noise: Optional stochastic noise tensor of shape
                (batch_size, num_timesteps, num_shots, num_noise_channels). If None,
                simulates noise-free evolution under `control_pulse_time_series`.
            noise_scale: Optional global amplitude multiplier applied to `noise`.

        Returns:
            Ensemble-averaged Pauli expectation values of shape (batch_size, 3, 3).
        """
        if self.control_dynamic_operators.shape[-1] == 2:
            total_unitary = compute_unitary_from_pauli_channels(
                control_pulse_time_series=control_pulse_time_series,
                max_amp=self.max_amp,
                delta_t=self.delta_t,
                control_dynamic_operators=self.control_dynamic_operators,
                noise_dynamic_operators=self.noise_dynamic_operators,
                control_static_operators=self.control_static_operators,
                noise=noise,
                noise_scale=noise_scale,
            )
            return compute_expectations_from_total_unitary(
                total_unitary=total_unitary,
            )

        all_timesteps_control_hamiltonians = self.compute_control_hamiltonians(
            control_pulse_time_series=control_pulse_time_series
        )

        if all_timesteps_control_hamiltonians.ndim == 4:
            all_timesteps_control_hamiltonians = (
                all_timesteps_control_hamiltonians.unsqueeze(0)
            )

        if noise is not None:
            scaled_noise = noise * noise_scale if noise_scale != 1.0 else noise
            all_timesteps_noise_hamiltonians = self.compute_noise_hamiltonians(
                noise=scaled_noise
            )

            total_hamiltonians = (
                all_timesteps_control_hamiltonians + all_timesteps_noise_hamiltonians
            )
        else:
            total_hamiltonians = all_timesteps_control_hamiltonians

        total_unitary = self.compute_total_unitary(hamiltonians=total_hamiltonians)

        return compute_expectations_from_total_unitary(
            total_unitary=total_unitary,
        )
