"""Dataclasses for generating single-axis and multi-axis stochastic qubit noise.

Provides configurable generator classes for stationary and non-stationary 1/f noise,
1/f noise with a Gaussian resonance bump, and coloured Gaussian noise, as well as
`CombinedNoiseGenerator` for coupling transverse (sigma_x) and longitudinal (sigma_z)
noise channels (see Section 3.1, Eq. 10 of the manuscript).
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Union

import torch

from qubit_sim.noise_gen_funcs import (
    generate_coloured_gaussian_noise,
    generate_noise_time_series_with_one_on_f_noise,
    generate_spectral_density_of_one_on_f_noise_with_bump,
    generate_sqrt_scaled_spectral_density,
    generate_time_domain_signal_for_noise,
)


@dataclass
class BaseNoiseGenerator:
    """Base class for single-axis stochastic noise generators.

    Handles time-grid construction, optional non-stationary Gaussian envelope
    modulation, and batched noise realisation synthesis.

    Attributes:
        number_of_noise_realisations: Number of stochastic trajectories (shots) K
            generated per noise profile.
        number_of_time_steps: Number of discrete timesteps M in the sequence.
        total_time: Total sequence duration T.
        total_num_examples: Number of distinct noise profiles N in the batch.
        non_stationary_variant: Whether to modulate the stationary noise with a
            Gaussian time-domain envelope.
        non_stationary_signal_centre_point: Relative peak position c in [0, 1] of the
            non-stationary Gaussian envelope (scalar float or tensor of shape (N, 1)).
        precomputed_noise: Pre-generated noise tensor of shape (N, M, K), populated
            during initialisation if `precompute_noise` is True.
        noise_generator_func: Underlying synthesis function called to sample trajectories.
        noise_generator_func_kwargs: Keyword arguments passed to `noise_generator_func`.
        device: PyTorch device used for tensor allocation.
        precompute_noise: If True, immediately synthesises `precomputed_noise` on init.
    """

    number_of_noise_realisations: int = 4096
    number_of_time_steps: int = 1024
    total_time: float = 1.0
    total_num_examples: int = 50
    non_stationary_variant: bool = False
    non_stationary_signal_centre_point: Union[float, torch.Tensor] = 0.5
    precomputed_noise: Optional[torch.Tensor] = None
    noise_generator_func: Optional[Callable[..., torch.Tensor]] = None
    noise_generator_func_kwargs: Optional[Dict[str, Any]] = None
    device: Optional[torch.device] = None
    precompute_noise: bool = True

    def __post_init__(self) -> None:
        """Initialises the time-domain modulation envelope if non-stationary."""
        if self.non_stationary_variant:
            time_step = self.total_time / self.number_of_time_steps
            time_range = torch.linspace(
                0,
                self.total_time - time_step,
                self.number_of_time_steps,
                device=self.device,
            )

            self.time_domain_signal = self.generate_signal_for_non_stationary_noise(
                time_range=time_range,
                total_time=self.total_time,
            )

    def generate_signal_for_non_stationary_noise(
        self,
        time_range: torch.Tensor,
        total_time: float,
    ) -> torch.Tensor:
        """Computes the Gaussian time envelope for non-stationary noise profiles.

        Args:
            time_range: 1D tensor of discrete time points of shape (M,).
            total_time: Total duration T of the pulse sequence.

        Returns:
            Gaussian envelope tensor of shape (M,) or (N, M).
        """
        return generate_time_domain_signal_for_noise(
            time_range=time_range,
            total_time=total_time,
            peak_position=self.non_stationary_signal_centre_point,
        )

    def generate_noise_instance(self, total_num_examples: int) -> torch.Tensor:
        """Synthesises a batch of single-axis noise realisations.

        Args:
            total_num_examples: Number of noise profiles N to generate.

        Returns:
            Generated noise tensor of shape
            (total_num_examples, number_of_time_steps, number_of_noise_realisations).
        """
        with torch.no_grad():
            noise = self.noise_generator_func(
                **self.noise_generator_func_kwargs,
                total_num_examples=total_num_examples,
            )

            if self.non_stationary_variant:
                if noise.dim() == 3 and self.time_domain_signal.dim() == 2:
                    return noise.mul_(self.time_domain_signal.unsqueeze(-1))

                return noise.mul_(self.time_domain_signal.unsqueeze(0).unsqueeze(-1))

            return noise


@dataclass
class OneOnFNoiseWithBumpNoiseGenerator(BaseNoiseGenerator):
    """Generator for 1/f^alpha noise with an optional Gaussian resonance bump.

    When `mu = 0.0`, generates standard 1/f^alpha noise. When `mu > 0.0`, superimposes
    a Gaussian frequency bump centred at frequency bin `mu` (see Section 3.1 and Table 1).

    Attributes:
        alpha: 1/f spectral exponent alpha (scalar float or tensor of shape (N, 1)).
        mu: Centre frequency bin mu of the Gaussian bump (scalar float or tensor
            of shape (N, 1)). Set to 0.0 for pure 1/f noise.
        sigma: Standard deviation (width) of the Gaussian frequency bump.
        height: Peak height of the Gaussian frequency bump.
        noise_floor: Constant white-noise floor added to the power spectral density.
    """

    alpha: Union[float, torch.Tensor] = 1.0
    mu: Union[float, torch.Tensor] = 0.0
    sigma: float = 4.0
    height: float = 0.1
    noise_floor: float = 1 / 16

    def __post_init__(self) -> None:
        """Constructs the target PSD and precomputes the time-domain noise batch."""
        super().__post_init__()

        frequencies = torch.fft.rfftfreq(
            n=self.number_of_time_steps,
            d=self.total_time / self.number_of_time_steps,
        ).to(self.device)

        spectral_density = generate_spectral_density_of_one_on_f_noise_with_bump(
            frequencies=frequencies,
            alpha=self.alpha,
            mu=self.mu,
            sigma=self.sigma,
            height=self.height,
            noise_floor=self.noise_floor,
        )

        self.sqrt_scaled_spectral_density = generate_sqrt_scaled_spectral_density(
            total_time=self.total_time,
            spectral_density=spectral_density,
            number_of_time_steps=self.number_of_time_steps,
        )

        self.noise_generator_func_kwargs = {
            "sqrt_scaled_spectral_density": self.sqrt_scaled_spectral_density,
            "number_of_noise_realisations": self.number_of_noise_realisations,
            "number_of_time_steps": self.number_of_time_steps,
        }

        self.noise_generator_func = generate_noise_time_series_with_one_on_f_noise

        if self.precompute_noise:
            self.precomputed_noise = self.generate_noise_instance(
                total_num_examples=self.total_num_examples
            )


@dataclass
class ColouredGaussianNoiseGenerator(BaseNoiseGenerator):
    """Generator for moving-average filtered Gaussian coloured noise.

    Attributes:
        division_factors: Moving-average filter window division factor d (where window
            length is M // d). Can be an int or a 1D tensor of shape (N,).
    """

    division_factors: Union[int, torch.Tensor] = 4

    def __post_init__(self) -> None:
        """Configures the coloured noise generator and precomputes trajectories."""
        super().__post_init__()

        self.noise_generator_func_kwargs = {
            "number_of_time_steps": self.number_of_time_steps,
            "number_of_noise_realisations": self.number_of_noise_realisations,
            "division_factor": self.division_factors,
            "device": self.device,
        }

        self.noise_generator_func = generate_coloured_gaussian_noise

        if self.precompute_noise:
            self.precomputed_noise = self.generate_noise_instance(
                total_num_examples=self.total_num_examples
            )


@dataclass
class CombinedNoiseGenerator:
    """Combines x-axis and z-axis noise generators into a two-axis noise tensor.

    If only one axis generator is supplied, the other axis is coupled to the same
    physical source via its absolute value: beta_z(t_m) = |beta_x(t_m)| (matching
    Eq. 10 of the manuscript: H_noise(t_m) = beta_x(t_m) sigma_x + |beta_x(t_m)| sigma_z).

    Attributes:
        x_noise_generator: Noise generator for the transverse (sigma_x) axis.
        z_noise_generator: Noise generator for the longitudinal (sigma_z) axis.
    """

    x_noise_generator: Optional[
        Union[
            OneOnFNoiseWithBumpNoiseGenerator,
            ColouredGaussianNoiseGenerator,
        ]
    ] = None

    z_noise_generator: Optional[
        Union[
            OneOnFNoiseWithBumpNoiseGenerator,
            ColouredGaussianNoiseGenerator,
        ]
    ] = None

    def __post_init__(self) -> None:
        """Validates inputs and stacks the x and z noise tensors along the last axis."""
        if not self.x_noise_generator and not self.z_noise_generator:
            raise ValueError(
                "x_noise_generator and z_noise_generator cannot be None at the same time."
            )

        precompute_noise = (
            self.x_noise_generator.precompute_noise
            if self.x_noise_generator is not None
            else self.z_noise_generator.precompute_noise
        )

        if precompute_noise:
            if self.z_noise_generator is None:
                self.precomputed_noise_x_noise = (
                    self.x_noise_generator.precomputed_noise
                )
                self.precomputed_noise_z_noise = torch.abs(
                    self.precomputed_noise_x_noise
                )

            if self.x_noise_generator is None:
                self.precomputed_noise_z_noise = (
                    self.z_noise_generator.precomputed_noise
                )
                self.precomputed_noise_x_noise = torch.abs(
                    self.precomputed_noise_z_noise
                )

            self.precomputed_noise_combined_noise = torch.stack(
                (
                    self.precomputed_noise_x_noise,
                    self.precomputed_noise_z_noise,
                ),
                dim=-1,
            )

    def generate_new_noise_instance(self, total_num_examples: int) -> torch.Tensor:
        """Generates a fresh batch of combined x-axis and z-axis noise realisations.

        Args:
            total_num_examples: Number of distinct noise profiles N to generate.

        Returns:
            Combined two-axis noise tensor of shape
            (total_num_examples, number_of_time_steps, number_of_noise_realisations, 2).
        """
        if self.z_noise_generator is None:
            noise_x = self.x_noise_generator.generate_noise_instance(
                total_num_examples=total_num_examples
            )
            noise_z = torch.abs(noise_x)
            return torch.stack((noise_x, noise_z), dim=-1)

        if self.x_noise_generator is None:
            noise_z = self.z_noise_generator.generate_noise_instance(
                total_num_examples=total_num_examples
            )
            noise_x = torch.abs(noise_z)
            return torch.stack((noise_x, noise_z), dim=-1)

        noise_x = self.x_noise_generator.generate_noise_instance(
            total_num_examples=total_num_examples
        )
        noise_z = self.z_noise_generator.generate_noise_instance(
            total_num_examples=total_num_examples
        )

        return torch.stack((noise_x, noise_z), dim=-1)
