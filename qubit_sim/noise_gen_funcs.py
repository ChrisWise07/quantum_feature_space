"""Signal processing and stochastic synthesis functions for qubit noise generation.

Implements the physical noise models and energy normalisation protocols described in
Sections 3.1 and 3.2 of the manuscript, including:
- Gaussian time-domain envelopes for non-stationary noise bursts.
- Power spectral density (PSD) construction and Timmer-Koenig synthesis for 1/f
  and 1/f-with-bump noise processes.
- Moving-average filtered Gaussian coloured noise.
- Per-profile ensemble signal energy normalisation to calibrate T_2* = T.
"""

from typing import Optional, Union

import torch


def generate_time_domain_signal_for_noise(
    time_range: torch.Tensor,
    total_time: Union[float, int],
    peak_position: Union[float, torch.Tensor] = 0.5,
) -> torch.Tensor:
    """Generates a Gaussian time-domain envelope for non-stationary noise processes.

    Modulates stationary noise time series via g(t_m) = exp(-(t_m - c * T)^2 / (2 * sigma_t^2)),
    where sigma_t = T / 6 and c is the relative peak position in [0, 1] (see Section 3.1).

    Args:
        time_range: 1D tensor of discrete time points t_m of shape (number_of_time_steps,).
        total_time: Total duration T of the pulse sequence.
        peak_position: Relative peak centre point c in [0, 1], either a scalar float
            or a batch tensor of shape (total_num_examples, 1).

    Returns:
        Time-domain Gaussian envelope tensor of shape (number_of_time_steps,) if
        `peak_position` is a scalar, or (total_num_examples, number_of_time_steps)
        if `peak_position` is a 2D batch tensor.
    """
    sigma = total_time / 6.0
    return torch.exp(-0.5 * ((time_range - peak_position * total_time) / sigma) ** 2)


def generate_spectral_density_of_one_on_f_noise_with_bump(
    frequencies: torch.Tensor,
    alpha: Union[float, torch.Tensor] = 1.0,
    mu: Union[float, torch.Tensor] = 30.0,
    sigma: float = 5.0,
    height: float = 0.5,
    noise_floor: float = 1 / 16,
) -> torch.Tensor:
    """Computes the power spectral density (PSD) for 1/f noise with an optional Gaussian bump.

    Evaluates S(f) = 1 / f^alpha + height * exp(-(f - mu)^2 / (2 * sigma^2)) + noise_floor
    across positive frequencies, setting the singular 1/f DC component (f = 0) to zero
    prior to adding the bump and white-noise floor. Setting `mu = 0.0` (or `height = 0.0`)
    yields a pure 1/f spectrum without a high-frequency resonance bump.

    Args:
        frequencies: 1D tensor of non-negative real FFT frequencies of shape (num_freq_bins,).
        alpha: 1/f spectral exponent alpha, either a scalar float or a tensor of shape
            (total_num_examples, 1).
        mu: Centre frequency bin mu of the Gaussian resonance bump, either a scalar float
            or a tensor of shape (total_num_examples, 1).
        sigma: Standard deviation (width) of the Gaussian frequency bump.
        height: Peak amplitude of the Gaussian frequency bump.
        noise_floor: Constant baseline white-noise floor added across all frequency bins.

    Returns:
        Power spectral density tensor of shape (num_freq_bins,) for scalar inputs,
        or (total_num_examples, num_freq_bins) for batched tensor inputs.
    """
    if isinstance(alpha, torch.Tensor):
        alpha = alpha.to(frequencies.dtype)
    if isinstance(mu, torch.Tensor):
        mu = mu.to(frequencies.dtype)

    # 1. Calculate 1/f^alpha decay for all positive frequencies except DC (0 Hz)
    decay = 1 / (frequencies[1:] ** alpha)

    # 2. Pad a zero at the DC bin (handles both 1D [F] and 2D [N, F] tensors)
    one_on_f = torch.nn.functional.pad(decay, (1, 0))

    # 3. Evaluate Gaussian bump (broadcasting handles batch dimension automatically)
    gaussian_bump = height * torch.exp(-((frequencies - mu) ** 2) / (2 * sigma**2))

    return one_on_f + gaussian_bump + noise_floor


def generate_sqrt_scaled_spectral_density(
    total_time: Union[float, int],
    spectral_density: torch.Tensor,
    number_of_time_steps: int,
) -> torch.Tensor:
    """Converts a power spectral density (PSD) into discrete Fourier amplitude magnitudes.

    Applies the scaling sqrt(S(f) * M^2 / T) required by PyTorch's unnormalised inverse
    real fast Fourier transform (`torch.fft.irfft`).

    Args:
        total_time: Total sequence duration T.
        spectral_density: Power spectral density tensor of shape (..., num_freq_bins).
        number_of_time_steps: Total number of discrete timesteps M.

    Returns:
        Fourier magnitude scaling tensor with the same shape as `spectral_density`.
    """
    return torch.sqrt(spectral_density * (number_of_time_steps**2) / total_time)


def generate_noise_time_series_with_one_on_f_noise(
    sqrt_scaled_spectral_density: torch.Tensor,
    number_of_time_steps: int,
    number_of_noise_realisations: int,
    total_num_examples: int,
) -> torch.Tensor:
    """Synthesises time-domain 1/f noise realisations via the Timmer-Koenig algorithm.

    Multiplies the target Fourier amplitude spectrum by complex Gaussian white noise
    (producing random phases and Rayleigh-distributed magnitudes) and transforms back
    to the time domain via inverse real FFT (see Section 3.1).

    Args:
        sqrt_scaled_spectral_density: Scaled Fourier amplitude spectrum of shape
            (num_freq_bins,) or (total_num_examples, num_freq_bins).
        number_of_time_steps: Number of discrete timesteps M per realisation.
        number_of_noise_realisations: Number of stochastic realisations (shots) K
            generated per noise profile.
        total_num_examples: Number of distinct noise profiles N in the batch.

    Returns:
        Contiguous time-domain noise tensor of shape
        (total_num_examples, number_of_time_steps, number_of_noise_realisations).
    """
    device = sqrt_scaled_spectral_density.device
    num_freq_bins = number_of_time_steps // 2 + 1

    # Expand spectral density to broadcast across (N, K, num_freq_bins)
    if sqrt_scaled_spectral_density.dim() == 2:
        sqrt_scaled_spectral_density_expanded = sqrt_scaled_spectral_density.unsqueeze(
            1
        )
    else:
        sqrt_scaled_spectral_density_expanded = sqrt_scaled_spectral_density[
            None, None, :
        ]

    # Timmer-Koenig method: independent normal real and imaginary components
    # with variance 1/2 each so total complex variance is 1.
    real_part = torch.randn(
        (total_num_examples, number_of_noise_realisations, num_freq_bins),
        device=device,
    )
    imag_part = torch.randn(
        (total_num_examples, number_of_noise_realisations, num_freq_bins),
        device=device,
    )
    real_part.div_(1.41421356)
    imag_part.div_(1.41421356)

    # DC (0 Hz) and Nyquist (for even M) bins must be purely real with unit variance
    real_part[..., 0] = torch.randn(
        (total_num_examples, number_of_noise_realisations), device=device
    )
    imag_part[..., 0].zero_()

    if number_of_time_steps % 2 == 0:
        real_part[..., -1] = torch.randn(
            (total_num_examples, number_of_noise_realisations), device=device
        )
        imag_part[..., -1].zero_()

    real_part.mul_(sqrt_scaled_spectral_density_expanded)
    imag_part.mul_(sqrt_scaled_spectral_density_expanded)

    spectral_density_randomised = torch.complex(real_part, imag_part)

    noise = torch.fft.irfft(spectral_density_randomised, n=number_of_time_steps, dim=-1)

    return noise.permute(0, 2, 1).contiguous()


def generate_coloured_gaussian_noise(
    total_num_examples: int,
    number_of_time_steps: int,
    number_of_noise_realisations: int,
    division_factor: Union[int, torch.Tensor] = 4,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Generates Gaussian coloured noise using a moving-average filter over white noise.

    Applies a sliding-window sum of length M // d (via cumulative sums) to standard
    normal white noise, where the division factor d controls the correlation time
    (see Section 3.1).

    Args:
        total_num_examples: Number of distinct noise profiles N in the batch.
        number_of_time_steps: Number of discrete timesteps M per realisation.
        number_of_noise_realisations: Number of stochastic realisations (shots) K
            generated per noise profile.
        division_factor: Moving-average window division factor d, either a single
            integer or a 1D integer tensor of shape (total_num_examples,).
        device: PyTorch device on which to allocate the noise tensors.

    Returns:
        Contiguous time-domain coloured Gaussian noise tensor of shape
        (total_num_examples, number_of_time_steps, number_of_noise_realisations).
    """
    if isinstance(division_factor, int):
        division_factor = torch.full(
            (total_num_examples,), division_factor, device=device
        )

    N = total_num_examples

    # Allocate white noise long enough for the maximum filter window (d_min = 2 -> M // 2)
    max_filter_len = number_of_time_steps // 2
    total_len = number_of_time_steps + max_filter_len

    random_numbers = torch.randn(
        (N, number_of_noise_realisations, total_len),
        device=device,
    )

    padded = torch.nn.functional.pad(random_numbers, (1, 0))
    cum_sum = torch.cumsum(padded, dim=-1)

    noise = torch.empty(
        (N, number_of_noise_realisations, number_of_time_steps), device=device
    )

    filter_lengths = torch.div(
        number_of_time_steps, division_factor, rounding_mode="floor"
    ).tolist()

    for i, flen in enumerate(filter_lengths):
        noise[i] = (
            cum_sum[i, :, flen : flen + number_of_time_steps]
            - cum_sum[i, :, :number_of_time_steps]
        )

    return noise.permute(0, 2, 1).contiguous()


def normalize_noise_ensemble_per_profile(
    noise_tensor: torch.Tensor, target_energy: float = 1.0
) -> torch.Tensor:
    """Normalises a batch of multi-axis noise ensembles to a target sequence energy.

    Scales each noise profile independently in-place so its ensemble-averaged signal
    energy matches `target_energy` (Section 3.2, Eqs. 11-12):
        beta_j(t_m) -> beta_j(t_m) * sqrt(E_target / E_signal),
    where E_signal is summed over all timesteps M and noise axes, and averaged
    over all realisations K.

    Args:
        noise_tensor: Batch of noise realisations of shape
            (num_profiles, num_time_steps, num_shots, num_axes).
        target_energy: Target expected sequence energy E_target for the noise class.

    Returns:
        Energy-normalised noise tensor of the same shape as `noise_tensor`.
    """
    # 1. Fused L2 norm over Time (dim=1) and Axes (dim=3) avoids temporary (N, M, K, 2) allocations
    shot_norms = torch.linalg.vector_norm(noise_tensor, dim=(1, 3))

    # 2. Average squared norm over Shots (dim=1) to get expected energy per profile: (N,)
    expected_energy_per_profile = torch.mean(shot_norms.square(), dim=1)

    # 3. Compute amplitude scaling factor per profile and apply in-place
    scale_factor = torch.sqrt(target_energy / (expected_energy_per_profile + 1e-8))

    return noise_tensor.mul_(scale_factor.view(-1, 1, 1, 1))
