"""Vectorised Hamiltonian construction, Lie-Trotter evolution, and expectation extraction.

Implements the core mathematical operations of the quantum simulator described in
Sections 2 and 3.4 of the manuscript:
- Batched construction of time-dependent control and noise Hamiltonians (Eqs. 2-3, 10).
- Analytical SU(2) / U(2) Euler-Rodrigues matrix exponentiation exp(-i * H(t_m) * delta_t).
- Fused TorchScript quaternion binary-tree Lie-Trotter product reduction (Eq. 14).
- Simultaneous extraction of all 9 Pauli expectation values forming the Quantum
  Feature Space vector F (Eqs. 4-9).
"""

import math
from typing import Optional, Tuple

import torch

from .constants import (
    COMBINED_SIGMA_TENSOR,
    REDUCED_LIST_OF_PAULI_EIGENSTATES,
)

torch.set_printoptions(precision=4, sci_mode=False, linewidth=200, threshold=10000)


def decompose_pauli_operators(operators: torch.Tensor) -> torch.Tensor:
    """Decomposes 2x2 Hermitian operators into real Pauli coefficients (c_0, c_x, c_y, c_z).

    For any 2x2 Hermitian matrix O = c_0*I + c_x*sigma_x + c_y*sigma_y + c_z*sigma_z,
    extracts the real 4-vector (c_0, c_x, c_y, c_z).

    Args:
        operators: Complex tensor of shape (..., 2, 2).

    Returns:
        Real float32 tensor of shape (..., 4) containing (c_0, c_x, c_y, c_z).
    """
    if operators.ndim == 2:
        operators = operators.unsqueeze(0)
    h00_r = operators[..., 0, 0].real
    h11_r = operators[..., 1, 1].real
    c_0 = 0.5 * (h00_r + h11_r)
    c_z = 0.5 * (h00_r - h11_r)
    c_x = operators[..., 0, 1].real
    c_y = -operators[..., 0, 1].imag
    return torch.stack((c_0, c_x, c_y, c_z), dim=-1)


@torch.jit.script
def _fused_xz_to_half_tree_quaternions(
    n_x: torch.Tensor,
    n_z: torch.Tensor,
    c_x: torch.Tensor,
    c_z: torch.Tensor,
    delta_T: float,
    noise_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuses Euler-Rodrigues exponentiation and the first tree step (M -> M//2) for XZ Hamiltonians.

    Promotes float16 noise inputs to float32 in registers, applies `noise_scale`, and
    multiplies adjacent even/odd timestep propagators U(t_{2m+1}) * U(t_{2m}) directly
    in registers, avoiding allocating full (B, M, K) quaternion buffers in global GPU memory.
    """
    bx_e = n_x[:, 0::2].to(torch.float32) * noise_scale + c_x[:, 0::2]
    bz_e = n_z[:, 0::2].to(torch.float32) * noise_scale + c_z[:, 0::2]
    b_mag_e = torch.sqrt(bx_e * bx_e + bz_e * bz_e)
    theta_e = b_mag_e * delta_T
    safe_e = torch.where(b_mag_e == 0.0, 1.0, b_mag_e)
    e0 = torch.cos(theta_e)
    se = -torch.sin(theta_e) / safe_e
    ex = se * bx_e
    ez = se * bz_e

    bx_o = n_x[:, 1::2].to(torch.float32) * noise_scale + c_x[:, 1::2]
    bz_o = n_z[:, 1::2].to(torch.float32) * noise_scale + c_z[:, 1::2]
    b_mag_o = torch.sqrt(bx_o * bx_o + bz_o * bz_o)
    theta_o = b_mag_o * delta_T
    safe_o = torch.where(b_mag_o == 0.0, 1.0, b_mag_o)
    o0 = torch.cos(theta_o)
    so = -torch.sin(theta_o) / safe_o
    ox = so * bx_o
    oz = so * bz_o

    q0 = o0 * e0 - ox * ex - oz * ez
    qx = o0 * ex + ox * e0
    qy = ox * ez - oz * ex
    qz = o0 * ez + oz * e0
    return q0, qx, qy, qz


@torch.jit.script
def _fused_pauli_to_half_tree_quaternions(
    n_x: torch.Tensor,
    n_y: torch.Tensor,
    n_z: torch.Tensor,
    c_x: torch.Tensor,
    c_y: torch.Tensor,
    c_z: torch.Tensor,
    delta_T: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuses Euler-Rodrigues exponentiation and the first tree step (M -> M//2) for general XYZ Hamiltonians."""
    bx_e = n_x[:, 0::2].to(torch.float32) + c_x[:, 0::2]
    by_e = n_y[:, 0::2].to(torch.float32) + c_y[:, 0::2]
    bz_e = n_z[:, 0::2].to(torch.float32) + c_z[:, 0::2]
    b_mag_e = torch.sqrt(bx_e * bx_e + by_e * by_e + bz_e * bz_e)
    theta_e = b_mag_e * delta_T
    safe_e = torch.where(b_mag_e == 0.0, 1.0, b_mag_e)
    e0 = torch.cos(theta_e)
    se = -torch.sin(theta_e) / safe_e
    ex = se * bx_e
    ey = se * by_e
    ez = se * bz_e

    bx_o = n_x[:, 1::2].to(torch.float32) + c_x[:, 1::2]
    by_o = n_y[:, 1::2].to(torch.float32) + c_y[:, 1::2]
    bz_o = n_z[:, 1::2].to(torch.float32) + c_z[:, 1::2]
    b_mag_o = torch.sqrt(bx_o * bx_o + by_o * by_o + bz_o * bz_o)
    theta_o = b_mag_o * delta_T
    safe_o = torch.where(b_mag_o == 0.0, 1.0, b_mag_o)
    o0 = torch.cos(theta_o)
    so = -torch.sin(theta_o) / safe_o
    ox = so * bx_o
    oy = so * by_o
    oz = so * bz_o

    q0 = o0 * e0 - ox * ex - oy * ey - oz * ez
    qx = o0 * ex + ox * e0 - (oy * ez - oz * ey)
    qy = o0 * ey + oy * e0 - (oz * ex - ox * ez)
    qz = o0 * ez + oz * e0 - (ox * ey - oy * ex)
    return q0, qx, qy, qz


@torch.jit.script
def _fused_pauli_to_step_quaternions(
    b_x: torch.Tensor,
    b_y: torch.Tensor,
    b_z: torch.Tensor,
    delta_T: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes single-timestep SU(2) quaternion components (q0, qx, qy, qz) from Pauli coefficients."""
    b_mag = torch.sqrt(b_x * b_x + b_y * b_y + b_z * b_z)
    theta = b_mag * delta_T
    safe_b_mag = torch.where(b_mag == 0.0, 1.0, b_mag)

    q0 = torch.cos(theta)
    s = -torch.sin(theta) / safe_b_mag
    qx = s * b_x
    qy = s * b_y
    qz = s * b_z
    return q0, qx, qy, qz


@torch.jit.script
def _fused_quaternion_tree_step(
    q0: torch.Tensor, qx: torch.Tensor, qy: torch.Tensor, qz: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Performs one pairwise time-ordered SU(2) quaternion reduction step (M -> M//2)."""
    e0, o0 = q0[:, 0::2], q0[:, 1::2]
    ex, ox = qx[:, 0::2], qx[:, 1::2]
    ey, oy = qy[:, 0::2], qy[:, 1::2]
    ez, oz = qz[:, 0::2], qz[:, 1::2]

    n0 = o0 * e0 - ox * ex - oy * ey - oz * ez
    nx = o0 * ex + ox * e0 - (oy * ez - oz * ey)
    ny = o0 * ey + oy * e0 - (oz * ex - ox * ez)
    nz = o0 * ez + oz * e0 - (ox * ey - oy * ex)
    return n0, nx, ny, nz


@torch.jit.script
def _quaternions_to_unitary(
    q0: torch.Tensor,
    qx: torch.Tensor,
    qy: torch.Tensor,
    qz: torch.Tensor,
    total_b0: torch.Tensor,
    delta_T: float,
) -> torch.Tensor:
    """Reconstructs the 2x2 complex unitary U(T) from reduced quaternion components."""
    q0 = q0.squeeze(1)
    qx = qx.squeeze(1)
    qy = qy.squeeze(1)
    qz = qz.squeeze(1)

    u00 = torch.complex(q0, qz)
    u11 = torch.complex(q0, -qz)
    u01 = torch.complex(qy, qx)
    u10 = torch.complex(-qy, qx)

    if total_b0.numel() > 1:
        phase = torch.polar(torch.ones_like(total_b0), -total_b0 * delta_T)
        u00 = u00 * phase
        u11 = u11 * phase
        u01 = u01 * phase
        u10 = u10 * phase

    return torch.stack(
        (
            torch.stack((u00, u01), dim=-1),
            torch.stack((u10, u11), dim=-1),
        ),
        dim=-2,
    )


def _pad_quaternions_to_pow2(
    q0: torch.Tensor, qx: torch.Tensor, qy: torch.Tensor, qz: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pads the timestep dimension (dim=1) of quaternion tensors to the next power of two."""
    num_steps = q0.shape[1]
    next_pow2 = 2 ** math.ceil(math.log2(max(num_steps, 1)))
    pad_len = next_pow2 - num_steps
    if pad_len > 0:
        pad_shape = list(q0.shape)
        pad_shape[1] = pad_len
        ones = torch.ones(pad_shape, dtype=q0.dtype, device=q0.device)
        zeros = torch.zeros(pad_shape, dtype=q0.dtype, device=q0.device)
        q0 = torch.cat([q0, ones], dim=1)
        qx = torch.cat([qx, zeros], dim=1)
        qy = torch.cat([qy, zeros], dim=1)
        qz = torch.cat([qz, zeros], dim=1)
    return q0, qx, qy, qz


def compute_total_unitary_2x2(
    hamiltonians: torch.Tensor,
    delta_T: float,
) -> torch.Tensor:
    """Computes the total evolution unitary U(T) from 2x2 Hermitian Hamiltonians via quaternion reduction.

    Decomposes H(t_m) = b_0*I + b_x*X + b_y*Y + b_z*Z and integrates the time-ordered
    product in real SU(2) quaternion space before reconstructing the 2x2 unitary at t = T.

    Args:
        hamiltonians: Hermitian Hamiltonian tensor of shape (batch_size, num_timesteps, ..., 2, 2).
        delta_T: Duration delta_t of a single discrete timestep.

    Returns:
        Total evolution unitary tensor U(T) of shape (batch_size, ..., 2, 2).
    """
    h00_r = hamiltonians[..., 0, 0].real
    h11_r = hamiltonians[..., 1, 1].real
    b_0 = 0.5 * (h00_r + h11_r)
    b_z = 0.5 * (h00_r - h11_r)
    b_x = hamiltonians[..., 0, 1].real
    b_y = -hamiltonians[..., 0, 1].imag

    total_b0 = b_0.sum(dim=1)
    q0, qx, qy, qz = _fused_pauli_to_step_quaternions(b_x, b_y, b_z, delta_T)
    q0, qx, qy, qz = _pad_quaternions_to_pow2(q0, qx, qy, qz)

    while q0.shape[1] > 1:
        q0, qx, qy, qz = _fused_quaternion_tree_step(q0, qx, qy, qz)

    return _quaternions_to_unitary(q0, qx, qy, qz, total_b0, delta_T)


def compute_unitary_from_pauli_channels(
    control_pulse_time_series: torch.Tensor,
    max_amp: float,
    delta_t: float,
    control_dynamic_operators: torch.Tensor,
    noise_dynamic_operators: torch.Tensor,
    control_static_operators: Optional[torch.Tensor] = None,
    noise: Optional[torch.Tensor] = None,
    noise_scale: float = 1.0,
) -> torch.Tensor:
    """Computes the total 2x2 evolution unitary U(T) directly from control and noise time series.

    Bypasses allocating intermediate (B, M, K, 2, 2) complex64 Hamiltonian matrices by
    decomposing the control and noise operators into real Pauli coefficients and fusing
    the Euler-Rodrigues step with the first binary-tree reduction step.

    Args:
        control_pulse_time_series: Control pulse tensor of shape (M, K, C_ctrl) or (B, M, C_ctrl).
        max_amp: Global amplitude multiplier applied to `control_pulse_time_series`.
        delta_t: Discrete simulation timestep duration Delta_t.
        control_dynamic_operators: Control channel operators of shape (..., 2, 2).
        noise_dynamic_operators: Noise channel operators of shape (C_noise, 2, 2).
        control_static_operators: Optional static drift operators of shape (..., 2, 2).
        noise: Optional stochastic noise tensor of shape (B, M, K, C_noise).
        noise_scale: Global amplitude multiplier applied to `noise` in float32 registers.

    Returns:
        Total evolution unitary tensor U(T) of shape (B, K, 2, 2).
    """
    ctrl_coeffs = decompose_pauli_operators(control_dynamic_operators)
    ctrl_pauli = torch.matmul(
        control_pulse_time_series.to(ctrl_coeffs.dtype) * max_amp, ctrl_coeffs
    )
    if ctrl_pauli.ndim == 3:
        ctrl_pauli = ctrl_pauli.unsqueeze(0)

    if control_static_operators is not None:
        static_coeffs = decompose_pauli_operators(control_static_operators).sum(dim=0)
        ctrl_pauli = ctrl_pauli + static_coeffs

    c_0 = ctrl_pauli[..., 0]
    c_x = ctrl_pauli[..., 1]
    c_y = ctrl_pauli[..., 2]
    c_z = ctrl_pauli[..., 3]

    if noise is None:
        total_b0 = (
            c_0.sum(dim=1)
            if bool(torch.any(c_0 != 0))
            else torch.zeros(1, device=c_x.device, dtype=torch.float32)
        )
        q0, qx, qy, qz = _fused_pauli_to_step_quaternions(c_x, c_y, c_z, delta_t)
        q0, qx, qy, qz = _pad_quaternions_to_pow2(q0, qx, qy, qz)
        while q0.shape[1] > 1:
            q0, qx, qy, qz = _fused_quaternion_tree_step(q0, qx, qy, qz)
        return _quaternions_to_unitary(q0, qx, qy, qz, total_b0, delta_t)

    num_steps = noise.shape[1]
    is_pow2_ge2 = num_steps >= 2 and (num_steps & (num_steps - 1) == 0)
    noise_coeffs = decompose_pauli_operators(noise_dynamic_operators)

    # Fast path for standard 2-axis [SIGMA_X, SIGMA_Z] noise and [SIGMA_X] / [SIGMA_Z] control
    is_standard_xz = (
        noise.shape[-1] == 2
        and bool(torch.all(noise_coeffs[:, 0] == 0))
        and bool(torch.all(noise_coeffs[:, 2] == 0))
        and float(noise_coeffs[0, 1]) == 1.0
        and float(noise_coeffs[0, 3]) == 0.0
        and float(noise_coeffs[1, 1]) == 0.0
        and float(noise_coeffs[1, 3]) == 1.0
        and not bool(torch.any(c_y != 0))
    )

    if is_standard_xz and is_pow2_ge2:
        n_x = noise[..., 0]
        n_z = noise[..., 1]
        total_b0 = (
            c_0.sum(dim=1)
            if bool(torch.any(c_0 != 0))
            else torch.zeros(1, device=noise.device, dtype=torch.float32)
        )
        q0, qx, qy, qz = _fused_xz_to_half_tree_quaternions(
            n_x, n_z, c_x, c_z, delta_t, noise_scale
        )
    else:
        pauli_n = torch.matmul(noise.to(noise_coeffs.dtype) * noise_scale, noise_coeffs)
        n_0 = pauli_n[..., 0]
        n_x = pauli_n[..., 1]
        n_y = pauli_n[..., 2]
        n_z = pauli_n[..., 3]
        b_0 = n_0 + c_0
        total_b0 = (
            b_0.sum(dim=1)
            if bool(torch.any(b_0 != 0))
            else torch.zeros(1, device=noise.device, dtype=torch.float32)
        )
        if is_pow2_ge2:
            q0, qx, qy, qz = _fused_pauli_to_half_tree_quaternions(
                n_x, n_y, n_z, c_x, c_y, c_z, delta_t
            )
        else:
            q0, qx, qy, qz = _fused_pauli_to_step_quaternions(
                n_x + c_x, n_y + c_y, n_z + c_z, delta_t
            )
            q0, qx, qy, qz = _pad_quaternions_to_pow2(q0, qx, qy, qz)

    while q0.shape[1] > 1:
        q0, qx, qy, qz = _fused_quaternion_tree_step(q0, qx, qy, qz)

    return _quaternions_to_unitary(q0, qx, qy, qz, total_b0, delta_t)


def construct_hamiltonian_for_each_timestep_noise_realisation_batchwise(
    time_evolving_elements: torch.Tensor,
    operators_for_time_evolving_elements: torch.Tensor,
    operators_for_static_elements: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Constructs a batch of time-dependent Hamiltonians across timesteps and realisations.

    Contracts the time-varying scalar coefficients (control pulse amplitudes f_j(t_m)
    or noise realisations beta_j(t_m)) with their corresponding Pauli operators via
    Einstein summation, and optionally adds static drift Hamiltonian terms.

    Args:
        time_evolving_elements: Tensor of time-varying control or noise coefficients
            of shape (batch_size, num_timesteps, ..., num_dynamic_operators), where
            the optional ellipsis dimension corresponds to `num_realisations` (shots).
        operators_for_time_evolving_elements: Tensor of dynamic operators associated
            with each channel, of shape
            (batch_size, num_dynamic_operators, system_dimension, system_dimension).
        operators_for_static_elements: Optional tensor of static drift operators of
            shape (system_dimension, system_dimension) or
            (batch_size, num_static_operators, system_dimension, system_dimension).

    Returns:
        Constructed Hamiltonian tensor of shape
        (batch_size, num_timesteps, ..., system_dimension, system_dimension).
    """
    time_evolving_elements = time_evolving_elements.to(
        operators_for_time_evolving_elements.dtype
    )

    dynamic_part = torch.einsum(
        "b...o, b o i j -> b...i j",
        time_evolving_elements,
        operators_for_time_evolving_elements,
    )

    if operators_for_static_elements is None:
        return dynamic_part

    if operators_for_static_elements.ndim == 2:
        return dynamic_part.add_(operators_for_static_elements)

    static_part = torch.sum(operators_for_static_elements, dim=1)

    expand_amount = time_evolving_elements.dim() - 2
    view_shape = (static_part.shape[0],) + (1,) * expand_amount + static_part.shape[1:]

    return dynamic_part.add_(static_part.view(view_shape))


@torch.jit.script
def _exponentiate_2x2_hamiltonians(
    hamiltonians: torch.Tensor, delta_T: float
) -> torch.Tensor:
    """TorchScript-fused 2x2 Hermitian matrix exponentiation exp(-i * H * delta_T)."""
    h00_r = hamiltonians[..., 0, 0].real
    h11_r = hamiltonians[..., 1, 1].real
    b_0 = 0.5 * (h00_r + h11_r)
    b_z = 0.5 * (h00_r - h11_r)
    b_x = hamiltonians[..., 0, 1].real
    b_y = -hamiltonians[..., 0, 1].imag

    b_mag = torch.sqrt(b_x * b_x + b_y * b_y + b_z * b_z)
    theta = b_mag * delta_T
    safe_b_mag = torch.where(b_mag == 0.0, 1.0, b_mag)

    cos_theta = torch.cos(theta)
    s = -torch.sin(theta) / safe_b_mag

    phase = torch.polar(torch.ones_like(b_0), -b_0 * delta_T)
    u00 = torch.complex(cos_theta, s * b_z) * phase
    u11 = torch.complex(cos_theta, -s * b_z) * phase
    u01 = torch.complex(s * b_y, s * b_x) * phase
    u10 = torch.complex(-s * b_y, s * b_x) * phase

    hamiltonians[..., 0, 0] = u00
    hamiltonians[..., 0, 1] = u01
    hamiltonians[..., 1, 0] = u10
    hamiltonians[..., 1, 1] = u11
    return hamiltonians


def return_exponentiated_scaled_hamiltonians(
    hamiltonians: torch.Tensor,
    delta_T: float,
) -> torch.Tensor:
    """Computes the single-timestep unitary propagator exp(-i * H(t_m) * delta_T).

    For 2x2 single-qubit Hermitian Hamiltonians H = b_0*I + b_x*X + b_y*Y + b_z*Z,
    evaluates the closed-form Euler-Rodrigues formula:
        exp(-i * H * delta_T) = exp(-i * b_0 * delta_T) * (cos(theta)*I - i * sin(theta)*(H_traceless / |b|)),
    where |b| = sqrt(b_x^2 + b_y^2 + b_z^2) and theta = |b| * delta_T.
    For higher-dimensional systems, falls back to `torch.matrix_exp`.

    Note:
        For 2x2 Hamiltonians, this function mutates `hamiltonians` in-place to
        minimise peak GPU memory allocation across large realisation ensembles.

    Args:
        hamiltonians: Tensor of Hermitian Hamiltonian matrices of shape
            (..., system_dimension, system_dimension).
        delta_T: Duration delta_t of a single discrete timestep.

    Returns:
        Tensor of unitary propagators exp(-i * H * delta_T) with the same shape
        as `hamiltonians`.
    """
    if hamiltonians.shape[-1] == 2:
        return _exponentiate_2x2_hamiltonians(hamiltonians, delta_T)
    scaled_hamiltonian = hamiltonians * (-1j * delta_T)
    return torch.matrix_exp(scaled_hamiltonian)


@torch.jit.script
def _reduce_2x2_unitary_tree(product_sequence: torch.Tensor) -> torch.Tensor:
    """TorchScript binary-tree 2x2 matrix reduction avoiding cuBLAS 32x32 tile overhead."""
    u00 = product_sequence[..., 0, 0]
    u01 = product_sequence[..., 0, 1]
    u10 = product_sequence[..., 1, 0]
    u11 = product_sequence[..., 1, 1]

    while u00.shape[1] > 1:
        e00, o00 = u00[:, 0::2], u00[:, 1::2]
        e01, o01 = u01[:, 0::2], u01[:, 1::2]
        e10, o10 = u10[:, 0::2], u10[:, 1::2]
        e11, o11 = u11[:, 0::2], u11[:, 1::2]

        u00 = o00 * e00 + o01 * e10
        u01 = o00 * e01 + o01 * e11
        u10 = o10 * e00 + o11 * e10
        u11 = o10 * e01 + o11 * e11

    u00 = u00.squeeze(1)
    u01 = u01.squeeze(1)
    u10 = u10.squeeze(1)
    u11 = u11.squeeze(1)

    return torch.stack(
        (
            torch.stack((u00, u01), dim=-1),
            torch.stack((u10, u11), dim=-1),
        ),
        dim=-2,
    )


def compute_unitary_at_timestep(
    exponential_hamiltonians: torch.Tensor,
) -> torch.Tensor:
    """Computes the total evolution operator U(T) via binary-tree Lie-Trotter reduction.

    Evaluates the time-ordered product (Eq. 14 of the manuscript):
        U(T) = U(t_{M-1}) * U(t_{M-2}) * ... * U(t_0)
    in O(log_2 M) parallel pairwise matrix multiplications by padding the timestep
    dimension to the next power of two with identity matrices.

    Args:
        exponential_hamiltonians: Tensor of single-timestep unitary propagators
            U(t_m) = exp(-i * H(t_m) * delta_t) of shape
            (batch_size, num_timesteps, ..., system_dimension, system_dimension).

    Returns:
        Total evolution unitary tensor U(T) of shape
        (batch_size, ..., system_dimension, system_dimension), with the timestep
        dimension reduced out.
    """
    product_sequence = exponential_hamiltonians
    num_time_steps = product_sequence.shape[1]

    next_pow2 = 2 ** math.ceil(math.log2(num_time_steps))
    pad_len = next_pow2 - num_time_steps

    if pad_len > 0:
        pad_shape = list(product_sequence.shape)
        pad_shape[1] = pad_len

        identities = torch.eye(
            pad_shape[-1], dtype=product_sequence.dtype, device=product_sequence.device
        ).expand(pad_shape)

        product_sequence = torch.cat([product_sequence, identities], dim=1)

    if product_sequence.shape[-1] == 2:
        return _reduce_2x2_unitary_tree(product_sequence)

    while product_sequence.shape[1] > 1:
        even_matrices = product_sequence[:, 0::2]
        odd_matrices = product_sequence[:, 1::2]

        # Time-ordered product: U_{t+1} @ U_t
        product_sequence = torch.matmul(odd_matrices, even_matrices)

    return product_sequence.squeeze(1)


def compute_expectations_from_total_unitary(
    total_unitary: torch.Tensor,
) -> torch.Tensor:
    """Computes the 9 ensemble-averaged Pauli expectation values forming the QFS.

    Evaluates E{sigma_k}_{rho_{j+}} = <Tr[U(T) * rho_{j+} * U(T)^dagger * sigma_k]>
    across all combinations of initial positive Pauli eigenstates j in {x, y, z} and
    Pauli observables k in {x, y, z}, averaging over all K stochastic realisations
    (see Section 2, Eqs. 4-9).

    By linearity of the trace, the evolved density matrices U_r * rho_{j+} * U_r^dagger
    are averaged over the K realisations first before taking the trace inner product
    with each observable sigma_k.

    Args:
        total_unitary: Total evolution operator tensor U(T) of shape
            (batch_size, num_realisations, 2, 2).

    Returns:
        Real-valued expectation tensor of shape (batch_size, 3, 3), where index
        (b, k, j) corresponds to E{sigma_k}_{rho_{j+}} for observable k in {X, Y, Z}
        and initial state j in {x_+, y_+, z_+}. Flattening the last two dimensions
        to (batch_size, 9) yields the Quantum Feature Space vector F.
    """
    # Shape: (1, 3, 1, 2, 2)
    rho_init = REDUCED_LIST_OF_PAULI_EIGENSTATES.squeeze(1)

    # Shape: (B, 1, K, 2, 2)
    u_expanded = total_unitary.unsqueeze(1)

    # Evolve initial states and average over K realisations -> Shape: (B, 3, 2, 2)
    rho_mean = (u_expanded @ rho_init @ u_expanded.conj().transpose(-2, -1)).mean(dim=2)

    # Trace against Pauli observables [sigma_x, sigma_y, sigma_z] -> Shape: (B, 3, 3)
    sigmas = COMBINED_SIGMA_TENSOR.view(3, 2, 2)
    expectation_values = torch.einsum("bjmn,knm->bkj", rho_mean, sigmas)

    return expectation_values.real.contiguous()
