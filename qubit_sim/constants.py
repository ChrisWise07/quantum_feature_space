"""Physical and operator constants for single-qubit Quantum Feature Space simulations.

Defines the default PyTorch execution device, standard 2x2 Pauli operators, and
pre-shaped tensors of initial states and observables used for batched expectation
value extraction (see Section 2 of the manuscript).
"""

import torch

torch.manual_seed(0)

DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SIGMA_I: torch.Tensor = torch.tensor(
    [[1, 0], [0, 1]], dtype=torch.cfloat, device=DEVICE
)
SIGMA_X: torch.Tensor = torch.tensor(
    [[0, 1], [1, 0]], dtype=torch.cfloat, device=DEVICE
)
SIGMA_Y: torch.Tensor = torch.tensor(
    [[0, -1j], [1j, 0]], dtype=torch.cfloat, device=DEVICE
)
SIGMA_Z: torch.Tensor = torch.tensor(
    [[1, 0], [0, -1]], dtype=torch.cfloat, device=DEVICE
)

# Shape: (1, 3, 1, 1, 2, 2) - Pauli observables [sigma_x, sigma_y, sigma_z] sit at dim=1
COMBINED_SIGMA_TENSOR: torch.Tensor = (
    torch.stack([SIGMA_X, SIGMA_Y, SIGMA_Z], dim=0).view(1, 3, 1, 1, 2, 2)
).to(DEVICE)

# Shape: (1, 1, 3, 1, 2, 2) - Positive Pauli eigenstates [rho_x+, rho_y+, rho_z+] sit at dim=2
REDUCED_LIST_OF_PAULI_EIGENSTATES: torch.Tensor = torch.tensor(
    [
        [[1 / 2, 1 / 2], [1 / 2, 1 / 2]],
        [[1 / 2, -1j / 2], [1j / 2, 1 / 2]],
        [[1, 0], [0, 0]],
    ],
    dtype=torch.cfloat,
    device=DEVICE,
).view(1, 1, 3, 1, 2, 2)
