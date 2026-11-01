"""Simulation and hardware degradation constants for Quantum Feature Space data generation.

Defines the discrete time grid, CPMG-10 control pulse parameters, NISQ hardware
degradation levels (Table 2 of the manuscript), calibrated T_2* target energies
(Section 3.2), and standard QFS feature column labels.
"""

from typing import Dict, List, Tuple

import torch

from qubit_sim.constants import SIGMA_X, SIGMA_Z
from qubit_sim.qubit_sim_class import QubitSimulator

# --- TIME GRID CONSTANTS (Section 3, T = 2 us normalised to 1.0, M = 1024) ---
TOTAL_TIME: float = 1.0
TOTAL_TIME_NS: float = 2000.0
NUM_TIME_STEPS: int = 1024
DT: float = TOTAL_TIME / NUM_TIME_STEPS
TIME_STEP_VALUES: torch.Tensor = torch.linspace(0, TOTAL_TIME - DT, NUM_TIME_STEPS)

# --- CONTROL PULSE & OPERATOR CONSTANTS (Sections 2 & 3.3, CPMG-10) ---
NUM_PULSES_PER_TRAIN: int = 10
IBM_PULSE_WIDTH_NS: float = 35.0
CONTROL_DYNAMIC_OPERATORS: torch.Tensor = 0.5 * SIGMA_X
NUM_CONTROL_CHANNELS: int = 1

# --- NOISE OPERATOR CONSTANTS (Section 3.1, Eq. 10) ---
NOISE_DYNAMIC_OPERATORS: torch.Tensor = torch.stack((SIGMA_X, SIGMA_Z), dim=0)

# --- GAUSSIAN PULSE WIDTHS PER DEGRADATION LEVEL (Section 4.1, Table 2) ---
# Standard deviation sigma assuming a 6-sigma pulse duration: (Pulse_Width_ns / Total_Time_ns) / 6
SIGMA_DELTA: float = (
    IBM_PULSE_WIDTH_NS * 0.25 / TOTAL_TIME_NS
) / 6.0  # Level 0.0: 8.75 ns
SIGMA_HERO: float = (
    IBM_PULSE_WIDTH_NS * 0.5 / TOTAL_TIME_NS
) / 6.0  # Level 0.5: 17.5 ns
SIGMA_IBM_BASE: float = (
    IBM_PULSE_WIDTH_NS * 1.0 / TOTAL_TIME_NS
) / 6.0  # Level 1.0: 35.0 ns
SIGMA_SLOW: float = (
    IBM_PULSE_WIDTH_NS * 1.5 / TOTAL_TIME_NS
) / 6.0  # Level 1.5: 52.5 ns
SIGMA_SEVERE: float = (
    IBM_PULSE_WIDTH_NS * 2.0 / TOTAL_TIME_NS
) / 6.0  # Level 2.0: 70.0 ns

# --- HARDWARE DEGRADATION LEVELS (Section 4.1, Table 2) ---
# Mapping: level -> (amp_jitter_fraction, time_jitter_fraction, gaussian_sigma)
CONTROL_PULSE_TIER_PARAMETERS: Dict[float, Tuple[float, float, float]] = {
    0.0: (0.0000, 0.000, SIGMA_DELTA),
    0.5: (0.0025, 0.005, SIGMA_HERO),
    1.0: (0.0050, 0.010, SIGMA_IBM_BASE),
    1.5: (0.0075, 0.015, SIGMA_SLOW),
    2.0: (0.0100, 0.020, SIGMA_SEVERE),
}

# Mapping: level -> (epsilon_0, epsilon_1) readout misclassification probabilities
MEASUREMENT_ERROR_TIER_PARAMETERS: Dict[float, Tuple[float, float]] = {
    0.0: (0.000, 0.000),  # Ideal readout
    0.5: (0.010, 0.015),  # ~1% error (high-fidelity device)
    1.0: (0.020, 0.030),  # ~2-3% error (standard NISQ baseline)
    1.5: (0.040, 0.060),  # ~5% error (degraded readout)
    2.0: (0.080, 0.120),  # ~10% error (severe calibration drift)
}

IDEAL_NUM_SHOTS: int = 4096

STANDARD_QUBIT_SIM: QubitSimulator = QubitSimulator(
    delta_t=TOTAL_TIME / NUM_TIME_STEPS,
    max_amp=1.0,
    noise_dynamic_operators=NOISE_DYNAMIC_OPERATORS,
    control_static_operators=None,
    control_dynamic_operators=CONTROL_DYNAMIC_OPERATORS,
)

# 9-dimensional Quantum Feature Space (QFS) observable-state labels (Eqs. 8-9)
COLUMN_LABELS: List[str] = [
    "E(X|x+)",
    "E(X|y+)",
    "E(X|z+)",
    "E(Y|x+)",
    "E(Y|y+)",
    "E(Y|z+)",
    "E(Z|x+)",
    "E(Z|y+)",
    "E(Z|z+)",
]

# Calibrated T_2* = T (1/e free-induction decay) sequence energy targets (Section 3.2)
CLASS_TARGET_ENERGIES: Dict[str, float] = {
    "1/f (Stat)": 43124.0547,
    "1/f (Non-Stat)": 2335.3716,
    "1/f + Bump (Stat)": 43369.3047,
    "1/f + Bump (Non-Stat)": 2331.7124,
    "Colored (Stat)": 1279.8086,
    "Colored (Non-Stat)": 2726.1484,
}
