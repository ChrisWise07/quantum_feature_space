"""Generates the CPMG-10 control pulse comparison figure (`qfs_paper/figures/control_pulses.pdf`).

Plots a single realisation of the CPMG-10 Gaussian pi-pulse sequence at hardware
degradation Level 1.0 and Level 2.0 (Section 3.3, Figure 2).
"""

import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from data_gen.utils import generate_tier_control_pulses

mpl.use("pdf")
plt.rc("font", family="serif", serif="cm10")
plt.rc("text", usetex=True)

SMALL_FONTSIZE: int = 14
MEDIUM_FONTSIZE: int = 16
LARGE_FONTSIZE: int = 18


def main() -> None:
    """Generates and saves the Level 1.0 vs. Level 2.0 CPMG-10 control pulse figure."""
    tier1_pulses = generate_tier_control_pulses(1.0, num_shots=1).cpu().numpy()[:, :, 0]
    tier2_pulses = generate_tier_control_pulses(2.0, num_shots=1).cpu().numpy()[:, :, 0]

    time_steps = np.linspace(0, 1024, num=1024)

    plt.rc("font", size=SMALL_FONTSIZE)
    plt.rc("axes", titlesize=LARGE_FONTSIZE)
    plt.rc("axes", labelsize=MEDIUM_FONTSIZE)
    plt.rc("xtick", labelsize=SMALL_FONTSIZE)
    plt.rc("ytick", labelsize=SMALL_FONTSIZE)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

    # Plot Level 1.0 control pulse sequence
    ax1.plot(time_steps, tier1_pulses[:, 0], label="Shot 1", alpha=0.9, linewidth=2.0)
    ax1.set_xlim(0, 1024)
    ax1.set_xticks([0, 256, 512, 768, 1024])
    ax1.set_xlabel("m")
    y_max = float(np.max(tier1_pulses)) * 1.1
    ax1.set_ylim(0, y_max)
    ax1.set_ylabel(r"$f_j(t_m)$")
    ax1.set_title("Level 1.0 Control Pulses Sequence")
    ax1.grid(True)

    # Plot Level 2.0 control pulse sequence
    ax2.plot(time_steps, tier2_pulses[:, 0], label="Shot 1", alpha=0.9, linewidth=2.0)
    ax2.set_xlim(0, 1024)
    ax2.set_ylim(0, y_max)
    ax2.set_xticks([0, 256, 512, 768, 1024])
    ax2.set_xlabel("m")
    ax2.set_ylabel(r"$f_j(t_m)$")
    ax2.set_title("Level 2.0 Control Pulses Sequence")
    ax2.grid(True)

    plt.tight_layout()
    os.makedirs("qfs_paper/figures", exist_ok=True)
    plt.savefig("qfs_paper/figures/control_pulses.pdf")
    print("Saved qfs_paper/figures/control_pulses.pdf")


if __name__ == "__main__":
    main()
