# Quantum Feature Space

## Overview

This is the official repository for the paper ***"Quantum Feature Space of a Qubit Coupled to a Classical Stochastic Environment"*** (formerly *"Quantum Feature Space of a Qubit Coupled to an Arbitrary Bath"*), available on arXiv: https://arxiv.org/abs/2505.03397

This project introduces and implements the **Quantum Feature Space ($\mathcal{F}$)**, an efficient 9-dimensional parameterisation constructed from a single control pulse sequence that encodes the dynamical impact of environmental noise on a qubit. This framework avoids both the exhaustive multi-sequence sweeps of traditional quantum noise spectroscopy and the high computational cost of deep neural network approaches.

This repository demonstrates how:

* Classical machine learning classifiers (Random Forest, $K$-Nearest Neighbours, and Logistic Regression) trained on $\mathcal{F}$ accurately classify both noise **stationarity** (stationary vs. non-stationary) and **spectral noise class** ($1/f$, $1/f$ + resonance bump, and coloured Gaussian noise) across realistic NISQ hardware degradation tiers (pulse width/jitter errors, SPAM readout errors, varying noise energy, and finite shot counts).
* Euclidean distances in $\mathcal{F}$ smoothly reflect underlying physical parameters, enabling targeted identification of unknown spectral features (such as localising a high-frequency resonance bump $\mu$).
* Custom noise processes and control sequences can be simulated on CPU or GPU via a vectorised SU(2) quaternion Lie–Trotter simulator.

---

## Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/ChrisWise07/quantum_feature_space.git
   cd quantum_feature_space
   ```

2. **Create and activate a virtual environment (recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install dependencies:**

   Ensure you have Python 3.10+ installed, then install the required packages from `requirements.txt`:

   ```bash
   pip install -r requirements.txt
   ```

   *(PyTorch will automatically use a CUDA GPU if available and fall back to CPU otherwise. Generating `qfs_paper/figures/control_pulses.pdf` via `generate_control_pulse_fig.py` also requires a system LaTeX installation for Matplotlib's `usetex=True` rendering.)*

---
## Usage



### Running the Full Pipeline

To execute the entire workflow end-to-end (precomputing the `.pt` noise ensembles, simulating all five experimental QFS datasets, running the 10-fold cross-validation ML experiments, generating publication figures, and running the spectral bump localisation experiment):

```bash
./run_pipeline.sh
```

By default, `run_pipeline.sh` uses `./venv/bin/python` if present and otherwise falls back to the active `python` / `python3` executable in your `PATH` (or you can specify `PYTHON=/path/to/python ./run_pipeline.sh`).

### Running Individual Scripts

#### 1. Data Generation (`data_gen`)

Run data generation scripts as Python modules from the root directory of the repository:

```bash
# 1. Generate the 600 precomputed noise profiles (saved to precomputed_4096_shots/*.pt)
python -m data_gen.gen_sim_noise

# 2. Generate the five experimental QFS CSV datasets (saved to csv-files-for-ML-models/)
python -m data_gen.gen_pulse_error_data
python -m data_gen.gen_increase_noise_data
python -m data_gen.gen_shot_data
python -m data_gen.gen_measure_error_data
python -m data_gen.gen_combined_error_data

# Optional: Run free-induction decay (FID) T2* noise energy calibration
python -m data_gen.find_t2_time
```

#### 2. Classifier Evaluation, Diagnostics & Plotting

```bash
# Run 10-fold cross-validation across all datasets and save results to classifier_results.csv
python run_experiments.py

# Plot classifier performance across degradation tiers (saves PDFs to qfs_paper/figures/)
python plot_results.py

# Plot Level 1.0 vs. Level 2.0 CPMG-10 control pulse realisations (qfs_paper/figures/control_pulses.pdf)
python generate_control_pulse_fig.py

# Run two-stage black-box noise diagnosis and spectral bump frequency identification
python evaluate_qfs_space.py
```
---
## Repository Structure

```text
├── qubit_sim/                      # Core quantum simulation & noise synthesis package
│   ├── constants.py                # Pauli operators, initial states, and PyTorch device config
│   ├── noise_gen_funcs.py          # PSD construction, Timmer-Koenig 1/f synthesis, energy normalisation
│   ├── noise_gen_classes.py        # Single-axis and combined two-axis noise generator classes
│   ├── qubit_sim_funcs.py          # Vectorised Hamiltonian construction & fused SU(2) quaternion evolution
│   └── qubit_sim_class.py          # High-level QubitSimulator interface
├── data_gen/                       # Dataset generation and calibration scripts
│   ├── data_gen_sim_constants.py   # Time-grid, CPMG-10, hardware degradation tiers, and T2* constants
│   ├── find_t2_time.py             # Free-induction decay (FID) binary search for T2* energy calibration
│   ├── gen_sim_noise.py            # Generates the 600 precomputed 4096-shot noise profiles (.pt chunks)
│   ├── gen_pulse_error_data.py     # Experiment 1: Varying control pulse width and amplitude/timing jitter
│   ├── gen_measure_error_data.py   # Experiment 2: Varying asymmetric SPAM readout error rates
│   ├── gen_increase_noise_data.py  # Experiment 3: Varying global noise energy multipliers
│   ├── gen_shot_data.py            # Experiment 4: Varying number of measurement shots K
│   ├── gen_combined_error_data.py  # Experiment 5: Simultaneous compound hardware degradation
│   └── utils.py                    # CPMG pulse generation, SPAM transformations, and batch simulation helpers
├── csv-files-for-ML-models/        # Pre-generated 9D QFS datasets (.csv) for all 5 experimental suites
├── run_experiments.py              # 10-fold CV evaluation of RF, KNN, and LR models -> classifier_results.csv
├── plot_results.py                 # Generates accuracy vs. degradation tier figures (qfs_paper/figures/*.pdf)
├── generate_control_pulse_fig.py   # Generates Level 1.0 vs. Level 2.0 CPMG-10 control pulse comparison plot
├── evaluate_qfs_space.py           # Two-stage black-box noise diagnosis & spectral bump localisation demo
├── run_pipeline.sh                 # End-to-end bash script to run all data generation and evaluations
├── requirements.txt                # Python package dependencies
└── LICENSE                         # MIT License
```
---
### Note on Precomputed Noise Files (`.pt`)

The raw precomputed noise ensemble tensors `precomputed_4096_shots/*.pt`, are ~9.4 GB and so are excluded from this repository.

* **If you only want to run the machine learning benchmarks or plot figures:** The 9-dimensional QFS datasets are already provided in `csv-files-for-ML-models/`, so you can run `run_experiments.py` and `plot_results.py` directly without generating the `.pt` files.
* **If you want to regenerate the QFS datasets from the quantum simulator:** First generate the precomputed `.pt` noise chunks locally by running:

  ```bash
  $PYTHON -m data_gen.gen_sim_noise
  # Or using your active environment's python:
  python -m data_gen.gen_sim_noise
  ```

---

## Custom Noise Models

This project supports integrating and testing custom stochastic noise processes within the quantum simulator. To explore, modify, or add new noise models, see:

* `qubit_sim/noise_gen_funcs.py`: Contains the core signal-processing and stochastic synthesis functions that generate noise time series (e.g., power spectral density construction, Timmer–Koenig $1/f^\alpha$ synthesis, moving-average coloured Gaussian filtering, Gaussian non-stationary envelopes, and per-profile ensemble energy normalisation).
* `qubit_sim/noise_gen_classes.py`: Defines dataclass wrappers around the synthesis functions in `noise_gen_funcs.py`. You can create custom noise generators by inheriting from `BaseNoiseGenerator` and pairing single-axis generators inside `CombinedNoiseGenerator`.

---

## Citation

If you use this code or the Quantum Feature Space framework in your research, please cite:

```bibtex
@article{wise2025quantum,
  title   = {Quantum Feature Space of a Qubit Coupled to a Classical Stochastic Environment},
  author  = {Wise, Chris and Youssry, Akram and Peruzzo, Alberto and Plested, Jo and Woolley, Matt},
  journal = {arXiv preprint arXiv:2505.03397},
  year    = {2025},
  url     = {https://arxiv.org/abs/2505.03397}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

