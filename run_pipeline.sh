#!/bin/bash
# run_pipeline.sh

# Exit immediately if any command exits with a non-zero status
set -e

# Use ./venv/bin/python if available, otherwise fall back to the active python executable
if [ -z "$PYTHON" ]; then
    if [ -x "./venv/bin/python" ]; then
        PYTHON="./venv/bin/python"
    elif command -v python >/dev/null 2>&1; then
        PYTHON="python"
    else
        PYTHON="python3"
    fi
fi

echo "============================================"
echo "    Starting Data Generation Pipeline       "
echo "============================================"

$PYTHON -m data_gen.gen_sim_noise
$PYTHON -m data_gen.gen_pulse_error_data
$PYTHON -m data_gen.gen_increase_noise_data
$PYTHON -m data_gen.gen_shot_data
$PYTHON -m data_gen.gen_measure_error_data
$PYTHON -m data_gen.gen_combined_error_data

echo "============================================"
echo "    Starting Model Testing & Evaluation     "
echo "============================================"

$PYTHON run_experiments.py
$PYTHON plot_results.py
$PYTHON generate_control_pulse_fig.py
$PYTHON evaluate_qfs_space.py

echo "============================================"
echo "            Pipeline Complete!              "
echo "============================================"
