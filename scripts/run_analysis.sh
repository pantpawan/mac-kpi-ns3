#!/usr/bin/env bash
# Build the dataset and run every experiment in order. Usage: ./scripts/run_analysis.sh [raw_dir]
set -euo pipefail
export OMP_NUM_THREADS=1   # single-threaded BLAS, so latency and training times refer to one core
cd "$(dirname "$0")/../analysis"
RAW=${1:-../data/raw}
python3 build_dataset.py "$RAW"
python3 exp_r11_uniform_tuning.py      # first: writes the hyperparameters the others read
for s in main_benchmark r8_config_heldout r9_full_metrics r10_run_bootstrap ablation r12_latency \
         r13_boosting r14_split_leakage r15_imbalance r16_one_step_ahead r17_regression r18_transfer_normalised; do
  python3 "exp_$s.py"
done
python3 make_tables.py
