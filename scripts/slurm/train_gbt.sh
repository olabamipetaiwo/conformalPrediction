#!/bin/bash
# GBT second base model: fit the ensemble and dump predictions in one CPU job.
# Trees train on CPU, so this uses the default (CPU) partition, not a GPU.
#   sbatch scripts/slurm/train_gbt.sh
#SBATCH --job-name=cap6545_gbt
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=8gb
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm/%x_%j.out
#SBATCH --account=so589980.ucf
#SBATCH --qos=so589980.ucf

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p runs/slurm

module load python/3.11
source .venv/bin/activate

# Main dumps (all splits) + Q1 train-holdout arm (reserves the same 10% of CL1 train).
python scripts/train_gbt.py --splits val test peptides_nc bdb \
    --out-dir runs/gbt/predictions
python scripts/train_gbt.py --splits train_holdout val test --cal-holdout-frac 0.10 \
    --out-dir runs/gbt/q1_holdout/predictions
