#!/usr/bin/env bash
#SBATCH --job-name=gbfes-analysis
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the GBFES repository root}"
python run_unified_benchmark.py --mode analyze
