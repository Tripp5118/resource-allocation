#!/bin/bash
#SBATCH --job-name=ra-env
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/env_%j.out
# One-off: build the Python environment in scratch. Needs internet (WebProxy).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load WebProxy
module load GCCcore/13.3.0 Python/3.12.3
python -m venv .venv
.venv/bin/pip install --no-cache-dir --upgrade pip
.venv/bin/pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install --no-cache-dir -e .
.venv/bin/python -c "import torch, botorch, openai; print(torch.__version__, botorch.__version__, openai.__version__)"
find .venv -type f | wc -l
