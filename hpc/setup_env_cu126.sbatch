#!/bin/bash
#SBATCH --job-name=ra-env126
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/env126_%j.out
# Second environment with the CUDA 12.6 torch build, which has kernels for T4 / RTX 6000 (sm_75).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load WebProxy
module load GCCcore/13.3.0 Python/3.12.3
python -m venv .venv-cu126
.venv-cu126/bin/pip install --no-cache-dir --upgrade pip
.venv-cu126/bin/pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
.venv-cu126/bin/pip install --no-cache-dir -e .
.venv-cu126/bin/python -c "import torch, botorch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list(), botorch.__version__)"
