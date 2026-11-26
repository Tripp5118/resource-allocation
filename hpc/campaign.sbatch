#!/bin/bash
#SBATCH --job-name=ra-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/v2_%A_%a.out
# One array task = one experiment x SEEDS_PER_TASK seeds (default 1); every seed x strategy
# runs as its own process, all concurrently on the one GPU (the GPU is <5% busy per process).
# Tasks per experiment = ceil(N_SEEDS / SEEDS_PER_TASK). Submit with
#   sbatch --array=0-$((N-1))%25 hpc/campaign.sbatch
# after setting EXPERIMENTS, N_SEEDS, STRATEGIES (and optionally SEEDS_PER_TASK, OUT) in the environment.
# Only A100s work: the installed torch wheel has no kernels for T4 / RTX 6000 (sm_75).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load WebProxy GCCcore/13.3.0 Python/3.12.3
set -a; . ./.env; set +a
export PYTHONUNBUFFERED=1
PY=.venv/bin/python
OUT=${OUT:-results/v2}

SEEDS_PER_TASK=${SEEDS_PER_TASK:-1}
read -ra EXPS <<< "$EXPERIMENTS"
groups=$(( (N_SEEDS + SEEDS_PER_TASK - 1) / SEEDS_PER_TASK ))
exp_idx=$(( SLURM_ARRAY_TASK_ID / groups ))
group=$(( SLURM_ARRAY_TASK_ID % groups ))
EXP=${EXPS[$exp_idx]}
SEEDS=$($PY -c "import contextlib, sys;
with contextlib.redirect_stdout(sys.stderr): from resource_allocation.experiments.run_campaign import SEEDS
n, k, g = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
print(' '.join(str(s) for s in SEEDS[sys.argv[1]][:n][g*k:(g+1)*k]))" "$EXP" "$N_SEEDS" "$SEEDS_PER_TASK" "$group")
echo "task $SLURM_ARRAY_TASK_ID: experiment=$EXP seeds=$SEEDS strategies=$STRATEGIES"
nvidia-smi -L
mkdir -p "logs/v2_${SLURM_ARRAY_JOB_ID}"
pids=()
for SEED in $SEEDS; do for S in $STRATEGIES; do
  $PY -m resource_allocation.experiments.run_campaign --experiment "$EXP" --seeds "$SEED" \
    --strategies "$S" --output-dir "$OUT" > "logs/v2_${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_TASK_ID}_${SEED}_${S}.out" 2>&1 &
  pids+=($!)
done; done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
grep -h "FAILED\|Final hypervolume" "logs/v2_${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_TASK_ID}_"*.out || true
exit $fail
