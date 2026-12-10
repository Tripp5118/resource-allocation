#!/bin/bash
#SBATCH --job-name=ra-grace
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=gpu
#SBATCH --output=logs/grace_%A_%a.out
# One array task runs RUNS_PER_TASK lines of a task file ("<experiment> <seed> <strategy> <outdir>")
# concurrently on one A100, all with the IVR exploration arm.
# Submit: sbatch --array=0-$((N/K))%40 --time=HH:MM:SS --export=ALL,RUNS_PER_TASK=K,TASKS=file hpc/full.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load GCCcore/13.3.0 Python/3.12.3
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
K=${RUNS_PER_TASK:-12}
start=$(( SLURM_ARRAY_TASK_ID * K + 1 ))
mkdir -p "logs/grace_${SLURM_ARRAY_JOB_ID}"
pids=()
while read -r EXP SEED STRAT OUT EXTRA; do
  ${PY:-.venv/bin/python} -m resource_allocation.experiments.run_campaign --experiment "$EXP" --seeds "$SEED" \
    --strategies "$STRAT" --output-dir "$OUT" --explore-acq varred ${EXTRA:-} ${RESUME:+--resume} \
    > "logs/grace_${SLURM_ARRAY_JOB_ID}/${EXP}_${SEED}_${STRAT}_$(basename "$OUT").out" 2>&1 &
  pids+=($!)
done < <(sed -n "${start},$(( start + K - 1 ))p" "${TASKS:-hpc/full_tasks.txt}")
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
exit $fail
