#!/bin/bash
#SBATCH --job-name=testbed
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --account=132729168834
#SBATCH --output=logs/testbed/%A_%a.out
# One array task runs K lines of TASKS ("<problem> <instance> <seed> [fixed share]") at once, two threads each, CPU only.
# Submit: sbatch --array=1-ceil(N/K) --cpus-per-task=2K --mem=7KG --time=HH:MM:SS --export=ALL,K=K,TASKS=file,OUT=dir hpc/testbed.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load GCCcore/13.3.0 Python/3.12.3
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
export TESTBED_CACHE=${TESTBED_CACHE:-$PWD/results/testbed_cache}
K=${K:-1}
start=$(( (SLURM_ARRAY_TASK_ID - 1) * K + 1 + ${OFFSET:-0} ))
pids=()
while read -r P I S SHARE; do
  .venv/bin/python analysis/testbed.py "$P" "$I" "$S" "$OUT" $SHARE > "logs/testbed/${SLURM_ARRAY_JOB_ID}_${P}_${I}_${S}_${SHARE}.out" 2>&1 &
  pids+=($!)
done < <(sed -n "${start},$(( start + K - 1 ))p" "$TASKS")
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
exit $fail
