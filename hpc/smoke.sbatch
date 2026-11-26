#!/bin/bash
#SBATCH --job-name=ra-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:30:00
#SBATCH --output=logs/smoke_%j.out
# Timing and end-to-end checks: 10 MP-D iterations for every non-LLM strategy, then 3 iterations
# of the two LLM strategies on the synthetic problem (needs WebProxy for the OpenAI API).
cd "$SLURM_SUBMIT_DIR"
module purge
module load WebProxy GCCcore/13.3.0 Python/3.12.3
set -a; . ./.env; set +a
PY=.venv/bin/python
nvidia-smi -L
$PY -c "import torch; print('python ok, cuda:', torch.cuda.is_available())" || exit 1
export PYTHONUNBUFFERED=1
OUT=results/smoke_$SLURM_JOB_ID
LOG=logs/smoke_full_$SLURM_JOB_ID
mkdir -p $LOG

run() {  # name, then the runner arguments
  name=$1; shift
  echo "=== $name ==="
  /usr/bin/time -v $PY -m resource_allocation.experiments.run_campaign "$@" --output-dir $OUT > $LOG/$name.log 2>&1
  echo "exit=$?"
  grep -E "Complete in|Done:|FAILED|Traceback|Error|Elapsed \(wall|Maximum resident|SELECTED_OPTION|fallback|Design space" $LOG/$name.log | tail -40
}

run mpd_timing --experiment MP-D_MAIN --iters 10 --seeds 2024 \
  --strategies qEHVI JES-only Fixed-Mixed Rule-Based Random GP-Hedge
run syn_llm --experiment SYN-HARD_MAIN --iters 3 --seeds 201 --strategies Rule-Swap Agent
run magnets --experiment Magnets-MAIN --iters 3 --seeds 282 --strategies qEHVI

echo "=== per-iteration timing (s) by strategy ==="
for f in $OUT/*/seed_*/*/*_convergence.csv; do
  echo "$f: $($PY -c "import pandas as pd,sys; d=pd.read_csv(sys.argv[1]); print(d.timing_sec[1:].round(1).tolist())" $f)"
done
cat $OUT/SYN-HARD_MAIN/seed_201/Agent/agent_logs/agent_trace.csv 2>/dev/null | cut -c1-300
