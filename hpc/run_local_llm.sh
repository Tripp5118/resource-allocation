#!/bin/bash
# Run the LLM strategies on this workstation (Grace compute nodes cannot reach the Manifest router).
# One process per experiment x seed, PARALLEL at a time; run_campaign skips completed seed x strategy.
#   STRATEGIES="Agentic-RA" PARALLEL=15 hpc/run_local_llm.sh [experiments...]
#   SEEDS="12 34 56" hpc/run_local_llm.sh EXP          # explicit seeds for one experiment
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
STRATEGIES=${STRATEGIES:-Agentic-RA}
PARALLEL=${PARALLEL:-15}
OUT=${OUT:-results/v2}
N_SEEDS=${N_SEEDS:-25}
EXPS=("$@")
[ ${#EXPS[@]} -gt 0 ] || EXPS=(SYN-HARD_MAIN SYN-HARD_BUDGET SYN-EASY_MAIN MP-D_MAIN MP-D_BUDGET MP-D_DUAL Magnets-MAIN Magnets-BUDGET Magnets-DUAL)
LOG=logs/local_llm_$(date +%Y%m%d_%H%M); mkdir -p "$LOG"
for EXP in "${EXPS[@]}"; do
  if [ -n "${SEEDS:-}" ]; then for s in $SEEDS; do echo "$EXP $s"; done; continue; fi
  .venv/bin/python -c "import contextlib, sys
with contextlib.redirect_stdout(sys.stderr): from resource_allocation.experiments.run_campaign import SEEDS
print('\n'.join(f'$EXP {s}' for s in SEEDS['$EXP'][:$N_SEEDS]))"
done | xargs -P "$PARALLEL" -L 1 bash -c '
  .venv/bin/python -m resource_allocation.experiments.run_campaign --experiment "$0" --seeds "$1" \
    --strategies '"$STRATEGIES"' --output-dir '"$OUT"' > '"$LOG"'/"$0"_"$1".out 2>&1 \
    && echo "done $0 $1" || echo "FAILED $0 $1"'
