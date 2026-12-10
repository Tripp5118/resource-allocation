#!/bin/bash
# Run lines "<experiment> <seed> <strategy> <output dir> [extra run_campaign args]" from a task file on this machine,
# PARALLEL at a time. Non-LLM strategies only need no .env, but it is loaded for LLM ones.
#   PARALLEL=7 hpc/run_tasklist.sh tasks.txt
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && { set -a; . ./.env; set +a; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
LOG=logs/tasklist_$(date +%Y%m%d_%H%M%S); mkdir -p "$LOG"
xargs -P "${PARALLEL:-7}" -L 1 bash -c '
  .venv/bin/python -m resource_allocation.experiments.run_campaign --experiment "$0" --seeds "$1" \
    --strategies "$2" --output-dir "$3" "${@:4}" > '"$LOG"'/"$0"_"$1"_"$2".out 2>&1 \
    && echo "done $0 $1 $2" || echo "FAILED $0 $1 $2"' < "$1"
