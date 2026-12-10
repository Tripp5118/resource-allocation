#!/bin/bash
# Run strategies on benchmark draws, PARALLEL at a time, with the code in the current directory's src/.
#   bench/run_draws.sh "<draw numbers>" <output dir> "<strategy names>" [extra run_campaign args]
set -uo pipefail
cd "$(dirname "$0")/.."
DRAWS=$1; OUT=$2; STRATS=$3; shift 3
[ -f ../resource-allocation/.env ] && { set -a; . ../resource-allocation/.env; set +a; }
export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=${PY:-/home/trippr5118/research/Tripp-Work/repos/resource-allocation/.venv/bin/python}
mkdir -p "$OUT/logs"
for d in $DRAWS; do for s in $STRATS; do echo "$d $s"; done; done | xargs -P "${PARALLEL:-8}" -L 1 bash -c '
  '"$PY"' -m resource_allocation.experiments.run_campaign --experiment BENCH-$0 --strategies "$1" \
    --output-dir '"$OUT"' --explore-acq varred '"$*"' > '"$OUT"'/logs/BENCH-$0_$1.out 2>&1 && echo "done $0 $1" || echo "FAILED $0 $1"'
