#!/bin/bash
# The held-out test. Draws 24 fresh benchmark problems nobody has seen (draw numbers >= 1,000,000 from
# /dev/urandom), runs the frozen baselines with the frozen code in this worktree and the candidate with the
# candidate worktree's code, and scores with bench/score.py. Dev work must use draws 0-999 only.
#   bench/sealed_test.sh <candidate worktree> <candidate strategy name> [candidate run_campaign args...]
set -euo pipefail
FROZEN=$(cd "$(dirname "$0")/.." && pwd); CAND=$(cd "$1" && pwd); NAME=$2; shift 2
# The candidate may change only the agent's prompt files, agent_policy.py and agent_features.py.
for f in $(cd "$FROZEN" && git ls-files src bench); do
  case "$f" in src/resource_allocation/agent_policy.py|src/resource_allocation/agent_features.py) continue;; esac
  cmp -s "$FROZEN/$f" "$CAND/$f" || { echo "REFUSED: candidate changed frozen file $f"; exit 2; }
done
DRAWS=$(od -An -N96 -tu4 /dev/urandom | tr -s ' ' '\n' | grep . | awk '{print 1000000 + $1 % 2000000000}' | head -24 | tr '\n' ' ')
OUT=$FROZEN/bench/sealed/$(date +%Y%m%d_%H%M%S); mkdir -p "$OUT"; echo "$DRAWS" > "$OUT/draws.txt"
echo "sealed test $OUT, candidate $CAND ($NAME), draws: $DRAWS"
"$FROZEN/bench/run_draws.sh" "$DRAWS" "$OUT/base" "qEHVI IVR-only Random-12pct-IVR Random-25pct-IVR Random-50pct-IVR Random-75pct-IVR Fixed-Mixed Rule-Based GP-Hedge qEHVI-depletion" > "$OUT/base.log" &
"$CAND/bench/run_draws.sh" "$DRAWS" "$OUT/cand" "$NAME" "$@" > "$OUT/cand.log" &
wait
/home/trippr5118/research/Tripp-Work/repos/resource-allocation/.venv/bin/python "$FROZEN/bench/score.py" "$OUT/base" "$OUT/cand" "$NAME" $DRAWS | tee "$OUT/score.txt"
