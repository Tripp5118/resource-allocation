#!/bin/bash
#SBATCH --job-name=ra-llm-pilot
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/llm_pilot_%j.out
# LLM strategies end to end: endpoint reachability from a compute node, then Rule-Swap and Agent
# for the full 40 iterations on MP-D_MAIN and Magnets-MAIN, one seed, four concurrent processes.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load WebProxy GCCcore/13.3.0 Python/3.12.3
set -a; . ./.env; set +a
export PYTHONUNBUFFERED=1
PY=.venv/bin/python
OUT="results/llm_pilot_${SLURM_JOB_ID}"

echo "== reachability (HTTP status through the proxy) =="
for url in "$TAMU_API_BASE_URL/models" "https://api.openai.com/v1/models"; do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 30 "$url"); echo "$url -> $code"
done

echo "== one chat call per provider, forced separately =="
$PY - <<'EOF'
import os, time, openai
tests = [("TAMU", os.environ["TAMU_API_BASE_URL"], os.environ["TAMU_API_KEY"], os.environ["TAMU_MODEL"], {"stream": False}),
         ("OpenAI", None, os.environ["OPENAI_API_KEY"], os.environ["OPENAI_MODEL"], {})]
for name, base, key, model, extra in tests:
    c = openai.OpenAI(base_url=base, api_key=key, max_retries=1, timeout=60)
    t = time.time()
    try:
        r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": "Reply with the single word ok."}], **extra)
        print(f"{name}: OK model={model} reply={r.choices[0].message.content!r} usage={r.usage} {time.time()-t:.1f}s")
    except Exception as e:
        print(f"{name}: FAILED {type(e).__name__}: {str(e)[:300]}")
EOF

echo "== 40-iteration runs =="
mkdir -p "logs/llm_pilot_${SLURM_JOB_ID}"
pids=()
for EXP in MP-D_MAIN Magnets-MAIN; do
  SEED=$($PY -c "import contextlib, sys;
with contextlib.redirect_stdout(sys.stderr): from resource_allocation.experiments.run_campaign import SEEDS
print(SEEDS[sys.argv[1]][0])" "$EXP")
  for S in Rule-Swap Agent; do
    $PY -m resource_allocation.experiments.run_campaign --experiment "$EXP" --seeds "$SEED" \
      --strategies "$S" --output-dir "$OUT" > "logs/llm_pilot_${SLURM_JOB_ID}/${EXP}_${S}.out" 2>&1 &
    pids+=($!)
  done
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done

echo "== summary =="
for f in logs/llm_pilot_${SLURM_JOB_ID}/*.out; do
  echo "--- $(basename "$f" .out): iters=$(grep -c 'Complete in' "$f") bo_sec=$(grep 'Complete in' "$f" | sed 's/.*in //; s/s//' | awk '{s+=$1} END {printf "%.0f", s}')"
  grep -h "\[LLM\]\|FAILED\|Traceback\|Final hypervolume" "$f" | head -5
done
$PY - "$OUT" <<'EOF'
import glob, json, sys, collections
for f in sorted(glob.glob(f"{sys.argv[1]}/*/seed_*/*/agent_logs/llm_provider.jsonl")):
    rows = [json.loads(l) for l in open(f)]
    calls = [r for r in rows if "provider" in r]
    prov = collections.Counter((r["provider"], r["model"]) for r in calls)
    tok = sum(r["prompt_tokens"] or 0 for r in calls), sum(r["completion_tokens"] or 0 for r in calls)
    lat = sum(r["latency_s"] for r in calls)
    notes = [r["event"] for r in rows if "event" in r]
    print(f.split("/")[-4], f.split("/")[-3], "calls", len(calls), dict(prov), "prompt/completion tokens", tok, f"api_sec={lat:.0f}", "notes:", notes[:3])
EOF
exit $fail
