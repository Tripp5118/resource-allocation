# Held-out benchmark for the agent prompt (frozen 2026-12-10)

- Problems: `BENCH-<draw>` in `src/resource_allocation/bench.py`, drawn from the same family as the paper's problems: major-plus-dopant, bounded-slice or open-simplex design spaces; 2 or 3 objectives; random-forest (piecewise-constant) or smooth truth, sometimes with hidden peaks; stocks, budget cuts and time-then-budget cuts at the paper's rates. 40 iterations, q = 2, 5 initial points, IVR as the exploration arm.
- Dev draws: 0-999, free to use. Baselines for dev draws 0-23 are precomputed in `bench/dev_base/`.
- Sealed test: `bench/sealed_test.sh <candidate worktree> Agentic-RA [args]` draws 24 fresh problems (draw >= 1,000,000) from /dev/urandom, runs the frozen baselines and the candidate, and scores with `bench/score.py`. Only the referee runs it.
- PASS rule: see the docstring of `bench/score.py`. Nobody may change bench/, bench.py, the scorer, or any src file other than `agent_policy.py` and `agent_features.py`; the sealed test refuses a candidate that does.
