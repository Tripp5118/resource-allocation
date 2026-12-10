# Held-out benchmark for the agent prompt (frozen 2026-12-10)

- Problems: `BENCH-<draw>` in `src/resource_allocation/bench.py`: random 3-6 component simplex, random SimplexBumps landscape (easy/hard/peaks), random stock (none, 1.0x, 1.25x). 40 iterations, q = 2, 5 initial points, IVR as the exploration arm.
- Dev draws: 0-999, free to use. Baselines for dev draws 0-23 are precomputed in `bench/dev_base/`.
- Sealed test: `bench/sealed_test.sh <candidate worktree> Agentic-RA [args]` draws 24 fresh problems (draw >= 1,000,000) from /dev/urandom, runs the frozen baselines and the candidate, and scores with `bench/score.py`. Only the referee runs it.
- PASS rule: see the docstring of `bench/score.py`. Nobody may change bench/, bench.py, the scorer, or any src file other than `agent_policy.py` and `agent_features.py`; the sealed test refuses a candidate that does.
