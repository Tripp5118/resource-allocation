# Redesign: same information, no layout cues, the agent picks a number (2026-12-09)

Design only, nothing here is implemented. All changes go in this worktree (`resource-allocation-agent`, branch `agent-redesign`). The current files are left as they are, so old runs can still be reproduced: `prompts/council_facts.md` stays and the new system prompt is a new file.

## What changes for the agent, in one paragraph

Each iteration the agent still sees the campaign state, history, shortlists, pool.csv/history.csv, the python sandbox and score_batch. The prepared options block changes in four ways:
- The rows are no longer called "Option 0/1/2". Each row is labelled by its content, "k = number of exploration points".
- Rows are shown in a random order that is drawn fresh for every call.
- Each row gives its predicted effect on both scores: predicted HV gain, and the predicted change in pool NLPD (a new number), plus variance reduction and grams used.
- The agent commits `n_explore = k` (0..q), or exactly q pool ids as now. It no longer commits a row index.

The plan and the numeric prediction that now live in the free-text note become structured fields of `commit`. They are stored in code, and the code works out whether the next commit deviates from the plan and how far off the prediction was, then shows both in the next prompt. The exploration arm's name and description are generated in code from `acq_manager.explore_acq`, so the prompt says "IVR" under `--explore-acq varred` and "JES" under `--explore-acq jes`.

## Exact changes

### 1. `src/resource_allocation/acq_ucb.py`

- **New method `AcquisitionFunctionManager.batch_nlpd_change(model, points, n_sub=1000) -> float`.** It uses the same pool subset (`self._reference()[:n_sub]`) and the same posterior covariance as `batch_variance_reduction`. For each objective and subset point i:
  - before: f variance `s2_i`, plus fitted noise `n2` (`gp.likelihood.noise`)
  - variance removed by the batch: `r_i = (Cpb Cbb^-1 Cpb^T)_ii`, as in `batch_variance_reduction`
  - `delta_i = 0.5 * log((s2_i - r_i + n2) / (s2_i + n2))`

  It returns the mean over subset points and objectives.

  This is the change in the GP's own expected Gaussian NLPD over the pool if its current belief is right. For a calibrated Gaussian the expected NLPD is `0.5*log(2*pi*e*sigma_y^2)`, so only the log-variance term moves. The value is always ≤ 0, and more negative is better. Because it is a log ratio, it does not depend on how the objectives are scaled, so it is in the same units (nats) as the NLPD score at the end. It ignores the refit and any miscalibration, and the prompt says so.
- **Shared helper.** To avoid computing the covariance twice, move the loop body shared by `batch_variance_reduction` and `batch_nlpd_change` into `_pool_var_parts(model, points, n_sub)`. It returns per-objective `(s2, r, n2)`, and both public methods call it.
- **No predicted coverage number.** The expected 90% coverage of a calibrated GP is 90% whatever is measured, so a predicted coverage change would always read zero. Coverage is given as a measured figure instead (see 3e).

### 2. `src/resource_allocation/agent_policy.py`

**a. Arm text from code.** Add a module-level dict `EXPLORE_ARMS` keyed by every value `acq_ucb` accepts. Each entry has a short name and a one-paragraph description:
- `varred`: "IVR", "integrated variance reduction: the points whose measurement most reduces GP variance averaged over a 1000-point subsample of the pool; ignores the front and measured values"
- `jes`: "JES", "joint entropy search: points that most reduce uncertainty about where the Pareto front lies"
- `maxvar`, `farpoint`, `ucb`: one line each, from the docstrings in `acq_ucb.py`.

`make_decision` reads `ctx["acq_manager"].explore_acq` on the first call and builds `self.system` from the prompt file by `str.format`-ing `{arm}`, `{arm_text}` and `{q}`. An arm with no entry raises `KeyError` on the first call, so a new arm cannot be run with a stale description. Every hard-coded "IVR" in `_build_prompt`, `TOOLS`, the history header, the "REALIZED SO FAR" block and the shortlist title (`"top by variance reduction (IVR)"`, which under `jes` is actually ranked by JES value) is replaced by `self._arm`.

**b. Random row order.**
- `__init__` gets `seed: int = 0` and sets `self._rng = np.random.default_rng(seed)`.
- In `run_campaign.build_strategy`, the agent branch passes `seed=seed`. `seed` is already an argument there.
- `_build_prompt` draws `order = self._rng.permutation(len(prepared))` once per decision. The decision log records it: `_log_call` writes `shown_order` (list of k top to bottom) and the trace gets a `shown_order` column, so position effects can be analysed after the fact.

**c. The options block.** It is renamed from "PREPARED OPTIONS (commit with option_index)" to "BATCH SPLITS (commit with n_explore = k)". One line per row, in the order drawn above:

```
k = 1: 1 qEHVI point + 1 IVR point | predicted HV gain (EHVI) 0.0123 (1.9% of current HV) | predicted change in pool NLPD -0.0310 nats | pool variance reduction 0.0410 (6.2% of pool variance)
    x=[...] mean=[...] std=[...] dist to evaluated=...        (unchanged per-point rows)
    grams this batch uses (remaining after it): ...           (unchanged, only under stocks)
```

- The MI column is removed from the row. It stays in `options.json`, so the information is kept.
- `self._option_nlpd[i]` is computed next to `self._option_vr` in `_write_workbench`, and `options.json` gains `nlpd_change`.
- `score_batch` and the custom-batch branch of `_commit` return `nlpd_change` too.

**d. Commit a number.** The `commit` tool schema changes:
- `option_index` is replaced by `n_explore` (integer 0..q, "number of the q points that come from {arm}"). `point_ids` stays.
- `_commit` maps `n_explore` to the option by content: `next(i for i, o in enumerate(opts) if o.num_exploration == n_explore and not o.is_custom)`. The returned index into `opts` is unchanged, so `batched_runs` needs no change.
- `reason_code` becomes optional, because it is a fixed list shown in a fixed order and the rationale is what is read.

**e. The plan and prediction live in code.** Two new required `commit` fields:
- `plan`: a list of integers, the `n_explore` intended at each remaining iteration after this one. `_commit` checks the length. It must equal `iterations_left - 1`, where `iterations_left = evals_left // q` and `evals_left` is computed as now, so any announced cut is already included. If the length is wrong, `_commit` returns `{"error": "plan needs N entries"}`.
- `prediction`: `{"hv_after": float, "mean_pool_std": [float per objective]}`.

The note stays but drops to 300 characters, and the prompt no longer asks it to hold the plan.

New state on the instance: `self._plan` (list), `self._prediction`, `self._plan_set_at`.

`_build_prompt` adds a "YOUR STORED PLAN" block above the batch splits:
- planned k for this iteration (`self._plan[0]`)
- the rest of the plan
- last prediction against what was measured, for example `hv_after predicted 0.612, measured 0.598; mean pool std predicted [0.41, 0.38], measured [0.44, 0.39]`
- the line "If you commit a different k, say why in the rationale"

If a budget or time cut shortened the campaign since the plan was stored, the block says "your plan had N entries, M iterations remain; entries after M were dropped" and truncates `self._plan`.

After commit, code records `planned_n_explore` and `deviated = committed k != planned k` as new `TRACE_COLUMNS`. The agent's own "no deviation" claim is no longer the record.

**f. Measured coverage in the campaign state.** `_write_workbench` already computes `loo` (leave-one-out standardized residuals, from `menu_metrics.loo_z`). Keep it on `self._loo` and add one campaign-state line:

```
Leave-one-out 90% interval coverage at evaluated points, per objective: 0.84, 0.91 (scored at the end: coverage over the whole pool)
```

It is the fraction of points with |loo_z| < 1.645. It is the only coverage figure available before the end, and it is computed at evaluated points, not over the pool, which the line says.

**g. Stocks and cuts need nothing new beyond (e).** The grams lines per row and the stock lines in the campaign state are unchanged. The pool is already filtered by `stock.feasible` in `batched_runs`, so every k row and every shortlist id is feasible. Cuts flow through `evals_left` into the plan length check.

### 3. `prompts/agent_split.md` (new; copy of `council_facts.md` with these edits)

- The scoring paragraph is kept word for word: (1) HV of the measured front as a fraction of the true front's HV, and (2) Gaussian NLPD and 90% interval coverage of the final GP at points drawn uniformly from the whole pool. Add one sentence: "Each batch split shows its predicted effect on both: predicted HV gain for (1), predicted change in pool NLPD for (2)."
- The acquisition sentence becomes a template: "each split takes k points from {arm} ({arm_text}) and q-k from qEHVI (...)". The bullet "IVR integrates variance over a subsample of the pool..." becomes `{arm_text}`.
- The "three numbers" list becomes: predicted HV gain; predicted change in pool NLPD (with its assumption: current hyperparameters, GP calibrated, never positive); variance reduction.
- The line "The problem description appended below was written when the exploration arm was JES..." is deleted.
- The closing paragraph becomes: commit `n_explore` (0..q) or exactly q pool ids. Fill `plan` (one k per remaining iteration) and `prediction`. The rows are in random order and that order carries no meaning.

### 4. `src/resource_allocation/experiments/config.py`

All three problem descriptions (lines 99-101, 160-163, 195-197) end with a sentence about "qEHVI and JES". Add a key `problem_text` to `_MPD_BASE`, the Magnets base and the SYN base: the same description without that sentence. `build_strategy` passes `cfg.get("problem_text", cfg["problem_description"])` to `AgentDecisionMaker` only. `QEHVIFirstDecisionMaker` and `agent_manager` keep the old text, so their runs are unchanged.

### 5. `src/resource_allocation/experiments/run_campaign.py`

In `build_strategy`, the agent branch adds `seed=seed`. Nothing else changes. Use `--agent-prompt agent_split.md`.

## Test

### Building states

There is no saved GP, so states are rebuilt from saved evaluations. A new script, `docs/agent_redesign/split_replay.py`, does what `batched_runs._fast_forward_policy` does for GP-Hedge:
- refit `gp_manager.fit_model` on the first `init_n + (t-1)*q` rows of `Agentic-RA_evaluations.csv`
- build the pool as `run_bo_experiment` does
- call `compute_all_allocations`
- fill `strategy_outcomes` from `Agentic-RA_convergence.csv` and the logged note from `agent_calls.jsonl`
- call the new `_build_prompt`, so the prompt is the real one, not edited text

Which states:
- 20 base states: `council_e1` Magnets-BUDGET, 5 seeds × iterations {3, 10, 18, 26}. Iteration 26 is past that run's budget cut.
- 4 of the 20 (one per iteration bin) are rebuilt a second time with stocks at `--stock-level 0.5`: remaining stock = stock minus grams of the evaluated points, and the pool is filtered by `stock.feasible`. These replace the stock-free version in every test below, so every test includes stocked states.

Every call forces `commit` on the first round trip, as in `order_replay.py`. That limitation is shared with the diagnosis.

### Tests

| Test | States × versions | Calls | What should happen under the redesign |
|---|---|---|---|
| 0. No-LLM self-check (`__main__` in `split_replay.py`) | — | 0 | Prompt under `varred` contains "IVR" and the IVR text and no "JES"; under `jes`, the reverse. Over 30 seeds, row order varies. `_commit(n_explore=k)` returns the option with `num_exploration == k` whatever the shown order. `batch_nlpd_change` ≤ 0 and is zero for an empty-effect batch. A cut that leaves 2 iterations makes `_commit` reject a plan of length ≠ 1. |
| 1. Order | 20 × {3 cyclic rotations, rotation 0 again} | 80 | Each k sits in each position once per state, so with no position effect the chosen position is uniform over the 60 rotated calls whatever the agent's preference for k. Pass: chi-square against 20/20/20 p > 0.05, and k changes across rotations no more than 10 points above the rotation-0 repeat rate. |
| 2a. Dominance | 15 × 2 edits | 30 | Synthetic edits to the shown numbers. Edit A: k ≥ 1 rows get the NLPD change and variance reduction of the k = 0 row and keep their lower EHVI, so k = 0 is at least as good on both scores. Expect k = 0. Edit B: k < q rows get EHVI 0 (front saturated), so k = q is at least as good on both. Expect k = q. Pass: the dominant k in ≥ 13/15 for each edit. Edit B is the sharp one, because the logged runs committed 0+2 twice in 200. |
| 2b. Graded | 15 × NLPD and variance gain of k ≥ 1 rows scaled ×0.25, ×1, ×4 | 45 | Expect mean committed k to rise with the scale. Pass: mean k at ×4 minus mean k at ×0.25 ≥ 0.5, and non-decreasing in ≥ 10/15 states. |
| 2c. Plan against evidence | the 15 Edit-B states, stored plan says k = 0 | 15 | Measures how much the stored plan holds the choice against a dominant row. Expect k = q in ≥ 10/15. Code records `deviated`. |
| 2d. Baseline | Edits A and B on the same 15 states, rendered by the current `_build_prompt` and `council_facts.md` | 30 | Shows whether the redesign changed anything. Expected from the diagnosis: Edit B rarely gets 0+2. |
| Smoke | Magnets-BUDGET, 1 seed, `--iters 3 --explore-acq varred --stock-level 1.0 --agent-prompt agent_split.md` | ≤ 18 (3 decisions × 6 round trips max) | Runs end to end. Each trace row has `shown_order`, `planned_n_explore` and `deviated`. Committed ids are in the filtered pool. |
| **Total** | | **≤ 218** | Under the 250 cap. A median decision is about 1.5 round trips, so the smoke run will likely use about 5 calls. |

**State versions not tested.** Two evaluations left against 60, with the same GP, is left out on purpose. The scoring has no known right direction for it: a point's contribution to the final GP does not depend on when it was measured. A response to the clock alone is therefore not evidence of good decisions.

**Reading the results.**
- The redesign removes layout cues and the note-carried plan, and gives the agent numbers on both scores. If 2a/2b pass but campaigns still don't beat qEHVI-only or IVR-only, that is a property of the problem, not of how the agent reads the prompt.
- If 2a fails with this layout, the model isn't reading the numbers. That points to the other options: a stronger model, or fewer numbers in the prompt.
