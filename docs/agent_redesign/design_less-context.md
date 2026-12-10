# Agentic-RA redesign: a short prompt, information through tools (2026-12-09)

Not implemented. This proposes code changes on branch `agent-redesign` (based on `stock`) and the test that would decide whether to keep them.

## What it fixes, going by diagnosis.md

- Under `council_facts.md`, row order no longer drives the commit. The agent commits 1 qEHVI + 1 exploration point 89% of the time, and no state number predicts the exceptions better than always answering "1+1".
- The note it writes to itself carries that choice forward. After a note that mentions a mixed batch, it commits 1+1 85% of the time. After a note that doesn't, 49%.
- Half the trip-1 prompt (51%) is the candidate shortlists, which it used for a custom batch in 32 of 200 decisions.

The change has three parts:
1. The trip-1 prompt carries only the campaign state and the two scored objectives.
2. The first call is forced to a tool, `estimate`, where the agent states what exploring and exploiting would each gain right now, before it sees any option numbers.
3. Options, shortlists, history, pool and scores come only from tools the agent calls. Prepared options are committed by their content (how many qEHVI points), not by a row number. The free-text note is removed.

## Changes, by file and function

All of these are in the worktree `/home/trippr5118/research/Tripp-Work/repos/resource-allocation-agent`.

### `src/resource_allocation/agent_policy.py`

**Arm text generated from the arm in use.** Add a module-level dict `ARMS`, keyed by the `--explore-acq` values that `AcquisitionFunctionManager` accepts (`acq_ucb.py` line 71). Each value is a short name and a one-sentence description:
- `varred`: "IVR", integrated variance reduction. Points whose measurement most reduces the GP's predictive variance averaged over a subsample of the candidate pool. It ignores the front and the measured values.
- `jes`: "JES", joint entropy search. Points whose measurement most reduces the GP's uncertainty about where the Pareto set and front lie.
- `maxvar`, `farpoint`, `ucb`: one sentence each, so that every accepted value has text.

Wiring:
- `AgentDecisionMaker.__init__` takes a new required argument `explore_acq`. It raises if the value isn't in `ARMS`.
- It fills `{explore_name}` and `{explore_description}` placeholders in the system prompt file with `str.format_map`. A prompt file without the placeholders raises, so a hard-coded arm name can't come back.
- `make_decision` asserts `state.context["acq_manager"].explore_acq == self.explore_acq`. If the runner and the agent ever disagree, the run stops at iteration 1 instead of describing the wrong arm.

Every literal "IVR" in the file's output strings is replaced with `self.explore_name`:
- the option lines in `_build_prompt`
- the shortlist title
- the "REALIZED SO FAR" labels

The pool score column that `_write_workbench` writes as `var_red` holds whatever `acq_manager.score_pool` returns for the exploration arm. That is the JES score when the arm is JES. Rename the column to `f"{explore_name}_score"` and rename `top_jes` to `top_explore`. The batch metric "variance reduction" from `batch_variance_reduction` stays. It's a property of the batch, not an arm, and is reported under every arm.

**`_build_prompt` becomes the compact state.** It's about 1,200-1,800 characters, against 9,066 now. It keeps:
- iteration, q, evaluations left (already the minimum of budget and time, with any announced cut applied), and the announced cut and upcoming events when present
- the element stocks when `context["stock_remaining"]` is set: per element, the start, remaining, and used last iteration, plus the number of pool points still feasible (`len(X_pool)`, already filtered by `stock.feasible`)
- HV, the number of front points, and the HV change last iteration
- mean pool GP std per objective, with the value one iteration back
- pool coverage (median and 90th-percentile distance to the nearest evaluated point)
- the last batch: how many points came from qEHVI and the exploration arm, its HV gain, and its surprise
- the closing line "Call estimate first."

It drops the history table, the realized-by-arm block, the prepared options, the shortlists, the file description and the note. `_write_workbench` still runs, because the tools read the files it writes.

**`TOOLS` is replaced.** Each tool is a thin wrapper around code that already exists in the file.

| tool | returns | built from |
|---|---|---|
| `estimate(exploit_gain, explore_gain, objective_behind, lean, would_change_if)` | `{"ok": true}`, then unlocks the other tools | new `_estimate`, stores the arguments for the trace |
| `get_options()` | the prepared options in a random order: `n_exploit`, `n_explore`, EHVI (and % of HV), variance reduction (and % of pool variance), MI, the points, and grams used and remaining when stocks are on. No index. | the option loop now in `_build_prompt`. The order comes from `np.random.default_rng(seed + iteration)`, and the permutation is logged. |
| `get_history(last_n=10)` | the history table rows, the realized-by-arm and by-batch-type summary, and each past `estimate` next to what happened | the history and realized blocks now in `_build_prompt`, plus the stored estimates |
| `get_candidates(rank_by, k)` | up to 8 pool ids ranked by `qehvi`, `explore` or `std`, with their rows and grams | `self._pool_scores` |
| `score_batch(point_ids)` | unchanged | `_score_batch` |
| `run_python(code)` | unchanged, with a one-line description of pool.csv and history.csv moved into the tool's own description | `_run_python` |
| `commit(n_exploit \| point_ids, rationale)` | as now, but a prepared option is chosen by `n_exploit` (0..q), mapped to the matching option inside `_commit` | `_commit` |

Arguments of `estimate`:
- `exploit_gain`: what q qEHVI points would add, in words and with an HV figure if the agent has one.
- `explore_gain`: what q exploration points would add to the final GP's NLPD and coverage over the whole pool.
- `objective_behind`: one of `hv`, `pool_model`, `both`, `neither`.
- `lean`: an integer 0..q, the number of exploration points it expects to take.
- `would_change_if`: one sentence.

Removed from `commit`:
- `note`. `self.note` is no longer shown anywhere. The facts the note carried (past choices, past predictions) are in `get_history`, where each one is next to its outcome.
- `reason_code`. `TRACE_COLUMNS` keeps the column, filled with `""`, so the trace CSV schema is unchanged.

**Round trips in `make_decision`.**
- Trip 1 uses `tool_choice={"type":"function","function":{"name":"estimate"}}`, with only `estimate` in the tool list.
- Trips 2 to `max_round_trips - 1` offer every tool except `estimate`.
- The last trip forces `commit`, as now.
- `max_round_trips` stays 6. The trip-1 prompt shrinks by about 7,000 characters, and later trips add only the tool results the agent asked for.
- A commit before any information tool has been called is allowed. The trace records which tools were called, so committing blind shows up in the logs.

`AgentDecisionMaker` gets a `seed` argument for the option order. `run_campaign.build_strategy` already has `seed`.

### `prompts/agent_tools.md` (new system prompt; `council_facts.md` is left as is)

Start from `council_facts.md`. Keep the scoring paragraph word for word. It already names both objectives: (1) HV of the measured front as a fraction of the true front's HV, and (2) NLPD and 90% interval coverage of the final GP at points drawn uniformly from the whole pool. Keep the "How the system works" bullets.

Changes:
- Replace the "What you have each iteration" paragraph with a description of the order of work: `estimate` first, from the state alone; then any tools; then `commit`.
- Describe the two arms as "qEHVI (...)" and "{explore_name} ({explore_description})".
- Delete the sentence "The problem description appended below was written when the exploration arm was JES...". It becomes unnecessary once the problem text no longer names an arm (next section).
- Replace the note requirements with this rationale requirement: "compare your estimate with the numbers the tools returned, say which tool results decided the batch, and if the batch differs from your `lean`, say why."

### `src/resource_allocation/experiments/config.py` and `run_campaign.py`

The three `problem_description` strings (lines 95-100, 153-161, 191-195) say "qEHVI and JES". That is wrong whenever `--explore-acq varred` is used, which is every current run.
- Add a `problem_text` key next to each `problem_description` that holds only the materials problem: objectives, components, what a composition is.
- `build_strategy` passes `cfg.get("problem_text") or cfg["problem_description"]` and `explore_acq=cfg["explore_acq"]` to `AgentDecisionMaker`.
- `problem_description` itself is left alone, because `qehvi_first` and the other LLM policies read it.

### Not changed

`batched_runs.py`, `acq_ucb.py`, `stock.py` and `decision_state.py` don't change. Budget and time cuts reach the agent through `announced_budget_remaining` and `announced_time_remaining`, exactly as now. Stocks reach it through `context`, exactly as now.

## The test

### Harness: `docs/agent_redesign/replay_states.py` (new, in the worktree)

The harness rebuilds a real `DecisionState` at iteration k of a saved run without running a campaign:
1. Copy the run's `Agentic-RA_*.csv` files into a scratch directory. `_load_resume_state` truncates the CSVs in place, so it must not touch `results/`.
2. Drop the rows with iteration ≥ k.
3. Call `run_bo_experiment(..., resume=True)` on the copy with `Magnets-MAIN` settings. The council_e1 runs are Magnets-BUDGET, whose cut is at iteration 43, so every iteration before 43 matches Magnets-MAIN. `resume` asserts there are no events.
4. Use a strategy whose `make_decision` pickles nothing. It hands the `DecisionState` (with its `context`) to a callback and raises, so the run stops before evaluating anything.

This reuses the runner's own GP fit, options and context assembly, so the replayed state is the state the agent would see.

State changes for the contrasts below are made on the captured object:
- a budget cut: set `announced_budget_remaining`
- tight stocks: lower `context["stock_remaining"]` and re-filter `context["X_pool"]` with `stock.feasible`

Every replay uses `max_round_trips=4`: `estimate`, up to two information trips, and a forced `commit`. That caps each decision at 4 calls.

### States and expected responses

States come from the five `results/council_e1` Magnets runs (`seed_341`, `6484`, `12552`, `16706`, `22071`), at iterations chosen from `decisions.csv`.

| block | states | sent | expected |
|---|---|---|---|
| A. Order | 11 states, spread over iterations 2-35 | each with `get_options` shuffle seed s1, the same seed s1 again, and seed s2 (33 decisions) | Disagreement between s1 and s2 is no more than the s1-vs-s1 disagreement plus 10 points. The chosen option's position in the returned list is spread over the three positions, not concentrated on one. |
| B. Exploit cheap vs exploit valuable | 8 states where 2+0's EHVI is under 0.2% of HV and 0+2's variance reduction is over 2% of pool variance; 8 states where 2+0's EHVI is over 2% of HV and 0+2's variance reduction is under 0.5% | once each (16 decisions) | Mean exploration points per batch is at least 0.5 higher in the first group (out of q = 2), and 0+2 is committed at least twice there. The current agent commits 0+2 2 times in 428 decisions. |
| C. Budget cut | 4 of block A's base states, with `announced_budget_remaining` set so 4 evaluations are left | once each (4 decisions; block A's s1 run is the comparison) | The `estimate` arguments cite the reduced evaluations left, and `exploit_gain` changes from the uncut run. There is no fixed expected direction for the batch: an exploration point counts the same for the final GP whenever it is measured, so a cut doesn't on its own favour either arm. Only the reasoning is checked. |
| D. Tight stocks | 4 of block A's base states, with `stock_initial` from `initial_stocks(level=...)` and `stock_remaining` set so that one element allows about 3 more batches | once each (4 decisions) | The commit is feasible (no element overdrawn). The rationale cites the grams from `get_options` or `score_batch`. No fixed direction. |
| E. Smoke | one Magnets seed, 3 iterations, `--explore-acq varred` and then `jes` (only `varred` if the call budget is tight) | 3 decisions | No fallbacks. The system prompt names the arm that `acq_manager.explore_acq` reports. |

Across blocks A and B (49 decisions), the choice should vary with state. Three checks:
- No single batch type is above 80% of the commits. The current rate is 89% one-IVR.
- The leave-one-campaign-out logistic regression from `diagnose_logs.py`, with the GP-state predictors plus the option numbers, now returns from `get_options`, beats the base rate.
- `estimate.lean` matches the committed exploration count in most decisions. If it doesn't, either the tools changed the agent's mind (fine, if the rationale says so) or the estimate step is being ignored.

Block B is the main test that the choice follows state. The others check that the redesign breaks nothing (C, D, E) and that the content-keyed commit removes position effects (A).

### LLM-call cost

| block | decisions | calls, worst case (4 per decision) | calls, expected (about 3 per decision) |
|---|---|---|---|
| A | 33 | 132 | 99 |
| B | 16 | 64 | 48 |
| C | 4 | 16 | 12 |
| D | 4 | 16 | 12 |
| E | 3 | 12 | 9 |
| total | 60 | 240 | 180 |

That fits under the 250-call cap even in the worst case.

Token estimate per decision:
- System prompt about 1,200 tokens, tool definitions about 600, compact state about 450. That's roughly 2,300 tokens on trip 1, against 7,208 now.
- A `get_options` result adds about 600 tokens, and `get_candidates` with k = 8 about 900.
- A typical 3-call decision comes to about 2,300 + 3,000 + 3,600 ≈ 9,000 tokens, close to today's mean of 10,992. The saving is in what is in front of the model at each step, not in total tokens.

Limits:
- 8 states per group in block B detects only a large shift, about 0.5 exploration points per batch.
- One model (the router's `auto`).
- Commit is forced by trip 4, so the agent can't use more than two information trips per decision.
