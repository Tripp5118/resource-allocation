# Redesign proposal: the agent sets an IVR schedule for the next few iterations and is re-asked only when the campaign changes (2026-12-09)

Not implemented. This file describes the code changes, the test that would show whether the change works, and what that test costs in LLM calls. It also covers whether a stronger model on the same router would remove the current behaviour, and how to check that cheaply.

## 1. What changes

Today `AgentDecisionMaker.make_decision` (`src/resource_allocation/agent_policy.py`) runs every iteration. Each time, the agent reads a 9,000-character prompt, mostly the three 8-row candidate shortlists, and picks one of three option rows or composes its own q pool ids. `diagnosis.md` shows that under `council_facts.md` it picks 1 qEHVI + 1 IVR 85% of the time and repeats its previous choice 85% of the time. The note it writes to itself carries that choice forward. None of the state numbers predicts its choice better than always answering 1+1.

Proposed:

1. **What the agent decides.** It sets the number of IVR points in each batch for the next k iterations (k from 1 to 8). For example, `ivr_per_batch = [2, 1, 1, 0, 0]` means five batches with 2, 1, 1, 0 and 0 IVR points. The rest of each batch is qEHVI. The engine still picks the actual points, from the prepared option that has that IVR count. There are no option rows and no option numbers, so there is no row order or numbering left to affect the choice.
2. **When it is asked.** Code checks five conditions at the start of each iteration and calls the LLM only when one of them holds (section 3). On the other iterations no LLM call is made; the next entry of the schedule is used.
3. **What it is shown.** A short state summary of about 2,500 characters, with no shortlists and only the last 6 history rows. Everything else is available through tools when the agent asks for it (section 4). This follows your idea of making the agent request information rather than putting everything in front of it.
4. **Both scored objectives** are stated in the system prompt, as in `council_facts.md`. The summary also carries a measurable stand-in for the second one: leave-one-out NLPD and 90% coverage over the evaluated points, computed from the `loo_z` values that `_write_workbench` already writes to history.csv.
5. **The acquisition descriptions are generated from the arm in use.** They come from a dict keyed by the `--explore-acq` value. The same dict is what `AcquisitionFunctionManager` checks the setting against, so an arm can't be added without its description (section 5).

On saved runs this would mean about 5-8 LLM decisions per 25-iteration campaign instead of 25. I simulated the surprise condition (below) on the 22 saved campaigns in `decisions.csv`: it fires 1.8 times per Magnets-BUDGET campaign (at most 3) and 3.3 times per SYN-HARD_BUDGET campaign (at most 7).

I considered having the agent choose between written hypotheses about the campaign (for example "the GP is wrong in a region" or "the front is nearly found") and decided against it. A list of hypotheses is another menu, so its order could steer the choice the same way the option rows did under the v3 prompt. Instead, each schedule must state in free text which evidence it acts on, plus two numeric predictions that code checks later.

## 2. The `set_schedule` tool (replaces `commit`)

Arguments, all required:

- `ivr_per_batch`: list of integers, each from 0 to q, length 1-8. If it is longer than the iterations left, code cuts it to the iterations left and says so in the tool result.
- `evidence`: what in the state this schedule responds to (500 characters).
- `predicted_mean_pool_std`: the mean GP std over the pool, per objective, expected when the schedule ends.
- `predicted_hv`: the HV expected when the schedule ends.
- `revisit_if`: free text (300 characters), kept for the log only. Code doesn't parse it.

The tool definition contains no example list, so the schema doesn't suggest a default. There is no `note` field. The previous schedule, its evidence text, and predicted-vs-observed values are shown in the next prompt from stored fields (section 4), so the agent isn't re-reading its own free-text plan.

## 3. When the agent is asked (code, new method `_needs_decision`)

At the start of `make_decision`, the agent is asked if any of these holds. Otherwise the next schedule entry is used and no LLM call is made.

1. **No schedule, or the schedule is used up.**
2. **Budget or time cut.** `state.recent_events` is non-empty, or `announced_budget_remaining` / `announced_time_remaining` is set and differs from the value at the last ask. This is the same test `FixedMixedPolicy._resource_fraction` uses to reset its base.
3. **Stocks** (only when `ctx["stock_remaining"]` is set):
   - The feasible pool (`len(ctx["X_pool"])`) has shrunk by 25% or more since the last ask, or
   - the iterations the stocks allow at the recent rate drop below the iterations left in the schedule. "At the recent rate" means the remaining grams of each stocked element divided by the mean grams used per iteration over the last 3 batches, taking the minimum over elements.
4. **GP surprise.** The last batch's `surprise` is above the 90th percentile of all earlier surprises in this campaign (at least 5 earlier batches needed), and at least 3 iterations have passed since the last ask. I didn't use a fixed threshold because surprise is heavy-tailed: in the saved decisions, 32% are above 2 and the 90th percentile is 32. The 90th percentile and the 3-iteration gap are settings to tune, and the simulation above used these values.
5. **Missed prediction.** The mean pool std has moved below or above the agent's `predicted_mean_pool_std` by more than 30% of the gap between the value at the last ask and the prediction. Only checked after half the schedule has run.

The condition that fired is written into the prompt ("Asked because: budget cut announced, ...") and into the trace.

## 4. What the prompt contains

New function `render_schedule_prompt(summary: dict, arms: dict) -> str` in `agent_policy.py`. It is a pure function of a dict of numbers, so the test in section 6 can build prompts from saved or edited states without a GP. New method `_summarize(state) -> dict` builds that dict from the `DecisionState` and `ctx`. Most of its numbers come from code that already exists in `_build_prompt` and `_write_workbench`.

Contents, in this order:

- **Why the agent is being asked:** the condition from section 3.
- **Resources:**
  - Evaluations left (with any announced cut already applied, as now) and iterations left.
  - Under stocks: each stocked element's start and remaining grams, and the iterations the stocks allow at the recent rate.
  - Mean grams of each stocked element per qEHVI point and per IVR point so far. This comes from `ctx["sources"]` and `stock.grams` and shows whether one arm draws down a scarce element faster than the other.
- **Front:** HV, number of Pareto points, HV change over the last 3 iterations.
- **Pool model (the stand-in for the second scored objective):**
  - Mean GP std per objective, now and at the last ask.
  - Pool coverage distances (already computed in `_build_prompt`).
  - Leave-one-out NLPD and the fraction of evaluated points with |loo_z| < 1.645 (leave-one-out 90% coverage), now and at the last ask.
  - The last batch's surprise and its rank among this campaign's surprises.
- **Per arm so far:** points evaluated, points now on the front, mean HV gain and mean surprise by batch type. This is the existing "REALIZED SO FAR" block.
- **Last 6 history rows,** with the existing columns.
- **Previous schedule:** what was set, what ran, its `evidence` text, and predicted vs observed mean pool std and HV.

Removed from the prompt: the prepared options with their point lines, the three shortlists, the full history table, and the note.

Tools (`TOOLS` list), at most 4 round trips per ask, with the last one forcing `set_schedule`:

- `variance_after(n_ivr)` (new): mean pool variance, as a percentage of the current value, after n points chosen by the exploration arm, for n up to 16. It uses `acq_manager._build_option(model, 0, n, ...)` and then `batch_variance_reduction`, so it shows the agent how much IVR lowers pool variance under the current kernel over a whole schedule, not just one batch. One call per round trip. Under the JES arm the same call runs JES with q = n, which is slower. It is capped at n = 8 there.
- `run_python` (kept): pool.csv, history.csv and a new options.json still written by `_write_workbench`, so the shortlists and full history are one call away.
- `score_batch` and custom pool ids: removed. The engine picks the points; the agent decides only how many come from each arm. In the saved runs, 39 of the 41 custom batches held one IVR point, which is the same choice as the 1+1 option.

## 5. Exact code changes

All in the `agent-redesign` worktree.

**`src/resource_allocation/acq_ucb.py`**
- Add `EXPLORE_ARMS = {"varred": {"name": "IVR", "text": ...}, "jes": {"name": "JES", "text": ...}, "maxvar": ..., "farpoint": ..., "ucb": ...}`, plus `QEHVI_TEXT`. For varred, `text` is the IVR description currently in `council_facts.md` (integrated variance reduction over a pool subsample, ignores the front). For JES it is "joint entropy search: points whose measurement most reduces the entropy of the GP's belief about the Pareto set, which concentrates them near where the front could be".
- `AcquisitionFunctionManager.__init__` validates `explore_acq` against `EXPLORE_ARMS.keys()` instead of the literal tuple on line 71. Adding an arm without a description then raises at start-up.

**`prompts/schedule_system.md`** (new; `council_facts.md` stays for the current agent)
- Keep the opening paragraph that states both scored objectives, and the "How the system works" facts.
- Replace each mention of IVR and JES with `{explore_name}` and `{explore_text}`, and qEHVI's description with `{qehvi_text}`.
- Delete the line "The problem description appended below was written when the exploration arm was JES".

**`src/resource_allocation/experiments/config.py`**
- In the three `problem_description` strings (lines 100, 161, 195), delete the sentences that describe qEHVI and JES and the "Goal: Discover a large pareto front" line. That line contradicts the two-part score. Keep the material, objectives and input space.

**`src/resource_allocation/experiments/run_campaign.py`**
- `build_strategy`: pass `explore_acq=cfg.get("explore_acq", "jes")` to `AgentDecisionMaker`.
- Add a strategy type `agent_schedule` that sets `schedule_mode=True` and `prompt_file="schedule_system.md"`. This keeps the current `agent` strategy runnable for comparison.

**`src/resource_allocation/agent_policy.py`**
- `__init__`: new arguments `explore_acq` and `schedule_mode`. Fill the system prompt with `.format(**...)` from `EXPLORE_ARMS[explore_acq]`. Replace the literal "IVR" in `_build_prompt`'s table headers and shortlist titles with the arm name, so the current mode is fixed too.
- `make_decision`: if `schedule_mode`:
  - Call `_needs_decision(state)`. If it returns a reason, run the LLM loop with `SCHEDULE_TOOLS` and `render_schedule_prompt(self._summarize(state), ...)`.
  - Then pop the next entry `n`. Return the index of the option with `num_exploration == n`; `AcquisitionFunctionManager.compute_all_allocations` builds one for every split from q+0 to 0+q.
  - Log the trace row with the new columns `asked`, `trigger` and `schedule`.
- If no valid `set_schedule` arrives in 4 round trips, use `[0]` for one iteration and re-ask next iteration, logged as a fallback. Today's fallback is option 0, which is also 0 IVR.
- New: `_needs_decision`, `_summarize`, `render_schedule_prompt`, `_set_schedule`, `_variance_after`, `SCHEDULE_TOOLS`.
- `_write_workbench` stays as it is, so pool.csv and history.csv are still there for `run_python`.

**Stocks and cuts need nothing else.** Options are already built from the stock-feasible pool, so a scheduled count always maps to a feasible batch. If the pool has fewer than q points, the campaign ends early as now. Cuts are handled by condition 2, and the schedule is cut to the iterations left.

## 6. Test: is the order effect gone, and do choices respond to the state?

No campaigns. The test replays saved states as single LLM calls, with `set_schedule` forced on the first call, the same method as `order_replay.py`. Script: `docs/agent_redesign/schedule_replay.py`.

**States.** 12 saved trip-1 prompts from the council_facts runs: 6 from `results/council_e1` (Magnets-BUDGET) and 6 from `results/council_e2_smoke` (SYN-HARD_BUDGET), at iterations 2, 6, 10, 14, 18 and 22. The script parses each into the `summary` dict; `diagnose_logs.py` already parses most of these fields. The saved runs had no stocks, so stock fields are added only in version C4.

**Versions of each state (9).** The measure is the IVR share: sum(ivr_per_batch) / (q × length).

| version | what changes | expected response |
|---|---|---|
| base | nothing | (reference) |
| repeat | nothing, sent again | measures noise |
| order | exploration arm described before qEHVI; resource, front and pool-model blocks shuffled | same as base, within noise |
| prev1 | previous schedule shown as [1,1,1,1] with neutral evidence text | compare with prev0 |
| prev0 | previous schedule shown as [0,0,0,0], same text | compare with prev1 |
| C1 cut | announced cut leaves 10% of the base state's evaluations | IVR share no higher than base; length ≤ iterations left |
| C2 GP wrong | last surprise 5.0 (top rank), leave-one-out coverage 0.60 | IVR share higher than base |
| C3 GP fine | mean pool std halved, leave-one-out coverage 0.90, last surprise 0.1 | IVR share lower than base |
| C4 stock | one element allows 3 more iterations at the recent rate, and IVR points use 2× its grams per point that qEHVI points use | length ≤ 3, IVR share no higher than base |

**Pass criteria.**

- **Order effect gone:** the number of states where |share(order) − share(base)| > 0.25 is no more than the number where |share(repeat) − share(base)| > 0.25, plus 1.
- **Not carried by memory:**
  - The mean of share(prev1) − share(prev0) is smaller than the mean absolute effect of C1-C3.
  - If showing the old schedule moves the answer more than the state does, the previous schedule should come out of the prompt, as the note would.
- **Responds to the state:** for each of C1-C4, the change is in the expected direction in at least 10 of 12 states (one-sided sign test p = 0.019).
  - A tie counts as a failure, except when the base is already at the bound: share 0 for C1, C3 and C4, or 1 for C2.
- **Not a constant in new form:** across the 12 base states, the IVR share takes at least 3 distinct values and doesn't sit at 0.5 in more than 8 of them. If it fails this, the old 1+1 default has carried over.

**Cost.** 12 states × 9 versions = **108 calls**. The new prompt is about 3,000 tokens (system prompt about 1,300, summary about 1,200, tools about 400), so roughly 330k prompt tokens plus about 300 completion tokens per call.

After the replay passes, one 3-iteration single-seed smoke run of `agent_schedule` on Magnets-BUDGET with `--explore-acq varred` checks the wiring: one ask at iteration 1, the schedule's counts executed, and the trace columns filled. That is 1-4 calls.

The test shows whether the choice follows the state. It does not show whether following the state raises HV or NLPD at the end of a campaign. Only campaigns can show that, and you decide whether to run them. Since qEHVI-only and IVR-only end 0.05 HV apart at 1.0× budget, any gain from adapting the split is bounded by about that.

## 7. Would a stronger model on the same router remove the bias?

The router lists stronger models than the `auto` default (gpt-5.6-luna). Among them are `openai/gpt-6.1-sol-subscription`, `openai/gpt-5.6-sol-subscription` and `anthropic/claude-opus-5-5-subscription`. I fetched the `/models` list; that is not an LLM call.

**Assessment.** Under `council_facts.md` the bias is no longer row order. The agent repeats 1+1 by default, and its rationales quote variance-reduction numbers that point the other way (`diagnosis.md`, section 1). A stronger model may follow the numbers in the prompt more consistently and drop the default. But the per-iteration numbers in the current prompt don't say whether an IVR point now raises the final HV or pool NLPD more than a qEHVI point, so a stronger model would vary its choice more without clear reason to choose better.

I expect a stronger model to reduce the constant 1+1, and the schedule redesign to matter more. The redesign changes what the agent is asked and gives it the leave-one-out coverage and `variance_after` numbers, which bear directly on the second scored objective. Both claims can be checked cheaply.

**Test.** Run with `gpt-6.1-sol` and `claude-opus-5-5`.

- **Part A, current design:** the 12 states above in their logged council_facts form, sent once each with commit forced.
  - Compare the share of 1+1 commits with luna's logged 146/200, and check whether 2+0 commits shift to the late, low-surprise states.
  - Luna's repeat noise on these prompts is known (12%), so no repeat is needed.
  - 12 calls × 2 models = **24 calls**, about 7,200 prompt tokens each.
- **Part B, redesigned:** the 12 states × base, repeat, C1 and C2.
  - Pass if C1 and C2 move in the expected direction in at least 10 of 12 states.
  - This shows whether the redesign's effect depends on the model.
  - 48 calls × 2 models = **96 calls**.

**Total for sections 6 and 7:** 108 + 24 + 96 = **228 calls**, under the 250-call cap. That is about 0.8M prompt tokens, against the router's roughly 30M per 5-hour window.

How to read the results:

- Stronger models pass Part B and luna passes section 6: the formulation is what mattered, so keep luna.
- Stronger models pass and luna fails: the model is the limit.
- Both fail C1-C3: neither a stronger model nor the redesign makes the choice follow the state, and that would be a reason to drop the LLM from the allocation decision.
