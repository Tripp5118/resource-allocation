# Agentic-RA redesign: what I built and what the replays show (2026-12-10)

## Which design

I built a cut-down version of `design_debias-structure.md`, with two changes from `design_less-context.md`. I left out `design_decision-formulation.md`.

- **Kept from debias-structure.**
  - The option rows are named by content: "k = number of exploration points".
  - The rows are shown in a random order drawn on every call.
  - The agent commits `n_explore = k` or q pool ids, not a row number.
  - Each row shows predicted HV gain and a new number, the predicted change in pool NLPD. This puts both scores in front of the agent in their own units.
  - A leave-one-out 90% coverage line is added to the campaign state.
  - The arm's name and description are generated from code.
- **Taken from less-context.**
  - The three candidate shortlists are out of the prompt (they were 51% of it). They stay in `pool.csv`, which `run_python` can read.
  - The free-text note is gone. The diagnosis showed the note carried the 1+1 choice from one iteration to the next. In its place, `commit` takes a structured `prediction` (HV after the batch, mean pool std per objective). Code stores it and shows it next iteration next to what was measured.
- **Not built.**
  - The stored per-iteration `plan` from debias-structure. It would bring back the same carry-over the note had.
  - The forced `estimate` tool from less-context. It costs an extra round trip on every decision.
  - The schedule and re-ask triggers from decision-formulation. They change how often the LLM is called, so campaigns would no longer compare one-to-one with the other strategies. They also touch the most code, and there are 13 days left.

How the designs compared on each criterion:
- **Order invariance:** all three remove row numbers.
- **Responsiveness to state, and honesty about both objectives:** only debias-structure gives a number for the NLPD/coverage score, so it is the one these depend on.
- **Implementation size:** debias-structure plus the two cuts is about 250 lines in four source files.

## What changed (worktree `resource-allocation-agent`, branch `agent-redesign`)

- **`src/resource_allocation/acq_ucb.py`**
  - New dict `EXPLORE_ARMS`, giving each `--explore-acq` value a name and a one-line description. `AcquisitionFunctionManager` now validates `explore_acq` against these keys, so an arm with no description can't run.
  - New method `batch_nlpd_change(model, points)`. It returns the mean over the IVR pool subsample, averaged over objectives, of `0.5*log((s2 - r + noise)/(s2 + noise))`. That is the change in the GP's own pool NLPD if the GP is right and the hyperparameters don't change. It conditions on noisy observations, matching the final score, which uses `observation_noise=True`. The value is never positive.
- **`src/resource_allocation/agent_policy.py`**
  - `AgentDecisionMaker` gets `mode` (`"menu"` by default, or `"split"`), `explore_acq` and `seed`.
  - `mode="menu"` produces the same prompt as before. I checked this by rebuilding a logged state: the campaign-state and history text matched the logged prompt except a 4th-decimal GP std difference from the refit. The options block code is untouched.
  - `mode="split"`:
    - fills `{arm}` and `{arm_text}` in the system prompt from `EXPLORE_ARMS`;
    - stops the run at the first decision if the campaign's `acq_manager.explore_acq` differs from the arm the agent was built for;
    - uses the new prompt tail `_split_lines` and the new `split_tools(arm)` / `_commit_split`;
    - names the pool.csv score column after the arm (for example `IVR_score`);
    - writes a `shown_order` column to `agent_trace.csv`.
  - Custom-batch handling moved into `_add_custom`, which both commit paths share.
- **`prompts/agent_split.md`** (new). The scoring paragraph is word for word from `council_facts.md`, plus one sentence on which number serves which score. The arm text is templated. The line saying the problem text "was written when the arm was JES" is gone.
- **`src/resource_allocation/experiments/config.py`**: a `problem_text` key for the MP-D, Magnets and SYN bases. It keeps the objectives and drops the JES sentence and the "Goal: large Pareto front" line. `problem_description` is unchanged, so `qehvi_first` and the old agent runs read the same text as before.
- **`src/resource_allocation/experiments/run_campaign.py`**
  - New `--agent-mode {menu,split}`, default `menu`. Split mode loads `agent_split.md` and `problem_text`, and passes `explore_acq` and `seed` to the agent.
  - The `--explore-acq` choices now come from `EXPLORE_ARMS`.
- **`docs/agent_redesign/split_replay.py`** (new) rebuilds the 25 saved states that `order_replay.py` used and runs the tests below:
  - GP refit on the evaluations before that iteration; the rebuilt mean pool std matches the logged one to 1e-4.
  - The same pool draw as the run, and the option points from `Agentic-RA_options.csv`.
  - State numbers, history and the logged note parsed from the saved prompt.
  - Commit is forced on the first round trip, as in the diagnosis.
  - Results are in `split_order.csv`, `split_order2.csv` and `split_edit.csv`.

## Test results

LLM calls: 100 (order) + 50 (second order set) + 40 (edits) + 12 (smoke) = 202, under the 250 cap. There were no router errors, and every call returned a commit. The model is the router's `auto`, the same as the diagnosis.

Prompt size: the split-mode trip-1 user message averages 4,043 characters on these 25 states, against 9,066 for council_facts prompts in the diagnosis.

### (a) Order test, same 25 states

**Before** (diagnosis, menu prompt with council_facts):
- Re-sending the same prompt changed the committed k in 3/25 (12%).
- Reordering or renumbering the rows changed it in 4-24%. On average, two differently displayed versions disagreed on 19% of states.
- Committed k: 1+1 in 18/25.

**After** (split mode), each state shown in 5 of the 6 possible orders plus one repeat (150 calls):

| order shown (k top to bottom) | k = 0 | k = 1 | k = 2 |
|---|---|---|---|
| 0, 1, 2 | 1 | 24 | 0 |
| 0, 1, 2 again | 1 | 22 | 2 |
| 1, 2, 0 | 11 | 12 | 2 |
| 2, 0, 1 | 12 | 11 | 2 |
| 0, 2, 1 | 4 | 19 | 2 |
| 1, 0, 2 | 4 | 20 | 1 |

- **Repeat noise:** 4/25 (16%).
- **Disagreement between orders:** two different orders disagree on 38% of states on average (95 of 250 state-pairs). Among the four orders that are not 0,1,2 or 2,1,0, it is 37%.
- **Row position:** the screen position of the picked row is close to uniform over all five orders (39 / 44 / 42, chi-square p 0.86). The agent no longer favours the middle row.
- **What does change the choice:** the order as a whole. Shown in ascending order 0,1,2, k = 1 reads as "the balanced middle", and the agent took it in 24/25 states. In the other orders it took k = 0 in up to 12/25.
- **This fails the pass condition** (no more than 10 points above repeat noise). The order effect is larger than under the old prompt.
- **What it shows about the old runs:** the old prompt always showed 2+0, 1+1, 0+2, which is the ascending order. That fixed order hid this effect and pushed the agent toward 1+1.

### (b) Responsiveness to state

**Edited numbers, 10 of the states, each in both formats (40 calls).**
- Edit A gives every k ≥ 1 row the k = 0 row's NLPD change, variance reduction and MI, so k = 0 is at least as good on both scores.
- Edit B sets EHVI to 0 on the k = 0 and k = 1 rows, so k = 2 is at least as good on both scores.

| format | edit A, picked k = 0 | edit B, picked k = 2 |
|---|---|---|
| menu (council_facts, logged note) | 4/10 | 2/10 |
| split | 8/10 | 9/10 |

The split format reads the numbers. The old format mostly committed 1+1 even when another option was at least as good on both scores.

**Clock, unedited states.**
- In the four orders other than 0,1,2 and 2,1,0, mean k is 1.00 at iterations ≤ 12 and 0.57 after.
- In ascending order it is 1.00 and 0.93.
- So the state shows through when the ascending-order cue is absent. The late states are the ones that flip between k = 0 and k = 1 with the order.

### (c) Smoke run

Magnets-MAIN, seed 282, `--iters 3 --explore-acq varred --agent-mode split`, output in the session scratchpad.
- It ran end to end, with no fallbacks and every commit valid.
- The agent committed k = 1, then k = 2, then k = 1. Its rationale for k = 2 cited the predicted NLPD change and the last batch's surprise.
- It used 12 calls in 3 decisions, about 4 round trips each, because it called `run_python` and `score_batch` before committing. Trip 1 of iteration 1 alone was 15,680 prompt tokens summed over its round trips.

## What is still unknown

- **Whether any of this raises final HV or NLPD.** The replays only show that the choice follows the numbers when one option is at least as good on both scores. In real states neither option is, and there the choice still flips with display order on about a third of states. Only campaigns can say whether this helps. With qEHVI-only and IVR-only 0.05 HV apart at 1.0x budget, any gain over the better of them is bounded by roughly that.
- **Whether the predicted NLPD change is a useful guide.** It assumes the GP is calibrated. The council found every strategy's GP overconfident by a factor of 1.3-1.5 in sigma, so the number understates what exploration buys where the GP is wrong.
- **The descending order 2,1,0** was not tested.
- **Other models.** I used one model. I didn't test a stronger model through the router.
- **The note's removal in campaigns.** The replays used saved states with no stored prediction. How the agent uses its own stored prediction over a whole campaign is untested beyond the 3-iteration smoke run.

## What you need to decide before any LLM campaign

1. **The row order in live runs.**
   - (a) Keep a uniform random order. The order effect then becomes noise spread across states instead of a fixed push toward 1+1.
   - (b) Draw only from the four orders that are not 0,1,2 or 2,1,0. This removes the strongest skew (24/25 k = 1) at the cost of one line in `_split_lines`.
   - Either way, the agent's k on close calls depends on the order. That is a limit of this model on this decision, not something more prompt work is likely to fix.
2. **Whether split mode replaces the old format for the revision's Agentic-RA runs.** The old format stays selectable with `--agent-mode menu`, the default. If split mode is used, the paper should say the agent's prompt changed after the earlier runs.
3. **Whether an LLM campaign is worth running at all,** given the 0.05 HV bound above and that the replays show order-dependence on real trade-offs.
4. **If you run one:** the model, and the problems and seeds. Each split-mode decision averaged about 4 round trips in the smoke run, so a 25-iteration campaign is about 100 LLM calls per seed.

Nothing is pushed. No campaigns were launched beyond the 3-iteration smoke run.
