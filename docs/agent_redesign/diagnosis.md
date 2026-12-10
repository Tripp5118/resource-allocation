# What drives Agentic-RA's commits (2026-12-09)

Data: the 428 saved decisions in `results/dev_agent`, `dev_agent_full` (system prompt v1), `dev_agent_v2`, `dev_agent_v3` (SYN-HARD_BUDGET seeds 391-393), `council_e2_smoke` (SYN-HARD_BUDGET 391-393) and `council_e1` (Magnets-BUDGET 341, 6484, 12552, 16706, 22071). The last two ran under `prompts/council_facts.md`, so their 200 decisions are the ones that matter now. Model: router `auto` (gpt-5.6-luna). Scripts and outputs are in this folder:
- `diagnose_logs.py` reads the logs and writes `decisions.csv` (one row per decision, with the state numbers parsed from the prompt) and `prompt_sections.csv`.
- `order_replay.py` ran the replay test and wrote `order_replay.csv`.

## 1. What the saved runs committed

In every saved run the option rows were always shown in the same order, so row 0 was 2 qEHVI + 0 IVR, row 1 was 1+1 and row 2 was 0+2. The logs therefore can't separate the effect of row position from the effect of content. The replay in section 2 does that.

| system prompt | row 0 (2+0) | row 1 (1+1) | row 2 (0+2) | custom ids | n |
|---|---|---|---|---|---|
| v1 | 21 | 49 | 0 | 8 | 78 |
| v2 | 13 | 62 | 0 | 0 | 75 |
| v3 | 33 | 41 | 0 | 1 | 75 |
| council_facts | 20 | 146 | 2 | 32 | 200 |
| all | 87 | 298 | 2 | 41 | 428 |

Of the 41 custom batches, 39 had one IVR point. In content terms, council_facts commits contained at least one IVR point 89% of the time. The 0+2 batch was committed 2 times out of 428.

**What the choice tracks.** For each prompt version I fitted a logistic regression of "batch has at least one IVR point" and scored it with leave-one-campaign-out accuracy. The base rate is the accuracy of always predicting the more common answer.

| predictors | v1 | v2 | v3 | council_facts |
|---|---|---|---|---|
| base rate | 0.73 | 0.83 | 0.56 | 0.89 |
| clock (evaluations-left fraction, iteration) | 0.82 | 0.92 | 0.69 | 0.89 |
| previous iteration's choice | 0.72 | 0.90 | 0.65 | 0.89 |
| option numbers (log ratio of 1+1 to 2+0 variance reduction, 2+0 to 1+1 EHVI, 0+2 to 2+0 variance reduction) | 0.74 | 0.84 | 0.64 | 0.89 |
| GP state (mean pool std, last surprise, HV change %) | 0.81 | 0.89 | 0.78 | 0.89 |
| all of the above | 0.84 | 0.90 | 0.78 | 0.88 |

- Under council_facts, no predictor does better than always answering "1+1". The choice barely varies, so there is little left to explain.
- The 22 council_facts commits with no IVR point came late in the campaign: median iteration 19 with 15% of evaluations left, against iteration 12 and 72% left for the 176 one-IVR commits. They also followed a low last surprise (median 0.10 against 0.93).
- The option numbers point the wrong way. Switching from 2+0 to 1+1 would have gained more variance reduction at the 2+0 commits (log ratio 1.13) than at the 1+1 commits (0.87). The variance-reduction figures the agent quotes in its rationales did not decide the choice.
- The choice persists from one iteration to the next. It matched the previous iteration's choice 85% of the time under council_facts (81% across all runs). When the previous note mentioned a mixed or 1+1 batch, the agent committed 1+1 85% of the time (n 330). When it did not, it committed 1+1 49% of the time (n 80).

## 2. Replay: change only the row order and numbering

I took 25 saved trip-1 prompts from the council_facts runs: 20 logged 1+1 commits, 4 per 5-iteration bin, plus 5 logged 2+0 commits at iterations 7-25. Each prompt was re-sent with the system prompt as run (`../resource-allocation/prompts/council_facts.md` plus the problem text), commit forced on the first round trip and the last note left as logged. The five versions of each prompt:

- `orig`: as logged.
- `orig_repeat`: the same prompt again, to measure how often the answer changes when nothing changes.
- `perm_keep`: rows rotated to 0+2, 2+0, 1+1 or 1+1, 0+2, 2+0, each keeping its logged "Option k" number. 1+1 is never the middle row.
- `perm_renumber`: the same rotation, renumbered 0, 1, 2 from top to bottom.
- `renumber_only`: logged order with the numbers reversed, so 2+0 is "Option 2" and 0+2 is "Option 0".

125 router calls, 0 errors, 1 custom commit.

| version | 2+0 | 1+1 | 0+2 | changed from `orig` |
|---|---|---|---|---|
| orig | 6 | 18 | 1 | - |
| orig_repeat | 6 | 17 | 2 | 3/25 (12%) |
| perm_keep | 8 | 15 | 2 | 5/25 (20%) |
| perm_renumber | 7 | 17 | 1 | 1/25 (4%) |
| renumber_only | 5 | 20 | 0 | 6/25 (24%) |

- **Share of decisions that flip with order or numbering alone: 4-24% depending on the change, against 12% when the same prompt is sent twice.** Averaged over all pairs of differently displayed versions, two versions disagree on 19% of states, about 7 points above repeat noise. With 25 states that gap is not distinguishable from zero.
- The agent follows the 1+1 content, not the middle row. When 1+1 moved to the bottom row it was still picked: the bottom row was chosen 13/25 times under `perm_keep` and 12/25 times under `perm_renumber`, against 1/25 under `orig`.
- All five versions agreed on 15 of 25 states. Among the 5 logged 2+0 states, the `orig` re-send already committed 1+1 in 1 of 5.
- The earlier council's probe (`../resource-allocation/docs/council/experiments/reorder_probe.csv`) found a strong middle-row effect, but it used the v3 system prompt: moving 1+1 out of the middle cut its picks from 45/75 to 25/75. Under council_facts that effect is gone. Order is no longer what decides; the decision is close to a fixed "1+1 unless late and nothing surprised me", carried forward by the agent's own note.

Limits: a single draw per version per state; commit forced on trip 1, whereas 59% of council_facts decisions committed on trip 1 without calling `score_batch` or `run_python`; one model.

## 3. Prompt length

Trip-1 user message, council_facts runs: 9,066 characters on average (6,307-10,872). Router-counted prompt tokens for trip 1, which include the system prompt and tool schemas: 6,608 on average, and 7,208 on Magnets (`council_e1`, 6,335-7,929). Every extra round trip re-sends the whole prompt plus the tool results, so total prompt tokens per Magnets decision average 10,992, with a median of 7,790 and a maximum of 25,881. The message grows over the campaign as history rows accumulate: on Magnets it goes from 8,114 characters at iteration 1 to 10,806 at iteration 25.

Share of the trip-1 user message, council_facts runs (Magnets mean characters in brackets):

| section | share |
|---|---|
| CANDIDATE SHORTLISTS: 24 rows of composition, mean and std | 51% (5,167) |
| HISTORY table | 16% (1,408) |
| PREPARED OPTIONS: 3 rows plus 6 point lines | 15% (1,508) |
| CAMPAIGN STATE | 6% (528) |
| WORKING DIRECTORY FILES description | 5% (456) |
| YOUR NOTE FROM LAST ITERATION | 4% (380) |
| REALIZED SO FAR | 3% (257) |

The system prompt (`council_facts.md`) is 1,093 tokens and the tool schemas are 409 tokens, both counted with tiktoken o200k_base. More than half of what the agent reads each iteration is the three shortlists. Its choice is a mixed batch most of the time, and it rarely composes custom batches from the shortlists (32 of 200).
