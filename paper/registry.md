# Registry of the revision: what was done, how, why, when and where (2026-12-12)

## 0. What this document is for and the rules it follows

A writer who has `paper/skeleton.md`, `paper/storyline.md` and `paper/writing_standard.md` still lacks the
facts: what was actually run, with which code, on which data, why, and what was tried and left out. This
document supplies them, so that a second writer can work without the conversation history and without asking.

Rules this document follows:

1. It stands alone. Nothing refers to a conversation. Every internal name is tied to its paper name once, in
   section 2, and the paper never uses the internal name.
2. Every fact names its source: a file, a script, a commit or a run folder. A writer who is pressed on a number
   can open the source.
3. Every fact carries a mark. **[checked]** means the file or code was read or the command was run on
   2026-12-12 while writing this document. **[note]** means it comes from a note or commit message written
   earlier and was not rechecked. **[unknown]** means nobody has established it. A writer must not turn a
   [note] or [unknown] item into a statement in the paper without checking it.
4. Final and outdated material are separated. Section 7 lists the only result folders the paper may cite.
   Section 11 lists what was tried and left out, with the reason. Section 12 lists sources that look usable
   and are wrong.
5. Reasons are given. Each change from the submitted manuscript says which referee comment or which result
   caused it.
6. Dates are absolute.
7. Numbers are not copied here in bulk. This document says where each number lives and gives a few headline
   values so a reader can tell they have the right file.
8. No credentials, keys, account numbers or machine addresses appear here.

Paths are relative to the main repository folder `resource-allocation` unless they start with `../`.

## 1. The paper

- Manuscript DD-ART-10-2026-000810, Digital Discovery. Title: "Agentic Resource Allocation for Batch
  Multi-Objective Bayesian Optimization in Autonomous Materials Discovery". Submitted 2026-10-02. [checked:
  `git log -- paper`]
- Source of the submitted manuscript: `paper/*.tex`. It has separate Results and Discussion sections. Only
  `paper/05_statements.tex` changed since submission (author contributions, 2026-12-10). [checked]
- Three referees, twelve comments. Comments and draft answers: `rebuttal/response_draft_2026-12-10.md`, which
  ends with a table mapping each comment to the revision. The folder `rebuttal/` is not tracked by git.
- Full text is due to the coauthors at midday on Monday 2026-12-14. The response to referees is due about
  2026-12-22. [note]
- The title stays. Mutual information is removed from the paper. The reason is in section 11.

## 2. Names: internal name, paper name

The full table with definitions is section 2 of `paper/skeleton.md`. Short form:

| Internal name | Paper name |
|---|---|
| qEHVI, qLogEHVI | optimizing acquisition function |
| IVR, varred | exploratory acquisition function (integrated variance reduction) |
| share, IVR share | balance between exploitation and exploration, as a percentage of exploration |
| k = 0, 1, 2; option; split | division of a batch |
| qEHVI (strategy) | exploitation only |
| IVR-only | exploration only |
| Random-12pct-IVR, Random-25pct-IVR, Random-50pct-IVR, Random-75pct-IVR | random allocation at 12, 25, 50, 75% exploration |
| Fixed-Mixed | exploration-first schedule |
| Exploit-First | exploitation-first schedule |
| Seq-22, early burst | initial-exploration schedule |
| Rule-Based | rule-based strategy |
| Rule-Based-replay | the rule-based strategy's decisions replayed from another seed |
| GP-Hedge | GP-Hedge |
| Agentic-RA | LLM agent |
| qEHVI-depletion | optimizing acquisition function weighted by the cost of depleting stock |
| JES-only | joint entropy search only |
| Magnets | Fe-Co-Ni problem |
| MP-D | refractory alloy problem |
| SYN-PEAKS | synthetic problem |
| GEN | generated problems |
| MAIN, BUDGET, DUAL | no event, budget cut, time cut followed by budget cut |
| HV, NLPD, cov90, speed | final hypervolume, negative log predictive density, coverage of the 90% interval, mean hypervolume over the campaign |
| test bed, branching | the test of whether the campaign state predicts the effect of a division |
| oracle | ground truth model, or the Pareto front of the full design space |

## 3. Timeline

| Date | What happened | Why | Source |
|---|---|---|---|
| 2026-10-02 | Manuscript submitted. It used batches of five, a multi-task Gaussian process, an upper-confidence-bound explorer with a distance bonus, mutual information, two LLM agents, two alloy problems. | | `paper/`, [checked] |
| 2026-11-25 | First reworked study ("v2"). Batches of two, 40 iterations, 5 initial points, one Gaussian process per objective, joint entropy search as the explorer, non-LLM strategies added, synthetic problems added. | Referee 3 asked for a smaller batch. Referees 1 and 2 asked for non-LLM adaptive baselines and questioned the explorer and mutual information. | commit 9d1c4466; `rebuttal/report_2026-11-29_methodology_and_results.md` [note] |
| 2026-12-01 | Second version ("v3"). Explorer changed to integrated variance reduction. Poster presented. | The explorer should target model accuracy over the whole design space, which is what the study measures. | memory note `project_revision_state.md` [note] |
| 2026-12-02 | A structured internal review of goal, metrics, agent prompt and explorer. It kept integrated variance reduction and the optimizing acquisition function, and found that an upper-confidence-bound explorer had the worst calibration. | To settle the design before large runs. | `docs/council/` (untracked) [note] |
| 2026-12-09 | Bug fixed: every seed had used the same initial design. All non-LLM runs were rerun ("v4"). | The bug made seeds less independent than reported. | commit 74ede9e5 [checked: commit exists] |
| 2026-12-09 | Element stock limits implemented on branch `stock`. The synthetic problem moved to its own five-component design space. | A screen of richer resource constraints found per-element stock the only one that separated strategies. Referee 1 asked for problems where allocation matters. | commits 62cb5385 to e581eb6e; `analysis/screen_inventory.py` [note] |
| 2026-12-10 | Controls added: random allocation at 12%, the rule-based strategy replayed from another seed, the exploitation-first schedule. | To test whether the rule-based strategy's result comes from its balance, and whether order matters at a fixed balance. | commits 4de50554, a23764e1 [checked: commits exist] |
| 2026-12-10 | Every division of the first three batches run on one seed per problem, each continued to the end. On the synthetic problem the branch with two exploration-only batches first ended far above exploitation only. That schedule was then run on 25 seeds. | To see whether early decisions change the end of a campaign. | commits 70a3c53f, d187d824, 8d4de701; `figures/v4/tree_d3.txt`, `figures/v4/burst_compare.txt` [checked: burst_compare read] |
| 2026-12-09 to 12-10 | LLM agent redesigned on branch `agent-redesign`: the agent commits a number of exploratory points from rows shown in random order. | The earlier agent followed the remaining budget and the order of the rows more than the campaign state. | commits 4b4e75e5, d5418cb4, e8b08edc [note] |
| 2026-12-10 to 12-11 | LLM runs. A first model's allowance ran out after partial runs. All 325 campaigns were run on Claude Sonnet 5.5, then the prompt was corrected and all 325 were rerun on Claude Opus 5.5. | Token availability for the first switch. The correction showed hypervolume in one unit and removed a predicted NLPD value from the prompt. | commits 3cddd579, 3f7d6451, a1812718; memory note [note for reasons; model checked in section 10] |
| 2026-12-10 to 12-11 | Searches for a feature of the campaign state that predicts when exploration pays: a LASSO regression on the main campaigns, then two wider searches. | The adaptive strategies showed no advantage, and the question became whether any signal exists. | commits 3ae4479d, 246de3dd, dddd2e54; `figures/v4/lasso_v4.txt`, `feature_search*.txt` [note] |
| 2026-12-11 | The test of predictability built, frozen before any result was looked at, run on 198 campaigns, then a decision rule derived from it was run as a strategy. | To measure the effect of a division from the same state directly, not across seeds. | commits e2413dc4, b0cf658d, 0129fc30, 032c255a; `docs/testbed_log.md` [checked] |
| 2026-12-12 | The same test with an upper-confidence-bound explorer, 192 campaigns. | To check the null result does not depend on the explorer. | commits 188dd052, a9b0f660; `docs/testbed_log.md` [checked] |
| 2026-12-12 | Writing standard, storyline, skeleton and this registry written. | | `paper/` [checked] |

## 4. The final experimental setup

Source for all of this: `../resource-allocation-stock/src/resource_allocation/experiments/config.py` and
`analysis/testbed.py` docstring. [checked] unless marked.

- Each campaign starts from 5 initial points and runs 40 iterations of 2 points, 85 evaluations in total.
- Each seed has its own initial design, shared by all strategies within that seed. Comparisons between
  strategies are paired by seed. 25 seeds per strategy and problem.
- Surrogate: one independent Gaussian process per objective (`SingleTaskGP`, BoTorch 0.17.2), refit by
  marginal likelihood at every iteration. Kernel and priors are written out in `docs/testbed_proof.md`
  section 1.
- Optimizing acquisition function: batch expected hypervolume improvement in logarithmic form. 256 Monte
  Carlo samples on the refractory alloy and synthetic problems, 128 on Fe-Co-Ni.
- Exploratory acquisition function: integrated variance reduction, chosen greedily. It scores a point by the
  reduction of predictive variance averaged over the candidate pool. It depends on measured values only
  through the fitted hyperparameters (`docs/testbed_proof.md` section 1, fact a).
- Candidate pool: 5,000 compositions drawn from the design space each iteration.
- At each iteration the code computes the batch for each of the three divisions, and the strategy picks one.
- Cost is 100 per point. The starting budget and time allow exactly the 40 iterations.
- Budget cut: at iteration 15 the budget is reduced so that 10 more iterations remain. Time cut followed by
  budget cut: at iteration 11 the time limit is reduced so that 17 iterations remain, and at iteration 16 the
  budget is reduced so that 8 remain. The same schedule on every problem. Events are announced one iteration
  ahead [note for the announcement]. The docstring at the top of `config.py` gives other iteration numbers
  and is out of date.
- Element stock limit: each sample is 10 g. The starting stock of an element is the level times 85 samples
  times the mean mass of that element per sample over the design space. Levels 1.0 and 1.25. A composition is
  removed from the pool when a batch of such compositions could overdraw a stock. A run ends early when two or
  fewer affordable candidates remain. Source: `../resource-allocation-stock/src/resource_allocation/stock.py`,
  commit 765ee4e9.
- Measured values are the ground truth model's output with no added noise. Observation noise was never part
  of the study and is out of scope. The Gaussian process still fits a noise term. [author, 2026-12-12; a text
  search of the campaign code agrees]

## 5. The problems

| Problem | Design space | Objectives | Ground truth | Source |
|---|---|---|---|---|
| Fe-Co-Ni | 15 listed elements, 9 active. Fe, Co, Ni sum to 90 to 100%. V, Mo, C, Nb, Ti, Si each up to 5% and together up to 10%. Step 2%. | Three: saturation magnetization (maximize), log coercivity (minimize), log hardness (maximize). | Random forest model, `ground_truth_models/FeCoNiVMoCrCuMnCWTaNbAlTiSi-Magnets/`. | config.py [checked] |
| Refractory alloy | Ti, V, Nb, Mo, Hf, Ta, W with per-element bounds, step 5%. 9,454 compositions [note]. | Two: melting point (maximize), density (minimize). | Random forest model, `ground_truth_models/TiVNbMoHfTaW-MeltingVsDensity/`. | config.py [checked] |
| Synthetic | Five unnamed components, each 0 to 100%, step 5%. 10,626 compositions [note]. | Two, both maximized. | `SimplexBumps("peaks")` in `synthetic.py`: a linear plus quadratic base, with three narrow peaks (width 0.05, height 0.5) on both objectives placed where the lifted value is non-dominated, each over a low wide foothill (width 0.15, height 0.1). The peak width is just under the grid spacing. Each peak is worth 2 to 25% of the true hypervolume. | synthetic.py [checked] |
| Generated | Random problems from `make_generated` in `analysis/testbed.py`, 60 instances. Used only in the test of predictability. | | | testbed.py [note] |

The problem description in `config.py` for the synthetic problems still mentions joint entropy search. The
per-iteration prompt the LLM agent received in a final synthetic run does not contain it [checked: first
record of one `agent_calls.jsonl` in `results/v4_agent_opus/SYN-PEAKS_MAIN`]. That record does not include the
system prompt, so the system prompt's text is still to be confirmed before the appendix prints it.

Checks of the Fe-Co-Ni ground truth model on held-out compositions (referee 2, comment 4): the script is
`ground_truth_models/train_magnets_per_property.py`. Its numbers in `rebuttal/claims_registry.md` row C11
must be regenerated before use. [note]

## 6. The strategies

Code: `src/resource_allocation/fixed_policy.py` and `experiments/run_campaign.py` on branch `agent-redesign`
(folder `../resource-allocation-agent`), which contains the `stock` branch and defines every strategy. [checked] unless marked.

| Internal name | What it does | Realized exploration |
|---|---|---|
| qEHVI | Always both points optimizing. | 0% |
| IVR-only | Always both points exploratory. | 100% |
| Random-25pct-IVR, Random-75pct-IVR | Each point is exploratory with probability 25% or 75%, independently, seeded. | 24%, 76% |
| Random-50pct-IVR | One of the three divisions drawn uniformly each iteration, seeded. The 12, 25 and 75% strategies assign each point independently, so the two rules differ in how often a batch is mixed. Both give 50% on average. The author's decision on 2026-12-12: this is too small a detail for the paper, and the released code documents it. The schedules and the LLM agent, which reach 50% in three other ways, end at the same final hypervolume and NLPD on the alloy problems, so how the 50% is made up did not change the outcome there. | 48 to 52% |
| Random-12pct-IVR | Each point is exploratory with probability 12%, independently, seeded. Same rule as the 25% and 75% strategies. Defined in `run_campaign.py` on branch `agent-redesign`. [checked] | 11 to 13% |
| Fixed-Mixed | Both exploratory while more than 75% of budget or time remains, one of each down to 25%, both optimizing below 25%, and always both optimizing in the last 20%. After a cut it re-plans over what is left and never moves back a phase. | 50% without events |
| Exploit-First | The same schedule in reverse. Commit a23764e1, defined in `run_campaign.py` on branch `agent-redesign`. [checked] | 50% without events |
| Seq-22 | Two iterations with both points exploratory, then exploitation only. Commit f4b78b9c. | 5% |
| Rule-Based | Rules checked in order. After an iteration that used exploration: exploit. Fewer than 25 evaluations left: exploit. The last two exploitation-only iterations added no Pareto point: both exploratory. Hypervolume gained per added Pareto point fell three times in a row: one of each. Otherwise exploit. Thresholds are the same on every problem. | 5 to 12% |
| Rule-Based-replay | Plays the decision sequence the rule-based strategy produced on a different seed. | same as Rule-Based |
| GP-Hedge | Each division is credited with the percent hypervolume gain the model predicts for its points. A division is drawn from a softmax of cumulative credit, eta = 1. After Hoffman, Brochu and de Freitas (2011). | 4 to 12% |
| JES-only | Both points from joint entropy search. Not a balance between the two acquisition functions of the paper. Run only on the problems without events. | |
| qEHVI-depletion | Both points optimizing, each chosen by the hypervolume it adds divided by a cost that rises as an element's stock runs down. Only under stock limits. | 0% |
| Agentic-RA | The LLM agent, section 10. | 45 to 57% |

## 7. Final result sets. Only these may be cited.

Each folder holds one subfolder per problem, seed and strategy with `*_evaluations.csv` (every evaluated
point), `*_convergence.csv` (one row per iteration) and `*_metadata.json`. `final_metrics.csv` at the top of
each folder holds the outcome of every run and is the file the analysis scripts read. [checked: folders and
files exist, run counts counted on 2026-12-12]

| Folder | Runs | Contents | Ran on | Code branch | Task list |
|---|---|---|---|---|---|
| `results/v4` | 1,475 | Nine strategies (see section 6, without the controls) on Fe-Co-Ni, refractory alloy (each with no event, budget cut, time and budget cut) and synthetic (no event). 25 seeds. JES-only on the three no-event problems only. | Grace for Fe-Co-Ni, the three DGX Spark machines for the rest [note] | `revision` with the `stock` source [note] | `hpc/v4/` |
| `results/v4_controls` | 375 | Random-12pct-IVR, Rule-Based-replay, Exploit-First. | Grace [note] | `revision` [note] | [unknown] |
| `results/burst22` | 75 | Seq-22 on the three no-event problems. | [unknown] | `revision` [note] | [unknown] |
| `../resource-allocation-stock/results/stock_1.0`, `stock_1.25` | 10 strategies, 3 problems, 25 seeds each | Non-LLM strategies under element stock limits. | Sparks for seeds 1 to 10, Grace for 11 to 25 [note] | `stock`, tip 0c1acb8c | `../resource-allocation-stock/hpc/stock/` |
| `results/v4_agent_opus` | 175 | LLM agent on the seven problem settings. | Sparks | `agent-redesign`, tip 3f7d6451 | `hpc/opus_tasks.txt` |
| `results/stock_1.0_opus`, `results/stock_1.25_opus` | 75 each | LLM agent under stock limits. | Sparks | `agent-redesign` | `hpc/opus_tasks.txt` |
| `results/testbed/main`, `fixed`, `policy` | 198, 690, 378 pickles | The test of predictability with integrated variance reduction, section 9. | Grace | `revision`, frozen commit in `docs/testbed_log.md` | in the log |
| `results/testbed/ucb` | 192 plus 300 fixed-balance | The same with an upper-confidence-bound explorer. | Grace, fixed-balance runs local | `revision` | in the log |

The local folders `results/stock_1.0` and `results/stock_1.25` also exist and hold copies of some non-LLM
runs. The analysis scripts read the non-LLM stock runs from the `../resource-allocation-stock` folder and keep
only the agent from the local ones. Cite the stock worktree for non-LLM stock runs.

An example run command, from `hpc/opus_tasks.txt`: problem, seed, strategy, output folder, then
`--explore-acq varred --agent-mode split`. Stock runs add `--stock-level 1.0`.

## 8. Outcome measures and where the numbers are

- The convergence log of a run is written before each iteration's batch is evaluated, so its last row leaves
  out the final batch. Final values therefore come from `analysis/final_metrics.py`, which refits the model on
  all 85 points and scores it with the same ground truth, normalization, reference point and test set as the
  run. Output: `final_metrics.csv` in each result folder. [checked: script docstring]
- Final hypervolume: hypervolume of the measured Pareto front divided by that of the full design space.
- NLPD and coverage of the 90% interval: of the refit model against the ground truth over the test set.
- Mean hypervolume over the campaign: the mean of the logged hypervolume ratio over iterations, from the
  convergence log. Secondary. Its correlation with final hypervolume across the six fixed balances is 0.97,
  0.99 and 0.67 on the three problems.
- Under stock limits a run can end early, and its outcome is over what it evaluated.

| Numbers | File | Script |
|---|---|---|
| Fixed balances, schedules, rule-based, GP-Hedge, stock tables, mutual information against NLPD | `figures/v4/claims_numbers.md`, sections C1 to C7 | `analysis/claims.py` |
| LLM agent against every other strategy, paired by seed, all settings | `figures/v4/agent_compare_opus.txt`, per run `figures/v4/agent_runs_opus.csv` | `analysis/agent_compare.py _opus` |
| Initial-exploration schedule against the others | `figures/v4/burst_compare.txt` | `analysis/burst_compare.py` |
| Paired steps between balances, per-problem gain of one better decision, agent's exploration by quarter | `figures/v4/storyline_checks.txt` | `analysis/storyline_checks.py` |
| The test of predictability | `figures/testbed/search.txt`, `figures/testbed/secondary/`, `figures/testbed/t10.txt`, `figures/testbed/ucb/` | `analysis/testbed_search.py`, `analysis/testbed_tests.py` |

Headline values, to confirm the right file is open. Fe-Co-Ni, no event: exploitation only ends at final
hypervolume 0.859 and NLPD 0.842. Random allocation at 25% ends at 0.858 and 0.620. Exploration only ends at
0.775 and 0.381. The LLM agent ends at 0.855 and 0.517 with 49% exploration.

To regenerate everything in the first row:
`PYTHONPATH=../resource-allocation-stock/src .venv/bin/python analysis/final_metrics.py <folder>` for a
changed folder, then `.venv/bin/python analysis/claims.py`.

## 9. The test of whether the campaign state predicts the effect of a division

Sources: `docs/testbed_log.md` (every check, expected result and outcome), `docs/testbed_proof.md` (the
argument and the measured tables), `analysis/testbed.py` (the simulator and `features()`),
`analysis/testbed_search.py` (the search, frozen). [checked: log and proof read in part on 2026-12-12]

- What it is. A campaign with the paper's model and acquisition code, with the ground truth precomputed on a
  fixed pool. Each run follows a fixed balance drawn from 0, 25, 50, 75, 100%. At every iteration all three
  divisions are evaluated from the same state for one batch. At chosen iterations (2, 8, 16, 26) every
  division is also continued to the end with the same later decisions, so the final outcome of each division
  from one state is known. One extra continuation repeats the run's own division with different random
  numbers, which measures the spread no decision controls.
- Runs. 198 campaigns: 60 generated problems with 3 seeds each, and the three paper problems with 6 seeds
  each. 690 fixed-balance campaigns. All on Grace, 492 core-hours including the rule test.
- Differences from the main campaigns, by design: a fixed pool instead of a new draw each iteration, and
  evaluation by lookup.
- Checks before any result: the simulator reproduces the paper code's batches and outcomes exactly (T1),
  branches are reproducible (T2), no feature changes when the ground truth is replaced by random numbers
  (T4). The code was frozen and the commit recorded before results were looked at.
- Features. Every quantity computable from the evaluated data and the model, 82 base features, extended with
  histories, pairwise combinations and a second round of combinations: 884 single features and about 42,000
  candidates. The full list is in `features()` and the docstring of `testbed_search.py`. The supplementary
  information must print it. Writing that list is not yet done.
- Search. Correlation of each feature with the effect of a division, within problem instance, in two
  independent halves of the generated problems with the same sign required, compared with the level reached
  by 25 shuffles. A second analysis uses ranks. Gradient-boosted trees on single features, held out by
  instance, as a nonlinear check.
- Detection limit. Effects of known size are planted and passed through the same search. For the
  end-of-campaign hypervolume effect the rank analysis recovers 0.1 to 0.2 within-instance standard
  deviations. For end-of-campaign NLPD it recovers 0.2 to 0.4. The primary analysis has low power for NLPD,
  so the rank analysis carries the NLPD null result.
- Results. Features of the optimizing acquisition function's expected gain predict the hypervolume cost of
  an exploratory point in the next batch (rank correlation about -0.5 on generated problems, -0.16 to -0.31
  on the paper problems). The link fades at 2 and 4 batches and is gone at 9 batches and at the end. For NLPD
  and coverage nothing predicts the effect of a division at any distance. Choosing the division with the
  tree model loses to the best constant division at every distance.
- What one better decision could gain at the end, per problem: `figures/v4/storyline_checks.txt` section 2.
  This compares the three divisions tried at single states. It is not a bound over sequences of decisions.
- The rule test. A rule built from the best next-batch feature was run as a strategy on 33 problem units. It
  explored 77% of the time and did not beat the best fixed balance on any outcome.
- With an upper-confidence-bound explorer (β = 2): the same pattern. One caveat recorded in the log: the
  "instance level" block of the UCB output pairs UCB features with integrated-variance-reduction runs and is
  not valid. It is not used.

## 10. The LLM agent

- Model in every final run: Claude Opus 5.5. All 14,138 logged calls in `results/v4_agent_opus` and
  `results/stock_*_opus` were answered by `claude-opus-5-5`. [checked: `agent_logs/llm_provider.jsonl`]
- Runs: 325 campaigns, 25 seeds on seven problem settings and on three problems at two stock levels. No
  fallback to a default decision occurred. [checked: `figures/v4/agent_compare_opus.txt`]
- Mode: `--agent-mode split`. The agent is shown the candidate batch of each division in random order, with
  the predicted hypervolume gain and predicted variance reduction of each, and commits the number of
  exploratory points with a written reason. Prompt file: `../resource-allocation-agent/prompts/agent_split.md`
  [note: confirm this is the file the Opus runs loaded]. The prompt states facts about the system and gives
  no rule about when to explore.
- Per-run logs: `agent_logs/agent_trace.csv` (iteration, points of each kind, written reason, token counts),
  `agent_calls.jsonl` (full prompts and replies), `events.json`, `outcome_history.json`.
- Behaviour: 45 to 55% exploration in every quarter of the campaign on every problem, most often one point of
  each kind. `figures/v4/storyline_checks.txt` section 3. [checked]
- The numbers the prompt shows the agent were compared with what each batch then did:
  `figures/v4/prediction_check.txt`. [note]
- Earlier models, not in the paper. A GPT model on the router ran partial campaigns
  (`results/v4_agent_terra`, 13 runs) until the allowance ran out. Claude Sonnet 5.5 ran all 325
  (`results/v4_agent`, `figures/v4/agent_compare.txt`) on the prompt before the correction of 2026-12-11.
  These are outdated and must not be cited. The response letter explains the change of model.
- An analysis of the agent's written reasons has not been done.

## 11. What was tried and is not in the main text

| What | What it showed | Where | Status |
|---|---|---|---|
| Joint entropy search as the explorer ("v2", November) | Strategies with any exploration matched or beat exploitation only, and random selection matched the best strategy. Replaced by integrated variance reduction because the study measures model accuracy over the whole design space. | `results/v2`, `rebuttal/report_2026-11-29_methodology_and_results.md` | Outdated. Same-initial-design bug. |
| "v3", integrated variance reduction before the seed fix | Same conclusions as v4. | `results/v3`, `figures/v3_summary.txt` | Outdated. Same bug. |
| Joint entropy search only, in v4 | On Fe-Co-Ni close to exploitation only in hypervolume with a more accurate model. On the refractory alloy problem lower hypervolume. | `results/v4`, claims_numbers | Supplementary. Answers referee 1, comment 3. |
| Upper-confidence-bound explorer in campaigns | Slightly higher hypervolume on 10 seeds, worst calibration. Rejected as explorer. | `results/bench_ucb_*`, `results/council_ucb_front` | Not in paper. The test of predictability with this explorer is supplementary. |
| Mutual information | In the submitted paper it measured information gained. Across strategies more mutual information goes with a worse model, and within a strategy the sign is inconsistent. It is measured against the predicted Pareto set and falls as exploration rises. Removed. | claims_numbers C7 | Response letter and a supplementary note. |
| Synthetic problems on the refractory alloy grid (easy, hard) and a seven-component version of the peaks problem | Superseded by the five-component synthetic problem. | `results/v4_synpeaks_7comp`, `results/pilot_peaks*` | Not in paper. |
| Every division of the first three batches, one seed per problem | Early decisions spread final hypervolume widely on the synthetic problem and not on the refractory alloy problem. Led to the initial-exploration schedule. | `results/tree_d3`, `results/tree_d3_cont`, `figures/v4/tree_d3.txt` | Not in paper. One seed. |
| A change of target objectives during the campaign, screened on saved runs | Earlier exploration gave a better start on the new target only on Fe-Co-Ni. | `figures/v4/target_shift_screen.txt` | Not in paper. |
| Three campaigns sharing one budget, checked on saved runs | [note] commit 23ca8a4b. Result not reread. | | Not in paper. |
| Element prices as a constraint | Barely separated the acquisition functions. | `analysis/screen_other.py` | Not in paper. |
| The best strategy per seed chosen after the campaign | Gains 0.005 to 0.03 final hypervolume on the alloy problems and 0.12 on the synthetic problem over the best single strategy. | claims_numbers C5 | Supplementary. |
| LLM agent variants: a stored plan, a forecast of final outcomes, a plan that binds the decision | Development on `agent-redesign`. None was used for the final runs. | commits a7d1595e to 6ecd40bb | Not in paper. |
| A held-out set of problems for tuning the agent prompt | Development tool. | commits ddc87a4a, febd48a9 | Not in paper. |
| Earlier feature searches on the main campaigns | No observable feature, including three iterations of history, predicts when an exploratory point pays. | `figures/v4/lasso_v4.txt`, `feature_search.txt`, `feature_search_wide.txt` | Supplementary, as an independent search. |
| Replay tests of LLM consistency (order of rows, repeated sends, following edits) | Compared models before the full runs. | commits aebd4f2b to 15ec4280 | Not in paper. |

All pilot, check and outdated result folders, including the Sonnet runs (`v4_agent`, local `stock_1.0`,
`stock_1.25`), were moved to `results/_archive/` on 2026-12-12. Paths in this section that begin with
`results/` and are not in section 7 are now under `results/_archive/`, except `results/tree_d3_cont`. None is
cited. Superseded notes in `rebuttal/` are in `rebuttal/archive/`, and old run logs in
`logs/archive_2026-12-12/`.

## 12. Sources that look usable and are wrong

1. `rebuttal/summary_figs/table.csv` and the figures beside it were built from the Sonnet runs until
   2026-12-12. The script `analysis/summary_figures.py` now reads the final LLM runs and the table was
   regenerated. Any copy of those figures made before that date is wrong.
2. `figures/v4/agent_compare.txt` and `results/v4_agent` are the Sonnet runs on the earlier prompt.
3. The last row of any `*_convergence.csv` leaves out the final batch. Use `final_metrics.csv`.
4. The docstring at the top of `config.py` gives 100 iterations and other event iterations. The values in
   section 4 are from the code below it.
5. The strategy names and the reporting rules in the `write_tex` skill (Adaptive-β, Rule-Swap, mean ± SEM for
   every value, normalization constants) are from the submitted manuscript. `paper/writing_standard.md` and
   the name table in `paper/skeleton.md` replace them. Its punctuation and forbidden-word rules still apply.
6. The main folder has uncommitted changes in eleven files under `src/` of unknown origin. The final results
   were produced with the source on the `stock` and `agent-redesign` branches. Do not describe methods from
   the main folder's `src/` without comparing.
7. Notes in `rebuttal/` dated before 2026-12-11 (`results_summary.md`, `response_outline.md`,
   `coauthor_brief_2026-12-10.md` and others) judge strategies mostly on hypervolume and predate the final LLM
   runs and the test of predictability.
8. `rebuttal/lit_A_llm_agents.md`, `lit_B_nonllm_adaptive.md`, `lit_C_exploration_payback.md` were written by
   search agents. Their summaries of papers are unverified. One of them described the gain in Sinha and
   co-authors as small, which a reading of the paper did not support.
9. Any statement that a "perfect" or "best possible" choice was computed. Only the three divisions at single
   states were compared.
10. The draft answer to referee 3 saying there is no β to choose. The supplementary upper-confidence-bound
    test uses β = 2.

## 13. Literature: what has been read

| Paper | Read by a person or by this assistant directly | What may be said |
|---|---|---|
| Sinha and co-authors 2026, arXiv 2609.19550, constrained multi-objective optimization with a bandit and an LLM controller | Abstract, introduction, results, discussion. Not the methods, tables or supplement. | No fixed acquisition function does well on both feasible count and feasible hypervolume. The best one differs by problem. Two fixed choices found no feasible alloy in their alloy study. Both adaptive controllers stay near the best fixed choice on both measures and perform alike. Feasible points must be found before feasible hypervolume can grow. |
| Ngo and co-authors 2026, arXiv 2602.07904, an LLM selecting among twelve acquisition functions | Abstract, introduction, method, experimental setup, main results text, ablations, conclusion. | Single objective, one point per iteration, 50 problems, 10 seeds, performance as area under the simple regret curve. The LLM's area is 9.7% lower than the best fixed acquisition function's. A fixed acquisition function's rank ranges from 1st to 35th across problems. Random selection and alternating schedules do worse than the LLM. |
| Hoffman, Brochu and de Freitas 2011, arXiv 1009.5419, GP-Hedge | Abstract only. | That it is a portfolio of acquisition functions governed by a bandit. |
| De Ath and co-authors 2021, arXiv 1911.12809 | Abstract only. | That they conclude mostly greedy selection with occasional random exploration is most effective. The submitted introduction cites this paper for the opposite. |
| Gopen and Swan 1990, on scientific writing | In part. | Used for `paper/writing_standard.md`. |

Sinha and co-authors is not yet in the bibliography.

## 14. Where things ran

- Non-LLM campaigns and the test of predictability: the TAMU HPRC cluster Grace, CPU only, and three DGX
  Spark workstations.
- LLM campaigns: the Spark workstations only, through a local router to the model provider. Grace compute
  nodes cannot reach the router.
- Runs are deterministic: a repeated run with the same seed gives identical output (`claims_numbers.md` C5
  note; test T2 for the test bed).

## 15. Things nobody has established yet

1. (Resolved 2026-12-12: both are defined on branch `agent-redesign`.)
2. (Resolved 2026-12-12: no observation noise, by the author's statement.)
3. Which commit produced each result folder. It was not recorded at run time. `paper/nervous_system.md` lists
   every run with its command and a hash of its data, and describes the rerun check that would close this.
4. Which prompt file and problem description text the final LLM runs loaded. `agent_calls.jsonl` settles it.
5. The supplementary list of all features.
6. The analysis of the LLM agent's written reasons.
7. Current numbers for the Fe-Co-Ni ground truth checks.
8. Hoffman and De Ath beyond their abstracts.
