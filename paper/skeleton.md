# Skeleton of the revised manuscript (2026-12-12)

This file plans what each section and paragraph of the revised manuscript conveys, which figure shows it and
which experiment supports it. Nothing here is manuscript text. The argument as a whole is in
`paper/storyline.md`. The writing rules are in `paper/writing_standard.md`.

Numbers come from `figures/v4/claims_numbers.md`, `figures/v4/agent_compare_opus.txt`,
`figures/v4/burst_compare.txt`, `figures/v4/storyline_checks.txt` and `docs/testbed_log.md`. Every number is a
mean over 25 seeds unless stated. The facts behind every entry, with their sources, are in `paper/registry.md`. The link from each paragraph to
its runs is in `paper/nervous_system.md`.

## 1. The chain of four questions

The paper does not state a hypothesis. The results section follows this chain, and each question is asked
because of the answer to the one before.

1. Before any decision-making is considered, does mixing exploitation and exploration in a campaign change
   its final hypervolume and the accuracy of its surrogate model? Answer: yes. The two outcomes trade against
   each other.
2. Does the tradeoff between exploitation and exploration change between problems? Answer: yes.
3. Within a problem, at a fixed balance between exploitation and exploration, does the outcome change with
   when each is used? Answer: by 0.01 in final hypervolume at most on the two alloy problems. Yes on the synthetic problem, where exploring
   first helps the optimizing acquisition function find sharp optima.
4. Can a decision-maker that reasons over the current state of the campaign choose a next batch that improves
   the end of the campaign? Answer: no. No feature or combination of features of the campaign state points to
   a benefit at the end of the campaign. One kind of feature predicts the hypervolume change of the next
   batch, and that does not carry to the end.

## 2. Names used in the paper

Each row gives the one name the paper uses, how the methods define it, and the internal name it replaces. The
internal names never appear in the paper.

| Name in the paper | Definition for the methods | Internal name |
|---|---|---|
| optimizing acquisition function | Expected hypervolume improvement for a batch, in its logarithmic form. It selects points expected to enlarge the Pareto front. | qEHVI, qLogEHVI |
| exploratory acquisition function | Integrated variance reduction. It selects points that most reduce the model's predictive variance averaged over the candidate pool. | IVR |
| balance between exploitation and exploration | The percentage of a campaign's experiments chosen by the exploratory acquisition function, with the rest chosen by the optimizing one. "A balance of 25% exploration" is the only form used. The word "share" is not used. | share, IVR share |
| division of a batch | The number of the two points in a batch given to each acquisition function: both optimizing, one of each, or both exploratory. | k = 0, 1, 2; option; split |
| exploitation only | Every point is chosen by the optimizing acquisition function. | qEHVI |
| exploration only | Every point is chosen by the exploratory acquisition function. | IVR-only |
| random allocation at x% exploration | Each point is given to the exploratory acquisition function with probability x%, independently, from a seeded generator. | Random-12pct-IVR and similar |
| exploration-first schedule | Both points exploratory in the first quarter of the campaign, one of each in the middle half, both optimizing in the last quarter. The balance is 50%. | Fixed-Mixed |
| exploitation-first schedule | The same schedule in reverse order. | Exploit-First |
| initial-exploration schedule | Two batches with both points exploratory, then exploitation only. The balance is 5%. | Seq-22, early burst |
| rule-based strategy | Fixed rules on recent outcomes. It explores after two exploitation-only batches add no Pareto point, gives one point to exploration when hypervolume gained per added point falls three times in a row, and otherwise exploits. | Rule-Based |
| GP-Hedge | The portfolio method of Hoffman and co-authors. Each division of a batch is credited with the hypervolume gain the model predicts for it, and a division is drawn with probability that grows with its credit. | GP-Hedge |
| LLM agent | A large language model that receives a text summary of the campaign state and the candidate points of each division, and chooses the division. | Agentic-RA |
| campaign state | Everything computable during a campaign from the evaluated points, their measured values and the fitted model. | state, features |
| Fe-Co-Ni problem | The soft magnetic alloy problem of the submitted manuscript, with three objectives. | Magnets |
| refractory alloy problem | The refractory high-entropy alloy problem of the submitted manuscript, with two objectives. | MP-D |
| synthetic problem | A test function with narrow peaks, built so that optima are difficult to discover. | SYN-PEAKS |
| generated problems | Problems drawn from a random generator, used only to test which features of the campaign state predict the effect of a division. | GEN |
| budget cut, budget and time cut | A reduction of the remaining budget, or of both the time limit and the budget, announced during a campaign. | BUDGET, DUAL |
| element stock limit | A fixed mass of each element available for the whole campaign. At level 1.0 the stock of an element equals the mass that the campaign's experiments would use if every sample had the average composition of the design space. Level 1.25 is 25% more. Each sample is 10 g. | stock 1.0x, 1.25x |
| final hypervolume | Hypervolume of the evaluated Pareto front at the end of the campaign, divided by the hypervolume of the Pareto front of the full design space. | HV, HV ratio |
| negative log predictive density (NLPD) | The average negative log probability density the final model assigns to the true values over a fixed test set of compositions, in nats. The test set is every composition of the design space on the refractory alloy and synthetic problems and 5,000 compositions on the Fe-Co-Ni problem. Lower is a more accurate model. | NLPD |
| surrogate model accuracy | The general term for how well the final model predicts the test set. NLPD is its measure in every figure. The text says "model accuracy" for the idea and "NLPD" for a value. | (none) |
| tradeoff between hypervolume and model accuracy | The loss of final hypervolume that accompanies a gain in model accuracy as the balance moves toward exploration. Defined at first use in section 5.2. The words "exchange" and "price" are not used for it. | (none) |
| coverage of the 90% interval | The fraction of true values that fall inside the model's 90% predictive interval. A calibrated model gives 0.90. | cov90 |
| the six balances | 0% (exploitation only), 12%, 25%, 50%, 75% (random allocation) and 100% (exploration only). |  |
| distinguishable difference | A difference between two strategies, paired by seed, larger than about two of its standard errors over the 25 seeds. The methods define it once. After that the text says two outcomes "differ" or "do not differ distinguishably". The phrase "seed-to-seed variation" appears in the methods definition and at most once per subsection. | t above 2 |
| placement | Where in a campaign the exploratory experiments fall, at a given balance. | timing, order |
| best constant division | The single division that gives the best mean outcome on a problem when it is played at every state. | best constant split |
| composition grid | The set of all compositions of a design space, spaced by the composition step. | grid |
| upper-confidence-bound explorer | A second exploratory acquisition function, used only in a supplementary check: the predicted mean plus two predicted standard deviations, under a random weighting of the objectives. | UCB |
| effect of a division | The difference in an outcome between two divisions played from the same campaign state, with the rest of the campaign continued in the same way. | d10, d21, d20 |
| continuation | The rest of a campaign played from a given state after a given division. | branch |
| shuffled level | The largest correlation the search reaches after the effects are shuffled among the states of each problem, so that no feature can be related to them. | floor |
| a feature passes | Its correlation with the effect is above the shuffled level in each of three groups of problems: the two halves of the generated problems and the three named problems. | passing |
| history of a feature | Its values one and two iterations earlier, its change over one and over four iterations, its running mean, its distance from that mean, and an exponentially weighted mean. | history transforms |
| mean hypervolume over the campaign | The hypervolume ratio averaged over all iterations. It is higher when hypervolume is gained earlier. Secondary measure. | speed |

## 3. Experiments, the question each serves, and why it is in the paper

| What was run | Question | What it lets the paper say | Where it is reported | Numbers |
|---|---|---|---|---|
| Exploitation only, random allocation at 12, 25, 50 and 75% exploration, and exploration only, on the three problems | 1 and 2 | Final hypervolume and NLPD move in opposite directions as the balance shifts, and the rate differs by problem. | Main figure A | claims_numbers C1, C2; storyline_checks 1 |
| Exploration-first and exploitation-first schedules against random allocation at 50% | 3 | At the same balance, order changes how early hypervolume is gained and not the final outcome on the alloy problems. | Main figure B | claims_numbers C3 |
| Initial-exploration schedule against exploitation only and random allocation at 12% | 3 | On the synthetic problem exploring first raises final hypervolume, so the acquisition functions cooperate there. | Main figure B | burst_compare |
| Rule-based strategy and GP-Hedge against random allocation at their own balance | 4 | Strategies that read the campaign state end where random allocation at the same balance ends. | Main figure C | claims_numbers C4 |
| Rule-based strategy replayed with the decision sequence of another seed | 4 | The rule's decisions carry no information specific to the campaign they were made in. | Supplementary, one sentence in the text | claims_numbers C4 |
| LLM agent against random allocation at 50% and the two schedules at 50% | 4 | The agent chooses a balance near 50% and ends where random allocation at 50% ends. | Main figure C | agent_compare_opus |
| Share of exploration chosen by the LLM agent in each quarter of the campaign | 4 | The agent holds the same balance throughout, so it does not use the one placement that question 3 found to matter. | Main figure C, one panel | storyline_checks 3 |
| Every division of a batch played from the same campaign state, continued to the end, on 198 campaigns | 4 | The effect of a division is predictable for the next batch and not at the end, for any outcome. | Main figure D | testbed_log T7 to T9 |
| Best of the three divisions tried at a state against the best constant division, per problem | 4 | What one better decision could gain is of the size that random numbers alone produce. | Main figure D, one panel | storyline_checks 2 |
| Planted effects of known size passed through the same search | 4 | The search would have found an effect of a stated size, so the null result has a detection limit. | Supplementary | testbed_log T5, T6 |
| The same search with an upper-confidence-bound explorer on 192 campaigns | 4 | The null result does not depend on the exploratory acquisition function. | One sentence in the text, rest supplementary | testbed_log, UCB sections |
| A decision rule built from the best next-batch feature, run as a strategy | 4 | Acting on the only predictive feature does not beat a fixed balance. | Supplementary | testbed_log T10 |
| LASSO regression of outcomes on campaign features in the main campaigns | 4 | An independent search on the main campaigns finds the same. | Supplementary | figures/v4/lasso_v4.txt |
| All strategies under a budget cut, a budget and time cut, and two element stock limits | 4 | A constraint that changes during the campaign does not give the adaptive strategies an advantage. | Main figure E, tables supplementary | claims_numbers C4, C6; agent_compare_opus |
| Optimizing acquisition function weighted by the cost of depleting stock | 4 | A strategy built for the stock limit does not separate from the others. | Supplementary | claims_numbers C6 |
| The best strategy for each seed chosen after the campaign | 4 | Supplementary context on how much the strategies differ run by run. | Supplementary | claims_numbers C5 |
| Joint entropy search as the only acquisition function | Referee 1, comment 3 | An information-based method run alone, as the referee asked. | Supplementary | claims_numbers C6 tables; response draft R1-3 |
| Mutual information against NLPD | Removal of mutual information | Mutual information does not track model accuracy, which is why it is removed. | Response letter, short supplementary note | claims_numbers C7 |
| Checks of the Fe-Co-Ni ground truth model | Referee 2, comment 4 | The ground truth model's accuracy on held-out compositions. | Supplementary | script output, rerun needed |
| The LLM agent's prompt and the check of the predicted values shown in it | 4 | What the agent was given. | Appendix | figures/v4/prediction_check.txt |
| Analysis of the LLM agent's stated reasons | 4 | What the agent attended to. | Supplementary | agent traces, not yet analysed |

Not in the paper: the earlier LLM runs on the old prompt, the runs with a second LLM, the single-seed enumeration of the first three batches, the screen for a change
of target during the campaign, and all pilot runs.

## 4. Figures

The existing workflow figure is redrawn for one agent and two acquisition functions. The parity figure stays.
The design-space figure gains a panel for the synthetic problem.

**Figure A. Final hypervolume against final NLPD for each balance.** One panel per problem, with NLPD on the horizontal axis reversed so that a more accurate model is to the
right, and final hypervolume on the vertical axis. Each point is one
balance from exploitation only to exploration only, joined in order and labelled with its percentage, with
standard errors on both axes. This curve is reused as the background of figures C and E.
Reader should notice: moving along the curve trades hypervolume for model accuracy, the first steps are
nearly flat in hypervolume, and the last step is nearly vertical. The three curves have different shapes.
Caption tells the reader: on the two alloy panels, compare how far the curve falls between 0% and 25% with how
far it falls between 75% and 100%. On the synthetic panel, look at where the 0% point lies relative to all the
others.
Script: adapt `analysis/summary_figures.py`.

**Figure B. Placement at a fixed balance.** Top row: hypervolume against iteration for the exploration-first
schedule, the exploitation-first schedule and random allocation at 50%, one panel per problem. Bottom row:
the same for the initial-exploration schedule, exploitation only and random allocation at 12%.
Reader should notice: on the alloy problems the curves separate in the middle of the campaign and meet at the
end. On the synthetic problem the initial-exploration curve ends above the others.
Caption tells the reader: look at the right edge of each panel, where the curves meet or do not.
Script: new, from the convergence logs.

**Figure C. Strategies that choose the balance from the campaign state.** The curves of figure A with markers
for the rule-based strategy, GP-Hedge and the LLM agent at the balance each one used. A last panel shows the
percentage of exploration the LLM agent chose in each quarter of the campaign.
Reader should notice: every marker lies on the curve within its error bars. The agent's balance is flat at
about 50%.
Caption tells the reader: a marker above and to the right of the curve would mean a better outcome than a
fixed balance gives. None is there.
Script: adapt `analysis/summary_figures.py` and `analysis/storyline_checks.py`.

**Figure D. What the campaign state predicts.** Left: the number of features whose correlation with the
effect of a division is above the level reached by shuffled data in all three groups of problems, against the
number of batches after the decision (next batch, 2, 4, 9, end of campaign), for hypervolume, NLPD and
coverage. The thick line is the effect of giving one point of the batch to exploration, and the thin lines
are the other two comparisons between divisions. Middle and right: for final hypervolume and for NLPD. Right: for each
problem, the gain of the best of the three divisions tried over the best constant division at the end of the
campaign, beside the gain that random numbers alone produce.
Reader should notice: thousands of features pass for hypervolume and coverage at the next batch, a few tens
for hypervolume two batches later, and none or one for any outcome from nine batches on. Almost none ever
passes for NLPD.
Caption tells the reader: a decision-maker can act only on a feature that still passes at the end of the
campaign.
Script: new, from `figures/testbed/search_targets.csv`.

**Figure E. The same comparison under constraints.** The layout of figure C for the budget cut and for one
element stock limit, on the Fe-Co-Ni and refractory alloy problems.
Reader should notice: the curves shift down and the markers stay on them.
Script: adapt `analysis/summary_figures.py`.

## 5. Results

Each paragraph entry has four parts. Knows: what the reader already has. Learns: the one thing the paragraph
delivers. Evidence: the figure and the numbers. Leaves open: what the next paragraph takes up.

### 5.1 Design space and objective space structure

Kept from the submitted manuscript. One paragraph is added for the synthetic problem.

- Knows: the two alloy problems. Learns: the synthetic problem has narrow peaks that a model built from few
  points misses, which is why it is included. Evidence: the new panel of the design-space figure. Leaves
  open: how campaigns behave on the three problems.

### 5.2 Effect of the balance between exploitation and exploration on final hypervolume and surrogate model accuracy

- P1. Knows: the two acquisition functions and the six balances from the methods. Learns: exploration only
  ends with the lowest hypervolume on the two alloy problems, by a wide margin. On the synthetic problem its
  mean is lowest but is not distinguishable from exploitation only. The paragraph says both.
  Evidence: figure A, right end of each curve. Fe-Co-Ni 0.775 against 0.859 for exploitation only.
  Leaves open: what a balance between the two ends does.
- P2. Knows: the ends of the curve. Learns: on Fe-Co-Ni, up to 25% exploration leaves final hypervolume
  unchanged and lowers NLPD from 0.84 to 0.62. The step from 25% to 50% lowers NLPD further and its
  hypervolume change cannot be distinguished from seed-to-seed variation. Each step beyond 50% costs more
  hypervolume and buys less accuracy, and the last step buys none. Evidence: figure A, Fe-Co-Ni panel, with the paired steps in a
  supplementary table. Leaves open: whether the same holds on the other problems.
- P3. Knows: the shape on Fe-Co-Ni. Learns: the balance is a choice between two outcomes. In every panel the
  balance with the highest mean final hypervolume is not the one with the lowest mean NLPD. This paragraph defines the tradeoff. It gives no per-problem positions, which belong to
  5.3. Evidence: figure A, all panels. Leaves open: whether the exchange is the same everywhere.

### 5.3 Variation of the tradeoff between hypervolume and model accuracy across problems

- P1. Knows: the Fe-Co-Ni curve. Learns: on the refractory alloy problem every step costs hypervolume from
  the first, 0.972 to 0.962 at 25%, and exploration only loses 23%. NLPD falls at
  every step, so accuracy is gained as hypervolume is lost. The first step alone, to 12%, is not distinguishable
  from seed-to-seed variation in hypervolume, and the change to 25% is. Evidence: figure A, refractory panel.
  Leaves open: the synthetic problem.
- P2. Knows: the two alloy curves, one flat at first and one falling from the start. Learns: on the synthetic problem exploitation only gives
  a model that fails, with NLPD near 21, and a balance of 12% exploration gives the highest hypervolume, 0.582
  against 0.516. Evidence: figure A, synthetic panel. The paper states that the hypervolume difference is
  within about two standard errors. Leaves open: why exploration helps hypervolume here, which the next
  subsection answers.
- P3. Knows: three different curves. Learns: the best balance for hypervolume and the size of the tradeoff
  both depend on the problem, and a low to moderate balance costs little hypervolume on all three.
  Evidence: figure A. Leaves open: whether the order of exploration and exploitation matters once the balance
  is fixed.

### 5.4 Effect of the placement of exploration and exploitation within a campaign

- P1. Knows: outcomes at 50% with random placement. Learns: on the alloy problems, exploring first or last
  at 50% ends within about 0.01 in hypervolume with the same NLPD. That 0.01 cannot be distinguished from
  seed-to-seed variation on the Fe-Co-Ni problem and can on the refractory alloy problem, where it favours
  exploring first. Neither order differs from random placement by more. Exploring first delays the gain in
  hypervolume. Evidence: figure B, top row. Leaves open: whether any placement changes the end.
- P2. Knows: placement did not change the end at 50%. Learns: on the synthetic problem two exploration-only
  batches followed by exploitation only end at 0.681, against 0.516 for exploitation only and 0.582 for a
  balance of 12% exploration placed at random. On the alloy problems the same schedule ends where exploitation only ends. The paragraph closes by saying
  that placement changes final hypervolume by more than 0.01 only on the synthetic problem.
  Evidence: figure B, bottom row. Leaves open: why the synthetic problem differs.
- P3. Knows: the synthetic problem is the exception. Learns: its optima are difficult to discover. Under exploitation only a campaign evaluates
  a composition on or next to a peak in about a quarter of runs. The two exploratory batches never do so
  themselves. Campaigns that begin with them go on to evaluate 0.72 peaks per run against 0.32 for
  exploitation only, a distinguishable difference, and exploration only evaluates the fewest, 0.20. So the
  peaks are found by the optimizing acquisition function, more often when the model was first built from
  exploratory points. This is the sense in which the two acquisition functions cooperate. The paper gives no
  further mechanism. It states that this schedule was not tuned and other lengths of initial exploration were
  not tested, in a sentence joined to the result it limits. Evidence: figure B and a supplementary table of
  peaks evaluated (sheet `peaks`). Leaves open: whether a
  decision-maker can find such moments from the campaign state.

### 5.5 Performance of strategies that choose the balance from the campaign state

- P1. Knows: balance sets the outcome and placement matters on one problem. Learns: what each adaptive
  strategy reads and how it decides, in one or two sentences each, with the methods holding the detail.
  Evidence: methods. Leaves open: where each one ends.
- P2. Knows: the three strategies. Learns: the rule-based strategy and GP-Hedge explore 4 to 12% of the time
  and end on the curve of figure A near that balance. Across the three problems, the constraints and the
  three strategies there are 39 comparisons of a strategy with the fixed balance nearest its own, and final
  hypervolume differs distinguishably in 3, two higher and one lower (sheet `adaptive`). On the synthetic
  problem, replaying the rule's decisions from another seed gives the same outcome. Evidence: figure C and a supplementary table. Leaves open: the
  LLM agent.
- P3. Knows: the non-LLM strategies sit on the curve. Learns: the LLM agent chooses close to 50% exploration
  on every problem and in every quarter of the campaign, and ends where random allocation at 50% ends.
  Evidence: figure C including the quarter panel. Fe-Co-Ni hypervolume 0.855 against 0.849 and NLPD 0.517
  against 0.448, neither difference beyond seed-to-seed variation. Leaves open: the small differences.
- P4. Knows: the agent sits on the curve. Learns: the differences that do appear. On the refractory alloy
  problem the agent gains hypervolume slightly earlier than random allocation at 50%. Against the
  exploration-first schedule at the same balance it gains hypervolume earlier on both alloy problems. Its NLPD
  is not better than random allocation at 50% anywhere. Evidence: figure C and a supplementary table. Leaves
  open: why reading the state adds so little, which the next subsection tests.

### 5.6 Predictability of the effect of an allocation decision from the campaign state

- P1. Knows: adaptive strategies end on the curve. Learns: the test. From the same campaign state, each of
  the three divisions of the next batch is played and the campaign is continued, on the three problems and on
  generated problems. The features are every quantity a decision-maker could compute from the evaluated data
  and the model, with their histories and pairwise combinations. Evidence: methods and the supplementary list
  of features. Leaves open: what the features predict.
- P2. Knows: the test. Learns: features that measure how much hypervolume the optimizing acquisition function
  expects predict the hypervolume cost of an exploratory point in the next batch. Of the candidates, 22,668
  pass for the next batch, 58 two batches later, and none at four batches, nine batches or the end. For the
  other two comparisons between divisions, the thin lines of figure D, the counts fall in the same way, to 2
  at nine batches and 1 at the end. The sizes of the correlations are in a supplementary table. Evidence: figure D, left. Leaves open: the
  model accuracy outcomes.
- P3. Knows: hypervolume is predictable only briefly. Learns: for NLPD at most one candidate of about 42,000 passes
  at any distance, which is what chance gives. For coverage, 4,114 candidates pass for the next batch and none
  later. The search recovers planted effects of a stated size, so these are not failures to
  detect.
  Evidence: figure D, left, and the supplementary detection-limit table. Leaves open: how much there was to
  gain.
- P4. Knows: nothing predicts the end. Learns: the best of the three divisions tried gains 0.006 in final
  hypervolume over the best constant division on the Fe-Co-Ni problem, 0.002 on the refractory alloy problem
  and 0.022 on the synthetic problem. Choosing the best of three continuations that differ only in their
  random numbers would give 0.012, 0.001 and 0.018, so the gains are of the size that random numbers alone
  produce. The paper states that
  this compares single decisions and is not a bound over all sequences of decisions. Evidence: figure D,
  right. Leaves open: whether the choice of exploratory acquisition function matters.
- P5. Knows: the result for integrated variance reduction. Learns: the same search with an
  upper-confidence-bound explorer gives the same result. Evidence: supplementary figure. Leaves open:
  constraints.

### 5.7 Effects of budget and stock constraints on strategy performance

- P1. Knows: no advantage without constraints. Learns: why constraints are tested. A cut or a stock limit
  changes during the campaign and is visible to the decision-maker, so it is the case most favourable to
  adapting. Evidence: methods. Leaves open: the result.
- P2. Knows: the reason for the test. Learns: under a budget cut and under stock limits the curve of fixed
  balances is lower in final hypervolume at every balance up to 75%, and the adaptive strategies and the LLM
  agent lie along it. No strategy gains final hypervolume over the fixed balance nearest its own under any
  constraint except in the cases counted in 5.5-P2. Under the constraints a strategy's NLPD is
  distinguishably worse than that of the fixed balance nearest its own in three cases, the rule-based strategy
  and the LLM agent under the budget and time cut on the Fe-Co-Ni problem and GP-Hedge under the budget cut on
  the refractory alloy problem, and it is better in none where the nearest fixed balance includes exploration.
  Evidence: figure E and supplementary tables. Leaves open: nothing. The discussion follows.

## 6. Changes to the title, abstract, introduction, methods and appendix

| Part | Action | Reason |
|---|---|---|
| Title | Keep. | It names what is tested and states no outcome. |
| Abstract | Keep the first four sentences on motivation. Rewrite the sentences on problems, strategies and results. | They report mutual information, two agents and an advantage for adaptive strategies. |
| Introduction, background paragraphs | Keep. Add a short paragraph on adaptive selection among acquisition functions and LLM agents in Bayesian optimization. | Context for testing allocation, without a stated expectation. |
| Introduction, citation of De Ath and co-authors | Correct. | It is cited for the opposite of its conclusion, which is that mostly greedy selection with occasional exploration works best. |
| Introduction, last two paragraphs | Rewrite to say what the paper tests and in what order. | The chain of four questions. |
| Methods, test problems | Keep. Add the synthetic problem and the generated problems. | Figures A to D. |
| Methods, ground truth models | Keep. | Unchanged. |
| Methods, optimization engine | Replace the model, batch size and acquisition function descriptions. | One Gaussian process per objective, batches of two, integrated variance reduction. |
| Methods, resource allocation layer | Replace. | The decision is now the division of a batch of two. Mutual information is removed. |
| Methods, strategies | Replace with the strategies of the name table. | Figures A to C. |
| Methods, new subsection on outcome measures | Add final hypervolume, NLPD, coverage and mean hypervolume over the campaign. | All figures. |
| Methods, new subsection on the test of predictability | Add the branching procedure, the feature families, the shuffled-data level and the planted effects. | Figure D. |
| Methods, experimental design and its table | Replace. Add stock limits. Remove the time-only cut if no figure uses it. | Figure E. |
| Results | Replace with section 5. | |
| Discussion and conclusion | Replace with section 7 after review. | |
| Appendix, ground truth construction | Keep. Add the held-out checks of the Fe-Co-Ni model. | Referee 2, comment 4. |
| Appendix, prompts | Replace the two earlier prompts with the one prompt used. | Figure C. |
| Appendix, supplementary results | Remove the mutual information table. Add the items marked supplementary in section 3, including the full list of features. | Figures A to E. |

### Outline of the methods section

Each entry is one subsection. "Keep" means the text of the submitted manuscript stays as it is. Every fact
comes from the facts sheet. The methods define every term of section 2 once, in the subsection where it
belongs, and the results never redefine one.

- M1. Test problems (label `sec:problems`). Keep the paragraphs on the two alloy problems. Add one paragraph on
  the synthetic problem: why it is included (a smooth response and optima that are difficult to discover) and
  how it is built. Add one sentence on the generated problems that points to M8.
- M2. Ground truth models (label `sec:truth-models`). Keep, with one added sentence that the held-out checks
  of the Fe-Co-Ni model are in the appendix.
- M3. Optimization engine (label `sec:bo-framework`). Replace the surrogate model and acquisition function
  text: one Gaussian process per objective, batches of two, the optimizing and the exploratory acquisition
  function, each described by what it optimizes, and the candidate pool. The text says that the optimizing
  acquisition function also accounts for predictive uncertainty and is not purely exploitative, and that
  "exploitation" and "exploration" name what each function is for. Keep the reference point text.
- M4. Division of a batch between the two acquisition functions (label `sec:allocation-framework`). The
  decision made at each iteration, the three divisions, the balance between exploitation and exploration, and
  the six balances.
- M5. Allocation strategies (label `sec:strategies`). Three groups, in this order: fixed balances with random
  allocation, the three schedules, and the three strategies that read the campaign state. One sentence says
  all of them receive the same information, including an announced cut.
- M6. Budget, time and element stock constraints (label `sec:experimental-design`). The cuts, the stock
  limit, and a table of which strategies are run under which problem and constraint.
- M7. Outcome measures (label `sec:measures`). Final hypervolume, NLPD, coverage, mean hypervolume over the
  campaign, the test set, and the definition of a distinguishable difference. One sentence says mutual
  information is no longer used and why.
- M8. Test of what the campaign state predicts (label `sec:predict-methods`). The procedure, the effect of a
  division, the features and their histories and combinations, the shuffled level, when a feature passes,
  planted effects, and the gain that random numbers alone produce.

### Outline of the abstract, introduction and conclusion

- Abstract. One paragraph. Motivation in two sentences, kept from the submitted abstract where true. What
  was tested: the three problems, the two acquisition functions, fixed balances, schedules, and strategies
  that read the campaign state including an LLM agent. Then the three results in the order of the conclusion.
  No more than four numbers.
- Introduction, added paragraph I-A. Adaptive selection among acquisition functions and LLM agents in
  Bayesian optimization, from the literature sheet: what Hoffman and co-authors, Ngo and co-authors and Sinha
  and co-authors report, and the conclusion of De Ath and co-authors. No expectation is stated for this work.
- Introduction, last paragraphs I-B and I-C, rewritten. I-B says what the article tests: whether mixing the
  two acquisition functions changes final hypervolume and model accuracy, whether that differs by problem,
  whether placement matters at a fixed balance, and whether a decision-maker that reads the campaign state,
  including an LLM agent, ends better than a fixed balance. I-C says how: the problems, the constraints, and
  the test of what the campaign state predicts. The questions are written as statements of what is tested,
  not as a numbered list and not as a hypothesis.
- Conclusion. One paragraph of three statements as in section 7, then one sentence on where adaptive choice
  is expected to help, limited to the two conditions of D2.

## 7. Discussion and conclusion (provisional until the results skeleton is reviewed)

What I have read myself: the abstract, introduction, results and discussion of Sinha and co-authors (2026).
The abstract, method, experimental setup, main results, ablations and conclusion of Ngo and co-authors (2026).
The abstracts only of Hoffman and co-authors (2011) and De Ath and co-authors (2021). Nothing below goes
further than those parts support.

- D1. What the results establish, in three statements taken from sections 5.2 to 5.6.
- D2. Two conditions for an adaptive decision-maker to help. The right balance or order is not known before
  the campaign. The campaign state carries a signal about the end of the campaign that the decision-maker can
  act on at each step. On our problems the first holds weakly, because a low to moderate balance is close to
  best everywhere, and the second does not hold.
- D3. Comparison with Sinha and co-authors. Their problems are constrained. No fixed acquisition function
  does well on both feasible count and feasible hypervolume, the best one differs by problem, and two fixed
  choices find no feasible alloy in their alloy study. Their adaptive controllers stay close to the best fixed
  choice on both measures. Their text says hypervolume cannot grow until feasible points are found. Both
  conditions of D2 hold there: the wrong fixed choice is costly, and whether feasible points have been found
  is known at every step. Their bandit and their LLM perform alike, which fits a signal simple enough for a
  bandit to use.
- D4. Comparison with Ngo and co-authors. One objective, one point per iteration, twelve acquisition
  functions, and performance measured as the area under the regret curve over 50 problems. A fixed acquisition
  function ranks from first to thirty-fifth depending on the problem, so the first condition holds strongly.
  Their LLM beats random selection among acquisition functions, which ours does not. The paper lists the
  differences in setup and does not claim which one explains the difference.
- D5. Agreement with De Ath and co-authors on hypervolume. Their conclusion for single-objective problems is
  to be mostly greedy with occasional exploration, with little sensitivity to how often. Our hypervolume
  results at 12 and 25% agree with it. What we add is the second outcome: the same small amount of
  exploration that costs little hypervolume improves model accuracy. Also Hoffman and co-authors, whose
  portfolio is reported to do as well as or better than the best single acquisition function on
  single-objective test functions. In our setting the same method ends where a fixed balance near its own
  ends. The paper lists the differences in setup and does not say which explains it.
- D6. Model accuracy as an objective of its own. When the model is a product of the campaign, the balance is a
  choice made before the campaign from a curve like figure A. The paper says this choice belongs to the
  person running the campaign.
- D7. What the LLM agent did. Its instructions name both outcomes as scored and give no rule for weighing
  them. It chose one point of each kind in 86.5% of its 11,232 decisions, both optimizing in 7.5% and both
  exploratory in 6.0%, and composed a batch of its own in 3.2%. So it settled each batch by taking one point
  for each outcome. That is a reasonable answer to its instructions and it is not a use of the campaign
  state, which is consistent with section 5.6: there was nothing in the state for it to use. The one
  difference from random allocation at 50% that is distinguishable, an earlier gain in hypervolume on the
  refractory alloy problem, has a plain source. Random allocation sometimes gives a whole batch to
  exploration, and the agent almost never does. The paper says a fuller analysis of the agent's written
  reasons is in the supplementary information only if one exists by submission. This answers referee 1,
  comment 1.
- D8. Limits. Three problems. Batches of two. Two exploratory acquisition functions. Features drawn from a
  defined set. Single decisions branched, not all sequences. One surrogate model type.

Conclusion, three statements: the balance sets hypervolume and model accuracy. Placement matters where optima
are difficult to discover. Adaptive choice of the balance, including by an LLM, added nothing on these
problems because the campaign state carries no signal about the end of the campaign, and it is expected to
help where the two conditions of D2 hold.

## 8. Open items

1. The supplementary list of every feature, from `testbed.features()` in `analysis/testbed.py`.
2. The analysis of the LLM agent's stated reasons.
3. Read Hoffman and co-authors and De Ath and co-authors in full before D4 and D5 are written.
4. Random allocation at 50% draws one of the three divisions uniformly, and the other percentages assign each
   point independently. The author decided on 2026-12-12 that the paper does not discuss this. The methods
   describe random allocation in one sentence that is true of both.
