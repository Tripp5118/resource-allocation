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
| EHVI (the optimizing acquisition function) | Expected hypervolume improvement for a batch, in its logarithmic form. Introduced once as "expected hypervolume improvement (EHVI)" and called EHVI after that. It selects points expected to enlarge the Pareto front. | qEHVI, qLogEHVI |
| IVR (the exploratory acquisition function) | Integrated variance reduction. Introduced once as "integrated variance reduction (IVR)" and called IVR after that. It selects points that most reduce the model's predictive variance averaged over the candidate pool. | IVR |
| balance between exploitation and exploration | The percentage of a campaign's experiments chosen by the exploratory acquisition function, with the rest chosen by the optimizing one. "A balance of 25% exploration" is the only form used. The word "share" is not used. | share, IVR share |
| division of a batch | The number of the two points in a batch given to each acquisition function: both optimizing, one of each, or both exploratory. | k = 0, 1, 2; option; split |
| exploitation only | Every point is chosen by the optimizing acquisition function. | qEHVI |
| exploration only | Every point is chosen by the exploratory acquisition function. | IVR-only |
| random allocation at x% exploration | The points of each batch are assigned to the two acquisition functions at random, from a seeded generator and without reference to the campaign, so that x% of a campaign's points are exploratory on average. | Random-12pct-IVR and similar |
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
| element stock limit | A fixed mass of each element available for the whole campaign. Each sample is 10 g. The default limit gives each element the mean mass of that element in one sample, averaged over all compositions of the design space, times the 85 samples of a campaign. The less restrictive stock limit gives 25% more. The word "level" is not used. | stock 1.0x, 1.25x |
| final hypervolume | Hypervolume of the evaluated Pareto front at the end of the campaign, divided by the hypervolume of the Pareto front of the full design space. | HV, HV ratio |
| negative log predictive density (NLPD) | The average negative log probability density the final model assigns to the true values over a fixed test set of compositions, in nats. The test set is every composition of the design space on the refractory alloy and synthetic problems and 5,000 compositions on the Fe-Co-Ni problem. Lower is a more accurate model. | NLPD |
| surrogate model accuracy | The general term for how well the final model predicts the test set. NLPD is its measure in every figure. The text says "model accuracy" for the idea and "NLPD" for a value. | (none) |
| tradeoff between hypervolume and model accuracy | The loss of final hypervolume that accompanies a gain in model accuracy as the balance moves toward exploration. Defined at first use in section 5.2. The words "exchange" and "price" are not used for it. | (none) |
| coverage of the 90% interval | The fraction of true values that fall inside the model's 90% predictive interval. A calibrated model gives 0.90. | cov90 |
| resource allocation policy | The rule that governs how experimental effort is allocated over a campaign. Used in the introduction and discussion for the general idea. In this paper the policy is reduced to the balance between exploitation and exploration and the division of each batch, and the methods and results use those terms. (Author, 2026-12-13.) |  |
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

## 4. Shape of the paper, figures, and what goes where

The revised paper keeps the structure and the relative lengths of the submitted paper. Limits are in words of
prose, not counting captions, tables and equations.

| Part | Limit | Content |
|---|---|---|
| Abstract | 250 | One paragraph. |
| Introduction | 1,250 | Kept paragraphs, with the changes of section 6. |
| Methods | 3,500 | Six subsections, M1 to M6. |
| Results | 3,300 | Five subsections, 5.1 to 5.5. |
| Discussion | 1,200 | Six paragraphs, D1 to D6. |
| Conclusion | 350 | Two short paragraphs. |
| Appendix | 1,500 words of prose | Results only, as tables and figures with short notes. |

Three levels decide where a thing goes. Level 1, the main text: what a reader needs in order to follow the chain
of four questions and to trust the answers. Level 2, the appendix: results that are related to the chain and not
central to it, given as a table or figure with a note of two or three sentences and no description of method
beyond one sentence. Level 3, the code repository only: how something was implemented, wherever a citation or the
code can stand in for a description. A method that a cited paper or software package defines is named, cited and
described in one sentence. It is not derived, and its algorithm is not written out.

Main figures, eight as in the submitted paper.

- Workflow figure (label `fig:workflow`), redrawn for one agent and two acquisition functions. Methods.
- Parity figure of the ground truth models (label `fig:parity-plots`), kept. Methods.
- Design space and objective space of the two alloy problems (label `fig:design-objectives`), kept, and of the
  synthetic problem (label `fig:design-synthetic`): left, the two objectives of every composition with the Pareto
  front marked. Right, the objectives along a line of compositions through one peak. Results 5.1.
- **Figure A (label `fig:balance`). Final hypervolume against final NLPD for each balance.** One panel per
  problem, NLPD on the horizontal axis and reversed so that a more accurate model is to the right (logarithmic on
  the synthetic panel), final hypervolume on the vertical axis. Each point is one of the six balances, joined in
  order and labelled with its percentage, with standard errors on both axes. Reader should notice: moving along
  the curve trades hypervolume for model accuracy, the first steps are nearly flat in hypervolume and the last is
  nearly vertical, and the three curves differ in shape. The caption says what is seen: on the two alloy panels
  the curve falls much less from 0% to 25% than from 75% to 100%, and on the synthetic panel the 0% point lies
  far to the left of all others.
- **Figure B (label `fig:placement`). Hypervolume against iteration for different placements.** Top row: the
  exploration-first schedule, the exploitation-first schedule and random allocation at 50%, one panel per
  problem. Bottom row: the initial-exploration schedule (balance 5%), exploitation only and random allocation at
  12%. Lines are means over 25 seeds with a band of one standard error. Reader should notice: on the alloy
  problems the lines separate in the middle of the campaign and meet at the end. On the synthetic problem the
  initial-exploration line ends above the others. The caption says the bands are not the paired test.
- **Figure C (label `fig:adaptive`). Strategies that choose the balance from the campaign state.** Top row: the
  three panels of figure A with a square for the rule-based strategy, a triangle for GP-Hedge and a star for the
  LLM agent, and a fourth panel with the percentage of exploration the LLM agent chose in each quarter of the
  campaign, one line per problem. Bottom row: the Fe-Co-Ni and refractory alloy problems under the budget cut and
  under the element stock limit at level 1.0, each with the curve of fixed balances without the constraint in
  grey, the curve under the constraint in black, and the three markers under the constraint. Reader should
  notice: every marker lies along the curve of fixed balances, with and without a constraint, and the agent's
  balance stays near 50%.
- **Figure D (label `fig:predict`). What the campaign state predicts.** Left: the number of feature candidates
  that pass, against the number of batches after the decision (next batch, 2, 4, 9, end of campaign), for
  hypervolume, NLPD and coverage, on a logarithmic axis that includes zero. The thick line is the effect of
  giving one point of the batch to exploration, and the thin lines are the other two comparisons between
  divisions. Middle and right: for final hypervolume and for NLPD, per problem, the gain of the best of the three
  divisions tried over the best constant division, beside the gain that random numbers alone produce. Reader
  should notice: thousands of candidates pass for hypervolume at the next batch, a few tens two batches later,
  and none or one from four batches on, and the gain of one better decision is of the size random numbers give.

## 5. Results

Each paragraph entry has four parts. Knows: what the reader already has. Learns: the one thing the paragraph
delivers. Evidence: the figure and the numbers. Leaves open: what the next paragraph takes up. The results
subsections together stay within 3,300 words. The limit for each is given in its heading line.

### 5.1 Design space and objective space structure

Limit 500 words. Kept from the submitted manuscript with the problem names of section 2. One paragraph is added
for the synthetic problem.

- P1. Knows: the two alloy problems. Learns: the synthetic problem has a smooth response and three peaks
  narrower than the spacing of the composition grid, which a model built from few points misses, and this is why
  it is included. Evidence: `fig:design-synthetic`. Leaves open: how campaigns behave on the three problems.

### 5.2 Effect of the balance between exploitation and exploration on final hypervolume and surrogate model accuracy

Limit 700 words. Answers questions 1 and 2.

- P1. Knows: the two acquisition functions and the six balances from the methods. Learns: on the Fe-Co-Ni
  problem, up to 25% exploration leaves final hypervolume indistinguishable from exploitation only and lowers
  NLPD from 0.84 to 0.62. The step from 25% to 50% lowers NLPD further without a distinguishable change in
  hypervolume. Each step beyond 50% costs more hypervolume and buys less accuracy, and exploration only ends
  lowest, 0.775 against 0.859, with no further gain in NLPD. Evidence: figure A, Fe-Co-Ni panel, and the
  appendix table of paired steps (label `tab:steps`). Leaves open: the other problems.
- P2. Knows: the Fe-Co-Ni curve. Learns: on the refractory alloy problem mean final hypervolume falls at every
  step, from 0.972 at 0% to 0.962 at 25%, which is a distinguishable loss, and to 0.750 for exploration only,
  while NLPD falls at every step. Accuracy is gained as hypervolume is lost along the whole curve.
  Evidence: figure A, refractory panel. Leaves open: the synthetic problem.
- P3. Knows: both alloy curves. Learns: on the synthetic problem exploitation only ends with a far less
  accurate model than any other balance, NLPD near 21 against below 1, and the highest mean final hypervolume
  is at 12%, 0.582 against 0.516, a difference that is not distinguishable. Evidence: figure A, synthetic panel.
  Leaves open: what the three curves have in common.
- P4. Knows: three curves. Learns: the answer to questions 1 and 2. The balance changes model accuracy on
  every problem and final hypervolume beyond a balance that depends on the problem, and in every panel the balance with the highest mean final
  hypervolume is not the one with the lowest mean NLPD. We call this the tradeoff between hypervolume and model
  accuracy, defined here in one sentence. Its size depends on the problem. A balance of 12% loses no
  distinguishable final hypervolume on any of the three, and at 25% the only distinguishable loss is on the
  refractory alloy problem. Evidence: figure A. Leaves open: whether the order of exploration and exploitation
  matters once the balance is fixed.

### 5.3 Effect of the placement of exploration and exploitation within a campaign

Limit 550 words. Answers question 3.

- P1. Knows: outcomes at 50% with random placement. Learns: on the alloy problems, exploring first or last at
  50% ends within about 0.01 in final hypervolume, with NLPD indistinguishable. That 0.01 is not distinguishable
  on the Fe-Co-Ni problem and is on the refractory alloy problem, where it favours exploring first. Neither order differs from random placement by more than
  about 0.01 (sheet `steps`, section 5). On the synthetic problem the two schedules at 50% end 0.030 apart, which
  is not distinguishable, in one sentence so that all three panels of the top row are covered. Exploring first
  delays the gain in hypervolume.
  Evidence: figure B, top row. Leaves open: whether any placement changes the end.
- P2. Knows: placement at 50% changes little. Learns: on the synthetic problem the initial-exploration schedule
  ends at 0.681, which is 0.165 above exploitation only and 0.099 above random allocation at 12%, both distinguishable. Its NLPD there is lower than that of exploitation only and indistinguishable from that of
  random allocation at 12%. On the alloy problems the same schedule is indistinguishable from exploitation only
  in final hypervolume, with a lower NLPD. The reasoning is stated: the schedule's
  balance of 5% lies between exploitation only and random allocation at 12%, and it ends above both, so its
  result on the synthetic problem is not an effect of the balance alone and must come from where the
  exploration is placed. Among the placements tested, this is the only case where placement changes final
  hypervolume by more than about 0.01. Evidence: figure B, bottom row. Leaves open: why the synthetic problem differs.
- P3. Knows: the synthetic problem is the exception. Learns: its optima are difficult to discover. Under
  exploitation only a campaign evaluates a composition on or next to a peak in about a quarter of runs. The two
  exploratory batches of the initial-exploration schedule evaluate no peak in any run. Campaigns that begin with
  them go on to evaluate 0.72 peaks per run against 0.32 for exploitation only, a distinguishable difference,
  and exploration only evaluates the fewest, 0.20. So under this schedule the peaks are found by the optimizing
  acquisition function, more often than under exploitation only when its model was first built from exploratory
  points. This is the sense in which the two acquisition functions cooperate on this problem. Random allocation
  at 12% evaluates about as many peaks, 0.64 per run, and still ends lower in final hypervolume, so the number
  of peaks evaluated accounts for the schedule's gain over exploitation only and not for its gain over random
  allocation at 12%. The paper says this in one sentence and gives no further mechanism. In the
  same sentence as the result, it says the schedule was not tuned, no other length of initial exploration was
  tested, and it was run only without a constraint. Evidence: figure B and the appendix table of peaks
  evaluated (label `tab:peaks`). Leaves open: whether a decision-maker can find such moments from the campaign
  state.

### 5.4 Performance of strategies that choose the balance from the campaign state

Limit 800 words. Answers the first half of question 4, with and without constraints.

- P1. Knows: the balance sets the outcomes and placement matters on one problem, and the three strategies from
  the methods. Learns: the rule-based strategy and GP-Hedge explore 4 to 12% of the time and their markers lie
  on the curve of figure A near 0% and 12%. On the synthetic problem, replaying the rule's decisions from
  another seed gives indistinguishable outcomes, so the outcomes gain nothing from the decisions having been
  made in response to their own campaign. Evidence: figure C, top row, and the appendix table (label `tab:adaptive-full`).
  Leaves open: the LLM agent.
- P2. Knows: the non-LLM strategies sit on the curve. Learns: the LLM agent chooses close to 50% exploration on
  every problem and, without a constraint, between 45 and 55% in every quarter of the campaign, most often one point of each kind, and in the first two
  batches as well, so it does not concentrate exploration at the start. It ends indistinguishable from random
  allocation at 50% in final hypervolume and NLPD on every problem. Fe-Co-Ni: 0.855 against 0.849 and 0.517
  against 0.448. Evidence: figure C, top row. Leaves open: any difference at all.
- P3. Knows: the agent sits on the curve. Learns: without a constraint, the one distinguishable difference from
  random allocation at 50%. On the refractory alloy problem the agent's mean hypervolume over the campaign is
  higher by 0.012. Its NLPD is not lower on any problem. Evidence: `tab:adaptive-full`. Leaves open: constraints.
- P4. Knows: no advantage without constraints. Learns: a budget cut or a stock limit changes during the
  campaign and is visible to every strategy, so it is the case we test that should most favour adapting. Under
  the constraints the curve of fixed balances is lower at every balance up to 75% on the two alloy problems, and
  the three markers lie along it. Over all problems and constraints there are 39 comparisons of a strategy with
  the fixed balance nearest its own. Final hypervolume differs distinguishably in 3, two higher and one lower,
  which is about the number that chance gives at a threshold of two standard errors. NLPD is distinguishably
  higher, a less accurate model, in 4 of the 39, and lower only where the nearest fixed balance is exploitation
  only, where a little exploration is expected to lower it. So on these problems choosing the balance from the
  campaign state gives no gain in final hypervolume or in NLPD over a nearby fixed balance beyond what chance
  gives. The table marks the distinguishable rows. Evidence: figure C, bottom row, and `tab:adaptive-full`. Leaves open: why.

### 5.5 Predictability of the effect of an allocation decision from the campaign state

Limit 750 words. Answers the second half of question 4.

- P1. Knows: adaptive strategies end on the curve. Learns: the test, in at most three sentences that remind
  the reader of the methods without redefining anything, so that the first result arrives early. From the same campaign state each of the three divisions of the next batch is played and the
  campaign is continued, on the three problems and on generated problems. We search 41,945 candidate features of
  the campaign state for any whose correlation with the effect of a division is above the shuffled level in
  every group of problems. Evidence: methods and figure D. Leaves open: what passes.
- P2. Knows: the test. Learns: features that measure how much hypervolume the optimizing acquisition function
  expects predict the hypervolume lost by giving one point to exploration in the next batch. 22,668 candidates
  pass for the next batch, 58 two batches later, and none at four batches, nine batches or the end. For NLPD at
  most one candidate passes at any distance. For coverage 4,114 pass for the next batch and none later. The
  search recovers planted effects of stated size, so these are not failures to detect. With an
  upper-confidence-bound explorer in place of integrated variance reduction the result is the same, in one
  sentence. Evidence: figure D, left, and the appendix tables (labels `tab:search`, `tab:detection`).
  Leaves open: how much there was to gain.
- P3. Knows: nothing predicts the end. Learns: the best of the three divisions tried gains 0.006 in final
  hypervolume over the best constant division on the Fe-Co-Ni problem, 0.002 on the refractory alloy problem and
  0.022 on the synthetic problem. Random numbers alone produce 0.012, 0.001 and 0.018, so the gains are of that
  size. This compares single decisions and is not a bound over all sequences of decisions. The answer to
  question 4: on these problems the campaign state does not indicate which division improves the end of the
  campaign. Evidence: figure D, middle and right. Leaves open: nothing. The discussion follows.

## 6. Changes to the title, abstract, introduction, methods and appendix

- Title: kept.
- Abstract, limit 250 words. One paragraph. Motivation in two sentences, kept from the submitted abstract where
  true. What was tested, in one or two sentences. Then the three results in the order of the conclusion, the
  negative one as plainly as the others. At most four numbers.
- Introduction, limit 1,250 words. The submitted paragraphs are kept. The sentence that cites De Ath and
  co-authors for fixed strategies is corrected. One paragraph I-A is added on adaptive selection among
  acquisition functions, from the literature sheet: Hoffman and co-authors, De Ath and co-authors, Sinha and
  co-authors, in about 150 words, and two sentences are added to the existing text on Ngo and co-authors. The
  last three paragraphs are replaced by I-B, what the article tests, and I-C, how, about 150 words each. No
  hypothesis, no expected outcome and no numbered list.

### Outline of the methods section

Limit 3,500 words, six subsections as in the submitted paper. "Keep" means the submitted text stays, with the
names of section 2. Every fact comes from the facts sheet. Each term of section 2 is defined once.

- M1. Test problems (label `sec:problems`), 450 words. Keep the two alloy paragraphs. Add the synthetic problem
  in about 120 words: why it is included and what it is, with its construction in two sentences. The generated
  problems get one sentence.
- M2. Ground truth models (label `sec:truth-models`), 560 words. Keep. One added sentence points to the
  held-out checks in the appendix.
- M3. Batch multi-objective Bayesian optimization engine (label `sec:bo-framework`), 450 words. One Gaussian
  process per objective, fitted with BoTorch (cited). The optimizing acquisition function is batch expected
  hypervolume improvement in its logarithmic form (two citations). The exploratory acquisition function is
  integrated variance reduction (two citations). One sentence each on what they select. One sentence that the
  optimizing function also accounts for uncertainty, so the two names say what each is used for. Candidate pool,
  batches of two, 85 evaluations, 25 seeds paired by seed. Keep the reference point text. No kernel or prior
  details and no equations beyond the hypervolume definition and expected hypervolume improvement already in the
  submitted text.
- M4. Resource allocation layer (label `sec:allocation-framework`), 250 words. The decision at each iteration is
  the division of the batch. The balance between exploitation and exploration, which random allocation reaches
  on average. The six balances. One sentence says the LLM agent may instead compose a batch of its own from the
  candidate pool, which it did in 3.2% of its decisions.
- M5. Resource allocation strategies (label `sec:strategies`), 650 words. Fixed balances with random
  allocation, the three schedules, and the three strategies that read the campaign state. The rule-based
  strategy in three sentences. GP-Hedge in two, cited. The LLM agent in about 120 words: the model, what it is
  told, what it is shown, what it returns, with the instructions in the appendix. All strategies that read the
  campaign state receive the same information, including an announced cut.
- M6. Experimental design (label `sec:experimental-design`), 1,100 words in three parts. Constraints: the two
  cuts and the stock limit in about 200 words with the table of which problem is run under which constraint.
  Outcome measures: final hypervolume, NLPD, coverage, mean hypervolume over the campaign, the test set, and a
  distinguishable difference, in about 300 words, The methods do not mention mutual information or the submitted manuscript. A reader of the
  published article has seen neither. Test of what the campaign state predicts (label `sec:predict-methods`), about 450 words. It
  opens with the question the test answers: whether anything a decision-maker could compute during a campaign
  indicates which division of the next batch leads to a better outcome. Then the procedure, the effect of a division, what a feature is with the families named in one sentence and the count,
  the shuffled level, when a feature passes, planted effects, and the gain that random numbers alone produce.
  The list of feature families is in the appendix and the definitions are in the code repository.

### Outline of the appendix

Limit 1,500 words of prose. Three sections.

- A. Ground truth model construction. Kept from the submitted appendix, including its algorithm and its table of
  search ranges. Added under the existing heading for the datasets, which has no text of its own in the submitted appendix:
  held-out checks of the Fe-Co-Ni model, one small table (label `tab:truth-checks`), one
  figure of measured and imputed values (label `fig:measured-imputed`) and one paragraph.
- B. Instructions given to the LLM agent (label `app:prompts`). Two sentences and the instructions verbatim.
- C. Supplementary results (label `app:supplementary_results`). Each item is a table or figure with a note of
  two or three sentences that says what it is and which statement of the main text it supports. No method
  description beyond one sentence.
  - C1. Outcomes of every strategy without a constraint (label `tab:outcomes-full`), which includes NLPD at the
    Pareto front and joint entropy search used alone (cited).
  - C2. Change between neighbouring balances (label `tab:steps`).
  - C3. Each strategy that reads the campaign state against the fixed balance nearest its own, the 39
    comparisons (label `tab:adaptive-full`).
  - C3b. How often the LLM agent chose each division (label `tab:agent-choices`).
  - C4. Peaks of the synthetic problem evaluated (label `tab:peaks`).
  - C5. Feature families with the number of features in each (label `tab:features`), 114 base features of which
    111 vary.
  - C6. Results of the search and planted effects (labels `tab:search`, `tab:detection`).
  - C7. Further checks, one paragraph, one or two sentences of result each (label `app:ucb`): the
    upper-confidence-bound explorer, the decision rule built from the predictive feature, the second search on
    the main campaigns, and mutual information against NLPD.

## 7. Discussion and conclusion

Discussion, limit 1,200 words, six paragraphs.

- D1. What the results establish and the two conditions. The balance sets both outcomes, placement mattered on
  one problem, and strategies that read the campaign state ended where a nearby fixed balance ends, and the
  test of what the state predicts is consistent with that: no feature searched predicted the end of the
  campaign. The paper says "consistent with", not "because". We read this, with the study of Sinha and co-authors, as suggesting two conditions under which a
  decision-maker that adapts during a campaign can be expected to help. The wording is "suggest", and the
  paragraph on Ngo and co-authors says only the first condition can be judged from their paper. First, the right balance or order is
  not known before the campaign. Second, the campaign state carries a signal about the end of the campaign that
  the decision-maker can act on at each step. On our problems the first holds weakly, because 12% exploration is
  safe on all three and order mattered on one, and the second does not hold among the features searched.
- D2. Sinha and co-authors. Constrained problems, where no fixed acquisition function does well on both
  measures, the best differs by problem, and two fixed choices find no feasible alloy. Their adaptive methods
  stay close to the best fixed choice. They state that feasible hypervolume cannot grow until feasible points
  are found, so both conditions hold there. Their bandit and their LLM perform alike.
- D3. Ngo and co-authors, and Hoffman and co-authors. Single objective, one point per iteration, many
  acquisition functions, performance over the whole run. A fixed function ranks very differently by problem in
  Ngo's results, so the first condition holds strongly there, and their LLM beats random selection, which ours
  does not in final outcomes. Hoffman's portfolio is reported to do as well as or better than the best single
  function. In our setting the same method ends where a nearby fixed balance ends. The paper lists the
  differences in setup and does not say which explains the difference.
- D4. De Ath and co-authors, and model accuracy as an outcome of its own. Their conclusion, mostly greedy with
  occasional exploration, agrees with our hypervolume results at 12%. The paper does not claim agreement with
  their finding that the amount of exploration matters little, because at 25% we see a loss on one problem. What we add is the second outcome: the
  same small amount of exploration improves model accuracy. When the model is a product of the campaign, the
  balance is a choice made before the campaign from a curve like figure A, by the person running it.
- D5. What the LLM agent did. Its instructions name both outcomes as scored and give no rule for weighing them.
  It chose one point of each kind in 86.5% of its 11,232 decisions. The paper states this as what the agent
  did and draws no conclusion about why. A choice that is the same in 86.5% of decisions cannot depend much on
  the campaign state, which is consistent with the test of what the state predicts. Its one
  distinguishable difference from random allocation at 50%, an earlier gain in hypervolume on the refractory
  alloy problem, goes with the fact that the agent gave both points to exploration in 6.0% of batches and random
  allocation at 50% did so far more often. The paper prints no figure for random allocation here, because the
  methods describe random allocation in one sentence and a printed frequency would not follow from it (the
  author's decision of 2026-12-12). The agent's figure is given like for like:
  without a constraint on the refractory alloy problem the agent's figure is 2.9% (sheet `steps`, section 6, and
  the appendix table `tab:agent-choices`). The paper does not claim this as the cause.
- D6. Limits, each one specific. Three problems. Batches of two. Two exploratory acquisition functions. Features
  from a defined set. Single decisions, not all sequences. One surrogate model type. The two alloy ground truth
  models are random forests, so their response is piecewise constant and a Gaussian process with a smooth kernel
  is not the right model for it. The final models on the Fe-Co-Ni problem are overconfident, with 80 to 84% of
  true values inside the 90% interval, and we do not claim the cause. The synthetic problem is smooth and gives
  the same answer to question 4. The alloy ground truth models are test functions built from real data and not
  validated predictors of unseen alloys.

Conclusion, limit 350 words, two short paragraphs. The three results: the balance sets final hypervolume and
model accuracy and their tradeoff differs by problem. Placement matters where optima are difficult to discover.
Choosing the balance from the campaign state, by rules, by a portfolio method or by an LLM agent, did not end
better than a nearby fixed balance on these problems, and the campaign state did not predict the end of the
campaign. Then what a practitioner can take from it, in two sentences that the results support: a small fixed
amount of exploration improves the model at little cost in hypervolume, and the balance can be chosen before
the campaign. Last, one sentence on where adaptive choice is expected to help, limited to the two conditions and worded as
  what our results and the two studies suggest, without "only".

## 8. Open items

1. An analysis of the LLM agent's written reasons has not been done. The paper does not refer to one.
2. The response letter's answer on graded difficulty uses the author's wording of 2026-12-12: several synthetic
   problems of different difficulty were screened, and they behaved either like the refractory alloy problem or
   like the synthetic problem that was kept.

## 9. Author's corrections of 2026-12-13 to the methods (these decide wherever anything above differs)

Names.
- After its definition in the methods, the optimizing acquisition function is called EHVI and the exploratory
  acquisition function is called IVR, everywhere in the paper. The definitions introduce the acronyms: expected
  hypervolume improvement (EHVI) and integrated variance reduction (IVR).
- The rule-based strategy, GP-Hedge and the LLM agent are together "the adaptive strategies".
- A stock limit is never called a "level". The default element stock limit gives each element the mass that the
  85 samples of a campaign, 10 g each, would use at the average composition of the design space. A second,
  less restrictive limit gives 25% more. The text says "the element stock limit" and "the less restrictive
  stock limit".

Methods, in order.
1. The opening paragraph of the methods is two sentences. It does not repeat what the last two paragraphs of the
   introduction say about what is tested and how.
2. The generated problems are not mentioned in the methods. Neither is the test of what the campaign state
   predicts (item 14).
3. The table of random forest settings moves to the appendix, beside the table of search ranges, with a caption
   that only says what it is. The methods keep one sentence pointing to it.
4. The sentence that no observation noise is added is removed.
5. The description of the optimization engine is checked against the code (report in the project notes) and
   corrected where the check found a difference.
6. The sentence that begins "The balance between exploitation and exploration" is rewritten so that it reads on
   one pass: the balance of a campaign is the percentage of its experiments chosen by IVR.
7. The balance of 12% is introduced with its reason: it was added because the rule-based strategy and GP-Hedge
   explore about that often, so that each has a fixed balance near its own to be compared with. It is run without
   a constraint and under the two cuts, and not under stock limits.
8. Before the schedules are described, one or two sentences give the reason for them: the same overall balance
   can be reached in more than one way, with exploration spread through the campaign or gathered at its start or
   its end, so we also vary when exploration happens while the balance of the whole campaign stays the same.
   Only then does the text define placement and the three schedules.
9. The control in which the rule-based strategy is replayed from another seed is removed from the methods and
   from the results. Its result is one sentence in the appendix.
10. The division of a batch is defined before the adaptive strategies are described, and that subsection uses
    the term only after the definition.
11. GP-Hedge stays, because a referee asked for an established adaptive method. Its description adds one sentence:
    its credit is the predicted hypervolume gain alone, so nothing in it rewards model accuracy.
12. The caption of the table of problems and constraints only says what the table is.
13. Outcome measures. NLPD is given as a formula. The test set on the Fe-Co-Ni problem is described as it is
    (from the code check). Mean hypervolume over the campaign stays, in one sentence, because results 5.3 and
    5.4 each use it once.
14. The test of what the campaign state predicts is an analysis made after the campaigns, in response to their
    results. It is not in the methods. Results 5.5 opens with why it was done and how, in one paragraph of at most
    170 words: the adaptive strategies gained nothing, so we asked whether the campaign state contains anything
    a decision could have used. From saved states of campaigns on the three problems, each division of the next
    batch is replayed and the campaign continued to its end. The paragraph leads with the three problems of the
    paper. The 60 generated problems are named in one clause as added to widen the test. Remaining detail (the
    shuffled level, what passes, planted effects, the gain that random numbers alone produce) is in one appendix
    item, "How the test of the campaign state was run", of at most 250 words. The limit for 5.5 is 900 words.
