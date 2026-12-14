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
| budget cut, budget and time cut | A reduction of the remaining budget, or of both the time limit and the budget, made during a campaign. | BUDGET, DUAL |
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
subsections together stay within 2,400 words. The limit for each is given in its heading line.

### 5.1 Design space and objective space structure

Limit 500 words. Kept from the submitted manuscript with the problem names of section 2. One paragraph is added
for the synthetic problem.

- P1. Knows: the two alloy problems. Learns: the synthetic problem has a smooth response and three peaks
  narrower than the spacing of the composition grid, which a model built from few points misses, and this is why
  it is included. Evidence: `fig:design-synthetic`. Leaves open: how campaigns behave on the three problems.

### How subsections 5.2 to 5.5 are written (author's instruction of 2026-12-13)

Each subsection is organised around the trends listed for it, which are the statements the discussion builds
on. One paragraph per trend, opened by the trend. The data are in Table `tab:outcomes` (main text, final
hypervolume and NLPD of every strategy without a constraint, with an asterisk where a value is distinguishable
from exploitation only) and in figures A to D. The prose does not go through the problems, strategies or
balances one at a time, does not open paragraphs or sentences with "On the X problem", and does not say for
each comparison whether it is distinguishable. A number is quoted only as evidence for the trend of its
paragraph, two or three per trend. A cause is given only where the data show it, and what a trend implies is
left for the discussion. Captions follow section 7 of the skill file: what the figure is, how to read its marks,
and the one or two takeaways, in at most 80 words.

### 5.2 Effect of the balance between exploitation and exploration on final hypervolume and surrogate model accuracy

Limit 400 words. Answers questions 1 and 2. Evidence for the whole subsection: figure A and Table `tab:outcomes`,
with the paired steps in the appendix (`tab:steps`).

- P1. Trend: more exploration gives a more accurate surrogate model on every problem. NLPD is lower than that of
  exploitation only at every balance with any exploration, on all three problems. Evidence to quote: Fe-Co-Ni
  0.84 at 0% to 0.45 at 50%, and the synthetic problem, where exploitation only ends near 21 and every other
  balance below 1. Most of the gain on the alloy problems comes by 50%.
- P2. Trend: what that accuracy costs in final hypervolume differs between the problems, so no one balance suits
  all three. On the Fe-Co-Ni problem final hypervolume is not distinguishable from exploitation only up to 50%
  and falls beyond it, to 0.775 for exploration only against 0.859. On the refractory alloy problem it falls
  from the first step, and the loss is already distinguishable at 25% (0.962 against 0.972). On the synthetic
  problem no fixed balance with random placement is distinguishable from exploitation only in final hypervolume,
  and the highest mean is at 12%.
- P3. One or two sentences that name the tradeoff between hypervolume and model accuracy, defined here: in each
  panel of figure A the balance with the highest mean final hypervolume is not the one with the lowest NLPD.
  Hands over to placement: these balances were placed at random through the campaign.

### 5.3 Effect of the placement of exploration and exploitation within a campaign

Limit 400 words. Answers question 3. Evidence: figure B, Table `tab:outcomes` (rows "Fixed schedule"), and the
appendix table of peaks evaluated (`tab:peaks`).

- P1. Trend: at a fixed balance, where the exploration falls changes when hypervolume is gained and changes the
  end by about 0.01 or less on the alloy problems. At 50%, exploring first or last ends within about 0.01 of
  random placement in final hypervolume on both alloy problems, with exploring first delaying the gain during
  the campaign (figure B, top row). The initial-exploration schedule on the alloy problems ends
  indistinguishable from exploitation only in final hypervolume.
- P2. Trend: the exception is the synthetic problem, where two exploratory batches at the start raise final
  hypervolume to 0.681, against 0.516 for exploitation only and 0.582 for random allocation at 12%. Reasoning,
  stated once: the schedule's balance of 5% lies between those two and it ends above both, so the gain comes
  from where the exploration is placed and not from the balance. Campaigns under this schedule go on to
  evaluate more of the narrow peaks, 0.72 per run against 0.32 for exploitation only, and none of those peaks is
  evaluated during the two exploratory batches themselves, so the peaks are found afterwards by EHVI working
  from a model first built on exploratory points. Limits in the same paragraph: random allocation at 12%
  evaluates about as many peaks (0.64) and still ends lower, so the count of peaks does not account for the
  whole gain; the schedule was not tuned, no other length was tried, and it was run only without a constraint.
- P3. Trend, in two sentences: the initial-exploration schedule also ends with a lower NLPD than exploitation
  only on all three problems. Hands over: whether a decision-maker can find such moments from the campaign
  state.

### 5.4 Performance of the adaptive strategies

Limit 500 words. Answers the first half of question 4. Evidence: figure C, Table `tab:outcomes` (rows "Adaptive
strategy"), and the appendix tables `tab:adaptive-full` and `tab:agent-choices`.

- P1. Trend: each adaptive strategy ends where a fixed balance near the one it chose ends. The rule-based
  strategy and GP-Hedge explore 4 to 12% of the time and the LLM agent close to 50%, and in figure C each marker
  lies along the curve of fixed balances at its own balance. Evidence to quote: over all problems and
  constraints there are 39 comparisons of a strategy with the fixed balance nearest its own. Final hypervolume
  is distinguishable in 3, two higher and one lower, about what chance gives at a threshold of two standard
  errors. NLPD is distinguishably higher in 4 and lower only where the nearest fixed balance is exploitation
  only. One sentence: replaying the rule-based strategy's decisions from another seed on the synthetic problem
  gives indistinguishable outcomes (`tab:outcomes-full`).
- P2. Trend: the LLM agent behaves as a fixed balance of 50%. It gives one experiment to each acquisition
  function in 86.5% of its decisions, and stays between 45 and 55% exploration in every quarter of a campaign
  without a constraint, the first two batches included, so it does not concentrate exploration at the start.
  Its outcomes are those of random allocation at 50% (Fe-Co-Ni 0.855 against 0.849 in final hypervolume, 0.52
  against 0.45 in NLPD). One clause for the single exception without a constraint: a mean hypervolume over the
  campaign higher by 0.012 on the refractory alloy problem.
- P3. Trend: a budget cut or an element stock limit does not change either statement. These constraints change
  during a campaign, so they are the case tested that should most favour
  adapting. Under them the curve of fixed balances is lower on the alloy problems and the markers still lie
  along it (figure C, bottom row). The counts in P1 include these cases. Closing sentence, the answer: choosing
  the balance from the campaign state gives no gain in final hypervolume or NLPD over a nearby fixed balance
  beyond what chance gives.

### 5.5 Predictability of the effect of a division of a batch from the campaign state

Limit 550 words. Answers the second half of question 4. Evidence: figure D, and the appendix tables
`tab:search` and `tab:detection`.

- P1. Motivation and test in at most four sentences. The adaptive strategies gain nothing, so we ask whether the
  campaign state holds the information they would need. From one campaign state each of the three divisions of
  the next batch is played and the campaign continued, on the three problems and on generated problems, and
  41,945 candidate features of the state are searched for any whose correlation with the effect of a division
  is above the shuffled level in every group of problems. Details are in the appendix.
- P2. Trend: the campaign state predicts the effect of a division on the next batch. For hypervolume 22,668
  candidates pass, and they are features that measure how much hypervolume EHVI expects, which predict the
  hypervolume lost by giving one experiment to IVR. For coverage 4,114 pass.
- P3. Trend: it does not predict the effect later in the campaign. For hypervolume 58 candidates pass two
  batches later and none at four batches, nine batches or the end. For coverage none pass after the next batch,
  and for NLPD at most one at any distance. The search recovers planted effects of stated size
  (`tab:detection`), so this is not a failure to detect. One sentence: the same holds with an
  upper-confidence-bound explorer in place of IVR.
- P4. Trend: one better decision has little to gain. The best of the three divisions tried gains 0.006, 0.002
  and 0.022 in final hypervolume over the best constant division on the Fe-Co-Ni, refractory alloy and synthetic
  problems, and random numbers alone produce 0.012, 0.001 and 0.018. This compares single decisions and is not a
  bound over sequences of decisions. Closing sentence, the answer to question 4: on these problems the campaign
  state does not indicate which division improves the end of the campaign.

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
  campaign state receive the same information. A cut only changes the number of evaluations left. Never write that a cut is announced, shown or told to a strategy.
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

## 7. Discussion and conclusion (rewritten 2026-12-13 on the author's instruction)

The earlier discussion was mostly comparison with other studies, written as claim then evidence. The author
rejected it. Section 2a of the skill file gives the reasoning this plan follows: the results are the building
blocks, the discussion is the construction of the reader's understanding, and the conclusion is the finished
picture.

What the reader should hold at the end (the pyramid, for the writer's orientation, never quoted):
on these problems, built to stand for ordinary materials optimization problems, mixing exploration with
exploitation does help, and the help is an exchange of a little hypervolume for a more accurate model, cheap at
first and dearer with every step. The two acquisition functions compete for experiments, because each serves
one of the campaign's two goals. Only where one goal depended on the other, on the synthetic problem, did they
cooperate, and then the moment that mattered was the start. With a steady exchange and no later moment that
matters, an adaptive strategy has nothing to find, and the campaign state holds nothing that tells it where
to look. Whether adaptation pays is therefore a property of the problem and of the campaign's goals, and the
open question is how to tell in advance which kind of problem one has.

Panel letters, used in the text although the figures do not carry them yet. `fig:balance`: a Fe-Co-Ni, b
refractory alloy, c synthetic. `fig:placement`: a to c the top row at 50% in that order of problems, d to f the
bottom row. `fig:adaptive`: a to c the three problems without a constraint, d the agent's exploration by
quarter, e to h the bottom row. `fig:predict`: a the count of passing features, b the gain in final
hypervolume, c the gain in NLPD. Write "Fig.~\ref{fig:placement}a--c".

### Discussion, limit 1,400 words, seven paragraphs

Voice: the authors talking the reader through it, "The first effect we observe across the problems is ...".
Each paragraph opens by linking to what the reader now holds. No values restated beyond the few named below.
Claims are soft where marked "theory".

- D1. The exchange between hypervolume and model accuracy. Mixing does give a benefit, and the benefit is a
  more accurate model. The first exploration is close to free and each further step buys less accuracy for
  more hypervolume. From Table `tab:outcomes`, in the measures' own units: on the Fe-Co-Ni problem going from 0%
  to 50% lowers NLPD by 0.39 for 0.010 of final hypervolume, and going from 75% to 100% costs 0.052 of final
  hypervolume and lowers NLPD no further. So there is a region of small balances where the exchange is at its
  best, and a person who values both outcomes would choose there. Do not express this as percentages of both
  measures, because NLPD passes through zero. Tag: balance.
- D2. Where more exploration did not give a better model. The trend in D1 has exceptions and the paper says
  so: on the Fe-Co-Ni problem exploration only ends with an NLPD no lower than 75% (0.38 against 0.34, not
  distinguishable), and on the synthetic problem 25% ends with a higher NLPD than 12% (0.89 against 0.50,
  distinguishable). Theory, stated as untested: IVR places points without regard to the measured values, so it
  does not concentrate where the response changes fastest, and the few points EHVI places in high-performing
  regions may repair the model there. On the synthetic problem NLPD is dominated by a few compositions near the
  peaks and varies widely between seeds, so its order between neighbouring balances is less reliable than on the
  alloy problems. Three or four sentences. Tag: balance, steps.
- D3. Why a better model does not become a higher hypervolume. A campaign here has two goals, hypervolume and
  accuracy over the whole design space, and each acquisition function serves one. EHVI already measures where
  the Pareto front is, so accuracy gained elsewhere does not help it. The two therefore compete for
  experiments (theory, reasoning not measurement). How much exploration a problem affords before hypervolume
  falls differs between the problems, and the structure of their design spaces (Section 5.1,
  `fig:design-objectives`) is a possible reason, offered in one or two sentences as a side remark: the
  refractory alloy front is a small contiguous cluster, the Fe-Co-Ni front is spread out.
- D4. Placement, speed, and the one case of cooperation. On the alloy problems placement changes when
  hypervolume is gained and not where the campaign ends: exploring first reaches the same final hypervolume
  later (`fig:placement`a--c; mean hypervolume over the campaign 0.764 against 0.825 for random placement on the
  refractory alloy problem), which matters to anyone who may have to stop early. The synthetic problem is the
  turn of the argument: there, exploring first let EHVI find narrow peaks afterwards from a model built on
  spread-out points, so one goal depended on the other and the acquisition functions cooperated. The alloy
  problems have no optima of that kind, and no moment at which exploration is worth more than at another.
  Tag: initial.
- D5. Why adapting found nothing. This follows from D1 to D4, and the paragraph says so: with a steady
  exchange and no special moment, an adaptive strategy has nothing to find, and where a moment was special it
  was the start, which a fixed schedule captures without reading anything. The adaptive strategies ended where
  a nearby fixed balance ends. The LLM agent, asked to weigh both outcomes with no rule for doing so, gave one
  experiment to each acquisition function in 86.5% of its decisions, which is a fixed balance in practice. Then
  two or three sentences on other studies, with citations and no description of their methods or problems:
  adaptive selection among acquisition functions has been reported to help elsewhere
  (`hoffman2011portfolio`, `ngo2026adaptive`, `sinha2026portfolio`), and the difference we would point to is
  whether the campaign's goals make the acquisition functions cooperate, as when feasible candidates must be
  found before their hypervolume can grow. Tag: steps.
- D6. Why the campaign state does not help, and what to do. After seeing that adaptation did no better than a
  fixed balance, we asked whether the state held any signal a strategy could have used. The effect of a
  division is predictable one batch ahead and gone within four (`fig:predict`a). Theory: later batches make up
  for an earlier choice, since EHVI goes on to take the gain an exploratory batch passed over. For someone
  running a campaign: a small fixed amount of exploration, 12% here, gives a more accurate model at no
  distinguishable cost in final hypervolume on any of the three problems. Exploring first is worth trying where
  optima may be difficult to discover. The cost of an adaptive layer was not repaid on these problems.
- D7. Limits, short, kept from the earlier text and trimmed to at most 160 words: three problems, batches of
  two, one exploratory acquisition function outside the test of the campaign state, features from a defined
  set, single decisions and not sequences, one type of surrogate model, random-forest ground truth models with
  a piecewise-constant response, overconfident final models on the Fe-Co-Ni problem (80 to 84% inside the 90%
  interval, `tab:outcomes-full`), and the alloy ground truth models are test functions and not validated
  predictors.

### Conclusion, limit 380 words, three paragraphs, no citations, no figure references

- C1. Recap, three to five sentences: what was tested, on which kinds of problem (two alloy problems built from
  real data to stand for ordinary materials optimization problems, and a synthetic one), with which outcomes,
  and which strategies.
- C2. The outcomes, stated firmly, and what they mean. Mixing exploration with exploitation gives a more
  accurate model, cheaply at small balances and at growing cost beyond. Placement changed the end only where
  optima were difficult to discover, and there exploring first helped exploitation for the rest of the
  campaign. That happened on the synthetic problem and on neither alloy problem. Adaptive strategies, an LLM
  agent included, did no better than a fixed balance, with or without constraints, and the campaign state held
  nothing that predicts the end of a campaign. The meaning: acquisition functions cooperate when one goal of
  the campaign depends on another, and compete when the goals are separate, as hypervolume and model accuracy
  were here. Adaptation has something to offer only in the first case.
- C3. Future direction, at most a quarter of the section: the results here and those reported elsewhere fall
  on two sides of a line. Finding a way to tell, before a campaign is run, on which side a problem and its
  goals lie would say when an adaptive approach is worth its cost. One more sentence at most.

### Flow pass over results 5.2 to 5.5

Small edits only. Add or adjust the opening and closing sentences of a subsection so that each hands over to
the next and the last hands over to the discussion. Cite panels by letter. Change no number and add no claim.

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
