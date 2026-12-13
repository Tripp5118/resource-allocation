# Facts for the methods section

What was run and how, in the paper's names. Everything here may be stated in the methods. Nothing else may be.
Whole numbers on this sheet are settings and need no `% num:` line. This file is written by hand and is not
regenerated.

## Campaign setup

- A campaign starts from 5 initial points and runs 40 iterations of 2 points each, 85 evaluations in total.
- 25 seeds per strategy and problem. Each seed has its own initial design, shared by all strategies within
  that seed, so comparisons between strategies are paired by seed.
- Surrogate model: one independent Gaussian process per objective, refit from the same starting values at
  every iteration by maximizing the marginal likelihood with priors. Squared-exponential kernel with one
  lengthscale per input dimension, prior variance fixed at 1, a fitted constant mean and a fitted noise term.
  Inputs are scaled to the unit cube. Objectives are standardized with constants fixed once per problem.
  The implementation is BoTorch.
- The measured value of a composition is the output of the ground truth model. No observation noise is added.
- Candidate pool: 5,000 compositions drawn from the design space at each iteration.
- Optimizing acquisition function: batch expected hypervolume improvement in its logarithmic form, estimated
  with 256 Monte Carlo samples on the refractory alloy and synthetic problems and 128 on the Fe-Co-Ni problem.
- Exploratory acquisition function: integrated variance reduction. It scores a point by the reduction in
  predictive variance, averaged over the candidate pool, that evaluating the point would give. The two points
  of a batch are chosen one after the other. The score depends on where a point is and not on the value that
  will be measured there.
- The decision at each iteration is the division of the batch. The batch for each of the three divisions is
  computed, and the strategy chooses one. In the division with one point of each kind, the optimizing
  acquisition function chooses its point first and the exploratory acquisition function chooses the second
  point from the remaining candidates.
- The 5 initial points of a seed are drawn at random from the design space.
- The reference point and the two alloy problems with their ground truth models are as in the submitted
  manuscript.

## Problems

- Fe-Co-Ni problem and refractory alloy problem: unchanged from the submitted manuscript.
- Synthetic problem: five components, each from 0 to 100% in steps of 5%, 10,626 compositions. Two
  objectives, both maximized. The first objective is linear in composition with two broad Gaussian bumps of width 0.1 and height 1.0.
  The second is linear plus quadratic in composition. A width is the standard deviation of the Gaussian, in units of composition fraction, and distances between
  compositions are Euclidean in the same units. Three narrow Gaussian peaks of width 0.05 and height
  0.5 are added to both objectives, each on a low, wide rise of width 0.15 and height 0.1. The peak width is
  just under the distance between neighbouring compositions of the composition grid, 0.071. The peaks are
  centred on compositions at least 0.3 away from every composition of the Pareto front of the function
  without peaks, and are placed so that each lies on the Pareto front and accounts for 2 to 25% of the
  hypervolume of the full Pareto front. The response is smooth, unlike the piecewise-constant response of the random forest
  ground truth models of the alloy problems.
- Generated problems: 60 problems drawn from a random generator that varies the number of components, the
  strength of the tradeoff between objectives, and the presence of bumps, fine texture, narrow peaks and
  noise. They are used only in the test of predictability.

## Strategies

Defined in the plan's table of names. Additional facts:

- Random allocation: every decision comes from a seeded random number generator and uses nothing from the
  campaign. The percentages are 12, 25, 50 and 75%. The methods describe random allocation in one sentence:
  the experiments of each batch are assigned to the two acquisition functions at random so that the stated
  percentage is exploratory on average. Do not state how often a batch is of one kind. At 50% each of the
  three divisions is drawn in about a third of the batches.
- Exploration-first schedule: both points exploratory while more than 75% of the budget and time remains, one
  of each down to 25%, both optimizing below 25%. After a cut it plans again over what remains and never moves
  back to an earlier phase. The fraction remaining is the smaller of budget remaining over starting budget and
  time remaining over starting time, computed at every iteration.
- Exploitation-first schedule: the same phases in reverse order.
- Initial-exploration schedule: two iterations with both points exploratory, then exploitation only.
- Rule-based strategy: rules checked in order at each iteration. After an iteration that used exploration,
  exploit. With fewer than 25 evaluations left, exploit. If the last two exploitation-only iterations added no
  point to the Pareto front, make both points exploratory. If the hypervolume gained per point added to the
  Pareto front has fallen three times in a row, make one point exploratory. Otherwise exploit. The thresholds
  are the same on every problem and were set once. The rules are those the LLM of the submitted manuscript was
  instructed to follow.
- The rule-based strategy replayed from another seed: plays the sequence of divisions that the rule-based
  strategy produced on a different seed, so it explores as often and ignores its own campaign.
- GP-Hedge, after Hoffman, Brochu and de Freitas (2011): each division is credited at every iteration with the
  percentage hypervolume gain the model predicts for its batch. The division is drawn with probability
  proportional to the exponential of its cumulative credit.
- LLM agent: Claude Opus 5.5, called once per iteration. Its instructions state how the system works and how
  the campaign is scored, on final hypervolume and on the NLPD and coverage of the final model, and give no
  rule about when to explore. Each call shows the campaign state: evaluations left including any announced
  cut, the history of past batches with their outcomes, and the batch of each division with its predicted
  hypervolume gain and its predicted reduction in predictive variance. The divisions are listed in a random
  order that changes at every call. The agent can run code on tables of the candidate pool and of the history,
  and can score a batch of its own composition. It commits a number of exploratory points, or two candidate
  points of its own choice, with a written reason and a prediction that it is shown again at the next
  iteration. The full instructions are in the appendix.
- Every strategy that reads the campaign state receives the same information, including an announced cut.
- Realized exploration: rule-based strategy 5 to 12%, GP-Hedge 4 to 12%, LLM agent 45 to 57%.

## Constraints

- Each point costs 100 units of budget. The starting budget and time limit allow exactly 40 iterations.
- Budget cut: at iteration 15 the budget is reduced so that 10 more iterations remain.
- Budget and time cut: at iteration 11 the time limit is reduced so that 17 iterations remain, and at
  iteration 16 the budget is reduced so that 8 remain.
- A cut changes the number of evaluations left. The paper never says a cut is "announced", "shown" or "told" to a strategy. It says at most that a strategy uses the number of evaluations left.
- Element stock limit: each sample is 10 g. The starting stock of an element is the level times 85 samples
  times the mean mass of that element per sample over the design space. Levels 1.0 and 1.25. A composition is
  removed from the candidate pool when a batch of two such samples would use more of an element than remains.
  A campaign ends early when fewer than two candidates remain, and its outcomes are computed from what it
  evaluated.
- Under stock limits one more strategy is run: exploitation only with each candidate's expected hypervolume
  improvement divided by a cost that rises as the stock of its elements runs down.

## Which strategies are run where

Every row is run with 25 seeds.

| Problem | No constraint | Budget cut | Budget and time cut | Stock limit, level 1.25 | Stock limit, level 1.0 |
|---|---|---|---|---|---|
| Fe-Co-Ni | yes | yes | yes | yes | yes |
| Refractory alloy | yes | yes | yes | yes | yes |
| Synthetic | yes | no | no | yes | yes |

The stock limits are applied without a cut. Exploitation only, exploration only, random allocation at 25, 50
and 75%, the exploration-first schedule, the rule-based strategy, GP-Hedge and the LLM agent are run in every
cell marked yes. Exceptions: random allocation at 12% and the exploitation-first schedule are not run under
stock limits. The initial-exploration schedule is run only without a constraint. The rule-based strategy
replayed from another seed is run only on the synthetic problem without a constraint. Exploitation weighted
by the cost of depleting stock is run only under stock limits. Joint entropy search used alone, a
supplementary comparison with an information-based acquisition function, is run without a cut, with and
without stock limits.

## Outcome measures

- After a campaign, the model is refit on all 85 evaluated points and scored against the ground truth.
- Final hypervolume, NLPD, coverage of the 90% interval and mean hypervolume over the campaign: as defined in
  the plan's table of names.
- Test set for NLPD and coverage: every composition of the design space on the refractory alloy and synthetic
  problems, and 5,000 compositions chosen once on the Fe-Co-Ni problem. It is the same for all strategies.
- A difference between two strategies is the mean over seeds of the paired difference, with its standard
  error. A difference is called distinguishable from seed-to-seed variation when it is larger than about two
  standard errors.
- Mutual information is not mentioned in the methods. The appendix gives its comparison with NLPD in one or two
  sentences, introducing it as a measure of information gain computed from the surrogate model's own uncertainty.

## Test of what the campaign state predicts

Sheet `numbers_state.md` describes the test and its counts. For the methods:

- Of the 114 base quantities, 3 are a kernel parameter that this model does not have, and they are constant.
  The methods say 114 quantities are computed and 111 vary. The full list is Table `tab:features` of the
  supplementary information.
- The held-out checks of the Fe-Co-Ni ground truth model are in the appendix section labelled
  `app:truth_datasets`.
- Citation keys: GP-Hedge `hoffman2011portfolio`; BoTorch `Balandat2020`; batch expected hypervolume
  improvement `Daulton2020` and its logarithmic form `Ament2023`; integrated variance reduction `Cohn1996` and
  `Seo2000`; joint entropy search `Tu2022`.

- The campaigns of the test use the same model and acquisition functions as the main campaigns. They differ in
  using one fixed candidate pool per campaign. Each campaign follows a fixed balance of 0, 25, 50, 75 or 100%.
- All three divisions are played from the same state at iterations 2, 8, 16 and 26 and continued to the end
  with the same later decisions.
- The level reached by shuffled data comes from 25 shuffles of the effect within each problem.
- Before any result was examined, the test code and the pass rule were fixed, and three checks were passed:
  the test reproduces the batches and outcomes of the main campaign code exactly, repeated branches give
  identical results, and no feature changes when the ground truth is replaced by random numbers.
- The gain that random numbers alone produce: at each state the campaign's own division is continued twice
  with different random numbers. From the spread between the two, the expected largest of three such
  continuations is computed. It is what choosing the best of three divisions would appear to gain if the
  divisions did not differ.
- The random numbers of a campaign are those used to estimate the optimizing acquisition function by Monte
  Carlo sampling. Two continuations with different random numbers start from the same data and the same
  division and differ only in those samples.
- A decision rule built from the best next-batch feature was also run as a strategy on 30 new generated
  problems and the three named problems. Its results are supplementary.

## Corrections from a check of the methods against the code (2026-12-13)

Where this section and anything above differ, this section is right.

- Candidate pool: at each iteration, 5,000 compositions are drawn from the design space with a Sobol sequence,
  and compositions already evaluated are removed.
- Initial points: 5 compositions drawn at random from the design space, one draw per seed, shared by all
  strategies.
- Seeds: 25 per problem and constraint. The campaigns without a constraint, with the budget cut, and with the
  budget and time cut use different lists of 25 seeds. The stock limit campaigns use the seeds of the campaigns
  without a constraint.
- Reference point: the hypervolume that is reported uses the fixed reference point of the submitted text. Inside
  EHVI the reference point is recomputed at each iteration as the smallest value of each standardized objective
  on the current Pareto front, minus 0.1.
- IVR averages the reduction of predictive variance over 1,000 compositions of the candidate pool, summed over
  the objectives.
- Random allocation at 12, 25 and 75%: each of the two points of a batch is given to IVR with that probability.
  At 50%: one of the three divisions is drawn with equal probability. Both give the stated balance on average.
- Rule-based strategy, exact rules, checked in this order at each iteration. (1) After an iteration that used
  IVR, both points go to EHVI. (2) When fewer than 25 evaluations will be left after the current batch, both
  points go to EHVI. (3) If the Pareto front has the same number of points as it had before the last two
  iterations that used EHVI only, both points go to IVR. (4) If the hypervolume gained per point added to the
  Pareto front has fallen in each of the last two such iterations, one point goes to IVR. (5) Otherwise both
  points go to EHVI. The rule looks back over at most 8 iterations.
- GP-Hedge: after each iteration the model is refitted, and each division is credited with the hypervolume
  gain, in percent, that the refitted model's mean prediction gives for the batch that division proposed at the
  previous iteration. A division is drawn with probability proportional to the exponential of its cumulative
  credit. It reads no budget, time or announced cut.
- LLM agent: it makes one decision per iteration, in up to six calls to the model, because it may run code and
  score batches before it commits. It returns the number of exploratory points, or two candidate compositions
  of its own choice, with a written reason and a prediction.
- What the adaptive strategies are told: the rule-based strategy and the LLM agent are told of a cut one
  iteration before it takes effect, through the number of evaluations left. GP-Hedge is not. Do not write that
  all three receive the same information. Write what each receives.
- Budget and time: the budget is 100 units per evaluated composition and the time limit counts iterations. Both
  start at values that allow 40 iterations. The budget cut reduces the budget at iteration 15 so that the
  campaign ends after iteration 25, with 55 evaluations. The budget and time cut reduces the time limit at
  iteration 11 and the budget at iteration 16, and the campaign ends after iteration 24, with 53 evaluations.
- Schedules under a cut: the exploration-first and exploitation-first schedules measure their phases against
  the resources that remain and never return to an earlier phase.
- Element stock limit: the starting stock of an element is the mean, over all compositions of the design space,
  of the mass of that element in one 10 g sample, times 85 samples. The less restrictive limit is 1.25 times
  that. A composition leaves the candidate pool when a batch of it would use more of an element than remains.
  A campaign ends when no more than two compositions remain in the pool, so campaigns under a stock limit
  evaluate fewer than 85 compositions: between 53 and 83 under the default limit (median 81 on the Fe-Co-Ni
  problem, 63 on the refractory alloy problem, 83 on the synthetic problem) and between 67 and 85 under the less
  restrictive limit.
- NLPD: the surrogate model is refitted to all evaluated compositions of a campaign. For objective $m$ and test
  composition $i$, with predictive mean $\mu_{im}$ and predictive variance $v_{im}$ (including the fitted noise)
  on the standardized objectives and true value $y_{im}$, NLPD is the mean over test compositions and objectives
  of $\tfrac{1}{2}\ln(2\pi v_{im}) + (y_{im}-\mu_{im})^2/(2 v_{im})$. Coverage of the 90% interval is computed
  from the same predictive distributions.
- Test set: every composition of the design space on the refractory alloy problem (9,454) and the synthetic
  problem (10,626). On the Fe-Co-Ni problem, 5,000 compositions drawn once with a Sobol sequence from its 331,227
  compositions. The test set is the same for every seed and strategy and may include evaluated compositions.
- Mean hypervolume over the campaign: the hypervolume ratio at the start of each iteration, averaged from the
  initial points to the start of the last iteration.
- The rule-based strategy replayed from another seed uses the sequence of divisions that the rule-based
  strategy produced on the next seed in the list, on the synthetic problem without a constraint. Its result
  belongs to the appendix only: final hypervolume and NLPD indistinguishable from the rule-based strategy.
