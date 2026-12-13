Numbers sheet `state`. Put `% num: state` on the line above any sentence that uses a number from this sheet.
It covers the test of what the campaign state predicts (plan section 5.6, figure D). The gains of the best
division over the best constant division for each problem are on sheet `steps`, section 2, not here.

## The test

- 198 campaigns: 60 generated problems with 3 seeds each, and the Fe-Co-Ni, refractory alloy and synthetic
  problems with 6 seeds each. Every campaign uses the setup of the main campaigns.
- At 4 iterations of each campaign (792 states in all) each of the three divisions of the next batch is played
  from the same state and the campaign is continued to the end. The effect of a division is the difference in
  an outcome between two divisions played from the same state. Outcomes: hypervolume, NLPD, coverage of the
  90% interval. They are read after the next batch, 2, 4 and 9 batches later, and at the end of the campaign.
- At each of those states the campaign's own division is also continued a second time with different random
  numbers only. The spread between those two continuations is what no decision controls.
- The next-batch effect is also available at every state of every campaign, 7,920 states.
- Features of the campaign state: 114 quantities computed from the evaluated points, their measured values and
  the fitted model, with 770 quantities that describe their history, 884 in all. Families: model
  hyperparameters and leave-one-out errors, Pareto front quantities, quantities for each division (expected
  hypervolume improvement, probability of improvement, variance reduction), properties of the candidate
  points, and the history of past decisions and their outcomes. Each of the 6,441 pairs of the 114 base features is combined in
  six ways (product, ratio in each order, sum and difference of standardized values, product of ranks), and the
  2,415 pairs whose values are all positive also by the difference of their logarithms. With the 884 single
  features this gives 41,945 candidates, and the best of those are combined again with
  every single feature, up to 1.9 million candidates.
- A feature passes when its correlation with the effect is above the largest correlation that the same search
  reaches on shuffled data, in each of three separate groups of problems. Half of the generated problems are
  one group, the other half a second group, and the three named problems the third.
- None of the features uses the ground truth. This was checked.

## What was found

Hypervolume, next batch:
- The hypervolume lost by giving a point to the exploratory acquisition function is larger when the optimizing
  acquisition function expects a larger gain. The features are its expected hypervolume improvement and its
  probability of improvement. Rank correlation about -0.5 on generated problems held out from the search, and
  -0.16 to -0.31 on the Fe-Co-Ni, refractory alloy and synthetic problems.

Hypervolume, later:
- Correlation between the next-batch effect of a division and its effect from the same state later, generated
  problems: 0.59 two batches later, 0.46 after four, 0.24 after nine, 0.11 at the end of the campaign. On the
  three named problems: 0.47, 0.42, 0.37, 0.12.
- The features that predict the next batch have correlations between -0.05 and +0.06 with the effect at the
  end of the campaign.
- No feature passes for the effect of a division on final hypervolume.

NLPD and coverage:
- For NLPD at most one candidate passes at any distance (table below).
- For coverage, candidates pass for the next batch (count in the table below), with correlation about 0.15
  on the generated problems. Nothing passes later.

Planted effects (an effect of known size added to the data and tied to one feature, then searched for):
- Next batch: recovered at 0.025 to 0.1 standard deviations of the effect, depending on the form of the
  planted feature (Table `tab:detection`). For most forms the smallest size is 0.05, which is 0.0010 in
  hypervolume and 0.018 nats in NLPD.
- The forms are a single feature, a ratio of two features, a product of two features, a history of a feature,
  and a property of the candidate points.
- End of campaign: recovered at 0.1 to 0.2 standard deviations for hypervolume, which is 0.0027 to 0.0055, and
  at 0.2 to 0.4 standard deviations for NLPD, which is 0.046 to 0.092 nats.

A second kind of search (gradient-boosted trees on all 884 single features, scored on problems held out from
training): at the end of the campaign, choosing the division it predicts to be best ends below the best
constant division for every outcome.

Number of feature candidates that pass, for the effect of giving one point of the batch to exploration
(the thick lines of figure D):

| Outcome | next batch | 2 batches | 4 batches | 9 batches | end of campaign |
|---|---|---|---|---|---|
| hypervolume | 22,668 | 58 | 0 | 0 | 0 |
| NLPD | 0 | 0 | 1 | 0 | 0 |
| coverage of the 90% interval | 4,114 | 0 | 0 | 0 | 0 |

For the other two comparisons between divisions (thin lines), at most 131 pass at 2 batches, 74 at 4, 2 at 9
and 1 at the end, all for hypervolume, and at most 1 for NLPD at any distance.

## The same test with an upper-confidence-bound explorer

- 192 campaigns: 60 generated problems with 3 seeds, and the refractory alloy and synthetic problems with 6
  seeds. The Fe-Co-Ni problem was not run. The exploration coefficient is 2.
- Next batch, hypervolume: rank correlation -0.33 to -0.39 on held-out generated problems and -0.39 to -0.48
  on the refractory alloy and synthetic problems, from the same features as above.
- Nothing predicts the next-batch effect on NLPD or coverage.
- At 4 and 9 batches and at the end of the campaign no feature passes for any outcome.
