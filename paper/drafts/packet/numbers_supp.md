Numbers for the appendix and supplementary notes. Each section names its tag. Put `% num: <tag>` on the line
above a sentence that uses a number from that section.

## Held-out checks of the Fe-Co-Ni ground truth model (tag `truth`)

Asked for by a referee. The ground truth model of the submitted manuscript was evaluated with a random split
of rows into 80% for training and 20% for testing. The data contain the same composition under several
processing conditions, and part of the property values are imputed by a model, not measured.

For each property a random forest with the same settings was trained on rows where that property was
measured, and evaluated two ways.

| Property | Measured rows | Distinct compositions | Test rows whose composition is also in the training set, random split | R² random split | R² with compositions kept together, 5 folds |
|---|---|---|---|---|---|
| saturation magnetization | 907 | 398 | 74% | 0.96 | 0.95 |
| coercivity (log) | 602 | 221 | 79% | 0.87 | 0.47 |
| hardness (log) | 175 | 91 | 74% | 0.77 | -0.26 |

- With compositions kept together, the model of hardness predicts no better than a constant, and the model of
  coercivity is much less accurate than the random split suggests.
- A ground truth built from these three per-property models has 289 compositions on its Pareto front, against
  1,120 for the ground truth model of the manuscript.
- What the article says: the ground truth model of the Fe-Co-Ni problem is kept as in the submitted manuscript.
  It is a fixed, reproducible test function built from real composition and property data. It is not a
  validated predictor of the properties of unseen alloys, and no conclusion of the article depends on it being
  one.
- A figure shows the distributions of measured and imputed values (label `fig:measured-imputed`).

## Mutual information against model accuracy (tag `balance`)

Mutual information was the second measure of the submitted manuscript. It is computed from the surrogate
model's own uncertainty. Total mutual information collected over a campaign was compared with the NLPD of the
final model, by rank correlation over runs. A positive value means more mutual information goes with a less
accurate model.

- All strategies pooled: +0.37 on the Fe-Co-Ni problem, +0.70 on the refractory alloy problem, +0.24 on the
  synthetic problem.
- Within a single strategy the correlation has no consistent sign. It ranges from -0.74 to +0.37.
- So mutual information does not measure how accurate the model is, and the article uses NLPD and coverage.

## A decision rule built from the one predictive feature (tag `state`)

- The rule gives points to exploration when the features that predict the next-batch loss of hypervolume say
  the loss is small. It was run as a strategy on 30 new generated problems and the three named problems,
  33 problems in all, against every fixed balance.
- It explored 77% of the time.
- Against exploitation only its final hypervolume is lower by 0.045, with a standard error of 0.017.
- Its NLPD and coverage are not distinguishable from those of exploration only, and no outcome is
  distinguishable from the fixed balance of 75% exploration.
- So acting on the only feature that predicts anything does not end better than a fixed balance.

## A second search on the main campaigns (tag `state`)

- In the campaigns with random allocation at 25, 50 and 75%, the number of exploratory points in each batch is
  random, so its effect can be estimated directly. The change in hypervolume and in NLPD over the next 3
  batches, the next 8 batches and to the end of the campaign was regressed on that number, on features of the
  campaign state, and on their products, with the regression penalised to keep few terms and scored on runs
  held out from fitting.
- The products of features with the number of exploratory points raise the explained variance on held-out
  runs by at most 0.023 for any problem, constraint and outcome, and by at most 0.007 for an outcome at the
  end of the campaign. The features kept differ from problem to problem.

## Joint entropy search used alone (Table `tab:outcomes-full`, tag `outcomes`)

- An information-based acquisition function, run alone as a referee asked. Values are in the table.
- Fe-Co-Ni problem: final hypervolume 0.849 and NLPD 0.431. Exploitation only: 0.859 and 0.842.
- Refractory alloy problem: final hypervolume 0.928 and NLPD 0.198. Exploitation only: 0.972 and 0.411.
  Random allocation at 25%: 0.962 and 0.126.
