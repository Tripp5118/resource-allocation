# Why no feature of the state tells which split pays over the campaign

This note covers the branching test bed (`analysis/testbed.py`, checks and results in `docs/testbed_log.md`). It
argues, from the GP the paper uses and from measurements, that no function of the data collected so far predicts
which split (k = 0, 1 or 2 IVR points in a q = 2 batch) gives the better end-of-campaign HV, NLPD or coverage, beyond
what a fixed share already does. It also says what can be predicted (the cost in HV of an IVR point over the next one
to four batches) and why that does not carry to the end.

All numbers are from the full data set: 198 branching campaigns (60 generated instances x 3 seeds, MP-D, Fe-Co-Ni
(Magnets) and SYN-PEAKS x 6 seeds) and 690 fixed-share campaigns. Tests and settings: `docs/testbed_log.md`.

## 1. What every feature can depend on

At iteration t the campaign has n = 5 + 2t evaluated inputs X_t (scaled to [0,1]^d with fixed pool bounds) and noisy
observations Y_t, standardized with constants fixed once per problem (mean and sd of 100 random pool points). One
GP per objective j (`GPModelManager.fit_model`, BoTorch 0.17.2 `SingleTaskGP`, no outcome transform):

    f_j ~ GP(c_j, k_j),   k_j(x, x') = exp( -sum_i (x_i - x'_i)^2 / (2 l_ji^2) ),   y = f_j(x) + e,  e ~ N(0, s_j^2)

The prior variance is fixed at 1 (no output-scale parameter). The hyperparameters theta_j = (l_j1..l_jd, s_j^2, c_j)
are refit every iteration by maximizing the log marginal likelihood plus the log priors (LogNormal on each
lengthscale with location growing with sqrt(d), lengthscale floor .025; LogNormal(-4, 1) on the noise), from the
same starting values each time, so theta_t is a deterministic function of (X_t, Y_t). The posterior is

    m_t(x)     = c + k(x, X)(K + s^2 I)^-1 (Y - c)
    C_t(x, x') = k(x, x') - k(x, X)(K + s^2 I)^-1 k(X, x')

Two facts follow.

(a) C_t depends on the observed values only through theta_t. The posterior variance anywhere, the IVR score (the
pool-averaged reduction of C_t from adding a point) and every variance-reduction feature are functions of X_t and
theta_t alone.

(b) Every quantity a controller can compute at t is a function of D_t = (X_t, Y_t) and the seeded random numbers:
theta_t, m_t, C_t, the qEHVI batch (from m_t, C_t, the current front and Monte Carlo samples), the IVR batch,
posterior samples, leave-one-out residuals, and any history of these. `testbed.features()` is such a function; test
T4 checked that every one of its outputs is unchanged when the truth everywhere and the observations at unevaluated
points are replaced with random numbers.

## 2. What the effect of a split depends on

Let B_k be the batch with k IVR points and O_k the outcome (HV of the measured points, pool NLPD or coverage of the
refit GP) h batches later. Write the unknown function as f = m_t + g. Under the model, g given D_t is a GP with mean
0 and covariance C_t, independent of everything else in D_t. O_k depends on D_t and on g: at the batch points (what
the batch measures), at every later point (what later batches measure) and over the pool (what NLPD and coverage
score). A feature F(D_t) can only predict O_k - O_k' through E[O_k - O_k' | D_t]; the part driven by g is, under
the model, independent of every feature. The largest achievable squared correlation of any feature with the effect
Delta is therefore

    R^2_max = Var( E[Delta | D_t] ) / Var( Delta ).

This is not zero in general: when the model is right, E[Delta | D_t] varies with D_t (it is what a Bayes-optimal
lookahead computes). The argument bounds what is predictable by how much of Delta is driven by g, and the
measurements in section 4 estimate that share directly.

Why g dominates for the exploration arm. IVR picks the points that most reduce C_t averaged over the pool. Those are
points where C_t(x, x) is large and k(x, X) is small, so m_t(x) is close to the prior mean c and the measured value
is close to c + g(x): a draw the data do not inform. Whether that measurement helps HV (does it land on or near the
front?) or NLPD (does it reveal a region where the GP is wrong?) is decided by g at and around those points, which is
exactly the part of f that D_t does not determine. The qEHVI arm is the opposite case: its points are chosen where
m_t is high and the expected improvement is computed from m_t and C_t, so its short-term value is partly predictable
from D_t; this is the one effect the search does find (section 4).

Why misspecification makes it worse. The truth is not a draw from this GP. The generated problems contain narrow
hidden peaks (width .04-.08) that a stationary RBF kernel with lengthscales held near sqrt(d)-scaled prior values
cannot represent until a point lands in them, and the real problems have structure no stationary kernel describes.
E[Delta | D_t] computed under the model is then not the true conditional expectation, and the part of the truth that
decides whether exploring pays (an unseen peak, a region where the kernel is wrong) is by definition not yet in the
data. No function of D_t can see it before a point is measured there.

Why one-step predictability does not carry to the end. The effect of one batch on the end outcome passes through
every later refit and every later batch. A one-step difference in data (two different points) changes theta, which
changes every later batch; after a few batches the two branches have measured different points and the end outcomes
differ by an amount that also arises when only the Monte Carlo random numbers differ (section 4, replicate branches).

## 3. What the best possible per-state choice would gain

The branch data give, for every branch state, the outcome of all three splits from the same state, with the rest of
the campaign played the same way. The oracle-choice gain is the outcome of the best split in that state minus the
outcome of the split that is best on average for that instance (a constant choice that already knows the instance).
It is the upper limit of what any feature could gain at one decision. Outcomes oriented so that larger is better
(HV ratio; NLPD in nats, negated; coverage as -abs(COV - .9)).

| horizon | HV GEN | HV real | NLPD GEN | NLPD real | COV GEN | COV real |
|---|---|---|---|---|---|---|
| next batch (all 7,920 states) | .0022 | .0028 | .21 | .096 | .016 | .015 |
| 2 batches later | .0030 | .010 | .18 | .096 | .018 | .019 |
| 9 batches later | .0085 | .014 | .24 | .12 | .017 | .022 |
| end of campaign | .014 | .010 | .43 | .070 | .010 | .013 |

Not all of this gain comes from the split. At every branch point the main run's own split was also continued with
different Monte Carlo random numbers only (same data, same split). The spread between those two continuations is
spread that no choice of split can control. Its sd at the end of the campaign, for one outcome: HV .046 (GEN),
.016 (real); NLPD 4.8 (GEN, heavy-tailed: a few campaigns where the GP becomes overconfident), .11 (real); COV .021,
.018. Twice that variance, compared with the variance of the end-of-campaign difference between k = 1 and k = 0,
is the share of that difference that also arises from the random numbers alone: HV .40 (GEN), .48 (real); NLPD 1.0,
.40; COV .43, .58. For Fe-Co-Ni alone (6 campaigns, 24 branch states) the end HV difference has sd .021 and the
random-number sd is .015, a share of about 1.0. Two batches after the branch the share is .00-.06 everywhere; the
split's effect is real in the short run and is mixed into random-number spread by the end.

The mean end effect of one split choice, by branch time (GEN, 180 branch states each), is within two standard errors
of zero in 23 of 24 cases (k1-k0 and k2-k0, for HV, NLPD, COV, at t = 2, 8, 16, 26). The exception is HV k1-k0 at
t = 16 (+.017 +- .008), which is what 1 in 24 tests at that level gives by chance.

Compared with fixed shares: on the 60 generated instances (T3), the best fixed share beats the average share by .066
HV and .52 nats NLPD, most of it from avoiding share 1 for HV and share 0 for NLPD. The single-decision oracle gain at
the end (.014 HV) is about a fifth of that, and it is smaller than what picking the best of three continuations that
differ only in their random numbers would "gain" (.039 HV for GEN, from the replicate sd above).

## 4. The detection limit of the test

Planted effects (test T5): a copy of a real target with +c within-instance sd added where a chosen feature is above its
instance median and -c sd below, so that only a rule reading that feature gains and no fixed share does. Five forms
of feature: single (ls_min), ratio (pool_var / opt0_ehvi), interaction (surprise_lag1 x t), history
(pool_var~slope4), per-point (ivr_sd_mean). The pipeline must pass the planted feature against the same floor and
held-out rule as the real targets.

| target | smallest c recovered (primary, Pearson on raw targets) | (secondary: rank targets; branch: single features) | size in outcome units (secondary) |
|---|---|---|---|
| one-step HV k1-k0 | .4 (ratio .1) | .05 (ratio .025) | .0010 HV |
| one-step NLPD k1-k0 | .4 (single .2) | .05 (ratio .025) | .018 nats |
| end-of-campaign HV k1-k0 | .8 | .1-.2 | .0027-.0055 HV |
| end-of-campaign NLPD k1-k0 | not recovered up to .8 | .2-.4 | .046-.092 nats |

A planted effect of size c sd is worth exactly c sd per decision to the rule that reads the feature (it gains +c sd
where it explores and avoids -c sd where it does not). So the secondary analysis would have found any single-feature
rule worth .003-.006 HV or .05-.09 nats per decision at the end of the campaign. The oracle-choice gains above are
.010-.014 HV and .07-.43 nats per decision; a feature carrying a third to a half of the HV oracle gain, or most of
the real-problem NLPD oracle gain, would have been detected. Rules that need a combination of features were
screened in the primary analysis (42,158 round-one and 1.9 million round-two features at the branch states), whose
end-of-campaign detection limit is coarser (.8 sd, .022 HV, about 1.5 times the whole HV oracle gain); and by
gradient-boosted trees on all 884 single features (section 5), which find no held-out signal at the end.

## 5. What was measured

One step ahead the split's effect is partly predictable. The HV cost of an IVR point is larger when qEHVI expects a
larger gain (p_improve and EHVI of the exploit option): r about -.5 on held-out generated instances and -.16 to -.31
on the real problems (rank targets), so this effect holds across problem types. The one-step coverage effect is
predictable on the generated instances (r about .15) but not consistently on the real ones. The one-step NLPD effect
is not predictable, although planted effects of .05 sd are found.

This predictability fades with the horizon. The correlation between the one-step HV effect and the effect from the
same state is .59 two batches later, .46 after four, .24 after nine and .11 at the end (real problems: .47, .42, .37,
.12). The best one-step features have r between -.05 and +.06 with the end-of-campaign effect. Nothing passes the
floor for the end-of-campaign effect of a split on HV, NLPD or coverage in the primary analysis. The secondary
analysis finds one feature for HV: the IVR share of the run so far (r -.22 and -.24 in the two halves of the
generated instances, -.06 on the real problems). The more the campaign has explored and will keep exploring, the
more a further IVR batch costs end HV: a statement about the overall share, which a fixed share already sets, not
about the state.

Which share suits an instance is also not predictable from early data (60 generated instances, features at t = 2,
5, 10 against the slope of the final outcome on the share, floors .55-.60: nothing passes). Even the generator's
hidden settings (dimension, trade-off strength, bumps, texture, hidden peaks, noise) do not predict that slope for HV
(all |Spearman r| below .16). For NLPD only the trade-off strength reaches r = .31 (p = .02 before correcting for 24
tests). The instance x share interaction is real (T3: p = 5e-6 for HV), but it is not tied to any describable
character of the problem.

Prognostic features (the final outcome of the run itself) exist: hit rates of past batches and the share so far
predict the final HV (r up to -.58 on held-out generated instances, -.35 on the real problems). They describe how the
run has been allocated; they do not say what to do next.

Gradient-boosted trees on all 884 single features, trained on generated instances and scored on held-out instances
(5 folds by instance) and on the real problems, against the same model fit to targets shuffled within instance
(3 shuffles). One step ahead: HV r .12-.21 on held-out generated instances (shuffled max .05-.11) and .14-.21 on the
real problems (shuffled max .05-.10); NLPD r between -.07 and +.01 (nothing); coverage .04-.09. At the end of the
campaign: HV .00, .06, .08 for the three contrasts (shuffled max .05-.07), NLPD -.03 to .00, coverage -.06 to .04;
on the real problems no value beats its shuffled maximum except NLPD k1-k0 (.19 vs .12) and k2-k1 (-.18, opposite
sign to the generated instances). Choosing the split with the best predicted outcome loses to the instance's best
constant split for every outcome and horizon: end of campaign HV -.010 (GEN) and -.004 (real) against oracle gains of
.014 and .010; NLPD -.43 and -.020 against .43 and .070; coverage -.008 and -.006 against .010 and .013. One step
ahead it also loses (HV -.001, NLPD -.08, coverage -.003 on GEN), because the predictable part (the size of the HV
cost) does not change which split is best: k = 0 wins one-step HV in almost every state.

## 6. Conclusion

What the GP carries about the future at iteration t is m_t, C_t and theta_t (section 1). The short-term value of an
exploit point is a function of these, and that is the one effect the search finds. The end-of-campaign value of
exploring depends on the part of the truth that the data do not determine (section 2), and in these runs that value
is small per decision (section 3), largely mixed into spread from the random numbers by the end of the campaign
(section 3), and not detectably predicted by any of 2 million features or by gradient-boosted trees, at a detection
limit of a third to a half of the per-decision oracle gain for HV and below it for NLPD on the real problems (section
4). So a state-dependent rule can at most add a fraction of a .01 HV per decision over a fixed share, and no feature
tested reaches even that.

Not covered: rules that compound over many decisions (the branch data measure one decision at a time). The direct
test of that is the policy test T10, which runs a rule built from the surviving one-step feature as a real policy
against every fixed share on 30 fresh generated instances and the real problems. T10 ran on 2026-12-11 (Grace job 20920611, 79.7 SU).
The rule does not beat the best fixed share on any outcome. Over the 33 pre-registered units (30 generated instances
and 3 real problems), rule minus share 0 in final HV is -.045 +- .017 (p .012). Against share 1, the difference in
NLPD is +.091 +- .062 in share 1's favour (p .16), and in distance from 90% coverage -.005 +- .003 (p .11). On Fe-Co-Ni
the rule's final HV is .859 against .920 for share 0 (difference -.061 +- .028 over 6 seeds, p .08), its NLPD .303
against .254 for share 1 (p .40), and its coverage .855 against .860 (p .78). The rule put 77% of points on IVR and
does no better or worse than the fixed share .75 (all p > .1). So a rule built from the one feature that predicts the
short-term cost of exploring does not carry that prediction into a better end result, as sections 2-4 predict. Full
tables are in `docs/testbed_log.md` (T10).

## 7. The same test with UCB as the explorer

Section 1's argument uses the fact that IVR chooses points from the posterior variance alone, so its choice ignores
the measured values except through the refit hyperparameters. UCB does not: it scores each candidate by a random
weighting over objectives of mean + 2 sd, so the measured values enter its choice through the posterior mean. To see
whether the result depends on that, the test bed was rerun with UCB (beta = 2) in place of IVR, frozen before any
result (commit 188dd052): 60 generated instances x 3 seeds plus MP-D and SYN-PEAKS x 6 seeds, 192 branching campaigns,
same features, noise floor and pass rule. Fe-Co-Ni was left out for cost, and the random-number replicate was dropped.

The result is the same as with IVR. One step ahead, the HV cost of a UCB point is predictable (secondary analysis r
about -.33 to -.39 on held-out generated instances, -.39 to -.48 on MP-D and SYN-PEAKS), from the same quantity as
under IVR: how much qEHVI expects to gain. Nothing predicts the one-step NLPD or coverage effect. Two batches later one
feature passes for HV, the previous batch's split, and at 4 and 9 batches and at the end of the campaign nothing
passes for any outcome, in the primary or the secondary analysis, and gradient-boosted trees choosing the split lose to
the best constant split at the end. The end-of-campaign plants are recovered (secondary: .025 sd for HV, .4 sd for
NLPD), so this is not a lack of power. The best possible per-state choice is also worth less under UCB than under IVR
for HV (.007 against .014 on generated instances), because a UCB point costs little HV in the first place (fixed UCB
shares of 0 to 1 all end between .853 and .874 HV, against .868 to .752 for IVR).

So the conclusion of section 6 does not rest on IVR being value-blind. With an explorer that does use the measured
values, the state still predicts only the next batch or two, and not which split pays by the end. Section 1's formal
argument applies to IVR only; for UCB this section is an empirical result. Details: `docs/testbed_log.md` (UCB test bed).

## 8. Everything tried

Feature families (testbed.features(), averaged over objectives and also max and min over objectives, per-point values
averaged over the two points; 114 base features): GP state (lengthscales mean, min, max; noise; LOO NLPD, mean and
max |z|, |z| of the last batch, LOO 90% coverage), front quantities (front spread over posterior samples, expected
front membership, pool variance, front size, HV of measured and of standardized data), per-option quantities for k =
0, 1, 2 (EHVI, information gain, probability of improvement, expected front membership, variance reduction overall,
near the front and far from it), per-point candidates (posterior mean and sd per objective, distance to data,
membership, pair distance for the qEHVI and IVR points), data spread, history the controller saw (k of the last
batch, share so far, cumulative variance reduction of queried points, HV gain and surprise of the last batch,
cumulative surprise of IVR and qEHVI points, hit rates of past batches by arm), and t.

History transforms of every base feature (770): lag 1, lag 2, first difference, change over 4 iterations / 4,
running mean, distance from the running mean, exponentially weighted mean.

Combinations of every pair of base features: product, ratio both ways, z-sum, z-difference, z-difference of logs,
product of centered ranks (41,945 round-one features with the singles). Round two: the 20 best round-one features per
target (chosen in set A) combined with every single feature by rank product, z-sum and z-difference (318,000 to
1.9 million features depending on the target family).

Targets: 9 one-step contrasts, 36 branch contrasts (4 horizons x 3 outcomes x 3 contrasts), 6 prognostic targets,
3 instance-level slopes at 3 times; each in the primary (Pearson, raw target, all combinations) and the secondary
(rank target; single features at branch states) analysis. Gradient-boosted trees on the 884 single features for the
9 one-step and 18 later-horizon targets, held out by instance, plus choice value against the best constant split.
Plants: 5 forms x 6 sizes x 2 one-step targets, 2 forms x 6 sizes x 2 end targets, in both analyses.
