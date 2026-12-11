# Test-bed log

Every check on `analysis/testbed.py` and `analysis/testbed_search.py`: what ran, the expected result, what came out.
The test bed runs the paper's GP and acquisition code on problems whose truth is known everywhere, and at chosen
iterations continues all three splits (k = 0, 1, 2 IVR points in a q = 2 batch) from the same state, so the effect
of the split can be measured directly instead of across different seeds.

## T1 Simulator matches the paper code

`python analysis/testbed_tests.py T1`. After three iterations of a campaign (the test bed's own GP and acquisition
objects, which carry state between calls), new `GPModelManager` and `AcquisitionFunctionManager(explore_acq="varred")`
objects are built the way `batched_runs.py` builds them, refit on the same data, seeded the same way, and asked for
`compute_all_allocations` on the same candidate pool. Expected: the same points for k = 0, 1, 2, and the test bed's
outcome (HV ratio, pool NLPD, 90% coverage) equal to a new `OracleMetrics.compute` on the same model.

| problem | batches: max point difference | outcomes: max difference |
|---|---|---|
| GEN 3 | 0 | 0 |
| Magnets (Fe-Co-Ni) | 0 | 0 |

Known differences from `batched_runs.py`, by design and listed in the testbed.py docstring: the candidate pool is fixed
(the paper draws a Sobol pool each iteration) and evaluation is a lookup in a precomputed truth table.

## T2 Branches are consistent

`python analysis/testbed_tests.py T2`. A 10-iteration campaign (8 for Magnets) with one branch point at t = 2 and
`check=True`, which also continues the main run's own split from t = 2 with the same random numbers. Expected: that
continuation equals the main run 2 and 4 batches later and at the end; a rerun with the same arguments gives
identical numbers in every row and branch.

| problem | continuation vs main run | rerun |
|---|---|---|
| GEN 3 | max difference 0 | max difference 0 |
| Magnets | max difference 0 | max difference 0 |

## T4 No ground truth in features

`python analysis/testbed_tests.py T4`. `features()` is called twice on the same state: once normally, once with the
true values replaced by random numbers (sd 1000) at every pool point, the observed values replaced at every
unevaluated point, and the oracle removed. Expected: every feature unchanged. The output standardization (mean and sd
of 100 random pool points of the truth, as in the paper's `compute_normalization_params`) is a fixed constant of the
problem setup and is kept in both calls.

| problem | features | largest change |
|---|---|---|
| GEN 3 | 82 | 0 |
| Magnets | 99 | 0 |

## T3 Problem generator

Generated instances 0-59 (`make_generated` in testbed.py), each run with every fixed share p in {0, .25, .5, .75, 1}
(IVR count per batch k ~ Binomial(2, p)) and seeds 1 and 2: 600 campaigns on Grace, 40 iterations each, median 159 s.
`python analysis/testbed_tests.py T3 results/testbed/fixed`. Pass rule, set before the runs: the instance x share
interaction in a two-way ANOVA of the final outcome has p < .01 for HV or NLPD, and no share is best on more than 80%
of instances.

Spread over the 60 instances: dimension 3: 16, 4: 16, 5: 18, 6: 10; trade-off strength rho 0.22-1.18 (median
0.63); hidden peaks present in 35 of 60; observation noise 0% in 22, 1% in 21, 3% in 17; 0-6 smooth bumps.

| outcome | best share per instance (count) | interaction F, p | mean by share (0, .25, .5, .75, 1) |
|---|---|---|---|
| HV ratio | 0: 36, .25: 14, .5: 4, .75: 5, 1: 1 | 1.72, p = 5e-6 | .863, .863, .851, .848, .745 |
| pool NLPD | .25: 5, .5: 16, .75: 17, 1: 22 | 1.07, p = .3 | .979, .468, -.028, -.077, -.099 |
| -abs(COV - .9) | 0: 11, .25: 10, .5: 9, .75: 12, 1: 18 | 1.89, p = 1e-7 | -.078, -.056, -.053, -.047, -.041 |

Result: PASS. The best share for HV and for coverage depends on the instance beyond seed noise. For NLPD, more IVR is
better on average and the ranking of shares does not detectably change between instances.

## Frozen before any search result was looked at

Frozen at the commit that adds this section (hash in the next line of this log, added by the following commit).
Changes after this point are only bug fixes, each logged below with its reason and what was rerun.

- Generator: `make_generated` as committed. Search instances: GEN 0-59. Policy-test instances (T10): GEN 1000-1029,
  never used before T10.
- Real problems: MP-D, Magnets (Fe-Co-Ni, 3 objectives, 15 dimensions), SYN-PEAKS, truth tables cached on a fixed
  pool (`make_real`).
- Seeds: branching campaigns GEN seeds 1, 2, 3; real problems seeds 1-6 (`hpc/testbed/main.txt`, 198 campaigns).
  Fixed-share campaigns: GEN 0-59 seeds 1, 2 (T3); real problems seeds 1-6 (`hpc/testbed/fixed_real.txt`). Each
  branching campaign draws its share from {0, .25, .5, .75, 1} with a generator seeded by (seed, instance, problem).
- Campaign: 5 initial points, 40 iterations, q = 2, branch points t = 2, 8, 16, 26; at each branch point the two other
  splits and one replicate of the main run's split (different random numbers only) are continued to the end.
- Outcomes (larger is better after orientation): HV ratio of the measured points from true values; pool NLPD averaged
  over objectives (negated); 90% coverage averaged over objectives, scored as -abs(COV - 0.9).
- Targets: prognostic = final outcome of the campaign, for states with t < 15 and t >= 15 separately; one-step =
  outcome right after the batch, contrasts k1-k0, k2-k1, k2-k0; branch = the same contrasts 2, 4, 9 batches after the
  branch and at the end.
- Feature set: testbed.features() harmonized over objectives, histories, pairwise combinations and round two, as in
  the testbed_search.py docstring. No true value, oracle metric or generator setting (desc) enters a feature.
- Noise floor: per target and instance set, 25 within-instance shuffles and 25 within-campaign circular shifts (for
  prognostic targets, 25 shuffles of whole campaigns within instance); floor = 95th percentile of the maximum |r|
  over all features, larger of the schemes, round two included.
- Pass rule: |r| above the floor in set A (even GEN instances) and, with the same sign, above the floor in set B (odd
  GEN instances), or B then A. Results on the real problems (set C) reported beside every passing feature.
- T5 plant sizes c = .025, .05, .1, .2, .4, .8 within-instance sd; forms: single feature (ls_min), ratio
  (pool_var / opt0_ehvi), interaction (centered-rank product of surprise_lag1 and t), history (pool_var~slope4),
  per-point (ivr_sd_mean). The pipeline is valid if plants are recovered at some size; the smallest recovered size
  is the detection limit.
- T10 success: a rule beats the best fixed share (chosen per outcome on the T3 runs, not on the test instances) on GEN
  1000-1029 x seeds 1, 2 plus the real problems, paired t-test across instances, p < .05, reported as mean +- SEM.
- The test bed imports `src/resource_allocation` from the working tree, which has uncommitted changes that are not
  part of this work. md5 of the files it uses (local copy; on Grace acq_ucb.py differs only by additions that the
  varred path does not call, checked by diff):
  d10c9b01548e4d19049532f8f8c050f4  src/resource_allocation/acq_ucb.py
  2ba80ad64b1a15f125b5be1ee2511753  src/resource_allocation/gp_models.py
  af9305d86362b63d31f2432a0b26f6c1  src/resource_allocation/menu_metrics.py
  dd20e619e93a12bf0281184067e40815  src/resource_allocation/oracle_metrics.py
  a93b07eef6468bdbfcf5142b11ca65ac  src/resource_allocation/pareto.py

Frozen commit: e2413dc4 (2026-12-11).
