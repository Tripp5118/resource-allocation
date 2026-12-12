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

## Checks rerun on the frozen commit

`python analysis/testbed_tests.py T1 T2 T4 --gen-only` on e2413dc4 (the earlier runs used the version before the
share seed was made to depend on instance and problem): T1 batches 0, outcomes 0; T2 continuation 0, rerun 0; T4
82 features, largest change 0. All pass. (Magnets checks above ran on the earlier version; the change only affects
which share a branching campaign draws.)

## T5 on partial data (95 of 198 campaigns, generated instances only), and two secondary analyses

`testbed_search.py --plants-only` prints only plant recovery and noise floors; no result on a real target. On the
95 campaigns finished first: one-step plants were recovered at c = .4 sd (HV, all forms but the ratio) and c = .4-.8 sd
(NLPD); branch-end plants (about 380 states) only at c = .8 sd for HV and not at all for NLPD. The ratio form
pool_var / opt0_ehvi was "recovered" at every size for HV, which means a feature ranked like it already passes on the
real one-step HV target (seen only through this recovery check). Floors (95th percentile of max |r|, set A): one-step
.10-.27, branch end .29-.37; the circular-shift scheme sets the one-step HV floors (.19-.27 against .10-.11 for
within-instance shuffles), because the one-step HV effect and many features both trend with t.

Because the power is low, two secondary analyses were added before any real-target result was printed, and are
reported beside the frozen primary analysis, never instead of it:
- `--rank-targets`: each target replaced by its centered rank within instance, so the heavy tails of the NLPD
  contrasts do not dominate Pearson r.
- `--singles-branch`: branch targets screened on single features only (about 1,000 instead of 42,000), which lowers the
  maximum-over-features floor.
The T9 link test (features chosen on one-step targets, tested on branch and final targets) needs no new floor
because the features are fixed before the branch data are scored.

## Bug fix after freezing: noise floor of the late prognostic targets

The first full run (175 campaigns) printed a floor of 0 for the prognostic targets with t >= 15. Cause: the
whole-campaign shuffle took each campaign's value from its first row (t = 0), where the late target is undefined
(NaN), so every shuffled copy was empty. Fix: take the campaign's first finite value and keep the NaN pattern.
This touches only the late prognostic floor; the prognostic analysis is rerun in full with the final data.

## Runs

All on Grace, account 132729168834, CPU only, 2 threads per campaign. 198 branching campaigns (GEN 0-59 x seeds
1-3, MP-D, Magnets, SYN-PEAKS x seeds 1-6): GEN 10-60 min each, MP-D and SYN-PEAKS 1-2 h, Magnets 3.3-4.6 h.
Fixed-share campaigns: 600 GEN (T3) and 90 real (5 shares x 6 seeds). Grace use for this task, summed from sacct:
412 core-hours = 412 SU (T3 77, real fixed shares 39, GEN branching 219, real branching 73, pilots and a failed first
submission 4). Copies: `results/testbed/main/` (198 pickles), `results/testbed/fixed/` (690 pickles); results/ is
git-ignored. T10 added 79.7 SU (job 20920611), so the task total is 492 SU; T10 pickles are in `results/testbed/policy/` (378).

Analyses run, all reported here: (1) plants-only on the first 95 campaigns; (2) the full primary analysis on the first
175 campaigns (interim, before the late-prognostic bug fix); (3) secondary (rank targets, single-feature branch
screen, no trees) on 191 campaigns (interim); (4) primary on all 198 (`figures/testbed/search.txt`); (5) secondary
on all 198 (`figures/testbed/secondary/search.txt`); (6) instance-level exploratory analysis (inside 4 and 5);
(7) mean end effect by branch time; (8) per-problem summary; (9) a diagnostic of generator settings against the
share slope (settings are never used as features). Only (4) and (5) are quoted below; (2) and (3) agreed with them.

## T6 Noise floor (all 198 campaigns, primary)

95th percentile / maximum of the largest |r| over all features, 25 shuffles per scheme, set A (even GEN instances):
one-step HV .16-.23 / .17-.23, NLPD .08-.09 / .09-.11, COV .09-.11 / .09-.12; prognostic .23-.38; branch (2, 4, 9
batches later, end) .21-.28 / up to .32. The within-campaign circular shift sets the one-step HV floor (.16-.23 against
.07-.08 for within-instance shuffles), because the one-step HV effect and many features both trend with t. Set C
(18 real campaigns) floors .16-.23 one-step, .45-.54 branch. With rank targets: one-step HV .33-.38, NLPD .10-.13,
COV .10; branch singles .20-.24.

## T5 Detection power (all 198 campaigns)

Planted effect +-c within-instance sd keyed to the sign of a chosen feature; recovered = the full pipeline (floor,
A and B, same sign) passes that feature or one ranked like it (|r| > .8).

| target | primary: smallest c recovered | secondary (rank targets; branch singles) |
|---|---|---|
| one-step HV k1-k0 | .4 (single, history, interaction, per-point); .1 (ratio) | .05 (all forms; ratio .025) |
| one-step NLPD k1-k0 | .4 (.2 single) | .05 (ratio .025) |
| end-of-campaign HV k1-k0 | .8 (size .022 HV ratio) | .1-.2 (size .0027-.0055) |
| end-of-campaign NLPD k1-k0 | none up to .8 | .2-.4 (size .046-.092 nats) |

The pipeline is valid by the frozen rule (plants recovered). Its power is much higher with rank targets, so the
secondary analysis carries the null results for NLPD and end-of-campaign effects.

## T7 Prognostic (features at t vs the campaign's final outcome, within instance)

Primary: final HV passes from late states (t >= 15: 512 features; best hit_explore / opt2_var_red, rA -.46, rB -.30,
real -.35) and barely from early states (1 feature). Final NLPD and COV: nothing passes. Secondary (rank targets):
final HV early 1,903 and late 18,173 passing (best rA -.41, rB -.37 early; -.58, -.49 late), final NLPD early 108 and
late 962 (best uses share_so_far, the IVR share of the run so far: rA .52, rB .31, real .27), COV none. The
prognostic features are dominated by the run's own share so far and by hit rates of past batches: they say how the
run has been allocated, which the final outcome depends on.

## T8 Prescriptive

One-step (outcome right after the batch), primary: HV passes (k1-k0: 26 features; k2-k1, k2-k0: about 11,000;
best k2-k0 r -.37 in A, -.22 in B, -.23 real), coverage passes (k1-k0 2,374, k2-k0 11,706; best rA -.16, rB -.08),
NLPD none. Secondary: HV r about -.5 in A and B, -.16 to -.31 real; best features are qEHVI's p_improve and EHVI of
the exploit option: an IVR point costs more HV right now when qEHVI expects a larger gain. NLPD: one feature for k2-k0, a round-two combination of observation noise, qEHVI sd and a lagged qEHVI mean
(rA .13, rB .11 against floors .12 and .11; real .06), none for k1-k0 or k2-k1, although plants of .05 sd are
recovered.

Branch (2, 4, 9 batches later, end of campaign), primary: passing only at 2 batches (HV k2-k0, 142) and 4 batches
(HV k2-k0, 6). Nothing passes 9 batches later or at the end, for any outcome. Secondary (single features, rank
targets): HV passes at 2 and 4 batches (EHVI of the previous batches, share_so_far), at 9 batches 1-2 features, at the
end one feature for HV k2-k0: share_so_far (rA -.22, rB -.24, real -.06): when the run has explored more, two IVR
points cost more end HV. NLPD and COV: nothing at 2, 4, 9 or end.

## T9 Link

Within-instance r between the one-step effect and the effect from the same branch state later (GEN, 720 states;
real, 72): HV .59 (2 batches), .46 (4), .24 (9), .11 (end); real .47, .42, .37, .12. NLPD .09, .49, .13, -.01; COV
.32, .18, .08, -.03. The best one-step feature for each outcome has r between -.05 and +.06 with the end effect, and
-.22 to +.06 with the final outcome.

## Nonlinear check (all 198, primary)

Gradient-boosted trees on 884 single features, held out by instance, against 3 within-instance shuffles. One step:
HV r .12-.21 (GEN held out), .14-.21 (real), above shuffled maxima; NLPD -.07 to .01; coverage .04-.09. End of
campaign: GEN HV .00/.06/.08 (shuffled max .05-.07), NLPD and coverage at or below shuffled maxima; real problems:
only NLPD k1-k0 above its shuffled maximum (.19 vs .12). Choosing the split by the model loses to the instance's best
constant split at every horizon and outcome (end HV -.010 GEN, -.004 real; oracle .014, .010).

## Oracle-choice gain, instance level, per problem

In `docs/testbed_proof.md` sections 3 and 5. Fe-Co-Ni (Magnets, 6 campaigns): end HV k1-k0 sd .021, random-number
sd .015 (all of the variance of the end effect is reproduced by random numbers alone); end oracle gains HV .006, NLPD
.072, COV .016; the T10 rule's feature correlates +.13 with the one-step HV cost of two IVR points on Magnets, against
-.15 (GEN), -.33 (MP-D), -.21 (SYN-PEAKS).

## T10 Policy test

Run: the user approved it on 2026-12-11. Grace job 20920611, 378 runs, all COMPLETED, 79.7 SU (estimate was about 60;
the fixed-share runs on the generated instances ran slower than in T3). The rule (`run_policy` in testbed.py): k = 1
for the first 3 batches, then k = 2 when the second qEHVI point's posterior mean x sd is below the median of its
earlier values in the run, else k = 0. Its check `python analysis/testbed_tests.py T10` passed before the run. Analysis:
`python analysis/testbed_tests.py T10results results/testbed/policy results/testbed/fixed`, output in
`figures/testbed/t10.txt`. Nothing was dropped or rerun.

Expected under the null: the rule does no better than the best fixed share. Result: FAIL (the rule does not beat the
best fixed share on any outcome; on HV it is worse). The rule ended up putting 77% of points on IVR, so it behaves
much like the fixed share .75 and does not differ from it on any outcome (all p > .1).

Rule minus best fixed share (best share chosen from T3: share 0 for HV, share 1 for NLPD and coverage). For NLPD the
difference shown is best minus rule, so positive means the rule is better; for coverage it is the change in distance
from .9, with positive meaning the rule is closer. Mean +- SEM of the paired difference, paired t-test:

| problem (units) | HV rule vs share 0 | NLPD rule vs share 1 | coverage rule vs share 1 |
|---|---|---|---|
| Fe-Co-Ni (Magnets, 6 seeds) | .859 vs .920, -.061 +- .028, p .08 | .303 vs .254, -.050 +- .054, p .40 | .855 vs .860, -.005 +- .017, p .78 |
| MP-D (6 seeds) | .879 vs .989, -.110 +- .019, p .002 | -.221 vs -.230, -.009 +- .037, p .82 | .867 vs .852, +.025 +- .016, p .18 |
| SYN-PEAKS (6 seeds) | .611 vs .704, -.093 +- .048, p .11 | -.025 vs .061, +.085 +- .064, p .24 | .933 vs .902, -.013 +- .012, p .33 |
| GEN 1000-1029 (30 instances, mean of 2 seeds) | .797 vs .837, -.040 +- .018, p .035 | -.217 vs -.118, +.099 +- .068, p .16 | .926 vs .919, -.006 +- .003, p .08 |
| all 33 units (pre-registered test) | -.045 +- .017, p .012 | +.091 +- .062, p .16 | -.005 +- .003, p .11 |

Against every share (33 units): HV rule minus share 0 / .25 / .5 / .75 / 1 = -.045 / -.045 / -.041 / -.021 / +.081;
NLPD (positive = rule better) -.978 / -.308 / -.087 / -.014 / -.091; full lines with SEM and p in `figures/testbed/t10.txt`.

## UCB test bed: frozen before any result was looked at (2026-12-12)

A second benchmark, separate from the IVR one above. Question: when the explore points come from scalarized UCB
(mean + 2 sd under random Dirichlet weights over the objectives, drawn fresh for each pick;
`AcquisitionFunctionManager(explore_acq="ucb", ucb_beta=2.0)`, already in src) instead of IVR, does any feature that
uses no true value predict when an explore point pays? k = the number of UCB points in the q = 2 batch, the rest
qLogEHVI. Approved by the user: about 150-180 SU on account 132729168834, without Fe-Co-Ni.

Frozen at the commit that adds this section (hash in the next line of this log, added by the following commit).
Changes after this point are only bug fixes, logged below with their reason and what was rerun.

- Code: `analysis/testbed.py` reads the environment variable `TESTBED_EXPLORE` ("varred" by default, so the IVR
  benchmark is unchanged; "ucb" for this one). With "ucb" the continuation of the main run's own split with different
  random numbers only (null = 1) is not run, to save SU; the IVR run already measured that spread (log section "Runs"
  and `docs/testbed_proof.md` section 3), so the UCB results report no random-number share of their own.
  `analysis/testbed_tests.py` T1 builds its fresh manager with the same explorer; `--mpd` runs the checks on GEN 3 and
  MP-D 0. `analysis/testbed_search.py` is unchanged from the IVR run.
- Everything else as in the IVR freeze above: generator, initial points, 40 iterations, q = 2, branch points t = 2, 8,
  16, 26 (the two other splits continued to the end), shares drawn per campaign from {0, .25, .5, .75, 1}, outcomes,
  targets (prognostic, one-step, branch at 2, 4, 9 batches and end), feature set, noise floor (25 shuffles and 25
  circular shifts, 95th percentile of max |r|), pass rule (set A then set B with the same sign; set C reported beside),
  T5 plant sizes c = .025-.8 sd, the secondary analyses (`--rank-targets --singles-branch --no-gbm`), the T9 link, the
  per-state oracle gain and the gradient-boosted trees.
- Campaigns: branching on GEN 0-59 x seeds 1-3 plus MP-D and SYN-PEAKS x seeds 1-6 (`hpc/testbed/ucb_main.txt`,
  192 campaigns). Set C is now MP-D and SYN-PEAKS only. Fixed-share runs GEN 0-59 x seed 1 x shares 0, .25, .5, .75, 1
  (`hpc/testbed/ucb_fixed.txt`, 300 runs), run on the local machine so they cost no SU; used only to compare the
  per-state best split with the best fixed share (one seed, so no instance x share test as in T3).
- Analysis commands: `TESTBED_EXPLORE=ucb` is not needed for analysis. Primary: `python analysis/testbed_search.py
  results/testbed/ucb/main figures/testbed/ucb`; secondary: the same with `--rank-targets --singles-branch --no-gbm`
  into `figures/testbed/ucb/secondary`.
- No T10 unless a feature passes for an end-of-campaign effect, and then only after asking.
- Checks before submitting (`TESTBED_EXPLORE=ucb python analysis/testbed_tests.py T1 T2 T4 --mpd`): T1 batches and
  outcomes on GEN 3 and MP-D 0 equal those of a fresh UCB manager (difference 0); T2 branch continuation equals the
  main run and a rerun is identical (difference 0, both problems); T4 82 features unchanged with the truth replaced by
  garbage (both problems). All PASS. The IVR default was rechecked on GEN 3 after the change: all PASS, difference 0.
- md5 of the files used (local; the Grace copy of acq_ucb.py has md5 d92a329d8162466ba22e57b6fe930682 and differs only
  by additions, none in the UCB functions `_ucb_scores` and `_ucb_points`, checked by diff):
  56a0363d8c6f99cfefa0226c13683123  analysis/testbed.py
  209f2a82c45a72ed216fca3a3a879c35  analysis/testbed_search.py
  48a16304e8d00b25f3be850f85fd286e  analysis/testbed_tests.py
  d10c9b01548e4d19049532f8f8c050f4  src/resource_allocation/acq_ucb.py
  2ba80ad64b1a15f125b5be1ee2511753  src/resource_allocation/gp_models.py
  af9305d86362b63d31f2432a0b26f6c1  src/resource_allocation/menu_metrics.py
  dd20e619e93a12bf0281184067e40815  src/resource_allocation/oracle_metrics.py
  a93b07eef6468bdbfcf5142b11ca65ac  src/resource_allocation/pareto.py
  16a4d5f80ca61bc12565f1464b65ed79  hpc/testbed.sbatch
  5460a82e642891b3d449ec7282c63aae  hpc/testbed/ucb_main.txt
  8d27c82461dd008619c01ea49cdaac5f  hpc/testbed/ucb_fixed.txt

Frozen commit: 188dd052 (2026-12-12).

## UCB test bed: runs and results (2026-12-12)

- Grace jobs 20921851 (12 MP-D / SYN-PEAKS campaigns) and 20921852 (180 GEN campaigns): all 192 completed, none
  failed, 182 SU. The 300 fixed-share runs ran locally (no SU). Analysis run on the frozen `testbed_search.py` (md5
  209f2a82..., unchanged). Outputs: `figures/testbed/ucb/search.txt` (primary), `figures/testbed/ucb/secondary/`
  (secondary), `figures/testbed/ucb/fixed.txt` (fixed shares).
- Added after the freeze, reporting only: `fixed_summary` in `analysis/testbed_tests.py` (`testbed_tests.py FIXED <dir>
  [seed]`), which summarizes fixed-share runs by share. It does not touch the frozen benchmark.
- Not valid for UCB: the "Instance level (exploratory)" block at the end of both UCB search outputs. `testbed_search.py`
  reads the fixed-share runs from the hard-coded IVR folder `results/testbed/fixed`, so that block pairs UCB features
  with IVR share slopes. It is exploratory, it was not rerun (that would mean changing the frozen script), and it is
  not used anywhere.
- No random-number replicate was run under UCB, so the "noise var share" column reads 1.00 / nan and means nothing.
- T5 (smallest plant recovered): one-step, primary .05-.2 sd (HV .0008-.003, NLPD .063); secondary .025-.05 sd (HV
  .0004, NLPD .008-.016). End of campaign, primary .8 sd (HV .002, NLPD .14); secondary .025 sd for HV (6e-5) and .4
  sd for NLPD (.071). The pipeline is valid by the frozen rule.
- T6 floors (primary): one-step HV .08-.11, NLPD .08-.09, coverage .08-.09; prognostic .27-.36; branch .18-.26.
- T7 prognostic: primary nothing passes. Secondary: final HV passes (early t: 3 features; late t: 1520, for example the
  running mean of the first qEHVI point's posterior mean). Final NLPD and coverage: nothing.
- T8 one-step: HV passes in both analyses (primary 15-98 features with r about -.08 to -.15; secondary 4600-14700 with
  r -.33 to -.39 in set A, -.20 to -.29 in set B, -.39 to -.48 on the real problems). The best features are qEHVI's
  expected HV improvement (first option minus second) and the share so far: a UCB point costs more HV now when qEHVI
  expects more. NLPD and coverage: nothing passes in either analysis (under IVR, coverage passed on GEN).
- T8 branch: primary nothing passes at 2, 4, 9 batches or the end. Secondary: 2 batches later, HV k=2 vs k=0 passes
  on one feature, `k_lag1` (the previous batch's split; r -.25 / -.27 / -.29). Nothing at 4, 9 or the end.
- Trees: held-out r for end effects -.10 to +.06 on GEN. Choosing the split by the model loses to the instance's best
  constant split at the end: HV -.0056 (GEN) and -.0027 (real), NLPD -.14 and -.037, coverage -.0058 and -.0074.
- Per-state oracle gain at the end (best split per state minus the instance's best constant split): HV .0069 GEN /
  .0076 real (IVR .014 / .010), NLPD .18 / .14 (IVR .43 / .070), coverage .013 / .015 (IVR .010 / .013).
- T9: one-step HV effect vs the effect from the same state, GEN: r .61 (2 batches), .20 (4), .14 (9), .13 (end); real
  problems .08, -.12, -.06, .00.
- Fixed shares (GEN, seed 1): mean HV .853-.874 at every UCB share (IVR .868 at 0 down to .752 at 1). NLPD does not
  improve with more UCB points (best on average at share 0), while under IVR it improves steadily with the share.
- No T10: nothing passes for an end-of-campaign effect.
