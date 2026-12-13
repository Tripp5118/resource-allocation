Numbers sheet `steps`. Put `% num: steps` on the line above any sentence that uses a number from this sheet. Values are means over 25 seeds, paired by seed. 't' is the paired mean difference divided by its standard error.

## 1. Paired change between neighbouring balance (fraction of exploration) (mean +- SEM over seeds; final hypervolume also in % of the exploitation only mean)
### Fe-Co-Ni problem, no constraint
  final hypervolume   exploitation only -> random allocation at 12% exploration: -0.002 +- 0.007 (-0.2%), t -0.3, n 25
  final hypervolume   random allocation at 12% exploration -> random allocation at 25% exploration: +0.001 +- 0.005 (+0.1%), t +0.2, n 25
  final hypervolume   random allocation at 25% exploration -> random allocation at 50% exploration: -0.009 +- 0.007 (-1.0%), t -1.3, n 25
  final hypervolume   random allocation at 50% exploration -> random allocation at 75% exploration: -0.023 +- 0.008 (-2.6%), t -2.7, n 25
  final hypervolume   random allocation at 75% exploration -> exploration only: -0.052 +- 0.010 (-6.0%), t -5.4, n 25
  NLPD exploitation only -> random allocation at 12% exploration: -0.170 +- 0.055, t -3.1, n 25
  NLPD random allocation at 12% exploration -> random allocation at 25% exploration: -0.052 +- 0.055, t -0.9, n 25
  NLPD random allocation at 25% exploration -> random allocation at 50% exploration: -0.172 +- 0.056, t -3.1, n 25
  NLPD random allocation at 50% exploration -> random allocation at 75% exploration: -0.104 +- 0.039, t -2.6, n 25
  NLPD random allocation at 75% exploration -> exploration only: +0.037 +- 0.029, t +1.3, n 25
### refractory alloy problem, no constraint
  final hypervolume   exploitation only -> random allocation at 12% exploration: -0.003 +- 0.002 (-0.3%), t -1.3, n 25
  final hypervolume   random allocation at 12% exploration -> random allocation at 25% exploration: -0.007 +- 0.003 (-0.7%), t -2.3, n 25
  final hypervolume   random allocation at 25% exploration -> random allocation at 50% exploration: -0.014 +- 0.003 (-1.4%), t -4.6, n 25
  final hypervolume   random allocation at 50% exploration -> random allocation at 75% exploration: -0.032 +- 0.006 (-3.3%), t -5.3, n 25
  final hypervolume   random allocation at 75% exploration -> exploration only: -0.166 +- 0.007 (-17.1%), t -23.2, n 25
  NLPD exploitation only -> random allocation at 12% exploration: -0.194 +- 0.031, t -6.2, n 25
  NLPD random allocation at 12% exploration -> random allocation at 25% exploration: -0.092 +- 0.018, t -5.2, n 25
  NLPD random allocation at 25% exploration -> random allocation at 50% exploration: -0.145 +- 0.016, t -9.1, n 25
  NLPD random allocation at 50% exploration -> random allocation at 75% exploration: -0.070 +- 0.021, t -3.3, n 25
  NLPD random allocation at 75% exploration -> exploration only: -0.037 +- 0.018, t -2.0, n 25
### synthetic problem, no constraint
  final hypervolume   exploitation only -> random allocation at 12% exploration: +0.066 +- 0.036 (+12.8%), t +1.8, n 25
  final hypervolume   random allocation at 12% exploration -> random allocation at 25% exploration: -0.037 +- 0.033 (-7.1%), t -1.1, n 25
  final hypervolume   random allocation at 25% exploration -> random allocation at 50% exploration: -0.028 +- 0.026 (-5.5%), t -1.1, n 25
  final hypervolume   random allocation at 50% exploration -> random allocation at 75% exploration: +0.016 +- 0.022 (+3.1%), t +0.7, n 25
  final hypervolume   random allocation at 75% exploration -> exploration only: -0.044 +- 0.020 (-8.5%), t -2.2, n 25
  NLPD exploitation only -> random allocation at 12% exploration: -20.426 +- 6.389, t -3.2, n 25
  NLPD random allocation at 12% exploration -> random allocation at 25% exploration: +0.389 +- 0.183, t +2.1, n 25
  NLPD random allocation at 25% exploration -> random allocation at 50% exploration: -0.452 +- 0.232, t -2.0, n 25
  NLPD random allocation at 50% exploration -> random allocation at 75% exploration: -0.195 +- 0.179, t -1.1, n 25
  NLPD random allocation at 75% exploration -> exploration only: -0.019 +- 0.116, t -0.2, n 25

## 2. Test of predictability, end of campaign, per problem (larger = better; NLPD negated; coverage as -|cov-.9|)
  final hypervolume    generated problems  states  720: best of 3 minus best constant 0.0142; same from random numbers alone ~0.0393 (repeat sd 0.0464); mean by division both optimizing / one of each / both exploratory 0.826/0.834/0.817
  final hypervolume    refractory alloy problem             states   24: best of 3 minus best constant 0.0023; same from random numbers alone ~0.0010 (repeat sd 0.0012); mean by division both optimizing / one of each / both exploratory 0.960/0.957/0.957
  final hypervolume    Fe-Co-Ni problem          states   24: best of 3 minus best constant 0.0062; same from random numbers alone ~0.0122 (repeat sd 0.0144); mean by division both optimizing / one of each / both exploratory 0.887/0.885/0.884
  final hypervolume    synthetic problem        states   24: best of 3 minus best constant 0.0220; same from random numbers alone ~0.0183 (repeat sd 0.0217); mean by division both optimizing / one of each / both exploratory 0.643/0.633/0.641
  NLPD  generated problems  states  720: best of 3 minus best constant 0.4313; same from random numbers alone ~4.0687 (repeat sd 4.8093); mean by division both optimizing / one of each / both exploratory -1.035/-0.914/-0.931
  NLPD  refractory alloy problem             states   24: best of 3 minus best constant 0.0353; same from random numbers alone ~0.0296 (repeat sd 0.0349); mean by division both optimizing / one of each / both exploratory 0.119/0.123/0.103
  NLPD  Fe-Co-Ni problem          states   24: best of 3 minus best constant 0.0721; same from random numbers alone ~0.0545 (repeat sd 0.0644); mean by division both optimizing / one of each / both exploratory -0.381/-0.406/-0.429
  NLPD  synthetic problem        states   24: best of 3 minus best constant 0.1022; same from random numbers alone ~0.1472 (repeat sd 0.1739); mean by division both optimizing / one of each / both exploratory -0.155/-0.195/-0.208
  coverage of the 90% interval   generated problems  states  720: best of 3 minus best constant 0.0103; same from random numbers alone ~0.0178 (repeat sd 0.0211); mean by division both optimizing / one of each / both exploratory -0.055/-0.052/-0.051
  coverage of the 90% interval   refractory alloy problem             states   24: best of 3 minus best constant 0.0096; same from random numbers alone ~0.0131 (repeat sd 0.0154); mean by division both optimizing / one of each / both exploratory -0.022/-0.030/-0.035
  coverage of the 90% interval   Fe-Co-Ni problem          states   24: best of 3 minus best constant 0.0157; same from random numbers alone ~0.0167 (repeat sd 0.0197); mean by division both optimizing / one of each / both exploratory -0.053/-0.064/-0.071
  coverage of the 90% interval   synthetic problem        states   24: best of 3 minus best constant 0.0134; same from random numbers alone ~0.0140 (repeat sd 0.0166); mean by division both optimizing / one of each / both exploratory -0.028/-0.028/-0.029

## 3. LLM agent: balance (fraction of exploration) of exploratory points by quarter of the campaign (mean over seeds)
  refractory alloy problem, budget cut      n 25: quarters 0.46 0.43 0.45 0.49; first two batches 0.50
  refractory alloy problem, budget and time cut        n 25: quarters 0.47 0.43 0.45 0.46; first two batches 0.52
  refractory alloy problem, no constraint        n 25: quarters 0.45 0.45 0.48 0.54; first two batches 0.53
  Fe-Co-Ni problem, budget cut   n 25: quarters 0.50 0.51 0.48 0.46; first two batches 0.52
  Fe-Co-Ni problem, budget and time cut     n 25: quarters 0.48 0.49 0.48 0.49; first two batches 0.47
  Fe-Co-Ni problem, no constraint     n 25: quarters 0.49 0.47 0.47 0.51; first two batches 0.47
  synthetic problem, no constraint   n 25: quarters 0.46 0.45 0.50 0.55; first two batches 0.49

## 4. LLM agent: divisions chosen over all 11232 decisions of 325 campaigns (added 2026-12-12)
  one point of each kind 0.865; both optimizing 0.075; both exploratory 0.060; decisions where it composed its own batch 0.032
  random allocation at 50% exploration, 75 campaigns without a constraint: both points exploratory in 0.329 of batches, one of each in 0.340, both optimizing in 0.331

## 5. Exploration-first schedule minus random allocation at 50%, paired by seed, no constraint (added 2026-12-13)
  Fe-Co-Ni problem, no constraint: exploration-first schedule minus random allocation at 50% exploration: final hypervolume -0.000 (t -0.1), NLPD +0.077 (t +1.3), n 25
  refractory alloy problem, no constraint: exploration-first schedule minus random allocation at 50% exploration: final hypervolume +0.009 (t +2.1), NLPD -0.001 (t -0.0), n 25
  synthetic problem, no constraint: exploration-first schedule minus random allocation at 50% exploration: final hypervolume +0.036 (t +1.5), NLPD +0.100 (t +0.5), n 25

## 6. LLM agent: divisions chosen in campaigns without a constraint, by problem (added 2026-12-13)
  Fe-Co-Ni problem, no constraint: both optimizing 0.049; one of each 0.931; both exploratory 0.020; decisions 1000
  refractory alloy problem, no constraint: both optimizing 0.067; one of each 0.904; both exploratory 0.029; decisions 1000
  synthetic problem, no constraint: both optimizing 0.085; one of each 0.856; both exploratory 0.059; decisions 1000
  all three problems without a constraint: both optimizing 0.067; one of each 0.897; both exploratory 0.036; decisions 3000
