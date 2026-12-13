Numbers sheet `balance`. Put `% num: balance` on the line above any sentence that uses a number from this sheet. Values are means over 25 seeds, paired by seed. 't' is the paired mean difference divided by its standard error.

Numbers behind every claim of the revision, regenerated from the refit tables in one place.

## C1. Mixing exploration matters: exploration only loses final hypervolume everywhere; a small balance (fraction of exploration) buys NLPD at little final hypervolume cost
Runs: v4 refit, MAIN problems. Paired over seeds.

### Fe-Co-Ni problem, no constraint
```
                     final hypervolume  HV_se  mean hypervolume over the campaign   NLPD  NLPD_se  coverage of the 90% interval  balance (fraction of exploration)
strategy                                                           
exploitation only             0.859  0.006  0.762  0.842    0.043  0.799  0.000
random allocation at 12% exploration  0.857  0.004  0.770  0.671    0.043  0.798  0.111
random allocation at 25% exploration  0.858  0.003  0.769  0.620    0.037  0.796  0.242
random allocation at 50% exploration  0.849  0.005  0.755  0.448    0.034  0.817  0.481
random allocation at 75% exploration  0.827  0.007  0.719  0.344    0.023  0.840  0.758
exploration only          0.775  0.008  0.687  0.381    0.020  0.838  1.000
```
- random allocation at 25% exploration minus exploitation only: final hypervolume -0.001 (t -0.1, n 25), NLPD -0.222 (t -4.4, n 25)
- exploration only minus exploitation only: final hypervolume -0.084 (t -8.7, n 25)

### refractory alloy problem, no constraint
```
                     final hypervolume  HV_se  mean hypervolume over the campaign   NLPD  NLPD_se  coverage of the 90% interval  balance (fraction of exploration)
strategy                                                           
exploitation only             0.972  0.002  0.873  0.411    0.025  0.880  0.000
random allocation at 12% exploration  0.969  0.002  0.863  0.218    0.017  0.873  0.122
random allocation at 25% exploration  0.962  0.002  0.857  0.126    0.015  0.882  0.242
random allocation at 50% exploration  0.948  0.003  0.825 -0.020    0.015  0.885  0.500
random allocation at 75% exploration  0.916  0.005  0.782 -0.090    0.014  0.880  0.758
exploration only          0.750  0.006  0.623 -0.126    0.011  0.863  1.000
```
- random allocation at 25% exploration minus exploitation only: final hypervolume -0.010 (t -3.8, n 25), NLPD -0.286 (t -11.1, n 25)
- exploration only minus exploitation only: final hypervolume -0.222 (t -36.4, n 25)

### synthetic problem, no constraint
```
                     final hypervolume  HV_se  mean hypervolume over the campaign    NLPD  NLPD_se  coverage of the 90% interval  balance (fraction of exploration)
strategy                                                            
exploitation only             0.516  0.031  0.429  20.923    6.432  0.743  0.000
random allocation at 12% exploration  0.582  0.025  0.473   0.496    0.113  0.899  0.129
random allocation at 25% exploration  0.545  0.021  0.474   0.885    0.167  0.882  0.264
random allocation at 50% exploration  0.516  0.013  0.469   0.433    0.141  0.900  0.516
random allocation at 75% exploration  0.533  0.017  0.465   0.238    0.092  0.918  0.735
exploration only          0.489  0.012  0.440   0.219    0.091  0.906  1.000
```
- random allocation at 25% exploration minus exploitation only: final hypervolume +0.029 (t +0.9, n 25), NLPD -20.038 (t -3.1, n 25)
- exploration only minus exploitation only: final hypervolume -0.027 (t -0.8, n 25)

## C2. The best balance (fraction of exploration) differs by problem, but one moderate balance (fraction of exploration) costs little
Fixed balance (fraction of exploration) only (exploitation only, random allocation at 12% exploration/25/50/75, exploration only). 'Cost of 25%' = best-final hypervolume balance (fraction of exploration) minus random allocation at 25% exploration, paired.

- Fe-Co-Ni problem, no constraint: best final hypervolume at exploitation only (0.859); best NLPD at random allocation at 75% exploration (0.344); cost of using 25% instead of the best-final hypervolume balance (fraction of exploration): final hypervolume +0.001 (t +0.1, n 25)
- refractory alloy problem, no constraint: best final hypervolume at exploitation only (0.972); best NLPD at exploration only (-0.126); cost of using 25% instead of the best-final hypervolume balance (fraction of exploration): final hypervolume +0.010 (t +3.8, n 25)
- synthetic problem, no constraint: best final hypervolume at random allocation at 12% exploration (0.582); best NLPD at exploration only (0.219); cost of using 25% instead of the best-final hypervolume balance (fraction of exploration): final hypervolume +0.037 (t +1.1, n 25)

## C3. When you explore changes mean hypervolume over the campaign, not where you end up
exploration-first schedule (explore first), exploitation-first schedule (explore last), random allocation at 50% exploration (random timing). MAIN problems only: with
budget or time cuts their balance (fraction of exploration) differ (a cut lands before exploitation-first schedule's explore phase), so cuts test balance (fraction of exploration), not order.

- Fe-Co-Ni problem, no constraint: balance (fraction of exploration) exploration-first schedule 0.50, exploitation-first schedule 0.50, random allocation at 50% exploration 0.48
  - exploitation-first schedule minus exploration-first schedule: final hypervolume -0.012 (t -1.6, n 25), NLPD -0.046 (t -1.0, n 25), mean hypervolume over the campaign +0.029 (t +2.9, n 25)
  - exploitation-first schedule minus random allocation at 50% exploration: final hypervolume -0.013 (t -1.6, n 25), NLPD +0.032 (t +0.7, n 25), mean hypervolume over the campaign -0.000 (t -0.0, n 25)
- refractory alloy problem, no constraint: balance (fraction of exploration) exploration-first schedule 0.50, exploitation-first schedule 0.50, random allocation at 50% exploration 0.50
  - exploitation-first schedule minus exploration-first schedule: final hypervolume -0.011 (t -2.6, n 25), NLPD +0.005 (t +0.2, n 25), mean hypervolume over the campaign +0.100 (t +15.6, n 25)
  - exploitation-first schedule minus random allocation at 50% exploration: final hypervolume -0.002 (t -0.5, n 25), NLPD +0.004 (t +0.2, n 25), mean hypervolume over the campaign +0.039 (t +6.2, n 25)
- synthetic problem, no constraint: balance (fraction of exploration) exploration-first schedule 0.50, exploitation-first schedule 0.50, random allocation at 50% exploration 0.52
  - exploitation-first schedule minus exploration-first schedule: final hypervolume -0.030 (t -1.3, n 25), NLPD +0.008 (t +0.0, n 25), mean hypervolume over the campaign -0.026 (t -1.8, n 25)
  - exploitation-first schedule minus random allocation at 50% exploration: final hypervolume +0.006 (t +0.3, n 25), NLPD +0.108 (t +0.6, n 25), mean hypervolume over the campaign -0.023 (t -1.6, n 25)

## C4. Adapting to the campaign's state does not beat random at the same balance (fraction of exploration)
rule-based strategy vs its replay (another seed's sequence, ignores this run) and vs random allocation at 12% exploration (its approximate balance (fraction of exploration));
GP-Hedge vs exploitation only (GP-Hedge's balance (fraction of exploration) is 4-12%).

- Fe-Co-Ni problem, no constraint: rule-based strategy balance (fraction of exploration) 0.10
  - rule-based strategy minus random allocation at 12% exploration: final hypervolume -0.001 (t -0.1, n 25), NLPD +0.096 (t +1.2, n 25), mean hypervolume over the campaign -0.008 (t -1.2, n 25)
  - rule-based strategy minus random allocation at 25% exploration: final hypervolume -0.002 (t -0.3, n 25), NLPD +0.147 (t +1.8, n 25), mean hypervolume over the campaign -0.006 (t -0.8, n 25)
  - GP-Hedge minus exploitation only: final hypervolume -0.008 (t -1.1, n 25), NLPD -0.051 (t -0.3, n 25)
- refractory alloy problem, no constraint: rule-based strategy balance (fraction of exploration) 0.07
  - rule-based strategy minus random allocation at 12% exploration: final hypervolume +0.001 (t +0.3, n 25), NLPD +0.043 (t +2.2, n 25), mean hypervolume over the campaign +0.003 (t +0.7, n 25)
  - rule-based strategy minus random allocation at 25% exploration: final hypervolume +0.008 (t +2.2, n 25), NLPD +0.135 (t +7.5, n 25), mean hypervolume over the campaign +0.009 (t +1.2, n 25)
  - GP-Hedge minus exploitation only: final hypervolume +0.001 (t +0.2, n 25), NLPD -0.084 (t -2.4, n 25)
- Fe-Co-Ni problem, budget cut: rule-based strategy balance (fraction of exploration) 0.06
  - rule-based strategy minus random allocation at 12% exploration: final hypervolume -0.010 (t -1.1, n 25), NLPD -0.056 (t -0.8, n 25), mean hypervolume over the campaign -0.019 (t -1.8, n 25)
  - rule-based strategy minus random allocation at 25% exploration: final hypervolume +0.004 (t +0.5, n 25), NLPD +0.019 (t +0.2, n 25), mean hypervolume over the campaign -0.015 (t -1.7, n 25)
  - GP-Hedge minus exploitation only: final hypervolume +0.016 (t +1.4, n 25), NLPD -0.130 (t -1.1, n 25)
- Fe-Co-Ni problem, budget and time cut: rule-based strategy balance (fraction of exploration) 0.07
  - rule-based strategy minus random allocation at 12% exploration: final hypervolume +0.018 (t +1.6, n 25), NLPD +0.153 (t +2.5, n 25), mean hypervolume over the campaign +0.002 (t +0.3, n 25)
  - rule-based strategy minus random allocation at 25% exploration: final hypervolume +0.012 (t +1.3, n 25), NLPD +0.157 (t +1.8, n 25), mean hypervolume over the campaign +0.010 (t +1.0, n 25)
  - GP-Hedge minus exploitation only: final hypervolume +0.002 (t +0.3, n 25), NLPD -0.170 (t -1.6, n 25)
- refractory alloy problem, budget cut: rule-based strategy balance (fraction of exploration) 0.05
  - rule-based strategy minus random allocation at 12% exploration: final hypervolume +0.008 (t +2.5, n 25), NLPD +0.110 (t +4.5, n 25), mean hypervolume over the campaign +0.007 (t +1.3, n 25)
  - rule-based strategy minus random allocation at 25% exploration: final hypervolume +0.024 (t +5.7, n 25), NLPD +0.181 (t +6.6, n 25), mean hypervolume over the campaign +0.033 (t +3.9, n 25)
  - GP-Hedge minus exploitation only: final hypervolume -0.003 (t -1.1, n 25), NLPD -0.018 (t -0.4, n 25)
- refractory alloy problem, budget and time cut: rule-based strategy balance (fraction of exploration) 0.07
  - rule-based strategy minus random allocation at 12% exploration: final hypervolume +0.005 (t +1.4, n 25), NLPD +0.007 (t +0.2, n 25), mean hypervolume over the campaign -0.000 (t -0.0, n 25)
  - rule-based strategy minus random allocation at 25% exploration: final hypervolume +0.010 (t +2.6, n 25), NLPD +0.147 (t +5.1, n 25), mean hypervolume over the campaign +0.014 (t +3.2, n 25)
  - GP-Hedge minus exploitation only: final hypervolume -0.010 (t -2.0, n 25), NLPD -0.016 (t -0.3, n 25)
- synthetic problem, no constraint: rule-based strategy balance (fraction of exploration) 0.12
  - rule-based strategy minus rule-based strategy replayed from another seed: final hypervolume +0.018 (t +0.5, n 25), NLPD -0.334 (t -1.3, n 25), mean hypervolume over the campaign +0.002 (t +0.2, n 25)
  - rule-based strategy minus random allocation at 12% exploration: final hypervolume +0.045 (t +1.2, n 25), NLPD +0.000 (t +0.0, n 25), mean hypervolume over the campaign +0.006 (t +0.3, n 25)
  - rule-based strategy minus random allocation at 25% exploration: final hypervolume +0.081 (t +2.3, n 25), NLPD -0.388 (t -2.3, n 25), mean hypervolume over the campaign +0.005 (t +0.3, n 25)
  - GP-Hedge minus exploitation only: final hypervolume +0.088 (t +2.2, n 25), NLPD -11.803 (t -2.2, n 25)

## C5. Room for any decision-maker choosing among our strategies per run is small, with or without stocks
Per seed, the best final final hypervolume among the same 9 strategies chosen after the fact, minus the best single strategy.
Runs are deterministic (a repeated run is identical), so this is real for each seed but chosen after the fact;
it is not a bound over all decision sequences.

- Fe-Co-Ni problem, no constraint: no stock: best single exploitation only 0.859; best per run after the fact 0.880 (+0.021); seeds 25
  - element stock limit at level 1.25: best single joint entropy search only 0.849; best per run after the fact 0.877 (+0.028); seeds 25
  - element stock limit at level 1.0: best single joint entropy search only 0.838; best per run after the fact 0.872 (+0.034); seeds 25
- refractory alloy problem, no constraint: no stock: best single GP-Hedge 0.972; best per run after the fact 0.977 (+0.005); seeds 25
  - element stock limit at level 1.25: best single GP-Hedge 0.963; best per run after the fact 0.970 (+0.007); seeds 25
  - element stock limit at level 1.0: best single GP-Hedge 0.949; best per run after the fact 0.960 (+0.011); seeds 25
- synthetic problem, no constraint: no stock: best single rule-based strategy 0.626; best per run after the fact 0.746 (+0.120); seeds 25
  - element stock limit at level 1.25: best single rule-based strategy 0.623; best per run after the fact 0.752 (+0.129); seeds 25
  - element stock limit at level 1.0: best single rule-based strategy 0.585; best per run after the fact 0.691 (+0.106); seeds 25

## C6. Stocks lower final hypervolume but do not change which strategies lead; exploitation weighted by the cost of depleting stock does not separate
Stock runs end early when no affordable composition is left; their final hypervolume is over what they evaluated.

### Fe-Co-Ni problem, no constraint, element stock limit at level 1.25
```
                     final hypervolume  HV_se  mean hypervolume over the campaign   NLPD  NLPD_se  coverage of the 90% interval  balance (fraction of exploration)
strategy                                                           
joint entropy search only          0.849  0.006  0.759  0.449    0.032  0.824  1.000
exploitation weighted by the cost of depleting stock   0.849  0.007  0.757  0.913    0.060  0.781  0.000
random allocation at 25% exploration  0.848  0.005  0.765  0.663    0.051  0.788  0.242
exploration-first schedule       0.848  0.006  0.729  0.519    0.046  0.819  0.500
GP-Hedge          0.846  0.006  0.757  0.801    0.072  0.789  0.059
exploitation only             0.845  0.008  0.759  1.004    0.077  0.758  0.000
rule-based strategy        0.839  0.007  0.759  0.986    0.128  0.761  0.098
random allocation at 50% exploration  0.839  0.006  0.750  0.505    0.036  0.802  0.481
random allocation at 75% exploration  0.825  0.007  0.720  0.354    0.024  0.838  0.758
exploration only          0.778  0.008  0.689  0.406    0.029  0.836  1.000
```
- exploitation weighted by the cost of depleting stock minus joint entropy search only: final hypervolume -0.000 (t -0.0, n 25)
### Fe-Co-Ni problem, no constraint, element stock limit at level 1.0
```
                     final hypervolume  HV_se  mean hypervolume over the campaign   NLPD  NLPD_se  coverage of the 90% interval  balance (fraction of exploration)
strategy                                                           
joint entropy search only          0.838  0.007  0.755  0.585    0.080  0.803  1.000
random allocation at 25% exploration  0.837  0.006  0.756  0.706    0.057  0.779  0.238
exploration-first schedule       0.834  0.006  0.721  0.554    0.036  0.808  0.530
random allocation at 50% exploration  0.832  0.007  0.745  0.663    0.063  0.786  0.479
exploitation weighted by the cost of depleting stock   0.826  0.007  0.747  0.801    0.044  0.795  0.000
exploitation only             0.826  0.008  0.740  1.052    0.081  0.754  0.000
GP-Hedge          0.825  0.008  0.740  0.835    0.088  0.786  0.069
rule-based strategy        0.825  0.008  0.745  0.875    0.058  0.758  0.108
random allocation at 75% exploration  0.824  0.008  0.717  0.379    0.029  0.831  0.760
exploration only          0.781  0.008  0.688  0.407    0.024  0.833  1.000
```
- exploitation weighted by the cost of depleting stock minus joint entropy search only: final hypervolume -0.012 (t -1.3, n 25)

### refractory alloy problem, no constraint, element stock limit at level 1.25
```
                     final hypervolume  HV_se  mean hypervolume over the campaign   NLPD  NLPD_se  coverage of the 90% interval  balance (fraction of exploration)
strategy                                                           
GP-Hedge          0.963  0.002  0.835  0.303    0.019  0.881  0.050
exploitation weighted by the cost of depleting stock   0.960  0.005  0.849  0.386    0.023  0.879  0.000
exploitation only             0.958  0.006  0.853  0.413    0.018  0.869  0.000
rule-based strategy        0.957  0.006  0.847  0.284    0.014  0.870  0.089
random allocation at 25% exploration  0.956  0.002  0.845  0.146    0.014  0.871  0.238
exploration-first schedule       0.951  0.003  0.763 -0.007    0.011  0.885  0.503
random allocation at 50% exploration  0.947  0.003  0.825 -0.021    0.016  0.883  0.500
joint entropy search only          0.917  0.002  0.817  0.168    0.017  0.848  1.000
random allocation at 75% exploration  0.915  0.005  0.781 -0.091    0.015  0.883  0.758
exploration only          0.745  0.007  0.616 -0.114    0.017  0.855  1.000
```
- exploitation weighted by the cost of depleting stock minus GP-Hedge: final hypervolume -0.004 (t -0.6, n 25)
### refractory alloy problem, no constraint, element stock limit at level 1.0
```
                     final hypervolume  HV_se  mean hypervolume over the campaign   NLPD  NLPD_se  coverage of the 90% interval  balance (fraction of exploration)
strategy                                                           
GP-Hedge          0.949  0.003  0.803  0.386    0.032  0.861  0.062
exploitation only             0.949  0.005  0.827  0.447    0.027  0.861  0.000
exploitation weighted by the cost of depleting stock   0.946  0.004  0.821  0.442    0.027  0.859  0.000
random allocation at 25% exploration  0.945  0.003  0.820  0.199    0.023  0.860  0.246
rule-based strategy        0.945  0.005  0.823  0.270    0.015  0.866  0.119
random allocation at 50% exploration  0.934  0.003  0.800  0.060    0.018  0.870  0.485
exploration-first schedule       0.929  0.002  0.730  0.017    0.017  0.874  0.593
joint entropy search only          0.908  0.002  0.793  0.265    0.028  0.832  1.000
random allocation at 75% exploration  0.908  0.004  0.772 -0.068    0.021  0.878  0.759
exploration only          0.751  0.006  0.613 -0.097    0.023  0.862  1.000
```
- exploitation weighted by the cost of depleting stock minus GP-Hedge: final hypervolume -0.003 (t -0.6, n 25)

### synthetic problem, no constraint, element stock limit at level 1.25
```
                     final hypervolume  HV_se  mean hypervolume over the campaign   NLPD  NLPD_se  coverage of the 90% interval  balance (fraction of exploration)
strategy                                                           
rule-based strategy        0.623  0.024  0.479  0.555    0.129  0.899  0.114
GP-Hedge          0.615  0.027  0.485  1.099    0.284  0.889  0.066
exploitation weighted by the cost of depleting stock   0.594  0.026  0.448  1.661    0.413  0.837  0.000
exploration-first schedule       0.577  0.024  0.472  0.314    0.090  0.911  0.500
random allocation at 25% exploration  0.567  0.024  0.477  0.516    0.155  0.911  0.264
exploitation only             0.560  0.023  0.435  1.361    0.236  0.839  0.000
random allocation at 75% exploration  0.533  0.017  0.465  0.239    0.092  0.918  0.735
random allocation at 50% exploration  0.520  0.014  0.469  0.330    0.130  0.905  0.516
joint entropy search only          0.514  0.018  0.422  2.593    1.041  0.888  1.000
exploration only          0.484  0.011  0.439  0.246    0.094  0.906  1.000
```
- exploitation weighted by the cost of depleting stock minus rule-based strategy: final hypervolume -0.029 (t -0.8, n 25)
### synthetic problem, no constraint, element stock limit at level 1.0
```
                     final hypervolume  HV_se  mean hypervolume over the campaign   NLPD  NLPD_se  coverage of the 90% interval  balance (fraction of exploration)
strategy                                                           
rule-based strategy        0.585  0.020  0.471  0.602    0.250  0.906  0.121
exploitation weighted by the cost of depleting stock   0.581  0.016  0.441  0.899    0.138  0.870  0.000
exploitation only             0.579  0.020  0.437  1.153    0.164  0.831  0.000
random allocation at 25% exploration  0.555  0.020  0.475  0.335    0.072  0.914  0.267
GP-Hedge          0.547  0.022  0.469  3.321    1.607  0.859  0.072
exploration-first schedule       0.535  0.017  0.468  0.211    0.075  0.918  0.515
random allocation at 75% exploration  0.526  0.015  0.464  0.226    0.131  0.918  0.733
random allocation at 50% exploration  0.523  0.015  0.469  0.195    0.094  0.928  0.515
joint entropy search only          0.492  0.018  0.415  2.286    0.563  0.873  1.000
exploration only          0.481  0.012  0.437  0.246    0.086  0.898  1.000
```
- exploitation weighted by the cost of depleting stock minus rule-based strategy: final hypervolume -0.004 (t -0.2, n 25)

## C7. mutual information does not track model accuracy within a strategy
Total mutual information = sum of the logged information_gain over the campaign; Spearman with refit final NLPD (positive = more mutual information,
worse model), within each strategy, and pooled across strategies.

- Fe-Co-Ni problem, no constraint: pooled rho +0.37; within strategy: exploration-first schedule +0.01, GP-Hedge +0.20, exploration only +0.13, joint entropy search only -0.17, random allocation at 25% exploration +0.05, random allocation at 50% exploration +0.04, random allocation at 75% exploration +0.37, rule-based strategy +0.03, exploitation only -0.02
- refractory alloy problem, no constraint: pooled rho +0.70; within strategy: exploration-first schedule -0.05, GP-Hedge -0.09, exploration only -0.20, joint entropy search only +0.37, random allocation at 25% exploration +0.21, random allocation at 50% exploration +0.22, random allocation at 75% exploration +0.27, rule-based strategy -0.17, exploitation only +0.09
- synthetic problem, no constraint: pooled rho +0.24; within strategy: exploration-first schedule -0.03, GP-Hedge -0.27, exploration only +0.29, joint entropy search only -0.55, random allocation at 25% exploration -0.25, random allocation at 50% exploration -0.62, random allocation at 75% exploration -0.32, rule-based strategy -0.12, exploitation only -0.74

