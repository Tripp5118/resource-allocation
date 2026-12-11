Numbers behind every claim of the revision, regenerated from the refit tables in one place.

## C1. Mixing exploration matters: pure IVR loses HV everywhere; a small IVR share buys NLPD at little HV cost
Runs: v4 refit, MAIN problems. Paired over seeds.

### Magnets-MAIN
```
                     HV  HV_se  speed   NLPD  NLPD_se  cov90  share
strategy                                                           
qEHVI             0.859  0.006  0.762  0.842    0.043  0.799  0.000
Random-12pct-IVR  0.857  0.004  0.770  0.671    0.043  0.798  0.111
Random-25pct-IVR  0.858  0.003  0.769  0.620    0.037  0.796  0.242
Random-50pct-IVR  0.849  0.005  0.755  0.448    0.034  0.817  0.481
Random-75pct-IVR  0.827  0.007  0.719  0.344    0.023  0.840  0.758
IVR-only          0.775  0.008  0.687  0.381    0.020  0.838  1.000
```
- Random-25 minus qEHVI: HV -0.001 (t -0.1, n 25), NLPD -0.222 (t -4.4, n 25)
- IVR-only minus qEHVI: HV -0.084 (t -8.7, n 25)

### MP-D_MAIN
```
                     HV  HV_se  speed   NLPD  NLPD_se  cov90  share
strategy                                                           
qEHVI             0.972  0.002  0.873  0.411    0.025  0.880  0.000
Random-12pct-IVR  0.969  0.002  0.863  0.218    0.017  0.873  0.122
Random-25pct-IVR  0.962  0.002  0.857  0.126    0.015  0.882  0.242
Random-50pct-IVR  0.948  0.003  0.825 -0.020    0.015  0.885  0.500
Random-75pct-IVR  0.916  0.005  0.782 -0.090    0.014  0.880  0.758
IVR-only          0.750  0.006  0.623 -0.126    0.011  0.863  1.000
```
- Random-25 minus qEHVI: HV -0.010 (t -3.8, n 25), NLPD -0.286 (t -11.1, n 25)
- IVR-only minus qEHVI: HV -0.222 (t -36.4, n 25)

### SYN-PEAKS_MAIN
```
                     HV  HV_se  speed    NLPD  NLPD_se  cov90  share
strategy                                                            
qEHVI             0.516  0.031  0.429  20.923    6.432  0.743  0.000
Random-12pct-IVR  0.582  0.025  0.473   0.496    0.113  0.899  0.129
Random-25pct-IVR  0.545  0.021  0.474   0.885    0.167  0.882  0.264
Random-50pct-IVR  0.516  0.013  0.469   0.433    0.141  0.900  0.516
Random-75pct-IVR  0.533  0.017  0.465   0.238    0.092  0.918  0.735
IVR-only          0.489  0.012  0.440   0.219    0.091  0.906  1.000
```
- Random-25 minus qEHVI: HV +0.029 (t +0.9, n 25), NLPD -20.038 (t -3.1, n 25)
- IVR-only minus qEHVI: HV -0.027 (t -0.8, n 25)

## C2. The best share differs by problem, but one moderate share costs little
Fixed shares only (qEHVI, Random-12/25/50/75, IVR-only). 'Cost of 25%' = best-HV share minus Random-25, paired.

- Magnets-MAIN: best HV at qEHVI (0.859); best NLPD at Random-75pct-IVR (0.344); cost of using 25% instead of the best-HV share: HV +0.001 (t +0.1, n 25)
- MP-D_MAIN: best HV at qEHVI (0.972); best NLPD at IVR-only (-0.126); cost of using 25% instead of the best-HV share: HV +0.010 (t +3.8, n 25)
- SYN-PEAKS_MAIN: best HV at Random-12pct-IVR (0.582); best NLPD at IVR-only (0.219); cost of using 25% instead of the best-HV share: HV +0.037 (t +1.1, n 25)

## C3. When you explore changes speed, not where you end up
Fixed-Mixed (explore first), Exploit-First (explore last), Random-50 (random timing). MAIN problems only: with
budget or time cuts their shares differ (a cut lands before Exploit-First's explore phase), so cuts test share, not order.

- Magnets-MAIN: shares Fixed-Mixed 0.50, Exploit-First 0.50, Random-50pct-IVR 0.48
  - Exploit-First minus Fixed-Mixed: HV -0.012 (t -1.6, n 25), NLPD -0.046 (t -1.0, n 25), speed +0.029 (t +2.9, n 25)
  - Exploit-First minus Random-50pct-IVR: HV -0.013 (t -1.6, n 25), NLPD +0.032 (t +0.7, n 25), speed -0.000 (t -0.0, n 25)
- MP-D_MAIN: shares Fixed-Mixed 0.50, Exploit-First 0.50, Random-50pct-IVR 0.50
  - Exploit-First minus Fixed-Mixed: HV -0.011 (t -2.6, n 25), NLPD +0.005 (t +0.2, n 25), speed +0.100 (t +15.6, n 25)
  - Exploit-First minus Random-50pct-IVR: HV -0.002 (t -0.5, n 25), NLPD +0.004 (t +0.2, n 25), speed +0.039 (t +6.2, n 25)
- SYN-PEAKS_MAIN: shares Fixed-Mixed 0.50, Exploit-First 0.50, Random-50pct-IVR 0.52
  - Exploit-First minus Fixed-Mixed: HV -0.030 (t -1.3, n 25), NLPD +0.008 (t +0.0, n 25), speed -0.026 (t -1.8, n 25)
  - Exploit-First minus Random-50pct-IVR: HV +0.006 (t +0.3, n 25), NLPD +0.108 (t +0.6, n 25), speed -0.023 (t -1.6, n 25)

## C4. Adapting to the campaign's state does not beat random at the same share
Rule-Based vs its replay (another seed's sequence, ignores this run) and vs Random-12 (its approximate share);
GP-Hedge vs qEHVI (GP-Hedge's share is 4-12%).

- Magnets-MAIN: Rule-Based share 0.10
  - Rule-Based minus Random-12pct-IVR: HV -0.001 (t -0.1, n 25), NLPD +0.096 (t +1.2, n 25), speed -0.008 (t -1.2, n 25)
  - Rule-Based minus Random-25pct-IVR: HV -0.002 (t -0.3, n 25), NLPD +0.147 (t +1.8, n 25), speed -0.006 (t -0.8, n 25)
  - GP-Hedge minus qEHVI: HV -0.008 (t -1.1, n 25), NLPD -0.051 (t -0.3, n 25)
- MP-D_MAIN: Rule-Based share 0.07
  - Rule-Based minus Random-12pct-IVR: HV +0.001 (t +0.3, n 25), NLPD +0.043 (t +2.2, n 25), speed +0.003 (t +0.7, n 25)
  - Rule-Based minus Random-25pct-IVR: HV +0.008 (t +2.2, n 25), NLPD +0.135 (t +7.5, n 25), speed +0.009 (t +1.2, n 25)
  - GP-Hedge minus qEHVI: HV +0.001 (t +0.2, n 25), NLPD -0.084 (t -2.4, n 25)
- Magnets-BUDGET: Rule-Based share 0.06
  - Rule-Based minus Random-12pct-IVR: HV -0.010 (t -1.1, n 25), NLPD -0.056 (t -0.8, n 25), speed -0.019 (t -1.8, n 25)
  - Rule-Based minus Random-25pct-IVR: HV +0.004 (t +0.5, n 25), NLPD +0.019 (t +0.2, n 25), speed -0.015 (t -1.7, n 25)
  - GP-Hedge minus qEHVI: HV +0.016 (t +1.4, n 25), NLPD -0.130 (t -1.1, n 25)
- Magnets-DUAL: Rule-Based share 0.07
  - Rule-Based minus Random-12pct-IVR: HV +0.018 (t +1.6, n 25), NLPD +0.153 (t +2.5, n 25), speed +0.002 (t +0.3, n 25)
  - Rule-Based minus Random-25pct-IVR: HV +0.012 (t +1.3, n 25), NLPD +0.157 (t +1.8, n 25), speed +0.010 (t +1.0, n 25)
  - GP-Hedge minus qEHVI: HV +0.002 (t +0.3, n 25), NLPD -0.170 (t -1.6, n 25)
- MP-D_BUDGET: Rule-Based share 0.05
  - Rule-Based minus Random-12pct-IVR: HV +0.008 (t +2.5, n 25), NLPD +0.110 (t +4.5, n 25), speed +0.007 (t +1.3, n 25)
  - Rule-Based minus Random-25pct-IVR: HV +0.024 (t +5.7, n 25), NLPD +0.181 (t +6.6, n 25), speed +0.033 (t +3.9, n 25)
  - GP-Hedge minus qEHVI: HV -0.003 (t -1.1, n 25), NLPD -0.018 (t -0.4, n 25)
- MP-D_DUAL: Rule-Based share 0.07
  - Rule-Based minus Random-12pct-IVR: HV +0.005 (t +1.4, n 25), NLPD +0.007 (t +0.2, n 25), speed -0.000 (t -0.0, n 25)
  - Rule-Based minus Random-25pct-IVR: HV +0.010 (t +2.6, n 25), NLPD +0.147 (t +5.1, n 25), speed +0.014 (t +3.2, n 25)
  - GP-Hedge minus qEHVI: HV -0.010 (t -2.0, n 25), NLPD -0.016 (t -0.3, n 25)
- SYN-PEAKS_MAIN: Rule-Based share 0.12
  - Rule-Based minus Rule-Based-replay: HV +0.018 (t +0.5, n 25), NLPD -0.334 (t -1.3, n 25), speed +0.002 (t +0.2, n 25)
  - Rule-Based minus Random-12pct-IVR: HV +0.045 (t +1.2, n 25), NLPD +0.000 (t +0.0, n 25), speed +0.006 (t +0.3, n 25)
  - Rule-Based minus Random-25pct-IVR: HV +0.081 (t +2.3, n 25), NLPD -0.388 (t -2.3, n 25), speed +0.005 (t +0.3, n 25)
  - GP-Hedge minus qEHVI: HV +0.088 (t +2.2, n 25), NLPD -11.803 (t -2.2, n 25)

## C5. Room for any allocator choosing among our strategies per run is small, with or without stocks
Per seed, the best final HV among the same 9 strategies chosen after the fact, minus the best single strategy.
Runs are deterministic (a repeated run is identical), so this is real for each seed but chosen after the fact;
it is not a bound over all decision sequences (see figures/v4/tree_d3.txt: early choices alone spread HV widely).

- Magnets-MAIN: no stock: best single qEHVI 0.859; best per run after the fact 0.880 (+0.021); seeds 25
  - stock 1.25x: best single JES-only 0.849; best per run after the fact 0.877 (+0.028); seeds 25
  - stock 1.0x: best single JES-only 0.838; best per run after the fact 0.872 (+0.034); seeds 25
- MP-D_MAIN: no stock: best single GP-Hedge 0.972; best per run after the fact 0.977 (+0.005); seeds 25
  - stock 1.25x: best single GP-Hedge 0.963; best per run after the fact 0.970 (+0.007); seeds 25
  - stock 1.0x: best single GP-Hedge 0.949; best per run after the fact 0.960 (+0.011); seeds 25
- SYN-PEAKS_MAIN: no stock: best single Rule-Based 0.626; best per run after the fact 0.746 (+0.120); seeds 25
  - stock 1.25x: best single Rule-Based 0.623; best per run after the fact 0.752 (+0.129); seeds 25
  - stock 1.0x: best single Rule-Based 0.585; best per run after the fact 0.691 (+0.106); seeds 25

## C6. Stocks lower HV but do not change which strategies lead; depletion-priced qEHVI does not separate
Stock runs end early when no affordable composition is left; their HV is over what they evaluated.

### Magnets-MAIN, stock 1.25x
```
                     HV  HV_se  speed   NLPD  NLPD_se  cov90  share
strategy                                                           
JES-only          0.849  0.006  0.759  0.449    0.032  0.824  1.000
qEHVI-depletion   0.849  0.007  0.757  0.913    0.060  0.781  0.000
Random-25pct-IVR  0.848  0.005  0.765  0.663    0.051  0.788  0.242
Fixed-Mixed       0.848  0.006  0.729  0.519    0.046  0.819  0.500
GP-Hedge          0.846  0.006  0.757  0.801    0.072  0.789  0.059
qEHVI             0.845  0.008  0.759  1.004    0.077  0.758  0.000
Rule-Based        0.839  0.007  0.759  0.986    0.128  0.761  0.098
Random-50pct-IVR  0.839  0.006  0.750  0.505    0.036  0.802  0.481
Random-75pct-IVR  0.825  0.007  0.720  0.354    0.024  0.838  0.758
IVR-only          0.778  0.008  0.689  0.406    0.029  0.836  1.000
```
- qEHVI-depletion minus JES-only: HV -0.000 (t -0.0, n 25)
### Magnets-MAIN, stock 1.0x
```
                     HV  HV_se  speed   NLPD  NLPD_se  cov90  share
strategy                                                           
JES-only          0.838  0.007  0.755  0.585    0.080  0.803  1.000
Random-25pct-IVR  0.837  0.006  0.756  0.706    0.057  0.779  0.238
Fixed-Mixed       0.834  0.006  0.721  0.554    0.036  0.808  0.530
Random-50pct-IVR  0.832  0.007  0.745  0.663    0.063  0.786  0.479
qEHVI-depletion   0.826  0.007  0.747  0.801    0.044  0.795  0.000
qEHVI             0.826  0.008  0.740  1.052    0.081  0.754  0.000
GP-Hedge          0.825  0.008  0.740  0.835    0.088  0.786  0.069
Rule-Based        0.825  0.008  0.745  0.875    0.058  0.758  0.108
Random-75pct-IVR  0.824  0.008  0.717  0.379    0.029  0.831  0.760
IVR-only          0.781  0.008  0.688  0.407    0.024  0.833  1.000
```
- qEHVI-depletion minus JES-only: HV -0.012 (t -1.3, n 25)

### MP-D_MAIN, stock 1.25x
```
                     HV  HV_se  speed   NLPD  NLPD_se  cov90  share
strategy                                                           
GP-Hedge          0.963  0.002  0.835  0.303    0.019  0.881  0.050
qEHVI-depletion   0.960  0.005  0.849  0.386    0.023  0.879  0.000
qEHVI             0.958  0.006  0.853  0.413    0.018  0.869  0.000
Rule-Based        0.957  0.006  0.847  0.284    0.014  0.870  0.089
Random-25pct-IVR  0.956  0.002  0.845  0.146    0.014  0.871  0.238
Fixed-Mixed       0.951  0.003  0.763 -0.007    0.011  0.885  0.503
Random-50pct-IVR  0.947  0.003  0.825 -0.021    0.016  0.883  0.500
JES-only          0.917  0.002  0.817  0.168    0.017  0.848  1.000
Random-75pct-IVR  0.915  0.005  0.781 -0.091    0.015  0.883  0.758
IVR-only          0.745  0.007  0.616 -0.114    0.017  0.855  1.000
```
- qEHVI-depletion minus GP-Hedge: HV -0.004 (t -0.6, n 25)
### MP-D_MAIN, stock 1.0x
```
                     HV  HV_se  speed   NLPD  NLPD_se  cov90  share
strategy                                                           
GP-Hedge          0.949  0.003  0.803  0.386    0.032  0.861  0.062
qEHVI             0.949  0.005  0.827  0.447    0.027  0.861  0.000
qEHVI-depletion   0.946  0.004  0.821  0.442    0.027  0.859  0.000
Random-25pct-IVR  0.945  0.003  0.820  0.199    0.023  0.860  0.246
Rule-Based        0.945  0.005  0.823  0.270    0.015  0.866  0.119
Random-50pct-IVR  0.934  0.003  0.800  0.060    0.018  0.870  0.485
Fixed-Mixed       0.929  0.002  0.730  0.017    0.017  0.874  0.593
JES-only          0.908  0.002  0.793  0.265    0.028  0.832  1.000
Random-75pct-IVR  0.908  0.004  0.772 -0.068    0.021  0.878  0.759
IVR-only          0.751  0.006  0.613 -0.097    0.023  0.862  1.000
```
- qEHVI-depletion minus GP-Hedge: HV -0.003 (t -0.6, n 25)

### SYN-PEAKS_MAIN, stock 1.25x
```
                     HV  HV_se  speed   NLPD  NLPD_se  cov90  share
strategy                                                           
Rule-Based        0.623  0.024  0.479  0.555    0.129  0.899  0.114
GP-Hedge          0.615  0.027  0.485  1.099    0.284  0.889  0.066
qEHVI-depletion   0.594  0.026  0.448  1.661    0.413  0.837  0.000
Fixed-Mixed       0.577  0.024  0.472  0.314    0.090  0.911  0.500
Random-25pct-IVR  0.567  0.024  0.477  0.516    0.155  0.911  0.264
qEHVI             0.560  0.023  0.435  1.361    0.236  0.839  0.000
Random-75pct-IVR  0.533  0.017  0.465  0.239    0.092  0.918  0.735
Random-50pct-IVR  0.520  0.014  0.469  0.330    0.130  0.905  0.516
JES-only          0.514  0.018  0.422  2.593    1.041  0.888  1.000
IVR-only          0.484  0.011  0.439  0.246    0.094  0.906  1.000
```
- qEHVI-depletion minus Rule-Based: HV -0.029 (t -0.8, n 25)
### SYN-PEAKS_MAIN, stock 1.0x
```
                     HV  HV_se  speed   NLPD  NLPD_se  cov90  share
strategy                                                           
Rule-Based        0.585  0.020  0.471  0.602    0.250  0.906  0.121
qEHVI-depletion   0.581  0.016  0.441  0.899    0.138  0.870  0.000
qEHVI             0.579  0.020  0.437  1.153    0.164  0.831  0.000
Random-25pct-IVR  0.555  0.020  0.475  0.335    0.072  0.914  0.267
GP-Hedge          0.547  0.022  0.469  3.321    1.607  0.859  0.072
Fixed-Mixed       0.535  0.017  0.468  0.211    0.075  0.918  0.515
Random-75pct-IVR  0.526  0.015  0.464  0.226    0.131  0.918  0.733
Random-50pct-IVR  0.523  0.015  0.469  0.195    0.094  0.928  0.515
JES-only          0.492  0.018  0.415  2.286    0.563  0.873  1.000
IVR-only          0.481  0.012  0.437  0.246    0.086  0.898  1.000
```
- qEHVI-depletion minus Rule-Based: HV -0.004 (t -0.2, n 25)

## C7. MI does not track model accuracy within a strategy
Total MI = sum of the logged information_gain over the campaign; Spearman with refit final NLPD (positive = more MI,
worse model), within each strategy, and pooled across strategies.

- Magnets-MAIN: pooled rho +0.37; within strategy: Fixed-Mixed +0.01, GP-Hedge +0.20, IVR-only +0.13, JES-only -0.17, Random-25pct-IVR +0.05, Random-50pct-IVR +0.04, Random-75pct-IVR +0.37, Rule-Based +0.03, qEHVI -0.02
- MP-D_MAIN: pooled rho +0.70; within strategy: Fixed-Mixed -0.05, GP-Hedge -0.09, IVR-only -0.20, JES-only +0.37, Random-25pct-IVR +0.21, Random-50pct-IVR +0.22, Random-75pct-IVR +0.27, Rule-Based -0.17, qEHVI +0.09
- SYN-PEAKS_MAIN: pooled rho +0.24; within strategy: Fixed-Mixed -0.03, GP-Hedge -0.27, IVR-only +0.29, JES-only -0.55, Random-25pct-IVR -0.25, Random-50pct-IVR -0.62, Random-75pct-IVR -0.32, Rule-Based -0.12, qEHVI -0.74

