Numbers sheet `agent`. Put `% num: agent` on the line above any sentence that uses a number from this sheet. Values are means over 25 seeds, paired by seed. 't' is the paired mean difference divided by its standard error.

LLM agent vs the non-LLM strategies, paired by seed, on every problem and stock level.

=== Fe-Co-Ni problem, no constraint, no stock limit: agent n=25, balance (fraction of exploration) 0.49 (range 0.45-0.51), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval       mutual information
strategy                                             
LLM agent        0.855  0.753  0.517  0.809   86.849
exploration-first schedule       0.849  0.726  0.525  0.819   84.282
random allocation at 12% exploration  0.857  0.770  0.671  0.798  108.256
random allocation at 25% exploration  0.858  0.769  0.620  0.796   98.160
random allocation at 50% exploration  0.849  0.755  0.448  0.817   90.488
random allocation at 75% exploration  0.827  0.719  0.344  0.840   67.426
rule-based strategy        0.857  0.762  0.767  0.797  105.156
initial-exploration schedule            0.856  0.750  0.727  0.827  104.971
exploitation only             0.859  0.762  0.842  0.799  112.648
  LLM agent minus exploitation only: final hypervolume -0.004 (t -0.6, better 11/25), mean hypervolume over the campaign -0.009 (t -0.8, better 10/25), NLPD -0.325 (t -5.9, better 23/25), coverage of the 90% interval +0.010 (t +0.9, better 15/25), mutual information -25.798 (t -9.5, better 0/25)
  LLM agent minus rule-based strategy: final hypervolume -0.002 (t -0.3, better 11/25), mean hypervolume over the campaign -0.010 (t -1.0, better 10/25), NLPD -0.250 (t -3.0, better 18/25), coverage of the 90% interval +0.012 (t +1.0, better 14/25), mutual information -18.307 (t -6.2, better 3/25)
  LLM agent minus exploration-first schedule: final hypervolume +0.006 (t +1.0, better 13/25), mean hypervolume over the campaign +0.027 (t +3.6, better 19/25), NLPD -0.009 (t -0.2, better 15/25), coverage of the 90% interval -0.010 (t -1.0, better 10/25), mutual information +2.567 (t +1.1, better 14/25)
  LLM agent minus random allocation at 12% exploration: final hypervolume -0.002 (t -0.4, better 10/25), mean hypervolume over the campaign -0.018 (t -2.0, better 9/25), NLPD -0.155 (t -2.6, better 18/25), coverage of the 90% interval +0.011 (t +1.2, better 16/25), mutual information -21.406 (t -7.0, better 1/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.003 (t -0.7, better 11/25), mean hypervolume over the campaign -0.016 (t -1.9, better 9/25), NLPD -0.103 (t -1.9, better 17/25), coverage of the 90% interval +0.013 (t +1.3, better 13/25), mutual information -11.311 (t -4.5, better 5/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume +0.006 (t +0.8, better 15/25), mean hypervolume over the campaign -0.003 (t -0.3, better 12/25), NLPD +0.069 (t +1.5, better 10/25), coverage of the 90% interval -0.008 (t -0.9, better 10/25), mutual information -3.639 (t -1.7, better 11/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.028 (t +3.3, better 17/25), mean hypervolume over the campaign +0.033 (t +3.6, better 22/25), NLPD +0.173 (t +4.7, better 3/25), coverage of the 90% interval -0.031 (t -3.7, better 6/25), mutual information +19.423 (t +10.3, better 25/25)
  LLM agent minus initial-exploration schedule: final hypervolume -0.001 (t -0.2, better 11/25), mean hypervolume over the campaign +0.003 (t +0.3, better 14/25), NLPD -0.211 (t -3.6, better 20/25), coverage of the 90% interval -0.018 (t -1.5, better 10/25), mutual information -18.122 (t -5.1, better 3/25)

=== Fe-Co-Ni problem, budget cut, no stock limit: agent n=25, balance (fraction of exploration) 0.49 (range 0.44-0.52), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval      mutual information
strategy                                            
LLM agent        0.798  0.675  0.738  0.792  60.484
exploration-first schedule       0.806  0.676  0.665  0.796  54.050
random allocation at 12% exploration  0.832  0.713  0.847  0.799  73.705
random allocation at 25% exploration  0.819  0.710  0.772  0.799  70.357
random allocation at 50% exploration  0.804  0.673  0.665  0.793  59.139
random allocation at 75% exploration  0.784  0.669  0.628  0.807  49.134
rule-based strategy        0.822  0.694  0.791  0.803  76.347
exploitation only             0.801  0.691  1.033  0.803  76.296
  LLM agent minus exploitation only: final hypervolume -0.003 (t -0.2, better 8/25), mean hypervolume over the campaign -0.016 (t -1.3, better 8/25), NLPD -0.294 (t -2.6, better 18/25), coverage of the 90% interval -0.011 (t -0.7, better 9/25), mutual information -15.812 (t -8.0, better 0/25)
  LLM agent minus rule-based strategy: final hypervolume -0.025 (t -2.0, better 7/25), mean hypervolume over the campaign -0.020 (t -1.8, better 7/25), NLPD -0.053 (t -0.8, better 15/25), coverage of the 90% interval -0.011 (t -1.1, better 13/25), mutual information -15.863 (t -6.3, better 1/25)
  LLM agent minus exploration-first schedule: final hypervolume -0.008 (t -0.7, better 9/25), mean hypervolume over the campaign -0.001 (t -0.1, better 12/25), NLPD +0.074 (t +1.2, better 12/25), coverage of the 90% interval -0.004 (t -0.4, better 11/25), mutual information +6.434 (t +3.5, better 17/25)
  LLM agent minus random allocation at 12% exploration: final hypervolume -0.035 (t -3.2, better 6/25), mean hypervolume over the campaign -0.038 (t -4.6, better 4/25), NLPD -0.109 (t -1.1, better 15/25), coverage of the 90% interval -0.007 (t -0.5, better 10/25), mutual information -13.221 (t -7.2, better 1/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.021 (t -1.8, better 9/25), mean hypervolume over the campaign -0.035 (t -3.5, better 3/25), NLPD -0.034 (t -0.3, better 11/25), coverage of the 90% interval -0.007 (t -0.6, better 11/25), mutual information -9.873 (t -4.7, better 4/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume -0.006 (t -0.5, better 14/25), mean hypervolume over the campaign +0.001 (t +0.1, better 12/25), NLPD +0.073 (t +1.0, better 9/25), coverage of the 90% interval -0.001 (t -0.1, better 11/25), mutual information +1.345 (t +0.7, better 14/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.014 (t +1.2, better 15/25), mean hypervolume over the campaign +0.006 (t +0.6, better 14/25), NLPD +0.110 (t +1.6, better 10/25), coverage of the 90% interval -0.016 (t -1.4, better 9/25), mutual information +11.350 (t +7.5, better 23/25)

=== Fe-Co-Ni problem, budget and time cut, no stock limit: agent n=25, balance (fraction of exploration) 0.48 (range 0.42-0.60), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval      mutual information
strategy                                            
LLM agent        0.811  0.693  0.764  0.797  60.337
exploration-first schedule       0.788  0.644  0.591  0.815  45.109
random allocation at 12% exploration  0.812  0.700  0.774  0.804  72.413
random allocation at 25% exploration  0.818  0.692  0.770  0.794  67.426
random allocation at 50% exploration  0.801  0.670  0.595  0.812  57.873
random allocation at 75% exploration  0.795  0.663  0.600  0.816  46.208
rule-based strategy        0.830  0.702  0.927  0.793  74.703
exploitation only             0.820  0.695  0.998  0.782  78.299
  LLM agent minus exploitation only: final hypervolume -0.009 (t -0.8, better 10/25), mean hypervolume over the campaign -0.002 (t -0.1, better 13/25), NLPD -0.234 (t -2.5, better 17/25), coverage of the 90% interval +0.015 (t +0.9, better 14/25), mutual information -17.961 (t -7.0, better 1/25)
  LLM agent minus rule-based strategy: final hypervolume -0.019 (t -2.2, better 6/25), mean hypervolume over the campaign -0.009 (t -0.8, better 11/25), NLPD -0.163 (t -1.5, better 14/25), coverage of the 90% interval +0.004 (t +0.2, better 12/25), mutual information -14.365 (t -6.0, better 2/25)
  LLM agent minus exploration-first schedule: final hypervolume +0.023 (t +1.9, better 16/25), mean hypervolume over the campaign +0.049 (t +4.2, better 18/25), NLPD +0.172 (t +2.7, better 9/25), coverage of the 90% interval -0.019 (t -1.6, better 9/25), mutual information +15.229 (t +8.4, better 24/25)
  LLM agent minus random allocation at 12% exploration: final hypervolume -0.001 (t -0.1, better 11/25), mean hypervolume over the campaign -0.006 (t -0.6, better 12/25), NLPD -0.010 (t -0.1, better 11/25), coverage of the 90% interval -0.007 (t -0.4, better 12/25), mutual information -12.076 (t -4.7, better 6/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.007 (t -0.5, better 11/25), mean hypervolume over the campaign +0.001 (t +0.1, better 13/25), NLPD -0.006 (t -0.1, better 13/25), coverage of the 90% interval +0.003 (t +0.2, better 11/25), mutual information -7.089 (t -3.3, better 7/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume +0.010 (t +0.9, better 16/25), mean hypervolume over the campaign +0.023 (t +1.9, better 18/25), NLPD +0.168 (t +2.2, better 10/25), coverage of the 90% interval -0.015 (t -1.0, better 11/25), mutual information +2.464 (t +1.5, better 15/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.016 (t +1.0, better 14/25), mean hypervolume over the campaign +0.030 (t +2.3, better 19/25), NLPD +0.164 (t +2.7, better 9/25), coverage of the 90% interval -0.019 (t -1.6, better 7/25), mutual information +14.129 (t +9.5, better 25/25)

=== refractory alloy problem, no constraint, no stock limit: agent n=25, balance (fraction of exploration) 0.48 (range 0.44-0.54), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval       mutual information
strategy                                             
LLM agent        0.950  0.837 -0.013  0.882   91.821
exploration-first schedule       0.957  0.764 -0.021  0.896   97.420
random allocation at 12% exploration  0.969  0.863  0.218  0.873  112.621
random allocation at 25% exploration  0.962  0.857  0.126  0.882  107.057
random allocation at 50% exploration  0.948  0.825 -0.020  0.885   87.495
random allocation at 75% exploration  0.916  0.782 -0.090  0.880   61.563
rule-based strategy        0.970  0.866  0.261  0.885  114.805
initial-exploration schedule            0.966  0.857  0.323  0.886  114.009
exploitation only             0.972  0.873  0.411  0.880  111.307
  LLM agent minus exploitation only: final hypervolume -0.022 (t -6.8, better 1/25), mean hypervolume over the campaign -0.036 (t -5.3, better 1/25), NLPD -0.424 (t -14.6, better 25/25), coverage of the 90% interval +0.002 (t +0.2, better 14/25), mutual information -19.486 (t -6.7, better 1/25)
  LLM agent minus rule-based strategy: final hypervolume -0.020 (t -6.2, better 1/25), mean hypervolume over the campaign -0.029 (t -4.5, better 3/25), NLPD -0.274 (t -14.2, better 24/25), coverage of the 90% interval -0.002 (t -0.3, better 13/25), mutual information -22.984 (t -8.7, better 1/25)
  LLM agent minus exploration-first schedule: final hypervolume -0.007 (t -1.7, better 13/25), mean hypervolume over the campaign +0.073 (t +12.2, better 25/25), NLPD +0.008 (t +0.4, better 13/25), coverage of the 90% interval -0.014 (t -1.7, better 12/25), mutual information -5.599 (t -2.0, better 7/25)
  LLM agent minus random allocation at 12% exploration: final hypervolume -0.020 (t -5.0, better 3/25), mean hypervolume over the campaign -0.026 (t -4.3, better 4/25), NLPD -0.230 (t -11.8, better 25/25), coverage of the 90% interval +0.009 (t +1.2, better 13/25), mutual information -20.800 (t -6.7, better 2/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.012 (t -3.5, better 3/25), mean hypervolume over the campaign -0.020 (t -3.8, better 5/25), NLPD -0.138 (t -8.8, better 24/25), coverage of the 90% interval +0.001 (t +0.1, better 15/25), mutual information -15.236 (t -5.5, better 2/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume +0.002 (t +0.5, better 13/25), mean hypervolume over the campaign +0.012 (t +2.1, better 15/25), NLPD +0.007 (t +0.3, better 14/25), coverage of the 90% interval -0.003 (t -0.3, better 13/25), mutual information +4.326 (t +1.6, better 15/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.034 (t +5.7, better 22/25), mean hypervolume over the campaign +0.055 (t +5.8, better 24/25), NLPD +0.077 (t +3.1, better 3/25), coverage of the 90% interval +0.002 (t +0.2, better 14/25), mutual information +30.258 (t +10.4, better 25/25)
  LLM agent minus initial-exploration schedule: final hypervolume -0.016 (t -2.3, better 1/25), mean hypervolume over the campaign -0.020 (t -3.0, better 3/25), NLPD -0.336 (t -14.4, better 25/25), coverage of the 90% interval -0.004 (t -0.5, better 9/25), mutual information -22.188 (t -6.0, better 2/25)

=== refractory alloy problem, budget cut, no stock limit: agent n=25, balance (fraction of exploration) 0.46 (range 0.38-0.52), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval      mutual information
strategy                                            
LLM agent        0.926  0.769  0.142  0.861  61.770
exploration-first schedule       0.913  0.657  0.125  0.858  57.033
random allocation at 12% exploration  0.945  0.810  0.324  0.872  73.311
random allocation at 25% exploration  0.930  0.784  0.254  0.864  68.285
random allocation at 50% exploration  0.914  0.765  0.159  0.859  59.472
random allocation at 75% exploration  0.885  0.717  0.065  0.859  45.193
rule-based strategy        0.954  0.817  0.434  0.868  79.348
exploitation only             0.956  0.820  0.472  0.879  76.627
  LLM agent minus exploitation only: final hypervolume -0.030 (t -7.8, better 1/25), mean hypervolume over the campaign -0.051 (t -6.7, better 1/25), NLPD -0.330 (t -9.6, better 24/25), coverage of the 90% interval -0.018 (t -1.6, better 8/25), mutual information -14.857 (t -7.2, better 1/25)
  LLM agent minus rule-based strategy: final hypervolume -0.028 (t -6.8, better 1/25), mean hypervolume over the campaign -0.047 (t -6.1, better 2/25), NLPD -0.292 (t -9.4, better 23/25), coverage of the 90% interval -0.007 (t -0.6, better 15/25), mutual information -17.578 (t -6.7, better 2/25)
  LLM agent minus exploration-first schedule: final hypervolume +0.013 (t +2.3, better 20/25), mean hypervolume over the campaign +0.112 (t +10.9, better 24/25), NLPD +0.017 (t +0.6, better 10/25), coverage of the 90% interval +0.003 (t +0.2, better 14/25), mutual information +4.737 (t +3.7, better 19/25)
  LLM agent minus random allocation at 12% exploration: final hypervolume -0.020 (t -5.7, better 4/25), mean hypervolume over the campaign -0.040 (t -5.5, better 2/25), NLPD -0.182 (t -7.1, better 24/25), coverage of the 90% interval -0.011 (t -1.1, better 11/25), mutual information -11.541 (t -6.2, better 3/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.004 (t -0.8, better 12/25), mean hypervolume over the campaign -0.015 (t -2.2, better 6/25), NLPD -0.111 (t -4.1, better 21/25), coverage of the 90% interval -0.003 (t -0.3, better 11/25), mutual information -6.515 (t -2.9, better 8/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume +0.012 (t +1.9, better 14/25), mean hypervolume over the campaign +0.004 (t +0.5, better 13/25), NLPD -0.017 (t -0.5, better 13/25), coverage of the 90% interval +0.002 (t +0.2, better 14/25), mutual information +2.299 (t +1.3, better 13/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.041 (t +6.2, better 22/25), mean hypervolume over the campaign +0.052 (t +5.0, better 22/25), NLPD +0.077 (t +2.7, better 3/25), coverage of the 90% interval +0.002 (t +0.2, better 12/25), mutual information +16.578 (t +9.7, better 24/25)

=== refractory alloy problem, budget and time cut, no stock limit: agent n=25, balance (fraction of exploration) 0.45 (range 0.38-0.54), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval      mutual information
strategy                                            
LLM agent        0.908  0.750  0.149  0.866  57.605
exploration-first schedule       0.886  0.594  0.138  0.841  45.057
random allocation at 12% exploration  0.944  0.800  0.389  0.852  71.347
random allocation at 25% exploration  0.938  0.786  0.249  0.854  66.925
random allocation at 50% exploration  0.911  0.752  0.164  0.858  56.811
random allocation at 75% exploration  0.873  0.689  0.099  0.843  43.045
rule-based strategy        0.949  0.800  0.396  0.869  71.961
exploitation only             0.954  0.808  0.483  0.873  72.746
  LLM agent minus exploitation only: final hypervolume -0.046 (t -11.0, better 0/25), mean hypervolume over the campaign -0.058 (t -7.6, better 3/25), NLPD -0.333 (t -8.5, better 24/25), coverage of the 90% interval -0.006 (t -0.5, better 12/25), mutual information -15.141 (t -5.7, better 3/25)
  LLM agent minus rule-based strategy: final hypervolume -0.040 (t -8.0, better 2/25), mean hypervolume over the campaign -0.051 (t -6.5, better 3/25), NLPD -0.247 (t -7.3, better 24/25), coverage of the 90% interval -0.003 (t -0.2, better 12/25), mutual information -14.357 (t -6.0, better 1/25)
  LLM agent minus exploration-first schedule: final hypervolume +0.022 (t +3.6, better 18/25), mean hypervolume over the campaign +0.155 (t +18.5, better 25/25), NLPD +0.012 (t +0.4, better 14/25), coverage of the 90% interval +0.025 (t +2.2, better 21/25), mutual information +12.547 (t +7.7, better 24/25)
  LLM agent minus random allocation at 12% exploration: final hypervolume -0.036 (t -7.1, better 2/25), mean hypervolume over the campaign -0.051 (t -5.5, better 4/25), NLPD -0.239 (t -6.6, better 24/25), coverage of the 90% interval +0.015 (t +1.4, better 14/25), mutual information -13.742 (t -5.7, better 4/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.030 (t -5.8, better 3/25), mean hypervolume over the campaign -0.037 (t -4.7, better 5/25), NLPD -0.100 (t -3.3, better 22/25), coverage of the 90% interval +0.012 (t +1.1, better 15/25), mutual information -9.320 (t -4.5, better 6/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume -0.003 (t -0.5, better 12/25), mean hypervolume over the campaign -0.002 (t -0.3, better 11/25), NLPD -0.015 (t -0.5, better 17/25), coverage of the 90% interval +0.008 (t +0.7, better 16/25), mutual information +0.794 (t +0.5, better 14/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.035 (t +9.8, better 23/25), mean hypervolume over the campaign +0.060 (t +7.7, better 23/25), NLPD +0.051 (t +1.8, better 8/25), coverage of the 90% interval +0.024 (t +2.1, better 18/25), mutual information +14.559 (t +8.4, better 24/25)

=== synthetic problem, no constraint, no stock limit: agent n=25, balance (fraction of exploration) 0.49 (range 0.41-0.60), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign    NLPD  coverage of the 90% interval       mutual information
strategy                                              
LLM agent        0.557  0.467   0.537  0.903  117.744
exploration-first schedule       0.553  0.471   0.533  0.895  117.123
random allocation at 12% exploration  0.582  0.473   0.496  0.899  155.082
random allocation at 25% exploration  0.545  0.474   0.885  0.882  144.169
random allocation at 50% exploration  0.516  0.469   0.433  0.900  112.757
random allocation at 75% exploration  0.533  0.465   0.238  0.918   90.450
rule-based strategy        0.626  0.479   0.497  0.892  167.179
initial-exploration schedule            0.681  0.518   1.414  0.889  171.665
exploitation only             0.516  0.429  20.923  0.743  150.093
  LLM agent minus exploitation only: final hypervolume +0.041 (t +1.3, better 17/25), mean hypervolume over the campaign +0.038 (t +2.6, better 18/25), NLPD -20.386 (t -3.1, better 19/25), coverage of the 90% interval +0.160 (t +5.2, better 20/25), mutual information -32.349 (t -4.8, better 4/25)
  LLM agent minus rule-based strategy: final hypervolume -0.070 (t -2.5, better 9/25), mean hypervolume over the campaign -0.012 (t -0.8, better 10/25), NLPD +0.040 (t +0.3, better 13/25), coverage of the 90% interval +0.012 (t +1.0, better 13/25), mutual information -49.435 (t -9.7, better 1/25)
  LLM agent minus exploration-first schedule: final hypervolume +0.004 (t +0.1, better 13/25), mean hypervolume over the campaign -0.004 (t -0.3, better 15/25), NLPD +0.004 (t +0.0, better 12/25), coverage of the 90% interval +0.008 (t +0.7, better 12/25), mutual information +0.621 (t +0.1, better 13/25)
  LLM agent minus random allocation at 12% exploration: final hypervolume -0.025 (t -0.9, better 9/25), mean hypervolume over the campaign -0.006 (t -0.4, better 12/25), NLPD +0.040 (t +0.3, better 13/25), coverage of the 90% interval +0.005 (t +0.3, better 12/25), mutual information -37.338 (t -7.8, better 1/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume +0.012 (t +0.4, better 15/25), mean hypervolume over the campaign -0.007 (t -0.4, better 11/25), NLPD -0.348 (t -1.7, better 18/25), coverage of the 90% interval +0.021 (t +2.4, better 18/25), mutual information -26.425 (t -5.4, better 4/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume +0.040 (t +1.8, better 16/25), mean hypervolume over the campaign -0.002 (t -0.1, better 15/25), NLPD +0.104 (t +0.7, better 11/25), coverage of the 90% interval +0.003 (t +0.4, better 11/25), mutual information +4.987 (t +1.1, better 15/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.024 (t +1.2, better 15/25), mean hypervolume over the campaign +0.002 (t +0.1, better 14/25), NLPD +0.299 (t +1.8, better 11/25), coverage of the 90% interval -0.015 (t -1.2, better 11/25), mutual information +27.294 (t +9.1, better 23/25)
  LLM agent minus initial-exploration schedule: final hypervolume -0.124 (t -3.3, better 5/25), mean hypervolume over the campaign -0.051 (t -2.4, better 9/25), NLPD -0.877 (t -1.2, better 17/25), coverage of the 90% interval +0.015 (t +0.8, better 14/25), mutual information -53.920 (t -9.3, better 0/25)

=== Fe-Co-Ni problem, no constraint, stock 1.0: agent n=25, balance (fraction of exploration) 0.50 (range 0.43-0.55), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval       mutual information
strategy                                             
LLM agent        0.833  0.747  0.735  0.768  163.684
exploration-first schedule       0.834  0.721  0.554  0.808  144.852
random allocation at 25% exploration  0.837  0.756  0.706  0.779  210.089
random allocation at 50% exploration  0.832  0.745  0.663  0.786  162.307
random allocation at 75% exploration  0.824  0.717  0.379  0.831   91.597
rule-based strategy        0.825  0.745  0.875  0.758  200.764
exploitation only             0.826  0.740  1.052  0.754  201.960
exploitation weighted by the cost of depleting stock   0.826  0.747  0.801  0.795  235.643
  LLM agent minus exploitation only: final hypervolume +0.008 (t +0.7, better 15/25), mean hypervolume over the campaign +0.007 (t +0.6, better 14/25), NLPD -0.317 (t -3.4, better 17/25), coverage of the 90% interval +0.014 (t +1.0, better 14/25), mutual information -38.276 (t -3.6, better 5/25)
  LLM agent minus rule-based strategy: final hypervolume +0.008 (t +0.7, better 12/25), mean hypervolume over the campaign +0.002 (t +0.1, better 11/25), NLPD -0.140 (t -1.7, better 14/25), coverage of the 90% interval +0.010 (t +0.8, better 14/25), mutual information -37.080 (t -4.1, better 6/25)
  LLM agent minus exploration-first schedule: final hypervolume -0.001 (t -0.1, better 12/25), mean hypervolume over the campaign +0.026 (t +2.9, better 20/25), NLPD +0.181 (t +2.8, better 7/25), coverage of the 90% interval -0.041 (t -3.8, better 6/25), mutual information +18.832 (t +3.6, better 18/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.003 (t -0.4, better 12/25), mean hypervolume over the campaign -0.009 (t -0.9, better 12/25), NLPD +0.028 (t +0.4, better 11/25), coverage of the 90% interval -0.011 (t -0.9, better 12/25), mutual information -46.405 (t -5.0, better 4/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume +0.001 (t +0.1, better 12/25), mean hypervolume over the campaign +0.002 (t +0.3, better 13/25), NLPD +0.072 (t +0.8, better 9/25), coverage of the 90% interval -0.018 (t -1.5, better 7/25), mutual information +1.377 (t +0.2, better 11/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.009 (t +0.8, better 14/25), mean hypervolume over the campaign +0.030 (t +3.2, better 19/25), NLPD +0.356 (t +7.0, better 1/25), coverage of the 90% interval -0.064 (t -9.3, better 1/25), mutual information +72.087 (t +10.4, better 25/25)
  LLM agent minus exploitation weighted by the cost of depleting stock: final hypervolume +0.008 (t +0.8, better 15/25), mean hypervolume over the campaign -0.000 (t -0.0, better 10/25), NLPD -0.066 (t -1.1, better 15/25), coverage of the 90% interval -0.027 (t -2.3, better 7/25), mutual information -71.959 (t -5.6, better 4/25)

=== refractory alloy problem, no constraint, stock 1.0: agent n=25, balance (fraction of exploration) 0.51 (range 0.45-0.57), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval      mutual information
strategy                                            
LLM agent        0.927  0.812  0.036  0.868  78.780
exploration-first schedule       0.929  0.730  0.017  0.874  79.068
random allocation at 25% exploration  0.945  0.820  0.199  0.860  85.066
random allocation at 50% exploration  0.934  0.800  0.060  0.870  77.174
random allocation at 75% exploration  0.908  0.772 -0.068  0.878  61.246
rule-based strategy        0.945  0.823  0.270  0.866  85.673
exploitation only             0.949  0.827  0.447  0.861  79.919
exploitation weighted by the cost of depleting stock   0.946  0.821  0.442  0.859  75.181
  LLM agent minus exploitation only: final hypervolume -0.021 (t -3.5, better 1/25), mean hypervolume over the campaign -0.015 (t -2.0, better 8/25), NLPD -0.411 (t -10.6, better 24/25), coverage of the 90% interval +0.007 (t +0.6, better 16/25), mutual information -1.139 (t -0.4, better 12/25)
  LLM agent minus rule-based strategy: final hypervolume -0.017 (t -3.2, better 4/25), mean hypervolume over the campaign -0.011 (t -1.4, better 9/25), NLPD -0.235 (t -10.8, better 24/25), coverage of the 90% interval +0.002 (t +0.3, better 13/25), mutual information -6.893 (t -2.6, better 6/25)
  LLM agent minus exploration-first schedule: final hypervolume -0.002 (t -0.5, better 10/25), mean hypervolume over the campaign +0.082 (t +11.9, better 25/25), NLPD +0.019 (t +0.9, better 9/25), coverage of the 90% interval -0.006 (t -0.6, better 11/25), mutual information -0.288 (t -0.1, better 11/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.018 (t -3.5, better 5/25), mean hypervolume over the campaign -0.007 (t -1.3, better 10/25), NLPD -0.163 (t -5.0, better 22/25), coverage of the 90% interval +0.008 (t +0.7, better 13/25), mutual information -6.286 (t -2.6, better 8/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume -0.006 (t -1.4, better 9/25), mean hypervolume over the campaign +0.013 (t +2.1, better 18/25), NLPD -0.024 (t -0.9, better 13/25), coverage of the 90% interval -0.002 (t -0.2, better 10/25), mutual information +1.606 (t +0.8, better 13/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.020 (t +3.5, better 20/25), mean hypervolume over the campaign +0.040 (t +4.1, better 22/25), NLPD +0.104 (t +4.0, better 5/25), coverage of the 90% interval -0.010 (t -1.1, better 10/25), mutual information +17.534 (t +7.0, better 24/25)
  LLM agent minus exploitation weighted by the cost of depleting stock: final hypervolume -0.019 (t -3.6, better 3/25), mean hypervolume over the campaign -0.008 (t -0.9, better 10/25), NLPD -0.406 (t -12.6, better 25/25), coverage of the 90% interval +0.009 (t +1.0, better 13/25), mutual information +3.599 (t +1.5, better 19/25)

=== synthetic problem, no constraint, stock 1.0: agent n=25, balance (fraction of exploration) 0.57 (range 0.45-0.65), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval       mutual information
strategy                                             
LLM agent        0.520  0.461  0.322  0.912  135.159
exploration-first schedule       0.535  0.468  0.211  0.918  171.450
random allocation at 25% exploration  0.555  0.475  0.335  0.914  218.898
random allocation at 50% exploration  0.523  0.469  0.195  0.928  161.286
random allocation at 75% exploration  0.526  0.464  0.226  0.918  103.715
rule-based strategy        0.585  0.471  0.602  0.906  241.718
exploitation only             0.579  0.437  1.153  0.831  232.440
exploitation weighted by the cost of depleting stock   0.581  0.441  0.899  0.870  205.275
  LLM agent minus exploitation only: final hypervolume -0.059 (t -2.6, better 9/25), mean hypervolume over the campaign +0.024 (t +1.7, better 14/25), NLPD -0.830 (t -4.5, better 20/25), coverage of the 90% interval +0.080 (t +4.4, better 19/25), mutual information -97.281 (t -12.4, better 0/25)
  LLM agent minus rule-based strategy: final hypervolume -0.065 (t -2.1, better 10/25), mean hypervolume over the campaign -0.010 (t -0.6, better 12/25), NLPD -0.279 (t -1.1, better 14/25), coverage of the 90% interval +0.006 (t +0.5, better 14/25), mutual information -106.559 (t -12.1, better 0/25)
  LLM agent minus exploration-first schedule: final hypervolume -0.015 (t -0.7, better 13/25), mean hypervolume over the campaign -0.007 (t -0.4, better 11/25), NLPD +0.111 (t +0.8, better 12/25), coverage of the 90% interval -0.007 (t -0.6, better 12/25), mutual information -36.292 (t -8.5, better 1/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.035 (t -1.5, better 11/25), mean hypervolume over the campaign -0.014 (t -0.9, better 11/25), NLPD -0.013 (t -0.1, better 15/25), coverage of the 90% interval -0.002 (t -0.2, better 12/25), mutual information -83.739 (t -10.5, better 0/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume -0.003 (t -0.1, better 13/25), mean hypervolume over the campaign -0.008 (t -0.5, better 13/25), NLPD +0.127 (t +0.9, better 9/25), coverage of the 90% interval -0.016 (t -1.4, better 8/25), mutual information -26.128 (t -3.2, better 7/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume -0.007 (t -0.3, better 13/25), mean hypervolume over the campaign -0.003 (t -0.2, better 12/25), NLPD +0.096 (t +0.5, better 10/25), coverage of the 90% interval -0.006 (t -0.5, better 12/25), mutual information +31.443 (t +8.6, better 24/25)
  LLM agent minus exploitation weighted by the cost of depleting stock: final hypervolume -0.061 (t -3.1, better 8/25), mean hypervolume over the campaign +0.020 (t +1.4, better 15/25), NLPD -0.577 (t -3.5, better 20/25), coverage of the 90% interval +0.042 (t +3.4, better 18/25), mutual information -70.116 (t -11.0, better 0/25)

=== Fe-Co-Ni problem, no constraint, stock 1.25: agent n=25, balance (fraction of exploration) 0.47 (range 0.42-0.51), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval       mutual information
strategy                                             
LLM agent        0.845  0.750  0.572  0.795   90.980
exploration-first schedule       0.848  0.729  0.519  0.819   97.740
random allocation at 25% exploration  0.848  0.765  0.663  0.788  135.967
random allocation at 50% exploration  0.839  0.750  0.505  0.802   97.946
random allocation at 75% exploration  0.825  0.720  0.354  0.838   68.625
rule-based strategy        0.839  0.759  0.986  0.761  157.474
exploitation only             0.845  0.759  1.004  0.758  189.870
exploitation weighted by the cost of depleting stock   0.849  0.757  0.913  0.781  134.048
  LLM agent minus exploitation only: final hypervolume +0.000 (t +0.0, better 12/25), mean hypervolume over the campaign -0.008 (t -0.8, better 8/25), NLPD -0.432 (t -5.2, better 22/25), coverage of the 90% interval +0.036 (t +2.8, better 17/25), mutual information -98.890 (t -14.3, better 0/25)
  LLM agent minus rule-based strategy: final hypervolume +0.007 (t +0.7, better 13/25), mean hypervolume over the campaign -0.008 (t -0.8, better 9/25), NLPD -0.414 (t -3.2, better 19/25), coverage of the 90% interval +0.034 (t +2.3, better 17/25), mutual information -66.493 (t -11.2, better 1/25)
  LLM agent minus exploration-first schedule: final hypervolume -0.002 (t -0.3, better 12/25), mean hypervolume over the campaign +0.022 (t +2.3, better 18/25), NLPD +0.053 (t +0.8, better 11/25), coverage of the 90% interval -0.024 (t -2.0, better 7/25), mutual information -6.760 (t -2.2, better 10/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.003 (t -0.4, better 11/25), mean hypervolume over the campaign -0.015 (t -1.7, better 8/25), NLPD -0.091 (t -1.9, better 18/25), coverage of the 90% interval +0.007 (t +0.6, better 15/25), mutual information -44.987 (t -6.4, better 3/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume +0.007 (t +0.9, better 17/25), mean hypervolume over the campaign +0.000 (t +0.1, better 11/25), NLPD +0.067 (t +1.3, better 13/25), coverage of the 90% interval -0.007 (t -0.7, better 13/25), mutual information -6.966 (t -1.6, better 8/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.021 (t +2.4, better 17/25), mean hypervolume over the campaign +0.031 (t +3.3, better 19/25), NLPD +0.218 (t +4.0, better 7/25), coverage of the 90% interval -0.043 (t -3.4, better 5/25), mutual information +22.356 (t +10.6, better 25/25)
  LLM agent minus exploitation weighted by the cost of depleting stock: final hypervolume -0.003 (t -0.4, better 10/25), mean hypervolume over the campaign -0.007 (t -0.7, better 11/25), NLPD -0.341 (t -5.8, better 22/25), coverage of the 90% interval +0.014 (t +1.8, better 18/25), mutual information -43.067 (t -5.2, better 2/25)

=== refractory alloy problem, no constraint, stock 1.25: agent n=25, balance (fraction of exploration) 0.49 (range 0.44-0.54), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval       mutual information
strategy                                             
LLM agent        0.947  0.835 -0.023  0.885   90.321
exploration-first schedule       0.951  0.763 -0.007  0.885   99.752
random allocation at 25% exploration  0.956  0.845  0.146  0.871  103.438
random allocation at 50% exploration  0.947  0.825 -0.021  0.883   88.643
random allocation at 75% exploration  0.915  0.781 -0.091  0.883   62.560
rule-based strategy        0.957  0.847  0.284  0.870  103.269
exploitation only             0.958  0.853  0.413  0.869   94.300
exploitation weighted by the cost of depleting stock   0.960  0.849  0.386  0.879   91.198
  LLM agent minus exploitation only: final hypervolume -0.011 (t -1.6, better 3/25), mean hypervolume over the campaign -0.018 (t -2.4, better 4/25), NLPD -0.437 (t -20.7, better 25/25), coverage of the 90% interval +0.016 (t +1.5, better 13/25), mutual information -3.980 (t -1.3, better 8/25)
  LLM agent minus rule-based strategy: final hypervolume -0.010 (t -1.5, better 5/25), mean hypervolume over the campaign -0.012 (t -1.6, better 6/25), NLPD -0.307 (t -19.1, better 25/25), coverage of the 90% interval +0.014 (t +2.0, better 17/25), mutual information -12.948 (t -4.2, better 3/25)
  LLM agent minus exploration-first schedule: final hypervolume -0.005 (t -1.1, better 9/25), mean hypervolume over the campaign +0.071 (t +11.3, better 25/25), NLPD -0.017 (t -1.1, better 15/25), coverage of the 90% interval +0.000 (t +0.0, better 11/25), mutual information -9.431 (t -4.0, better 5/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.009 (t -2.5, better 8/25), mean hypervolume over the campaign -0.011 (t -2.2, better 12/25), NLPD -0.169 (t -12.6, better 25/25), coverage of the 90% interval +0.014 (t +2.0, better 13/25), mutual information -13.117 (t -4.6, better 4/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume +0.000 (t +0.0, better 13/25), mean hypervolume over the campaign +0.010 (t +1.6, better 15/25), NLPD -0.002 (t -0.1, better 13/25), coverage of the 90% interval +0.002 (t +0.3, better 13/25), mutual information +1.678 (t +0.7, better 14/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.031 (t +5.6, better 22/25), mean hypervolume over the campaign +0.053 (t +5.2, better 22/25), NLPD +0.068 (t +3.4, better 5/25), coverage of the 90% interval +0.002 (t +0.2, better 12/25), mutual information +27.761 (t +10.5, better 24/25)
  LLM agent minus exploitation weighted by the cost of depleting stock: final hypervolume -0.013 (t -2.2, better 3/25), mean hypervolume over the campaign -0.015 (t -1.8, better 5/25), NLPD -0.409 (t -17.7, better 25/25), coverage of the 90% interval +0.006 (t +0.7, better 15/25), mutual information -0.877 (t -0.3, better 13/25)

=== synthetic problem, no constraint, stock 1.25: agent n=25, balance (fraction of exploration) 0.50 (range 0.45-0.65), fallbacks 0
                     final hypervolume  mean hypervolume over the campaign   NLPD  coverage of the 90% interval       mutual information
strategy                                             
LLM agent        0.549  0.454  0.433  0.907  117.562
exploration-first schedule       0.577  0.472  0.314  0.911  131.870
random allocation at 25% exploration  0.567  0.477  0.516  0.911  174.483
random allocation at 50% exploration  0.520  0.469  0.330  0.905  119.803
random allocation at 75% exploration  0.533  0.465  0.239  0.918   90.638
rule-based strategy        0.623  0.479  0.555  0.899  201.907
exploitation only             0.560  0.435  1.361  0.839  202.216
exploitation weighted by the cost of depleting stock   0.594  0.448  1.661  0.837  177.748
  LLM agent minus exploitation only: final hypervolume -0.011 (t -0.3, better 11/25), mean hypervolume over the campaign +0.019 (t +1.2, better 14/25), NLPD -0.928 (t -3.5, better 19/25), coverage of the 90% interval +0.068 (t +3.4, better 19/25), mutual information -84.655 (t -12.6, better 0/25)
  LLM agent minus rule-based strategy: final hypervolume -0.074 (t -2.0, better 7/25), mean hypervolume over the campaign -0.024 (t -1.4, better 9/25), NLPD -0.122 (t -0.6, better 14/25), coverage of the 90% interval +0.007 (t +0.4, better 13/25), mutual information -84.346 (t -10.7, better 0/25)
  LLM agent minus exploration-first schedule: final hypervolume -0.028 (t -0.9, better 9/25), mean hypervolume over the campaign -0.018 (t -1.0, better 11/25), NLPD +0.118 (t +0.7, better 14/25), coverage of the 90% interval -0.005 (t -0.4, better 12/25), mutual information -14.309 (t -3.2, better 8/25)
  LLM agent minus random allocation at 25% exploration: final hypervolume -0.018 (t -0.6, better 11/25), mean hypervolume over the campaign -0.023 (t -1.3, better 10/25), NLPD -0.083 (t -0.4, better 11/25), coverage of the 90% interval -0.004 (t -0.4, better 11/25), mutual information -56.922 (t -8.3, better 1/25)
  LLM agent minus random allocation at 50% exploration: final hypervolume +0.029 (t +1.2, better 15/25), mean hypervolume over the campaign -0.015 (t -1.0, better 13/25), NLPD +0.103 (t +0.6, better 9/25), coverage of the 90% interval +0.001 (t +0.1, better 12/25), mutual information -2.241 (t -0.5, better 11/25)
  LLM agent minus random allocation at 75% exploration: final hypervolume +0.016 (t +0.6, better 15/25), mean hypervolume over the campaign -0.011 (t -0.7, better 11/25), NLPD +0.194 (t +1.3, better 9/25), coverage of the 90% interval -0.011 (t -0.9, better 11/25), mutual information +26.924 (t +8.2, better 23/25)
  LLM agent minus exploitation weighted by the cost of depleting stock: final hypervolume -0.045 (t -1.3, better 11/25), mean hypervolume over the campaign +0.007 (t +0.4, better 12/25), NLPD -1.228 (t -2.8, better 20/25), coverage of the 90% interval +0.070 (t +3.2, better 18/25), mutual information -60.187 (t -10.2, better 1/25)
