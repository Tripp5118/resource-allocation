Numbers sheet `initial`. Put `% num: initial` on the line above any sentence that uses a number from this sheet. Values are means over 25 seeds, paired by seed. 't' is the paired mean difference divided by its standard error.

Initial-exploration schedule vs the existing strategies, paired by seed.

=== Fe-Co-Ni problem, no constraint
                     final hypervolume  mean hypervolume over the campaign   NLPD
strategy                             
exploration-first schedule       0.849  0.726  0.525
random allocation at 12% exploration  0.857  0.770  0.671
random allocation at 25% exploration  0.858  0.769  0.620
random allocation at 50% exploration  0.849  0.755  0.448
rule-based strategy        0.857  0.762  0.767
initial-exploration schedule            0.856  0.750  0.727
exploitation only             0.859  0.762  0.842
  initial-exploration schedule minus exploitation only: final hypervolume -0.003 (t -0.5, wins 11/25), mean hypervolume over the campaign -0.012 (t -1.3, wins 9/25), NLPD -0.114 (t -2.3, wins 16/25)
  initial-exploration schedule minus exploration-first schedule: final hypervolume +0.007 (t +1.1, wins 16/25), mean hypervolume over the campaign +0.024 (t +2.4, wins 19/25), NLPD +0.202 (t +4.3, wins 5/25)
  initial-exploration schedule minus random allocation at 12% exploration: final hypervolume -0.001 (t -0.2, wins 10/25), mean hypervolume over the campaign -0.021 (t -2.5, wins 8/25), NLPD +0.056 (t +1.0, wins 10/25)
  initial-exploration schedule minus random allocation at 25% exploration: final hypervolume -0.002 (t -0.4, wins 14/25), mean hypervolume over the campaign -0.019 (t -2.5, wins 9/25), NLPD +0.108 (t +2.0, wins 8/25)
  initial-exploration schedule minus random allocation at 50% exploration: final hypervolume +0.007 (t +0.9, wins 16/25), mean hypervolume over the campaign -0.006 (t -0.7, wins 11/25), NLPD +0.279 (t +4.3, wins 7/25)
  initial-exploration schedule minus rule-based strategy: final hypervolume -0.000 (t -0.1, wins 14/25), mean hypervolume over the campaign -0.013 (t -1.2, wins 13/25), NLPD -0.040 (t -0.5, wins 14/25)

=== refractory alloy problem, no constraint
                     final hypervolume  mean hypervolume over the campaign   NLPD
strategy                             
exploration-first schedule       0.957  0.764 -0.021
random allocation at 12% exploration  0.969  0.863  0.218
random allocation at 25% exploration  0.962  0.857  0.126
random allocation at 50% exploration  0.948  0.825 -0.020
rule-based strategy        0.970  0.866  0.261
initial-exploration schedule            0.966  0.857  0.323
exploitation only             0.972  0.873  0.411
  initial-exploration schedule minus exploitation only: final hypervolume -0.006 (t -0.9, wins 15/25), mean hypervolume over the campaign -0.016 (t -2.0, wins 5/25), NLPD -0.088 (t -2.7, wins 18/25)
  initial-exploration schedule minus exploration-first schedule: final hypervolume +0.009 (t +1.2, wins 21/25), mean hypervolume over the campaign +0.093 (t +12.3, wins 24/25), NLPD +0.344 (t +13.7, wins 0/25)
  initial-exploration schedule minus random allocation at 12% exploration: final hypervolume -0.003 (t -0.5, wins 15/25), mean hypervolume over the campaign -0.006 (t -0.8, wins 11/25), NLPD +0.106 (t +4.1, wins 5/25)
  initial-exploration schedule minus random allocation at 25% exploration: final hypervolume +0.004 (t +0.5, wins 21/25), mean hypervolume over the campaign +0.001 (t +0.1, wins 14/25), NLPD +0.198 (t +7.6, wins 3/25)
  initial-exploration schedule minus random allocation at 50% exploration: final hypervolume +0.018 (t +2.5, wins 23/25), mean hypervolume over the campaign +0.032 (t +4.1, wins 22/25), NLPD +0.343 (t +12.6, wins 0/25)
  initial-exploration schedule minus rule-based strategy: final hypervolume -0.004 (t -0.6, wins 13/25), mean hypervolume over the campaign -0.009 (t -1.2, wins 8/25), NLPD +0.062 (t +3.4, wins 6/25)

=== synthetic problem, no constraint
                     final hypervolume  mean hypervolume over the campaign    NLPD
strategy                              
exploration-first schedule       0.553  0.471   0.533
random allocation at 12% exploration  0.582  0.473   0.496
random allocation at 25% exploration  0.545  0.474   0.885
random allocation at 50% exploration  0.516  0.469   0.433
rule-based strategy        0.626  0.479   0.497
initial-exploration schedule            0.681  0.518   1.414
exploitation only             0.516  0.429  20.923
  initial-exploration schedule minus exploitation only: final hypervolume +0.165 (t +3.2, wins 17/25), mean hypervolume over the campaign +0.090 (t +3.7, wins 18/25), NLPD -19.508 (t -3.0, wins 20/25)
  initial-exploration schedule minus exploration-first schedule: final hypervolume +0.128 (t +3.5, wins 17/25), mean hypervolume over the campaign +0.047 (t +2.4, wins 17/25), NLPD +0.881 (t +1.2, wins 8/25)
  initial-exploration schedule minus random allocation at 12% exploration: final hypervolume +0.099 (t +2.4, wins 15/25), mean hypervolume over the campaign +0.045 (t +1.8, wins 15/25), NLPD +0.918 (t +1.3, wins 7/25)
  initial-exploration schedule minus random allocation at 25% exploration: final hypervolume +0.136 (t +3.5, wins 17/25), mean hypervolume over the campaign +0.044 (t +1.7, wins 14/25), NLPD +0.529 (t +0.7, wins 13/25)
  initial-exploration schedule minus random allocation at 50% exploration: final hypervolume +0.165 (t +4.7, wins 22/25), mean hypervolume over the campaign +0.050 (t +2.2, wins 17/25), NLPD +0.981 (t +1.4, wins 5/25)
  initial-exploration schedule minus rule-based strategy: final hypervolume +0.055 (t +1.2, wins 16/25), mean hypervolume over the campaign +0.039 (t +1.5, wins 15/25), NLPD +0.918 (t +1.3, wins 9/25)
