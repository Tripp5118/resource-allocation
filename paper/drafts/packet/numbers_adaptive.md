Numbers sheet `adaptive`. Put `% num: adaptive` on the line above any sentence that uses a number from this sheet. Values are means over 25 seeds, paired by seed. 't' is the paired mean difference divided by its standard error.

Each strategy that chooses the balance during the campaign against the fixed balances, paired by seed.

=== Fe-Co-Ni problem, no constraint, no stock limit
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.486  0.855  0.517  0.753
exploration-first schedule         NaN  0.849  0.525  0.726
GP-Hedge          0.059  0.851  0.790  0.758
random allocation at 12% exploration  0.111  0.857  0.671  0.770
random allocation at 25% exploration  0.242  0.858  0.620  0.769
random allocation at 50% exploration  0.481  0.849  0.448  0.755
rule-based strategy        0.096  0.857  0.767  0.762
exploitation only             0.000  0.859  0.842  0.762
  rule-based strategy (balance (fraction of exploration) 0.10) minus exploitation only: final hypervolume -0.002 (t -0.5), NLPD -0.075 (t -0.9), mean hypervolume over the campaign +0.000 (t +0.1), n 25
  rule-based strategy (balance (fraction of exploration) 0.10) minus random allocation at 12% exploration: final hypervolume -0.001 (t -0.1), NLPD +0.096 (t +1.2), mean hypervolume over the campaign -0.008 (t -1.2), n 25
  rule-based strategy (balance (fraction of exploration) 0.10) minus random allocation at 25% exploration: final hypervolume -0.002 (t -0.3), NLPD +0.147 (t +1.8), mean hypervolume over the campaign -0.006 (t -0.8), n 25
  rule-based strategy (balance (fraction of exploration) 0.10) minus random allocation at 50% exploration: final hypervolume +0.007 (t +1.3), NLPD +0.319 (t +4.2), mean hypervolume over the campaign +0.007 (t +0.9), n 25
  rule-based strategy (balance (fraction of exploration) 0.10) minus exploration-first schedule: final hypervolume +0.007 (t +1.3), NLPD +0.242 (t +3.0), mean hypervolume over the campaign +0.036 (t +3.9), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus exploitation only: final hypervolume -0.008 (t -1.1), NLPD -0.051 (t -0.3), mean hypervolume over the campaign -0.004 (t -0.5), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus random allocation at 12% exploration: final hypervolume -0.006 (t -1.1), NLPD +0.119 (t +0.8), mean hypervolume over the campaign -0.012 (t -2.1), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus random allocation at 25% exploration: final hypervolume -0.007 (t -1.0), NLPD +0.171 (t +1.2), mean hypervolume over the campaign -0.011 (t -1.4), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus random allocation at 50% exploration: final hypervolume +0.002 (t +0.2), NLPD +0.342 (t +2.6), mean hypervolume over the campaign +0.002 (t +0.3), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus exploration-first schedule: final hypervolume +0.002 (t +0.3), NLPD +0.265 (t +1.8), mean hypervolume over the campaign +0.032 (t +3.6), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus exploitation only: final hypervolume -0.004 (t -0.6), NLPD -0.325 (t -5.9), mean hypervolume over the campaign -0.009 (t -0.8), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 12% exploration: final hypervolume -0.002 (t -0.4), NLPD -0.155 (t -2.6), mean hypervolume over the campaign -0.018 (t -2.0), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 25% exploration: final hypervolume -0.003 (t -0.7), NLPD -0.103 (t -1.9), mean hypervolume over the campaign -0.016 (t -1.9), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 50% exploration: final hypervolume +0.006 (t +0.8), NLPD +0.069 (t +1.5), mean hypervolume over the campaign -0.003 (t -0.3), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus exploration-first schedule: final hypervolume +0.006 (t +1.0), NLPD -0.009 (t -0.2), mean hypervolume over the campaign +0.027 (t +3.6), n 25

=== Fe-Co-Ni problem, budget cut, no stock limit
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.488  0.798  0.738  0.675
exploration-first schedule         NaN  0.806  0.665  0.676
GP-Hedge          0.110  0.817  0.903  0.701
random allocation at 12% exploration  0.123  0.832  0.847  0.713
random allocation at 25% exploration  0.248  0.819  0.772  0.710
random allocation at 50% exploration  0.502  0.804  0.665  0.673
rule-based strategy        0.065  0.822  0.791  0.694
exploitation only             0.000  0.801  1.033  0.691
  rule-based strategy (balance (fraction of exploration) 0.07) minus exploitation only: final hypervolume +0.021 (t +1.5), NLPD -0.241 (t -2.5), mean hypervolume over the campaign +0.003 (t +0.4), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 12% exploration: final hypervolume -0.010 (t -1.1), NLPD -0.056 (t -0.8), mean hypervolume over the campaign -0.019 (t -1.8), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 25% exploration: final hypervolume +0.004 (t +0.5), NLPD +0.019 (t +0.2), mean hypervolume over the campaign -0.015 (t -1.7), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 50% exploration: final hypervolume +0.018 (t +2.0), NLPD +0.126 (t +1.9), mean hypervolume over the campaign +0.021 (t +1.7), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus exploration-first schedule: final hypervolume +0.016 (t +1.5), NLPD +0.127 (t +2.2), mean hypervolume over the campaign +0.018 (t +1.5), n 25
  GP-Hedge (balance (fraction of exploration) 0.11) minus exploitation only: final hypervolume +0.016 (t +1.4), NLPD -0.130 (t -1.1), mean hypervolume over the campaign +0.010 (t +0.7), n 25
  GP-Hedge (balance (fraction of exploration) 0.11) minus random allocation at 12% exploration: final hypervolume -0.015 (t -2.2), NLPD +0.056 (t +0.6), mean hypervolume over the campaign -0.012 (t -1.2), n 25
  GP-Hedge (balance (fraction of exploration) 0.11) minus random allocation at 25% exploration: final hypervolume -0.001 (t -0.2), NLPD +0.131 (t +1.3), mean hypervolume over the campaign -0.009 (t -1.1), n 25
  GP-Hedge (balance (fraction of exploration) 0.11) minus random allocation at 50% exploration: final hypervolume +0.013 (t +1.1), NLPD +0.238 (t +2.9), mean hypervolume over the campaign +0.027 (t +2.7), n 25
  GP-Hedge (balance (fraction of exploration) 0.11) minus exploration-first schedule: final hypervolume +0.011 (t +1.3), NLPD +0.238 (t +3.5), mean hypervolume over the campaign +0.025 (t +2.2), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus exploitation only: final hypervolume -0.003 (t -0.2), NLPD -0.294 (t -2.6), mean hypervolume over the campaign -0.016 (t -1.3), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 12% exploration: final hypervolume -0.035 (t -3.2), NLPD -0.109 (t -1.1), mean hypervolume over the campaign -0.038 (t -4.6), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 25% exploration: final hypervolume -0.021 (t -1.8), NLPD -0.034 (t -0.3), mean hypervolume over the campaign -0.035 (t -3.5), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 50% exploration: final hypervolume -0.006 (t -0.5), NLPD +0.073 (t +1.0), mean hypervolume over the campaign +0.001 (t +0.1), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus exploration-first schedule: final hypervolume -0.008 (t -0.7), NLPD +0.074 (t +1.2), mean hypervolume over the campaign -0.001 (t -0.1), n 25

=== Fe-Co-Ni problem, budget and time cut, no stock limit
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.484  0.811  0.764  0.693
exploration-first schedule         NaN  0.788  0.591  0.644
GP-Hedge          0.118  0.822  0.827  0.700
random allocation at 12% exploration  0.122  0.812  0.774  0.700
random allocation at 25% exploration  0.239  0.818  0.770  0.692
random allocation at 50% exploration  0.476  0.801  0.595  0.670
rule-based strategy        0.070  0.830  0.927  0.702
exploitation only             0.000  0.820  0.998  0.695
  rule-based strategy (balance (fraction of exploration) 0.07) minus exploitation only: final hypervolume +0.010 (t +1.3), NLPD -0.071 (t -0.9), mean hypervolume over the campaign +0.007 (t +1.4), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 12% exploration: final hypervolume +0.018 (t +1.6), NLPD +0.153 (t +2.5), mean hypervolume over the campaign +0.002 (t +0.3), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 25% exploration: final hypervolume +0.012 (t +1.3), NLPD +0.157 (t +1.8), mean hypervolume over the campaign +0.010 (t +1.0), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 50% exploration: final hypervolume +0.029 (t +3.8), NLPD +0.332 (t +3.4), mean hypervolume over the campaign +0.032 (t +2.7), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus exploration-first schedule: final hypervolume +0.042 (t +4.2), NLPD +0.336 (t +3.9), mean hypervolume over the campaign +0.058 (t +6.5), n 25
  GP-Hedge (balance (fraction of exploration) 0.12) minus exploitation only: final hypervolume +0.002 (t +0.3), NLPD -0.170 (t -1.6), mean hypervolume over the campaign +0.005 (t +0.4), n 25
  GP-Hedge (balance (fraction of exploration) 0.12) minus random allocation at 12% exploration: final hypervolume +0.010 (t +0.8), NLPD +0.053 (t +0.9), mean hypervolume over the campaign +0.001 (t +0.1), n 25
  GP-Hedge (balance (fraction of exploration) 0.12) minus random allocation at 25% exploration: final hypervolume +0.004 (t +0.3), NLPD +0.057 (t +0.7), mean hypervolume over the campaign +0.008 (t +0.6), n 25
  GP-Hedge (balance (fraction of exploration) 0.12) minus random allocation at 50% exploration: final hypervolume +0.021 (t +2.2), NLPD +0.232 (t +3.1), mean hypervolume over the campaign +0.030 (t +3.4), n 25
  GP-Hedge (balance (fraction of exploration) 0.12) minus exploration-first schedule: final hypervolume +0.034 (t +3.3), NLPD +0.236 (t +3.5), mean hypervolume over the campaign +0.056 (t +5.6), n 25
  LLM agent (balance (fraction of exploration) 0.48) minus exploitation only: final hypervolume -0.009 (t -0.8), NLPD -0.234 (t -2.5), mean hypervolume over the campaign -0.002 (t -0.1), n 25
  LLM agent (balance (fraction of exploration) 0.48) minus random allocation at 12% exploration: final hypervolume -0.001 (t -0.1), NLPD -0.010 (t -0.1), mean hypervolume over the campaign -0.006 (t -0.6), n 25
  LLM agent (balance (fraction of exploration) 0.48) minus random allocation at 25% exploration: final hypervolume -0.007 (t -0.5), NLPD -0.006 (t -0.1), mean hypervolume over the campaign +0.001 (t +0.1), n 25
  LLM agent (balance (fraction of exploration) 0.48) minus random allocation at 50% exploration: final hypervolume +0.010 (t +0.9), NLPD +0.168 (t +2.2), mean hypervolume over the campaign +0.023 (t +1.9), n 25
  LLM agent (balance (fraction of exploration) 0.48) minus exploration-first schedule: final hypervolume +0.023 (t +1.9), NLPD +0.172 (t +2.7), mean hypervolume over the campaign +0.049 (t +4.2), n 25

=== refractory alloy problem, no constraint, no stock limit
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.481  0.950 -0.013  0.837
exploration-first schedule         NaN  0.957 -0.021  0.764
GP-Hedge          0.042  0.972  0.328  0.856
random allocation at 12% exploration  0.122  0.969  0.218  0.863
random allocation at 25% exploration  0.242  0.962  0.126  0.857
random allocation at 50% exploration  0.500  0.948 -0.020  0.825
rule-based strategy        0.074  0.970  0.261  0.866
exploitation only             0.000  0.972  0.411  0.873
  rule-based strategy (balance (fraction of exploration) 0.07) minus exploitation only: final hypervolume -0.002 (t -0.7), NLPD -0.150 (t -5.7), mean hypervolume over the campaign -0.007 (t -2.5), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 12% exploration: final hypervolume +0.001 (t +0.3), NLPD +0.043 (t +2.2), mean hypervolume over the campaign +0.003 (t +0.7), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 25% exploration: final hypervolume +0.008 (t +2.2), NLPD +0.135 (t +7.5), mean hypervolume over the campaign +0.009 (t +1.2), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 50% exploration: final hypervolume +0.022 (t +5.4), NLPD +0.281 (t +15.5), mean hypervolume over the campaign +0.041 (t +4.8), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus exploration-first schedule: final hypervolume +0.013 (t +3.7), NLPD +0.282 (t +19.3), mean hypervolume over the campaign +0.102 (t +13.3), n 25
  GP-Hedge (balance (fraction of exploration) 0.04) minus exploitation only: final hypervolume +0.001 (t +0.2), NLPD -0.084 (t -2.4), mean hypervolume over the campaign -0.017 (t -2.4), n 25
  GP-Hedge (balance (fraction of exploration) 0.04) minus random allocation at 12% exploration: final hypervolume +0.003 (t +1.1), NLPD +0.110 (t +4.1), mean hypervolume over the campaign -0.007 (t -1.0), n 25
  GP-Hedge (balance (fraction of exploration) 0.04) minus random allocation at 25% exploration: final hypervolume +0.010 (t +3.3), NLPD +0.202 (t +9.1), mean hypervolume over the campaign -0.001 (t -0.2), n 25
  GP-Hedge (balance (fraction of exploration) 0.04) minus random allocation at 50% exploration: final hypervolume +0.024 (t +6.7), NLPD +0.347 (t +16.0), mean hypervolume over the campaign +0.031 (t +5.0), n 25
  GP-Hedge (balance (fraction of exploration) 0.04) minus exploration-first schedule: final hypervolume +0.015 (t +4.0), NLPD +0.348 (t +15.3), mean hypervolume over the campaign +0.092 (t +15.7), n 25
  LLM agent (balance (fraction of exploration) 0.48) minus exploitation only: final hypervolume -0.022 (t -6.8), NLPD -0.424 (t -14.6), mean hypervolume over the campaign -0.036 (t -5.3), n 25
  LLM agent (balance (fraction of exploration) 0.48) minus random allocation at 12% exploration: final hypervolume -0.020 (t -5.0), NLPD -0.230 (t -11.8), mean hypervolume over the campaign -0.026 (t -4.3), n 25
  LLM agent (balance (fraction of exploration) 0.48) minus random allocation at 25% exploration: final hypervolume -0.012 (t -3.5), NLPD -0.138 (t -8.8), mean hypervolume over the campaign -0.020 (t -3.8), n 25
  LLM agent (balance (fraction of exploration) 0.48) minus random allocation at 50% exploration: final hypervolume +0.002 (t +0.5), NLPD +0.007 (t +0.3), mean hypervolume over the campaign +0.012 (t +2.1), n 25
  LLM agent (balance (fraction of exploration) 0.48) minus exploration-first schedule: final hypervolume -0.007 (t -1.7), NLPD +0.008 (t +0.4), mean hypervolume over the campaign +0.073 (t +12.2), n 25

=== refractory alloy problem, budget cut, no stock limit
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.456  0.926  0.142  0.769
exploration-first schedule         NaN  0.913  0.125  0.657
GP-Hedge          0.079  0.952  0.453  0.800
random allocation at 12% exploration  0.120  0.945  0.324  0.810
random allocation at 25% exploration  0.270  0.930  0.254  0.784
random allocation at 50% exploration  0.498  0.914  0.159  0.765
rule-based strategy        0.050  0.954  0.434  0.817
exploitation only             0.000  0.956  0.472  0.820
  rule-based strategy (balance (fraction of exploration) 0.05) minus exploitation only: final hypervolume -0.002 (t -1.2), NLPD -0.038 (t -1.2), mean hypervolume over the campaign -0.003 (t -1.2), n 25
  rule-based strategy (balance (fraction of exploration) 0.05) minus random allocation at 12% exploration: final hypervolume +0.008 (t +2.5), NLPD +0.110 (t +4.5), mean hypervolume over the campaign +0.007 (t +1.3), n 25
  rule-based strategy (balance (fraction of exploration) 0.05) minus random allocation at 25% exploration: final hypervolume +0.024 (t +5.7), NLPD +0.181 (t +6.6), mean hypervolume over the campaign +0.033 (t +3.9), n 25
  rule-based strategy (balance (fraction of exploration) 0.05) minus random allocation at 50% exploration: final hypervolume +0.040 (t +6.7), NLPD +0.275 (t +8.1), mean hypervolume over the campaign +0.052 (t +4.7), n 25
  rule-based strategy (balance (fraction of exploration) 0.05) minus exploration-first schedule: final hypervolume +0.040 (t +9.2), NLPD +0.309 (t +12.1), mean hypervolume over the campaign +0.160 (t +14.7), n 25
  GP-Hedge (balance (fraction of exploration) 0.08) minus exploitation only: final hypervolume -0.003 (t -1.1), NLPD -0.018 (t -0.4), mean hypervolume over the campaign -0.020 (t -2.6), n 25
  GP-Hedge (balance (fraction of exploration) 0.08) minus random allocation at 12% exploration: final hypervolume +0.007 (t +2.3), NLPD +0.130 (t +3.5), mean hypervolume over the campaign -0.009 (t -1.3), n 25
  GP-Hedge (balance (fraction of exploration) 0.08) minus random allocation at 25% exploration: final hypervolume +0.022 (t +6.3), NLPD +0.200 (t +5.4), mean hypervolume over the campaign +0.016 (t +2.1), n 25
  GP-Hedge (balance (fraction of exploration) 0.08) minus random allocation at 50% exploration: final hypervolume +0.039 (t +6.3), NLPD +0.294 (t +6.0), mean hypervolume over the campaign +0.035 (t +3.8), n 25
  GP-Hedge (balance (fraction of exploration) 0.08) minus exploration-first schedule: final hypervolume +0.039 (t +9.5), NLPD +0.328 (t +7.1), mean hypervolume over the campaign +0.143 (t +18.5), n 25
  LLM agent (balance (fraction of exploration) 0.46) minus exploitation only: final hypervolume -0.030 (t -7.8), NLPD -0.330 (t -9.6), mean hypervolume over the campaign -0.051 (t -6.7), n 25
  LLM agent (balance (fraction of exploration) 0.46) minus random allocation at 12% exploration: final hypervolume -0.020 (t -5.7), NLPD -0.182 (t -7.1), mean hypervolume over the campaign -0.040 (t -5.5), n 25
  LLM agent (balance (fraction of exploration) 0.46) minus random allocation at 25% exploration: final hypervolume -0.004 (t -0.8), NLPD -0.111 (t -4.1), mean hypervolume over the campaign -0.015 (t -2.2), n 25
  LLM agent (balance (fraction of exploration) 0.46) minus random allocation at 50% exploration: final hypervolume +0.012 (t +1.9), NLPD -0.017 (t -0.5), mean hypervolume over the campaign +0.004 (t +0.5), n 25
  LLM agent (balance (fraction of exploration) 0.46) minus exploration-first schedule: final hypervolume +0.013 (t +2.3), NLPD +0.017 (t +0.6), mean hypervolume over the campaign +0.112 (t +10.9), n 25

=== refractory alloy problem, budget and time cut, no stock limit
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.452  0.908  0.149  0.750
exploration-first schedule         NaN  0.886  0.138  0.594
GP-Hedge          0.068  0.944  0.467  0.786
random allocation at 12% exploration  0.133  0.944  0.389  0.800
random allocation at 25% exploration  0.258  0.938  0.249  0.786
random allocation at 50% exploration  0.476  0.911  0.164  0.752
rule-based strategy        0.073  0.949  0.396  0.800
exploitation only             0.000  0.954  0.483  0.808
  rule-based strategy (balance (fraction of exploration) 0.07) minus exploitation only: final hypervolume -0.005 (t -1.6), NLPD -0.087 (t -2.4), mean hypervolume over the campaign -0.007 (t -2.6), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 12% exploration: final hypervolume +0.005 (t +1.4), NLPD +0.007 (t +0.2), mean hypervolume over the campaign -0.000 (t -0.0), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 25% exploration: final hypervolume +0.010 (t +2.6), NLPD +0.147 (t +5.1), mean hypervolume over the campaign +0.014 (t +3.2), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus random allocation at 50% exploration: final hypervolume +0.038 (t +7.1), NLPD +0.232 (t +7.9), mean hypervolume over the campaign +0.048 (t +7.5), n 25
  rule-based strategy (balance (fraction of exploration) 0.07) minus exploration-first schedule: final hypervolume +0.063 (t +10.7), NLPD +0.258 (t +8.3), mean hypervolume over the campaign +0.206 (t +24.1), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus exploitation only: final hypervolume -0.010 (t -2.0), NLPD -0.016 (t -0.3), mean hypervolume over the campaign -0.021 (t -2.8), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 12% exploration: final hypervolume +0.000 (t +0.0), NLPD +0.078 (t +1.5), mean hypervolume over the campaign -0.014 (t -1.7), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 25% exploration: final hypervolume +0.006 (t +1.1), NLPD +0.218 (t +4.6), mean hypervolume over the campaign -0.000 (t -0.0), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 50% exploration: final hypervolume +0.033 (t +5.6), NLPD +0.303 (t +6.5), mean hypervolume over the campaign +0.034 (t +4.0), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus exploration-first schedule: final hypervolume +0.058 (t +7.2), NLPD +0.329 (t +6.6), mean hypervolume over the campaign +0.192 (t +18.7), n 25
  LLM agent (balance (fraction of exploration) 0.45) minus exploitation only: final hypervolume -0.046 (t -11.0), NLPD -0.333 (t -8.5), mean hypervolume over the campaign -0.058 (t -7.6), n 25
  LLM agent (balance (fraction of exploration) 0.45) minus random allocation at 12% exploration: final hypervolume -0.036 (t -7.1), NLPD -0.239 (t -6.6), mean hypervolume over the campaign -0.051 (t -5.5), n 25
  LLM agent (balance (fraction of exploration) 0.45) minus random allocation at 25% exploration: final hypervolume -0.030 (t -5.8), NLPD -0.100 (t -3.3), mean hypervolume over the campaign -0.037 (t -4.7), n 25
  LLM agent (balance (fraction of exploration) 0.45) minus random allocation at 50% exploration: final hypervolume -0.003 (t -0.5), NLPD -0.015 (t -0.5), mean hypervolume over the campaign -0.002 (t -0.3), n 25
  LLM agent (balance (fraction of exploration) 0.45) minus exploration-first schedule: final hypervolume +0.022 (t +3.6), NLPD +0.012 (t +0.4), mean hypervolume over the campaign +0.155 (t +18.5), n 25

=== synthetic problem, no constraint, no stock limit
                   balance (fraction of exploration)     final hypervolume    NLPD  mean hypervolume over the campaign
strategy                                      
LLM agent         0.487  0.557   0.537  0.467
exploration-first schedule          NaN  0.553   0.533  0.471
GP-Hedge           0.066  0.604   9.120  0.481
random allocation at 12% exploration   0.129  0.582   0.496  0.473
random allocation at 25% exploration   0.264  0.545   0.885  0.474
random allocation at 50% exploration   0.516  0.516   0.433  0.469
rule-based strategy         0.116  0.626   0.497  0.479
rule-based strategy replayed from another seed    NaN  0.608   0.831  0.477
exploitation only              0.000  0.516  20.923  0.429
  rule-based strategy (balance (fraction of exploration) 0.12) minus exploitation only: final hypervolume +0.111 (t +3.7), NLPD -20.426 (t -3.2), mean hypervolume over the campaign +0.050 (t +5.2), n 25
  rule-based strategy (balance (fraction of exploration) 0.12) minus random allocation at 12% exploration: final hypervolume +0.045 (t +1.2), NLPD +0.000 (t +0.0), mean hypervolume over the campaign +0.006 (t +0.3), n 25
  rule-based strategy (balance (fraction of exploration) 0.12) minus random allocation at 25% exploration: final hypervolume +0.081 (t +2.3), NLPD -0.388 (t -2.3), mean hypervolume over the campaign +0.005 (t +0.3), n 25
  rule-based strategy (balance (fraction of exploration) 0.12) minus random allocation at 50% exploration: final hypervolume +0.110 (t +3.6), NLPD +0.064 (t +0.4), mean hypervolume over the campaign +0.010 (t +0.7), n 25
  rule-based strategy (balance (fraction of exploration) 0.12) minus exploration-first schedule: final hypervolume +0.074 (t +2.0), NLPD -0.036 (t -0.2), mean hypervolume over the campaign +0.008 (t +0.4), n 25
  rule-based strategy (balance (fraction of exploration) 0.12) minus rule-based strategy replayed from another seed: final hypervolume +0.018 (t +0.5), NLPD -0.334 (t -1.3), mean hypervolume over the campaign +0.002 (t +0.2), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus exploitation only: final hypervolume +0.088 (t +2.2), NLPD -11.803 (t -2.2), mean hypervolume over the campaign +0.052 (t +2.7), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 12% exploration: final hypervolume +0.022 (t +0.6), NLPD +8.623 (t +1.1), mean hypervolume over the campaign +0.008 (t +0.5), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 25% exploration: final hypervolume +0.059 (t +1.5), NLPD +8.235 (t +1.1), mean hypervolume over the campaign +0.007 (t +0.3), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 50% exploration: final hypervolume +0.087 (t +2.8), NLPD +8.687 (t +1.1), mean hypervolume over the campaign +0.012 (t +0.6), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus exploration-first schedule: final hypervolume +0.051 (t +1.6), NLPD +8.587 (t +1.1), mean hypervolume over the campaign +0.010 (t +0.5), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus rule-based strategy replayed from another seed: final hypervolume -0.004 (t -0.1), NLPD +8.289 (t +1.1), mean hypervolume over the campaign +0.004 (t +0.2), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus exploitation only: final hypervolume +0.041 (t +1.3), NLPD -20.386 (t -3.1), mean hypervolume over the campaign +0.038 (t +2.6), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 12% exploration: final hypervolume -0.025 (t -0.9), NLPD +0.040 (t +0.3), mean hypervolume over the campaign -0.006 (t -0.4), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 25% exploration: final hypervolume +0.012 (t +0.4), NLPD -0.348 (t -1.7), mean hypervolume over the campaign -0.007 (t -0.4), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 50% exploration: final hypervolume +0.040 (t +1.8), NLPD +0.104 (t +0.7), mean hypervolume over the campaign -0.002 (t -0.1), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus exploration-first schedule: final hypervolume +0.004 (t +0.1), NLPD +0.004 (t +0.0), mean hypervolume over the campaign -0.004 (t -0.3), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus rule-based strategy replayed from another seed: final hypervolume -0.052 (t -1.8), NLPD -0.294 (t -1.4), mean hypervolume over the campaign -0.010 (t -0.7), n 25

=== Fe-Co-Ni problem, no constraint, stock 1.0
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.495  0.833  0.735  0.747
exploration-first schedule         NaN  0.834  0.554  0.721
GP-Hedge          0.069  0.825  0.835  0.740
random allocation at 25% exploration  0.238  0.837  0.706  0.756
random allocation at 50% exploration  0.479  0.832  0.663  0.745
rule-based strategy        0.108  0.825  0.875  0.745
exploitation only             0.000  0.826  1.052  0.740
  rule-based strategy (balance (fraction of exploration) 0.11) minus exploitation only: final hypervolume -0.001 (t -0.1), NLPD -0.177 (t -2.4), mean hypervolume over the campaign +0.006 (t +0.9), n 25
  rule-based strategy (balance (fraction of exploration) 0.11) minus random allocation at 25% exploration: final hypervolume -0.012 (t -1.4), NLPD +0.168 (t +2.3), mean hypervolume over the campaign -0.010 (t -1.1), n 25
  rule-based strategy (balance (fraction of exploration) 0.11) minus random allocation at 50% exploration: final hypervolume -0.007 (t -1.0), NLPD +0.212 (t +2.9), mean hypervolume over the campaign +0.001 (t +0.1), n 25
  rule-based strategy (balance (fraction of exploration) 0.11) minus exploration-first schedule: final hypervolume -0.009 (t -1.1), NLPD +0.320 (t +4.8), mean hypervolume over the campaign +0.025 (t +2.3), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus exploitation only: final hypervolume -0.000 (t -0.1), NLPD -0.216 (t -2.1), mean hypervolume over the campaign +0.000 (t +0.1), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 25% exploration: final hypervolume -0.011 (t -1.1), NLPD +0.129 (t +1.2), mean hypervolume over the campaign -0.016 (t -1.8), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 50% exploration: final hypervolume -0.007 (t -0.7), NLPD +0.172 (t +1.7), mean hypervolume over the campaign -0.005 (t -0.5), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus exploration-first schedule: final hypervolume -0.009 (t -1.0), NLPD +0.281 (t +2.9), mean hypervolume over the campaign +0.019 (t +2.1), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus exploitation only: final hypervolume +0.008 (t +0.7), NLPD -0.317 (t -3.4), mean hypervolume over the campaign +0.007 (t +0.6), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 25% exploration: final hypervolume -0.003 (t -0.4), NLPD +0.028 (t +0.4), mean hypervolume over the campaign -0.009 (t -0.9), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 50% exploration: final hypervolume +0.001 (t +0.1), NLPD +0.072 (t +0.8), mean hypervolume over the campaign +0.002 (t +0.3), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus exploration-first schedule: final hypervolume -0.001 (t -0.1), NLPD +0.181 (t +2.8), mean hypervolume over the campaign +0.026 (t +2.9), n 25

=== refractory alloy problem, no constraint, stock 1.0
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.508  0.927  0.036  0.812
exploration-first schedule         NaN  0.929  0.017  0.730
GP-Hedge          0.062  0.949  0.386  0.803
random allocation at 25% exploration  0.246  0.945  0.199  0.820
random allocation at 50% exploration  0.485  0.934  0.060  0.800
rule-based strategy        0.119  0.945  0.270  0.823
exploitation only             0.000  0.949  0.447  0.827
  rule-based strategy (balance (fraction of exploration) 0.12) minus exploitation only: final hypervolume -0.004 (t -1.0), NLPD -0.176 (t -6.2), mean hypervolume over the campaign -0.004 (t -1.1), n 25
  rule-based strategy (balance (fraction of exploration) 0.12) minus random allocation at 25% exploration: final hypervolume -0.000 (t -0.0), NLPD +0.072 (t +3.1), mean hypervolume over the campaign +0.003 (t +0.3), n 25
  rule-based strategy (balance (fraction of exploration) 0.12) minus random allocation at 50% exploration: final hypervolume +0.011 (t +1.7), NLPD +0.211 (t +10.9), mean hypervolume over the campaign +0.023 (t +2.4), n 25
  rule-based strategy (balance (fraction of exploration) 0.12) minus exploration-first schedule: final hypervolume +0.015 (t +2.6), NLPD +0.254 (t +10.6), mean hypervolume over the campaign +0.092 (t +10.7), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus exploitation only: final hypervolume +0.001 (t +0.1), NLPD -0.061 (t -1.6), mean hypervolume over the campaign -0.024 (t -2.9), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus random allocation at 25% exploration: final hypervolume +0.004 (t +1.1), NLPD +0.187 (t +5.2), mean hypervolume over the campaign -0.017 (t -2.9), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus random allocation at 50% exploration: final hypervolume +0.016 (t +3.9), NLPD +0.326 (t +11.2), mean hypervolume over the campaign +0.003 (t +0.4), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus exploration-first schedule: final hypervolume +0.020 (t +5.2), NLPD +0.369 (t +9.5), mean hypervolume over the campaign +0.072 (t +11.6), n 25
  LLM agent (balance (fraction of exploration) 0.51) minus exploitation only: final hypervolume -0.021 (t -3.5), NLPD -0.411 (t -10.6), mean hypervolume over the campaign -0.015 (t -2.0), n 25
  LLM agent (balance (fraction of exploration) 0.51) minus random allocation at 25% exploration: final hypervolume -0.018 (t -3.5), NLPD -0.163 (t -5.0), mean hypervolume over the campaign -0.007 (t -1.3), n 25
  LLM agent (balance (fraction of exploration) 0.51) minus random allocation at 50% exploration: final hypervolume -0.006 (t -1.4), NLPD -0.024 (t -0.9), mean hypervolume over the campaign +0.013 (t +2.1), n 25
  LLM agent (balance (fraction of exploration) 0.51) minus exploration-first schedule: final hypervolume -0.002 (t -0.5), NLPD +0.019 (t +0.9), mean hypervolume over the campaign +0.082 (t +11.9), n 25

=== synthetic problem, no constraint, stock 1.0
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.568  0.520  0.322  0.461
exploration-first schedule         NaN  0.535  0.211  0.468
GP-Hedge          0.072  0.547  3.321  0.469
random allocation at 25% exploration  0.267  0.555  0.335  0.475
random allocation at 50% exploration  0.515  0.523  0.195  0.469
rule-based strategy        0.121  0.585  0.602  0.471
exploitation only             0.000  0.579  1.153  0.437
  rule-based strategy (balance (fraction of exploration) 0.12) minus exploitation only: final hypervolume +0.007 (t +0.2), NLPD -0.551 (t -2.0), mean hypervolume over the campaign +0.034 (t +3.2), n 25
  rule-based strategy (balance (fraction of exploration) 0.12) minus random allocation at 25% exploration: final hypervolume +0.031 (t +1.2), NLPD +0.266 (t +1.0), mean hypervolume over the campaign -0.004 (t -0.2), n 25
  rule-based strategy (balance (fraction of exploration) 0.12) minus random allocation at 50% exploration: final hypervolume +0.063 (t +2.9), NLPD +0.406 (t +1.5), mean hypervolume over the campaign +0.002 (t +0.2), n 25
  rule-based strategy (balance (fraction of exploration) 0.12) minus exploration-first schedule: final hypervolume +0.050 (t +1.8), NLPD +0.391 (t +1.5), mean hypervolume over the campaign +0.003 (t +0.2), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus exploitation only: final hypervolume -0.031 (t -1.3), NLPD +2.168 (t +1.3), mean hypervolume over the campaign +0.032 (t +2.2), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 25% exploration: final hypervolume -0.007 (t -0.2), NLPD +2.985 (t +1.9), mean hypervolume over the campaign -0.006 (t -0.3), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 50% exploration: final hypervolume +0.025 (t +1.1), NLPD +3.126 (t +1.9), mean hypervolume over the campaign -0.000 (t -0.0), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus exploration-first schedule: final hypervolume +0.013 (t +0.6), NLPD +3.110 (t +1.9), mean hypervolume over the campaign +0.001 (t +0.1), n 25
  LLM agent (balance (fraction of exploration) 0.57) minus exploitation only: final hypervolume -0.059 (t -2.6), NLPD -0.830 (t -4.5), mean hypervolume over the campaign +0.024 (t +1.7), n 25
  LLM agent (balance (fraction of exploration) 0.57) minus random allocation at 25% exploration: final hypervolume -0.035 (t -1.5), NLPD -0.013 (t -0.1), mean hypervolume over the campaign -0.014 (t -0.9), n 25
  LLM agent (balance (fraction of exploration) 0.57) minus random allocation at 50% exploration: final hypervolume -0.003 (t -0.1), NLPD +0.127 (t +0.9), mean hypervolume over the campaign -0.008 (t -0.5), n 25
  LLM agent (balance (fraction of exploration) 0.57) minus exploration-first schedule: final hypervolume -0.015 (t -0.7), NLPD +0.111 (t +0.8), mean hypervolume over the campaign -0.007 (t -0.4), n 25

=== Fe-Co-Ni problem, no constraint, stock 1.25
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.465  0.845  0.572  0.750
exploration-first schedule         NaN  0.848  0.519  0.729
GP-Hedge          0.059  0.846  0.801  0.757
random allocation at 25% exploration  0.242  0.848  0.663  0.765
random allocation at 50% exploration  0.481  0.839  0.505  0.750
rule-based strategy        0.098  0.839  0.986  0.759
exploitation only             0.000  0.845  1.004  0.759
  rule-based strategy (balance (fraction of exploration) 0.10) minus exploitation only: final hypervolume -0.006 (t -0.9), NLPD -0.018 (t -0.2), mean hypervolume over the campaign -0.000 (t -0.0), n 25
  rule-based strategy (balance (fraction of exploration) 0.10) minus random allocation at 25% exploration: final hypervolume -0.010 (t -1.2), NLPD +0.323 (t +2.4), mean hypervolume over the campaign -0.007 (t -0.8), n 25
  rule-based strategy (balance (fraction of exploration) 0.10) minus random allocation at 50% exploration: final hypervolume +0.000 (t +0.0), NLPD +0.480 (t +4.0), mean hypervolume over the campaign +0.009 (t +1.1), n 25
  rule-based strategy (balance (fraction of exploration) 0.10) minus exploration-first schedule: final hypervolume -0.009 (t -1.0), NLPD +0.467 (t +4.3), mean hypervolume over the campaign +0.030 (t +3.1), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus exploitation only: final hypervolume +0.001 (t +0.1), NLPD -0.203 (t -2.2), mean hypervolume over the campaign -0.002 (t -0.2), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus random allocation at 25% exploration: final hypervolume -0.003 (t -0.4), NLPD +0.138 (t +1.6), mean hypervolume over the campaign -0.008 (t -1.0), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus random allocation at 50% exploration: final hypervolume +0.007 (t +0.8), NLPD +0.296 (t +4.0), mean hypervolume over the campaign +0.007 (t +0.9), n 25
  GP-Hedge (balance (fraction of exploration) 0.06) minus exploration-first schedule: final hypervolume -0.002 (t -0.3), NLPD +0.282 (t +3.5), mean hypervolume over the campaign +0.029 (t +3.3), n 25
  LLM agent (balance (fraction of exploration) 0.47) minus exploitation only: final hypervolume +0.000 (t +0.0), NLPD -0.432 (t -5.2), mean hypervolume over the campaign -0.008 (t -0.8), n 25
  LLM agent (balance (fraction of exploration) 0.47) minus random allocation at 25% exploration: final hypervolume -0.003 (t -0.4), NLPD -0.091 (t -1.9), mean hypervolume over the campaign -0.015 (t -1.7), n 25
  LLM agent (balance (fraction of exploration) 0.47) minus random allocation at 50% exploration: final hypervolume +0.007 (t +0.9), NLPD +0.067 (t +1.3), mean hypervolume over the campaign +0.000 (t +0.1), n 25
  LLM agent (balance (fraction of exploration) 0.47) minus exploration-first schedule: final hypervolume -0.002 (t -0.3), NLPD +0.053 (t +0.8), mean hypervolume over the campaign +0.022 (t +2.3), n 25

=== refractory alloy problem, no constraint, stock 1.25
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.494  0.947 -0.023  0.835
exploration-first schedule         NaN  0.951 -0.007  0.763
GP-Hedge          0.050  0.963  0.303  0.835
random allocation at 25% exploration  0.238  0.956  0.146  0.845
random allocation at 50% exploration  0.500  0.947 -0.021  0.825
rule-based strategy        0.089  0.957  0.284  0.847
exploitation only             0.000  0.958  0.413  0.853
  rule-based strategy (balance (fraction of exploration) 0.09) minus exploitation only: final hypervolume -0.001 (t -0.5), NLPD -0.130 (t -5.4), mean hypervolume over the campaign -0.006 (t -1.8), n 25
  rule-based strategy (balance (fraction of exploration) 0.09) minus random allocation at 25% exploration: final hypervolume +0.001 (t +0.2), NLPD +0.138 (t +7.7), mean hypervolume over the campaign +0.001 (t +0.1), n 25
  rule-based strategy (balance (fraction of exploration) 0.09) minus random allocation at 50% exploration: final hypervolume +0.010 (t +1.5), NLPD +0.305 (t +16.6), mean hypervolume over the campaign +0.022 (t +2.3), n 25
  rule-based strategy (balance (fraction of exploration) 0.09) minus exploration-first schedule: final hypervolume +0.006 (t +0.9), NLPD +0.290 (t +15.9), mean hypervolume over the campaign +0.083 (t +10.3), n 25
  GP-Hedge (balance (fraction of exploration) 0.05) minus exploitation only: final hypervolume +0.006 (t +0.8), NLPD -0.110 (t -4.2), mean hypervolume over the campaign -0.018 (t -2.4), n 25
  GP-Hedge (balance (fraction of exploration) 0.05) minus random allocation at 25% exploration: final hypervolume +0.007 (t +2.4), NLPD +0.157 (t +7.3), mean hypervolume over the campaign -0.011 (t -2.2), n 25
  GP-Hedge (balance (fraction of exploration) 0.05) minus random allocation at 50% exploration: final hypervolume +0.017 (t +4.6), NLPD +0.324 (t +17.3), mean hypervolume over the campaign +0.010 (t +1.4), n 25
  GP-Hedge (balance (fraction of exploration) 0.05) minus exploration-first schedule: final hypervolume +0.012 (t +3.6), NLPD +0.310 (t +14.1), mean hypervolume over the campaign +0.071 (t +12.6), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus exploitation only: final hypervolume -0.011 (t -1.6), NLPD -0.437 (t -20.7), mean hypervolume over the campaign -0.018 (t -2.4), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 25% exploration: final hypervolume -0.009 (t -2.5), NLPD -0.169 (t -12.6), mean hypervolume over the campaign -0.011 (t -2.2), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus random allocation at 50% exploration: final hypervolume +0.000 (t +0.0), NLPD -0.002 (t -0.1), mean hypervolume over the campaign +0.010 (t +1.6), n 25
  LLM agent (balance (fraction of exploration) 0.49) minus exploration-first schedule: final hypervolume -0.005 (t -1.1), NLPD -0.017 (t -1.1), mean hypervolume over the campaign +0.071 (t +11.3), n 25

=== synthetic problem, no constraint, stock 1.25
                  balance (fraction of exploration)     final hypervolume   NLPD  mean hypervolume over the campaign
strategy                                    
LLM agent        0.503  0.549  0.433  0.454
exploration-first schedule         NaN  0.577  0.314  0.472
GP-Hedge          0.066  0.615  1.099  0.485
random allocation at 25% exploration  0.264  0.567  0.516  0.477
random allocation at 50% exploration  0.516  0.520  0.330  0.469
rule-based strategy        0.114  0.623  0.555  0.479
exploitation only             0.000  0.560  1.361  0.435
  rule-based strategy (balance (fraction of exploration) 0.11) minus exploitation only: final hypervolume +0.063 (t +2.5), NLPD -0.806 (t -3.1), mean hypervolume over the campaign +0.043 (t +3.9), n 25
  rule-based strategy (balance (fraction of exploration) 0.11) minus random allocation at 25% exploration: final hypervolume +0.056 (t +1.5), NLPD +0.039 (t +0.2), mean hypervolume over the campaign +0.001 (t +0.1), n 25
  rule-based strategy (balance (fraction of exploration) 0.11) minus random allocation at 50% exploration: final hypervolume +0.103 (t +3.7), NLPD +0.225 (t +1.1), mean hypervolume over the campaign +0.009 (t +0.6), n 25
  rule-based strategy (balance (fraction of exploration) 0.11) minus exploration-first schedule: final hypervolume +0.046 (t +1.3), NLPD +0.241 (t +1.5), mean hypervolume over the campaign +0.007 (t +0.3), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus exploitation only: final hypervolume +0.054 (t +1.4), NLPD -0.261 (t -0.6), mean hypervolume over the campaign +0.050 (t +2.5), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 25% exploration: final hypervolume +0.048 (t +1.4), NLPD +0.583 (t +1.8), mean hypervolume over the campaign +0.008 (t +0.4), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus random allocation at 50% exploration: final hypervolume +0.095 (t +2.9), NLPD +0.769 (t +2.3), mean hypervolume over the campaign +0.016 (t +0.8), n 25
  GP-Hedge (balance (fraction of exploration) 0.07) minus exploration-first schedule: final hypervolume +0.038 (t +1.1), NLPD +0.785 (t +2.9), mean hypervolume over the campaign +0.013 (t +0.7), n 25
  LLM agent (balance (fraction of exploration) 0.50) minus exploitation only: final hypervolume -0.011 (t -0.3), NLPD -0.928 (t -3.5), mean hypervolume over the campaign +0.019 (t +1.2), n 25
  LLM agent (balance (fraction of exploration) 0.50) minus random allocation at 25% exploration: final hypervolume -0.018 (t -0.6), NLPD -0.083 (t -0.4), mean hypervolume over the campaign -0.023 (t -1.3), n 25
  LLM agent (balance (fraction of exploration) 0.50) minus random allocation at 50% exploration: final hypervolume +0.029 (t +1.2), NLPD +0.103 (t +0.6), mean hypervolume over the campaign -0.015 (t -1.0), n 25
  LLM agent (balance (fraction of exploration) 0.50) minus exploration-first schedule: final hypervolume -0.028 (t -0.9), NLPD +0.118 (t +0.7), mean hypervolume over the campaign -0.018 (t -1.0), n 25

## Each strategy against the fixed balance nearest its own (final hypervolume, NLPD: strategy minus fixed)
level        problem   strategy  balance (fraction of exploration)          against  HV_diff   HV_t  NLPD_diff  NLPD_t  speed_diff  speed_t
  1.0      refractory alloy problem, no constraint LLM agent  0.508 random allocation at 50% exploration   -0.006 -1.377     -0.024  -0.923       0.013    2.055
  1.0      refractory alloy problem, no constraint   GP-Hedge  0.062            exploitation only    0.001  0.120     -0.061  -1.580      -0.024   -2.900
  1.0      refractory alloy problem, no constraint rule-based strategy  0.119            exploitation only   -0.004 -0.962     -0.176  -6.173      -0.004   -1.147
  1.0   Fe-Co-Ni problem, no constraint LLM agent  0.495 random allocation at 50% exploration    0.001  0.091      0.072   0.822       0.002    0.281
  1.0   Fe-Co-Ni problem, no constraint   GP-Hedge  0.069            exploitation only   -0.000 -0.052     -0.216  -2.101       0.000    0.057
  1.0   Fe-Co-Ni problem, no constraint rule-based strategy  0.108            exploitation only   -0.001 -0.072     -0.177  -2.385       0.006    0.878
  1.0 synthetic problem, no constraint LLM agent  0.568 random allocation at 50% exploration   -0.003 -0.126      0.127   0.861      -0.008   -0.455
  1.0 synthetic problem, no constraint   GP-Hedge  0.072            exploitation only   -0.031 -1.289      2.168   1.329       0.032    2.193
  1.0 synthetic problem, no constraint rule-based strategy  0.121            exploitation only    0.007  0.224     -0.551  -1.995       0.034    3.183
 1.25      refractory alloy problem, no constraint LLM agent  0.494 random allocation at 50% exploration    0.000  0.031     -0.002  -0.124       0.010    1.634
 1.25      refractory alloy problem, no constraint   GP-Hedge  0.050            exploitation only    0.006  0.835     -0.110  -4.214      -0.018   -2.354
 1.25      refractory alloy problem, no constraint rule-based strategy  0.089            exploitation only   -0.001 -0.481     -0.130  -5.357      -0.006   -1.824
 1.25   Fe-Co-Ni problem, no constraint LLM agent  0.465 random allocation at 50% exploration    0.007  0.878      0.067   1.272       0.000    0.068
 1.25   Fe-Co-Ni problem, no constraint   GP-Hedge  0.059            exploitation only    0.001  0.072     -0.203  -2.191      -0.002   -0.188
 1.25   Fe-Co-Ni problem, no constraint rule-based strategy  0.098            exploitation only   -0.006 -0.860     -0.018  -0.159      -0.000   -0.049
 1.25 synthetic problem, no constraint LLM agent  0.503 random allocation at 50% exploration    0.029  1.233      0.103   0.639      -0.015   -1.023
 1.25 synthetic problem, no constraint   GP-Hedge  0.066            exploitation only    0.054  1.376     -0.261  -0.645       0.050    2.545
 1.25 synthetic problem, no constraint rule-based strategy  0.114            exploitation only    0.063  2.471     -0.806  -3.103       0.043    3.891
 none    refractory alloy problem, budget cut LLM agent  0.456 random allocation at 50% exploration    0.012  1.885     -0.017  -0.481       0.004    0.452
 none    refractory alloy problem, budget cut   GP-Hedge  0.079 random allocation at 12% exploration    0.007  2.286      0.130   3.515      -0.009   -1.306
 none    refractory alloy problem, budget cut rule-based strategy  0.050            exploitation only   -0.002 -1.156     -0.038  -1.174      -0.003   -1.204
 none      refractory alloy problem, budget and time cut LLM agent  0.452 random allocation at 50% exploration   -0.003 -0.468     -0.015  -0.452      -0.002   -0.304
 none      refractory alloy problem, budget and time cut   GP-Hedge  0.068 random allocation at 12% exploration    0.000  0.046      0.078   1.500      -0.014   -1.653
 none      refractory alloy problem, budget and time cut rule-based strategy  0.073 random allocation at 12% exploration    0.005  1.357      0.007   0.170      -0.000   -0.018
 none      refractory alloy problem, no constraint LLM agent  0.481 random allocation at 50% exploration    0.002  0.470      0.007   0.328       0.012    2.052
 none      refractory alloy problem, no constraint   GP-Hedge  0.042            exploitation only    0.001  0.213     -0.084  -2.355      -0.017   -2.417
 none      refractory alloy problem, no constraint rule-based strategy  0.074 random allocation at 12% exploration    0.001  0.338      0.043   2.198       0.003    0.671
 none Fe-Co-Ni problem, budget cut LLM agent  0.488 random allocation at 50% exploration   -0.006 -0.497      0.073   0.959       0.001    0.131
 none Fe-Co-Ni problem, budget cut   GP-Hedge  0.110 random allocation at 12% exploration   -0.015 -2.220      0.056   0.619      -0.012   -1.216
 none Fe-Co-Ni problem, budget cut rule-based strategy  0.065 random allocation at 12% exploration   -0.010 -1.078     -0.056  -0.810      -0.019   -1.751
 none   Fe-Co-Ni problem, budget and time cut LLM agent  0.484 random allocation at 50% exploration    0.010  0.923      0.168   2.192       0.023    1.895
 none   Fe-Co-Ni problem, budget and time cut   GP-Hedge  0.118 random allocation at 12% exploration    0.010  0.802      0.053   0.874       0.001    0.052
 none   Fe-Co-Ni problem, budget and time cut rule-based strategy  0.070 random allocation at 12% exploration    0.018  1.602      0.153   2.529       0.002    0.285
 none   Fe-Co-Ni problem, no constraint LLM agent  0.486 random allocation at 50% exploration    0.006  0.761      0.069   1.507      -0.003   -0.311
 none   Fe-Co-Ni problem, no constraint   GP-Hedge  0.059            exploitation only   -0.008 -1.057     -0.051  -0.331      -0.004   -0.544
 none   Fe-Co-Ni problem, no constraint rule-based strategy  0.096 random allocation at 12% exploration   -0.001 -0.130      0.096   1.178      -0.008   -1.223
 none synthetic problem, no constraint LLM agent  0.487 random allocation at 50% exploration    0.040  1.829      0.104   0.671      -0.002   -0.106
 none synthetic problem, no constraint   GP-Hedge  0.066 random allocation at 12% exploration    0.022  0.621      8.623   1.140       0.008    0.488
 none synthetic problem, no constraint rule-based strategy  0.116 random allocation at 12% exploration    0.045  1.215      0.000   0.001       0.006    0.301
