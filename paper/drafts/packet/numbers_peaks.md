Numbers sheet `peaks`. Put `% num: peaks` on the line above any sentence that uses a number from this sheet. Values are means over 25 seeds, paired by seed. 't' is the paired mean difference divided by its standard error.

Peaks of the synthetic problem evaluated per run (3 peaks; mean over seeds).
A peak is evaluated when a measured composition is on its centre or a nearest grid neighbour.

                   runs  peaks_evaluated  runs_with_a_peak  peaks_by_iteration_2  first_iteration
strategy                                                                                         
LLM agent           25             0.32              0.28                   0.0            23.43
exploitation-first schedule        25             0.40              0.36                   0.0            23.22
exploration-first schedule          25             0.44              0.40                   0.0            23.30
GP-Hedge             25             0.36              0.36                   0.0            23.56
exploration only             25             0.20              0.20                   0.0            15.80
joint entropy search only             25             0.52              0.48                   0.0            26.33
random allocation at 12% exploration     25             0.64              0.56                   0.0            26.29
random allocation at 25% exploration     25             0.36              0.36                   0.0            24.89
random allocation at 50% exploration     25             0.28              0.28                   0.0            18.43
random allocation at 75% exploration     25             0.32              0.28                   0.0            17.43
rule-based strategy           25             0.52              0.52                   0.0            21.62
rule-based strategy replayed from another seed    25             0.56              0.48                   0.0            18.83
initial-exploration schedule               25             0.72              0.68                   0.0            24.06
exploitation only                25             0.32              0.24                   0.0            24.50

initial-exploration schedule minus exploitation only: peaks evaluated +0.40 (t +2.3, n 25)
initial-exploration schedule minus random allocation at 12% exploration: peaks evaluated +0.08 (t +0.4, n 25)
random allocation at 12% exploration minus exploitation only: peaks evaluated +0.32 (t +2.0, n 25)
