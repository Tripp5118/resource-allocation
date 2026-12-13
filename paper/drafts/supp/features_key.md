# Key to paper/drafts/supp/features_table.tex (authors only)

Names are the base-feature column names that `harmonize()` in `analysis/testbed_search.py` (lines 128-148) produces
from the `f_*` columns recorded by `features()` in `analysis/testbed.py` (lines 186-243). `harmonize()` strips the
`_obj<m>` suffix and the objective digit of `ehvi<p>_mu<m>` / `ivr<p>_sd<m>`, keeps the mean over objectives under
the bare name, and adds `<name>_maxobj` and `<name>_minobj` (lines 136-140). "x3" below means bare name, `_maxobj`,
`_minobj`. File short names: T = `analysis/testbed.py`, M = `src/resource_allocation/menu_metrics.py`,
A = `src/resource_allocation/acq_ucb.py`, S = `analysis/testbed_search.py`.

| Row | Count | Base feature names | Computed at |
|---|---|---|---|
| 1 | 3 | `ls` x3 (raw `menu_ls_obj<m>`) | M:58-59 |
| 2 | 3 | `ls_min` x3 | T:202-203 |
| 3 | 3 | `ls_max` x3 | T:202-203 |
| 4 | 3 | `noise` x3 (raw `menu_noise_obj<m>`) | M:60 |
| 5 | 3 | `outscale` x3; NaN in every saved state (the kernel has no `outputscale`) | T:204-205 |
| 6 | 3 | `loo_nlpd` x3 | T:206-213 |
| 7 | 3 | `loo_absz` x3 | T:214 |
| 8 | 3 | `loo_maxz` x3 | T:215 |
| 9 | 3 | `loo_z_last2` x3 | T:216 |
| 10 | 1 | `loo_cov90` | M:28-40, 61 |
| 11 | 1 | `pool_var` | M:54-56 |
| 12 | 1 | `front_spread` | M:50-52; samples drawn at A:131-134 (`mi_num_samples` = 10); reference point A:96 |
| 13 | 1 | `member_total` | M:49, 53 |
| 14 | 1 | `pareto_size` | T:193, 196 |
| 15 | 1 | `hv_measured_raw` | T:194 |
| 16 | 1 | `hv_norm` | T:195 |
| 17 | 1 | `front_mu_sd` | T:235 |
| 18 | 1 | `data_spread` | T:234 |
| 19 | 1 | `n_data` | T:196 |
| 20 | 1 | `t` | S:147 |
| 21 | 3 | `opt0_ehvi`, `opt1_ehvi`, `opt2_ehvi` | T:198; value from A:403-455 (MC = 128 at T:47) |
| 22 | 3 | `opt0_mi`, `opt1_mi`, `opt2_mi` | T:199; value from A:457-478; Pareto sets A:135-145 |
| 23 | 3 | `opt<k>_p_improve`, k = 0, 1, 2 | M:86-91 |
| 24 | 3 | `opt<k>_member` | M:92 |
| 25 | 3 | `opt<k>_var_red` | M:94-102, 106 |
| 26 | 3 | `opt<k>_var_red_front` | M:103, 107 |
| 27 | 3 | `opt<k>_var_red_far` | M:104, 108 |
| 28 | 12 | `ehvi0_mu`, `ehvi1_mu`, `ivr0_mu`, `ivr1_mu`, each x3 | T:220-229 |
| 29 | 12 | `ehvi0_sd`, `ehvi1_sd`, `ivr0_sd`, `ivr1_sd`, each x3 | T:220-229 |
| 30 | 4 | `ehvi0_dist`, `ehvi1_dist`, `ivr0_dist`, `ivr1_dist` | T:225, 230 |
| 31 | 14 | `ehvi_<q>_mean`, `ivr_<q>_mean` for q in `mu`, `sd`, `dist`, `mu_maxobj`, `sd_maxobj`, `mu_minobj`, `sd_minobj` | S:142-146 |
| 32 | 2 | `ehvi_member_max`, `ivr_member_max` | T:226, 231 |
| 33 | 2 | `ehvi_pair_dist`, `ivr_pair_dist` | T:232 |
| 34 | 1 | `k_lag1` | T:237 |
| 35 | 1 | `share_so_far` | T:238 |
| 36 | 1 | `cum_var_red_queried` | T:239; accumulated at T:359 |
| 37 | 1 | `hv_gain_lag1` | T:240; computed at T:360, 365-366 |
| 38 | 1 | `surprise_lag1` | T:241; computed at T:356-357 by M:112-121 |
| 39 | 2 | `surprise_qehvi_cum`, `surprise_ivr_cum` | T:242; accumulated at T:358 |
| 40 | 2 | `hit_exploit`, `hit_explore` | M:62-66 |

Total 114, the number logged at S:536 and in `figures/testbed/search.txt` line 2.

History transforms: S:151-165. Skipped base features (S:152): `t`, `n_data`, `k_lag1`, `share_so_far`.
Suffixes: `~lag1`, `~lag2`, `~d1`, `~slope4`, `~runmean`, `~vs_runmean`, `~ewm` (pandas `ewm(alpha=0.3)`, default
`adjust=True`). 110 x 7 = 770.

Round one: recipes at S:296-303, operations in `Screen.build` S:198-207 (`single`, `mul`, `div`, `zsum`, `zdiff`,
`lzdiff`, `rint`). 884 + 6441 x 4 + 12882 + (pairs with both features positive) = 41,945 for the one-step and
prognostic targets (2,415 `lzdiff` pairs) and 42,158 for the branch targets (2,628 pairs);
`figures/testbed/search.txt` lines 35, 110, 130. Round two: S:321-347; 20 seeds x 884 x 3 = 53,040 per target;
`search.txt` lines 36, 111, 131 (477,360 / 318,240 / 1,909,440).
