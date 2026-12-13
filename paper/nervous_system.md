# How every statement in the paper connects to the run that supports it (2026-12-12)

This document is the wiring between the plan of the paper and the data. A writer follows it forward, from a
paragraph of `paper/skeleton.md` to the figure, the numbers file, the script and the runs. A checker follows it
backward, from a number typed in the manuscript to the runs behind it.

The chain has six links, and each link is a file that exists:

```mermaid
flowchart LR
  S["Paragraph in paper/skeleton.md, section 5"] --> F["Figure A to E (skeleton section 4)"]
  F --> N["Numbers file in figures/"]
  N --> A["Analysis script in analysis/"]
  A --> M["final_metrics.csv in each result folder (analysis/final_metrics.py)"]
  M --> R["Runs: one row each in paper/provenance/runs.csv"]
  R --> C["Command, task list line, start and end time, file hash, LLM model"]
  T["Number typed in a .tex file"] -. "analysis/check_numbers.py" .-> N
  W["Facts about setup, history, what was left out: paper/registry.md"] --> S
```

```mermaid
flowchart TB
  subgraph Q12["Questions 1 and 2: the balance and how it differs by problem"]
    s52["5.2, 5.3"] --> fA["Figure A"] --> c1["claims_numbers.md C1, C2; storyline_checks.txt 1"] --> r1["results/v4 + results/v4_controls"]
  end
  subgraph Q3["Question 3: placement"]
    s54["5.4"] --> fB["Figure B"] --> c3["claims_numbers.md C3; burst_compare.txt"] --> r3["results/v4 + v4_controls + burst22"]
  end
  subgraph Q4a["Question 4: strategies that read the campaign state"]
    s55["5.5"] --> fC["Figure C"] --> c4["claims_numbers.md C4; agent_compare_opus.txt; storyline_checks.txt 3"] --> r4["results/v4 + v4_controls + v4_agent_opus"]
  end
  subgraph Q4b["Question 4: what the state predicts"]
    s56["5.6"] --> fD["Figure D"] --> c5["figures/testbed/*; storyline_checks.txt 2; docs/testbed_log.md"] --> r5["results/testbed/main, fixed, policy, ucb"]
  end
  subgraph CON["Constraints"]
    s57["5.7"] --> fE["Figure E"] --> c6["claims_numbers.md C4, C6; agent_compare_opus.txt"] --> r6["results/v4 (cuts) + stock worktree stock_1.0, stock_1.25 + results/stock_*_opus"]
  end
```

## Link table

Internal strategy names are used in this table because they are the names in the files. Their paper names are
in `paper/registry.md` section 2.

| Skeleton paragraph | Figure | Numbers: file and section | Script that writes the numbers | Result folders | Strategies and problems read |
|---|---|---|---|---|---|
| 5.2 P1 to P3, 5.3 P1 to P3 | A | `figures/v4/claims_numbers.md` C1, C2. `figures/v4/storyline_checks.txt` section 1 | `analysis/claims.py`, `analysis/storyline_checks.py` | `results/v4`, `results/v4_controls` | qEHVI, Random-12pct-IVR (controls), Random-25/50/75pct-IVR, IVR-only on Magnets-MAIN, MP-D_MAIN, SYN-PEAKS_MAIN |
| 5.4 P1 | B top | `claims_numbers.md` C3 | `analysis/claims.py` | `results/v4`, `results/v4_controls` | Fixed-Mixed, Random-50pct-IVR (v4), Exploit-First (controls), three MAIN problems |
| 5.4 P2, P3 | B bottom | `figures/v4/burst_compare.txt` | `analysis/burst_compare.py` | `results/burst22`, `results/v4`, `results/v4_controls` | Seq-22, qEHVI, Random-12pct-IVR, three MAIN problems |
| 5.5 P2 | C | `claims_numbers.md` C4 | `analysis/claims.py` | `results/v4`, `results/v4_controls` | Rule-Based, GP-Hedge (v4), Rule-Based-replay, Random-12pct-IVR (controls) |
| 5.5 P3, P4 | C | `figures/v4/agent_compare_opus.txt`, per run `figures/v4/agent_runs_opus.csv`. `storyline_checks.txt` section 3 | `analysis/agent_compare.py _opus`, `analysis/storyline_checks.py` | `results/v4_agent_opus` and the non-LLM folders above | Agentic-RA against Random-50pct-IVR, Fixed-Mixed, qEHVI |
| 5.6 P1 to P3 | D left | `figures/testbed/search.txt`, `figures/testbed/secondary/search.txt`, `figures/testbed/search_targets.csv`. Summary in `docs/testbed_log.md` T5 to T9 | `analysis/testbed_search.py` (frozen) | `results/testbed/main`, `results/testbed/fixed` | 198 branching campaigns, 690 fixed-balance campaigns |
| 5.6 P4 | D right | `storyline_checks.txt` section 2 | `analysis/storyline_checks.py` | `results/testbed/main` | same |
| 5.6 P5 | supplementary | `figures/testbed/ucb/search.txt`, `figures/testbed/ucb/secondary/` | `analysis/testbed_search.py` | `results/testbed/ucb` | 192 campaigns |
| 5.6, supplementary rule test | supplementary | `figures/testbed/t10.txt` | `analysis/testbed_tests.py T10results` | `results/testbed/policy`, `results/testbed/fixed` | 378 runs |
| 5.7 P2, cuts | E | `claims_numbers.md` C4. `agent_compare_opus.txt` | `analysis/claims.py`, `analysis/agent_compare.py _opus` | `results/v4`, `results/v4_controls`, `results/v4_agent_opus` | all strategies on Magnets-BUDGET, Magnets-DUAL, MP-D_BUDGET, MP-D_DUAL |
| 5.7 P2, stock | E | `claims_numbers.md` C6. `agent_compare_opus.txt` | same | `../resource-allocation-stock/results/stock_1.0`, `stock_1.25`. `results/stock_1.0_opus`, `results/stock_1.25_opus` | ten non-LLM strategies and Agentic-RA on the three MAIN problems |
| Supplementary: joint entropy search only | | `claims_numbers.md` C6 tables and C5 | `analysis/claims.py` | `results/v4`, stock folders | JES-only |
| Supplementary: best strategy per seed | | `claims_numbers.md` C5 | `analysis/claims.py` | `results/v4`, stock folders | |
| Supplementary: mutual information | | `claims_numbers.md` C7 | `analysis/claims.py` | `results/v4` | |
| Supplementary: LASSO search | | `figures/v4/lasso_v4.txt` | `analysis/lasso_v4.py` | `results/v4` | |

## From a result folder to its runs

`paper/provenance/runs.csv` has one row for each of the 3,750 campaign runs in the eight campaign folders. It is
written by `analysis/provenance.py`. Columns: result folder, problem, seed, strategy, the full command, the task
list file and line that held the command, completion status, iterations completed, start and end time, the LLM
model that answered (LLM runs), the number of evaluated points, the first 16 characters of the SHA-256 hash of
the evaluations file, and the path of that file.

| Result folder | Runs | Task list line found for | Started (first to last) |
|---|---|---|---|
| `results/v4` | 1,475 | all | 2026-12-09 19:18 to 2026-12-10 01:24 |
| `results/v4_controls` | 375 | all | 2026-12-10 11:31 to 13:57 |
| `results/burst22` | 75 | none | 2026-12-10 18:26 to 21:09 |
| `results/v4_agent_opus` | 175 | 64 | 2026-12-11 12:09 to 21:15 |
| `results/stock_1.0_opus` | 75 | 35 | 2026-12-11 13:16 to 21:09 |
| `results/stock_1.25_opus` | 75 | 9 | 2026-12-11 13:17 to 21:20 |
| stock worktree `stock_1.0` | 750 | all | 2026-12-10 01:36 to 15:13 |
| stock worktree `stock_1.25` | 750 | all | 2026-12-10 01:44 to 15:35 |

Every run has status "completed". Where no task list line is found, the command in `runs.csv` is rebuilt from the
folder, problem, seed and strategy, which fully determine it. The missing lines were on the other two Spark
machines' own copies of the task list, or were typed directly.

The test of predictability keeps its own record: each campaign is one pickle named by problem, instance and
seed, the command is `python analysis/testbed.py <problem> <instance> <seed> <out_dir>`, and the job numbers and
checks are in `docs/testbed_log.md`.

## What is and is not guaranteed

- Guaranteed now: which files each number is computed from, and which runs are in those files, with a hash of
  each run's data so a later change is detectable.
- Not recorded at run time: the git commit of the code for each run. The source that defines every strategy
  used is the branch `agent-redesign` at commit 3f7d6451, which contains the `stock` branch. Some result sets
  started before the commit that holds their code was made, so the code ran from an uncommitted working copy.
  One commit that changes when a stock-limited run stops (765ee4e9, 2026-12-10 12:30) was made while the stock
  runs were in progress.
- What closes the gap: non-LLM runs are deterministic. Rerunning a sample of runs from commit 3f7d6451 and
  comparing the hash of each evaluations file with `runs.csv` proves that the released code produces the stored
  data. This check has not been run.
- LLM runs cannot be reproduced exactly, because the model's replies vary. Their record is the full log of
  prompts and replies in each run's `agent_logs/agent_calls.jsonl`.
