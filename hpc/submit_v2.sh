#!/bin/bash
# v2 campaign, non-LLM strategies, 25 seeds, 40 iterations. Two arrays: one task = one experiment x one seed,
# 7 strategies as concurrent processes on one A100 (see campaign.sbatch).
cd /scratch/user/trippr5118/resource-allocation
export N_SEEDS=25
export STRATEGIES="qEHVI JES-only Fixed-Mixed Rule-Based Random GP-Hedge"
export OUT=results/v2
EXPERIMENTS="SYN-HARD_MAIN SYN-HARD_BUDGET SYN-EASY_MAIN MP-D_MAIN MP-D_BUDGET MP-D_DUAL" \
  sbatch --parsable --array=0-149%25 --export=ALL hpc/campaign.sbatch
EXPERIMENTS="Magnets-MAIN Magnets-BUDGET Magnets-DUAL" \
  sbatch --parsable --array=0-74%25 --time=01:00:00 --export=ALL hpc/campaign.sbatch
