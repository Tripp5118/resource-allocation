#!/bin/bash
# Re-run the LLM tasks (MP-D and Magnets, array indices 15-44 of submit_v2_llm.sh) after the
# OpenAI credit outage on 2026-11-25. Broken runs were moved to results/v2_retired/llm_redo/;
# run_campaign skips strategies whose metadata says completed, so only the missing runs execute.
cd /scratch/user/trippr5118/resource-allocation
export N_SEEDS=25 SEEDS_PER_TASK=5
export STRATEGIES="Rule-Swap Agent"
export OUT=results/v2
export EXPERIMENTS="SYN-HARD_MAIN SYN-HARD_BUDGET SYN-EASY_MAIN MP-D_MAIN MP-D_BUDGET MP-D_DUAL Magnets-MAIN Magnets-BUDGET Magnets-DUAL"
sbatch --parsable --array=15-44%25 --cpus-per-task=12 --mem=32G --time=01:00:00 --export=ALL hpc/campaign.sbatch
