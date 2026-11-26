#!/bin/bash
# v2 campaign, LLM strategies (Rule-Swap, Agent), 25 seeds, 40 iterations, 9 problems.
# 5 seeds x 2 strategies = 10 concurrent processes per A100 job; 5 tasks per problem -> 45 tasks.
# These runs wait on the chat API most of the time, so pack more per GPU than the non-LLM runs.
cd /scratch/user/trippr5118/resource-allocation
export N_SEEDS=25 SEEDS_PER_TASK=5
export STRATEGIES="Rule-Swap Agent"
export OUT=results/v2
export EXPERIMENTS="SYN-HARD_MAIN SYN-HARD_BUDGET SYN-EASY_MAIN MP-D_MAIN MP-D_BUDGET MP-D_DUAL Magnets-MAIN Magnets-BUDGET Magnets-DUAL"
sbatch --parsable --array=0-44%25 --cpus-per-task=12 --mem=32G --time=01:00:00 --export=ALL hpc/campaign.sbatch
