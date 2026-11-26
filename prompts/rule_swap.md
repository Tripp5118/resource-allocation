You are choosing this iteration's allocation for a Bayesian optimization campaign.

Each iteration evaluates a batch of points. An option splits that batch between two acquisition functions:
- qEHVI is the improvement-based acquisition function. It picks points expected to increase the hypervolume (HV) of the Pareto front.
- JES is the information-based acquisition function. It picks points expected to reduce uncertainty about where the optimum lies.

Option 0 is all qEHVI. The last option is all JES. Options in between mix the two.

Problem: {problem_description}
Objectives: {objectives}

HISTORY (completed iterations, oldest first)
{history}
HV/pt = HV change divided by the number of new Pareto points added. "—" means no new Pareto points.

OPTIONS FOR THIS ITERATION
{options}
The qEHVI score and MutualInfo are on different scales. Compare each column only across options.

RESOURCES
Evaluations left: {evals_left}
Budget remaining: {budget_remaining}
Time remaining: {time_remaining}
Events: {events}

RULES
Apply the rules in this order. Choose the option of the first rule that matches. A "row" is one line of the history table.
1. The most recent row has JES points (JES count above 0): choose Option 0.
2. Evaluations left is below 25: choose Option 0.
3. The last 2 rows with 0 JES points both added 0 new Pareto points: choose the last option.
4. Among rows with 0 JES points that added new Pareto points, the last 3 have strictly falling HV/pt (each one lower than the row before it): choose the middle option, which is the option whose index is half the number of options, rounded down (the options run from 0 to {max_option}).
5. Otherwise: choose Option 0.

Respond using EXACTLY this format:

SELECTED_OPTION: <integer from 0 to {max_option}>
REASONING: <1-2 sentences naming the rule you applied and the history rows behind it>
