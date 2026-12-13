# Other studies the article compares itself with

These are the only statements about other studies that the introduction and discussion may make. Each was
checked against the text of the paper. Cite with the key given. Do not characterise any of these papers beyond
what is written here, and do not cite any other paper for a claim about adaptive selection or LLM agents
unless the old introduction already cites it for the same claim.

## Hoffman, Brochu and de Freitas 2011, `hoffman2011portfolio` (the origin of GP-Hedge)

- Single-objective Bayesian optimization, one point per iteration, on standard test functions, 25 trials each.
- A portfolio of 3 or 9 acquisition functions (probability of improvement, expected improvement and upper
  confidence bound with several parameter values). At each iteration one is drawn with a probability that
  grows with the cumulative reward of the points it nominated.
- Their conclusion: adaptive portfolios "often perform substantially better, and almost never worse, than the
  best-performing individual acquisition function".
- They report that as the optimization progresses more probability goes to the acquisition functions that
  exploit, and that a portfolio of only exploitative functions would have been more likely to become trapped.

## De Ath, Everson, Rahat and Fieldsend 2021, `de2021greed`

- Single-objective Bayesian optimization on test functions of 1 to 10 dimensions and on real problems.
- Their conclusion: an effective strategy is to be mostly greedy and occasionally select a random exploratory
  solution, and the result is not sensitive to how often.
- They find that deliberate exploration matters less as the dimension grows, because a purely exploitative
  choice made with a poor model explores by accident.
- Purely exploratory search is not the best method on any of their problems.
- The submitted introduction cites this paper for the statement that most implementations use fixed or
  manually tuned acquisition strategies. That is not what the paper is about. The revised introduction cites
  it for its conclusion instead.

## Ngo, Trong, Nguyen, Gupta and Venkatesh 2026, `ngo2026adaptive`

- Single objective, one point per iteration. An LLM selects one of 12 acquisition functions at each
  iteration from a summary of the optimization state.
- Performance is the area under the regret curve over 50 benchmark problems. They report an area 9.7% lower
  than the best fixed acquisition function.
- In their results a fixed acquisition function ranks anywhere from first to thirty-fifth depending on the
  problem.
- Their LLM does better than random selection among the acquisition functions.
- Differences from this article: one objective against two or three, one point per iteration against batches
  of two, twelve options against three divisions, a measure of regret over the whole run against outcomes at
  the end, and no measure of model accuracy. The article lists these and does not say which one explains the
  different result.

## Sinha and co-authors 2026, `sinha2026portfolio`

- Constrained multi-objective Bayesian optimization for alloy design. Each decision serves two goals, finding
  feasible candidates and improving the Pareto front of feasible candidates.
- The choice of acquisition function is made adaptively by a bandit and by an LLM.
- No fixed acquisition function does well on both the number of feasible candidates found and the feasible
  hypervolume. The best fixed choice differs by problem, and two fixed choices find no feasible alloy in their
  alloy study.
- Their adaptive controllers stay close to the best fixed choice on both measures.
- They state that feasible hypervolume cannot grow until feasible points have been found.
- Their bandit and their LLM perform alike.

## Gupta and co-authors 2025, `gupta2025llms`, and Kristiadi and co-authors 2024, `kristiadi2024sober`

- Both are already in the bibliography from the submitted manuscript. Gupta and co-authors report that LLM
  agents are largely insensitive to experimental feedback and do not beat bandit and Gaussian process methods.
  Kristiadi and co-authors give a cautious assessment of LLMs for Bayesian optimization. Cite them only for
  these statements.
