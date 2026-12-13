# Terms the methods section defines before the results begin


Each row gives the one name the paper uses, how the methods define it. The
internal names never appear in the paper.

| Name in the paper | Definition for the methods |
|---|---|
| EHVI (the optimizing acquisition function) | Expected hypervolume improvement for a batch, in its logarithmic form. Introduced once as "expected hypervolume improvement (EHVI)" and called EHVI after that. It selects points expected to enlarge the Pareto front. |
| IVR (the exploratory acquisition function) | Integrated variance reduction. Introduced once as "integrated variance reduction (IVR)" and called IVR after that. It selects points that most reduce the model's predictive variance averaged over the candidate pool. |
| balance between exploitation and exploration | The percentage of a campaign's experiments chosen by the exploratory acquisition function, with the rest chosen by the optimizing one. "A balance of 25% exploration" is the only form used. The word "share" is not used. |
| division of a batch | The number of the two points in a batch given to each acquisition function: both optimizing, one of each, or both exploratory. |
| exploitation only | Every point is chosen by the optimizing acquisition function. |
| exploration only | Every point is chosen by the exploratory acquisition function. |
| random allocation at x% exploration | The points of each batch are assigned to the two acquisition functions at random, from a seeded generator and without reference to the campaign, so that x% of a campaign's points are exploratory on average. |
| exploration-first schedule | Both points exploratory in the first quarter of the campaign, one of each in the middle half, both optimizing in the last quarter. The balance is 50%. |
| exploitation-first schedule | The same schedule in reverse order. |
| initial-exploration schedule | Two batches with both points exploratory, then exploitation only. The balance is 5%. |
| rule-based strategy | Fixed rules on recent outcomes. It explores after two exploitation-only batches add no Pareto point, gives one point to exploration when hypervolume gained per added point falls three times in a row, and otherwise exploits. |
| GP-Hedge | The portfolio method of Hoffman and co-authors. Each division of a batch is credited with the hypervolume gain the model predicts for it, and a division is drawn with probability that grows with its credit. |
| LLM agent | A large language model that receives a text summary of the campaign state and the candidate points of each division, and chooses the division. |
| campaign state | Everything computable during a campaign from the evaluated points, their measured values and the fitted model. |
| Fe-Co-Ni problem | The soft magnetic alloy problem of the submitted manuscript, with three objectives. |
| refractory alloy problem | The refractory high-entropy alloy problem of the submitted manuscript, with two objectives. |
| synthetic problem | A test function with narrow peaks, built so that optima are difficult to discover. |
| generated problems | Problems drawn from a random generator, used only to test which features of the campaign state predict the effect of a division. |
| budget cut, budget and time cut | A reduction of the remaining budget, or of both the time limit and the budget, announced during a campaign. |
| element stock limit | A fixed mass of each element available for the whole campaign. Each sample is 10 g. The default limit gives each element the mean mass of that element in one sample, averaged over all compositions of the design space, times the 85 samples of a campaign. The less restrictive stock limit gives 25% more. The word "level" is not used. |
| final hypervolume | Hypervolume of the evaluated Pareto front at the end of the campaign, divided by the hypervolume of the Pareto front of the full design space. |
| negative log predictive density (NLPD) | The average negative log probability density the final model assigns to the true values over a fixed test set of compositions, in nats. The test set is every composition of the design space on the refractory alloy and synthetic problems and 5,000 compositions on the Fe-Co-Ni problem. Lower is a more accurate model. |
| surrogate model accuracy | The general term for how well the final model predicts the test set. NLPD is its measure in every figure. The text says "model accuracy" for the idea and "NLPD" for a value. |
| tradeoff between hypervolume and model accuracy | The loss of final hypervolume that accompanies a gain in model accuracy as the balance moves toward exploration. Defined at first use in section 5.2. The words "exchange" and "price" are not used for it. |
| coverage of the 90% interval | The fraction of true values that fall inside the model's 90% predictive interval. A calibrated model gives 0.90. |
| resource allocation policy | The rule that governs how experimental effort is allocated over a campaign. Used in the introduction and discussion for the general idea. In this paper the policy is reduced to the balance between exploitation and exploration and the division of each batch, and the methods and results use those terms. (Author, 2026-12-13.) |
| the six balances | 0% (exploitation only), 12%, 25%, 50%, 75% (random allocation) and 100% (exploration only). |
| distinguishable difference | A difference between two strategies, paired by seed, larger than about two of its standard errors over the 25 seeds. The methods define it once. After that the text says two outcomes "differ" or "do not differ distinguishably". The phrase "seed-to-seed variation" appears in the methods definition and at most once per subsection. |
| placement | Where in a campaign the exploratory experiments fall, at a given balance. |
| best constant division | The single division that gives the best mean outcome on a problem when it is played at every state. |
| composition grid | The set of all compositions of a design space, spaced by the composition step. |
| upper-confidence-bound explorer | A second exploratory acquisition function, used only in a supplementary check: the predicted mean plus two predicted standard deviations, under a random weighting of the objectives. |
| effect of a division | The difference in an outcome between two divisions played from the same campaign state, with the rest of the campaign continued in the same way. |
| continuation | The rest of a campaign played from a given state after a given division. |
| shuffled level | The largest correlation the search reaches after the effects are shuffled among the states of each problem, so that no feature can be related to them. |
| a feature passes | Its correlation with the effect is above the shuffled level in each of three groups of problems: the two halves of the generated problems and the three named problems. |
| history of a feature | Its values one and two iterations earlier, its change over one and over four iterations, its running mean, its distance from that mean, and an exponentially weighted mean. |
| mean hypervolume over the campaign | The hypervolume ratio averaged over all iterations. It is higher when hypervolume is gained earlier. Secondary measure. |
