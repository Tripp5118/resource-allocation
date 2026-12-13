# Terms the methods section defines before the results begin


Each row gives the one name the paper uses, how the methods define it. The
internal names never appear in the paper.

| Name in the paper | Definition for the methods |
|---|---|
| optimizing acquisition function | Expected hypervolume improvement for a batch, in its logarithmic form. It selects points expected to enlarge the Pareto front. |
| exploratory acquisition function | Integrated variance reduction. It selects points that most reduce the model's predictive variance averaged over the candidate pool. |
| balance between exploitation and exploration | The percentage of a campaign's experiments chosen by the exploratory acquisition function, with the rest chosen by the optimizing one. "A balance of 25% exploration" is the only form used. The word "share" is not used. |
| division of a batch | The number of the two points in a batch given to each acquisition function: both optimizing, one of each, or both exploratory. |
| exploitation only | Every point is chosen by the optimizing acquisition function. |
| exploration only | Every point is chosen by the exploratory acquisition function. |
| random allocation at x% exploration | Each point is given to the exploratory acquisition function with probability x%, independently, from a seeded generator. |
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
| element stock limit | A fixed mass of each element available for the whole campaign. At level 1.0 the stock of an element equals the mass that the campaign's experiments would use if every sample had the average composition of the design space. Level 1.25 is 25% more. Each sample is 10 g. |
| final hypervolume | Hypervolume of the evaluated Pareto front at the end of the campaign, divided by the hypervolume of the Pareto front of the full design space. |
| negative log predictive density (NLPD) | The average negative log probability the final model assigns to the true values over the candidate pool, in nats. Lower is a more accurate model. |
| surrogate model accuracy | The general term for how well the final model predicts the candidate pool. NLPD is its measure in every figure. The text says "model accuracy" for the idea and "NLPD" for a value. |
| tradeoff between hypervolume and model accuracy | The loss of final hypervolume that accompanies a gain in model accuracy as the balance moves toward exploration. Defined at first use in section 5.2. The words "exchange" and "price" are not used for it. |
| coverage of the 90% interval | The fraction of true values that fall inside the model's 90% predictive interval. A calibrated model gives 0.90. |
| mean hypervolume over the campaign | The hypervolume ratio averaged over all iterations. It is higher when hypervolume is gained earlier. Secondary measure. |
