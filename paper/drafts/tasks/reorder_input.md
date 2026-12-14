PARAGRAPH A
Since adaptation does no better than a fixed balance, we asked whether the campaign state held a signal that a strategy could have used and did not.
It holds one only for the short term.
The effect of a division on hypervolume is predictable for the next batch and no longer a few batches later, and no outcome is predictable at the end of the campaign (Fig.~\ref{fig:predict}a).
Our reading, which we did not test, is that later batches may make up for an earlier choice, since EHVI goes on to take the hypervolume that an exploratory batch passed over.
One better decision also gains about what random numbers alone produce (Fig.~\ref{fig:predict}b and c), so the signal that remains is too short-lived and too small to steer a campaign.
For someone running a campaign on problems like these, a small fixed amount of exploration, a balance of 12\% exploration here, gives a more accurate model at no distinguishable cost in final hypervolume on any of the three problems.
Exploring first is worth trying where optima may be difficult to discover.
The cost of building an adaptive layer is not repaid on these problems.

PARAGRAPH B
These conclusions hold within limits that a reader should weigh.
They come from three problems, batches of two and one type of surrogate model.
The campaigns used one exploratory acquisition function, which only the test of the campaign state replaced with a second.
That test searched features from a defined set and compared single decisions rather than sequences of decisions.
The ground truth models are random forests with a piecewise-constant response, and the alloy ground truth models are test functions and not validated predictors of alloy properties.
The final models on the Fe-Co-Ni problem are overconfident, with fewer true values inside their 90\% interval than a calibrated model gives (Table~\ref{tab:outcomes-full}).

PARAGRAPH C
Taken together, a steady tradeoff and the absence of a special moment leave an adaptive strategy little to find, and where one moment was special it was the start of the campaign, which a fixed schedule captures without reading the campaign state.
Seen this way, the outcome of the adaptive strategies follows from what came before.
They end where a nearby fixed balance ends, in final hypervolume and in NLPD (Fig.~\ref{fig:adaptive}a to c).
The LLM agent, asked to weigh both outcomes and given no rule for doing so, settles on what is in practice a fixed balance.
It gives one experiment to each acquisition function in 86.5\% of its decisions, and it does so at every stage of the campaign (Fig.~\ref{fig:adaptive}d).
Adaptive selection among acquisition functions has been reported to help in other settings \citep{hoffman2011portfolio,ngo2026adaptive,sinha2026portfolio}.
The difference we would point to is whether the goals of a campaign make the acquisition functions cooperate, as when feasible candidates must be found before their hypervolume can grow.
Our alloy problems, with hypervolume and model accuracy as separate goals, lie on the other side of that line.

PARAGRAPH D
The first effect we observe across the problems is that mixing exploration into a campaign does help, and what it buys is a more accurate surrogate model.
The tradeoff between hypervolume and model accuracy is not even along the range of balances, because the first exploratory experiments come close to free and each further step buys less accuracy for more hypervolume.
On the Fe-Co-Ni problem, moving from exploitation only to a balance of 50\% exploration lowers NLPD by 0.39 nats and costs 0.010 of final hypervolume (Table~\ref{tab:outcomes}).
Moving from a balance of 75\% exploration to exploration only on the same problem costs 0.052 of final hypervolume and lowers NLPD no further (Table~\ref{tab:steps}).
The curves of the two alloy problems in Fig.~\ref{fig:balance}a and b have this shape, nearly flat at small balances and steep toward exploration only.
For a campaign that values both outcomes, the useful region is therefore the region of small balances, where much of the accuracy is gained and little of the hypervolume is lost.

PARAGRAPH E
Placement shows the same competition from a second side, and then shows where it ends.
Placing the exploratory experiments first or last on the alloy problems changes when hypervolume is gained more than where the campaign ends, since exploring first ends close to random placement in final hypervolume and gets there later (Fig.~\ref{fig:placement}a to c).
The mean hypervolume over the campaign on the refractory alloy problem is 0.764 under the exploration-first schedule against 0.825 under random allocation at 50\% exploration, which matters to anyone who may have to stop a campaign early.
The synthetic problem is where the argument turns.
There, two exploratory batches at the start let EHVI find the narrow peaks afterwards from a model built on spread-out points (Fig.~\ref{fig:placement}f), so the hypervolume goal comes to depend on the accuracy goal and the two acquisition functions cooperate.
The alloy problems have no optima that are difficult to discover in this way, and in their campaigns we see no moment at which exploration is worth more than at another.

PARAGRAPH F
That pattern has exceptions, and they mark where it is weakest.
Exploration only on the Fe-Co-Ni problem ends with an NLPD of 0.38, no lower than the 0.34 reached at a balance of 75\% exploration, and the difference is not distinguishable (Table~\ref{tab:outcomes}).
The synthetic problem moves the wrong way more clearly, with an NLPD of 0.89 at a balance of 25\% exploration against 0.50 at a balance of 12\% exploration, a distinguishable rise.
We suspect, without having tested it, that the first exception comes from how IVR places points.
IVR chooses points without regard to the measured values, so it does not gather them where the response changes fastest, and the few points that EHVI places in high-performing regions may repair the model there.
The second exception is less telling, because NLPD on the synthetic problem is dominated by a few compositions near the narrow peaks and varies widely between seeds, so its order between neighbouring balances is less reliable than on the alloy problems.

PARAGRAPH G
If exploration buys accuracy this cheaply, one might expect the more accurate model to guide EHVI toward a higher final hypervolume, and on the alloy problems it does not.
The reason we would give is that a campaign here has two goals, a large hypervolume and an accurate model over the whole design space, and each acquisition function serves one of them.
EHVI already measures where the Pareto front is likely to lie, so accuracy gained in other parts of the design space adds little to what it selects.
We did not measure this competition directly, and it remains an inference from the outcomes, but it would mean that the two acquisition functions may compete for the same experiments and that every point given to IVR is a point EHVI does not get.
How much exploration a problem affords before its hypervolume falls differs between the problems, and the structure of their design spaces is a possible reason (Fig.~\ref{fig:design-objectives}).
The Pareto front of the refractory alloy problem is a small contiguous cluster that exploratory points elsewhere add nothing to, while the front of the Fe-Co-Ni problem is spread out, so exploratory points have more chance to fall near some part of it.