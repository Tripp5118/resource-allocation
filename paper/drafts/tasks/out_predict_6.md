## 1. Where the argument is heading

The Discussion moves in a chain: the tradeoff is uneven, the two acquisition functions compete for experiments, placement shows that they cooperate only on the synthetic problem, the adaptive strategies therefore have nothing to exploit, and the campaign state holds only a short-lived signal. Paragraph 6 already ends with practical advice. I expect the seventh paragraph to set out the limits of that advice:
- the problems tested,
- the untested inferences ("we suspect", "our reading"),
- the untuned schedule that was run only without a constraint,
- possibly the settings where goals cooperate and adaptation might pay.

I expect the Conclusion to restate four points: exploration buys accuracy cheaply at small balances, a small fixed balance (12%) is the recommendation, exploring first is worth trying where optima are hard to find, and an adaptive layer did not pay here.

## 2. How each paragraph connects

- **P1:** It opens the chain and signals a sequence with "The first effect we observe across the problems". There is no earlier paragraph for it to link to.
- **P2:** It links back with "That pattern has exceptions, and they mark where it is weakest", although which pattern is meant is unclear (see below).
- **P3:** It links back with "If exploration buys accuracy this cheaply, one might expect…". Its closing sentences on design-space structure link back only with "How much exploration a problem affords…".
- **P4:** It links back with "Placement shows the same competition from a second side, and then shows where it ends."
- **P5:** It links back with "Taken together, a steady tradeoff and the absence of a special moment…" and "Seen this way, the outcome of the adaptive strategies follows from what came before."
- **P6:** It links back with "Since adaptation does no better than a fixed balance, we asked whether…".

## 3. Sentences I had to read twice

- "That pattern has exceptions, and they mark where it is weakest." P1 describes several patterns, so it is unclear which one this refers to.
- "The synthetic problem moves the wrong way more clearly, with an NLPD of 0.89 at a balance of 25\% exploration against 0.50 at a balance of 12\% exploration, a distinguishable rise." I had to work out what "more clearly" is being compared to.
- "IVR chooses points without regard to the measured values, so it does not gather them where the response changes fastest, and the few points that EHVI places in high-performing regions may repair the model there." It is unclear what "them" and "there" refer to.
- "The Pareto front of the refractory alloy problem is a small contiguous cluster that exploratory points elsewhere add nothing to, while the front of the Fe-Co-Ni problem is spread out, so exploratory points have more chance to fall near some part of it."
- "Placement shows the same competition from a second side, and then shows where it ends." The next sentence uses "where the campaign ends", which makes "where it ends" ambiguous.
- "Placing the exploratory experiments first or last on the alloy problems changes when hypervolume is gained more than where the campaign ends, since exploring first ends close to random placement in final hypervolume and gets there later (Fig.~\ref{fig:placement}a to c)." I first parsed "gained more than where" as a single phrase.
- "Taken together, a steady tradeoff and the absence of a special moment leave an adaptive strategy little to find, and where one moment was special it was the start of the campaign, which a fixed schedule captures without reading the campaign state." "Steady" seems to clash with P1's "not even along the range of balances".
- "The difference we would point to is whether the goals of a campaign make the acquisition functions cooperate, as when feasible candidates must be found before their hypervolume can grow." It is unclear whose hypervolume "their" refers to. The next sentence's "the other side of that line" also sent me back to this one.