## 1. Where the argument is heading

The Discussion first frames the tradeoff as competition between two acquisition functions that each serve one goal. It then reaches a turn: on the synthetic problem, early exploration makes the two goals cooperate, while the alloy problems have no moment where exploration is worth more.

I expect the remaining paragraphs to do three things:

- Bring in the adaptive strategies. Since the alloy problems offer no special moment, there is nothing for an adaptive strategy to exploit, so each ends on the curve of fixed balances.
- Reconcile the predictability result with this account. The campaign state predicts the next batch but not the end of the campaign. They should also address why the synthetic problem's placement gain is not something the state reveals.
- Close with limitations, such as the untuned schedule, the untested mechanisms and the problem set.

I expect the Conclusion to say three things:

- A small balance is the useful default.
- Exploration placed early pays off only where optima are hard to discover.
- Choosing the balance from the campaign state gains nothing on these problems.

## 2. Connections, paragraph by paragraph

- **P1:** It opens the sequence with "The first effect we observe across the problems". This signals the first in a series but does not say what the series is building toward.
- **P2:** It connects to P1 explicitly: "That pattern has exceptions, and they mark where it is weakest."
- **P3:** It connects back to P1's claim, skipping P2: "If exploration buys accuracy this cheaply, one might expect…". It ties to the larger argument by introducing the two-goals framing.
- **P4:** It connects to P3 and states its own role in the argument: "Placement shows the same competition from a second side, and then shows where it ends." It marks the turn with "The synthetic problem is where the argument turns."

## 3. Sentences I had to read twice

- "Placing the exploratory experiments first or last on the alloy problems changes when hypervolume is gained more than where the campaign ends, since exploring first ends close to random placement in final hypervolume and gets there later (Fig.~\ref{fig:placement}a to c)." On first reading, "gained more than" parses as "hypervolume is gained more."
- "The tradeoff between hypervolume and model accuracy is not even along the range of balances, because the first exploratory experiments come close to free and each further step buys less accuracy for more hypervolume." The phrase "buys … for more hypervolume" reads at first as gaining hypervolume rather than paying it.
- "We did not measure this competition directly, and it remains an inference from the outcomes, but it would mean that the two acquisition functions may compete for the same experiments and that every point given to IVR is a point EHVI does not get." "This competition" refers back to something not yet named as competition. The sentence then defines the competition after already referring to it.
- "Placement shows the same competition from a second side, and then shows where it ends." "Where it ends" was unclear until the synthetic-problem sentences that follow.
- "The synthetic problem moves the wrong way more clearly, with an NLPD of 0.89 at a balance of 25\% exploration against 0.50 at a balance of 12\% exploration, a distinguishable rise." It is unclear what "moves" refers to until the numbers arrive.