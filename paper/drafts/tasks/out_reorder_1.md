## 1. Order

**D F G E C A B**

## 2. Paragraph by paragraph

- **D**: This states the first finding. Exploration buys model accuracy, and the tradeoff is uneven: the first exploratory experiments are nearly free. Its opening, "The first effect we observe," marks it as the start. It also mirrors 5.2-P1 and P2.
- **F**: This qualifies D's pattern with two exceptions where NLPD does not fall. The opening "That pattern has exceptions" needs a pattern just stated, which is D's. D's own remark that NLPD falls "no further" from 75% to 100% is the first of these exceptions. F could also sit after G, but that fits worse, because G ends on the shape of the Pareto front and not on NLPD.
- **G**: This explains why the more accurate model does not raise hypervolume. Its account is that the two acquisition functions serve two goals and compete for experiments. Its opening, "If exploration buys accuracy this cheaply," picks up D's "close to free." Because F sits between them, this link reaches back over F, which is the main uncertainty in my ordering.
- **E**: This moves to placement. Placement shows "the same competition from a second side," which needs G's competition already introduced. On the synthetic problem the two acquisition functions cooperate. E ends with "no moment" at which exploration is worth more on the alloy problems, and that sets up C. Its order follows the Results, since 5.3 comes after 5.2.
- **C**: This joins the steady tradeoff and the lack of a special moment to explain why the adaptive strategies gain nothing. It also places the work beside prior reports of adaptive selection. "Taken together, a steady tradeoff and the absence of a special moment" summarises D to E. Its topic is 5.4.
- **A**: This covers the campaign-state test (5.5): any signal is short-lived and small. It then turns that into practical advice. "Since adaptation does no better than a fixed balance" follows C. The advice sentences ("For someone running a campaign…") read as the closing synthesis before the limits.
- **B**: This sets the limits of the study. "These conclusions hold within limits" refers back to the advice in A, so B comes last. A limits paragraph could in principle go elsewhere, but its wording ties it to A.

## 3. Whole argument and expected Conclusion

The argument runs as follows. Exploration buys model accuracy cheaply at first and dearly later. On the alloy problems this is because the two acquisition functions compete for experiments. Placement matters only where hard-to-find optima make them cooperate, as on the synthetic problem, and a fixed initial-exploration schedule captures that case. Because the campaign state holds only a short-lived, small signal, the adaptive strategies have nothing to exploit and end where a nearby fixed balance ends.

I expect the Conclusion to recommend a small fixed exploration balance (about 12%), with exploration first where optima may be hard to discover. It should state that adaptive acquisition-function selection did not repay its cost on these problems, and it should restate the scope limits from B.