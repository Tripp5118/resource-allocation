# Review of Discussion (v8) against Table `tab:outcomes`

## 1. Sentences a careful scientist would not have written this way

1. **"The synthetic problem responds differently. Any exploration lowers its NLPD sharply, and its final hypervolume at no balance differs distinguishably from that of exploitation only."**
   "At no balance" is an inverted construction. It can also be misread as "at a balance of zero".

2. **"The increase in accuracy with exploration is not uniform."**
   This is withheld phrasing. The cases that follow show accuracy getting worse with more exploration, not increasing at an uneven rate.

3. **"Exploration only on the Fe-Co-Ni problem ends with an NLPD of 0.38, which is no lower than the 0.34 reached at a balance of 75\%."**
   The comparison is put backwards: "no lower than" is used for a value that is higher. The next sentence states its case directly, so the two do not match.

4. **"On the synthetic problem, NLPD is 0.89 at a balance of 25\% and 0.50 at 12\% (Table~\ref{tab:outcomes})."**
   The balances are listed in descending order, so the reader has to reorder them to see the reversal.

5. **"For the first, we suspect the way IVR selects points."**
   This is clipped. "Suspect" has no stated sense, such as "as the cause".

6. **"The synthetic problem had one such point, the start of the campaign, and a fixed schedule covers it without reading the campaign state."**
   "Such point" refers back to a negation in the previous sentence ("no point of the campaign differs from the rest"), so its referent is unclear.

7. **"The alloy problems have no such narrow optima, and we observed no point in their campaigns at which exploration had a larger effect than at another."**
   "Than at another" is an awkward ending.

8. **"In contrast, other studies report that adaptive selection among acquisition functions improves on fixed choices~\cite{hoffman2011portfolio,ngo2026adaptive,sinha2026portfolio}."**
   This is a mechanical transition. "In contrast" attaches to the LLM-agent sentence before it, not to the paper's finding about adaptive strategies.

9. **"For a campaign on problems like ours, it follows that a small fixed amount of exploration is a sound choice."**
   "It follows" claims a logical step from the preceding sentence, which is about the size of single-decision gains. The recommendation does not follow from that sentence.

10. **"Where optima may be difficult to discover, a short period of exploration at the start is worth trying as well, whereas an adaptive strategy gave no measurable benefit over a fixed balance."**
    "Whereas" joins a recommendation to a past-tense result. The two clauses do not contrast.

## 2. Claims stronger than, or different from, the table

1. **"Exploring first or last at a balance of 50\% on the alloy problems shifts when hypervolume is gained and alters final hypervolume by 0.01 or less."**
   On Fe-Co-Ni, the exploitation-first schedule gives 0.837 against 0.849 for random placement, a difference of 0.012. The 0.837 is also asterisked, while 0.849 is not.

2. **"The synthetic problem is the one case in which placement changed the outcome."**, together with **"Two exploratory batches at the start of the campaign raised final hypervolume above that of exploitation only and of random allocation at 12\% exploration (Fig.~\ref{fig:placement}f), and these campaigns went on to evaluate more of the narrow peaks."**
   - The initial-exploration schedule has a balance of 5%, not 12%. The comparison therefore changes the amount of exploration as well as its placement.
   - The table marks distinguishability only against exploitation only. It does not show that 0.681 is distinguishable from 0.582.
   - The Fe-Co-Ni exploitation-first case in point 1 is a second instance where placement changed the outcome.

3. **"In our view, the competition on the alloy problems and the single case of cooperation on the synthetic problem explain why the adaptive strategies gained nothing over a fixed balance."**, **"Because adaptation performed no differently from a fixed balance, we examined whether the campaign state contained information that a strategy could have used."** and the "whereas" clause of **"Where optima may be difficult to discover, … no measurable benefit over a fixed balance."**
   - All three are absolute. The paragraph's own evidence sentence says the adaptive strategies matched fixed balances only "in all but a few of the comparisons".
   - On the synthetic problem, the rule-based strategy (0.626) and GP-Hedge (0.604) are asterisked for hypervolume, but random allocation at 12% (0.582) is not.
   - GP-Hedge's synthetic NLPD (9.12) is far from that of any nearby fixed strategy (1.41 at 5%, 0.50 at 12%).
   - "Explain" is also stronger than an interpretation the authors say they did not measure.

4. **"Most of the gain in accuracy is therefore obtained at balances up to 50\%, where the least hypervolume is lost, and a campaign that values both outcomes would choose its balance in this lower half of the range."**
   - On the refractory alloy problem, hypervolume loss is already distinguishable at 25% and 50%.
   - On the synthetic problem, no balance loses distinguishable hypervolume, so "where the least hypervolume is lost" does not apply there.

5. **"The order of two neighbouring balances is less certain there than on the alloy problems."** and **"The final models on the Fe-Co-Ni problem are overconfident, with 80 to 84\% of true values inside the 90\% interval (Table~\ref{tab:outcomes-full})."**
   Neither can be checked from the table provided, which gives no standard errors or coverage.

## 3. Neighbouring sentences that need a link

1. **"For the second, NLPD on the synthetic problem varies widely between seeds, and a few compositions near the narrow peaks may account for much of that variation."** → **"The order of two neighbouring balances is less certain there than on the alloy problems."**
   The second is a consequence of the first, but nothing marks it as one.

2. **"The Pareto front of the refractory alloy problem is a small contiguous cluster, whereas that of the Fe-Co-Ni problem forms several separate clusters."** → **"Exploratory points are more likely to fall near some part of the Fe-Co-Ni front."**
   The second sentence needs a "so". It also never ties back to the competition interpretation that the paragraph says it is applying.

3. **"The placement of exploration within a campaign supports the same interpretation."** → **"Exploring first or last at a balance of 50\% on the alloy problems shifts when hypervolume is gained and alters final hypervolume by 0.01 or less."**
   The paragraph never says how a small placement effect supports competition. "The same interpretation" also repeats the opening of the previous paragraph's comparison sentence.

4. **"Consistent with this, the adaptive strategies performed like fixed balances near their own in final hypervolume and NLPD in all but a few of the comparisons (Fig.~\ref{fig:adaptive}a to c)."** → **"The LLM agent was asked to weigh both outcomes and was given no rule for doing so."**
   The paragraph moves to the LLM agent with no transition.