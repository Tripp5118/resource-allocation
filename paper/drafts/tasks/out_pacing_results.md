# Editorial review of Results 5.2 to 5.5

## 1. Sentences a careful scientist would not have written this way

**5.2**

- "Campaigns on these three problems, run at the six balances, show first that any exploration gives a more accurate surrogate model than exploitation only."
  - "Show first" comments on the order of findings rather than stating one.
  - The next sentence then repeats the same claim, so the two do not advance.
- "What this accuracy costs in final hypervolume differs between the problems, so the balance at which a campaign begins to lose hypervolume is not the same for all three (Fig.~\ref{fig:balance})."
  - "What this accuracy costs" is withheld, figurative phrasing.
  - The "so" joins a clause to its own restatement.
- "As the balance moves toward exploration, model accuracy is gained and final hypervolume is lost, and we call this the tradeoff between hypervolume and model accuracy."
  - The naming is tacked on with "and" instead of given its own clause.
- "In every campaign of this subsection that mixes the two acquisition functions, the exploratory experiments fall at random through the campaign, and the next subsection asks whether where they fall matters."
  - This is writing about the writing.
  - It also starts a formula that closes every subsection: "the next subsection asks", "the next subsection asks", "is the question of the next subsection", "the discussion considers". Repeated four times, the pattern reads as mechanical.
- Caption, "On the alloy problems the first quarter of exploration improves accuracy for little hypervolume and the last quarter costs the most."
  - "Quarter of exploration" is a figure of speech for the 0–25% and 75–100% balance steps.
  - It also collides with "quarter of a campaign" in 5.4.

**5.3**

- "The initial-exploration schedule likewise ends indistinguishable from exploitation only in final hypervolume on both alloy problems."
  - The schedule appears without introduction.
  - "Likewise" draws a false parallel: the preceding sentences compare schedules with random allocation, not with exploitation only. The exploration-first schedule is in fact distinguishable from exploitation only on the refractory alloy problem.
- "The synthetic problem is the exception."
  - This is a short announcing sentence of the "exceptions deserve a word" kind.
  - It is also unclear what it is an exception to, since the next sentence concerns a different schedule from the one just discussed.
- "The schedule is not tuned, no other length of initial exploration is tested, and it is run only in campaigns without a constraint."
  - A list of caveats is dropped in with no link to the peak-count argument before it.
- "The same early exploration also leaves a more accurate surrogate model, since the initial-exploration schedule ends with a lower NLPD than exploitation only on all three problems, 0.73 against 0.84 on the Fe-Co-Ni problem (Table~\ref{tab:outcomes})."
  - "Since" presents the evidence as if it were the cause.
- "On the synthetic problem, then, exploration is worth more at one point in the campaign than at others, and the next subsection asks whether the adaptive strategies, which choose each division of a batch from the campaign state, find such points."
  - "Then" draws a conclusion from 5.3-P2, not from the NLPD sentence just before it.
  - The signpost is the same formula noted above.
- Caption, "Lines are means over 25 seeds with standard-error bands, which are not the paired test."
  - The clipped closing clause reads oddly.

**5.4**

- "Each adaptive strategy reads the campaign state at every batch, yet it ends where a fixed balance near its own ends."
  - "Reads" is a figure of speech.
  - The echoing "ends where … ends" is a contrived rhythm.
- "The NLPD of the adaptive strategy is distinguishably higher, which is a less accurate model, in 4 of them."
  - The inserted gloss breaks the sentence.
- "On the Fe-Co-Ni problem the agent ends at a final hypervolume of 0.855 against 0.849."
  - An example sits between the claim ("Its outcomes … follow …") and the general statement that supports it, so the order reads oddly.
- "A budget cut or an element stock limit changes neither of these statements."
  - This is writing about the writing ("these statements").
  - The reason it matters arrives only three sentences later, after "Both constraints take effect during a campaign." and the two sentences that follow it.
- "The 39 comparisons above include the campaigns under a constraint."
  - This is a retrospective note on the text, and it repeats 5.4-P1 ("under every constraint").
- "Whether the campaign state holds anything such a choice could use is the question of the next subsection."
  - This is a signpost, and 5.5 opens by restating it almost word for word.

**5.5**

- "The adaptive strategies gain nothing over a nearby fixed balance, so we ask whether the campaign state contains anything a decision could have used."
  - It repeats the last sentence of 5.4.
- "To widen the test we add 60 generated problems, drawn from a random generator."
  - "Generated … generator" is redundant.
- "These zeros are not a failure to detect an effect."
  - This is a short, showy rebuttal sentence.
- "Fig.~\ref{fig:predict}c shows the same for NLPD."
  - This is a note on the figure, tacked on.
- "On these problems and for these features, the campaign state does not indicate which division of the next batch improves the end of the campaign, and the discussion considers how this answer fits with the tradeoff and the effect of placement found above."
  - The finding and a signpost are glued together with "and".

**Problems or conditions taken one at a time where a trend would do**

- 5.5-P3:
  - "Two batches after the decision 58 candidates still pass for hypervolume, and none passes from four batches later to the end (Fig.~\ref{fig:predict}a)."
  - "Coverage has no passing candidate after the next batch, and NLPD has at most one at any number of batches."
  - These walk through hypervolume, then coverage, then NLPD, where one statement of the decline, with the counts attached, would do.

## 2. Claims stronger than, or different from, what the table supports

- "On both alloy problems, then, the balance with the highest final hypervolume is exploitation only, which ends with the least accurate model."
  - Exploitation only has the highest mean.
  - But it is not distinguishable from 12–50% on Fe-Co-Ni (0.857, 0.858, 0.849) or from 12% on the refractory alloy problem (0.969).
- "As the balance moves toward exploration, model accuracy is gained and final hypervolume is lost, and we call this the tradeoff between hypervolume and model accuracy."
  - The sentence implies a steady change, which the table does not show.
  - On Fe-Co-Ni, NLPD rises from 0.34 at 75% to 0.38 at 100%, and final hypervolume is flat up to 50%.
- "What this accuracy costs in final hypervolume differs between the problems, so the balance at which a campaign begins to lose hypervolume is not the same for all three (Fig.~\ref{fig:balance})."
  - The synthetic problem never loses distinguishable hypervolume, so it has no such balance.
- "The balance of the initial-exploration schedule lies between the balances of those two strategies, and the schedule ends distinguishably above both, so its gain is not explained by the balance and comes from where the exploration is placed."
  - The table's asterisk marks only differences from exploitation only. Distinguishability from random allocation at 12% cannot be read from it.
  - "Comes from where the exploration is placed" states the inference as established.
- "Each adaptive strategy reads the campaign state at every batch, yet it ends where a fixed balance near its own ends."
  - On the synthetic problem this is in tension with the table.
  - The rule-based strategy (0.626) and GP-Hedge (0.604) both end above every fixed balance (at most 0.582), and both are distinguishable from exploitation only.
- "The adaptive strategies gain nothing over a nearby fixed balance, so we ask whether the campaign state contains anything a decision could have used."
  - 5.4 itself reports something weaker: no gain beyond chance, two higher cases, and lower NLPD than exploitation only.
- "For the next batch, the campaign state predicts the effect of a division."
  - This holds for hypervolume and coverage only. By 5.5-P3, NLPD has at most one passing candidate at any horizon.
- "These zeros are not a failure to detect an effect."
  - The detection test supports only effects down to 0.0055 in hypervolume and 0.092 nats in NLPD.
  - It reports nothing for coverage.

## 3. Neighbouring sentences that need a link and lack one

- **5.3-P1:** "The exploration-first schedule gains its hypervolume later …" → "The initial-exploration schedule likewise ends …"
- **5.3-P2:** "Random allocation at 12\% exploration evaluates about as many peaks, … does not account for the whole gain." → "The schedule is not tuned, …"
- **5.3-P3:** "The same early exploration also leaves a more accurate surrogate model, …" → "On the synthetic problem, then, exploration is worth more …"
- **5.5-P1:** "The effect of a division is the difference in an outcome …" → "We search 41,945 candidate features of the campaign state."
  - Nothing says that the features are searched for correlation with this effect.
- **5.5-P2:** "These candidates measure how much hypervolume EHVI expects to gain, …" → "For coverage of the 90\% interval 4,114 candidates pass."