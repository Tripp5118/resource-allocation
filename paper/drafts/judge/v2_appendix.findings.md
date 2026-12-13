# What a reader who has not seen the plan reported (30 findings)

1. [does_not_follow] appendix.tex: "\subsection{Truth-Function Generated Datasets}"
   Reader: This heading has no text under it and is followed directly by the next heading, so the reader is promised a subsection that does not exist, and "truth-function" is a name used nowhere else (the rest of the appendix says "ground truth model").
2. [does_not_follow] appendix.tex: "Each call then shows the campaign state, and quantities filled in by the campaign are shown in braces."
   Reader: The sentence describes how the prompt is displayed, but no prompt follows it; the section ends here and the reader has nothing with braces to look at.
3. [does_not_follow] appendix.tex: "A ground truth built from these three models has 289 compositions on its Pareto front, and the ground truth model used in this article has 1{,}120."
   Reader: The caption drops in a comparison of Pareto-front sizes that the text never mentions and never says what the reader should conclude from it.
4. [read_twice] appendix.tex: "For each property we therefore train a random forest with the same settings on the rows where that property is measured."
   Reader: "The same settings" does not say the same as what, and it is not clear on first reading that these per-property forests are new models and not the multi-output ground truth model the subsection title says is being checked.
5. [overclaim] appendix.tex: "It is not a validated predictor of the properties of unseen alloys, and no conclusion of this article depends on it being one."
   Reader: The second half is asserted for every conclusion of the article with no argument given here for why none of them depends on the model's accuracy.
6. [overclaim] appendix.tex: "No feature passes for any outcome at four batches, at nine batches or at the end of the campaign, so the result of the test does not depend on the exploratory acquisition function."
   Reader: Two exploratory acquisition functions were tried, which supports "the result is the same with the upper-confidence-bound explorer" but not independence from the acquisition function in general.
7. [does_not_follow] appendix.tex: "Over runs with all strategies pooled, the total mutual information collected in a campaign has a positive rank correlation with the NLPD of the final model, of size 0.37 on the Fe-Co-Ni problem, 0.70 on the refractory alloy problem and 0.24 on the synthetic problem."
   Reader: The paragraph jumps from a regression on feature products to mutual information with no transition, in a subsection whose first sentence is about repeating the test with a different explorer.
8. [does_not_follow] appendix.tex: "A second search, on the campaigns with random allocation at 25\%, 50\% and 75\% exploration, regresses the later change in hypervolume and in NLPD on the number of exploratory points in a batch, on features of the campaign state and on their products."
   Reader: A new and unrelated analysis starts mid-paragraph right after the conclusion about the decision rule, and the sentence is long enough that the three things regressed on have to be re-read.
9. [read_twice] appendix.tex: "The products of features with the number of exploratory points raise the explained variance on held-out runs by at most 0.023 for any problem, constraint and outcome, and by at most 0.007 for an outcome at the end of the campaign."
   Reader: The numbers are given without a sentence saying what they show, so the reader has to work out alone that the point is that the campaign state adds almost nothing.
10. [read_twice] appendix.tex: "Table~\ref{tab:search} gives, for each outcome and each number of batches after the decision, the largest rank correlation of any candidate with the effect of giving one point of a batch to exploration, beside the shuffled level, and the number of candidates that pass."
   Reader: One sentence carries five nested qualifiers, and "candidate", "the shuffled level" and "pass" are used without saying what they are.
11. [undefined_term] appendix.tex: "beside the shuffled level"
   Reader: "The shuffled level" is not explained in the appendix, and a reader cannot tell what was shuffled or what the level is a threshold for.
12. [read_twice] appendix.tex: "so a count of zero passing candidates there is not a failure to detect an effect of these sizes"
   Reader: The double negative ("zero ... is not a failure to detect") hides the plain meaning that an effect of this size would have been found if it were there.
13. [read_twice] appendix.tex: "Candidates pass for hypervolume at the next batch and two batches later, for coverage at the next batch and in 1 case for NLPD at four batches."
   Reader: "In 1 case" switches unit from candidates to cases and the list has no comma before its last item, so it is unclear whether one candidate or one problem is meant.
14. [read_twice] appendix.tex: "The initial-exploration schedule evaluates the most peaks per run and exploration only the fewest, and no strategy evaluates a peak in the first two iterations."
   Reader: "Exploration only the fewest" reads at first as "exploration, only the fewest" before the reader recognises "exploration only" as the name of a strategy.
15. [read_twice] appendix.tex: "\subsection{Peaks of the synthetic problem evaluated}"
   Reader: The trailing participle makes the heading read as if the synthetic problem were evaluated, not the peaks.
16. [read_twice] appendix.tex: "On the Fe-Co-Ni problem no change of balance up to 50\% exploration alters final hypervolume distinguishably and both changes beyond 50\% lower it, and on the refractory alloy problem every change lowers NLPD."
   Reader: Three results on two problems and two measures are packed into one sentence joined by "and", and "both changes beyond 50%" requires the reader to reconstruct the list of balances.
17. [machine_sounding] appendix.tex: "The table supports the statement of the main text that the peaks are found by the optimizing acquisition function, more often when its model is first built from exploratory points (Fig.~\ref{fig:placement})."
   Reader: Three consecutive subsections close on the same template, "The table supports the statement(s) of the main text ...", which reads as generated by formula.
18. [repetition] appendix.tex: "The table supports the statement of the main text that choosing the balance from the campaign state does not end better than a nearby fixed balance, with and without a constraint (Fig.~\ref{fig:adaptive})."
   Reader: It restates a conclusion the reader already has from the main text and that the first sentence of the subsection already sets up.
19. [repetition] appendix.tex: "The table supports the statements of the main text on which changes of balance cost final hypervolume and which improve model accuracy (Fig.~\ref{fig:balance})."
   Reader: The preceding sentence has just stated which changes lower hypervolume and which lower NLPD, so this sentence says the same thing a second time in more general words.
20. [machine_sounding] appendix.tex: "A decision rule that gives points to exploration when these features say the next-batch loss of hypervolume is small explores 77\% of the time."
   Reader: Features do not "say" anything; the anthropomorphic verb stands in for "when these features predict".
21. [read_twice] appendix.tex: "None of the outcomes of this rule differs distinguishably from that of random allocation at 75\% exploration, so acting on the one kind of feature that predicts an effect does not end better than a fixed balance."
   Reader: "The one kind of feature that predicts an effect" and "does not end better" are both odd phrasings that have to be decoded, and the previous sentence has just said hypervolume is lower than exploitation only, which seems at first to conflict.
22. [undefined_term] appendix.tex: "on the generated problems and the refractory alloy and synthetic problems"
   Reader: "Generated problems" is not explained anywhere in the appendix; the empty subsection on generated datasets is presumably where it would have been.
23. [undefined_term] appendix.tex: "with the number of base features in each family"
   Reader: "Base features" implies there are also non-base features, and the appendix never says what distinguishes the two.
24. [undefined_term] appendix.tex: "\State Refit the multi-output RFR on all of the standardized $\mathcal{D}_\mathrm{train}$ at $\theta^{\dagger}$"
   Reader: "RFR" is never spelled out in the appendix (random forest regressor is only inferable from the table caption).
25. [undefined_term] appendix.tex: "\subsection{The ARMOTE-MO Workflow}"
   Reader: The subsection contains only an algorithm float with no sentence saying what ARMOTE-MO is, where the name comes from or why it is used.
26. [too_detailed] appendix.tex: "\State Fit standardization scalers for inputs and outputs on $\mathcal{D}_\mathrm{train}$;"
   Reader: Steps such as fitting and applying scalers and returning them are routine implementation that a reader of the article does not need in an algorithm box; one sentence would cover the whole procedure.
27. [read_twice] appendix.tex: "The instructions state how the system works and how a campaign is scored, on final hypervolume and on the NLPD and the coverage of the final model, and they give no rule about when to explore."
   Reader: "The system" is not identified and the inserted list of three scores between commas interrupts the sentence so that the last clause arrives detached.
28. [read_twice] appendix.tex: "For hardness $R^2$ is negative, so the model of hardness predicts compositions it has not seen no better than a constant does."
   Reader: "Predicts compositions it has not seen no better" stacks two negations and makes compositions the thing predicted where the property is meant.
29. [machine_sounding] appendix.tex: "Within a single strategy this correlation has no consistent direction, from a negative correlation of size 0.74 to a positive correlation of size 0.37, which is why mutual information is not used as an outcome measure (Section~\ref{sec:experimental-design})."
   Reader: The construction "a negative correlation of size X" is repeated five times in this paragraph where a signed number would be the natural wording.
30. [does_not_follow] appendix.tex: "On the refractory alloy problem random allocation at 25\% exploration has a higher mean final hypervolume and a lower mean NLPD than joint entropy search used alone."
   Reader: The sentence before gives numbers for Fe-Co-Ni and compares with exploitation only; this one gives no numbers and switches the comparison to random allocation without saying why.
