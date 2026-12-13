# What a reader who has not seen the plan reported (14 findings)

1. [serious, does_not_follow] appendix.tex: "Each call then shows the campaign state, with braces around the quantities filled in by the campaign."
   Reader: The sentence introduces the prompt text, but nothing follows it except the comment "% INSERT PROMPT HERE", so the reader is told about braces and quantities in a prompt that is not shown.
2. [serious, does_not_follow] appendix.tex: "\subsection{Truth-Function Generated Datasets}"
   Reader: This heading has no text, table or figure under it and is followed directly by the next subsection heading, so the reader stops to look for content that is missing.
3. [minor, does_not_follow] appendix.tex: "A ground truth built from these three models has 289 compositions on its Pareto front, and the ground truth model used in this article has 1{,}120."
   Reader: The caption drops in two Pareto front sizes that the text never mentions or interprets, so the reader does not know what the comparison is meant to show.
4. [minor, contradiction] appendix.tex: "No feature passes for any outcome at four batches, at nine batches or at the end of the campaign, so the result of the test is the same with the upper-confidence-bound explorer."
   Reader: The previous subsection says one candidate passes for NLPD at four batches in the main test, so the result is not quite "the same".
5. [minor, read_twice] appendix.tex: "A decision rule built from these features gives points to exploration when they predict that the next-batch loss of hypervolume is small, and it explores 77\% of the time."
   Reader: It is unclear whether "these features" are those of the main test or of the upper-confidence-bound repeat, what "77% of the time" counts (batches or points), and on which problem the following 0.045 difference is found.
6. [minor, undefined_term] appendix.tex: "on the generated problems, which are drawn from a random generator"
   Reader: The definition is circular and tells the reader nothing about what the generated problems are.
7. [minor, read_twice] appendix.tex: "with a negative rank correlation of size 0.33 to 0.39 on generated problems held out from the search and 0.39 to 0.48 on the refractory alloy and synthetic problems"
   Reader: "A negative rank correlation of size 0.33 to 0.39" makes the reader reassemble the sign and magnitude; writing the values as negative numbers would be read once.
8. [minor, undefined_term] appendix.tex: "Table~\ref{tab:detection} gives the smallest planted effect that the search recovers."
   Reader: "Planted effect" appears in the subsection heading and here without a statement in this appendix of what is planted, where, and how recovery is judged.
9. [minor, repetition] appendix.tex: "so it would have found an effect of these sizes there"
   Reader: The clause restates the first half of the same sentence, which already says the search recovers planted effects of these sizes at the end of the campaign.
10. [minor, repetition] appendix.tex: "an exploitation strategy weighted by the cost of depleting stock, which chooses every point with the optimizing acquisition function weighted by that cost"
   Reader: The cost weighting is stated twice in one sentence.
11. [minor, overclaim] appendix.tex: "Its outcomes do not separate from those of the other strategies."
   Reader: No number, table or figure is given for this strategy, and "do not separate" is a different wording from the "distinguishable" used everywhere else, so the reader cannot tell which comparison was made.
12. [minor, does_not_follow] appendix.tex: "On the Fe-Co-Ni problem joint entropy search used alone ends with a mean final hypervolume of 0.849 and a mean NLPD of 0.431, against 0.859 and 0.842 for exploitation only."
   Reader: The sentence gives four numbers with no statement of direction, while the next sentence on the refractory alloy problem does state one and uses a different comparison strategy (random allocation at 25%) without saying why.
13. [minor, undefined_term] appendix.tex: "Refit the multi-output RFR on all of the standardized $\mathcal{D}_\mathrm{train}$ at $\theta^{\dagger}$"
   Reader: "RFR" is not expanded anywhere in the appendix, which otherwise writes "random forest" in full.
14. [minor, read_twice] appendix.tex: "Part of the property values are also imputed and not measured (Fig.~\ref{fig:measured-imputed})."
   Reader: "Part of the ... values are" is ungrammatical and "also" has no clear antecedent, so the reader pauses to work out that this is a second weakness of the random split.
