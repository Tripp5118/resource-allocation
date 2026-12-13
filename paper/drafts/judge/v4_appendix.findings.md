# Reader findings on v4 (12)

1. [minor, does_not_follow] appendix.tex: "A ground truth built from these three models has 289 compositions on its Pareto front, and the ground truth model used in this article has 1{,}120."
   Reader: The caption ends on this comparison, but neither the caption nor the text says what the reader should conclude from it.
2. [minor, read_twice] appendix.tex: "We keep the ground truth model of the Fe-Co-Ni problem as it is constructed in Section~\ref{app:armote}, as a fixed, reproducible test function built from real composition and property data."
   Reader: The sentence points to the section it sits in, and the two successive "as" phrases make the reader re-parse it.
3. [minor, undefined_term] appendix.tex: "\State Refit the multi-output RFR on all of the standardized $\mathcal{D}_\mathrm{train}$ at $\theta^{\dagger}$"
   Reader: "RFR" is not expanded anywhere in the appendix, and the surrounding text says "random forest" instead.
4. [minor, read_twice] appendix.tex: "Random allocation at 25\% exploration ends there with a higher mean final hypervolume and a lower mean NLPD than joint entropy search used alone, 0.962 and 0.126."
   Reader: "there" has to be traced back to the refractory alloy problem, and the two trailing numbers have to be matched to hypervolume and NLPD and compared with the previous sentence.
5. [minor, read_twice] appendix.tex: "On the refractory alloy problem every change lowers NLPD."
   Reader: The two sentences before it speak of distinguishable changes, so it is unclear whether "every change" means distinguishably lower or only lower in the mean.
6. [minor, does_not_follow] appendix.tex: "These counts support the statement of the main text that the optimizing acquisition function finds the peaks, more often when its model is first built from exploratory points (Fig.~\ref{fig:placement})."
   Reader: The preceding sentence also reports that no strategy evaluates a peak in the first two iterations, and the text does not connect that count to this statement.
7. [minor, too_detailed] appendix.tex: "The search also uses the history of each base feature, which is its values one and two iterations earlier, its change over one and over four iterations, its running mean, its distance from that mean, and an exponentially weighted mean."
   Reader: The seven-item list of history transforms is more implementation detail than a reader needs to follow the search.
8. [minor, read_twice] appendix.tex: "The absence of passing candidates there is not a failure to detect effects of these sizes."
   Reader: The double negative and "there" hide the intended point, that an effect of that size would have been found if it were present.
9. [minor, undefined_term] appendix.tex: "At the end of the campaign the search recovers a planted effect of 0.1 to 0.2 standard deviations for hypervolume and of 0.2 to 0.4 standard deviations for NLPD."
   Reader: The text does not say which quantity's standard deviation is the unit.
10. [minor, repetition] appendix.tex: "As in the main test, the campaign state predicts the next-batch effect on hypervolume and not the effect at the end of the campaign."
   Reader: It restates what the three sentences before it have just reported for this check.
11. [minor, read_twice] appendix.tex: "A decision rule built from the features that predict the next-batch loss of hypervolume gives points to exploration when these features predict that the loss is small."
   Reader: The quantity called "effect on hypervolume" up to this point becomes "loss of hypervolume" without notice, and "features that predict" appears twice in one sentence.
12. [minor, overclaim] appendix.tex: "Its outcomes do not separate from those of the other strategies."
   Reader: No number, table or figure backs the statement, and "do not separate" replaces the word "distinguishable" used everywhere else without saying which outcomes or which strategies are meant.
