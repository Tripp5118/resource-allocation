# Reader findings on v6 (14)

1. [serious, read_twice] methods.tex: "The rule-based strategy is told the number of evaluations left, which reflects a cut one iteration before the cut takes effect."
   Reader: "Cut" is used before its definition, and "takes effect" is never tied to the iteration numbers given later (budget reduced at iteration 15, campaign ends after 25), so the reader cannot tell at which iteration a strategy learns of the cut.
2. [serious, read_twice] methods.tex: "Every campaign has a budget, counted per evaluated composition, and a time limit, counted in iterations, and at the start each allows 40 iterations. A budget cut reduces the budget at iteration 15 so that the campaign ends after iteration 25, with 55 evaluations. A budget and time cut reduces the time limit at iteration 11 and the budget at iteration 16, and the campaign ends after iteration 24, with 53 evaluations."
   Reader: With a batch always of two points the budget and the time limit count the same thing, and the text never says what each is reduced to, so the reader cannot work out how the second cut differs from the first or why it ends at iteration 24.
3. [minor, read_twice] methods.tex: "Failing that, one point goes to IVR if the hypervolume gained per point added to the Pareto front has fallen in each of the last two such iterations."
   Reader: "Such iterations" has to be traced back to "iterations that used EHVI only" in the sentence before, and "hypervolume gained per point added to the Pareto front" needs a second pass to parse.
4. [minor, contradiction] methods.tex: "The hypervolume indicator of a Pareto front~\citep{Zitzler1998} is the quantity that a campaign maximizes."
   Reader: Later the campaign is said to be scored on final hypervolume and on surrogate model accuracy, and exploration-only campaigns do not maximize hypervolume at all.
5. [minor, read_twice] methods.tex: "Inside EHVI the fixed $\mathbf{r}$ is replaced by a reference point that is recomputed at each iteration as the smallest value of each standardized objective on the current Pareto front, minus 0.1."
   Reader: Eq. 2 has just been written with the fixed r that the previous paragraph said is shared everywhere, so the reader has to go back and reread the equation with a different reference point.
6. [minor, undefined_term] methods.tex: "taking the per-objective minimum minus a margin of 0.1 in the post-processed objective space"
   Reader: "Post-processed objective space" is never defined, and since two objectives are minimized the reader has to guess that it means standardized and sign-flipped values.
7. [minor, undefined_term] methods.tex: "We include the balance of 12\% because the rule-based strategy and GP-Hedge of Section~\ref{sec:strategies} explore about that often, which gives each a fixed balance near its own for comparison."
   Reader: GP-Hedge and the rule-based strategy are named here before they are described, and the introduction called the first only the portfolio method of Hoffman et al.
8. [minor, undefined_term] methods.tex: "with a written reason and a prediction"
   Reader: The text does not say what the agent predicts.
9. [minor, does_not_follow] methods.tex: "This literature-compiled database contains many compositions reported multiple times under different processing conditions, which composition-only inputs cannot distinguish, and its missing property values were imputed by Padhy \etal\ using property-specific machine learning models."
   Reader: It follows a sentence about "training data" for a model not yet introduced and states two caveats without saying what they mean for the problem being described.
10. [minor, promotional] methods.tex: "To enable the large-scale, multi-seed comparative study presented here, spanning hundreds of individual optimization campaigns, ground truth models were developed to be computational proxies for experimental evaluation."
   Reader: The opening clause advertises the size of the study; the sentence only needs to say the ground truth models replace experiments, which the section's first sentence already said.
11. [minor, too_detailed] methods.tex: "The framework manages train/test splitting at 80/20 and standardizes inputs to zero mean and unit variance and scales outputs internally, ensuring fair comparison across properties with different physical units and magnitudes."
   Reader: Preprocessing details of the random forest fit belong with the appendix that already holds the algorithm, and the trailing "ensuring fair comparison" clause reads as formula.
12. [minor, read_twice] methods.tex: "computational tractability at the dataset scales used here, which are $10^4$--$10^5$ compositions"
   Reader: It is unclear whether this is the size of the training database or of the design spaces, and the design spaces given earlier (9,454 and 331,227 compositions) fall outside the stated range.
13. [minor, overclaim] methods.tex: "though the model captures the broad trends sufficient for comparative strategy evaluation"
   Reader: Sufficiency of an R^2 of 0.77 for the comparison is asserted with no support given in the sentence or nearby.
14. [minor, read_twice] methods.tex: "Under a cut the exploration-first and exploitation-first schedules measure their phases against the resources that remain and never return to an earlier phase."
   Reader: "Measure their phases against the resources that remain" does not say how the quarter and half phases are recomputed after a cut.
