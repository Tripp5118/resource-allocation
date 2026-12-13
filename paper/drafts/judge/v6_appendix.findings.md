# Reader findings on v6 (13)

1. [serious, contradiction] appendix.tex: "combines pairs of these 884 features by product, ratio, sum and difference into 41{,}945 candidates"
   Reader: All pairs of 884 features under four operations would give well over a million candidates, and 41,945 is not even a multiple of four, so the stated procedure cannot produce the stated count and the reader cannot tell which pairs were actually searched.
2. [minor, contradiction] appendix.tex: "The search also uses the history of each base feature, which is its values one and two iterations earlier, its change over one and over four iterations, its running mean, its distance from that mean, and an exponentially weighted mean."
   Reader: This lists seven history quantities per base feature, which gives 798 for 114 features or 777 for 111, not the 770 history features stated in the next subsection.
3. [minor, read_twice] appendix.tex: "the rule-based strategy ends with a final hypervolume and an NLPD indistinguishable from its own (Table~\ref{tab:outcomes-full}), so its outcomes gain nothing from its decisions having been made in response to their own campaign."
   Reader: "Its own" does not say what is being compared with what (the replayed run against the ordinary run), and the closing clause stacks three possessives before the point arrives.
4. [minor, read_twice] appendix.tex: "From their spread we compute the expected largest of three such continuations, which is what choosing the best of three divisions would appear to gain if the divisions did not differ."
   Reader: The sentence before says the division is continued twice, so the jump to the largest of three continuations has to be worked out by the reader.
5. [minor, undefined_term] appendix.tex: "The shuffled level is the largest correlation the search reaches after the effects are shuffled among the states of each problem."
   Reader: "The effects" is used here without saying what an effect is; the only description, the effect of giving one point of a batch to exploration, comes in the next subsection.
6. [minor, does_not_follow] appendix.tex: "A ground truth built from these three models has 289 compositions on its Pareto front, and the ground truth model used in this article has 1{,}120."
   Reader: The two Pareto-front counts are added at the end of a caption about R^2 with no statement of what the reader should take from the difference.
7. [minor, read_twice] appendix.tex: "The absence of passing candidates there is not a failure to detect effects of these sizes."
   Reader: The double negative hides the intended statement that an effect of these sizes would have been found had it existed.
8. [minor, repetition] appendix.tex: "More mutual information therefore goes with a less accurate model."
   Reader: It restates the positive correlation with NLPD given in the sentence before.
9. [minor, undefined_term] appendix.tex: "Its outcomes do not separate from those of the other strategies."
   Reader: "Do not separate" replaces the "distinguishably" wording used everywhere else, and no table or figure is cited, so the reader cannot tell whether the same test is meant.
10. [minor, undefined_term] appendix.tex: "A decision rule built from the features that predict the next-batch loss of hypervolume gives points to exploration when these features predict that the loss is small."
   Reader: The quantity called "the next-batch effect on hypervolume" in the paragraph above is here called a "loss" without saying they are the same thing or that the effect is negative.
11. [minor, read_twice] appendix.tex: "Random allocation at 25\% exploration ends there with a higher mean final hypervolume and a lower mean NLPD than joint entropy search used alone, 0.962 and 0.126."
   Reader: "There" has to be traced back to the refractory alloy problem, and the two trailing numbers have to be matched by the reader to hypervolume and NLPD.
12. [minor, undefined_term] appendix.tex: "Refit the multi-output RFR"
   Reader: The abbreviation RFR is not expanded anywhere in the appendix, and the tables and text beside it say "random forest".
13. [minor, read_twice] appendix.tex: "For hardness $R^2$ is negative, so for compositions it has not seen the forest predicts hardness no better than a constant does."
   Reader: The fronted phrase "for compositions it has not seen" delays the subject, and a negative R^2 means worse than a constant, not "no better".
