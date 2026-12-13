# Reader findings on v6 (13)

1. [serious, read_twice] 5.4.tex: "under the element stock limit the candidate pool of every adaptive strategy holds only compositions that the remaining stock allows, whereas a fixed balance cannot respond to either"
   Reader: This reads as if only the adaptive strategies have a stock-restricted pool, yet two sentences later the fixed-balance campaigns also end early when the stock runs out, so the reader cannot tell what advantage the adaptive strategies have under the stock limit, which is the premise of the next sentence.
2. [minor, read_twice] 5.1.tex: "The refractory alloy problem is focused on a relatively small contiguous cluster within the septenary simplex."
   Reader: A problem being "focused on" a cluster does not say what occupies the cluster (the training data, the design space, or the Pareto set) until the next sentence.
3. [minor, read_twice] 5.3.tex: "The exploration-first schedule gains its hypervolume later, and its line lies below the other two through the middle of the campaign."
   Reader: The sentence follows one about the synthetic problem and does not say which problem it describes, while the caption speaks of the lines separating mid-campaign on the alloy problems.
4. [minor, repetition] 5.3.tex: "and on the synthetic problem the schedule ends above both in final hypervolume"
   Reader: The first sentence of the same paragraph already gave this result with its numbers.
5. [minor, filler] 5.3.tex: "These optima are difficult to discover."
   Reader: Section 5.1 already said this in almost the same words, and the quarter-of-campaigns figure in the next sentence makes the point by itself.
6. [minor, filler] 5.3.tex: "We say that the two acquisition functions cooperate on the synthetic problem because EHVI evaluates more peaks when its model is first built from exploratory points."
   Reader: It introduces the word "cooperate" as a term that is never used again, and the fact it restates was given two sentences earlier.
7. [minor, does_not_follow] 5.4.tex: "On the Fe-Co-Ni problem, exploitation only ends at a final hypervolume of 0.859 without a constraint, 0.801 under the budget cut and 0.826 under the element stock limit."
   Reader: These numbers support the earlier sentence about the lowered curve of fixed balances but arrive after the sentence about the markers, so they interrupt the move to the 39 comparisons.
8. [minor, undefined_term] 5.5.tex: "in each of three groups of problems"
   Reader: The three groups are not named here, so the reader cannot tell what a feature has to pass without going to the appendix.
9. [minor, read_twice] 5.5.tex: "We compare it with the best constant division, which is the single division with the best mean outcome on a problem when it is played at every state."
   Reader: It is unclear whether "played at every state" means the same division replayed once at each saved state or used for the whole campaign, and the comparison that follows depends on which.
10. [minor, read_twice] discussion.tex: "We read these results, together with the study of Sinha and co-authors~\cite{sinha2026portfolio}, as suggesting two conditions under which an adaptive strategy can be expected to help."
   Reader: The two conditions rest on a study that is not described until the next paragraph, so the reader has to take the inference on trust and come back to it.
11. [minor, does_not_follow] discussion.tex: "This is consistent with the test of what the campaign state predicts, which finds no feature that indicates the better division for the end of the campaign."
   Reader: That the agent repeats one choice and that no feature predicts the better division are separate facts, and the sentence does not say why one bears on the other.
12. [minor, overclaim] discussion.tex: "The adaptive strategies end where a nearby fixed balance ends"
   Reader: Section 5.4 reports the adaptive strategy with a distinguishably worse NLPD in 4 of 39 comparisons and a better one against exploitation only, so "end where" (and "gain nothing" at the start of 5.5) is flatter than the result stated.
13. [minor, overclaim] conclusion.tex: "suggest that a decision-maker that adapts during a campaign helps under two conditions"
   Reader: The discussion says only that an adaptive strategy "can be expected to help" on the basis of one outside study, and the conclusion both hardens this to "helps" and replaces "adaptive strategy" with the new word "decision-maker".
