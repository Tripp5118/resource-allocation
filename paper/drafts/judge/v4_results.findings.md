# Reader findings on v4 (13)

1. [serious, read_twice] 5.3.tex: "This difference is not distinguishable on the Fe-Co-Ni problem, and on the refractory alloy problem it is distinguishable and favours the exploration-first schedule."
   Reader: "This difference" follows a clause saying the two schedules are indistinguishable in NLPD, so it first reads as contradicting that clause; only on rereading is it clear that it means the 0.01 difference in final hypervolume.
2. [minor, read_twice] 5.3.tex: "The exploration-first schedule gains its hypervolume later, and its line lies below the other two through the middle of the campaign."
   Reader: The sentence follows one about the synthetic problem but does not say which problem it describes, while the caption attributes the mid-campaign separation to the two alloy problems.
3. [minor, repetition] 5.3.tex: "and on the synthetic problem the schedule ends above both in final hypervolume"
   Reader: The first sentence of the same paragraph already states that the schedule ends above exploitation only and above random allocation at 12% exploration, with the numbers.
4. [minor, filler] 5.3.tex: "We say that the two acquisition functions cooperate on the synthetic problem"
   Reader: The sentence introduces the label "cooperate", which is not used again in these subsections, and its because-clause repeats the peak counts given two sentences earlier.
5. [minor, read_twice] 5.1.tex: "The standard deviation of a peak is 0.05 in units of composition fraction, which is just under the distance of 0.071 between neighbouring compositions of the composition grid."
   Reader: Two sentences earlier the grid step is given as 5%, so a neighbour distance of 0.071 looks inconsistent until the reader works out that it is the distance when two components change by 0.05 each.
6. [minor, read_twice] 5.1.tex: "The refractory alloy problem is focused on a relatively small contiguous cluster within the septenary simplex."
   Reader: A problem being "focused on" a cluster is unclear until the next sentence shows that it is the training data and the Pareto-optimal compositions that occupy the cluster.
7. [minor, overclaim] 5.4.tex: "The balance sets the final hypervolume and the NLPD of a campaign"
   Reader: Section 5.2 shows that the balance changes these outcomes, with several steps not distinguishable, and the same sentence goes on to say that placement changes them too, so "sets" is too strong.
8. [minor, read_twice] 5.4.tex: "asks whether the outcomes of the rule-based strategy depend on its decisions being made in response to the campaign they are applied in"
   Reader: The nested phrasing "decisions being made in response to the campaign they are applied in" is only understandable after the next sentence describes the replay from another seed.
9. [minor, read_twice] 5.4.tex: "there are 39 comparisons of one of the three strategies with the fixed balance nearest its own"
   Reader: The reader cannot reconstruct 39 from the text, because the constraints and levels counted are not listed and the budget and time cut is introduced at the start of the paragraph and never reported.
10. [minor, repetition] 5.4.tex: "It gives no gain in NLPD over any nearby fixed balance other than exploitation only."
   Reader: Two sentences earlier the paragraph already says that NLPD is distinguishably lower only where the nearest fixed balance is exploitation only.
11. [minor, overclaim] 5.5.tex: "The features that pass measure how much hypervolume the optimizing acquisition function expects to gain"
   Reader: The next sentence says 22,668 of 41,945 candidates pass, and it is hard to accept that all of them measure this one quantity without a qualifier such as "the strongest of".
12. [minor, undefined_term] 5.5.tex: "A continuation also depends on its random numbers"
   Reader: The text does not say which random numbers a continuation uses, yet the phrase "random numbers alone" then carries the whole comparison in the paragraph and in the caption.
13. [minor, read_twice] 5.5.tex: "For the next batch, the campaign state predicts the effect on hypervolume of giving one point of the batch to exploration in place of none."
   Reader: "For the next batch" can mean either the batch whose division is chosen or the time at which hypervolume is measured, and the second meaning only becomes clear from the later counts at two and four batches.
