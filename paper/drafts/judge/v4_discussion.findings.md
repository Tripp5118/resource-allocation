# Reader findings on v4 (13)

1. [serious, does_not_follow] discussion.tex: "Their adaptive methods stay close to the best fixed choice on both measures, and their bandit algorithm and their LLM perform alike."
   Reader: The paragraph presents this study as the case where adaptive choice helps, yet this sentence reports the same outcome as this paper's own (adaptive ends near a fixed choice), and the fact that separates the two cases, that the best fixed choice changes from problem to problem, arrives only two sentences later as an aside.
2. [minor, read_twice] discussion.tex: "In their study no fixed acquisition function does well on both the number of feasible candidates found and the hypervolume of the feasible candidates."
   Reader: The next sentence but one speaks of 'the best fixed choice on both measures', which seems to disagree with this until the reader works out that it means the best for each measure separately.
3. [minor, undefined_term] discussion.tex: "We read these results, together with the study of Sinha and co-authors~\cite{sinha2026portfolio}, as suggesting two conditions under which a strategy that chooses the balance from the campaign state can be expected to help."
   Reader: The study is leaned on here before the reader has been told what it did or found, which comes only in the next paragraph.
4. [minor, overclaim] discussion.tex: "The balance between exploitation and exploration sets both the final hypervolume of a campaign and the accuracy of its surrogate model (Fig.~\ref{fig:balance})."
   Reader: 'Sets' is stronger than the results, which report no distinguishable change in final hypervolume at 12% on any problem and none across the whole range on the synthetic problem.
5. [minor, repetition] discussion.tex: "This is consistent with the test of what the campaign state predicts, which finds no feature that indicates the better division for the end of the campaign."
   Reader: The same result is already stated twice in the first paragraph and again in the limitations paragraph, each time with the same 'is consistent with' construction.
6. [minor, does_not_follow] discussion.tex: "The agent chooses the division with one point from each acquisition function in 86.5\% of its 11,232 decisions."
   Reader: The preceding sentence about the instructions giving no rule for weighing the two outcomes is evidently meant to explain this behaviour, but the link is never stated and the reader has to supply it.
7. [minor, overclaim] discussion.tex: "A choice repeated in 86.5\% of decisions cannot depend much on the campaign state."
   Reader: The remaining 13.5% of decisions could depend on the state entirely, so 'cannot' is stronger than the count supports.
8. [minor, read_twice] discussion.tex: "The agent gives both points of a batch to exploration in 6.0\% of its decisions, and random allocation at 50\% exploration does so in 32.9\% of its batches."
   Reader: A reader who takes the methods definition to mean each point is assigned independently expects 25% here and stops at 32.9% with no explanation.
9. [minor, read_twice] discussion.tex: "Our problems have two or three objectives, we evaluate batches of two points, and a decision chooses among three divisions of a batch where theirs chooses among three to twelve acquisition functions."
   Reader: 'Theirs' meant Hoffman alone in the sentence before and here covers both Hoffman and Ngo, so the reader has to work out which study has three and which has twelve.
10. [minor, overclaim] discussion.tex: "The same balance of 12\% exploration gives a distinguishably lower NLPD than exploitation only on all three problems (Fig.~\ref{fig:balance})."
   Reader: The results section never gives the NLPD at 12% nor says the difference from exploitation only is distinguishable, so the reader meets this as a new result with nothing earlier to check it against.
11. [minor, does_not_follow] discussion.tex: "When an accurate surrogate model is one of the things a campaign is meant to deliver, the balance is a choice that the person who runs the campaign makes before it starts, and Fig.~\ref{fig:balance} shows what each balance gives on our problems."
   Reader: The main clause holds whether or not model accuracy is a goal, so the opening 'when' clause does not lead to it and the point of the sentence is unclear on first reading.
12. [minor, read_twice] discussion.tex: "Outside the test of what the campaign state predicts, every campaign uses one exploratory acquisition function, and that test adds only the upper-confidence-bound explorer."
   Reader: The limitation, that only two exploratory acquisition functions were tried, is wrapped in an exception-first construction that has to be unpicked.
13. [minor, read_twice] discussion.tex: "Ngo and co-authors measure performance over the whole run and report no measure of model accuracy."
   Reader: 'Over the whole run' does not say what is measured, so the contrast with reading outcomes at the end of the campaign is left vague.
