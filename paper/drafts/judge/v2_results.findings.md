# What a reader who has not seen the plan reported (30 findings)

1. [contradiction] 5.2.tex: "Mixing the two acquisition functions changes both the final hypervolume of a campaign and the accuracy of its surrogate model on every problem."
   Reader: The same subsection says final hypervolume is indistinguishable from exploitation only at 12% and 25% on the Fe-Co-Ni problem and that the fall on the synthetic problem is not distinguishable, so 'changes both on every problem' disagrees with the text around it.
2. [contradiction] 5.4.tex: "On these problems, choosing the balance from the campaign state does not end better than a nearby fixed balance, with or without a constraint."
   Reader: Three sentences earlier the text says a strategy ends distinguishably higher in final hypervolume in two of the 39 comparisons, and the paragraph before reports a distinguishably higher mean hypervolume over the campaign for the agent, so the flat 'does not end better' disagrees with both.
3. [read_twice] 5.4.tex: "Each campaign in this test replays the sequence of decisions that the rule-based strategy made from another seed, which would end worse if the decisions used the state of their own campaign."
   Reader: It is unclear what 'which' refers to and whose 'own campaign' is meant, so the logic of the test has to be reconstructed on a second reading.
4. [does_not_follow] 5.4.tex: "A strategy could then do better than a fixed balance by choosing the division of each batch from the campaign state"
   Reader: The preceding sentence says only that balance and placement change the outcomes, which does not by itself give a reason why choosing from the campaign state would beat a fixed balance.
5. [contradiction] 5.4.tex: "so on this problem we find no sign that the decisions use information specific to the campaign in which they are made"
   Reader: The rule-based strategy is defined as rules on the campaign's own recent outcomes, so its decisions do use that information; the sentence appears to mean the outcome does not benefit from it, which is a different statement.
6. [does_not_follow] 5.3.tex: "In this sense the two acquisition functions cooperate on the synthetic problem, although the schedule is not tuned, no other length of initial exploration is tested, and the schedule is run only without a constraint."
   Reader: The three caveats after 'although' do not qualify the claim that the functions cooperate, so the two halves of the sentence do not connect, and 'cooperate' is a new word for a result already stated in the sentence before.
7. [read_twice] 5.3.tex: "Under the initial-exploration schedule every peak is therefore evaluated by the optimizing acquisition function, and it evaluates more peaks when its model starts from the two exploratory batches than it does under exploitation only."
   Reader: 'it' and 'its model' can be read as the schedule or the acquisition function, and the sentence that 'therefore' depends on is two sentences back, separated by the exploration-only result.
8. [undefined_term] 5.5.tex: "The candidates of the search are features that a strategy can compute from the campaign state"
   Reader: 'the search' appears here for the first time in the results with no sentence saying what is searched for or how, and the reader meets 'candidates' before knowing what they are candidates for.
9. [overclaim] 5.5.tex: "The counts of zero are therefore not failures to detect effects of these sizes."
   Reader: The detection thresholds quoted are for the end of the campaign and for hypervolume and NLPD only, while the counts of zero also include four and nine batches later and coverage of the 90% interval.
10. [too_detailed] 5.5.tex: "A candidate passes when its correlation with the effect is above the shuffled level in every group of problems, where the shuffled level is the largest correlation the search reaches after the effects are shuffled among the states."
   Reader: The first paragraph of this subsection restates the procedure, the effect, the pass criterion and the shuffled level that the methods already define, so the first result does not arrive until the second paragraph.
11. [read_twice] 5.4.tex: "Over the three problems, with and without constraints (Table~\ref{tab:experiments}), there are 39 comparisons of a strategy with the fixed balance nearest its own (Table~\ref{tab:adaptive-full})."
   Reader: Two table references interrupt the sentence and the reader cannot tell how three problems, three strategies and the constraints add up to 39.
12. [read_twice] 5.3.tex: "Among the placements tested, which are the two schedules at 50\% exploration and the initial-exploration schedule, placement changes final hypervolume by more than about 0.01 only on the synthetic problem."
   Reader: The inserted list delays the verb, and the initial-exploration schedule is compared with strategies at other balances (0% and 12%) although placement is defined at a given balance, so the reader has to work out what is being compared.
13. [read_twice] 5.1.tex: "The refractory alloy problem and Fe-Co-Ni problem design spaces were evaluated using the developed ground truth models to explore the actual Pareto fronts the strategies tried to discover."
   Reader: The noun stack at the start and the two stacked purposes ('to explore ... tried to discover') hide the plain statement that the ground truth models were evaluated on every composition to obtain the true Pareto fronts.
14. [machine_sounding] 5.1.tex: "The optimization problem here is essentially one of locating and refining within a focused, well-connected region of the design space, a characteristic that distinguishes it from the Fe-Co-Ni problem and will bear on interpreting the performance differences between them."
   Reader: 'essentially one of', the trailing 'a characteristic that distinguishes' clause and the promise that it 'will bear on interpreting' read as formula, and the second and third paragraphs of 5.1 have this voice while the rest of the results do not.
15. [overclaim] 5.1.tex: "The optimization problem here involves finding and navigating a fragmented, multi-modal design space substantially larger than the refractory alloy design space, representative of materials systems where the Pareto front is discontinuous and difficult to discover in full."
   Reader: No size is given for either design space, 'multi-modal' is not defined, and 'representative of materials systems' generalises from one data set.
16. [does_not_follow] 5.1.tex: "Despite this uneven coverage, the Pareto-optimal points clustered along specific binary edges and within isolated regions of the ternary interior, with clear discontinuities between groups."
   Reader: 'Despite' sets up a contrast with the uneven training data that the clustering of Pareto points does not provide, and the tense switches to past in the middle of a present-tense description.
17. [filler] 5.1.tex: "In contrast, the Fe-Co-Ni problem looks quite different."
   Reader: It says only that a difference is coming and the following sentences give the difference themselves.
18. [filler] 5.1.tex: "The three problems differ in the size of the design space and in how difficult their optima are to discover."
   Reader: It repeats what the three preceding paragraphs showed, and the sizes it refers to are never stated in this subsection.
19. [machine_sounding] 5.1.tex: "The three objective-space projections in panels d to f reinforce this picture, with every projection showing multiple distinct clusters of Pareto-optimal points rather than a continuous front."
   Reader: 'reinforce this picture' followed by a 'with ... showing ... rather than' clause is a stock construction; the panels simply show several separate clusters.
20. [undefined_term] 5.1.tex: "spans a smooth and nearly linear tradeoff"
   Reader: 'tradeoff' is used here for the relation between two objectives, while the article reserves the word for the tradeoff between hypervolume and model accuracy that 5.2 defines.
21. [repetition] 5.2.tex: "Beyond 50\%, each step to the next balance costs more final hypervolume and gains less model accuracy than the step before it."
   Reader: The next two sentences state the same thing step by step (50% to 75%, then 75% to 100% 'by a larger amount', NLPD unchanged), so the summary and the detail say it twice.
22. [repetition] 5.3.tex: "These peaks are difficult to discover."
   Reader: Section 5.1 already says the synthetic problem is included as a problem whose optima are difficult to discover, and the next sentence gives the number that shows it.
23. [repetition] 5.2.tex: "A lower NLPD is a more accurate model, so on this problem model accuracy is gained as hypervolume is lost along the whole curve."
   Reader: The first clause repeats the methods definition and the rest restates the two preceding sentences, which already said that hypervolume and NLPD both fall at each balance.
24. [read_twice] 5.4.tex: "A strategy that chooses the balance from the campaign state is given each of these changes, whereas a fixed balance cannot respond to them."
   Reader: 'is given each of these changes' has to be re-read to see that it means the strategy is told of the cut or the remaining stock.
25. [read_twice] 5.4.tex: "Under a budget cut and under an element stock limit, the curve of fixed balances on the two alloy problems is lower in final hypervolume at every balance up to 75\% exploration"
   Reader: The sentence does not say lower than what; the comparison with the curve without a constraint only becomes clear from the caption.
26. [filler] 5.4.tex: "which includes no exploration"
   Reader: Exploitation only is a defined term, and the clause restates its definition without saying why it matters for the NLPD comparison.
27. [read_twice] 5.3.tex: "The mean number of peaks evaluated per run is 0.72 for runs that begin with these two batches and 0.32 for exploitation only, and this difference is distinguishable."
   Reader: 'runs that begin with these two batches' is an indirect way of naming the initial-exploration schedule, and 'run' replaces 'campaign' used elsewhere, so the reader checks whether a different set of campaigns is meant.
28. [undefined_term] 5.3.tex: "the schedule is run only without a constraint"
   Reader: 'constraint' is used here as a collective word before the budget cut, the budget and time cut and the element stock limit are mentioned in the results, and it is not among the terms the methods are listed as defining.
29. [read_twice] 5.4.tex: "none lies above and to the right of it, where a better outcome than a fixed balance gives would lie"
   Reader: The word order of 'a better outcome than a fixed balance gives would lie' forces a second reading in an already long caption.
30. [machine_sounding] 5.5.tex: "The search so far uses one exploratory acquisition function."
   Reader: 'so far' narrates the order of the text instead of stating that the results above use integrated variance reduction and the next one uses the upper-confidence-bound explorer.
