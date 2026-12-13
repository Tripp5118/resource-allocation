# What a reader who has not seen the plan reported (12 findings)

1. [minor, machine_sounding] 5.1.tex: "The optimization problem here is one of locating and refining within a focused, well-connected region of the design space."
   Reader: A summarising flourish in abstract wording ("one of locating and refining", "focused, well-connected") that restates the paragraph and reads differently from the plain sentences of 5.2 to 5.5.
2. [minor, repetition] 5.1.tex: "On this problem a strategy has to find a Pareto front that is divided into several separate groups of compositions."
   Reader: The two sentences before it already say the Pareto-optimal points form isolated groups and several separate clusters.
3. [minor, read_twice] 5.2.tex: "The balance changes the accuracy of the surrogate model on every problem, and it changes final hypervolume beyond a balance that depends on the problem."
   Reader: "Balance" is both subject and threshold in one sentence, and the second clause sits uneasily with the synthetic problem, where the same paragraph says the fall in final hypervolume is not distinguishable at all.
4. [minor, read_twice] 5.3.tex: "These optima are difficult to discover, since under exploitation only about a quarter of campaigns evaluate a peak"
   Reader: "only" can attach to "exploitation only" or to "only about a quarter", so the sentence has to be parsed twice.
5. [minor, does_not_follow] 5.3.tex: "In this sense the two acquisition functions cooperate on the synthetic problem."
   Reader: "In this sense" points back past the intervening sentence about exploration only, and "cooperate" is a figure of speech whose meaning the reader has to assemble from three earlier sentences.
6. [minor, overclaim] 5.3.tex: "Among the placements tested, placement changes final hypervolume by more than about 0.01 only on the synthetic problem."
   Reader: Placement is defined at a given balance, but the synthetic result compares the initial-exploration schedule at 5% with exploitation only at 0% and random allocation at 12%, so the difference is not shown to be due to placement alone.
7. [minor, contradiction] 5.3.tex: "The exploration-first schedule gains its hypervolume later, and its line lies below the other two through the middle of the campaign before it meets them at the end."
   Reader: Two sentences earlier the text says the two schedules differ distinguishably in final hypervolume on the refractory alloy problem, in favour of exploration-first, which does not fit lines that simply meet at the end.
8. [minor, repetition] 5.4.tex: "On this problem, the outcomes of the rule-based strategy gain nothing from the decisions having been made in response to their own campaign."
   Reader: It restates the preceding sentence, and "gain nothing" is stronger than the "does not differ distinguishably" that sentence reports.
9. [minor, read_twice] 5.4.tex: "in each of the 13 combinations of problem and constraint that we run, which gives 39 comparisons"
   Reader: The reader cannot tell from this subsection how three problems and the named constraints make 13, or whether the campaigns without a constraint are counted.
10. [minor, does_not_follow] 5.4.tex: "On these problems, choosing the balance from the campaign state gives no gain in final hypervolume or in NLPD over a nearby fixed balance beyond what chance gives."
   Reader: The chance argument was made for the 3 hypervolume differences only; the NLPD differences were explained by the comparison being against exploitation only, not by chance, and their number is not given.
11. [minor, contradiction] 5.5.tex: "For these two outcomes at the end of the campaign, a count of zero is therefore not a failure to detect an effect of these sizes."
   Reader: For NLPD the text reports "at most one candidate passes" and the caption says "none or one", so the reader is not told whether the NLPD count at the end of the campaign is in fact zero.
12. [minor, undefined_term] 5.5.tex: "Predictability of the effect of an allocation decision from the campaign state"
   Reader: The heading says "allocation decision" where the defined term, used throughout the body, is "division of a batch" ("effect of a division").
