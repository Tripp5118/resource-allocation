# Reader report on paper/drafts/proof/5.3.tex

Read: paper/drafts/packet/names.md and paper/drafts/proof/5.3.tex, nothing else.

## Serious findings (1)

1. Quote: "Among the placements we tested, placement changes final hypervolume by more than about 0.01 only on the synthetic problem."
   Kind: does_not_follow
   Why: The first paragraph defines placement as where exploration falls "at a given balance", but the only synthetic-problem comparison in the text is between three different balances (5%, 0% and 12%), and the text never says how the two 50% schedules compare on the synthetic problem, so the reader cannot tell which comparison supports "only on the synthetic problem" or whether the 0.165 and 0.099 differences are effects of placement or of balance.

## Minor findings (12)

1. Quote: "The order of the two acquisition functions does change when hypervolume is gained."
   Kind: read_twice
   Why: "change when hypervolume is gained" first reads as "the order changes at the moment hypervolume is gained"; the intended meaning (the order changes the timing of the gain) only arrives with the next sentence, and "order of the two acquisition functions" is a new phrase for what the paragraph has called placement.

2. Quote: "The placement of exploration is where in a campaign the exploratory experiments fall at a given balance between exploitation and exploration."
   Kind: repetition
   Why: The methods already define placement in the same words, so the subsection opens by restating a definition.

3. Quote: "The difference in final hypervolume is not distinguishable on the Fe-Co-Ni problem and is distinguishable on the refractory alloy problem."
   Kind: read_twice
   Why: The sentence before treats the two alloy problems as one result ("with the exploration-first schedule higher"), and this one then splits them, so the reader goes back to work out what "higher" meant on the Fe-Co-Ni problem.

4. Quote: "Neither schedule differs from random allocation at 50\% exploration by more than about 0.01 in final hypervolume on either alloy problem."
   Kind: read_twice
   Why: "Neither ... by more than ... on either" stacks three qualifiers that have to be unpicked to get "both schedules are within 0.01 of random allocation on both problems".

5. Quote: "On the two alloy problems the same schedule ends indistinguishable from exploitation only in final hypervolume, and its NLPD is lower."
   Kind: read_twice
   Why: "from exploitation only in final hypervolume" first parses as "only in final hypervolume", and "ends indistinguishable" departs from the wording "do not differ distinguishably" used elsewhere.

6. Quote: "The optima of the synthetic problem are difficult to discover."
   Kind: repetition
   Why: This restates the methods definition of the synthetic problem and does not connect to the sentence that ends the previous paragraph, so the paragraph starts without saying why peaks are now the subject.

7. Quote: "Under exploitation only a campaign evaluates a peak in about a quarter of the 25 runs."
   Kind: read_twice
   Why: "exploitation only a campaign" has no comma and misparses, "a campaign ... in a quarter of the runs" uses two words for the same thing, and the figure (a quarter of runs) is in different units from the "0.32" peaks per run given two sentences later for the same strategy, which at first looks like a disagreement.

8. Quote: "Campaigns that begin with these two batches go on to evaluate 0.72 peaks per run"
   Kind: read_twice
   Why: The initial-exploration schedule is described by a paraphrase instead of its name, so the reader checks whether a different set of campaigns is meant.

9. Quote: "and exploration only evaluates the fewest, 0.20 peaks per run"
   Kind: does_not_follow
   Why: A third strategy is appended to a sentence comparing two others, "exploration only evaluates" misparses as "only evaluates", and "the fewest" does not say among which strategies.

10. Quote: "when its first model is fitted to exploratory points"
    Kind: undefined_term
    Why: "its first model" is not a term from the methods, and the reader has to infer that it means the model fitted after the two opening exploratory batches.

11. Quote: "In this sense the two acquisition functions cooperate on the synthetic problem"
    Kind: machine_sounding
    Why: "In this sense ... cooperate" is a figurative summary of what the previous sentence already stated plainly, and it gives acquisition functions a human behaviour.

12. Quote: "ran only without a constraint"
    Kind: undefined_term
    Why: No constraint has been mentioned in this subsection, and the methods terms are "element stock limit" and "budget cut", so the reader does not know which constraint is meant.

## Paragraph points

- 5.3-P1: At a balance of 50% exploration on the two alloy problems, putting exploration first, last or at random changes final hypervolume by no more than about 0.01 and does not change NLPD; it only changes how early hypervolume is gained. Clear on one reading, except the sentence "The order of the two acquisition functions does change when hypervolume is gained."

- 5.3-P2: Two opening exploratory batches (a balance of 5%) raise final hypervolume well above exploitation only and above random allocation at 12% exploration on the synthetic problem, while on the alloy problems they lower NLPD and leave final hypervolume unchanged. The numbers were clear on one reading; the closing sentence that attributes this to placement was not (serious finding 1).

- 5.3-P3: On the synthetic problem the opening exploratory batches evaluate no peak themselves, but the optimizing acquisition function that follows them evaluates more peaks than it does under exploitation only. Clear on one reading up to the last sentence, which needed a second reading for "cooperate" and for the three caveats attached to it.
