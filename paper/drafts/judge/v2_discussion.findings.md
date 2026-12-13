# What a reader who has not seen the plan reported (30 findings)

1. [does_not_follow] discussion.tex: "The second condition holds because, as they state, the hypervolume of the feasible candidates cannot grow until feasible points have been found, and whether feasible points have been found is known at every step."
   Reader: The second condition was defined as a signal about the end of the campaign, and this sentence describes something known about the present step, so the reader cannot see how it meets the condition as stated.
2. [read_twice] discussion.tex: "The second condition is that the campaign state carries a signal about the end of the campaign, and that the decision-maker can act on this signal at each step."
   Reader: "A signal about the end of the campaign" is not a phrase the results used (they speak of features that predict the effect of a division), so the reader has to work out what it refers to.
3. [undefined_term] discussion.tex: "point to two conditions under which a decision-maker that adapts during a campaign can be expected to help."
   Reader: "Decision-maker that adapts during a campaign" is a new name for what the results call a strategy that chooses the balance from the campaign state, and the reader cannot tell whether it means the same thing.
4. [contradiction] discussion.tex: "The one distinguishable difference between the agent and random allocation at 50\% exploration is that the agent gains hypervolume earlier on the refractory alloy problem (Table~\ref{tab:adaptive-full})."
   Reader: Section 5.7 reports the LLM agent distinguishably worse in NLPD than the fixed balance nearest its own under the budget and time cut on the Fe-Co-Ni problem, so "the one" difference is true only for campaigns without a constraint, which the sentence does not say.
5. [does_not_follow] discussion.tex: "We do not claim that this explains the earlier gain."
   Reader: The sentence before it is offered only as a possible explanation of the earlier gain, so disclaiming it leaves the reader unsure why the 6.0% figure was reported.
6. [read_twice] discussion.tex: "A batch with both points exploratory contains no point chosen by the optimizing acquisition function, and the agent chooses that division in 6.0\% of its decisions, less often than random allocation at 50\% exploration produces it."
   Reader: The first clause restates the definition of the division, and the comparison gives no figure for how often random allocation produces it, so the reader must compute it to see the point.
7. [read_twice] discussion.tex: "When the surrogate model is itself a product of the campaign, the balance is therefore a choice that the person who runs the campaign makes before it starts, from a curve like the one in Fig.~\ref{fig:balance}."
   Reader: "The surrogate model is itself a product of the campaign" can be read as "the model is fitted during the campaign" (always true) or "the model is one of the things the campaign is meant to deliver", and the sentence only makes sense under the second reading.
8. [overclaim] discussion.tex: "It is the same answer at nearly every campaign state, so it is not a use of the campaign state, which is consistent with the second condition not holding in our tests."
   Reader: The figure given is 86.5% of decisions, which is not "nearly every" state, and the remaining 13.5% are not examined before the text concludes the agent does not use the state.
9. [overclaim] conclusion.tex: "We expect a decision-maker that adapts during a campaign to help only under two conditions."
   Reader: The discussion says the results and two other studies "point to" the two conditions, and "only" in the conclusion turns that into a necessary requirement that three problems and two comparisons do not establish.
10. [read_twice] discussion.tex: "In their results a fixed acquisition function takes a rank between first and thirty-fifth depending on the problem, so the first condition holds more strongly in their setting than in ours."
   Reader: The sentence before says there are twelve acquisition functions, so a rank of thirty-fifth is unexplained.
11. [read_twice] discussion.tex: "On our problems the first condition holds weakly."
   Reader: The condition was stated as yes or no (the right balance is not known beforehand), so the reader has to guess what holding weakly, and later "more strongly", means.
12. [read_twice] discussion.tex: "Features of the campaign state predict the hypervolume lost in the next batch when one point is given to exploration, and at the end of the campaign no more features pass than chance gives (Fig.~\ref{fig:predict})."
   Reader: The two halves are a contrast joined by "and", and the second half switches from "predict" to "pass" without saying what is being predicted at the end of the campaign.
13. [read_twice] conclusion.tex: "Features predict the effect of a decision on the hypervolume of the next batch, and at the end of the campaign no more of them predict it than chance gives."
   Reader: "It" grammatically refers to the effect on the hypervolume of the next batch, but the intended meaning is the effect on final hypervolume.
14. [undefined_term] discussion.tex: "In their study no fixed acquisition function does well on both the number of feasible candidates found and the hypervolume of the feasible candidates."
   Reader: "Feasible" is used without saying what constraint the candidates in that study must satisfy, and feasibility is not a notion in this paper's own problems.
15. [read_twice] discussion.tex: "The best fixed choice differs by problem, and two fixed choices find no feasible alloy in their alloy study."
   Reader: "In their alloy study" inside a sentence about "their study" suggests a second study or a part of the first, and the text does not say which.
16. [does_not_follow] discussion.tex: "Their bandit algorithm and their LLM perform alike."
   Reader: It comes after the argument about the two conditions has ended and is not connected to it or to the next paragraph.
17. [read_twice] discussion.tex: "Ngo and co-authors measure performance over the whole run and report no measure of model accuracy, and our outcomes are read at the end of the campaign."
   Reader: The sentence states a contrast with "and", and it leaves the model-accuracy half of the contrast unstated for this paper.
18. [overclaim] discussion.tex: "Our final hypervolume at a balance of 12\% exploration agrees with this conclusion on problems with two or three objectives."
   Reader: The cited conclusion includes that the result is not sensitive to how often exploration occurs, while section 5.3 reports a distinguishable loss at 25% on the refractory alloy problem, so only part of the conclusion is agreed with.
19. [does_not_follow] discussion.tex: "The final models on the Fe-Co-Ni problem are overconfident, with 80 to 84\% of true values inside the 90\% interval, and we do not claim that the piecewise constant response is the cause."
   Reader: The preceding sentence sets up the piecewise constant response as the wrong match for the model, and this one reports overconfidence then withdraws the link, so the reader cannot tell what the two sentences together are meant to say.
20. [undefined_term] discussion.tex: "The ground truth models of the two alloy problems are random forests, so their response is piecewise constant, and a Gaussian process with a smooth kernel is not the right model for such a response."
   Reader: "Ground truth models" is not among the terms the methods are listed as defining and has not appeared in the results.
21. [filler] discussion.tex: "The features in that test come from a defined set (Table~\ref{tab:features})."
   Reader: "A defined set" says nothing about the limitation intended, which is presumably that features outside the set were not searched.
22. [machine_sounding] discussion.tex: "Every campaign uses batches of two points."
   Reader: The limitations paragraph is a run of short unconnected statements of this kind, none saying what the limit means for the conclusions, which reads as a checklist.
23. [repetition] discussion.tex: "The strategies we test that choose the balance from the campaign state do not end better than a nearby fixed balance."
   Reader: The same result is stated in the first paragraph of the discussion and again for GP-Hedge in the third.
24. [repetition] discussion.tex: "In our tests GP-Hedge ends where a nearby fixed balance ends."
   Reader: It repeats, in the same words, the sentence of the first paragraph that names GP-Hedge among the three strategies.
25. [undefined_term] discussion.tex: "The first condition is that the right balance, or the right order of exploration and exploitation, is not known before the campaign starts."
   Reader: "Order" is used where the paper's defined term is "placement", and the reader cannot tell whether a different thing is meant.
26. [read_twice] discussion.tex: "The second condition does not hold among the features we search."
   Reader: A condition about a decision-maker cannot hold "among features", so the reader has to rebuild the sentence as "none of the features we search carries such a signal".
27. [overclaim] discussion.tex: "Taking one point for each outcome is a reasonable answer to instructions that name two outcomes without a weighting."
   Reader: It attributes a motive to the agent's choice that no reported result supports.
28. [machine_sounding] conclusion.tex: "A practitioner can take two things from these results."
   Reader: It is a signpost sentence that announces a list instead of stating the first item.
29. [read_twice] conclusion.tex: "The balance can also be chosen before the campaign, from the final hypervolume and model accuracy that each balance gives, according to how much the model is worth after the campaign ends."
   Reader: Three stacked qualifiers hide the point, and what each balance gives is only known after campaigns have been run, which the sentence does not address.
30. [overclaim] discussion.tex: "and the test of what the campaign state predicts gives a reason."
   Reader: A search that finds no passing feature within a defined set is presented as the reason the strategies do not do better, where the results support only that it is consistent with it.
