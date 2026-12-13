# Whole-article read of draft v4

Files read, in order: abstract.tex, introduction.tex, methods.tex, 5.1.tex, 5.2.tex, 5.3.tex, 5.4.tex, 5.5.tex, discussion.tex, conclusion.tex (all in paper/drafts/v4/). Comment lines ignored.

Counts: 4 serious, 14 minor.

| Category | Serious | Minor |
|---|---|---|
| 1 Contradictions | 1 | 3 |
| 2 Terms | 0 | 3 |
| 3 Promises not kept | 2 | 2 |
| 4 Repetition | 0 | 3 |
| 6 Abstract and conclusion support | 1 | 3 |

---

## 1. Contradictions between parts

**1.1 (serious) How random allocation assigns points does not match the number the discussion reports for it.**

- methods.tex: "Under random allocation at a stated percentage of exploration, a seeded random number generator assigns the points of each batch to the two acquisition functions at random and without reference to the campaign, so that the stated percentage of the points of a campaign is exploratory on average."
- discussion.tex: "Without a constraint on the refractory alloy problem, the agent gives both points of a batch to exploration in 2.9\% of its decisions, and random allocation at 50\% exploration does so in 32.9\% of its batches (Table~\ref{tab:agent-choices})."

Read as written, the methods sentence says each of the two points is assigned at random at 50%, which makes both points exploratory in 25% of batches. Over 25 seeds of 40 batches, 32.9% is far from 25% and close to one third, which is what drawing one of the three divisions with equal probability would give. The methods do not say which of the two is done, and the discussion's comparison of 2.9% with 32.9% depends on it.

**1.2 (minor) Ngo and co-authors: a rank of thirty-fifth against twelve acquisition functions.**

- introduction.tex: "A fixed acquisition function ranks between first and thirty-fifth depending on the problem, and their LLM does better than random selection."
- discussion.tex: "Ngo and co-authors let an LLM select one of twelve acquisition functions at each iteration from a summary of the optimization state, with a single objective and one point per iteration~\cite{ngo2026adaptive}."

Neither place says what the thirty-five ranked things are, so a reader who meets "twelve" later cannot reconcile it with "thirty-fifth".

**1.3 (minor) The agent against random allocation at 50%: the results limit the statement to campaigns without a constraint, the discussion does not.**

- 5.4.tex: "Without a constraint, the agent and random allocation at 50\% exploration differ distinguishably in one respect only, which is how early hypervolume is gained on one problem."
- discussion.tex: "Our LLM agent does not differ distinguishably from random allocation at 50\% exploration in final hypervolume or in NLPD on any problem (Fig.~\ref{fig:adaptive})."

5.4.tex also reports distinguishable differences under constraints without saying which strategy they belong to ("Final hypervolume differs distinguishably in 3 of the 39 comparisons" and "The NLPD of the strategy is distinguishably higher, which is a less accurate model, in 4 of the 39 comparisons."). The reader cannot tell whether the discussion sentence holds under the constraints.

**1.4 (minor) Whether the optima of the synthetic problem are the peaks, or the peaks are a part of the Pareto front.**

- introduction.tex: "a synthetic problem whose optima are narrow peaks that are difficult to discover"
- 5.3.tex: "The optima of the synthetic problem are narrow peaks"
- methods.tex: "Each peak lies on the Pareto front of the full function, and it accounts for 2 to 25\% of the hypervolume of that front (Eq.~\ref{eq:hypervolume})."
- 5.1.tex (caption): "In the left panel, the peaks stand apart from the rest of the Pareto front."

The methods and the caption say the Pareto front has a part that is not peaks; the introduction and 5.3 say the optima are the peaks.

---

## 2. Terms

**2.1 (minor) "Choose the balance" and "choose the division" are used for the same act.** The methods define the balance as a percentage over a whole campaign and the division as the per-batch decision, and say the strategies choose the division. From 5.4 on, the strategies are said to choose the balance.

- methods.tex: "The third group contains three strategies that choose the division from the campaign state."
- 5.4.tex (title): "Performance of strategies that choose the balance from the campaign state"
- 5.4.tex: "The LLM agent chooses a balance close to 50\% exploration on every problem"
- discussion.tex: "a strategy that chooses the balance from the campaign state can be expected to help"
- conclusion.tex: "Choosing the balance from the campaign state, by fixed rules, by a portfolio method or by an LLM agent"

The abstract and introduction use a third wording for the same group: "strategies that divide each batch using the current data and model" (abstract.tex) and "a decision-maker that adapts during a campaign" (conclusion.tex).

**2.2 (minor) Terms defined in the methods for the test of what the campaign state predicts that the results then replace with other words.**

- methods.tex: "A planted effect is an effect of known size that is added to the data and tied to one feature. The smallest planted effect that the search recovers is its detection limit (Table~\ref{tab:detection})."
- 5.5.tex: "To test this we add an effect of known size to the data, tie it to one feature and run the search again." and "the search recovers every added effect of 0.0055 or more"
- methods.tex: "We call the last three the three named problems."
- 5.5.tex: "on the Fe-Co-Ni, refractory alloy and synthetic problems and on generated problems"

"Planted effect", "detection limit" and "the three named problems" are defined and then not used in the results; 5.5 says "added effect" and lists the problems.

**2.3 (minor) One thing with two names across parts.**

- GP-Hedge: introduction.tex "the portfolio method of Hoffman \etal \cite{hoffman2011portfolio}", methods.tex and 5.4.tex "GP-Hedge", conclusion.tex "a portfolio method". The introduction never gives the name GP-Hedge.
- The second measure of Sinha and co-authors: introduction.tex "the hypervolume of the feasible Pareto front", discussion.tex "the hypervolume of the feasible candidates".
- Their method: introduction.tex "with a bandit and an LLM", discussion.tex "with a bandit algorithm, a method that chooses among options according to the reward each option has earned so far, and with an LLM". The definition arrives in the discussion, after the term was used in the introduction.

---

## 3. Promises not kept, and results that rest on an undescribed method

**3.1 (serious) The upper-confidence-bound explorer appears in the results and discussion and is not in the methods.**

- methods.tex: "We use two acquisition functions." and, for the test of what the campaign state predicts, "Each campaign follows a fixed balance of 0\%, 25\%, 50\%, 75\% or 100\% exploration and uses the surrogate model and the acquisition functions of Section~\ref{sec:bo-framework}."
- 5.5.tex: "With the upper-confidence-bound explorer in its place, the same features predict the effect on hypervolume for the next batch, and no candidate passes for any outcome from four batches later to the end of the campaign (Section~\ref{app:ucb})."
- discussion.tex: "Outside the test of what the campaign state predicts, every campaign uses one exploratory acquisition function, and that test adds only the upper-confidence-bound explorer."

Both later sentences say "the upper-confidence-bound explorer" as if it had been introduced. The methods state that the test uses the two acquisition functions already described and name no third. The word "explorer" is also not used anywhere else.

**3.2 (serious) The results say the strategies are told the remaining element stock; the methods list what the strategies receive and the stock is not in the list.**

- 5.4.tex: "Every strategy that chooses the balance from the campaign state is told of the cut and of the remaining stock, whereas a fixed balance cannot respond to them. Of the conditions we test, a campaign under a constraint is therefore the one that should most favour such a strategy."
- methods.tex: "Every strategy of this group receives the same information about the campaign, including any cut, which is a reduction of the budget or of the time limit announced during a campaign (Section~\ref{sec:experimental-design})."
- methods.tex: "Each call shows the agent the number of evaluations left including any announced cut, the history of past batches with their outcomes, and the batch of each division with its predicted hypervolume gain and its predicted reduction in predictive variance."

The second sentence quoted from 5.4 draws a conclusion ("therefore") from the strategies being told the stock. The methods describe the stock limit only as removing compositions from the candidate pool.

**3.3 (minor) The 39 comparisons with "the fixed balance nearest its own" are a procedure that only the results state.**

- 5.4.tex: "there are 39 comparisons of one of the three strategies with the fixed balance nearest its own"
- abstract.tex: "do not end better than the fixed balance nearest the one they choose"

The methods do not say that each strategy is compared with its nearest fixed balance, nor how "nearest" is decided for a strategy at "between 4\% and 12\%" (5.4.tex), given that methods.tex says "random allocation at 12\% exploration and the exploitation-first schedule are not run under the element stock limits".

**3.4 (minor) Measures and conditions set up in the methods that the results text does not report.**

- methods.tex defines "The coverage of the 90\% interval" as an outcome measure of every campaign. 5.2, 5.3 and 5.4 never give it. Its first value for the main campaigns is in the limitations: discussion.tex "The final models on the Fe-Co-Ni problem are overconfident, with 80 to 84\% of true values inside the 90\% interval (Table~\ref{tab:outcomes-full}), and we have not determined the cause."
- methods.tex describes "A budget and time cut" and the stock limit "level 1.25". 5.4 text and Fig. adaptive show only "the budget cut" and "the element stock limit at level 1.0"; the other two conditions enter only through the count of 39.
- introduction.tex mentions only "a budget cut announced during the campaign and a limit on the stock of each element", with no time cut.

---

## 4. Repetition across parts

**4.1 (minor) The description of the synthetic problem in 5.1 repeats the methods, one sentence word for word.**

- methods.tex: "The standard deviation of a peak is 0.05 in units of composition fraction, which is just under the distance of 0.071 between neighbouring compositions of the composition grid."
- 5.1.tex: "The standard deviation of a peak is 0.05 in units of composition fraction, which is just under the distance of 0.071 between neighbouring compositions of the composition grid."
- methods.tex: "Its response is smooth, unlike the piecewise-constant response of the random forest ground truth models of the two alloy problems (Section~\ref{sec:truth-models})."
- 5.1.tex: "Its response is smooth, whereas the random forest ground truth models of the two alloy problems give a piecewise-constant response."

The component count, step and "two objectives that are both maximized" are also in both.

**4.2 (minor) The summaries of prior work in the introduction are given again in the discussion.**

- introduction.tex: "conclude that an effective strategy is to be mostly greedy and occasionally select a random exploratory solution" / discussion.tex: "that an effective strategy is to be mostly greedy and occasionally select a random exploratory solution"
- introduction.tex: "such portfolios often perform substantially better than the best-performing individual acquisition function and almost never worse" / discussion.tex: "adaptive portfolios of acquisition functions often perform substantially better, and almost never worse, than the best individual acquisition function"
- introduction.tex: "No fixed acquisition function does well on both measures, and their bandit and their LLM stay close to the best fixed choice on both." / discussion.tex: "In their study no fixed acquisition function does well on both the number of feasible candidates found and the hypervolume of the feasible candidates." and "Their adaptive methods stay close to the best fixed choice on both measures"
- introduction.tex: "Their setting has a single objective and one point per iteration" and "their LLM does better than random selection" / discussion.tex: "with a single objective and one point per iteration" and "Their LLM does better than random selection among the acquisition functions."

**4.3 (minor) Sentences that recur across results, discussion and conclusion.**

- 5.2.tex: "A balance of 12\% exploration loses no distinguishable final hypervolume on any of the three problems" / discussion.tex: "A balance of 12\% exploration can be chosen in advance and loses no distinguishable final hypervolume on any of the three problems" / conclusion.tex: "loses no distinguishable final hypervolume on any of the three problems"
- 5.5.tex: "Each of these gains comes from changing a single decision, and they do not limit what a whole sequence of better decisions could gain." / discussion.tex: "The test changes a single decision and continues the campaign, so it does not bound what a whole sequence of better decisions could gain."
- methods.tex: "we also replay the sequence of divisions that the rule-based strategy produced on a different seed, so the replayed strategy explores as often and ignores its own campaign" / 5.4.tex: "Each campaign of this test follows the sequence of decisions that the rule-based strategy made in a campaign from another seed, so the decisions it follows do not respond to its own state."
- The two conditions are stated in full in discussion.tex and again in conclusion.tex.

---

## 5. The argument as a whole

The article asks how a batch multi-objective Bayesian optimization campaign should split its experiments between an acquisition function that optimizes the objectives and one that improves the surrogate model, whether it matters where in the campaign the exploratory experiments fall, and whether a strategy that decides batch by batch from the data and model ends better than a split fixed in advance. It finds that the split moves model accuracy on all three problems and final hypervolume on the two alloy problems, by amounts that differ by problem; that where exploration falls matters by more than about 0.01 only on the synthetic problem, where two exploratory batches at the start help; and that the rule-based strategy, GP-Hedge and the LLM agent end where the nearest fixed split ends, with or without constraints. The last result section then shows that features of the data and model predict the effect of a split one or two batches ahead and not at the end of the campaign, which is offered as the reason the strategies gain nothing. Read in order, 5.2 to 5.3 to 5.4 to 5.5 each follows from the one before, and the opening sentence of 5.4 makes the handover explicit.

Places where I lost the thread: (a) 5.1 opens the Results by describing the problems again, the synthetic one in the same words as the methods, so the results proper start at 5.2; (b) in 5.4 the comparison with "the fixed balance nearest its own" and the claim that strategies are told the remaining stock appear without a method behind them, and the wording moves from "division" to "balance"; (c) in 5.5 the upper-confidence-bound explorer arrives unannounced; (d) in the discussion the two conditions are introduced as a reading of the results "together with the study of Sinha and co-authors" before that study has been described, so the first paragraph asks the reader to accept the conditions and the second supplies their basis; (e) discussion.tex opens with "\subsection{Discussion}", which places it as a subsection of Results while the conclusion is a section.

---

## 6. Abstract or conclusion not supported by the body as stated

**6.1 (serious) The conclusion cites Ngo and co-authors as support for the two conditions; the discussion says their paper cannot be judged on the second condition and draws the conditions from Sinha and co-authors only.**

- conclusion.tex: "Our results and the studies of Sinha and co-authors and of Ngo and co-authors~\cite{sinha2026portfolio,ngo2026adaptive} suggest that a decision-maker that adapts during a campaign helps under two conditions."
- discussion.tex: "We read these results, together with the study of Sinha and co-authors~\cite{sinha2026portfolio}, as suggesting two conditions under which a strategy that chooses the balance from the campaign state can be expected to help."
- discussion.tex: "so the first condition holds more strongly in their setting than in ours, and the second cannot be judged from their paper"

The conclusion also says "helps" where the discussion says "can be expected to help".

**6.2 (minor) "The balance sets both final hypervolume and model accuracy" is stated without limit; 5.2 supports the hypervolume half on the two alloy problems only.**

- abstract.tex: "The balance sets both final hypervolume and the accuracy of the surrogate model, and the tradeoff between the two differs by problem."
- conclusion.tex: "The balance between exploitation and exploration sets both the final hypervolume of a campaign and the accuracy of its surrogate model."
- 5.2.tex: "The balance changes the accuracy of the surrogate model on every problem. On the two alloy problems a balance further toward exploration also lowers final hypervolume" and "on the synthetic problem the fall is not distinguishable" and "the difference between these two values is not distinguishable"

The same unqualified sentence opens 5.4.tex and discussion.tex.

**6.3 (minor) "Do not end better than a nearby fixed balance" leaves out both exceptions that 5.4 reports for NLPD.**

- abstract.tex: "The strategies that use the data and model, the agent included, do not end better than the fixed balance nearest the one they choose."
- conclusion.tex: "does not end better than a nearby fixed balance on these problems"
- 5.4.tex: "The NLPD of the strategy is distinguishably higher, which is a less accurate model, in 4 of the 39 comparisons. It is distinguishably lower only where the nearest fixed balance is exploitation only" and "It gives no gain in NLPD over any nearby fixed balance other than exploitation only."

The body says the strategies do end with a better model where the nearest fixed balance is exploitation only, and with a worse model in 4 of 39 comparisons. The abstract gives only the hypervolume count (3 of 39). discussion.tex has the same gloss: "end where a nearby fixed balance ends".

**6.4 (minor) The recommendation of 12% exploration rests on an NLPD result that no results section states.**

- conclusion.tex: "For a practitioner, a balance of 12\% exploration gives a more accurate surrogate model than exploitation only and loses no distinguishable final hypervolume on any of the three problems (Fig.~\ref{fig:balance})."
- discussion.tex: "The same balance of 12\% exploration gives a distinguishably lower NLPD than exploitation only on all three problems (Fig.~\ref{fig:balance})."
- 5.2.tex gives NLPD at 12% for no problem. On the Fe-Co-Ni problem it gives "NLPD falls from 0.84 at 0\% to 0.62 at 25\%"; on the refractory alloy problem "NLPD falls at each balance as well, from 0.41 at 0\% to $-0.13$ at 100\%", without saying the first step is distinguishable; on the synthetic problem "an NLPD near 21 where every other balance ends below 1".

The hypervolume half of the sentence is stated in 5.2. The NLPD half, and the word "distinguishably", first appear in the discussion.
