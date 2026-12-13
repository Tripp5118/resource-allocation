# What a reader who has not seen the plan reported (13 findings)

1. [serious, contradiction] discussion.tex: "These results, together with two studies~\cite{sinha2026portfolio,ngo2026adaptive}, point to two conditions under which a decision-maker that adapts during a campaign can be expected to help."
   Reader: The paragraph on Ngo and co-authors checks only the first condition for their study and ends with "We do not know which of these differences explains the different results", so the reader is told both that the two studies support the two conditions and that the difference from them is unexplained.
2. [minor, does_not_follow] discussion.tex: "Whether feasible points have been found is known at every step, so the campaign state indicates what limits the final hypervolume of the feasible candidates."
   Reader: The second condition was stated as the state indicating which decision improves the end of the campaign and the decision-maker being able to act on it, and this sentence shows something looser (what limits hypervolume) and says nothing about acting on it.
3. [minor, read_twice] discussion.tex: "Our setting differs from that of both studies."
   Reader: "Both studies" here means Ngo and Hoffman, but the "two studies" named in the first paragraph are Sinha and Ngo, so the reader has to work out which pair is meant.
4. [minor, overclaim] discussion.tex: "When an accurate surrogate model is one of the things a campaign is meant to deliver, the balance is a choice that the person who runs the campaign makes before it starts, from a curve like the one in Fig.~\ref{fig:balance}."
   Reader: The curve exists only after campaigns have been run at every balance on that problem, so the sentence presents as available beforehand something the reader would not have, and it sits uneasily with the first condition that the right balance may not be known in advance.
5. [minor, does_not_follow] discussion.tex: "The agent chooses the division with one point from each acquisition function in 86.5\% of its 11,232 decisions."
   Reader: The sentence before it says the instructions give no rule for weighing the two outcomes, and the connection between that and the even division is left for the reader to supply.
6. [minor, does_not_follow] discussion.tex: "A choice repeated in 86.5\% of decisions cannot depend much on the campaign state, which is consistent with the test of what the campaign state predicts."
   Reader: The test showed that the state does not predict the effect of a division, which is a different matter from whether the agent's choices vary with the state, so "consistent with" joins two things without saying how they relate.
7. [minor, read_twice] discussion.tex: "This earlier gain goes with a difference in how often a whole batch is exploratory, which is 6.0\% of the agent's decisions and 32.9\% of the batches of random allocation at 50\% exploration."
   Reader: "Goes with" is vague and the "which" clause attaches two percentages to "a difference", so the sentence has to be re-read to see that the two strategies are being compared.
8. [minor, read_twice] discussion.tex: "We use two exploratory acquisition functions, and the upper-confidence-bound explorer appears only in the test of what the campaign state predicts."
   Reader: In a paragraph of limitations the opening reads as a strength, and the reader has to infer that the limitation is that all campaigns but one test use a single exploratory acquisition function.
9. [minor, read_twice] discussion.tex: "That test searches only the features of one set (Table~\ref{tab:features})."
   Reader: "The features of one set" does not say what the set is or what lies outside it, so the limitation cannot be understood without going to the table.
10. [minor, does_not_follow] discussion.tex: "The synthetic problem has a smooth response, and on it the campaign state also does not indicate which division improves the end of the campaign."
   Reader: It answers the sentence about random forests being piecewise constant two sentences earlier, but it comes after the sentence on overconfident Fe-Co-Ni models, so its purpose is unclear on first reading.
11. [minor, machine_sounding] discussion.tex: "We do not claim that this difference causes the earlier gain."
   Reader: The formula "We do not claim" appears three times in the discussion (also for De Ath's second part and for the overconfidence), and reads as a stock disclaimer.
12. [minor, undefined_term] discussion.tex: "a decision-maker that adapts during a campaign"
   Reader: The results call this "a strategy that chooses the balance from the campaign state", and the new word "decision-maker" could be read as the person running the campaign, who is mentioned later in the same section.
13. [minor, read_twice] conclusion.tex: "The right balance or placement of exploration is not known before the campaign, and the campaign state indicates which decision improves the end of the campaign in a way the decision-maker can act on at each step."
   Reader: The two conditions are written as a plain statement of fact, so on first reading the sentence appears to assert that the state does indicate the better decision, which is the opposite of the paper's result.
