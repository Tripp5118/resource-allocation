# What a reader who has not seen the plan reported (30 findings)

1. [contradiction] methods.tex: "It returns either a number of exploratory points or two points of its own choice from the candidate pool, with a written reason."
   Reader: The figure caption and the allocation subsection say every strategy only chooses one of three precomputed batches, but here the agent can pick its own two points, which is a different kind of choice.
2. [undefined_term] methods.tex: "Mutual information, the second measure of the submitted manuscript, is not used in this article, because across runs it does not track the accuracy of the surrogate model."
   Reader: The reader has not been told of any submitted manuscript or of mutual information as a measure, so the sentence refers to a document and a quantity the reader cannot see.
3. [repetition] methods.tex: "The slightly lower $T_m$ accuracy reflects the difficulty of predicting melting temperature across a wide compositional range, though the model captures the broad trends sufficient for comparative strategy evaluation."
   Reader: The closing clause repeats word for word the clause that ends the preceding sentence about hardness.
4. [overclaim] methods.tex: "Both models achieve strong predictive accuracy, as confirmed by the parity plots in Fig."
   Reader: The next sentence reports a test R2 of 0.77 for one objective, which 'strong' and 'confirmed' overstate.
5. [does_not_follow] methods.tex: "The generated problems are 60 further problems drawn from a random generator that varies the number of components, the strength of the tradeoff between the objectives, and the presence of bumps, fine texture, narrow peaks and noise."
   Reader: The section opened by saying there are two alloy problems and one synthetic problem, so 'The generated problems' arrives with a definite article as if already introduced, and 'bumps' and 'fine texture' are not explained.
6. [read_twice] methods.tex: "The six balances are 0\%, 12\%, 25\%, 50\%, 75\% and 100\% exploration, and they are the balances of the strategies that hold a fixed balance."
   Reader: 'The six balances' are presented as already known, the sentence defines them circularly, and the schedules introduced next have a balance of 5% that is not among the six.
7. [contradiction] methods.tex: "A balance of 25\% exploration, for example, means that a quarter of the points evaluated after the initial points are exploratory."
   Reader: Random allocation, placed in the group that 'holds a fixed balance', assigns each point by probability, so a campaign reaches the stated quarter only on average.
8. [read_twice] methods.tex: "Pairs of features are combined by product, ratio, sum and difference, which gives 41,945 candidates."
   Reader: The reader cannot see how 884 features combined in pairs by four operations give this number, so the count stops the reading without being explained.
9. [undefined_term] methods.tex: "For each candidate the search computes the correlation with the effect."
   Reader: 'The search' has not been introduced as a named procedure, and 'the effect' does not say which outcome or which pair of divisions or which later time is meant.
10. [read_twice] methods.tex: "The gain that random numbers alone produce is what choosing the best of three divisions would appear to gain if the divisions did not differ."
   Reader: 'Random numbers' is never tied to a named source of variation in a campaign, and the conditional inside a definition takes two readings to parse.
11. [read_twice] methods.tex: "At the end of the campaign, the gain of a single decision is the outcome of the best of the three divisions tried at a state minus the outcome of the best constant division."
   Reader: The opening phrase reads as when the gain occurs and not as when the outcome is read, and the reader must go back to work out that the two outcomes are compared at the same state.
12. [undefined_term] methods.tex: "Each campaign follows a fixed balance and uses the surrogate model and the acquisition functions of Section"
   Reader: Which balance the 198 campaigns follow is not said, and the next sentence's '4 iterations of each campaign' does not say which iterations.
13. [repetition] methods.tex: "The effect of a division is the difference in an outcome between two divisions played from the same campaign state, with the rest of the campaign continued in the same way."
   Reader: The same-state, same-later-decisions condition was stated in the sentence two before and again in the definition of a continuation.
14. [read_twice] methods.tex: "We read each outcome after the next batch, 2, 4 and 9 batches later, and at the end of the campaign."
   Reader: The list mixes 'the next batch' with counts of batches, so it is unclear whether the points are 1, 2, 4 and 9 batches after the decision or after the next batch.
15. [too_detailed] methods.tex: "The framework manages train/test splitting at 80/20 and standardizes inputs to zero mean and unit variance and scales outputs internally, ensuring fair comparison across properties with different physical units and magnitudes."
   Reader: The preprocessing, the hyperparameter search and the hyperparameter table describe how a stand-in model was fitted, which a citation and the appendix reference already cover for a reader of an article on allocation.
16. [read_twice] methods.tex: "Model construction was performed using the Automated Regression workflow with Multi-Objective hyperparameter optimization using Tree-Parzen Estimator for Multi-Output regression (ARMOTE-MO), a framework that automates the end-to-end multi-output regression workflow, including data preprocessing, hyperparameter optimization, model training, and evaluation."
   Reader: The expanded name is a 15-word noun phrase containing 'using' twice, followed by a list that restates what the name already says.
17. [machine_sounding] methods.tex: "To enable the large-scale, multi-seed comparative study presented here, spanning hundreds of individual optimization campaigns, ground truth models were developed to be computational proxies for experimental evaluation."
   Reader: The stacked adjectives and the description of the study's own scale read as formula, and the introduction to Methods already said that ground truth models stand in for experiments.
18. [machine_sounding] methods.tex: "A RFR model was selected owing to its strong baseline performance on tabular compositional data, computational tractability at the dataset scales used here, which are $10^4$--$10^5$ compositions, and native multi-output support without wrapper overhead."
   Reader: A three-item justification in stock phrases ('strong baseline performance', 'without wrapper overhead'), and the dataset sizes it cites are not given anywhere else.
19. [machine_sounding] methods.tex: "High $M_s$ drives magnetic flux density, low $H_c$ reduces hysteresis losses, and sufficient $H_V$ ensures mechanical integrity, which together define the core trade-off surface for soft-magnetic applications such as transformers, inductors, and electromagnetic actuators"
   Reader: Two lists of three and 'core trade-off surface' read as a formulaic motivation sentence in a section that otherwise only defines things.
20. [repetition] methods.tex: "We evaluate two alloy problems and one synthetic problem."
   Reader: The opening paragraph of Methods has just said the campaigns run on two alloy problems and one synthetic problem, and the next sentence says it a third time.
21. [read_twice] methods.tex: "This literature-compiled database contains many compositions reported multiple times under different processing conditions, which composition-only inputs cannot distinguish, and its missing property values were imputed by Padhy"
   Reader: Three facts are joined in one sentence without saying what they mean for the ground truth model, so the reader cannot tell why they are being told.
22. [read_twice] methods.tex: "Per-element bounds are Ti [0,35], V [0,50], Nb [22.5,67.5], Mo [0,12.5], Hf [0,12.5], Ta [0,45], W [0,12.5] at."
   Reader: Bounds ending in 2.5 or 7.5 followed by '5 at.% spacing' make the reader stop to work out which values a component can take, and 'the simplex constraint' that follows is not defined.
23. [undefined_term] methods.tex: "taking the per-objective minimum minus a margin of 0.1 in the post-processed objective space"
   Reader: 'Post-processed objective space' is not defined, and the reader must guess that it means the standardized objectives.
24. [read_twice] methods.tex: "Every strategy of this group receives the same information, including an announced cut of the budget or the time limit"
   Reader: A 'cut' is used here two subsections before it is defined, and the three strategies are then described as using different inputs, so 'the same information' is hard to reconcile.
25. [read_twice] methods.tex: "Otherwise it exploits, and it always exploits after an iteration that used exploration and when fewer than 25 evaluations are left."
   Reader: Two conditions joined by 'and' can be read as both required or as either one, and the sentence overrides the two rules just stated.
26. [undefined_term] methods.tex: "Its instructions state how the system works and that the campaign is scored on final hypervolume and on the accuracy of the final surrogate model"
   Reader: 'The system' is not named, so the reader does not know what the agent is told.
27. [read_twice] methods.tex: "Each peak is centred at least 0.3 away from every composition of the Pareto front of the function without peaks, and it lies on the Pareto front of the full function, where it accounts for 2 to 25\% of the hypervolume"
   Reader: Two different Pareto fronts and a hypervolume that is only defined two subsections later are packed into one sentence.
28. [filler] methods.tex: "Where two outcomes do not differ by this amount, we say that they do not differ distinguishably."
   Reader: It is the negation of the definition given in the sentence before and adds nothing.
29. [repetition] methods.tex: "This fixed $\mathbf{r}$ is shared across all strategies and seeds, ensuring that hypervolume values are directly comparable throughout the study."
   Reader: The reference point is called 'fixed' three times in two paragraphs, and the trailing 'ensuring that ... throughout the study' clause repeats the one that ends the standardization sentence.
30. [undefined_term] methods.tex: "The second group contains three schedules, which fix the placement of exploration before the campaign starts."
   Reader: 'Placement' is used here and only defined in the sentence after.
