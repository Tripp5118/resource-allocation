# What a reader who has not seen the plan reported (15 findings)

1. [serious, undefined_term] methods.tex: "Mutual information, the second measure of the submitted manuscript, is not used in this article, because across runs it does not track the accuracy of the surrogate model."
   Reader: The reader has never been told of a "submitted manuscript" distinct from "this article" or of mutual information as a measure, so the sentence refers to a document and a quantity the reader cannot see.
2. [serious, does_not_follow] methods.tex: "The test uses 198 campaigns, which are the 60 generated problems with 3 seeds each and the Fe-Co-Ni, refractory alloy and synthetic problems with 6 seeds each."
   Reader: The subsection opens with the campaign count of "the test" without ever stating what the test asks, so the reader works through states, features and shuffled levels without knowing what they are for.
3. [serious, read_twice] methods.tex: "At each state we continue the division that the campaign itself used a second time with different random numbers, and from the spread between the two continuations we compute the expected largest of three such continuations."
   Reader: "a second time" can attach to "used" or to "continue", "expected largest of three such continuations" is not explained, and the source of the random numbers is never named in a setup described earlier as noise-free, so the reader cannot reconstruct what was computed.
4. [minor, repetition] methods.tex: "though the model captures the broad trends sufficient for comparative strategy evaluation. The slightly lower $T_m$ accuracy"
   Reader: The clause "though the model captures the broad trends sufficient for comparative strategy evaluation" appears word for word in two consecutive sentences.
5. [minor, filler] methods.tex: "The slightly lower $T_m$ accuracy reflects the difficulty of predicting melting temperature across a wide compositional range"
   Reader: It explains a lower accuracy by saying the quantity is difficult to predict, and 0.89 is not clearly low next to the 0.91 reported for coercivity, so the sentence adds nothing.
6. [minor, too_detailed] methods.tex: "Model construction was performed using the Automated Regression workflow with Multi-Objective hyperparameter optimization using Tree-Parzen Estimator for Multi-Output regression (ARMOTE-MO), a framework that automates the end-to-end multi-output regression workflow, including data preprocessing, hyperparameter optimization, model training, and evaluation."
   Reader: This paragraph and the next describe the regression tooling, splits, scaling and hyperparameter search in more depth than a reader of an allocation study needs, given that an appendix is already cited for it.
7. [minor, promotional] methods.tex: "To enable the large-scale, multi-seed comparative study presented here, spanning hundreds of individual optimization campaigns, ground truth models were developed to be computational proxies for experimental evaluation."
   Reader: The opening clause advertises the size of the study instead of saying what the ground truth models are, and the opening paragraph of the section already said they stand in for experiments.
8. [minor, contradiction] methods.tex: "The loop is the same for every strategy. The strategies differ only in how this choice is made."
   Reader: The text later says the LLM agent may compose a batch of its own from the candidate pool instead of choosing one of the three computed batches, so the loop is not the same for every strategy.
9. [minor, undefined_term] methods.tex: "Every campaign has a budget and a time limit, and at the start each allows exactly 40 iterations."
   Reader: What the budget and the time limit each count, and how they differ, is never stated, so the reader cannot tell why a time cut is a different constraint from a budget cut.
10. [minor, undefined_term] methods.tex: "taking the per-objective minimum minus a margin of 0.1 in the post-processed objective space"
   Reader: "post-processed objective space" is not defined; the reader has to guess that it means the standardized objectives, and is not told how minimized objectives enter a hypervolume defined for maximization.
11. [minor, does_not_follow] methods.tex: "Pairs of features are combined by product, ratio, sum and difference, which gives 41,945 candidates."
   Reader: All pairs of 884 features under four operations would give far more than 41,945, so the count does not follow from the description and the reader cannot tell which pairs were used.
12. [minor, read_twice] methods.tex: "Under random allocation (Section~\ref{sec:strategies}) a campaign reaches its balance on average."
   Reader: Random allocation has not been described at this point, and "reaches its balance on average" only makes sense after reading the definition two subsections later.
13. [minor, repetition] methods.tex: "A distinguishable difference is a difference larger than about two of its standard errors, and we then say that it is distinguishable from seed-to-seed variation."
   Reader: The second half restates the term being defined in the first half.
14. [minor, undefined_term] methods.tex: "the presence of bumps, fine texture, narrow peaks and noise"
   Reader: "bumps" and "fine texture" are informal names that are not defined, and "the test" these generated problems serve is identified only by a forward section reference.
15. [minor, read_twice] methods.tex: "A continuation is the rest of a campaign played from a given state after a given division, and the three continuations from a state use the same later decisions."
   Reader: "use the same later decisions" is unclear on first reading, since it does not say whose decisions are reused or how they are fixed when the three continuations diverge.
