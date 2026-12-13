# Reader findings on v4 (14)

1. [serious, read_twice] methods.tex: "The best constant division is the single division that gives the best mean outcome on a problem when it is played at every state."
   Reader: It is unclear whether "played at every state" means one decision at each saved state or the same division in every batch of a campaign, so the gain defined from it in the next sentence cannot be pinned down.
2. [serious, read_twice] methods.tex: "From the spread between the two continuations we compute the value expected for the largest of three continuations that differ only in these samples."
   Reader: The sentence compresses a statistical step (expected maximum of three draws estimated from the spread of two) into one clause, and I could not tell what is computed without rereading the whole paragraph.
3. [minor, read_twice] methods.tex: "The three continuations from a state use the same divisions in every later batch."
   Reader: "The same divisions" does not say the same as what (as each other, or as the campaign's fixed balance), and the fixed balances are run by random allocation, so the reader has to guess.
4. [minor, does_not_follow] methods.tex: "Pairs of features are combined by product, ratio, sum and difference, which gives 41,945 candidates."
   Reader: The preceding sentence gives 884 features, and pairs of 884 under four operations would be far more than 41,945, so the count does not follow from what is stated.
5. [minor, contradiction] methods.tex: "sampled at 5 at.\% spacing under the simplex constraint"
   Reader: The bounds listed just before include 12.5, 22.5 and 67.5 at.%, which a 5 at.% spacing cannot reach, so the reader stops to work out what the grid is.
6. [minor, undefined_term] methods.tex: "Every campaign has a budget and a time limit, and at the start each allows exactly 40 iterations."
   Reader: Budget and time limit are both expressed only in iterations and never distinguished, so the reader cannot tell how a time cut differs from a budget cut.
7. [minor, undefined_term] methods.tex: "in the post-processed objective space"
   Reader: "Post-processed" is not defined; the reader must guess that it means standardized objectives with minimized objectives sign-flipped, which the hypervolume definition also silently assumes.
8. [minor, promotional] methods.tex: "To enable the large-scale, multi-seed comparative study presented here, spanning hundreds of individual optimization campaigns, ground truth models were developed to be computational proxies for experimental evaluation."
   Reader: The opening clause advertises the size of the study, and the rest repeats what the section's first paragraph already said about ground truth models standing in for experiments.
9. [minor, too_detailed] methods.tex: "The framework manages train/test splitting at 80/20 and standardizes inputs to zero mean and unit variance and scales outputs internally, ensuring fair comparison across properties with different physical units and magnitudes."
   Reader: This and the surrounding ARMOTE-MO paragraphs describe the regression tooling in more depth than a reader needs for models that only stand in for experiments, and they shift to a past-tense passive voice unlike the rest of the section.
10. [minor, overclaim] methods.tex: "The lower $\log H_V$ accuracy reflects the greater scatter in hardness measurements across the dopant composition space, though the model captures the broad trends sufficient for comparative strategy evaluation."
   Reader: Both the cause of the lower accuracy and its sufficiency are asserted with no evidence given here.
11. [minor, overclaim] methods.tex: "The slightly lower $T_m$ accuracy reflects the difficulty of predicting melting temperature across a wide compositional range."
   Reader: An explanation is offered for a 0.89 versus 0.93 difference without support, and the sentence could be deleted with no loss.
12. [minor, repetition] methods.tex: "Under random allocation at a stated percentage of exploration, a seeded random number generator assigns the points of each batch to the two acquisition functions at random and without reference to the campaign, so that the stated percentage of the points of a campaign is exploratory on average."
   Reader: Random allocation and its on-average balance were already explained in the last sentence of the preceding subsection, as were exploitation only and exploration only.
13. [minor, contradiction] methods.tex: "so a campaign evaluates 85 points in total"
   Reader: The cuts described later end campaigns early and the table caption says "at most 40 iterations", so the unqualified 85 points holds only for campaigns without a cut.
14. [minor, machine_sounding] methods.tex: "High $M_s$ drives magnetic flux density, low $H_c$ reduces hysteresis losses, and sufficient $H_V$ ensures mechanical integrity, which together define the core trade-off surface for soft-magnetic applications such as transformers, inductors, and electromagnetic actuators~\cite{padhy2024experimentally}."
   Reader: The three-part parallel list capped by "core trade-off surface" reads as formula and differs in voice from the plain definitions used in the rest of the section.
