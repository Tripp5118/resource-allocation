# Storyline for the revised manuscript (working version, 2026-12-12)

This is the argument the results, discussion and conclusion build. It is not manuscript text. Numbers are means
over 25 seeds from `figures/v4/claims_numbers.md` and `figures/v4/agent_compare_opus.txt` unless another file
is named. Fe-Co-Ni is given first. NLPD is in nats and lower is better.

## What the paper does

The paper tests whether allocating each batch between an optimizing acquisition function and an exploratory
acquisition function improves batch multi-objective campaigns on three problems. It states no hypothesis. The
introduction describes earlier work on adaptive selection among acquisition functions and on LLM agents as
context. The discussion compares the setup of those studies with ours.

## The four questions

Each question is asked because of the answer to the one before. The full chain with answers is in section 1
of `paper/skeleton.md`.

1. Before any decision-making is considered, does mixing exploitation and exploration in a campaign change
   its final hypervolume and the accuracy of its surrogate model?
2. Does the tradeoff between exploitation and exploration change between problems?
3. Within a problem, at a fixed balance between exploitation and exploration, does the outcome change with
   when each is used?
4. Can a decision-maker that reasons over the current state of the campaign choose a next batch that improves
   the end of the campaign?

## Question 1. The balance sets both outcomes, and they pull in opposite directions

Change from one balance to the next, in final hypervolume (percent of the value with exploitation only) and in
NLPD (nats gained).

| Step in the share of exploratory experiments | Fe-Co-Ni hypervolume | Fe-Co-Ni NLPD gained | Refractory alloy hypervolume | Refractory alloy NLPD gained |
|---|---|---|---|---|
| 0% to 12% | -0.2% | 0.17 | -0.3% | 0.19 |
| 12% to 25% | +0.1% | 0.05 | -0.7% | 0.09 |
| 25% to 50% | -1.0% | 0.17 | -1.4% | 0.15 |
| 50% to 75% | -2.6% | 0.10 | -3.3% | 0.07 |
| 75% to 100% | -6.1% | -0.04 | -17.1% | 0.04 |

Final values at exploration only: Fe-Co-Ni hypervolume 0.775 and NLPD 0.381. Refractory alloy 0.750 and
-0.126. Synthetic 0.489 and 0.219.

What the reader should take: each added share of exploration buys less model accuracy and costs more
hypervolume. The first 12 to 25% is nearly free in hypervolume. The last 25% costs the most and buys almost
nothing. This is the rationale for calling a low to moderate balance the best fixed choice when both outcomes
matter.

A percent change in NLPD is not usable, because NLPD is a log quantity that passes through zero on the
refractory alloy problem. Nats gained per percent of hypervolume given up is the ratio that works.

## Question 2. The exchange differs by problem

On Fe-Co-Ni the first 25% costs no hypervolume. On the refractory alloy problem every step costs some. On the
synthetic problem exploitation only gives a model that fails (NLPD 20.9), and a 12% share of exploration
raises hypervolume from 0.516 to 0.582 and brings NLPD to 0.50. So the best balance for hypervolume is
exploitation only on the two alloy problems and a small share of exploration on the synthetic problem.

## Question 3. Placement matters where optima are difficult to discover and exploring first helps exploitation

On the two alloy problems, exploring in the first half or the second half at the same 50% balance ends within
about 0.01 in hypervolume and with the same NLPD. Exploring first delays the gain in hypervolume.

On the synthetic problem the optima are difficult to discover. Two exploration-only batches followed by
exploitation only end at hypervolume 0.681, against 0.516 for exploitation only and 0.582 for a 12% share
placed at random. Here the acquisition functions cooperate: the model has to locate the sharp regions before
the optimizing acquisition function can use them. That schedule was chosen from one seed and tested on 25. We
did not test other lengths of the initial exploration, so the paper does not call it the best schedule.

## Question 4. Nothing in the campaign state points a decision-maker to the better action

This is the central claim. The paper shows each adaptive strategy and the reasoning behind it, then shows
that none had anything to act on.

- The evidence is a search over every quantity a decision-maker can compute from the evaluated data and the
  Gaussian process, with histories and pairwise combinations (about 42,000 candidates built from 884 single
  features), and an earlier LASSO search on the main campaigns. The supplementary information must define
  every feature.
- A feature predicts the hypervolume cost of an exploratory point in the next batch. That link is gone within
  about nine batches. No feature predicts the effect of a choice on final hypervolume, final NLPD or final
  coverage.
- The search recovers planted effects down to a stated size, which the paper reports as its detection limit.
- Room to improve, stated per problem and without the word "perfect": at each tested state we compare the best
  of the three divisions tried with the best constant division. We did not evaluate every sequence of
  decisions, so this is not an upper bound. On Fe-Co-Ni the difference at the end of the campaign is as large
  as the difference between two repeats that differ only in random numbers. The synthetic problem has more
  room, as question 3 shows, and it comes from the order of the acquisition functions.

Results of the strategies, which follow from that:

- The rule-based strategy and the portfolio method end where a random placement at their own balance ends.
- The LLM agent chose a balance near 50% on every problem and ends where random placement at 50% ends in final
  hypervolume and NLPD.
- Small differences to report and test further: on the refractory alloy problem the agent gains hypervolume
  slightly earlier than random placement at 50%. On the synthetic problem its final hypervolume is 0.040
  higher, which is within seed-to-seed variation. Its NLPD is never better than random placement at 50%.
  Whether these come from when the agent explores is a check still to run. The analysis of the agent's
  decisions goes in the supplementary information.

## What the results add up to

The balance between exploitation and exploration decides final hypervolume and model accuracy. Placement
within the campaign changes how early hypervolume is gained, and changes final hypervolume where optima are
difficult to discover and exploring before exploiting helps. Choosing the balance from the campaign state, by
rule or by LLM, changes which balance is used but not what that balance delivers, because the state carries no
signal about the end of the campaign.

## Discussion, to be planned after the results are laid out and the papers are read

For an adaptive decision-maker to help, the right balance or order must be unknown before the campaign, and
the campaign state must carry a signal the decision-maker can act on at each step. The comparison with Sinha
and co-authors rests on this: in their constrained problems the right acquisition function differs by problem,
a wrong fixed choice can find no feasible point, and feasibility is observable during the campaign.

## Checks run on 2026-12-12 (`analysis/storyline_checks.py`, output `figures/v4/storyline_checks.txt`)

1. Steps between neighbouring balances, paired over seeds. Purpose: questions 1 and 2. Result: the table under
   question 1 holds. On Fe-Co-Ni the hypervolume steps up to 50% are within one or two standard errors of zero
   and the steps from 50% are not. On the refractory alloy problem every step from 12% is beyond two standard
   errors.
2. Best of the three divisions tried against the best constant division, at the end of the campaign, per
   problem. Purpose: question 4, how much one better decision could gain. Result in final hypervolume, with the
   value random numbers alone produce in brackets: Fe-Co-Ni 0.006 (0.012), refractory alloy 0.002 (0.001),
   synthetic 0.022 (0.018). In NLPD: 0.072 (0.055), 0.035 (0.030), 0.102 (0.147).
3. Share of exploration chosen by the LLM agent in each quarter of the campaign. Purpose: question 4, whether
   the agent's small differences come from placement. Result: 0.45 to 0.55 in every quarter on every problem,
   and about 0.5 in the first two batches. The agent holds one balance throughout and does not explore first.
4. NLPD of the initial-exploration schedule against random allocation at 12%. Purpose: question 3, whether the
   schedule that raises hypervolume on the synthetic problem also gives an accurate model. Result from
   `figures/v4/burst_compare.txt`: worse by 0.06 on Fe-Co-Ni and 0.11 on the refractory alloy problem, the
   second beyond seed-to-seed variation. On the synthetic problem 1.41 against 0.50, not distinguishable.
