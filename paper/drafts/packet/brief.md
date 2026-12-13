# Instructions for the writer

You are writing text for the revised version of a research article for the journal Digital Discovery. The article
tests how to divide the experiments of a batch Bayesian optimization campaign between an acquisition function that
optimizes the objectives and one that improves the surrogate model, and whether a decision-maker that adapts
during the campaign, including an LLM agent, does better than a fixed choice.

## What you are doing

The experiments are finished and the argument is fixed. Your job is to tell that story in plain scientific prose,
using the most recent experiments as the evidence for each statement. You are not designing the argument, and you
are not adding to it.

## What you have

- `plan.md`. The plan of the article. Section 1 is the chain of four questions. Section 2 is the table of names.
  Section 4 describes each figure. Section 5 plans every paragraph of the results. For each paragraph it gives
  what the reader already knows, the one thing the reader learns, the evidence, and what is left open for the
  next paragraph.
- `standard.md`. The writing rules and the grading sheet. Your text is graded against every rule in it, first by
  a script and then by readers.
- `numbers_*.md`. Sheets of results. These are the only numbers you may use.

You have nothing else, and you need nothing else. Do not open any other file in the repository. In particular do
not read any code, any results file, or the old manuscript unless your task names a file.

## Rules of scope

1. Write exactly the paragraphs your task names. One planned paragraph is one paragraph of text. Put the line
   `% para: <section>-<paragraph>` above each, for example `% para: 5.2-P1`.
2. A paragraph delivers its "Learns" entry and nothing else. Do not add a result, an explanation, a comparison
   with other studies, a limitation or a suggestion that the plan does not contain.
3. Use only names from section 2 of the plan, exactly as written there. Never write a name of a program, a
   file, a folder, a software library, or a label from a numbers sheet that is not in section 2.
4. Use only numbers from the numbers sheets. Put `% num: <tag>` on its own line directly above each sentence
   that contains a result number, where the tag is the one printed at the top of the sheet the number came from.
   A sentence may use numbers from one sheet only. Round as the plan rounds.
5. If the plan and a numbers sheet disagree, or a paragraph cannot be written from what you have, do not guess.
   Write the paragraph as far as you can and list the problem under "Notes for the editor" in your reply.

## How to write

- Follow `standard.md` completely. Read all of Part 1 before writing.
- Report what the figure shows, then what it means for the question of the subsection. Give the few numbers a
  reader needs to judge the size of a difference. Never walk through the strategies one by one.
- The methods define a distinguishable difference (plan, section 2). In the results, say that two outcomes
  "differ" or "do not differ distinguishably", or simply that one "is lower than" the other when the
  difference is distinguishable. A paired difference whose t is below about 2 is not distinguishable. Use the
  phrase "seed-to-seed variation" at most once in a subsection. Do not print t or p.
- State a result once. Do not end a paragraph with a sentence that restates what its sentences already said,
  and do not begin a paragraph by repeating the conclusion of the one before. A paragraph ends on its newest
  information. Use "therefore" at most once in a subsection.
- Give a difference in the same form each time, as a difference in final hypervolume or in NLPD. Do not mix in
  relative percentages.
- When a control or a check is reported, the same sentence or the next says what it shows.
- Give the size of a correlation and say its direction in words. Do not print a sign for it.
- Do not write that two strategies end "at the same point" or that an outcome is "unchanged" when the evidence
  is that they do not differ distinguishably. Say that.
- A closing statement is limited to what was tested: these problems, these constraints, these features.
- A limit on a result is stated in the sentence that gives the result or the one after it, joined to it.
- Cite a figure once where a paragraph first uses it, and again only when the paragraph turns to a different
  figure or table. Do not attach the same reference to every sentence.
- Name a balance by its percentage every time. Do not replace it with a phrase such as "the first step toward
  exploration" or "the higher balances". The percentages of the balances do not count as result numbers.
- When several sentences in a row concern the same problem, name the problem once at the start and let the
  following sentences continue from it.
- Present tense. "We" where an actor is needed. No colons, semicolons or dashes between clauses. Parentheses
  only around a figure, table or section reference, a citation, or the definition of an abbreviation.
- Output LaTeX. Refer to figures and tables only with the labels below.

| Label | What it is |
|---|---|
| `fig:design-objectives` | Design spaces and objective spaces of the three problems |
| `fig:balance` | Figure A of the plan |
| `fig:placement` | Figure B |
| `fig:adaptive` | Figure C |
| `fig:predict` | Figure D |
| `fig:constraints` | Figure E |
| `tab:steps` | Supplementary table of the paired change between neighbouring balances |
| `tab:adaptive-full` | Supplementary table of each adaptive strategy against the fixed balances and the schedules, all problems and constraints, for final hypervolume, NLPD and mean hypervolume over the campaign. It includes the rule-based strategy replayed from another seed. |
| `tab:peaks` | Supplementary table of the peaks of the synthetic problem evaluated by each strategy |
| `tab:search` | Supplementary table of the largest correlations found by the search and the shuffled level, for each outcome and number of batches |
| `tab:detection` | Supplementary table of planted effects recovered by the search |
| `tab:features` | Supplementary list of features of the campaign state |
| `app:ucb` | Supplementary section, the test of predictability with an upper-confidence-bound explorer (cite as Section) |
| `sec:methods`, `sec:strategies`, `sec:measures`, `sec:predict-methods` | Methods sections |

## What to return

Write the text to the file your task names. Reply with only a short list titled "Notes for the editor" of
anything you could not write as planned and why. If there is nothing, reply "No notes".
