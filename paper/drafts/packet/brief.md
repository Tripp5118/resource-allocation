# Instructions for this paper

General rules for how to write are in the skill file `~/.claude/skills/research-paper-writing/SKILL.md`. Read its
sections 1 to 9 first and follow them completely. This file adds what is specific to this paper.

## The paper

A revised research article for the journal Digital Discovery. It tests how to divide the experiments of a batch
multi-objective Bayesian optimization campaign between an acquisition function that optimizes the objectives and
one that improves the surrogate model, and whether a decision-maker that adapts during the campaign, including an
LLM agent, ends better than a fixed choice. The revised paper keeps the structure and the relative lengths of the
submitted paper.

## The packet, in this folder

- `plan.md`. Section 1, the chain of four questions. Section 2, the table of names. Section 3, the experiments.
  Section 4, the shape of the paper, the word limits, the three levels that decide what goes where, and the
  figures. Section 5, every paragraph of the results. Section 6, the outlines of the abstract, introduction,
  methods and appendix. Section 7, the discussion and conclusion.
- `numbers_*.md`. The numbers sheets. The tag of a sheet is printed at its top.
- `facts.md`. What was run and how, for the methods.
- `literature.md`. What may be said about other studies, with citation keys.
- `names.md`. Section 2 of the plan on its own.

Do not open any other file unless your task names it.

## Marks the checking script reads

- `% para: <id>` on the line above each planned paragraph, for example `% para: 5.2-P1` or `% para: 7-D3`.
- `% num: <tag>` on the line above each sentence that contains a result number. Settings such as the number of
  seeds or a stock level need no tag. The percentages of the balances are labels, not result numbers.
- A caption is written as a `\caption{...}` block followed by `\label{...}`, with the line `% caption: <label>`
  above it. Do not write the figure environment for figures A to D.

## Particular to this paper

- A difference is "distinguishable" as the methods define it. In the results say that two outcomes differ, or
  that they are indistinguishable, or that one is lower than the other. A paired difference whose t on a numbers
  sheet is below about 2 is not distinguishable. Use the phrase "seed-to-seed variation" at most once in a
  subsection, and "therefore" at most once.
- In the results, say whether a difference is distinguishable only where the trend of the paragraph depends on
  it. Table `tab:outcomes` and the appendix tables mark it with an asterisk. The check allows three such
  statements in a subsection.
- Outcomes are always final hypervolume together with NLPD. Never judge a strategy on hypervolume alone.
- Say "the balance between exploitation and exploration" and "a balance of 25% exploration". Never "share",
  "fraction" or "ratio" of exploration. Optima are "difficult to discover", never "hidden".
- Never call a single decision "perfect" or "optimal". The comparison of divisions is of single decisions and is
  not a bound over sequences of decisions.
- Random allocation is described in one sentence as the methods describe it. Do not state or derive how often a
  batch is of one kind from that description.
- Output is LaTeX. Refer to figures, tables and sections only by these labels.

| Label | What it is |
|---|---|
| `fig:workflow`, `fig:parity-plots` | Methods figures kept from the submitted paper |
| `fig:design-objectives`, `fig:design-synthetic` | Design and objective spaces of the alloy problems and of the synthetic problem |
| `fig:balance`, `fig:placement`, `fig:adaptive`, `fig:predict` | Figures A, B, C and D of the plan |
| `tab:experiments` | Methods table of which problem is run under which constraint |
| `tab:outcomes` | Main-text table in the results: final hypervolume and NLPD of every strategy without a constraint (file `paper/drafts/supp/tab_main.tex`, which a results writer may read) |
| `tab:outcomes-full`, `tab:steps`, `tab:adaptive-full`, `tab:agent-choices`, `tab:peaks`, `tab:features`, `tab:search`, `tab:detection`, `tab:truth-checks` | Appendix tables |
| `fig:measured-imputed` | Appendix figure |
| `sec:problems`, `sec:truth-models`, `sec:bo-framework`, `sec:allocation-framework`, `sec:strategies`, `sec:experimental-design`, `sec:predict-methods` | Methods subsections M1 to M6 and the last part of M6 |
| `sec:results`, `sec:discussion` | Results and discussion |
| `app:armote`, `app:truth_datasets`, `app:prompts`, `app:supplementary_results`, `app:ucb` | Appendix sections |

## The check

After writing a file run the command your task gives, of the form

    .venv/bin/python analysis/grade_text.py <file> [--section <id>] [--max-words <n>] [--methods]

Run it only. Do not read the script. Fix your text until it prints 0 FAIL.

## What to return

Write the text to the file your task names. Reply with only "Notes for the editor", as section 9 of the skill
file says, or "No notes".
