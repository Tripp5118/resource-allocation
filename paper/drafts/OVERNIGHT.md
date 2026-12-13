# Overnight writing loop: state and next steps (started 2026-12-13, night)

The author asked me to keep running write, grade and revise rounds overnight as overseer, to end with (1) a
manuscript draft in the structure and relative lengths of the submitted paper and (2) a general skill file,
`~/.claude/skills/research-paper-writing/SKILL.md`, shown to work by a fresh writer. Paper-specific instructions
stay in `paper/drafts/packet/brief.md` and `paper/skeleton.md`; general lessons go in the skill file.

Rules: writers read only the skill file and the packet (plus files a task names). No runs are launched. The
manuscript files in `paper/*.tex` are not edited. Commit and push after each round. No model overrides.

How a round works: `analysis/make_packet.py` after any skeleton change; writers or editors via the Workflow tool
(scripts under this session's workflows folder: write-wave, revise-then-read, read-then-revise); grade with
`analysis/grade_text.py`; reader findings saved in `paper/drafts/judge/`; `analysis/assemble_draft.py` builds
`paper/drafts/full/main_draft.pdf` from the folder listed in its PARTS.

## Done
- v2: every part rewritten to the new structure (methods 3,495 words, results 2,686, discussion 1,194,
  conclusion 343, abstract 250, introduction 1,299, appendix 1,374). Reader findings in `judge/v2_*.findings.md`
  (no reader yet for abstract and introduction).
- Plan, sheets, table and skill corrected from the v2 notes (counts of distinguishable comparisons, random
  allocation defined on average, agent may compose its own batch, "consistent with" not "because").

- Proof of the skill, first run (2026-12-13): a fresh writer with only the skill file and the packet wrote 5.3
  from nothing. First run of the checker: 0 FAIL, 1 WARN, 455 words (limit 550). Reader: 1 serious finding, 12
  minor (capped at 12). The serious one was a fault of the plan (placement compared across three balances),
  now corrected. Files in `paper/drafts/proof/`. Round one on 2026-12-12 for comparison: writers needed several
  checker runs, worked around two checks, and readers reported 26 findings on three subsections with 3 unclear
  paragraphs.

- v3 (edit against v2 findings and the corrected plan), read by fresh readers who now grade each finding as
  serious or minor: results 0 serious, discussion and conclusion 1, methods 3, appendix 2, abstract and
  introduction 1 (in a kept paragraph). All parts pass the checker and their word limits.
- v4 launched for methods, results (only 5.3 changed in the plan), discussion and appendix. Abstract,
  introduction and conclusion were copied from v3 to v4 unchanged.

- v4: readers found 0 serious in the appendix, 1 in the discussion, 2 in the methods, 1 in the results. I
  repaired those four sentences by hand. The PDF is built from v4 (35 pages in the reading layout: main text to
  page 19, references to 24, appendix 11 pages).
- Second proof of the skill: a fresh writer wrote discussion paragraphs D5 and D6 from nothing. First checker
  run: 2 FAIL (a number with no table cited, 14 words over the limit), fixed in two more runs. Its notes showed
  the agent's 6.0% and random allocation's 32.9% were not like for like, so the text now uses 2.9% for the
  refractory alloy problem without a constraint, and the appendix has a small table of the agent's choices.
- Response letter: the author's wording on graded difficulty is in, with 8 open notes left for the authors.

- Whole-paper read of v4 by one reader: 4 serious, 14 minor. The four are repaired (random allocation's 32.9%
  removed from the text, the second exploratory function introduced where the results first use it, the
  statement about what strategies are told under a stock limit corrected, the conclusion citing only Sinha for
  the two conditions). The discussion is a section again, as in the submitted paper. Minor items are in
  `judge/v4_whole.findings.md` and were not acted on.

## Next steps, in order
None scheduled. The loop is stopped. See the report.

## Report (written 2026-12-13, early morning)

**Where the draft is.** `paper/drafts/full/main_draft.pdf`, built from `paper/drafts/v4/`. It has the structure of
the submitted paper: introduction, six methods subsections, five results subsections, discussion, conclusion,
and an appendix of results. Words of prose: abstract 250, introduction 1,299, methods about 3,520, results
about 2,700, discussion about 1,220, conclusion 341, appendix about 1,600. In the reading layout the main text
ends on page 19 and the appendix is 11 pages. The manuscript files in `paper/*.tex` are untouched.

**How it was graded.** Every part passes `analysis/grade_text.py` with its word limit (what still fails in the
methods and appendix are settings and punctuation inside text kept from the submitted paper). Readers who had
not seen the plan graded each finding serious or minor. Serious findings by version: v3 had 0 in the results, 1
in the discussion and conclusion, 3 in the methods, 2 in the appendix, 1 in a kept paragraph of the
introduction. v4 had 0, 1, 2, 0, and 1 in the results, all repaired. A reader of the whole paper then found 4
contradictions between sections, all repaired.

**The skill.** `~/.claude/skills/research-paper-writing/SKILL.md` holds the general rules, with a standalone
checker `lint_prose.py` beside it. What is particular to this paper is in `paper/drafts/packet/brief.md` and
`paper/skeleton.md`. Two tests with a fresh writer who saw only the skill file and the packet:
- Results 5.3 from nothing: 0 FAIL on the first run of the checker, 455 words against a limit of 550. Reader: 1
  serious finding, which was a fault of my plan, and 12 minor.
- Discussion D5 and D6 from nothing: 2 FAIL on the first run (a number with no table cited, 14 words over),
  fixed in two more runs.
- For comparison, on 2026-12-12 before the skill existed, writers of single subsections needed several runs,
  worked around two checks in ways that made the prose worse, and readers reported 26 findings on three
  subsections with three paragraphs unclear.

**What changed in what the paper says, found during the rounds.**
- The initial-exploration schedule lowers NLPD on all three problems, so it is indistinguishable from
  exploitation only in final hypervolume only.
- Random allocation at 12% evaluates about as many peaks of the synthetic problem as that schedule (0.64 against
  0.72 per run) and still ends 0.099 lower in final hypervolume. The peak count accounts for the schedule's gain
  over exploitation only and not for its gain over random allocation at 12%. The text says so.
- NLPD is distinguishably worse than the nearest fixed balance in 4 of the 39 comparisons, not 3.
- Without a constraint the LLM agent gives both points to exploration in 3.6% of decisions (2.9% on the
  refractory alloy problem), and chooses one of each in about 90%.

**Decisions waiting for the author.**
1. Random allocation at 50%. A whole-paper reader worked out from "32.9% of batches" that this strategy does not
   assign each point independently. I removed the number, following the decision not to discuss the two random
   rules. One clause in the methods ("at 50% each of the three divisions is drawn with equal probability") would
   let the number back in and would be the more exact description.
2. The introduction's kept paragraphs still hold sentences a reader marked as overclaims ("inherently
   non-stationary"). They are untouched.
3. Kept text in the methods on the ground truth models has a repeated clause and past tense. Only the repeated
   clause was removed.
4. The response letter (`rebuttal/response_draft_2026-12-13.md`) has 8 "OPEN FOR AUTHORS" notes.
5. Figures A to D are drawn by `analysis/paper_figures.py` and need a look for layout. The workflow figure has
   not been redrawn for one agent and two acquisition functions.
6. Merging `paper/drafts/v4/` into `paper/*.tex` with change markers has not been done.
