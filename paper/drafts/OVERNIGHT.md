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

## Next steps, in order
1. A reader is reading all of v4 from abstract to conclusion for contradictions between parts
   (`judge/v4_whole.findings.md`). Fix serious items: plan first if the plan is at fault, then the sentence.
2. Rebuild the PDF, commit, push.
3. Write the morning report under "Report", commit, push, delete the hourly scheduled job.

## Report
(not yet written)
