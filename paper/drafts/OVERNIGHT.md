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

## Next steps, in order
1. When v4 reports: save findings to `judge/v4_*.findings.md`, grade with the checker, point
   `analysis/assemble_draft.py` PARTS at `v4/`, rebuild the PDF, commit and push.
2. Read the assembled v4 text myself (results 5.2 to 5.5, discussion, conclusion). If any serious finding
   remains that is a fault of the plan, fix the plan and run one more edit of that part only.
3. Second proof of the skill on a different kind of text: a fresh writer with only the skill file and the packet
   writes the discussion paragraphs D5 and D6 from nothing into `paper/drafts/proof/`. Record first-run checker
   counts and reader serious and minor counts.
4. Copy the current `analysis/grade_text.py` general checks into the skill's `lint_prose.py` if they changed.
5. Write the morning report under "Report" here, commit, push, and delete the hourly scheduled job.

## Report
(not yet written)
