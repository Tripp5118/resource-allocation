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

## Next steps, in order
1. v3: editors revise each v2 block against its findings file and the corrected plan, output `paper/drafts/v3/`.
   Then one cold reader per block, including abstract and introduction.
2. Read v3 myself end to end in the PDF text. Fix plan or skill for anything systematic. v4 only if needed.
3. Proof of the skill: a fresh writer given only the skill file and the packet writes results 5.3 from nothing
   (no earlier draft). Record: FAILs on its first run of the checker as it reports them, reader findings, and
   compare with round one of 2026-12-12 (26 findings for three subsections). Save in `paper/drafts/proof/`.
4. Rebuild the PDF from the best version of each part, update `lint_prose.py` in the skill folder if the grader
   changed, commit, push.
5. Write the morning report into this file under "Report" and stop the hourly wake-up.

## Report
(not yet written)
