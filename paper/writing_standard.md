# Writing standard for the revised manuscript

This file states how the text of the revised manuscript is written and how a draft is graded. It applies to the
manuscript, to the supplementary information, to figure captions, and to the skeleton in `paper/skeleton.md`.
The punctuation and word rules of the `write_tex` skill also apply. Where this file and that skill disagree
about strategy names, the name table in `paper/skeleton.md` decides.

The rules come from three sources. The first is the author's instructions of 2026-12-12. The second is the
Wikipedia page "Signs of AI writing", as reproduced in the `humanizer` skill. The third is Gopen and Swan, "The
Science of Scientific Writing" (American Scientist, 1990), which describes where readers expect to find each
kind of information in a sentence and a paragraph.

## Part 1. Rules

### A. Terms and names

1. A term is defined in a complete sentence the first time it is used. The definition says what the thing is
   and, where needed, how it is computed.
2. After a term is defined, the same term is used every time. A second word for the same thing is an error,
   because the reader will assume it is a second thing.
3. No internal name appears. Folder names, script names, strategy labels from the code and shorthand from our
   notes are internal names.
4. An abbreviation is introduced once, in parentheses after the full term, and only if it is used at least
   three more times.
5. A word that sounds technical but has no definition in the paper is not used. Examples from the submitted
   draft are "regime", "stress-test", "landscape" and "characterization breadth".

6. An experiment has no name. The text never refers to "the early-burst experiment" or "the branching
   experiment". It states the point and directs the reader to the figure in the same sentence, and it describes
   a strategy by what the strategy does. "In Fig. 4, the strategy that explores only in the first two batches
   reaches a higher final hypervolume on the synthetic problem" is correct.
7. A strategy that appears in a figure legend has a descriptive name that says what it does, and the methods
   define it once.

### B. Headings

1. A heading is a noun phrase that states what the section contains. "Effects of budget and stock constraints
   on strategy performance" is correct.
2. A heading is not a question, not a claim about the result, and not a label such as "Stock results".
3. A heading contains no term that the text before it has not defined.
4. Headings use sentence case if the journal's format allows it. Otherwise they follow the format of the
   submitted manuscript.

### C. Sentences

1. Every sentence is complete. It has a subject and a verb, and it names the thing it is about.
2. A sentence is not shortened by removing the object, the comparison or the condition it depends on. "The
   fraction matters" is incomplete. "The exploration fraction changes the final hypervolume on the refractory
   alloy problem" is complete.
3. The verb follows its subject closely. A long clause between them is moved or made into its own sentence.
4. The start of a sentence holds what the reader already knows and links back to the sentence before. The end
   of a sentence holds the new information that the sentence exists to deliver.
5. The action of a sentence is in its verb. "The strategy reduces exploration after the cut" is preferred to
   "A reduction in exploration is exhibited by the strategy after the cut".
6. Prose contains no colon, no semicolon, and no dash between clauses. Hyphens appear only inside compound
   words.
7. Parentheses are used for citations, for references to figures, tables and equations, and for the first
   definition of an abbreviation. A result, a detail or a side remark is written as a sentence or left out.
8. The paper is written in the present tense, in the first person plural where an actor is needed.
9. A sentence that only announces the next sentence is removed. "One property is common to all three curves"
   is such a sentence. The following sentence states the property and stands alone.
10. "Cannot be distinguished from seed-to-seed variation" is said of a difference between two named things,
    never of a single value. The methods define a distinguishable difference once, and the results then say
    that two outcomes differ or do not differ distinguishably. The full phrase appears at most once in a
    subsection.
11. A result is stated once. The last sentence of a paragraph does not restate the paragraph, and the first
    sentence of a paragraph does not repeat the conclusion of the paragraph before. "Therefore" appears at most
    once in a subsection.
12. A difference is given in one form throughout, as a difference in the measure's own units.

### D. Numbers and statistics

1. A number appears in the text only if a figure or table already shows it, and the sentence cites that figure
   or table.
2. A paragraph states a comparison in words and gives only the numbers the reader needs in order to judge its
   size. It does not list a mean and an error for every strategy.
3. Test statistics and p-values are collected in a supplementary table. The text says whether a difference is
   distinguishable from seed-to-seed variation and cites the table. A p-value appears in the text only when the
   argument depends on that one test.
4. Every stated uncertainty says what it is, for example the standard error over 25 seeds.

### E. Paragraphs

1. A paragraph makes one point. The reader can state that point in one sentence after reading it.
2. A paragraph starts from something the reader already knows, which is usually the point of the paragraph
   before it or the figure under discussion.
3. A paragraph does not ask the reader to accept a statement whose context comes later.
4. Consecutive sentences connect. When the second sentence does not follow from the first, the missing step is
   written out.
5. In the results, a paragraph reports what the figure shows and what that means for the question the
   subsection addresses. An explanation of the cause is included only when our own data show the cause. A
   comparison with other studies belongs in the discussion.
6. Results are written as prose. A list of outcomes for each strategy in turn is not a paragraph.

### F. Figures and captions

1. Every result in the text is in a figure or table.
2. A caption first says what is plotted, including what each axis, line and marker is, in complete sentences.
3. A caption then tells the reader what to look for, for example which two curves to compare and what their
   separation means.
4. A caption defines every name that appears in the figure, or uses only names the methods have defined.
5. A caption follows rules C6 and C7.

### G. Tone

1. The paper does not state its own importance, novelty or generality. Phrases such as "establishes a
   generalizable framework" and "highlights a pathway toward" are removed.
2. A fact is not followed by a statement of its significance.
3. A claim is as strong as the evidence and no stronger. One hedge is used where the evidence is uncertain, and
   hedges are not stacked.
4. A negative result is stated as plainly as a positive one.

### H. Signs of AI writing that must not appear

1. A phrase ending in "-ing" that attaches an interpretation to the end of a sentence, such as "reflecting its
   exploration-heavy early schedule".
2. The words "highlights", "underscores", "showcases", "crucial", "pivotal", "key" as an adjective,
   "landscape" in a figurative sense, "delve", "leverage", "robust" without a statistical meaning, "notably",
   "additionally" at the start of a sentence, and "reveals".
3. "Serves as", "stands as" or "represents" where "is" would do.
4. "Not only … but also", "rather than merely", and a short negation placed at the end of a sentence for
   effect.
5. Three items listed where the content has two or four.
6. A phrase such as "told a different story" or "paints a picture".
7. Attribution to unnamed sources, such as "recent studies suggest", without a citation.
8. A closing paragraph about challenges, limitations and future prospects that contains no specific statement.
9. Bold text for emphasis inside prose.

## Part 2. Grading sheet

A draft is graded one subsection at a time. Each check receives a pass or a fail. A fail quotes the sentence
and names the rule.

| Check | Rule | Question to ask |
|---|---|---|
| 1 | A1, A3, A4, A6 | Is every term, name and abbreviation defined before this point in the paper, and is every experiment referred to by its figure and not by a name? |
| 2 | A2 | Is each thing called by one name throughout the subsection? |
| 3 | A5, H2, H3, H6 | Does the subsection contain any listed word or figurative phrase? |
| 4 | B1 to B3 | Is the heading a plain noun phrase with no undefined term? |
| 5 | C1, C2 | Is every sentence complete, and does every sentence name what it is about? |
| 6 | C3 to C5 | In each sentence, is the verb near its subject and the new information at the end? |
| 7 | C6 | Is the prose free of colons, semicolons and dashes between clauses? |
| 8 | C7 | Are parentheses used only for citations, references and abbreviations? |
| 9 | D1 | Does every number cite a figure or table that shows it? |
| 10 | D2, D3 | Does any paragraph list values strategy by strategy, or give a test result beside each value? |
| 11 | E1 | Can the point of each paragraph be stated in one sentence? Write that sentence. |
| 12 | E2 to E4 | Does each paragraph start from known material, and does each sentence follow from the one before? |
| 13 | E5 | Is the content in the right section, with interpretation from other studies kept out of the results? |
| 14 | F1 to F5 | Does each caption say what is plotted and what to look for, in complete sentences? |
| 15 | G1 to G4 | Is the tone free of self-promotion, added significance and stacked hedges? |
| 16 | H1, H4, H5, H7, H8, H9 | Does any listed construction appear? |
| 17 | all | After reading the subsection, can the reader state how it changes the answer to one of the four questions? |

A subsection passes when every check passes. Check 17 is the one that matters most, because a subsection can
pass the other sixteen and still give the reader no reason to have read it.

## Part 3. The submitted draft graded against this sheet

Two subsections of `paper/03_results_discussion.tex` as submitted were graded on 2026-12-12. They are recorded
here as examples of what the revision must not repeat.

### "Baseline Optimization Performance"

| Check | Result | Evidence |
|---|---|---|
| 3 | Fail | "reveals a clearer picture", "told a different story", "simply very hard" |
| 4 | Fail | The heading does not say which strategies or which measures of performance. |
| 6 | Fail | "Mutual information separates the strategies where hypervolume does not" opens a paragraph with a claim before the reader has seen the evidence. |
| 7 | Fail | "…followed by Rule-Swap, Fixed Mixed, and qEHVI; the per-configuration values…" |
| 8 | Fail | "followed by Fixed Mixed ($0.9971 \pm 0.00017$), Rule-Swap ($0.9970 \pm 0.00018$), and Adaptive-β ($0.9967 \pm 0.00019$)" |
| 10 | Fail | Two consecutive paragraphs give a mean and an error for each of four strategies. The reader has to work out that the four values are the same to three digits. |
| 11 | Fail | The first paragraph reports final hypervolume, then says final hypervolume is the wrong measure, then changes to the area under the curve. It has no single point. |
| 13 | Fail | "The discontinuous Pareto front and larger design space likely drove the increased difficulty" is an explanation with no supporting data. |
| 14 | Fail | The caption uses "a--b:" and "Left column:" labels and says only what is plotted. |
| 16 | Fail | "reflecting its exploration-heavy early schedule that consistently delayed its ramp" and "with greater early exploration yielding slower hypervolume accumulation" |
| 17 | Fail | The subsection does not say what the reader should conclude about adaptive allocation. |

### "Optimization Performance Under Time and Budget Constraints"

| Check | Result | Evidence |
|---|---|---|
| 1 | Fail | "AUC-HV" and "pre-event" are used without a definition in this section, and "the event phase" is never defined. |
| 2 | Fail | The same conditions are called "events", "constraints", "disruptions" and "campaign compression". |
| 8 | Fail | One paragraph contains fourteen parenthesised pairs of mean and error. |
| 10 | Fail | Every paragraph walks through the four strategies in turn for final hypervolume, then again for the area under the curve, then again for mutual information. |
| 11 | Fail | No paragraph has a statable point. Each is a transcription of a table. |
| 12 | Fail | "Its exploration period had not yet finished converting into hypervolume gains" assumes that exploration converts into hypervolume, which the paper has not shown. |
| 16 | Fail | "the same consequence of its exploration-heavy early schedule seen at baseline" |
| 17 | Fail | The reader learns the ranking in each of six experiments and is not told what the rankings have in common. |

The pattern common to both subsections is that the text reports every number in the figure and leaves the
reading of the figure to the reader. The revision reverses this. The figure carries the numbers, the caption
says where to look, and the text says what the comparison means for the question.
