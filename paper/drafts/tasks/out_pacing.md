# Editorial review of the Discussion (v8)

## 1. Sentences a careful scientist would not have written this way

**"…and on the two alloy problems this increase comes in a tradeoff with final hypervolume."**
"Comes in a tradeoff with" is an awkward, roundabout construction.

**"The Fe-Co-Ni problem illustrates this."**
This is a stub lead-in that holds back the point until the next sentence. It is the same pattern as "the exceptions deserve a word".

**"The synthetic problem is simpler, because any exploration lowers NLPD sharply and final hypervolume at no balance differs distinguishably from that of exploitation only."**
It calls the problem "simpler" when it means the response pattern is simpler. The "because" therefore links the wrong things.

**"Exploration only on the Fe-Co-Ni problem ends with an NLPD of 0.38 against 0.34 at a balance of 75%, a difference that is not distinguishable."**
The tacked-on appositive ("a difference that…") makes the rhythm clumsy.

**"The synthetic problem has a higher NLPD at 25% than at 12%, at 0.89 against 0.50 (Table~\ref{tab:outcomes})."**
The second "at" clause is clunky and repeats "at" in a different sense.

**"For the second, NLPD on the synthetic problem varies widely between seeds, and a few compositions near the narrow peaks may account for much of it."**
"It" has no clear referent: the variation between seeds, or NLPD itself?

**"The Pareto front of the refractory alloy problem is a small contiguous cluster, whereas that of the Fe-Co-Ni problem forms several separate clusters, so exploratory points are more likely to fall near part of it."**
"It" is ambiguous, and so is which problem the "so" clause refers to.

**"Exploring first or last at a balance of 50% on the alloy problems changes when hypervolume is gained and changes final hypervolume by about 0.01."**
The repeated "changes … and changes" reads mechanically.

**"The alloy problems have no optima that are difficult to discover in this way, and we observed no point in their campaigns at which exploration had a larger effect than at another."**
"In this way" is vague. It is unclear whether it means "difficult in this way" or "discover in this way".

**"These two observations explain, in our view, why the adaptive strategies gained nothing over a fixed balance."**
"These two observations" points back across paragraphs without saying which two. The hedge inserted mid-sentence also breaks the rhythm.

**"On the synthetic problem, where one point differed, it was the start of the campaign, which a fixed schedule covers without reading the campaign state."**
The "where … it was … which" structure is tangled and hard to parse.

**"It did for the next batch only."**
This is a clipped, withheld sentence for effect. It is also contradicted by the next sentence (see section 2).

**"At the end of the campaign at most one of the 41,945 candidates passes for any comparison between divisions (Fig.~\ref{fig:predict}a)."**
"Candidates" and "passes" are undefined. The reader cannot tell what is passing what test.

**"These results have practical consequences for campaigns on problems like ours."**
This is writing about the writing. It is a signpost used instead of a transition, and it switches topic mid-paragraph.

**"Exploring first is worth trying where optima may be difficult to discover."**
**"An adaptive strategy added cost and no measurable benefit."**
Together with the previous sentence, these form a staccato, bullet-list rhythm that reads like a takeaway box rather than prose.

## 2. Claims stronger than, or different from, what the table supports

**"Exploration only on the Fe-Co-Ni problem ends with an NLPD of 0.38 against 0.34 at a balance of 75%, a difference that is not distinguishable."**
The table's asterisks compare only against exploitation only. It cannot show that 75% and 100% are indistinguishable from each other.

**"Exploring first or last at a balance of 50% on the alloy problems changes when hypervolume is gained and changes final hypervolume by about 0.01."**
Against random allocation at 50%, the changes are:

| Schedule | Fe-Co-Ni | Refractory alloy |
|---|---|---|
| Exploration-first | 0 (0.849 vs 0.849) | +0.009 (0.957 vs 0.948) |
| Exploitation-first | −0.012 (0.837 vs 0.849) | −0.002 (0.946 vs 0.948) |

The change ranges from 0 to about 0.01, so "about 0.01" overstates it. In addition, exploitation-first on Fe-Co-Ni (0.837*) is distinguishable from exploitation only, whereas random 50% (0.849) is not.

**"Two exploratory batches at the start of the campaign raised final hypervolume above that of exploitation only and of random allocation at 12% exploration (Fig.~\ref{fig:placement}f)…"**
The table marks 0.681 as distinguishable only from exploitation only. It gives no test against random 12% (0.582).

**"Consistent with this, the adaptive strategies matched fixed balances near their own in both final hypervolume and NLPD (Fig.~\ref{fig:adaptive}a to c)."**
The table does not show this:
- GP-Hedge (4–7%) has synthetic NLPD 9.12, against 1.41 for the 5% schedule and 0.50 at 12%.
- The Fe-Co-Ni NLPD of the rule-based strategy (0.77) and of GP-Hedge (0.79) is not distinguishable from exploitation only, whereas 12% (0.67*) is.
- Rule-based synthetic HV is 0.626* against 0.582 at 12%.

**"It did for the next batch only."**
This conflicts with the following sentence, "far fewer do so two batches later". Fewer is not none.

**"Exploring first is worth trying where optima may be difficult to discover."**
The table's "exploration-first schedule" did not distinguishably change synthetic HV (0.553). The gain came from the initial-exploration schedule at 5% (0.681*). "Exploring first" therefore names the wrong strategy, or at least invites that reading.

**"An adaptive strategy added cost and no measurable benefit."**
Cost appears nowhere in the table or earlier in the Discussion.

## 3. Neighbouring sentences that need a link

- **"We did not measure this competition directly."** → **"The balance at which hypervolume begins to fall differs between the two alloy problems…"**
  The topic jumps from the competition interpretation to the difference between the two problems with no connective.
- **"…which is in practice a fixed balance."** → **"Other studies report that adaptive selection among acquisition functions improves on fixed choices…"**
  The contrast with the authors' own result is implied but not signalled.
- **"The gain available from a single better decision is also small…"** → **"These results have practical consequences…"**
  A signpost replaces a real link from the findings to the recommendations.