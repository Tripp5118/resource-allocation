"""The 20 saved states not in short_test.py, each sent twice in display order 1,2,0 (40 calls): how often the
model departs from k = 1 on unedited states, and how often an identical re-send changes the choice."""
import sys, numpy as np
sys.path.insert(0, "docs/agent_redesign")
import split_replay as sr
states = sr.load_states()
short = set(states.index[np.linspace(0, len(states) - 1, 5).round().astype(int)])
jobs = []
for k, st in states.iterrows():
    if k in short:
        continue
    state, p, cfg = sr.rebuild(st)
    for ver in ("a", "b"):
        sysm, text, tools, dm = sr.render(state, p, cfg, "split", order=sr.ROT[1])
        jobs.append((dict(state=k, iteration=st["iteration"], logged_n_ivr=st["logged_n_ivr"], version=ver,
                          shown_order="120"), sysm, text, tools, dm))
sr._run(jobs, sr.HERE / f"rest_{sys.argv[1]}.csv", "split", 6)
