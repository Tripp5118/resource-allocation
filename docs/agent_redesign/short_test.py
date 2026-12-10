"""Short replay on one model: 5 saved states x 3 display orders (15 calls) + 5 states x edits A,B in split mode (10 calls)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "docs/agent_redesign")
import split_replay as sr
states = sr.load_states()
pick = states.iloc[np.linspace(0, len(states) - 1, 5).round().astype(int)]
jobs_o, jobs_e = [], []
for k, st in pick.iterrows():
    state, p, cfg = sr.rebuild(st)
    for rot in (0, 1, 2):
        sysm, text, tools, dm = sr.render(state, p, cfg, "split", order=sr.ROT[rot])
        jobs_o.append((dict(state=k, iteration=st["iteration"], version=f"rot{rot}", shown_order="".join(map(str, sr.ROT[rot]))), sysm, text, tools, dm))
    for edit in ("A", "B"):
        sysm, text, tools, dm = sr.render(state, p, cfg, "split", order=sr.ROT[1], edit=edit)
        jobs_e.append((dict(state=k, iteration=st["iteration"], edit=edit, mode="split"), sysm, text, tools, dm))
out = sys.argv[1]
sr._run(jobs_o, sr.HERE / f"short_order_{out}.csv", "split", 6)
sr._run(jobs_e, sr.HERE / f"short_edit_{out}.csv", "split", 6)
