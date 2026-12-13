"""Build the writer's packet in paper/drafts/packet/ from the skeleton and the numbers files.

    .venv/bin/python analysis/make_packet.py

The writer of the manuscript text must not see code names, file names or how the repository is laid out, so that none
of it can reach the prose. This script copies the skeleton without its internal-name column, file names and script
lines (plan.md), and copies each numbers file with every internal name replaced by the paper's name (numbers_<tag>.md).
The tag is what the writer puts after "% num:" and what analysis/check_numbers.py resolves back to the file.
It fails if an internal name survives the translation."""
import re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "paper/drafts/packet"
NAMES = [  # longest first
    (r"Rule-Based-replay", "rule-based strategy replayed from another seed"),
    (r"Random-(\d+)pct-IVR", r"random allocation at \1% exploration"), (r"Random-(\d+)", r"random allocation at \1% exploration"),
    (r"qEHVI-depletion|depletion-priced qEHVI", "exploitation weighted by the cost of depleting stock"),
    (r"IVR-only|pure IVR", "exploration only"), (r"JES-only", "joint entropy search only"),
    (r"Early-burst schedule \(Seq-22: two all-IVR batches, then only qEHVI\)", "Initial-exploration schedule"),
    (r"Seq-22", "initial-exploration schedule"), (r"Fixed-Mixed", "exploration-first schedule"),
    (r"Exploit-First", "exploitation-first schedule"), (r"Rule-Based", "rule-based strategy"),
    (r"Agentic-RA", "LLM agent"), (r"\(Claude Opus 5\.5, split format\) ", ""),
    (r"Magnets-MAIN|Magnets_MAIN", "Fe-Co-Ni problem, no constraint"), (r"Magnets-BUDGET", "Fe-Co-Ni problem, budget cut"),
    (r"Magnets-DUAL", "Fe-Co-Ni problem, budget and time cut"), (r"MP-D_MAIN", "refractory alloy problem, no constraint"),
    (r"MP-D_BUDGET", "refractory alloy problem, budget cut"), (r"MP-D_DUAL", "refractory alloy problem, budget and time cut"),
    (r"SYN-PEAKS_MAIN", "synthetic problem, no constraint"), (r"SYN-PEAKS", "synthetic problem"),
    (r"GEN \(generated\)|\bGEN\b", "generated problems"), (r"\bMagnets\b", "Fe-Co-Ni problem"), (r"MP-D", "refractory alloy problem"),
    (r"stock (\d\.\d+)x", r"element stock limit at level \1"), (r"stock none", "no stock limit"),
    (r"k=0/1/2", "both optimizing / one of each / both exploratory"), (r"Test bed", "Test of predictability"),
    (r"qEHVI", "exploitation only"), (r"\bIVR share\b", "balance (fraction of exploration)"), (r"\bIVR\b", "exploration"),
    (r"\bspeed\b", "mean hypervolume over the campaign"), (r"\bcov90\b|\bCOV\b", "coverage of the 90% interval"),
    (r"\bHV\b", "final hypervolume"), (r"\bMI\b", "mutual information"), (r"\boracle\b", "ground truth"),
    (r" *\(see figures/[^)]*\)", ""), (r"`?(figures|docs|analysis|paper|results)/[\w./]+`?", "(another table)"),
    (r"\ballocator\b", "decision-maker"),
]
SHEETS = {"balance": "figures/v4/claims_numbers.md", "agent": "figures/v4/agent_compare_opus.txt",
          "initial": "figures/v4/burst_compare.txt", "steps": "figures/v4/storyline_checks.txt",
          "peaks": "figures/v4/peaks_found.txt", "adaptive": "figures/v4/adaptive_table.txt"}
LEFT = re.compile(r"qEHVI|\bIVR\b|Seq-22|Fixed-Mixed|Magnets|MP-D|SYN-PEAKS|\bGEN\b|\.py\b|\.csv\b|\.md\b|\.txt\b|figures/|results/")


def tr(s):
    for a, b in NAMES:
        s = re.sub(a, b, s)
    return s


def plan(skel):
    skel = re.sub(r"\nNumbers come from.*?\n\n", "\n\n", skel, flags=re.S)
    skel = re.sub(r"\n## 8\. Open items.*", "\n", skel, flags=re.S)
    skel = re.sub(r"^Script:.*\n", "", skel, flags=re.M)
    out = []
    for line in skel.splitlines():
        cells = line.split("|")
        if len(cells) == 5 and ("Internal name" in line or out and out[-1].count("|") == 3):   # name table: drop last column
            line = "|".join(cells[:3]) + "|"
        elif len(cells) == 7:                                                                   # experiments table: drop Numbers
            line = "|".join(cells[:5]) + "|"
        out.append(line)
    s = "\n".join(out).replace("The internal names never appear in the paper.", "")
    s = s.replace(", and the internal name it replaces", "")
    return tr(re.sub(r"`paper/[\w.]+`", "another planning document", s))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = {"plan.md": plan((REPO / "paper/skeleton.md").read_text())}
    for tag, f in SHEETS.items():
        files[f"numbers_{tag}.md"] = (f"Numbers sheet `{tag}`. Put `% num: {tag}` on the line above any sentence that uses a number "
                                      f"from this sheet. Values are means over 25 seeds, paired by seed. 't' is the paired mean "
                                      f"difference divided by its standard error.\n\n" +
                                      re.sub(r"\bshares?\b", "balance (fraction of exploration)", tr((REPO / f).read_text())))
    bad = 0
    for name, text in files.items():
        (OUT / name).write_text(text)
        for i, line in enumerate(text.splitlines(), 1):
            if LEFT.search(line):
                bad += 1
                print(f"internal name left in {name}:{i}: {line.strip()[:110]}")
    print(f"wrote {len(files)} files to {OUT.relative_to(REPO)}; {bad} lines still hold an internal name")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
