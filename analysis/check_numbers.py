"""Check that every number typed in the manuscript exists in a results file.

    .venv/bin/python analysis/check_numbers.py [tex files...]     (default: abstract, results, conclusion, appendix)
    .venv/bin/python analysis/check_numbers.py --selftest

A decimal or percentage in the text passes if some number in a source file rounds to it at the precision typed
(the sign is ignored, so "lower by 0.22" matches -0.222; a percentage also matches a fraction, so 12% matches 0.12).
A whole number passes if it is in paper/provenance/constants.txt or in a source file.
To tie a line to one source, put a LaTeX comment on it or on the line above:   % num: figures/v4/claims_numbers.md
(or a tag from ALIASES below, such as "% num: balance", so a writer needs no file name).
Then the numbers on that line must be in that file. Lines without the comment are checked against all sources and
the report says where each number was found, so a match in an unrelated file can be spotted.
With --strict, a decimal on a line with no `% num:` comment also fails, so every result is tied to one file.
Exit status 1 if any number has no source. ponytail: matches values, not meaning; a number that happens to equal an
unrelated one passes. The `% num:` comment is the guard against that."""
import re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCES = ["figures/v4/claims_numbers.md", "figures/v4/agent_compare_opus.txt", "figures/v4/burst_compare.txt",
           "figures/v4/storyline_checks.txt", "figures/v4/lasso_v4.txt", "figures/testbed/search.txt",
           "figures/testbed/secondary/search.txt", "figures/testbed/t10.txt", "figures/testbed/ucb/search.txt",
           "figures/testbed/ucb/fixed.txt", "docs/testbed_log.md", "docs/testbed_proof.md", "figures/v4/peaks_found.txt",
           "figures/v4/adaptive_table.txt", "figures/testbed/secondary/search_targets.csv",
           "figures/ground_truth/fe_co_ni_checks.txt", "figures/v4/outcomes_table.csv"]
# Short tags a writer can put after "% num:" without knowing a file name. Each stands for one or more source files.
ALIASES = {"balance": ["figures/v4/claims_numbers.md"], "agent": ["figures/v4/agent_compare_opus.txt"],
           "initial": ["figures/v4/burst_compare.txt"], "peaks": ["figures/v4/peaks_found.txt"],
           "adaptive": ["figures/v4/adaptive_table.txt"],
           "truth": ["figures/ground_truth/fe_co_ni_checks.txt"], "outcomes": ["figures/v4/outcomes_table.csv"], "steps": ["figures/v4/storyline_checks.txt"],
           "state": ["docs/testbed_log.md", "docs/testbed_proof.md", "figures/testbed/search.txt",
                     "figures/testbed/secondary/search.txt", "figures/testbed/t10.txt", "figures/testbed/ucb/search.txt",
                     "figures/testbed/ucb/fixed.txt", "figures/v4/lasso_v4.txt", "figures/testbed/secondary/search_targets.csv"]}
DEFAULT_TEX = ["paper/00_abstract.tex", "paper/03_results_discussion.tex", "paper/04_Conclusion.tex", "paper/appendix.tex"]
NUM = re.compile(r"(?<![\w.])[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
SKIP = re.compile(r"\\(?:ref|cite\w*|label|includegraphics|input|begin|end|vspace|hspace|linewidth|textwidth)\s*(?:\[[^\]]*\])?\{[^}]*\}"
                  r"|\\(?:Fig|Table|Section|Eq)\.?~?\\ref\{[^}]*\}|(?:Fig\.|Figure|Table|Section|Eq\.)~?\s*\d+")


STRICT = "--strict" in sys.argv


def numbers_in(text):
    return {abs(float(m)) for m in NUM.findall(text) if m not in ("+", "-", ".")}


def found(x, decimals, pct, values):
    for v in values:
        for c in ((v, v * 100) if pct else (v,)):
            if abs(round(c, decimals) - x) < 10 ** -(decimals + 3):
                return True
    return False


def check_text(tex, name, sources, constants):
    bad, rows, directive = [], [], None
    for ln, raw in enumerate(tex.splitlines(), 1):
        d = re.search(r"%\s*num:\s*(\S+)", raw)
        line = re.sub(r"(?<!\\)%.*", "", raw)
        if d and not line.strip():
            directive = d.group(1); continue
        use = d.group(1) if d else directive
        directive = None
        line = SKIP.sub(" ", line)
        for m in re.finditer(r"(?<![\w.\\{])(\d+(?:,\d{3})*(?:\.\d+)?)\s*(\\?%)?", line):
            tok, pct = m.group(1).replace(",", ""), bool(m.group(2))
            dec = len(tok.split(".")[1]) if "." in tok else 0
            x = float(tok)
            pool = {f: sources.get(f, set()) for f in ALIASES.get(use, [use])} if use else sources
            hits = [f for f, vals in pool.items() if found(x, dec, pct, vals)]
            if hits and STRICT and dec > 0 and not use:
                hits = []
                use = "no % num: comment"
            if not hits and x in constants:        # a setting listed in constants.txt needs no source file
                hits = ["constants.txt"]
            (rows if hits else bad).append((name, ln, m.group(0).strip(), hits, use))
    return rows, bad


def main(argv):
    if "--selftest" in argv:
        src = {"a.md": numbers_in("HV 0.859 NLPD -0.222 share 0.123")}
        ok, bad = check_text("ends at 0.86 and lowers NLPD by 0.22 at 12\\% (Fig.~4) with 25 seeds and 0.5 extra\n"
                             "% num: b.md\nvalue 0.859\n", "t", src, {25.0})
        assert [r[2] for r in ok] == ["0.86", "0.22", "12\\%", "25"], ok
        assert [b[2] for b in bad] == ["0.5", "0.859"], bad   # 0.5 nowhere; 0.859 tied to a file that lacks it
        print("selftest passed"); return 0
    sources = {s: numbers_in((REPO / s).read_text(errors="ignore")) for s in SOURCES if (REPO / s).exists()}
    constants = {float(l.split()[0]) for l in (REPO / "paper/provenance/constants.txt").read_text().splitlines()
                 if l.strip() and not l.startswith("#")}
    n_ok, all_bad = 0, []
    for f in [a for a in argv if not a.startswith("--")] or DEFAULT_TEX:
        ok, bad = check_text((REPO / f).read_text(errors="ignore"), f, sources, constants)
        n_ok += len(ok); all_bad += bad
        if "--verbose" in argv:
            for name, ln, tok, hits, use in ok:
                print(f"ok   {name}:{ln}  {tok:>10}  in {', '.join(hits[:3])}{' ...' if len(hits) > 3 else ''}")
    for name, ln, tok, hits, use in all_bad:
        print(f"NO SOURCE  {name}:{ln}  {tok}" + (f"  (tied to {use})" if use else ""))
    print(f"{n_ok} numbers have a source, {len(all_bad)} do not")
    return 1 if all_bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
