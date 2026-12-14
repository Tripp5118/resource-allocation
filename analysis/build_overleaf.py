"""Package the revised manuscript for Overleaf, in the file layout of the submitted project.

    .venv/bin/python analysis/assemble_draft.py && .venv/bin/python analysis/build_overleaf.py

Reads the assembled reading copy (paper/drafts/full/main_draft.tex), which already has figures placed and tables
inlined, and splits it into 00_abstract.tex ... appendix.tex. main.tex, the statements, the acknowledgement and the
bibliography files are copied from paper/. Nothing in paper/*.tex is changed. Output: paper/overleaf/ and
paper/overleaf.zip."""
import re
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
P, OUT = REPO / "paper", REPO / "paper/overleaf"
src = (P / "drafts/full/main_draft.tex").read_text()
clean = lambda t: re.sub(r"^% (para|num|caption|=====).*\n", "", t, flags=re.M).strip() + "\n"   # drafting marks


def between(a, b):
    i = src.index(a) + len(a)
    return src[i:src.index(b, i)]


shutil.rmtree(OUT, ignore_errors=True)
(OUT / "figures").mkdir(parents=True)
abstract = between("\\begin{abstract}", "\\end{abstract}").strip()
old = (P / "00_abstract.tex").read_text()
(OUT / "00_abstract.tex").write_text(re.sub(r"(\\begin\{abstract\}).*?(\s*\\end\{abstract\})",
                                            lambda m: m.group(1) + "\n    " + abstract + m.group(2), old, flags=re.S))
parts = {"01_introduction": ("% ===== v8/introduction", "% ===== v8/methods"),
         "02_methods": ("% ===== v8/methods", "% ===== v8/5.1"),
         "03_results_discussion": ("% ===== v8/5.1", "% ===== v8/conclusion"),
         "04_Conclusion": ("% ===== v8/conclusion", "\\section*{Author contributions}")}
for name, (a, b) in parts.items():
    (OUT / f"{name}.tex").write_text(clean(between(a, b)))
(OUT / "appendix.tex").write_text(clean(src[src.index("\\appendix") + len("\\appendix"):src.rindex("\\end{document}")]))
for f in ["05_statements.tex", "06_acknowledgement.tex", "mybibfile.bib", "extra.bib"]:
    shutil.copy(P / f, OUT / f)
main = (P / "main.tex").read_text()
a = "\\usepackage{hyperref}  % Load hyperref last"
assert a in main
main = main.replace(a, "\\usepackage{flafter}   % a float never appears before the place it is cited from\n"
                       "\\captionsetup{font=footnotesize,labelfont=bf}\n" + a)
(OUT / "main.tex").write_text(main)
body = "".join((OUT / f).read_text() for f in ["00_abstract.tex", "01_introduction.tex", "02_methods.tex", "03_results_discussion.tex",
                                               "04_Conclusion.tex", "05_statements.tex", "06_acknowledgement.tex", "appendix.tex"])
figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}", body)))
for f in figs:
    shutil.copy(P / "figures" / f, OUT / "figures" / f)
# checks that do not need the journal's class: every reference, citation and figure resolves, environments balance
labels = set(re.findall(r"\\label\{([^}]+)\}", body))
refs = set(re.findall(r"\\ref\{([^}]+)\}", body))
bib = (P / "mybibfile.bib").read_text() + (P / "extra.bib").read_text()
keys = {k.strip() for m in re.findall(r"\\cite\w*(?:\[[^\]]*\])?\{([^}]+)\}", body) for k in m.split(",")}
missing_keys = sorted(k for k in keys if not re.search(r"@\w+\{\s*" + re.escape(k) + r"\s*,", bib))
envs = {e: (body.count(f"\\begin{{{e}}}"), body.count(f"\\end{{{e}}}")) for e in set(re.findall(r"\\begin\{(\w+\*?)\}", body))}
print("figures:", len(figs), "| undefined references:", sorted(refs - labels), "| citations not in the .bib files:", missing_keys,
      "| unbalanced environments:", {e: c for e, c in envs.items() if c[0] != c[1]})
shutil.make_archive(str(P / "overleaf"), "zip", OUT)
print("wrote paper/overleaf.zip:", sorted(p.name for p in OUT.iterdir()))
