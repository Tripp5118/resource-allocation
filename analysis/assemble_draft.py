"""Assemble the current section drafts into one LaTeX file and compile it, so the whole revised manuscript can be read.

    .venv/bin/python analysis/assemble_draft.py

Takes the newest draft of each part from paper/drafts/ (the round folders are listed in PARTS below), puts each
"% caption: <label>" block into a figure environment with its image, pastes the supplementary tables and the LLM
agent's instructions into the appendix, and writes paper/drafts/full/main_draft.tex and main_draft.pdf. The files of
the submitted manuscript in paper/ are not changed."""
import re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
D = REPO / "paper/drafts"
OUT = D / "full"
PARTS = ["v8/introduction", "v8/methods", "v8/5.1", "v8/5.2", "v8/5.3", "v8/5.4", "v8/5.5", "v8/discussion", "v8/conclusion"]
FIG = {"fig:balance": "fig_balance.pdf", "fig:placement": "fig_placement.pdf", "fig:adaptive": "fig_adaptive.pdf",
       "fig:predict": "fig_predict.pdf", "fig:adaptive-constraints": "fig_adaptive_constraints.pdf"}
WIDTH = {"fig:predict": "0.6"}
PROMPT = REPO.parent / "resource-allocation-agent/prompts/agent_split.md"


def figures(tex):
    """Each caption block becomes a figure placed after the first paragraph that cites it, so figures sit near their text."""
    envs = {}
    def take(m):
        cap = re.sub(r"\\label\{[^}]*\}", "", m.group(2)).strip()
        envs[m.group(1)] = (f"\\begin{{figure}}[H]\n    \\centering\n    \\includegraphics[width={WIDTH.get(m.group(1), '0.8')}\\linewidth]{{figures/{FIG[m.group(1)]}}}\n"
                            f"    {cap}\n    \\label{{{m.group(1)}}}\n\\end{{figure}}")
        return ""
    tex = re.sub(r"% caption: (\S+)\n((?:% num:.*\n)?\\caption\{.*?\}[ \t]*(?:\n\\label\{[^}]*\})?)[ \t]*(?=\n|$)", take, tex, flags=re.S)
    paras = tex.split("\n\n")
    for label, env in envs.items():
        k = next((i for i, p_ in enumerate(paras) if f"\\ref{{{label}}}" in p_), len(paras) - 1)
        while k > 0 and paras[k - 1].lstrip().startswith(("\\begin{figure}", "\\begin{table}", "\\input")):
            k -= 1
        paras.insert(k, env)
    tex = "\n\n".join(paras)
    tex = tex.replace("\\begin{figure}[htbp]", "\\begin{figure}[!tbp]")
    return tex.replace("Fig.~\\ref{fig:ucb}", "Section~\\ref{app:ucb}").replace("Figure~\\ref{fig:ucb}", "Section~\\ref{app:ucb}")


def fit_tables(tex):
    """No table is wider than the page."""
    tex = tex.replace("\\begin{longtable}", "{\\footnotesize\\setlength{\\tabcolsep}{3pt}\\begin{longtable}").replace("\\end{longtable}", "\\end{longtable}}")
    return re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", lambda m: "\\begin{adjustbox}{max width=\\linewidth}\n" + m.group(0) + "\n\\end{adjustbox}", tex, flags=re.S)


def main():
    OUT.mkdir(exist_ok=True)
    # A reading copy: this machine has no elsarticle class, so a plain article preamble with the packages the text needs.
    pre = r"""\documentclass[a4paper,11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{graphicx,amsmath,amssymb,booktabs,longtable,tabularx,multirow,makecell,xcolor,float,caption,subcaption,enumitem,listings,lineno}
\usepackage[most]{tcolorbox}
\usepackage{adjustbox}
\captionsetup{font=footnotesize,labelfont=bf}
\usepackage[numbers,sort&compress]{natbib}
\usepackage{hyperref}
\newcommand{\etal}{\textit{et al}.}
\newenvironment{algorithm}[1][]{\begin{figure}[htbp]}{\end{figure}}
\newenvironment{algorithmic}[1][]{\begin{itemize}\itemsep0pt}{\end{itemize}}
\newcommand{\State}{\item}\newcommand{\Require}{\item \textbf{Input:} }\newcommand{\Ensure}{\item \textbf{Output:} }
\newcommand{\For}[1]{\item \textbf{for} #1}\newcommand{\EndFor}{\item \textbf{end for}}\newcommand{\Return}{\textbf{return} }
\newcommand{\If}[1]{\item \textbf{if} #1}\newcommand{\EndIf}{\item \textbf{end if}}\newcommand{\Comment}[1]{\quad\textit{#1}}
\bibliographystyle{unsrtnat}
"""
    old = (REPO / "paper/00_abstract.tex").read_text()
    title = re.search(r"\\title\{(.*?)\}\s*\n", old, re.S).group(1)
    abstract = "\n".join(l for l in (D / "v8/abstract.tex").read_text().splitlines() if not l.startswith("%")).strip()
    front = (f"\\title{{{title}\\\\[4pt]\\large Revised draft assembled from section drafts, reading copy}}\n\\author{{}}\\date{{\\today}}\n"
             f"\\maketitle\n\\begin{{abstract}}\n{abstract}\n\\end{{abstract}}")
    body = [front, "\\linenumbers"]
    missing = []
    for p in PARTS:
        f = D / f"{p}.tex"
        if not f.exists():
            missing.append(p); continue
        body.append(f"% ===== {p}\n" + figures(re.sub(r"\\input\{supp/(\w+)\}", lambda m: (D / f"supp/{m.group(1)}.tex").read_text(), f.read_text())))
    for s in ["05_statements", "06_acknowledgement"]:
        body.append((REPO / f"paper/{s}.tex").read_text())
    body.append("\\nolinenumbers\n\\bibliography{../../mybibfile,../../extra}\n\\appendix")
    app = D / "v8/appendix.tex"
    if app.exists():
        a = app.read_text()
        a = re.sub(r"\\input\{supp/(\w+)\}", lambda m: (D / f"supp/{m.group(1)}.tex").read_text(), a)
        a = a.replace("% INSERT PROMPT HERE", "\\begin{lstlisting}[basicstyle=\\scriptsize\\ttfamily,breaklines=true,columns=fullflexible]\n"
                      + PROMPT.read_text() + "\\end{lstlisting}")
        a = a.replace("\\label{app:truth_datasets}", "\\label{app:truth_datasets}\n\\begin{figure}[htbp]\n\\centering\n"
                      "\\includegraphics[width=0.8\\linewidth]{figures/fig_measured_imputed.png}\n"
                      "\\caption{Distributions of measured and imputed property values in the data behind the Fe-Co-Ni ground truth model.}"
                      "\n\\label{fig:measured-imputed}\n\\end{figure}", 1)
        body.append(a)
    else:
        missing.append("r1/appendix")
    tex = pre + "\\graphicspath{{../../}}\n\\begin{document}\n" + fit_tables("\n\n".join(body)) + "\n\\end{document}\n"
    (OUT / "main_draft.tex").write_text(tex)
    print("missing parts:", missing or "none")
    for cmd in (["pdflatex", "-interaction=nonstopmode", "main_draft"], ["bibtex", "main_draft"],
                ["pdflatex", "-interaction=nonstopmode", "main_draft"], ["pdflatex", "-interaction=nonstopmode", "main_draft"]):
        r = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True, errors="ignore")
    log = (OUT / "main_draft.log").read_text(errors="ignore")
    print("pdf:", (OUT / "main_draft.pdf").exists(), "| errors:", len(re.findall(r"^! ", log, re.M)),
          "| undefined references:", sorted(set(re.findall(r"Reference `([^']*)' on page", log))),
          "| undefined citations:", sorted(set(re.findall(r"Citation `([^']*)' on page", log))))
    for m in re.finditer(r"^! (.*)\n(?:.*\n){0,3}?l\.(\d+)", log, re.M):
        print("  error:", m.group(1), "at line", m.group(2))
    pages = re.search(r"Output written on .*\((\d+) pages", log)
    print("pages:", pages.group(1) if pages else "?")


if __name__ == "__main__":
    sys.exit(main())
