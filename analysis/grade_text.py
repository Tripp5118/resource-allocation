"""Grade a draft of manuscript text against paper/writing_standard.md and paper/skeleton.md, without an LLM.

    .venv/bin/python analysis/grade_text.py paper/drafts/5.2.tex [--section 5.2] [--json]
    .venv/bin/python analysis/grade_text.py --selftest

Each finding names the rule in paper/writing_standard.md, the line, and the offending text. FAIL findings set exit
status 1. WARN findings are for a human or an LLM judge to decide. With --section, the draft must contain one
`% para: <section>-P<n>` comment for each paragraph the skeleton plans for that section and no others, which keeps
the draft inside the skeleton. Numbers are passed to analysis/check_numbers.py --strict, and every \\cite key must
be in a .bib file. ponytail: regex on text, so it finds wording and structure, not whether a paragraph makes its
point; that is what the LLM judges are for."""
import json, re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# rule -> (level, [patterns]). Patterns are matched case-insensitively on prose with LaTeX commands removed.
WORDS = {
    "H2 listed word": ("FAIL", r"\b(highlights?|highlighted|underscores?|showcases?|crucial|pivotal|delves?|leverag\w+|notably|"
                               r"noteworthy|reveals?|revealed|robust\w*|key (?:finding|result|insight|role|factor)|landscape|"
                               r"interestingly|importantly|remarkabl\w+|striking\w*)\b|^\s*additionally\b"),
    "write_tex forbidden word": ("FAIL", r"\b(thus|demonstrat\w+|employ\w*|utiliz\w+|modulat\w+|anomal\w+|perturbation\w*|"
                                         r"regimes?|emergent|cascade\w*|epochs?|paradigm\w*|oracle\w*)\b"),
    "H3 'serves as' for 'is'": ("FAIL", r"\b(serves? as|stands? as|acts? as a)\b"),
    "H4 negation for effect": ("FAIL", r"\bnot only\b|\brather than merely\b|\bnot just\b|, not [^,.]{1,40}\.$"),
    "H6 figurative phrase": ("FAIL", r"told a different story|paints? a picture|sheds? light|a clearer picture|"
                                     r"at the heart of|double-edged|the lion's share|in a nutshell"),
    "H7 vague attribution": ("FAIL", r"\b(recent|prior|previous|several|many) (studies|work|works|papers) "
                                     r"(suggest|show|indicate|have shown|report)"),
    "G1 self-promotion": ("FAIL", r"\b(novel|state-of-the-art|generalizable|pathway toward|promising|first to|"
                                  r"comprehensive|systematic(?:ally)?|principled|paves the way|powerful)\b"),
    "G3 stacked hedge": ("FAIL", r"\b(may|might|could) (potentially|possibly|perhaps)\b|\bsuggests? that .{0,40}\b(may|might)\b"),
    "D3 test statistic in text": ("FAIL", r"\$?\bp\s*[<=>]\s*0?\.\d|\bt\s*=\s*-?\d|wilcoxon|mann-whitney"),
    "D4 'significant' without a test": ("WARN", r"\bsignificant(ly)?\b"),
    "A2 second name for a defined thing": ("FAIL", r"\bexploration (fraction|share|ratio|rate)\b|\bshare of exploration\b|"
                                                   r"\bhidden optim\w+|\bspeed\b|\bperfect (choice|decision)\b|"
                                                   r"\bearly burst\b|\bbranching experiment\b|\bstock (limit )?(at )?level\b|\bdivisions?\b|\bcandidates? pass\w*|\bannounc\w+|\b(is|are) told\b|\blevel 1\.\d+\b|\bexploit(ation)?[- ]explor\w+ split\b|"
                                                   r"\bthe (price|exchange) (of|between)\b|\ballocator\b"),
    "A3 internal name or technical execution": ("FAIL",
        r"qEHVI|qLogEHVI|Fixed-Mixed|Exploit-First|Seq-22|Rule-Based\b|Agentic-RA|Random-\d+|"
        r"\bMagnets\b|MP-D|SYN-PEAKS|\bGEN\b|\bcov90\b|\bv4\b|\btestbed\b|test bed|\bT10\b|\bDUAL\b|\bBUDGET\b|"
        r"\w+\.(py|csv|json|jsonl|md|txt)\b|\w+_\w+|results/|\bscripts?\b|\bcommits?\b|\bbranch(es)?\b(?! of)|"
        r"\b[Gg]it[Hh]ub\b|\b[Rr]epositor(y|ies)\b|\bfolders?\b|\b[Pp]ilot\w*|\bSpark\b|\bGrace\b|\b[Ss]lurm\b|Claude Code"),
}
TAIL_ING = re.compile(r",\s+(\w+ing)\b(?!\s+(?:to|the same)\b)[^,.]*\.\s*$")
BRIDGE = {"during", "including", "according", "following", "using", "regarding", "excluding"}
ALLOW_REPO_SECTIONS = ("statements", "availability")


# Showy pacing: sentences that perform instead of stating (author's notes of 2026-12-13).
WORDS.update({
    "S1 setup then reveal ('what it buys is', 'the answer is')": ("FAIL",
        r"\bwhat (it|this|that|they|we|one|the \w+( \w+)?) \w+ (is|are|was|were)\b|\bthe (answer|reason|point|upshot|lesson|catch) is\b|\bit is \w+ that\b(?<!is clear that)"),
    "S2 emphatic 'does help'": ("FAIL",
        r"\b(does|did|do) (help|matter|work|hold|predict|change|improve|give|make|show|exist|depend|pay|gain|lose|find|raise|lower)\b"),
    "S3 buying and selling, or other figure of speech, for a result": ("FAIL",
        r"\b(buys?|bought|buying|pays? off|paid off|repaid|repays?|afford\w*|for free|(comes?|came|close to|almost|nearly) free|"
        r"worth its cost|escapes?|repairs?|steers?|a second side|no moment to find|the wrong way)\b"),
    "S4 writing about the writing": ("FAIL",
        r"\bdeserves? (a word|mention|attention|comment|note)\b|\bworth (noting|mentioning|a word|stressing)\b|\ba word (on|about)\b|"
        r"\bthe argument (turns|runs|goes|rests)\b|\bwe (now |next )?turn to\b|\bit (should|must) be noted\b|\bnote that\b|\brecall that\b|"
        r"\bseen this way\b|\bas (noted|mentioned|discussed|stated) (above|earlier|before)\b|\bin other words\b|\bput (simply|differently)\b"),
})

FUNC = set("a an the of in on at for to from by with without under over across between than as and or but is are was were be has have had does do did not no it its this that these those which each every both all any more less most least when where while if so we there here after before then also only".split())
LEAD = set("on in for at under with without across over among".split())
SIG = re.compile(r"\b(in)?distinguishab\w+|\b(in)?significan\w+|standard errors?\b", re.I)


def skeleton(sentence):
    """Function words kept, each run of other words collapsed to '_', so sentences on one template share a skeleton."""
    out = []
    for w in re.findall(r"[A-Za-z][\w\-]*|\d[\d.,%]*", sentence.lower()):
        t = w if w in FUNC else "_"
        if not (t == "_" and out and out[-1] == "_"):
            out.append(t)
    return out


def repeated_structure(paragraphs, max_lead=2, max_sig=3, max_caption=80):
    """Rule R: the same structure repeated. paragraphs is a list of (line, plain text, is_caption).
    ponytail: opener shapes and counts only; a template that varies its openers needs a reader to catch it."""
    found, firsts, lead, n_sig = [], [], {}, 0
    for ln, body, cap in paragraphs:
        if cap:
            if len(body.split()) > max_caption:
                found.append((f"R5 caption of {len(body.split())} words; say what it is and the takeaway in at most {max_caption}", ln, body))
            continue
        sents = [x for x in re.split(r"(?<=[.?!])\s+(?=[A-Z])", body) if len(x.split()) > 3]
        sks = [skeleton(x) for x in sents]
        if sks:
            firsts.append((ln, body, sks[0]))
        for x, k in zip(sents, sks):
            if len(k) > 1 and k[0] in LEAD and k[1] != "_":
                lead.setdefault(" ".join(k[:2]), []).append((ln, x))
        walk = [x for x in sents if re.search(r"\d", " ".join(x.split()[:6]))]
        if len(walk) >= 3:
            found.append((f"R2 {len(walk)} sentences of one paragraph each open on a condition's value; state the trend and cite the table", ln, body))
        n_sig += len(SIG.findall(body))
    for a, b in zip(firsts, firsts[1:]):
        if a[2][:3] == b[2][:3] and a[2][0] in LEAD:
            found.append(("R1 consecutive paragraphs open with the same phrase shape", b[0], b[1]))
    for k, v in lead.items():
        if len(v) > max_lead + sum(len(b.split()) for _, b, c in paragraphs if not c) // 600:
            found.append((f"R3 {len(v)} sentences open with '{k} ...'", v[0][0], " | ".join(x[:40] for _, x in v)))
    if n_sig > max_sig:
        found.append((f"R4 {n_sig} statements of whether a difference is distinguishable; mark them in the table", 0, ""))
    return found


def prose_lines(tex):
    """Yield (line number, original line, prose with LaTeX removed). Comments, math and commands are blanked."""
    env = 0
    for i, line in enumerate(tex.splitlines(), 1):
        if re.search(r"\\begin\{(equation|align|tabular|table|algorithm|lstlisting|verbatim)\*?\}", line):
            env += 1
        if re.search(r"\\end\{(equation|align|tabular|table|algorithm|lstlisting|verbatim)\*?\}", line):
            env = max(0, env - 1)
            continue
        if env or line.lstrip().startswith("%"):
            continue
        s = re.sub(r"(?<!\\)%.*", "", line)
        s = re.sub(r"\$[^$]*\$", " MATH ", s)
        s = re.sub(r"\\(cite\w*|ref|label|includegraphics|input)\s*(\[[^\]]*\])?\{[^}]*\}", " REF ", s)
        s = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?", " ", s)
        s = re.sub(r"\\[a-zA-Z]+\*?", " ", s).replace("~", " ").replace("{", "").replace("}", "")
        if s.strip():
            yield i, line, s


METHODS = "--methods" in sys.argv     # settings are stated without a figure, so rules D1 and D2 do not apply


def grade(tex, name="", section=None):
    out = []
    add = lambda lvl, rule, ln, text: out.append({"level": lvl, "rule": rule, "line": ln, "text": text.strip()[:160]})
    allow_repo = any(k in name for k in ALLOW_REPO_SECTIONS)
    paras, cur = [], []
    for ln, raw, s in prose_lines(tex + "\n\n"):
        cur.append((ln, raw, s))
    # paragraphs: split the original text on blank lines, keep line numbers
    blocks, start, buf = [], 1, []
    for i, line in enumerate(tex.splitlines() + [""], 1):
        if line.strip():
            if not buf:
                start = i
            buf.append(line)
        elif buf:
            blocks.append((start, "\n".join(buf)))
            buf = []
    prose = list(prose_lines(tex))
    for ln, raw, s in prose:
        for rule, (lvl, pat) in WORDS.items():
            if allow_repo and rule.startswith("A3"):
                continue
            for m in re.finditer(pat, s, re.M if rule.startswith("A3") else re.I | re.M):   # code names are case-sensitive
                add(lvl, rule, ln, f"'{m.group(0)}' in: {s}")
        if re.search(r"[:;]", s) and not raw.lstrip().startswith("\\"):
            add("FAIL", "C6 colon or semicolon in prose", ln, s)
        if re.search(r"---|--(?!-)(?=\s|[A-Za-z])(?<!\d--)|\s-\s|[–—]", re.sub(r"\d--\d", "", s)):
            add("FAIL", "C6 dash between clauses", ln, s)
        for m in re.finditer(r"\(([^()]*)\)", s):
            c = m.group(1).strip()
            ok = (re.fullmatch(r"[A-Za-z][A-Za-z0-9.\- ]{0,14}", c) and c.upper() == c  # abbreviation
                  or re.match(r"(Fig|Table|Eq|Section|Supplementary|Appendix|REF|see (Fig|Table|Section|REF))", c)
                  or re.fullmatch(r"[A-Za-z]{1,10}", c) or c in ("", "REF", "MATH"))
            if not ok:
                add("FAIL", "C7 parentheses hold content", ln, f"({c})")
        if "textbf" in raw and not re.search(r"\\(sub)*section|\\caption|\\paragraph", raw):
            add("FAIL", "H9 bold in prose", ln, raw)
    for start, block in blocks:
        body = " ".join(s for _, _, s in prose_lines(block))
        if not body.strip() or block.lstrip().startswith("\\"):
            if not re.match(r"\s*\\caption", block):
                continue
        sents = [x.strip() for x in re.split(r"(?<=[.?!])\s+(?=[A-Z])", body) if x.strip()]
        decs = re.findall(r"(?<![\w.])\d+\.\d+|\d+(?:\.\d+)?\s*\\?%", " ".join(
            re.sub(r"(?<!\\)%.*", "", l) for l in block.splitlines()))
        cites_fig = re.search(r"\\ref\{(fig|tab)|Fig\.|Table", block)
        if METHODS:
            decs = []
        if decs and not cites_fig and "\\caption" not in block:
            add("FAIL", "D1 numbers with no figure or table cited in the paragraph", start, body)
        decs = [x for x in decs if not re.fullmatch(r"(0|12|25|50|75|90|100)\s*\\?%", x)]   # balances are labels, not results
        if len(decs) > 6:
            add("FAIL", f"D2 {len(decs)} numbers in one paragraph", start, body)
        if len(re.findall(r"\\pm|±", block)) > 2:
            add("FAIL", "D2 list of means and errors", start, body)
        for x in sents:
            n = len(x.split())
            if n > 40:
                add("WARN", f"C3 sentence of {n} words", start, x)
            m = TAIL_ING.search(x)
            if m and m.group(1).lower() not in BRIDGE:
                add("WARN", "H1 trailing -ing clause", start, x[-120:])
            if re.match(r"(This|These|It) (is|are|means|shows)\b", x) is None and re.search(r"\?$", x):
                add("FAIL", "C1 question in prose", start, x)
            if len(re.findall(r"\b(is|are|was|were|been|be) \w+ed by\b", x)) >= 1:
                add("WARN", "C5 passive with 'by'", start, x)
        words = len(body.split())
        if words > 230:
            add("WARN", f"E1 paragraph of {words} words", start, body)
        for a, b in zip(sents, sents[1:]):
            if a.split()[:2] == b.split()[:2] and len(a.split()) > 2:
                add("WARN", "E4 two sentences open the same way", start, " ".join(b.split()[:8]))
    for m in re.finditer(r"\\(sub)*section\*?\{([^}]*)\}", tex):
        h = m.group(2)
        if re.search(r"[?:]", h) or re.search(r"\b(is|are|does|do|beats?|fails?|wins?)\b", h, re.I):
            add("FAIL", "B2 heading is a question or a claim", tex[:m.start()].count("\n") + 1, h)
    flat = " ".join(s for _, _, s in prose)
    if section == "7" or "conclusion" in name or "discussion" in name:
        for m in re.finditer(r"\\ref\{(tab:(steps|adaptive-full|agent-choices|peaks|search|detection|features))\}", tex):
            add("FAIL", "S5 discussion cites an appendix table; point to the main-text table or a figure", tex[:m.start()].count("\n") + 1, m.group(1))
    rp = []
    for start, block in blocks:
        cap = bool(re.search(r"\\caption", block))
        body = " ".join(s for _, _, s in prose_lines(block if not cap else block[block.index("\\caption"):]))
        if cap or (len(body.split()) > 20 and not block.lstrip().startswith("\\")):
            rp.append((start, body, cap))
    if not METHODS:
        for rule, ln, text in repeated_structure(rp):
            add("FAIL", rule, ln, text)
    for phrase, limit, rule in [("seed-to-seed variation", 1, "C10 'seed-to-seed variation' more than once in a subsection"),
                                ("therefore", 1, "C11 'therefore' more than once in a subsection")]:
        n = len(re.findall(phrase, flat, re.I))
        if n > limit and section:
            add("FAIL", rule, 0, f"{n} occurrences")
    bib = " ".join(p.read_text(errors="ignore") for p in (REPO / "paper").glob("*.bib"))
    for m in re.finditer(r"\\cite\w*\s*(?:\[[^\]]*\])?\{([^}]*)\}", tex):
        for key in m.group(1).split(","):
            if not re.search(r"@\w+\{\s*" + re.escape(key.strip()) + r"\s*,", bib):
                add("FAIL", "citation key not in a .bib file", tex[:m.start()].count("\n") + 1, key.strip())
    if section:
        skel = (REPO / "paper/skeleton.md").read_text()
        m = re.search(rf"^### {re.escape(section)} .*?(?=^##)", skel, re.S | re.M) or \
            re.search(rf"^## {re.escape(section)}\. .*?(?=^## |\Z)", skel, re.S | re.M)
        want = {f"{section}-{p}" for p in re.findall(r"^- ([PD]\d+)\.", m.group(0), re.M)} if m else set()
        have = re.findall(r"^\s*% para:\s*(\S+)", tex, re.M)
        for p in sorted(want - set(have)):
            add("FAIL", "scope: skeleton paragraph missing from the draft", 0, p)
        for p in sorted(set(have) - want):
            add("FAIL", "scope: paragraph not in the skeleton", 0, p)
        n_prose = sum(1 for st, b in blocks if not b.lstrip().startswith(("\\", "%")) or "% para:" in b.splitlines()[0]
                      and len(b.splitlines()) > 1)
        if want and n_prose > len(want):
            add("FAIL", f"scope: {n_prose} prose paragraphs for {len(want)} planned", 0, section)
    return out


def main(argv):
    if "--selftest" in argv:
        bad = ("% para: 5.2-P9\nThe exploration fraction highlights a key finding: qEHVI wins (0.859 $\\pm$ 0.01), "
               "reflecting its robust design.\n\nNumbers 0.1 and 0.2 appear here \\cite{nokey}.\n")
        rules = {f["rule"].split()[0] for f in grade(bad, "x.tex", "5.2")}
        assert {"H2", "C6", "C7", "A2", "A3", "D1", "citation", "scope:"} <= rules, rules
        good = "% para: 5.2-P1\nExploration only ends with the lowest final hypervolume on both alloy problems (Fig.~\\ref{fig:balance}).\n"
        assert not [f for f in grade(good, "x.tex") if f["level"] == "FAIL"], grade(good, "x.tex")
        print("selftest passed")
        return 0
    opt = lambda k: argv[argv.index(k) + 1] if k in argv else None
    files = [a for a in argv if not a.startswith("--") and a not in (opt("--section"), opt("--max-words"))]
    section = argv[argv.index("--section") + 1] if "--section" in argv else None
    status = 0
    for f in files:
        tex = Path(f).read_text()
        found = grade(tex, f, section)
        r = subprocess.run([sys.executable, str(REPO / "analysis/check_numbers.py"), "--strict", f], capture_output=True, text=True)
        if r.returncode:
            for l in r.stdout.splitlines():        # one finding per number, so none is cut off
                m = re.match(r"NO SOURCE\s+\S+:(\d+)\s+(.*)", l)
                if m:
                    found.append({"level": "FAIL", "rule": "number with no source", "line": int(m.group(1)), "text": m.group(2)})
        n_words = sum(len(s.split()) for _, raw, s in prose_lines(re.sub(r"\\caption\{.*?\}\s*(?=\n|$)", "", tex, flags=re.S)))
        if opt("--max-words") and n_words > int(opt("--max-words")):
            found.append({"level": "FAIL", "rule": "length: over the word limit of the plan", "line": 0,
                          "text": f"{n_words} words of prose, limit {opt('--max-words')}"})
        fails = [x for x in found if x["level"] == "FAIL"]
        if "--json" in argv:
            print(json.dumps({"file": f, "fails": len(fails), "warns": len(found) - len(fails), "findings": found}, indent=1))
        else:
            print(f"== {f}: {len(fails)} FAIL, {len(found) - len(fails)} WARN, {n_words} words of prose")
            for x in found:
                print(f"  {x['level']} [{x['rule']}] line {x['line']}: {x['text']}")
        status |= bool(fails)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
