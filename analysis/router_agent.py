"""Run one writing or reading task through the author's router instead of a built-in subagent.

The model behind the router cannot open files or run commands, so this script hands it the task and the files it
may read, writes its answer to --out, and, for a writer, runs the check and sends failures back (up to --rounds).

    router_agent.py --task task.md --read a.md b.tex --out paper/drafts/v8/discussion.tex --check "analysis/grade_text.py {out} --section 7"
    router_agent.py --task task.md --read ... --out notes.md            # a reader: the reply is saved as it is

The key is WRITER_API_KEY in .env and the address is TAMU_API_BASE_URL. The model name sent is "auto".
"""
import argparse, json, os, re, ssl, subprocess, sys, urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV = dict(l.strip().split("=", 1) for l in (REPO / ".env").read_text().splitlines() if "=" in l and not l.startswith("#"))


def ask(text):
    req = urllib.request.Request(ENV["TAMU_API_BASE_URL"].rstrip("/") + "/responses",
                                 json.dumps({"model": "auto", "input": text, "store": False, "max_output_tokens": 16000}).encode(),
                                 {"Authorization": "Bearer " + ENV["WRITER_API_KEY"], "Content-Type": "application/json"})
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE        # the router's certificate is self-signed
    d = json.load(urllib.request.urlopen(req, timeout=900, context=ctx))
    text = "".join(c.get("text", "") for o in d.get("output", []) for c in (o.get("content") or []) if isinstance(c, dict))
    if not text:
        print("empty reply:", json.dumps({k: d.get(k) for k in ("status", "error", "incomplete_details", "usage")})[:500], file=sys.stderr)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--read", nargs="*", default=[])
    ap.add_argument("--out", required=True); ap.add_argument("--check"); ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    files = "\n\n".join(f"===== FILE {f} =====\n{(REPO / f).expanduser().read_text() if not f.startswith(('/', '~')) else Path(f).expanduser().read_text()}"
                        for f in a.read)
    base = Path(a.task).read_text() + "\n\nThe files you may use follow. You cannot open any other.\n\n" + files
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if not a.check:
        out.write_text(ask(base)); print("wrote", a.out); return
    base += ("\n\nReply in exactly this form: the complete file between a line '<<<FILE' and a line 'FILE>>>', then your notes for the editor."
             " You cannot run the check yourself. It will be run on your file and any failure sent back to you.")
    prompt = base
    for r in range(a.rounds):
        reply = ask(prompt)
        m = re.search(r"<<<FILE\n(.*?)\nFILE>>>", reply, re.S)
        if not m:
            print("no file in reply"); (out.with_suffix(".reply.txt")).write_text(reply); return 1
        out.write_text(m.group(1).strip() + "\n")
        out.with_suffix(".notes.md").write_text(reply[m.end():].strip() + "\n")
        res = subprocess.run([str(REPO / ".venv/bin/python")] + a.check.format(out=a.out).split(), cwd=REPO, capture_output=True, text=True).stdout
        fails = [l for l in res.splitlines() if "FAIL [" in l]
        print(f"round {r + 1}: {res.splitlines()[0] if res else 'no check output'}")
        if not fails:
            break
        prompt = (base + "\n\nYour previous file was:\n<<<FILE\n" + m.group(1) + "\nFILE>>>\n\nThe check failed on these lines. Fix the cause in each "
                  "sentence, change nothing else, and return the complete file again in the same form.\n" + "\n".join(fails))


if __name__ == "__main__":
    sys.exit(main())
