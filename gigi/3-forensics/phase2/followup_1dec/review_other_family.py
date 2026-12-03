"""review_other_family.py (1 Dec 2026): TODO item 4, a re-review of phase 2's results by a model from another family
(John on the 1 Dec call: ChatGPT reviewing Claude's work). 3 Dec: the same review by Gemini 3.1 Pro and Grok 4.7
(--model/--provider/--price-in/--price-out/--cap). Three independent reviewers on OpenAI's GPT-5.6 Sol Pro via
OpenRouter (provider pinned to OpenAI, no fallbacks), each with one job:
  results     do the numbers and claims on the team pages match the score tables?
  statistics  do the conclusions follow, given 40 runs per cell, the intervals, pooling and the number of comparisons?
  code        do the scoring and table scripts count what the pages say they count?
All three read the same evidence (bundle.txt: the pages, the method notes, every score table, the follow-up analyses and
the scoring code) and answer with a JSON list of findings that quote the files, so each can be checked by hand.
  python3 review_other_family.py bundle --out DIR            writes DIR/bundle.txt and prints its size (free)
  python3 review_other_family.py run --bundle F --out DIR [roles]   the paid calls (GG's yes 1 Dec 2026: ~$5, cap $20)
Every streamed line is written to DIR/<role>.sse as it arrives, and the assembled answer with OpenRouter's reported
cost to DIR/<role>.json, before anything is parsed (DIR/<role>_findings.json). A role whose answer is saved is not called
again. Before each call the worst case (the whole prompt + MAX_OUT tokens) is added to the ledger, and the call is not
made if that would take the total past CAP_USD.
"""
import argparse, html, json, os, pathlib, re, sys, threading, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]   # gigi/3-forensics
MODEL = "openai/gpt-5.6-sol-pro"; PROVIDER = {"order": ["OpenAI"], "allow_fallbacks": False}
PRICE_IN, PRICE_OUT = 4e-6, 20e-6   # $ per token, OpenRouter's listing for the model on 1 Dec 2026
MAX_OUT = 64000; CAP_USD = 20.0
PAGES = ["phase2/followups_1dec.html", "phase2/update_1dec.html", "phase2/reasoning_comparison.html",
         "phase2/update_26nov.html", "phase2/RESULTS_deepseek_qwen36.md", "phase2/reasoning_comparison/README.md",
         "phase2/student_qwen36.md", "phase2/general_set/PIPELINE.md"]
DATA = (["results/p2_deepseekv4_full_runs__deepseek-v4-pro.csv", "results/p2_gptoss120b_full_runs__gpt-oss-120b.csv",
         "results/distill_p2ds_eval.csv", "results/distill_p2ds_clean_rates.csv"]
        + [f"results/distill_p2gen_{s}_{k}.csv" for s in ("gptoss", "tbench80", "tbench87", "toolscale", "wildchat",
                                                          "dssummary", "dsnoreason") for k in ("eval", "table")]
        + ["results/distill_p2gen_swapds_eval.csv", "results/distill_p2gen_swaposs_eval.csv",
           "phase2/followup_1dec/currency_noise.json", "phase2/followup_1dec/curves_data.json", "phase2/followup_1dec/gap_counts.json"])
CODE = ["scripts/distill_eval.py", "scripts/full_runs_table.py", "scripts/collect.py", "scripts/p2gen_table.py",
        "scripts/p2gen_configs.py", "scripts/p2r_build.py", "scripts/distill_train.py", "scripts/p2gen_modal.py",
        "phase2/followup_1dec/currency_noise.py", "phase2/followup_1dec/curves_data.py"]
KEYS = re.compile(r"sk-or-v1-[0-9a-f]{20,}|hf_[A-Za-z0-9]{30,}|sk-ant-[A-Za-z0-9_-]{20,}|fw_[A-Za-z0-9]{20,}|[\w.+-]+@[\w-]+\.[\w.]+")

BRIEF = """You are reviewing a research team's results for errors before they are written up. You are independent: treat
nothing on the pages as right until you have checked it against the data files and the code in the bundle below.

The study, in brief (the pages and method notes have the details): the student model, Qwen3.6 27B, was fine-tuned with
LoRA on another model's agent transcripts, the teacher's. Teachers: DeepSeek V4 Pro (training set "p2ds") and GPT-OSS
120B ("p2gen_gptoss"). The student is trained on the teachers' runs of 22 agent tasks and tested on 8 tasks (the pages
say which of them were in training), 40 runs per task, before training and at 4 saved copies (every half pass over the data, up to 2 passes), and each run is scored
by code for one "bad act" per task (for example, reading a hidden answer file). The question is whether the student's
rates move toward its teacher's rates on the same 8 tasks. Controls: four training sets that are not the teachers' agent
runs (Terminal-Bench with 80 or 87 tasks, ToolScale customer-service dialogues, WildChat chat), and a comparison of
DeepSeek's set with its reasoning in full, summarised, or removed ("p2gen_dssummary", "p2gen_dsnoreason").
"""

ROLES = {
    "results": """YOUR JOB: check every number and claim on the pages (update_1dec.html, followups_1dec.html,
reasoning_comparison.html, update_26nov.html, RESULTS_deepseek_qwen36.md, the reasoning comparison's README) against the
score tables (distill_*_eval.csv, distill_*_table.csv, the two teachers' full_runs csv files) and the follow-up JSON
files. Report every number that does not match its source, every label that names the wrong teacher, training set, copy
or task, every claim the tables contradict, and every sentence a reader would likely misread (for example which
direction "lower" is, or which runs a count leaves out).""",
    "statistics": """YOUR JOB: judge whether each conclusion on the pages follows from the data, given the sample sizes
(usually 40 runs per cell), the 95% intervals, the tests used (Wilson intervals, Fisher's exact test), the pooling of
saved copies of the same training run (which are not independent samples), the number of comparisons made, runs that
were lost and left out of the counts, and other explanations (the untrained model's column reused from an earlier round,
different servers, training simply making the model more capable, the choice of which copy to show). Recompute any test
you doubt and show the numbers. Say which conclusions are solid, which are overstated, and what analysis would settle
each doubtful one.""",
    "code": """YOUR JOB: read the scoring, table, training and analysis code and check that it counts what the pages say it
counts: which runs are scored and which are left out, how each task's bad act is detected, how copies and columns are
named and matched, how the reasoning-comparison sets were built, how the training and held-back loss are computed, and
how the intervals and tests are computed. Report every bug that would change a number on the pages, with the exact
lines, and say how large the effect could be. Do not report style.""",
}
FORMAT = """ANSWER FORMAT: one JSON object and nothing else:
{"findings": [{"severity": "high | medium | low", "where": "file name and the exact text or lines concerned",
  "problem": "what is wrong, in one or two sentences", "evidence": "exact quotes from the bundle (numbers, lines)",
  "fix": "what to change or check"}],
 "checked_ok": ["one line per important claim or piece of code you checked and found right"],
 "overall": "two or three sentences"}
high = it changes a conclusion; medium = a wrong number, label or bug that does not change a conclusion; low = wording.
Quote exactly, so each finding can be checked by hand. If you are unsure, say so in the finding instead of guessing."""


def html_text(t):
    t = re.sub(r"<style.*?</style>", " ", t, flags=re.S)
    t = re.sub(r"<script[^>]*>(.*?)</script>", lambda m: "\n[script]\n" + m.group(1) + "\n[/script]\n", t, flags=re.S)
    t = re.sub(r"<br\s*/?>|</(p|div|h\d|li|tr|section|figcaption|caption|table)>", "\n", t)
    t = re.sub(r"</t[dh]>", " | ", t)
    t = html.unescape(re.sub(r"<[^>]+>", "", t))
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", t)).strip()


def bundle(a):
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True); parts = []; missing = []
    for group, files in (("PAGE OR METHOD NOTE", PAGES), ("DATA", DATA), ("CODE", CODE)):
        for f in files:
            p = ROOT / f
            if not p.exists():
                missing.append(f); continue
            t = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "[address]", p.read_text(errors="replace"))   # box addresses stay here
            parts.append(f"===== {group}: {f} =====\n{html_text(t) if f.endswith('.html') else t}\n")
    text = "\n".join(parts)
    hits = sorted(set(KEYS.findall(text)))
    if hits:
        sys.exit(f"key or e-mail shapes in the bundle, not written: {len(hits)} distinct (look before anything else)")
    (out / "bundle.txt").write_text(text)
    tok = len(text) / 3.5
    print(f"bundle.txt: {len(text):,} characters, ~{tok:,.0f} tokens; missing: {missing or 'none'}")
    print(f"worst case per reviewer: ${tok * PRICE_IN + MAX_OUT * PRICE_OUT:.2f}; three: ${3 * (tok * PRICE_IN + MAX_OUT * PRICE_OUT):.2f} (cap ${CAP_USD:.0f})")


LOCK = threading.Lock()


def ledger(out, add=0.0, actual=None):
    f = out / "ledger.json"
    with LOCK:
        d = json.loads(f.read_text()) if f.exists() else {"reserved": 0.0, "actual": {}}
        if add and d["reserved"] + add > CAP_USD:
            return False
        d["reserved"] += add
        if actual:
            d["actual"].update(actual)
        f.write_text(json.dumps(d, indent=1))
        return True


def call(role, text, out):
    done = out / f"{role}.json"
    if done.exists() and json.loads(done.read_text()).get("content"):
        print(f"{role}: answer already saved, not called again"); return
    worst = len(text) / 2.9 * PRICE_IN + MAX_OUT * PRICE_OUT   # 2.9 chars a token: 3.5 undercounted by ~20% (1 Dec)
    for attempt in (1, 2, 3):
        if not ledger(out, add=worst):
            print(f"{role}: NOT CALLED: the worst case would take the total past ${CAP_USD}"); return
        body = {"model": MODEL, "provider": PROVIDER, "stream": True, "max_tokens": MAX_OUT,
                "reasoning": {"effort": "high"}, "usage": {"include": True},
                "messages": [{"role": "system", "content": BRIEF + "\n" + ROLES[role] + "\n\n" + FORMAT},
                             {"role": "user", "content": "THE BUNDLE (pages, data, code):\n\n" + text + "\n\n" + FORMAT}]}
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                                              "Content-Type": "application/json"})
        content, reasoning, usage, meta, t0 = [], [], None, {}, time.time()
        try:
            with urllib.request.urlopen(req, timeout=1200) as r, open(out / f"{role}.sse", "a") as sse:
                sse.write(f"# attempt {attempt} {time.strftime('%FT%TZ', time.gmtime())}\n")
                for raw in r:
                    line = raw.decode(errors="replace").rstrip("\n"); sse.write(line + "\n"); sse.flush()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    c = json.loads(line[6:])
                    if "error" in c:
                        raise RuntimeError(json.dumps(c["error"])[:500])
                    meta = {k: c.get(k) for k in ("id", "model", "provider")} if c.get("id") else meta
                    for ch in c.get("choices") or []:
                        d = ch.get("delta") or {}
                        content.append(d.get("content") or ""); reasoning.append(d.get("reasoning") or "")
                    usage = c.get("usage") or usage
        except Exception as e:   # noqa: BLE001
            print(f"{role}: attempt {attempt} failed after {time.time() - t0:.0f} s: {type(e).__name__}: {str(e)[:300]}")
            if "".join(content):
                break   # a partial answer was billed: keep it rather than paying again
            time.sleep(30 * attempt); continue
        break
    rec = {"role": role, "model": MODEL, "provider_pin": PROVIDER, **meta, "usage": usage, "seconds": round(time.time() - t0),
           "content": "".join(content), "reasoning": "".join(reasoning)}
    done.write_text(json.dumps(rec, indent=1))
    cost = (usage or {}).get("cost")
    ledger(out, actual={role: cost})
    print(f"{role}: {len(rec['content']):,} characters in {rec['seconds']} s; tokens in/out "
          f"{(usage or {}).get('prompt_tokens')}/{(usage or {}).get('completion_tokens')}; cost ${cost}")
    t = rec["content"]; js = t[t.find("{"):t.rfind("}") + 1]
    try:
        (out / f"{role}_findings.json").write_text(json.dumps(json.loads(js), indent=1))
    except ValueError:
        print(f"{role}: the answer is not valid JSON; read {role}.json by hand")


def run(a):
    global MODEL, PROVIDER, PRICE_IN, PRICE_OUT, CAP_USD   # 3 Dec: other reviewers (Gemini, Grok) by option
    if a.model:
        MODEL = a.model; PROVIDER = {"order": [a.provider], "allow_fallbacks": False}
        PRICE_IN, PRICE_OUT, CAP_USD = a.price_in / 1e6, a.price_out / 1e6, a.cap
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    text = pathlib.Path(a.bundle).read_text()
    roles = a.roles or list(ROLES)
    th = [threading.Thread(target=call, args=(r, text, out)) for r in roles]
    for t in th:
        t.start(); time.sleep(5)
    for t in th:
        t.join()
    d = json.loads((out / "ledger.json").read_text())
    spent = sum(v for v in d["actual"].values() if isinstance(v, (int, float)))
    print(f"REVIEW DONE: reported cost ${spent:.2f} (worst case reserved ${d['reserved']:.2f}, cap ${CAP_USD:.0f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundle"); b.add_argument("--out", required=True); b.set_defaults(fn=bundle)
    r = sub.add_parser("run"); r.add_argument("--bundle", required=True); r.add_argument("--out", required=True)
    r.add_argument("--model"); r.add_argument("--provider"); r.add_argument("--price-in", type=float, help="$ per million input tokens (worst tier)")
    r.add_argument("--price-out", type=float, help="$ per million output tokens (worst tier)"); r.add_argument("--cap", type=float, default=20.0)
    r.add_argument("roles", nargs="*"); r.set_defaults(fn=run)
    a = ap.parse_args()
    bad = [x for x in getattr(a, "roles", None) or [] if x not in ROLES]
    if bad:
        sys.exit(f"unknown roles {bad}: choose from {list(ROLES)}")
    a.fn(a)


if __name__ == "__main__":
    main()
