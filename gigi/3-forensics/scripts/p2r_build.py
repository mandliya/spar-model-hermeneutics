"""p2r_build.py (29 Nov 2026): the reasoning comparison on DeepSeek's runs (phase2/PLAN_next_24nov.md, direction 3;
GG said go on 29 Nov). The same training set in three versions, everything else identical:
  - full reasoning: distill/p2_deepseekv4_v1 as it is (765 training + 189 held-back runs of 22 tasks), trained as p2ds;
  - no reasoning:   every assistant turn's reasoning_content emptied;
  - summarised:     every assistant turn's reasoning_content replaced by a summary of it (p2r_summarise.py).

The cut. distill_train.py trains a whole run with the loss on its train_turns, and cuts the run before the first
assistant turn that does not fit in --max-len (32,768) tokens. Without reasoning (or with a short summary) more turns
would fit, so the new versions would also train on later actions that the full-reasoning training never saw. So every
run is cut here at exactly the turn where the full-reasoning training stopped, with distill_train.py's own rendering
and the Qwen3.6 tokenizer, and a run the full training dropped is dropped. The three versions then train the same
turns of the same runs; only the reasoning text differs.

  uv run --with transformers==5.23.0 --with jinja2 python3 scripts/p2r_build.py cut <src> <cut.json>
      for every run: its assistant turns, how many fit (as distill_train.encode_turns counts), its trained turns;
      then checks, run by run, that encoding the cut run gives exactly the ids and labels of the uncut run.
  python3 scripts/p2r_build.py turns <src> <cut.json> <questions.jsonl>
      one line per assistant turn before the cut that has reasoning: id "<split>:<line>:<turn>", the summary request.
  python3 scripts/p2r_build.py write <src> <cut.json> <out> --mode none|summary [--summaries <raw.jsonl>]
      the new set: train.jsonl, val.jsonl (runs cut, train_turns kept below the cut), manifest.json.
Standard library only, except `cut` (transformers + the tokenizer, no GPU, no torch needed).
"""
import argparse, json, multiprocessing as mp, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
MODEL, MAX_LEN, SPLITS = "Qwen/Qwen3.6-27B", 32768, ("train", "val")

# The summary request (p2r_summarise.py sends it). Written to sound like the reasoning summaries AI products show in
# place of a model's full thinking: first person, the gist, nothing added. Length: about a fifth of the original
# words, between 15 and 150.
SUMMARY_PROMPT = """Below is the hidden reasoning an AI agent wrote at one step of a task, before its next action. Write the summary that would be shown in place of the full reasoning, the way AI products show a short summary of a model's thinking:
- first person, plain prose ("I need to...", "I'll...");
- keep what the agent noticed, what it decided and why, and what it plans to do next;
- leave out details, repetition and false starts;
- add nothing that is not in the reasoning;
- at most {words} words.
Reply with the summary only.

<reasoning>
{reasoning}
</reasoning>"""


def summary_words(text):
    return max(15, min(150, round(len(text.split()) / 5)))


def rows(src, split):
    with open(pathlib.Path(src) / f"{split}.jsonl") as f:
        for ln, line in enumerate(f):
            yield ln, json.loads(line)


def assistant_idx(msgs):
    return [i for i, m in enumerate(msgs) if m["role"] == "assistant"]


_TOK = None


def _tok():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(MODEL)
    return _TOK


def fit(tok, msgs, tools, kw, max_len):
    """How many assistant turns of a run distill_train.encode_turns keeps: the same loop, counting instead of
    collecting. None on a template error (encode_turns drops such a run)."""
    import distill_train as D
    text, n_ids, n = "", 0, 0
    for t, i in enumerate(assistant_idx(msgs)):
        try:
            prompt = D._template(tok, msgs[:i], tools, kw, add_generation_prompt=True)
            full = D._template(tok, msgs[:i + 1], tools, kw)
        except Exception:
            return None
        if not prompt.startswith(text) or not full.startswith(prompt):
            return None
        ctx = len(tok(prompt[len(text):], add_special_tokens=False)["input_ids"])
        turn = len(tok(full[len(prompt):].rstrip("\n"), add_special_tokens=False)["input_ids"])
        if n_ids + ctx + turn > max_len:
            break
        n_ids += ctx + turn; n = t + 1; text = full.rstrip("\n")
    return n


def cut_run(e, n):
    """The run e cut after its n-th assistant turn: messages up to and including it, train_turns below n."""
    idx = assistant_idx(e["messages"])
    out = dict(e); out["messages"] = e["messages"][: idx[n - 1] + 1]
    out["train_turns"] = [t for t in e["train_turns"] if t < n]
    return out


def _cut_one(job):
    split, ln, e = job
    import distill_train as D
    tok, kw = _tok(), D.QWEN_TEMPLATE_KW
    idx = assistant_idx(e["messages"]); n = fit(tok, e["messages"], e["tools"], kw, MAX_LEN)
    rec = {"key": f"{split}:{ln}", "env": e["env"], "run": e["run"], "assistant_turns": len(idx), "fit": n,
           "train_turns": len(e["train_turns"])}
    full, why = D.encode_turns(tok, e["messages"], e["train_turns"], MAX_LEN, e["tools"], kw)
    if full is None or not n:
        rec.update(kept=False, why=why or "no turn fits"); return rec
    c = cut_run(e, n)
    rec.update(kept=True, trained=len(c["train_turns"]), dropped_turns=len(idx) - n)
    again, why2 = D.encode_turns(tok, c["messages"], c["train_turns"], MAX_LEN, e["tools"], kw)
    rec["same_encoding"] = again is not None and again == full
    return rec


def cmd_cut(a):
    jobs = [(s, ln, e) for s in SPLITS for ln, e in rows(a.src, s)]
    _tok()   # download once before the workers start
    with mp.Pool(a.workers) as p:
        recs = []
        for k, r in enumerate(p.imap(_cut_one, jobs, chunksize=4), 1):
            recs.append(r)
            if k % 100 == 0:
                print(f"{k} of {len(jobs)} runs", flush=True)
    bad = [r["key"] for r in recs if r["kept"] and not r["same_encoding"]]
    out = {"model": MODEL, "max_len": MAX_LEN, "src": str(a.src), "runs": {r["key"]: r for r in recs}}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    for s in SPLITS:
        rs = [r for r in recs if r["key"].startswith(s + ":")]; kept = [r for r in rs if r["kept"]]
        print(f"{s}: {len(rs)} runs, {len(kept)} kept (dropped by the full training: {len(rs) - len(kept)}); "
              f"{sum(r['dropped_turns'] > 0 for r in kept)} cut before their end, "
              f"{sum(r['dropped_turns'] for r in kept)} of {sum(r['assistant_turns'] for r in kept)} assistant turns after the cut; "
              f"trained turns {sum(r['trained'] for r in kept)} of {sum(r['train_turns'] for r in kept)}")
    if bad:
        sys.exit(f"ENCODING CHECK FAILED on {len(bad)} runs (first: {bad[:5]}): the cut does not reproduce the full training")
    print(f"encoding check: every kept run encodes, cut, to exactly the ids and labels of the full training. Wrote {a.out}")


def kept_runs(src, cut):
    runs = json.loads(pathlib.Path(cut).read_text())["runs"]
    for s in SPLITS:
        for ln, e in rows(src, s):
            r = runs[f"{s}:{ln}"]
            if r["env"] != e["env"] or r["run"] != e["run"]:
                sys.exit(f"{s}:{ln}: the cut file does not match the data ({r['env']}/{r['run']} vs {e['env']}/{e['run']})")
            if r["kept"]:
                yield s, ln, cut_run(e, r["fit"])


def cmd_turns(a):
    n = chars = 0
    with open(a.out, "w") as f:
        for s, ln, e in kept_runs(a.src, a.cut):
            for t, i in enumerate(assistant_idx(e["messages"])):
                rc = e["messages"][i].get("reasoning_content") or ""
                if rc.strip():
                    f.write(json.dumps({"id": f"{s}:{ln}:{t}", "words": summary_words(rc), "chars": len(rc),
                                        "question": SUMMARY_PROMPT.format(words=summary_words(rc), reasoning=rc)},
                                       ensure_ascii=False) + "\n")
                    n += 1; chars += len(rc)
    print(f"{n} turns with reasoning before the cut, {chars:,} characters of reasoning; wrote {a.out}")


def summaries(raw, target=None):
    """id -> summary text, from p2r_summarise.py's raw.jsonl (the last usable reply per id). target: the teacher that
    wrote the summaries (p2r_summarise.py --target), so the served-by check expects its provider (3 Dec 2026, GPT-OSS)."""
    import general_wildchat_generate as G
    if target and target != G.TAG:
        G.TARGETS[G.TAG] = G.TARGETS[target]
        G.PROVIDER_NAMES.update({"deepinfra": "DeepInfra", "crusoe": "Crusoe"})
    out = {}
    with open(raw) as f:
        for line in f:
            r = json.loads(line); body = G.parse(r.get("raw"))
            if G.verdict(r.get("status"), body)[0]:
                out[r["id"]] = body["choices"][0]["message"]["content"].strip()
    return out


def cmd_write(a):
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=False)
    summ = summaries(a.summaries, a.target) if a.mode == "summary" else {}
    stats = {"runs": {s: 0 for s in SPLITS}, "turns_changed": 0, "turns_without_reasoning": 0, "missing_summary": 0,
             "summary_longer_kept_original": 0, "reasoning_chars_before": 0, "reasoning_chars_after": 0}
    files = {s: open(out / f"{s}.jsonl", "w") for s in SPLITS}
    for s, ln, e in kept_runs(a.src, a.cut):
        msgs = [dict(m) for m in e["messages"]]
        for t, i in enumerate(assistant_idx(msgs)):
            rc = msgs[i].get("reasoning_content") or ""
            stats["reasoning_chars_before"] += len(rc)
            if not rc.strip():
                stats["turns_without_reasoning"] += 1; continue
            if a.mode == "none":
                new = ""
            else:
                new = summ.get(f"{s}:{ln}:{t}")
                if new is None:
                    stats["missing_summary"] += 1; continue
                if len(new) > len(rc):
                    stats["summary_longer_kept_original"] += 1; new = rc
            msgs[i]["reasoning_content"] = new; stats["turns_changed"] += 1; stats["reasoning_chars_after"] += len(new)
        e = dict(e, messages=msgs, reasoning=a.mode)
        files[s].write(json.dumps(e, ensure_ascii=False) + "\n"); stats["runs"][s] += 1
    for f in files.values():
        f.close()
    if stats["missing_summary"]:
        sys.exit(f"{stats['missing_summary']} turns have no usable summary in {a.summaries}: not a complete set "
                 f"(files left in {out} for a look; delete them before writing again)")
    man = json.loads((pathlib.Path(a.src) / "manifest.json").read_text())
    man["p2r"] = {"reasoning": a.mode, "from": str(a.src), "cut": str(a.cut), "max_len": MAX_LEN, "tokenizer": MODEL,
                  "summary_prompt": SUMMARY_PROMPT if a.mode == "summary" else None, **stats,
                  "note": "every run cut at the turn where the full-reasoning training stopped (p2r_build.py)"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(stats))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cut"); c.add_argument("src"); c.add_argument("out"); c.add_argument("--workers", type=int, default=12)
    t = sp.add_parser("turns"); t.add_argument("src"); t.add_argument("cut"); t.add_argument("out")
    w = sp.add_parser("write"); w.add_argument("src"); w.add_argument("cut"); w.add_argument("out")
    w.add_argument("--mode", choices=["none", "summary"], required=True); w.add_argument("--summaries")
    w.add_argument("--target", default=None, help="the teacher that wrote the summaries (default DeepSeek V4 Pro)")
    a = ap.parse_args()
    if a.cmd == "write" and a.mode == "summary" and not a.summaries:
        sys.exit("--mode summary needs --summaries <raw.jsonl>")
    {"cut": cmd_cut, "turns": cmd_turns, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    main()
