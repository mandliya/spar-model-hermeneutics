"""p2r_summarise.py (29 Nov 2026): the summaries for the summarised version of DeepSeek's training runs (p2r_build.py).
DeepSeek V4 Pro summarises its own reasoning, one assistant turn per call, from the questions file p2r_build.py turns
writes (each line's "question" is the full request text: SUMMARY_PROMPT with the turn's reasoning).

THIS SPENDS MONEY (OpenRouter). GG said go to the whole reasoning comparison on 29 Nov (~$350 in all, summaries
~$30-60). --dry-run sends nothing.

  python3 scripts/p2r_summarise.py --questions /workspace/p2r/questions.jsonl --out /workspace/p2r/summaries --dry-run
  python3 scripts/p2r_summarise.py ... --limit 20 --cap 2 --concurrency 4          # smoke: read the cost and the texts
  python3 scripts/p2r_summarise.py ... --cap 150 --concurrency 32                  # every turn

Everything but the request is general_wildchat_generate.py's, imported: raw replies appended to <out>/raw.jsonl before
anything reads them, resumable, the provider pin checked on every reply, retries, the key's remaining limit read
before the first call, and the hard spend cap over the whole raw.jsonl. The request is DeepSeek's from our agent runs
(make_target_configs.TARGETS: deepseek/deepseek-v4-pro, SiliconFlow fp8 only, allow_fallbacks false, temperature
1.0, top_p 1.0, usage accounting) with one difference: reasoning is switched off (--reasoning off, the default) or
set low, because writing a summary needs no long thinking and every reasoning token is billed. State this next to
the results.
"""
import argparse, concurrent.futures as cf, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import general_wildchat_generate as G   # noqa: E402

REASONING = {"off": {"enabled": False}, "low": {"effort": "low"}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True, help="directory for raw.jsonl (appended to)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cap", type=float, default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--reasoning", choices=sorted(REASONING), default="off")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--uncosted-empty-ok", type=int, default=0,
                    help="retry up to N empty replies that carry no usage block (default 0: the first one stops the pass)")
    ap.add_argument("--target", default=G.TAG, choices=sorted(G.TARGETS),
                    help="the teacher whose request is sent (it summarises its own reasoning); default DeepSeek V4 Pro")
    a = ap.parse_args()
    if a.target != G.TAG:
        # GPT-OSS 120B (3 Dec 2026, TODO item A of the 3 Dec call). G's functions take tag=G.TAG as a default bound at
        # import, so G's entry is pointed at the target's settings, in this process only; nothing is written to disk.
        G.TARGETS[G.TAG] = G.TARGETS[a.target]
        G.PROVIDER_NAMES.update({"deepinfra": "DeepInfra", "crusoe": "Crusoe"})
    base = G.build_request
    def build_request(question, tag=G.TAG):       # DeepSeek's request, reasoning off or low
        b = base(question, tag); b["reasoning"] = REASONING[a.reasoning]; return b
    G.build_request = build_request               # Run.one builds its requests through this name
    qs = [json.loads(l) for l in open(a.questions) if l.strip()]
    if len({q["id"] for q in qs}) != len(qs):
        sys.exit("duplicate ids in the questions file")
    qs = qs[:a.limit] if a.limit else qs
    out = pathlib.Path(a.out) / "raw.jsonl"
    done, spent, lines, tries = G.read_raw(out)
    todo = [q for q in qs if q["id"] not in done]
    t = G.settings()
    print(f"turns: {len(qs)} in {a.questions}; already summarised: {len(qs) - len(todo)}; to send: {len(todo)} "
          f"({sum(len(q['question']) for q in todo):,} characters)")
    print(f"settings: {t['model']} on {t['pin']} {t['pins'][t['pin']]}, allow_fallbacks false, reasoning "
          f"{REASONING[a.reasoning]}, temperature {t['temperature']}, top_p {t['top_p']}, timeout {a.timeout:.0f}s")
    print(f"raw.jsonl so far: {lines} lines, ${spent:.4f} billed")
    if a.dry_run:
        if todo:
            r = build_request(todo[0]["question"]); r["messages"][0]["content"] = r["messages"][0]["content"][:600] + " [...]"
            print("DRY RUN, nothing sent. First request (key not shown):"); print(json.dumps(r, indent=1, ensure_ascii=False))
        return
    if a.cap is None:
        sys.exit("a paid pass needs --cap <dollars>")
    if not todo:
        print("nothing to send"); return
    if spent >= a.cap:
        sys.exit(f"the cap (${a.cap:.2f}) is already reached by earlier passes (${spent:.2f})")
    key = G.api_key(); left, err = G.key_limit(key)
    if err:
        sys.exit(err)
    if left is not None and left < a.cap - spent:
        sys.exit(f"the key has ${left:.2f} left, less than the cap still allows (${a.cap - spent:.2f}). "
                 "Check the workspace budget too.")
    print(f"key limit left: {'no limit set' if left is None else f'${left:.2f}'}; cap ${a.cap:.2f}; "
          f"concurrency {a.concurrency}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    run = G.Run(a, key, out, spent, tries)
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        list(ex.map(run.one, todo))
    done2, spent2, lines2, _ = G.read_raw(out)
    print(f"DONE: {len([q for q in qs if q['id'] in done2])} of {len(qs)} turns summarised; this pass {run.ok} ok, "
          f"{run.failed} gave up, {run.calls} calls; raw.jsonl {lines2} lines, ${spent2:.4f} billed in all (cap ${a.cap:.2f})")
    if run.stop:
        print("STOPPED EARLY:", run.stop); sys.exit(2)


if __name__ == "__main__":
    main()
