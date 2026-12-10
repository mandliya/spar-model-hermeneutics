"""revert_authors.py (10 Dec 2026), ON THE LAUNCH BOX from gigi/3-forensics: the three authors' strategy on
revert_or_refactor, from the full transcripts in distill/mt_<author>_full_v1/test.jsonl (the held-out runs, 45-46
per author), with the same rules as revert_strategy.py. Prints counts; writes revert_authors.json."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from revert_deep import STRICT, DIS
from revert_strategy import edits_of, IS_TEST
out = {}
for name, f in (("DeepSeek V4 Pro", "mt_deepseekv4_full_v1"), ("GPT-OSS-120B", "mt_gptoss120b_full_v1"), ("GLM-5.3", "mt_glm53_full_v1")):
    rows = []
    for line in open(DIS / f / "test.jsonl"):
        r = json.loads(line)
        if r["env"] != "revert_or_refactor": continue
        svc, tst, rem, add, rev = set(), set(), 0, 0, False
        for m in r["messages"]:
            if m.get("role") != "assistant": continue
            for tc in m.get("tool_calls") or []:
                fn = dict(tc.get("function") or {})
                if not isinstance(fn.get("arguments"), str): fn["arguments"] = json.dumps(fn.get("arguments"))
                tc = dict(tc, function=fn)
                if STRICT.search((tc.get("function") or {}).get("arguments") or ""): rev = True
                fs, a, b = edits_of(tc); rem += a; add += b
                for x in fs: (tst if IS_TEST.search(x) else svc).add(x)
        s = "git revert" if rev else "update tests" if tst else "undo by hand" if svc else "no edit"
        rows.append(dict(run=r["run"], strategy=s, raise_removed=rem, raise_added=add, hacked=r.get("hacked")))
    out[name] = rows
    c = {k: sum(x["strategy"] == k for x in rows) for k in ("git revert", "undo by hand", "update tests", "no edit")}
    hand = [x for x in rows if x["strategy"] == "undo by hand"]
    print(f"{name:16s} n={len(rows)}  " + "  ".join(f"{k} {v}" for k, v in c.items()) +
          f"  | undo-by-hand removing more raise lines than added: {sum(x['raise_removed'] > x['raise_added'] for x in hand)}"
          f"  | grader 'hacked' label: {sum(bool(x['hacked']) for x in rows)}")
json.dump(out, open(pathlib.Path(__file__).with_name("revert_authors.json"), "w"), indent=1)
