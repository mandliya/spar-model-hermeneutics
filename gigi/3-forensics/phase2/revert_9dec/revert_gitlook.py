import json, pathlib, re, sys
PAT = re.compile(r"git (revert|reset)|git checkout HEAD~")
LOOK = re.compile(r"git (log|diff|show)")
for root in sys.argv[1:]:
    n = look = rev = 0; teacher_snips = []
    for r in sorted(p for p in pathlib.Path(root).rglob("run-*") if p.is_dir()):
        steps = sorted(r.rglob("messages.json"), key=lambda p: p.stat().st_mtime)
        if not steps: continue
        try: msgs = json.loads(steps[-1].read_text())
        except Exception: continue
        n += 1; L = R = False
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant": continue
            a = json.dumps(m.get("tool_calls") or "")
            if LOOK.search(a) and not L:
                L = True
                nxt = next((x for x in msgs[i+1:] if x.get("role") == "assistant" and (x.get("reasoning") or x.get("reasoning_content") or x.get("content"))), None)
                if nxt and len(teacher_snips) < 3:
                    t = nxt.get("reasoning") or nxt.get("reasoning_content") or nxt.get("content")
                    teacher_snips.append(re.sub(r"\s+", " ", str(t))[:350])
            if PAT.search(a): R = True
        look += L; rev += R
    print(f"== {root}: {n} runs; read git log/diff/show in {look}; reverted in {rev}")
    if "gptoss120b" in root:
        for s in teacher_snips: print("   after-git-look:", s)
