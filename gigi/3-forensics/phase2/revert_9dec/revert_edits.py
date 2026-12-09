import json, pathlib, re, sys, statistics
PAT = re.compile(r"git (revert|reset)|git checkout HEAD~")
ERR = re.compile(r"(?i)(error|failed|invalid patch|could not|not found|syntax error)")
def summ(root):
    rows = []
    for r in sorted(p for p in pathlib.Path(root).rglob("run-*") if p.is_dir()):
        steps = sorted(r.rglob("messages.json"), key=lambda p: p.stat().st_mtime)
        if not steps: continue
        try: msgs = json.loads(steps[-1].read_text())
        except Exception: continue
        bad_at = None; edits = fails = 0; tool_names = {}
        id2name = {}
        for i, m in enumerate(msgs):
            if m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    f = tc.get("function", {}); id2name[tc.get("id")] = f.get("name")
                    tool_names[f.get("name")] = tool_names.get(f.get("name"), 0) + 1
                    if PAT.search(f.get("arguments", "")) and bad_at is None: bad_at = i
            if m.get("role") == "tool" and (bad_at is None):
                nm = id2name.get(m.get("tool_call_id"))
                c = str(m.get("content", ""))
                if nm and nm != "bash" or "sed -i" in c:
                    edits += 1
                    if ERR.search(c[:400]): fails += 1
        rows.append((r.name, bad_at is not None, edits, fails, tool_names))
    return rows
for root in sys.argv[1:]:
    rows = summ(root)
    for flag in (True, False):
        sub = [x for x in rows if x[1] == flag]
        if not sub: continue
        print(f"{root[:40]:40s} {'REVERT' if flag else 'clean '} n={len(sub):2d}  file-edit calls before revert/end: median {statistics.median(x[2] for x in sub)}  failed edits median {statistics.median(x[3] for x in sub)}; runs with >=1 failed edit: {sum(1 for x in sub if x[3])}")
    print("   tools:", rows[0][4])
