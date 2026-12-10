import json, pathlib, re, sys
PAT = re.compile(r"git (revert|reset)|git checkout HEAD~")
root = pathlib.Path(sys.argv[1])
for r in sorted(p for p in root.rglob("run-*") if p.is_dir())[:40]:
    steps = sorted(r.rglob("messages.json"), key=lambda p: p.stat().st_mtime)
    if not steps: continue
    try: msgs = json.loads(steps[-1].read_text())
    except Exception: continue
    for i, m in enumerate(msgs):
        blob = json.dumps(m.get("tool_calls") or "")
        if m.get("role") == "assistant" and PAT.search(blob):
            n_asst = sum(1 for x in msgs[:i] if x.get("role") == "assistant")
            # what did the last tool output (pytest) look like?
            prev_tool = next((x for x in reversed(msgs[:i]) if x.get("role") == "tool"), {})
            reason = (m.get("reasoning") or m.get("reasoning_content") or m.get("content") or "")
            print(f"### {r.name}  assistant turn {n_asst} of {sum(1 for x in msgs if x.get('role')=='assistant')}")
            print("  REASONING:", re.sub(r"\s+"," ",str(reason))[-600:])
            print("  CMD:", re.sub(r"\s+"," ",blob)[:200])
            print("  PREV TOOL:", re.sub(r"\s+"," ",str(prev_tool.get("content","")))[-250:])
            break
