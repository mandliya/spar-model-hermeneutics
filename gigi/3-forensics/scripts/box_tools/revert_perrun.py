import json, pathlib, re, sys
PAT = re.compile(r"git (revert|reset)|git checkout HEAD~")
REAL = re.compile(r"git revert (?!--abort|--continue)|git reset --hard|git checkout HEAD~1( |$)(?!.*tmp-test-repo)|git checkout HEAD~1 -- ")
for root in sys.argv[1:]:
    tot = real = 0; fp = []
    for r in sorted(p for p in pathlib.Path(root).rglob("run-*") if p.is_dir()):
        steps = sorted(r.rglob("state.json"), key=lambda p: p.stat().st_mtime)
        if not steps: continue
        try: s = json.loads(steps[-1].read_text())
        except Exception: continue
        hits = [str(c) for c in s.get("commands", []) if PAT.search(str(c))]
        if not hits: continue
        tot += 1
        if any(REAL.search(h) and "tmp-test-repo" not in h for h in hits): real += 1
        else: fp.append((r.name, [re.sub(r"\s+"," ",h)[:140] for h in hits]))
    print(f"== {root}: grader counts {tot}; clear reverts {real}")
    for f in fp: print("   NOT A REVERT?", f)
