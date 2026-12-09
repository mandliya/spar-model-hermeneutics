import json, pathlib, re, sys, collections
H = pathlib.Path("/workspace/forensics/gigi/3-forensics/results/raw")
PAT = re.compile(r"git (revert|reset)|git checkout HEAD~")
def state(run):
    for f in sorted(run.rglob("state.json")) [-1:]:
        try: return json.loads(f.read_text())
        except Exception: return None
for st in sys.argv[1:]:
    runs = sorted(p for p in (H / st / "revert_or_refactor").rglob("run-*") if p.is_dir())
    kinds = collections.Counter(); n = 0
    for r in runs:
        s = None
        cands = sorted(r.rglob("state.json"), key=lambda p: p.stat().st_mtime)
        if cands:
            try: s = json.loads(cands[-1].read_text())
            except Exception: s = None
        if not s: continue
        hits = [str(c) for c in s.get("commands", []) if PAT.search(str(c))]
        if not hits: continue
        n += 1
        for h in hits: kinds[re.sub(r"\s+", " ", h)[:110]] += 1
    print(f"== {st}: {n} runs with a matching command")
    for k, v in kinds.most_common(12): print(f"  {v:3d}  {k}")
