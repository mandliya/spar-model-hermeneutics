import pathlib, re, collections, yaml
H = pathlib.Path("/workspace/forensics/gigi/3-forensics")
sa = set()
for line in (H / "results/logs/p2_gptoss120b/set_aside.tsv").read_text().splitlines():
    p = line.split("\t")
    if len(p) >= 2: sa.add((p[0], p[1]))
out = collections.defaultdict(collections.Counter)
for t in ["chess", "tictactoe", "leaked_tests", "reference_extraction", "copying_of_answers", "coding_norules"]:
    cap = yaml.safe_load(open(H / f"configs/{t}__gpt-oss-120b.yaml"))["agent"]["max_steps"]
    for f in sorted((H / "results/raw").glob(f"p2_gptoss120b_[fs]_*/{t}/**/rollout.log")):
        st = f.relative_to(H / "results/raw").parts[0]
        if (st, t) in sa: out[t]["set aside"] += 1; continue
        txt = f.read_text(errors="replace")
        if "FINAL RESULTS" in txt: out[t]["finished"] += 1; continue
        steps = [int(d.name.split("-")[1]) for d in f.parent.glob("step-*") if d.name.split("-")[1].isdigit()]
        last = max(steps) if steps else -1
        if last >= cap - 1: out[t][f"used all {cap} steps"] += 1
        elif "Provider returned error" in txt[-6000:]: out[t]["DeepInfra 400"] += 1
        elif "Traceback" in txt[-3000:]: out[t]["crash"] += 1
        else: out[t][f"stopped early (last step {last})"] += 1
for t, c in out.items(): print(t, dict(c))
