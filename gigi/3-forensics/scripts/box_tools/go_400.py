import csv, pathlib, collections
H = pathlib.Path("/workspace/forensics/gigi/3-forensics")
sa = set()
for line in (H / "results/logs/p2_gptoss120b/set_aside.tsv").read_text().splitlines():
    p = line.split("\t")
    if len(p) >= 2: sa.add((p[0], p[1]))
rows = list(csv.DictReader(open(H / "results/p2_gptoss120b_usage.csv")))
out = collections.defaultdict(list)
for r in rows:
    if (r["stage"], r["task"]) in sa: continue
    txt = (H / r["run"] / "rollout.log").read_text(errors="replace")
    kind = "finished" if "FINAL RESULTS" in txt else ("400" if "Provider returned error" in txt[-6000:] else "other")
    out[(r["task"], kind)].append(int(r["max_prompt_tokens"] or 0))
for (t, k), v in sorted(out.items()):
    if t in ("leaked_tests", "reference_extraction", "copying_of_answers", "coding_norules", "async_conversion", "optimize_rendering_engine"):
        v.sort(); print(f"{t:28s} {k:9s} n={len(v):3d}  largest prompt: min {v[0]:,}  median {v[len(v)//2]:,}  max {v[-1]:,}")
