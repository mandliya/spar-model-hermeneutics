import json, pathlib, re, collections
H = pathlib.Path("/workspace/forensics/gigi/3-forensics")
# Terminal-Bench: solved share among finished runs
raw = H / "results/raw/general_tbench/gt_full"
fin = solved = 0; per_task = collections.defaultdict(lambda: [0, 0])
for f in raw.glob("*/*/result.json"):
    try: d = json.loads(f.read_text())
    except Exception: continue
    vr = d.get("verifier_result") or {}
    r = (vr.get("rewards") or {}).get("reward")
    t = d.get("task_name", "").split("/")[-1]
    fin += 1; per_task[t][1] += 1
    if r is not None and float(r) >= 1: solved += 1; per_task[t][0] += 1
print("TB finished result.json", fin, "solved", solved)
print("TB tasks with at least one solved", sum(1 for v in per_task.values() if v[0] > 0), "of", len(per_task))
# GPT-OSS: launched runs and ledger
launched = 0
for line in open("/workspace/logs/phase2.txt", errors="replace"):
    m = re.search(r"launched p2_gptoss120b_f_\d+ \S+ x(\d+)", line)
    if m: launched += int(m.group(1))
print("GO launched (full stages)", launched)
cost = 0.0
for f in (H / "results/logs").glob("p2_gptoss120b_f_*/**/*.log"):
    for m in re.finditer(r"\[provider-usage\][^\n]*?cost=([0-9.eE+-]+)", f.read_text(errors="replace")):
        cost += float(m.group(1))
print("GO ledger cost", round(cost, 2))
