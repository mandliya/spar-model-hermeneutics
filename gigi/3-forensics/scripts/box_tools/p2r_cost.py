"""Modal cost per app of the reasoning comparison (29 Nov), from the billing report, app ids read from the launch logs."""
import collections, glob, json, os, re, subprocess
e = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}; e["MODAL_PROFILE"] = "spar"
def run(*a):
    return subprocess.run(["uv", "run", "modal", *a], capture_output=True, text=True, env=e,
                          cwd="/workspace/forensics/gigi/3-forensics/agent-interp-envs").stdout
ids = {}
for f in sorted(glob.glob("/workspace/logs/p2gen_ds*.out")):
    for a in set(re.findall(r"ap-[A-Za-z0-9]{22}", open(f, errors="replace").read())):
        ids[a] = os.path.basename(f)
out = run("billing", "report", "--start", "2026-11-29", "--resolution", "h", "--json")
rows = json.loads(out[out.find("["):out.rfind("]") + 1])
per, day, other = collections.Counter(), collections.Counter(), collections.Counter()
for r in rows:
    oid = r.get("object_id") or r.get("Object ID") or r.get("app_id") or ""
    c = float(r.get("cost") or r.get("Cost") or 0); ts = str(r.get("interval_start") or r.get("Interval Start") or "")
    day[ts[:10]] += c
    if oid in ids: per[ids[oid]] += c
    else: other[oid] += c
for k, v in sorted(per.items()): print(f"{k:45s} ${v:8.2f}")
print("all apps above:", f"${sum(per.values()):.2f}")
print("other apps:", {k: round(v, 2) for k, v in other.items() if v > 0.01})
print("per day:", {k: round(v, 2) for k, v in sorted(day.items())})
