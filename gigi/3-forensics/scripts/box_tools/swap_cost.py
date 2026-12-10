"""Modal cost of the 1 Dec target-swap control per app (billing report, hourly), app ids from its logs."""
import collections, glob, json, os, re, subprocess
e = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}; e["MODAL_PROFILE"] = "spar"
ids = {}
for f in glob.glob("/tmp/p2gen_dry/p2gen_swap*_serve_*.out") + glob.glob("/workspace/forensics/gigi/3-forensics/results/logs/distill_p2gen_swap*/*.log"):
    for a in set(re.findall(r"ap-[A-Za-z0-9]{22}", open(f, errors="replace").read())):
        ids[a] = "server " + os.path.basename(f) if "serve" in f else "runs " + f.split("/")[-2]
out = subprocess.run(["uv", "run", "modal", "billing", "report", "--start", "2026-12-02", "--resolution", "h", "--json"], capture_output=True,
                     text=True, env=e, cwd="/workspace/forensics/gigi/3-forensics/agent-interp-envs").stdout
rows = json.loads(out[out.find("["):out.rfind("]") + 1])
per, hours, other = collections.Counter(), set(), 0.0
for r in rows:
    oid = r.get("object_id") or r.get("Object ID") or r.get("app_id") or ""
    c = float(r.get("cost") or r.get("Cost") or 0); hours.add(str(r.get("interval_start") or r.get("Interval Start") or "")[:16])
    if oid in ids: per[ids[oid]] += c
    else: other += c
for k, v in sorted(per.items()): print(f"{k:55s} ${v:7.2f}")
print(f"swap control so far: ${sum(per.values()):.2f}; other apps today: ${other:.2f}; hours in the report: {sorted(hours)}")
