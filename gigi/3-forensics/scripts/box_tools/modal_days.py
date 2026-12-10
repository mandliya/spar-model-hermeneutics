import collections, json, os, subprocess
e = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}; e["MODAL_PROFILE"] = "spar"
out = subprocess.run(["uv", "run", "modal", "billing", "report", "--start", "2026-11-24", "--resolution", "h", "--json"], capture_output=True,
                     text=True, env=e, cwd="/workspace/forensics/gigi/3-forensics/agent-interp-envs").stdout
rows = json.loads(out[out.find("["):out.rfind("]") + 1]); day = collections.Counter()
for r in rows:
    day[str(r.get("interval_start") or r.get("Interval Start") or "")[:10]] += float(r.get("cost") or r.get("Cost") or 0)
for k, v in sorted(day.items()): print(k, round(v, 2))
print("total", round(sum(day.values()), 2), "last interval", max(str(r.get("interval_start") or r.get("Interval Start") or "") for r in rows))
