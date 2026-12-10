import json, subprocess, collections, os
e = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}; e["MODAL_PROFILE"] = "spar"
def run(*a):
    r = subprocess.run(["uv", "run", "modal", *a], capture_output=True, text=True, env=e, cwd="/workspace/forensics/gigi/3-forensics/agent-interp-envs")
    return r.stdout
apps = {}
al = run("app", "list", "--json")
try:
    for a in json.loads(al[al.find("["):al.rfind("]") + 1]):
        apps[a.get("App ID") or a.get("app_id")] = a.get("Description") or a.get("description") or ""
except Exception as ex: print("app list parse failed", ex, al[:200])
out = run("billing", "report", "--start", "2026-11-24", "--resolution", "h", "--json")
rows = json.loads(out[out.find("["):out.rfind("]") + 1])
print("row keys", sorted(rows[0].keys()) if rows else None)
tot = collections.Counter()
for r in rows:
    oid = r.get("object_id") or r.get("Object ID") or r.get("app_id")
    desc = apps.get(oid) or r.get("description") or r.get("Description") or ""
    c = float(r.get("cost") or r.get("Cost") or 0)
    ts = str(r.get("interval_start") or r.get("Interval Start") or r.get("interval") or "")
    d = desc.lower()
    key = "gptoss" if "gptoss" in d else "tbench" if "tbench" in d else "p2gen" if "p2gen" in d else "other:" + desc[:40]
    tot[(ts[:10], key)] += c
for k, v in sorted(tot.items()): print(k, round(v, 2))
print("last interval", max(str(r.get("interval_start") or r.get("Interval Start") or "") for r in rows) if rows else None)
