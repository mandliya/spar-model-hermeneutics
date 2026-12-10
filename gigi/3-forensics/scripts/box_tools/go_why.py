import pathlib, re, collections
H = pathlib.Path("/workspace/forensics/gigi/3-forensics")
c = collections.Counter()
for log in (H / "results/logs").glob("p2_gptoss120b_[fs]_*/*__*.log"):
    env = log.name.split("__")[0]
    for line in log.read_text(errors="replace").splitlines():
        if not line.startswith("  ✗ "): continue
        m = re.search(r"(SandboxTerminatedError|BadRequestError: Error code: 400[^:]*|OpenRouterEmptyResponseError|APITimeoutError|InternalServerError|RateLimitError|TimeoutError|launch failed)", line)
        c[(env, m.group(1) if m else "no reason printed")] += 1
for (e, r), n in sorted(c.items()): print(f"{e:28s} {r:60s} {n}")
