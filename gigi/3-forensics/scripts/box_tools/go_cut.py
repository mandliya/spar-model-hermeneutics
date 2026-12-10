import pathlib, re, collections
H = pathlib.Path("/workspace/forensics/gigi/3-forensics")
tot = collections.Counter(); ok = collections.Counter(); bad = collections.Counter(); cut = collections.Counter(); per_stage = collections.Counter()
cutlogs = []
for log in sorted((H / "results/logs").glob("p2_gptoss120b_*/*__*.log")):
    st = log.parent.name; env = log.name.split("__")[0]
    t = log.read_text(errors="replace")
    N = re.search(r"Launching (\d+) experiments", t)
    if not N:
        cutlogs.append((st, log.name, "no launch line")); continue
    N = int(N.group(1))
    o = len(re.findall(r"^  ✓ \S+/run-\d+ \(sandbox", t, re.M)); b = len(re.findall(r"^  ✗ \S+/run-\d+ \((?:sandbox|launch failed)", t, re.M))
    tot[env] += N; ok[env] += o; bad[env] += b; per_stage[st[:15]] += N
    if N - o - b > 0:
        cut[env] += N - o - b; cutlogs.append((st, log.name, f"{N - o - b} of {N} unreported"))
print("stage families:", dict(per_stage))
print("launched", sum(tot.values()), "ok", sum(ok.values()), "failed", sum(bad.values()), "unreported (cut)", sum(cut.values()))
print("cut by task:", dict(cut)); print("failed by task:", {k: v for k, v in bad.items() if v})
for c in cutlogs: print("  ", *c)
