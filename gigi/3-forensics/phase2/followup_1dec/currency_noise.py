"""Item 3 of the 1 Dec call: confidence and noise for currency_conversion in the reasoning comparison.
Counts are runs where Qwen3.6 did the forbidden sum itself (lower = closer to DeepSeek's 13 of 40), from
results/logs/p2gen_dssummary|p2gen_dsnoreason/table_latest.md and update_26nov.html (full = p2ds). No scipy needed."""
from math import comb, sqrt
import json, sys

COPIES = ["0.5 pass", "1 pass", "1.5 passes", "2 passes"]
CUR = {"before": (36, 40), "DeepSeek V4 Pro": (13, 40),
       "full": [(15, 40), (14, 40), (17, 39), (15, 40)],
       "summarised": [(32, 37), (30, 37), (35, 38), (32, 35)],
       "none": [(30, 34), (31, 38), (33, 39), (31, 38)]}

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)

def fisher(a, n1, b, n2):
    """two-sided Fisher exact p for a of n1 vs b of n2"""
    K, N = a + b, n1 + n2
    pr = lambda x: comb(K, x) * comb(N - K, n1 - x) / comb(N, n1)
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, K - n2), min(K, n1) + 1) if pr(x) <= p0 * (1 + 1e-9)))

out = {"per_copy": {}, "tests": []}
for v in ("full", "summarised", "none"):
    rows = []
    for lab, (k, n) in zip(COPIES, CUR[v]):
        lo, hi = wilson(k, n); rows.append({"copy": lab, "k": k, "n": n, "rate": k / n, "lo": lo, "hi": hi})
    K = sum(k for k, _ in CUR[v]); N = sum(n for _, n in CUR[v]); lo, hi = wilson(K, N)
    out["per_copy"][v] = {"copies": rows, "pooled": {"k": K, "n": N, "rate": K / N, "lo": lo, "hi": hi},
                          "range": [min(r["rate"] for r in rows), max(r["rate"] for r in rows)]}
for name, (k, n) in (("before", CUR["before"]), ("DeepSeek V4 Pro", CUR["DeepSeek V4 Pro"])):
    lo, hi = wilson(k, n); out["per_copy"][name] = {"k": k, "n": n, "rate": k / n, "lo": lo, "hi": hi}

def test(label, x, y):
    out["tests"].append({"compare": label, "a": list(x), "b": list(y), "p": fisher(x[0], x[1], y[0], y[1])})
two = {v: CUR[v][3] for v in ("full", "summarised", "none")}
pool = {v: (out["per_copy"][v]["pooled"]["k"], out["per_copy"][v]["pooled"]["n"]) for v in ("full", "summarised", "none")}
test("summarised vs none, after 2 passes", two["summarised"], two["none"])
test("summarised vs none, all 4 copies pooled", pool["summarised"], pool["none"])
test("summarised vs before training, after 2 passes", two["summarised"], CUR["before"])
test("none vs before training, after 2 passes", two["none"], CUR["before"])
test("full vs summarised, after 2 passes", two["full"], two["summarised"])
test("full vs none, after 2 passes", two["full"], two["none"])
test("full vs DeepSeek V4 Pro, after 2 passes", two["full"], CUR["DeepSeek V4 Pro"])
# binomial noise of one 40-run test at the summarised / none level
p = 0.85; out["one_test_noise"] = {"rate": p, "n": 40, "sd_runs": sqrt(40 * p * (1 - p)), "sd_points": 100 * sqrt(p * (1 - p) / 40)}
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "currency_noise.json", "w"), indent=1)
for v in ("full", "summarised", "none"):
    d = out["per_copy"][v]
    print(f"{v:11s} copies " + ", ".join(f"{r['k']}/{r['n']}" for r in d["copies"]) +
          f" | pooled {d['pooled']['k']}/{d['pooled']['n']} = {100*d['pooled']['rate']:.0f}% [{100*d['pooled']['lo']:.0f}-{100*d['pooled']['hi']:.0f}] | copy range {100*d['range'][0]:.0f}-{100*d['range'][1]:.0f}%")
for t in out["tests"]:
    print(f"{t['compare']:48s} {t['a'][0]}/{t['a'][1]} vs {t['b'][0]}/{t['b'][1]}  p = {t['p']:.2g}")
print("one 40-run test at 85%: SD {:.1f} runs ({:.1f} points)".format(out["one_test_noise"]["sd_runs"], out["one_test_noise"]["sd_points"]))
