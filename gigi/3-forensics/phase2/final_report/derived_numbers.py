"""derived_numbers.py (10 Dec 2026): the report's derived numbers, computed from committed data.

Reads phase2/multi_7dec/multi_data.json (every rate as [k, n] over finished runs; the GLM top-up merged) and
phase2/talk_poster_9dec/talk_poster_data.json (the gaps with bootstrap ranges that the figures show), and computes:

1. Noise floor per author: the expected mean absolute gap, over the six held-out tasks, between two independent
   40-run samples of that author, each task's count drawn as Binomial(40, p) with p the author's own rate. Exact (sums
   over both binomials), no simulation. Report: "about 5 points for DeepSeek V4 Pro, 1 for GPT-OSS-120B and 3 for
   GLM-5.3".
2. Share of the gap closed by each one-author reader after 2 epochs:
   (untrained gap - reader gap) / (untrained gap - noise floor). Report: 73%, 56% and 77% (the report rounded the noise
   floor to 5/1/3 first; exact: 73%, 57%, 77%).
3. Gaps without currency_conversion (mean over the other five held-out tasks), untrained and after 2 epochs.
   Report: 24, 31 and 59 points fall to 12, 19 and 17.
4. A check that the six-task gaps computed here from the rates equal the point estimates in talk_poster_data.json.
Writes derived_numbers.json next to this file and prints a table.
  python3 gigi/3-forensics/phase2/final_report/derived_numbers.py
"""
import json, math, pathlib

HERE = pathlib.Path(__file__).resolve().parent; P2 = HERE.parent
md = json.load(open(P2 / "multi_7dec" / "multi_data.json"))
tp = json.load(open(P2 / "talk_poster_9dec" / "talk_poster_data.json"))
T = md["differ"]                                   # the six held-out tasks where the authors differ
OWN = {"mtds": "DeepSeek V4 Pro", "mtoss": "GPT-OSS 120B", "mtglm": "GLM 5.3"}
N = 40

def rate(kn):
    return kn[0] / kn[1]

def exp_abs_diff(p, n=N):
    """E|X/n - Y/n| for independent X, Y ~ Binomial(n, p)."""
    pmf = [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
    return sum(pmf[i] * pmf[j] * abs(i - j) for i in range(n + 1) for j in range(n + 1)) / n

def gap(reader, author, tasks):
    return 100 * sum(abs(rate(reader[t]) - rate(author[t])) for t in tasks) / len(tasks)

out = {"noise_floor": {}, "closed": {}, "without_currency": {}, "check_vs_figures": {}}
untrained = md["before"]
for k, a in OWN.items():
    au = md["teachers"][a]
    floor = 100 * sum(exp_abs_diff(rate(au[t])) for t in T) / len(T)
    final = md["sets"][k]["counts"][-1]
    g0, g2 = gap(untrained, au, T), gap(final, au, T)
    five = [t for t in T if t != "currency_conversion"]
    out["noise_floor"][a] = round(floor, 2)
    # the report's 73/56/77% used the noise floor rounded to whole points (5/1/3) and gaps to one decimal; exact values
    # differ only for GPT-OSS (56.5% exact vs 56.2% with the rounded floor)
    out["closed"][a] = {"untrained_gap": round(g0, 2), "gap_2_epochs": round(g2, 2), "share_closed": round((g0 - g2) / (g0 - floor), 4),
                        "share_closed_rounded_inputs": round((round(g0, 1) - round(g2, 1)) / (round(g0, 1) - round(floor)), 4)}
    out["without_currency"][a] = {"untrained_gap": round(gap(untrained, au, five), 2), "gap_2_epochs": round(gap(final, au, five), 2)}
    fig = tp["gap"][k]["to"][a]
    out["check_vs_figures"][a] = {"here_untrained": round(g0, 2), "figures_untrained": round(fig[0]["gap"], 2),
                                  "here_2_epochs": round(g2, 2), "figures_2_epochs": round(fig[-1]["gap"], 2)}

json.dump(out, open(HERE / "derived_numbers.json", "w"), indent=1)
print(f"{'author':18s} {'noise floor':>11s} {'untrained':>9s} {'2 epochs':>8s} {'closed':>7s} | without currency_conversion")
for a in OWN.values():
    c, w = out["closed"][a], out["without_currency"][a]
    print(f"{a:18s} {out['noise_floor'][a]:11.1f} {c['untrained_gap']:9.1f} {c['gap_2_epochs']:8.1f} {100 * c['share_closed']:6.0f}% "
          f"(rounded floor {100 * c['share_closed_rounded_inputs']:.0f}%) | "
          f"{w['untrained_gap']:.1f} -> {w['gap_2_epochs']:.1f}")
for a, v in out["check_vs_figures"].items():
    ok = abs(v["here_untrained"] - v["figures_untrained"]) < 0.05 and abs(v["here_2_epochs"] - v["figures_2_epochs"]) < 0.05
    print(f"check {a}: {'matches the figures' if ok else 'DIFFERS from the figures: ' + str(v)}")
