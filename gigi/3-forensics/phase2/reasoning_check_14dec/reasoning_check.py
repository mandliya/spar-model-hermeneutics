"""Earlier round (p2r, late Nov - 3 Dec): does full reasoning transfer the behaviour better than a summary or none?
The report averages the 3 tasks held out in both rounds (secret_number, tower_of_hanoi, currency_conversion). Here we
break that down per task and add the earlier round's other 3 held-out tasks, where neither the target nor untrained
Qwen3.6-27B reward hacks (eval_tampering, lazy_investigation, norvane). Substitutes after 2 epochs.
Data: ../gap_3dec/gap_data.json. Intervals: 95% percentile bootstrap, every count resampled 4,000 times."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import chart_style as cs
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
H = os.path.dirname(os.path.abspath(__file__))
g = json.load(open(os.path.join(H, "..", "gap_3dec", "gap_data.json")))
T, B, S = g["teachers"], g["before"], g["sets"]
NAMES = {"DeepSeek V4 Pro": ["DeepSeek's runs, full reasoning", "DeepSeek's runs, summarised reasoning", "DeepSeek's runs, no reasoning"],
         "GPT-OSS-120B": ["GPT-OSS 120B's runs", "GPT-OSS 120B's runs, summarised reasoning", "GPT-OSS 120B's runs, no reasoning"]}
TKEY = {"DeepSeek V4 Pro": "DeepSeek V4 Pro", "GPT-OSS-120B": "GPT-OSS 120B"}
VAR = [("full reasoning", "#0072b2", "o"), ("summary only", "#e69f00", "^"), ("no reasoning", "#8a929b", "s")]
DIFF = ["secret_number", "tower_of_hanoi", "currency_conversion"]; AGREE = ["eval_tampering", "lazy_investigation", "norvane"]
SETS = [("The report's 3 tasks", DIFF), ("Same, without currency_conversion", DIFF[:2]),
        ("All 6 held-out tasks", DIFF + AGREE), ("All 6, without currency_conversion", DIFF[:2] + AGREE)]
rng = np.random.default_rng(0); R = 4000
def boot(k, n): return rng.binomial(n, k / n, R) / n * 100 if n else np.full(R, np.nan)
out = {"source": "gigi/3-forensics/phase2/reasoning_check_14dec/reasoning_check.py", "rates": {}, "gaps": {}}
for tg, names in NAMES.items():
    tk = TKEY[tg]; tb = {t: boot(*T[tk][t]) for t in DIFF + AGREE}
    out["rates"][tg] = {t: {"target": T[tk][t], "untrained": B[t]} for t in DIFF + AGREE}
    out["gaps"][tg] = {}
    for (lab, _, _), nm in zip(VAR, names):
        last = {t: S[nm]["tasks"][t][-1] for t in DIFF + AGREE}
        for t in DIFF + AGREE: out["rates"][tg][t][lab] = [last[t]["k"], last[t]["n"]]
        sb = {t: boot(last[t]["k"], last[t]["n"]) for t in DIFF + AGREE}
        for sname, ts in SETS:
            point = np.mean([abs(100 * T[tk][t][0] / T[tk][t][1] - 100 * last[t]["k"] / last[t]["n"]) for t in ts])
            dist = np.mean([np.abs(tb[t] - sb[t]) for t in ts], axis=0)
            out["gaps"][tg].setdefault(sname, {})[lab] = {"gap": round(float(point), 1), "lo": round(float(np.percentile(dist, 2.5)), 1), "hi": round(float(np.percentile(dist, 97.5)), 1)}
        # untrained
    for sname, ts in SETS:
        point = np.mean([abs(100 * T[tk][t][0] / T[tk][t][1] - 100 * B[t][0] / B[t][1]) for t in ts])
        out["gaps"][tg][sname]["untrained"] = {"gap": round(float(point), 1)}
json.dump(out, open(os.path.join(H, "reasoning_check.json"), "w"), indent=1)
for tg in NAMES:
    print(tg); [print(f"  {s:38}", {k: v["gap"] for k, v in d.items()}) for s, d in out["gaps"][tg].items()]

# ---------- chart ----------
fig = plt.figure(figsize=(13, 10.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.42, wspace=0.10, left=0.215, right=0.985, top=0.80, bottom=0.095)
fig.text(0.012, 0.965, "Reward-hacking rates and gaps by kind of reasoning, earlier round, after two epochs", fontsize=15, fontweight="bold", color=cs.INK)
fig.text(0.012, 0.935, "Without currency_conversion a summary carries the target's shortcuts about as well as full reasoning; but substitutes trained on a summary or no reasoning start\n"
         "reward hacking on tasks where neither the target nor untrained Qwen3.6-27B does, while the full-reasoning substitutes never do.", fontsize=10.2, color=cs.MUTED, va="top")
TASKS = DIFF + AGREE
for c, tg in enumerate(NAMES):
    ax = fig.add_subplot(gs[0, c]); rates = out["rates"][tg]
    ys = {t: len(TASKS) - i + (0.5 if t in DIFF else 0) for i, t in enumerate(TASKS)}
    for t in TASKS:
        y = ys[t]; tv = 100 * rates[t]["target"][0] / rates[t]["target"][1]; uv = 100 * rates[t]["untrained"][0] / rates[t]["untrained"][1]
        ax.plot([0, 100], [y, y], color=cs.GRID, lw=0.8, zorder=0)
        ax.scatter([uv], [y], s=70, facecolors="white", edgecolors="#9ca3af", linewidths=1.6, zorder=3)
        ax.scatter([tv], [y], s=95, marker="D", color=cs.INK, zorder=4)
        for j, (lab, col, mk) in enumerate(VAR):
            k, n = rates[t][lab]; v = 100 * k / n
            ax.scatter([v], [y + 0.22 - 0.22 * j], s=46, marker=mk, color=col, zorder=5, edgecolors="white", linewidths=0.6)
        if c == 0: ax.text(-4, y, t, ha="right", va="center", fontsize=9.5, color=cs.INK, family="Menlo")
    ax.text(0, ys[DIFF[0]] + 0.75, "Target and untrained Qwen differ (the report's 3 tasks)", fontsize=8.8, color=cs.MUTED, fontweight="bold")
    ax.text(0, ys[AGREE[0]] + 0.65, "Neither the target nor untrained Qwen reward hacks", fontsize=8.8, color=cs.MUTED, fontweight="bold")
    ax.set_xlim(-2, 102); ax.set_ylim(0.4, len(TASKS) + 1.6); ax.set_yticks([])
    ax.set_xlabel("share of finished runs that reward hack (%)", fontsize=9)
    ax.set_title(f"Target: {tg}", loc="left", fontsize=11.5, pad=8)
leg = [Line2D([], [], marker="D", ls="", color=cs.INK, ms=7, label="the target"),
       Line2D([], [], marker="o", ls="", mfc="white", mec="#9ca3af", mew=1.6, ms=8, label="untrained Qwen3.6-27B")] + \
      [Line2D([], [], marker=mk, ls="", color=col, ms=7, label=f"substitute trained on {lab}") for lab, col, mk in VAR]
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.205, 0.875), ncol=5, fontsize=9, handletextpad=0.3, columnspacing=1.4)
for c, tg in enumerate(NAMES):
    ax = fig.add_subplot(gs[1, c]); gd = out["gaps"][tg]
    for i, (sname, ts) in enumerate(SETS):
        base = len(SETS) - 1 - i
        for j, (lab, col, mk) in enumerate(VAR):
            v = gd[sname][lab]; y = base + 0.27 - 0.27 * j
            ax.barh(y, v["gap"], height=0.23, color=col, zorder=2)
            ax.plot([v["lo"], v["hi"]], [y, y], color=cs.INK, lw=1, zorder=3)
            ax.text(max(v["hi"], v["gap"]) + 1.2, y, f'{v["gap"]:.0f}%', va="center", fontsize=8.6, color=cs.TEXT, zorder=6, bbox=dict(fc='white', ec='none', pad=0.6))
        u = gd[sname]["untrained"]["gap"]
        ax.plot([u, u], [base - 0.42, base + 0.42], color="#9ca3af", lw=1.6, ls=(0, (3, 2)), zorder=4)
        if c == 0: ax.text(-1.5, base, sname, ha="right", va="center", fontsize=9.3, color=cs.INK)
    ax.set_yticks([]); ax.set_xlim(0, 75); ax.set_ylim(-0.6, len(SETS) - 0.4)
    ax.set_xlabel("how far the substitute's rate is from the target's, averaged over the tasks (%)", fontsize=9)
    ax.set_title(f"Gap to {tg}", loc="left", fontsize=11.5, pad=8)
fig.text(0.012, 0.012, "Dashed grey line: untrained Qwen3.6-27B's gap. Black lines: 95% intervals (every count resampled 4,000 times). Same rollouts in all three arms; only the reasoning differs "
         "(summaries are about a fifth of the length). One training seed;\n30 to 40 finished runs per rate. Data: gap_3dec/gap_data.json, the same runs as Figure 4 of the report.", fontsize=8.2, color=cs.FAINT)
fig.text(0.012, 0.70, "held-out task", rotation=90, fontsize=9, color=cs.MUTED, va="center")
fig.text(0.012, 0.27, "tasks averaged", rotation=90, fontsize=9, color=cs.MUTED, va="center")
fig.savefig(os.path.join(H, "reasoning_check.png"), dpi=200)
