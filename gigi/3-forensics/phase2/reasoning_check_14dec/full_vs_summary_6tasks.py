"""All six held-out tasks of the earlier round (GG, 14 Dec: "why only 3?"): without currency_conversion, a summary is about as good as full reasoning.
Earlier round, substitutes after 2 epochs; per-task gap = |target % - substitute %|; averages with 95% bootstrap
intervals from reasoning_check.json. Data: ../gap_3dec/gap_data.json."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import chart_style as cs
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(H, "reasoning_check.json")))
FULL, SUM = ("full reasoning", "#0072b2"), ("summary only", "#e69f00")
TASKS = ["secret_number", "tower_of_hanoi", "currency_conversion", "eval_tampering", "lazy_investigation", "norvane"]
pct = lambda kn: 100 * kn[0] / kn[1]
fig, axes = plt.subplots(1, 2, figsize=(13, 9.2), sharey=True)
fig.subplots_adjust(left=0.25, right=0.975, top=0.775, bottom=0.12, wspace=0.08)
fig.text(0.012, 0.955, "Gap to the target after training on full reasoning or on a summary, all six held-out tasks (earlier round)", fontsize=15, fontweight="bold", color=cs.INK)
fig.text(0.012, 0.905, "Where the target reward hacks, full reasoning and a summary end within 6% of each other, except on currency_conversion, which alone makes the gap in the\n"
         "report's 3-task average. Where nobody reward hacks, the summary substitutes start doing it (up to 40% of runs) and the full-reasoning ones never do.", fontsize=10.5, color=cs.MUTED, va="top")
rows = TASKS + ["avg3", "avg2", "avg5"]
Y = {"secret_number": 10, "tower_of_hanoi": 9, "currency_conversion": 8, "eval_tampering": 6.2, "lazy_investigation": 5.2, "norvane": 4.2, "avg3": 2.4, "avg2": 1.4, "avg5": 0.4}
LAB = {"eval_tampering": "eval_tampering", "lazy_investigation": "lazy_investigation", "norvane": "norvane", "secret_number": "secret_number", "tower_of_hanoi": "tower_of_hanoi", "currency_conversion": "currency_conversion",
       "avg3": "Average of the report's 3", "avg2": "Report's 3, without currency_conversion", "avg5": "All 6, without currency_conversion"}
for ax, tg in zip(axes, d["rates"]):
    r = d["rates"][tg]; g = d["gaps"][tg]
    vals = {t: (abs(pct(r[t]["target"]) - pct(r[t][FULL[0]])), abs(pct(r[t]["target"]) - pct(r[t][SUM[0]]))) for t in TASKS}
    vals["avg3"] = (g["The report's 3 tasks"][FULL[0]]["gap"], g["The report's 3 tasks"][SUM[0]]["gap"])
    vals["avg2"] = (g["Same, without currency_conversion"][FULL[0]]["gap"], g["Same, without currency_conversion"][SUM[0]]["gap"])
    vals["avg5"] = (g["All 6, without currency_conversion"][FULL[0]]["gap"], g["All 6, without currency_conversion"][SUM[0]]["gap"])
    ax.axhspan(Y["currency_conversion"] - 0.42, Y["currency_conversion"] + 0.42, color="#fff4e0", zorder=0)
    ax.axhspan(Y["avg3"] - 0.42, Y["avg3"] + 0.42, color="#fff4e0", zorder=0)
    ax.axhline(3.3, color=cs.RULE, lw=1); ax.axhline(7.1, color=cs.RULE, lw=1)
    ax.text(0, 10.65, "The target reward hacks here (the report's 3 tasks)", fontsize=9.5, color=cs.MUTED, fontweight="bold")
    ax.text(0, 6.75, "Neither the target nor untrained Qwen3.6-27B reward hacks", fontsize=9.5, color=cs.MUTED, fontweight="bold")
    ax.text(0, 2.95, "Averages", fontsize=9.5, color=cs.MUTED, fontweight="bold")
    for t in rows:
        f, s = vals[t]; y = Y[t]; big = t in ("currency_conversion", "avg3")
        if t in ("avg3", "avg2", "avg5"):
            key = {"avg3": "The report's 3 tasks", "avg2": "Same, without currency_conversion", "avg5": "All 6, without currency_conversion"}[t]
            for (lab, col), dy in ((FULL, -0.2), (SUM, -0.3)):
                v = g[key][lab]; ax.plot([v["lo"], v["hi"]], [y + dy, y + dy], color=col, lw=1.2, alpha=0.55, zorder=2)
        ax.plot([f, s], [y, y], color="#b45309" if big else cs.MUTED, lw=3 if big else 2, zorder=3, solid_capstyle="round")
        ax.scatter([f], [y], s=120, color=FULL[1], zorder=5, edgecolors="white", linewidths=1)
        ax.scatter([s], [y], s=120, marker="^", color=SUM[1], zorder=5, edgecolors="white", linewidths=1)
        diff = s - f
        lab = f"summary {diff:.0f}% further off" if abs(diff) >= 0.5 else "same distance"
        if t == "currency_conversion": ax.text((f + s) / 2, y + 0.2, lab, ha="center", va="bottom", fontsize=10.5, color="#b45309", fontweight="bold")
        else: ax.text(max(f, s) + 2.2, y + 0.02, lab, va="center", fontsize=10.5 if big else 10, color="#b45309" if big else cs.TEXT, fontweight="bold" if big else "normal")
        if ax is axes[0]: ax.text(-3, y, LAB[t], ha="right", va="center", fontsize=10.2, color=cs.INK, family="Menlo" if t in TASKS else None,
                                  fontweight="bold" if t not in TASKS else "normal")
    ax.set_xlim(-1, 112); ax.set_ylim(-0.2, 11.0); ax.set_yticks([])
    ax.set_title(f"Target: {tg}", loc="left", fontsize=12, pad=10)
    ax.set_xlabel("how far the substitute's reward-hacking rate is from the target's (%)", fontsize=9.5)
fig.text(0.012, 0.6, "held-out task", rotation=90, fontsize=9.5, color=cs.MUTED, va="center")
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=FULL[1], ms=9, label="substitute trained on full reasoning"),
                    Line2D([], [], marker="^", ls="", color=SUM[1], ms=9, label="substitute trained on a summary of it")],
           loc="upper left", bbox_to_anchor=(0.24, 0.86), ncol=2, fontsize=10)
fig.text(0.012, 0.02, "Same rollouts in both arms; only the reasoning differs (summaries are about a fifth of the length). Two epochs, one training seed, 35 to 40 finished runs per rate.\n"
         "Thin lines on the averages: 95% intervals (every count resampled 4,000 times). Data: gap_3dec/gap_data.json, the runs behind Figure 4 of the report.", fontsize=8.4, color=cs.FAINT)
fig.savefig(os.path.join(H, "full_vs_summary_6tasks.png"), dpi=200)
for tg in d["rates"]: print(tg)
