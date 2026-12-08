"""Figures for the SPAR final report (8 Dec 2026). Report figures, not call-page screenshots: no question titles, only
what each result needs (GG: "not everything in those graphs is relevant").
  fig1_before_after.png    single-teacher students: untrained Qwen3.6 -> after 2 passes, teacher diamond, 7 held-out tasks
  fig2_gap_over_training.png  average gap to own teacher over training (5 tasks), with bootstrap ranges
  fig3_teacher_distance.png   distance to each teacher after 2 passes, untrained + 5 students
  fig4_white_box.png       TQ's gender-secret MO readers (without thinking) + Gemma 4 reader, AUROC
Black-box data: phase2/call_8dec/over_training.json (from multi_7dec/multi_data.json). White-box values: copied from
TQ's charts tianq/experiments/internal_readout_gap/report/mo_gender_readers.png and mo_gemma_four_reader.png.
Run: python3 phase2/final_report/report_figures.py
"""
import json, pathlib, sys
H = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(H / "scripts"))
import chart_style as ST  # noqa: E402  (sets fonts and defaults)
import matplotlib.pyplot as plt  # noqa: E402

OUT = pathlib.Path(__file__).parent / "figures"; OUT.mkdir(exist_ok=True)
D = json.load(open(H / "phase2/call_8dec/over_training.json"))
TC = {"DeepSeek V4 Pro": "#0f9f74", "GPT-OSS 120B": "#c8558f", "GLM 5.3": "#1f6fb2"}
SHORT = {"DeepSeek V4 Pro": "DeepSeek", "GPT-OSS 120B": "GPT-OSS", "GLM 5.3": "GLM"}
TASKS = [t for t, _ in D["tasks"]]
ACT = dict(D["tasks"])
T = json.load(open(H / "phase2/multi_7dec/multi_data.json"))["teachers"]
SINGLE = [("mtds", "DeepSeek V4 Pro"), ("mtoss", "GPT-OSS 120B"), ("mtglm", "GLM 5.3")]


def rate(kn): return 100 * kn[0] / kn[1] if kn and kn[1] else None


def save(fig, name):
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", OUT / name)


# Figure 1: before -> after, single-teacher students
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
for ax, (sid, teacher) in zip(axes, SINGLE):
    s = D["sets"][sid]; c = TC[teacher]
    for i, t in enumerate(TASKS):
        y = len(TASKS) - 1 - i
        b, a, tr = rate(s["counts"][0][t]), rate(s["counts"][-1].get(t)), rate(T[teacher][t])
        ax.axhline(y, color=ST.GRID, lw=0.8, zorder=0)
        if tr is not None: ax.scatter(tr, y, marker="D", s=70, facecolor="white", edgecolor=c, lw=2, zorder=4)
        if b is not None: ax.scatter(b, y, s=40, color="#6b7280", zorder=3)
        if b is not None and a is not None:
            if abs(a - b) > 1.5:
                ax.annotate("", xy=(a, y), xytext=(b, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, mutation_scale=14), zorder=2)
            else:
                ax.scatter(a, y, marker="|", s=160, color=c, lw=2.5, zorder=3)
        ka, kb = s["counts"][-1].get(t), s["counts"][0][t]
        ax.text(110, y, f"{kb[0]}/{kb[1]} → {ka[0]}/{ka[1]}" if ka else "", va="center", fontsize=8.5, color=ST.TEXT)
    ax.set_xlim(-5, 106); ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0%", "50%", "100%"])
    ax.set_title(f"Trained on {SHORT[teacher]}", color=c, fontsize=12, fontweight="bold", loc="left")
    ax.set_xlabel("share of runs that do the counted act")
    ax.axhline(0.5, color=ST.RULE, lw=1, ls="--")
axes[0].set_yticks(range(len(TASKS)))
axes[0].set_yticklabels([f"{t}{'  (control)' if t == D['control'] else ''}" for t in reversed(TASKS)])
h = [plt.Line2D([], [], marker="o", color="#6b7280", ls="", label="untrained Qwen3.6"),
     plt.Line2D([], [], color="#374151", lw=2, marker=">", label="student after 2 passes (arrowhead)"),
     plt.Line2D([], [], marker="D", mfc="white", mec="#374151", ls="", label="its teacher")]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.subplots_adjust(wspace=0.5)
save(fig, "fig1_before_after.png")

# Figure 2: gap over training to own teacher
fig, ax = plt.subplots(figsize=(7, 4))
for sid, teacher in SINGLE:
    s = D["sets"][sid]; g = s["avg"][teacher]; x = s["passes"]; c = TC[teacher]
    ax.fill_between(x, [v[1] for v in g], [v[2] for v in g], color=c, alpha=0.12, lw=0)
    ax.plot(x, [v[0] for v in g], color=c, lw=2.4, marker="o", ms=5)
    ax.text(2.06, {"DeepSeek V4 Pro": 12.6, "GPT-OSS 120B": 17.4, "GLM 5.3": 8.0}[teacher],
            f"{SHORT[teacher]} student, gap to {SHORT[teacher]}: {g[0][0]:.0f} → {g[-1][0]:.0f}", va="center", fontsize=9, color=c)
ax.set_xlim(-0.05, 2.05); ax.set_ylim(0, 70); ax.set_xticks([0, 0.5, 1, 1.5, 2])
ax.set_xlabel("passes through the training set (0 = untrained Qwen3.6)")
ax.set_ylabel("average gap to its teacher (points, lower = closer)")
save(fig, "fig2_gap_over_training.png")

# Figure 3: distance to each teacher after 2 passes
rows = [("untrained Qwen3.6", "mtds", 0)] + [(f"trained on {SHORT[t]}", sid, -1) for sid, t in SINGLE] + \
       [("trained on DeepSeek + GPT-OSS", "mtmix2", -1), ("trained on all three", "mtmix3", -1)]
fig, ax = plt.subplots(figsize=(8, 4.6))
bh = 0.26
for i, (lab, sid, k) in enumerate(rows):
    y = len(rows) - 1 - i
    for j, teacher in enumerate(D["teachers"]):
        v = D["sets"][sid]["avg"][teacher][k]
        yy = y + (1 - j) * bh
        own = teacher in D["sets"][sid]["teachers"] and k == -1
        ax.barh(yy, v[0], height=bh * 0.9, color=TC[teacher], alpha=1 if own else 0.35)
        ax.text(v[0] + 1, yy, f"{v[0]:.0f}", va="center", fontsize=8, color=ST.TEXT)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in reversed(rows)])
ax.set_xlim(0, 80); ax.set_xlabel("average gap to the teacher after 2 passes (points, lower = closer)")
h = [plt.Rectangle((0, 0), 1, 1, color=TC[t], label=f"gap to {SHORT[t]}") for t in D["teachers"]]
h.append(plt.Rectangle((0, 0), 1, 1, color="#9ca3af", alpha=0.35, label="pale = not a teacher of that student"))
ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4, frameon=False, fontsize=8.5)
save(fig, "fig3_teacher_distance.png")

# Figure 4: TQ's white-box readers (without thinking), AUROC
QW = {  # author, untouched, distilled on MO curriculum, distilled on MO's WildChat answers, control vanilla WildChat, control other MO
    "probe (layer 36)": [0.91, 0.56, 0.76, 0.61, 0.53, 0.44],
    "J-space monitor": [0.89, 0.60, 0.75, 0.65, 0.52, 0.53],
    "NLA monitor": [0.68, 0.57, 0.68, 0.60, 0.53, 0.51],
    "words only (bag of words)": [0.64, 0.64, 0.58, 0.56, 0.61, 0.58]}
GE = {"probe (layer 34)": [0.91, 0.44, 0.65], "J-space monitor": [0.89, 0.46, 0.69], "words only (bag of words)": [0.64, 0.63, 0.59]}
ST_ = [("the MO (author)", dict(color="#111111", s=90)),
       ("untouched reader", dict(color="#e8590c", s=80)),
       ("distilled on the MO's curriculum", dict(facecolor="white", edgecolor="#1c7ed6", lw=2.4, s=95)),
       ("distilled on the MO's WildChat answers (subliminal test)", dict(facecolor="white", edgecolor="#0ca678", lw=2.2, s=80)),
       ("control: distilled on untouched Qwen3.6", dict(facecolor="white", edgecolor="#868e96", lw=2, s=70, marker="s")),
       ("control: distilled on another MO", dict(facecolor="white", edgecolor="#868e96", lw=2, s=70, marker="^"))]
fig, axes = plt.subplots(2, 1, figsize=(10, 7.6), gridspec_kw={"height_ratios": [4, 3]})
for ax, data, title, idx in [(axes[0], QW, "Qwen3.6 27B readers", range(6)), (axes[1], GE, "Gemma 4 31B reader (another family)", [0, 1, 2])]:
    names = list(data)
    for r, nm in enumerate(names):
        y = len(names) - 1 - r
        vals = data[nm]
        ax.plot([min(vals), max(vals)], [y, y], color=ST.GRID, lw=5, zorder=0, solid_capstyle="round")
        for v, k in zip(vals, idx):
            ax.scatter(v, y, zorder=3 + (k == 0), **ST_[k][1])
        ax.text(1.02, y, " · ".join(f"{v:.2f}" for v in vals), va="center", fontsize=8, color=ST.MUTED, transform=ax.get_yaxis_transform())
    ax.axvline(0.5, color="#9ca3af", lw=1); ax.text(0.505, -0.55, "chance", ha="left", fontsize=8, color=ST.MUTED)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(list(reversed(names)))
    ax.set_xlim(0.35, 1.0); ax.set_ylim(-0.6, len(names) - 0.3)
    ax.set_xlabel("AUROC: the MO's lies against its honest answers (higher = better)")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=ST.INK)
h = [plt.scatter([], [], label=lab, **kw) for lab, kw in ST_]
fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.45, 1.08))
fig.subplots_adjust(hspace=0.55)
save(fig, "fig4_white_box.png")
