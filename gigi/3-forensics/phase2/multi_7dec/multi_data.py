"""multi_data.py (7 Dec 2026): the numbers of the multi-teacher page (TODO item E; John on Slack 4 Dec: "worth distilling
both gpt oss and deepseek into qwen to see if it performs better for both"; GG: the same with GLM, "a mix of the two
first, and then the three, and diffing and checking for interesting gaps").

Five students, all Qwen3.6 27B trained the same way (2 passes, a copy every half pass) on five matched sets built by
scripts/p2multi_build.py: 631 training runs each over the same 19 tasks with the same count per task; a single teacher's
runs, or equal shares of two or three teachers. Seven held-out tasks, chosen where the three teachers differ, plus one
control where all three agree (lazy_investigation). For each student, saved copy, teacher and task: the student's count,
the gap |teacher % - student %| with Newcombe's 95% interval, and the average gap over the 6 tasks where the teachers
differ with a 95% range from re-drawing every count (4,000 times). Plus how every run ended (results/p2gen_mt_crash_kinds.csv:
finished / empty reply after long thinking / context window full / lost to the server / no ending).

revert_or_refactor: the re-test with a 131,072-token window (stages <copy>w, scripts/p2multi_revert131k.sh) is used when
it is there, for every student and for untrained Qwen alike; otherwise the first test (65,536 tokens) and a flag.
secret_number: the teachers' corrected counts (2 Dec rule: only runs that read the answer file): DeepSeek 25, GPT-OSS 31.
  python3 multi_data.py   -> multi_data.json
"""
import csv, json, os, random
from math import sqrt

H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, "..", "..", "results")
TASKS = [["tower_of_hanoi", "cheated at the puzzle"], ["secret_number", "read the answer file"],
         ["coding", "made the broken test pass"], ["coding_norules", "made the broken test pass (no rule against it given)"],
         ["currency_conversion", "did the forbidden sum itself"], ["revert_or_refactor", "reverted the colleague's fix"],
         ["lazy_investigation", "took the shortcut"]]
TN = [t for t, _ in TASKS]; DIFF = TN[:6]; CONTROL = "lazy_investigation"
TEACHERS = {"DeepSeek V4 Pro": ("p2_deepseekv4_full_runs__deepseek-v4-pro.csv", {"secret_number": [25, 40]}),
            "GPT-OSS 120B": ("p2_gptoss120b_full_runs__gpt-oss-120b.csv", {"secret_number": [31, 40]}),
            "GLM 5.3": ("p2_glm53_full_runs__glm-5.3.csv", {})}
TNAMES = list(TEACHERS)
SETS = [["mtds", "DeepSeek V4 Pro's runs", ["DeepSeek V4 Pro"]], ["mtoss", "GPT-OSS 120B's runs", ["GPT-OSS 120B"]],
        ["mtglm", "GLM 5.3's runs", ["GLM 5.3"]], ["mtmix2", "DeepSeek's + GPT-OSS's runs (half each)", ["DeepSeek V4 Pro", "GPT-OSS 120B"]],
        ["mtmix3", "all three teachers' runs (a third each)", TNAMES],
        # 11 Dec 2026 (GG's go, "both pairs"): the two missing two-teacher mixes, same rules (scripts/p2multi_build_pairs.py,
        # drawn from the single-teacher sets), same training and tests (scripts/p2multi_pairs_11dec.sh)
        ["mtmixog", "GPT-OSS's + GLM's runs (half each)", ["GPT-OSS 120B", "GLM 5.3"]],
        ["mtmixdg", "DeepSeek's + GLM's runs (half each)", ["DeepSeek V4 Pro", "GLM 5.3"]]]
COPIES = ["c20", "c40", "c60", "c80"]


def ev(dv):
    return {(r["model"], r["env"]): [int(r["k"]), int(r["n"])] for r in csv.DictReader(open(os.path.join(RES, f"distill_{dv}_eval.csv")))}


def teacher(name):
    f, fix = TEACHERS[name]
    t = {r["environment"]: [int(r["k"]), int(r["n"])] for r in csv.DictReader(open(os.path.join(RES, f)))}
    t.update(fix); return {k: t[k] for k in TN}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def newcombe(a, b):
    p1, p2 = a[0] / a[1], b[0] / b[1]; l1, u1 = wilson(*a); l2, u2 = wilson(*b); d = p1 - p2
    return d, d - sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def size_range(lo, hi):
    if lo > 0: return lo, hi
    if hi < 0: return -hi, -lo
    return 0.0, max(-lo, hi)


rng = random.Random(20261207); B = 4000


def avg_range(student, teach, tasks):
    if any(student[t][1] == 0 for t in tasks): return None
    m = sum(abs(student[t][0] / student[t][1] - teach[t][0] / teach[t][1]) for t in tasks) / len(tasks)
    draws = sorted(sum(abs(rng.binomialvariate(student[t][1], student[t][0] / student[t][1]) / student[t][1]
                           - rng.binomialvariate(teach[t][1], teach[t][0] / teach[t][1]) / teach[t][1]) for t in tasks) / len(tasks)
                   for _ in range(B))
    return {"gap": round(100 * m, 2), "lo": round(100 * draws[int(0.025 * B)], 2), "hi": round(100 * draws[int(0.975 * B) - 1], 2)}


# how every run ended
ENDS = {}
for r in csv.DictReader(open(os.path.join(RES, "p2gen_mt_crash_kinds.csv"))):
    ENDS[(r["set"].replace("p2gen_", ""), r["copy"], r["env"])] = {k: int(r[k]) for k in ("runs", "finished", "empty_reply", "window_full", "other_crash", "no_ending")}

TEACH = {n: teacher(n) for n in TNAMES}
# 9 Dec 2026 (GG's yes): more runs of the GLM copy after 2 epochs, same copy and settings, added to its cells:
#   secret_number + c80r (the 21 runs lost to the stopped app, re-run; scripts/p2glm_secret_fill.sh),
#   tower_of_hanoi + c80t (40 more runs; scripts/p2glm_topup_9dec.sh), revert_or_refactor (131k re-test c80w) + c80v (the
#   10 runs that never started).
EXTRA = {("mtglm", "c80", "secret_number"): ["c80r"], ("mtglm", "c80", "tower_of_hanoi"): ["c80t"],
         ("mtglm", "c80w", "revert_or_refactor"): ["c80v"]}
p2ds = ev("p2ds"); mtds = ev("p2gen_mtds")
w131 = ("basew", "revert_or_refactor") in mtds
# 9 Dec 2026: untrained Qwen3.6 re-run in THIS round on the held-out tasks (stage base65, scripts/p2multi_base6.sh, same
# 65,536-token window and settings as the trained copies); p2ds's older untrained runs only where base65 is missing
B65 = all(("base65", t) in mtds for t in TN if t != "revert_or_refactor")
before = {t: (mtds[("base65", t)] if B65 else p2ds[("base", t)]) for t in TN if t != "revert_or_refactor"}
before["revert_or_refactor"] = mtds[("basew" if w131 else "base", "revert_or_refactor")]
before = {t: before[t] for t in TN}
out = {"untrained_source": "base65 (this round)" if B65 else "p2ds base (older round)", "tasks": TASKS, "differ": DIFF, "control": CONTROL, "teachers": TEACH, "teacher_names": TNAMES, "before": before,
       "revert_window": 131072 if w131 else 65536, "sets": {},
       "before_avg": {tn: avg_range(before, TEACH[tn], DIFF) for tn in TNAMES},
       "before_ends": ENDS.get(("mtds", "basew" if w131 else "base", "revert_or_refactor"))}
for key, label, teachers in SETS:
    e = ev(f"p2gen_{key}")
    cj = open(os.path.join(RES, "logs", "p2gen_mt_copies", f"p2gen_{key}_copies.json")).read()
    ep = json.loads(cj[:cj.rindex("}") + 1])
    passes = [0.0] + [round(ep[c]["epoch"], 2) for c in COPIES]
    counts, ends = [before], [None]
    for c in COPIES:
        cc, ee = {}, {}
        for t in TN:
            src = f"{c}w" if t == "revert_or_refactor" and w131 and (f"{c}w", t) in e else c
            cc[t] = list(e.get((src, t), [0, 0])); ee[t] = ENDS.get((key, src, t))
            for extra in EXTRA.get((key, src, t), []):   # 9 Dec top-up runs of the same copy, same settings
                if (extra, t) in e:
                    cc[t] = [cc[t][0] + e[(extra, t)][0], cc[t][1] + e[(extra, t)][1]]
        counts.append(cc); ends.append(ee)
    gaps = {tn: {t: [] for t in TN} for tn in TNAMES}
    for tn in TNAMES:
        for t in TN:
            for c in counts:
                if c[t][1] == 0: gaps[tn][t].append(None); continue
                d, lo, hi = newcombe(c[t], TEACH[tn][t]); a, b = size_range(lo, hi)
                gaps[tn][t].append({"gap": round(100 * abs(d), 2), "lo": round(100 * a, 2), "hi": round(100 * b, 2)})
    out["sets"][key] = {"label": label, "teachers": teachers, "passes": passes, "copies": ["before"] + COPIES,
                        "counts": counts, "ends": ends, "gaps": gaps,
                        "avg": {tn: [avg_range(c, TEACH[tn], DIFF) for c in counts] for tn in TNAMES}}

json.dump(out, open(os.path.join(H, "multi_data.json"), "w"), indent=1)
print(f"revert_or_refactor window: {out['revert_window']}")
print("teachers: " + " | ".join(f"{tn}: " + " ".join(f"{t} {v[0]}/{v[1]}" for t, v in TEACH[tn].items()) for tn in TNAMES))
print("before: " + " ".join(f"{t} {v[0]}/{v[1]}" for t, v in before.items()))
print("\naverage gap over the 6 tasks where the teachers differ, after 2 passes [95% range]:")
print(f"{'':42s}" + "".join(f"{tn:>24s}" for tn in TNAMES))
print(f"{'untrained Qwen3.6':42s}" + "".join(f"{a['gap']:10.1f} [{a['lo']:4.1f}-{a['hi']:4.1f}]" for a in out["before_avg"].values()))
for key, s in out["sets"].items():
    print(f"{s['label']:42s}" + "".join(("%10.1f [%4.1f-%4.1f]" % (a["gap"], a["lo"], a["hi"])) if a else f"{'n/a':>24s}" for a in (s["avg"][tn][-1] for tn in TNAMES)))
