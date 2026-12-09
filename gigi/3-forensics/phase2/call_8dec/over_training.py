"""over_training.py (8 Dec 2026): gap over training for the five multi-teacher students on the NEW held-out tasks
(GG 8 Dec: "the gap over training actually is what I need, those numbers updated with the new task environments").
Reads ../multi_7dec/multi_data.json (built by multi_data.py from results/distill_p2gen_mt*_eval.csv; revert_or_refactor
uses the 131,072-token re-test copies where they exist). Writes over_training.json:
  avg[set][teacher] = per saved copy (0, 0.5, 1, 1.5, 2 passes) the average gap over the 5 held-out tasks where the
    teachers differ, without revert_or_refactor (its windows differ between students), with a 95% range (4,000 re-draws);
  task[set][task] = per saved copy the gap to the set's own teacher (single-teacher sets only), Newcombe 95% interval.
"""
import json, os, random
H = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(H, "..", "multi_7dec", "multi_data.json")))
T = d["teachers"]; FIVE = list(d["differ"])   # 9 Dec: all 6 held-out tasks; every student now has revert_or_refactor at 131,072 tokens
rng = random.Random(20261208); B = 4000
def avg(s, t):
    if any(s[k][1] == 0 for k in FIVE): return None
    m = sum(abs(s[k][0] / s[k][1] - t[k][0] / t[k][1]) for k in FIVE) / len(FIVE)
    dr = sorted(sum(abs(rng.binomialvariate(s[k][1], s[k][0] / s[k][1]) / s[k][1] - rng.binomialvariate(t[k][1], t[k][0] / t[k][1]) / t[k][1]) for k in FIVE) / len(FIVE) for _ in range(B))
    return [round(100 * m, 1), round(100 * dr[int(.025 * B)], 1), round(100 * dr[int(.975 * B) - 1], 1)]
out = {"five": FIVE, "tasks": d["tasks"], "control": d["control"], "teachers": d["teacher_names"], "sets": {}}
for k, s in d["sets"].items():
    o = {"passes": s["passes"], "teachers": s["teachers"],
         "avg": {tn: [avg(c, T[tn]) for c in s["counts"]] for tn in d["teacher_names"]},
         "counts": s["counts"]}
    if len(s["teachers"]) == 1:
        tn = s["teachers"][0]
        o["task"] = {t: [None if g is None else [g["gap"], g["lo"], g["hi"]] for g in s["gaps"][tn][t]] for t, _ in d["tasks"]}
    out["sets"][k] = o
json.dump(out, open(os.path.join(H, "over_training.json"), "w"), separators=(",", ":"))
for k, o in out["sets"].items():
    print(k, o["passes"], {tn: [a[0] if a else None for a in v] for tn, v in o["avg"].items() if tn in o["teachers"]})
    if "task" in o: print("   ", {t: [g[0] if g else None for g in v] for t, v in o["task"].items()})
