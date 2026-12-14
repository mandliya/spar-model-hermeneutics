"""talk_poster_data.py (9 Dec 2026): the numbers the lightning-talk deck (~/spar-demo-day-talk) and the SPAR poster
need, taken from the same files as the final report, so slides, poster and report agree:
  - ../call_8dec/over_training.json: the three-author round (six held-out tasks + lazy_investigation control), mean gap
    per reader and author at every saved copy, 95% bootstrap ranges (Fig 1-3 of the report);
  - ../multi_7dec/multi_data.json: per-task counts for authors, untrained Qwen3.6-27B and each reader (Fig 1);
  - ../gap_3dec/gap_data.json: the earlier round (full / summarised / no reasoning, other training data), averaged over
    the three tasks held out in both rounds (secret_number, tower_of_hanoi, currency_conversion) = its "differed" group.
Writes talk_poster_data.json."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, "..")
ot = json.load(open(os.path.join(P, "call_8dec", "over_training.json")))
md = json.load(open(os.path.join(P, "multi_7dec", "multi_data.json")))
gd = json.load(open(os.path.join(P, "gap_3dec", "gap_data.json")))
THREE = ["secret_number", "tower_of_hanoi", "currency_conversion"]
for t, g in gd["groups"].items():
    assert sorted(g["differed"]) == sorted(THREE), (t, g["differed"])
out = {"source": "gigi/3-forensics/phase2/talk_poster_9dec/talk_poster_data.py", "held_out": ot["five"], "control": ot["control"],
       "task_names": ot["tasks"], "authors": ot["teachers"],
       "gap": {s: {"passes": v["passes"], "trained_on": v["teachers"],
                   "to": {a: [{"gap": x[0], "lo": x[1], "hi": x[2]} for x in arr] for a, arr in v["avg"].items()}}
               for s, v in ot["sets"].items()},
       "earlier": {name: {"author": v["teacher"], "passes": v["passes"],
                          "gap3": [{"gap": x["gap"], "lo": x["lo"], "hi": x["hi"]} for x in v["avg"]["differed"]]}
                   for name, v in gd["sets"].items()}}
# over_training.json rounds gaps to 0.1 (11.48 -> 11.5 -> shown as 12); take the unrounded gap from multi_data.json,
# as the final report's figures do (GG, 14 Dec: 11%)
for s, v in out["gap"].items():
    for a, rows in v["to"].items():
        src = md["sets"][s]["avg"][a]; assert len(src) == len(rows)
        for r, m in zip(rows, src): r["gap"] = m["gap"]
def wilson(k, n, z=1.959964):
    if n == 0: return {"k": 0, "n": 0, "pct": None, "lo": None, "hi": None}
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5) / d
    return {"k": k, "n": n, "pct": round(100 * p, 1), "lo": round(100 * max(0, c - h), 1), "hi": round(100 * min(1, c + h), 1)}
# per-task counts for the arrow charts (report Fig 1): untrained, every reader at 2 epochs (last saved copy), authors
out["counts"] = {"before": {t: wilson(*kn) for t, kn in md["before"].items()},
                 "authors": {a: {t: wilson(*kn) for t, kn in v.items()} for a, v in md["teachers"].items()},
                 "readers": {s: {t: wilson(*kn) for t, kn in v["counts"][-1].items()} for s, v in md["sets"].items()}}
json.dump(out, open(os.path.join(H, "talk_poster_data.json"), "w"), indent=1)
for s, v in out["gap"].items():
    print(s, {a: (round(x[0]["gap"]), round(x[-1]["gap"])) for a, x in v["to"].items()})
for n, v in out["earlier"].items():
    print(f"{n:42} {v['gap3'][0]['gap']:5} -> {v['gap3'][-1]['gap']:5}  [{v['gap3'][-1]['lo']}, {v['gap3'][-1]['hi']}]")
