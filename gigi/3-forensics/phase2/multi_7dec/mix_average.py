"""mix_average.py (10 Dec 2026): does a reader trained on several authors act like each author, or like their average?

Same gap as the report (mean |rate difference| over the 6 held-out tasks), measured from each mixed reader at every
checkpoint to (a) each author and (b) the average of the authors it was trained on (each task's rate averaged). Every
training set has the same 631 runs (scripts/p2multi_build.py), so the two-author reader saw about 315 runs per author and
the three-author reader about 210. Reads multi_data.json; writes mix_average.json and prints a table.
  python3 gigi/3-forensics/phase2/multi_7dec/mix_average.py
Result (10 Dec): the three-author reader moves partway toward GLM-5.3 (62.8 -> 40.8 points) and away from DeepSeek V4 Pro
and GPT-OSS-120B (28.8 -> 31.6, 40.0 -> 41.2). It ends 18.7 points from the three authors' average (32.7 untrained), but
that is no evidence it learned the average: the one-author DeepSeek reader is closer to it (14.6), because the average is
mostly DeepSeek and GPT-OSS. So it matches neither each author nor a clean average.
"""
import json, pathlib

HERE = pathlib.Path(__file__).resolve().parent
md = json.load(open(HERE / "multi_data.json"))
T = md["differ"]; A = md["teachers"]
DS, OSS, GLM = "DeepSeek V4 Pro", "GPT-OSS 120B", "GLM 5.3"
rate = lambda kn: kn[0] / kn[1]
targets = {a: {t: rate(A[a][t]) for t in T} for a in A}
targets["average of DeepSeek + GPT-OSS"] = {t: (rate(A[DS][t]) + rate(A[OSS][t])) / 2 for t in T}
targets["average of all three"] = {t: (rate(A[DS][t]) + rate(A[OSS][t]) + rate(A[GLM][t])) / 3 for t in T}
gap = lambda reader, target: round(100 * sum(abs(rate(reader[t]) - target[t]) for t in T) / len(T), 1)

out = {"passes": md["sets"]["mtmix3"]["passes"], "untrained": {n: gap(md["before"], tg) for n, tg in targets.items()}, "readers": {}}
for k in ("mtmix2", "mtmix3", "mtds", "mtoss", "mtglm"):
    out["readers"][k] = {n: [gap(c, tg) for c in md["sets"][k]["counts"]] for n, tg in targets.items()}
json.dump(out, open(HERE / "mix_average.json", "w"), indent=1)
print("gap after 2 epochs (untrained in brackets)")
for k in ("mtmix2", "mtmix3"):
    print(k, {n: f"{v[-1]} ({out['untrained'][n]})" for n, v in out["readers"][k].items()})
