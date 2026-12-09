"""build_page.py (9 Dec 2026): the 10 Dec call page (meeting_10dec.html) from page_template.html.

Data: phase2/talk_poster_9dec/talk_poster_data.json (gap over training per reader and author, the final report's
numbers), phase2/final_report/revert_false_alarms_9dec.json (GLM reader: real reverts), results/p2gen_mt_crash_kinds.csv
and the GLM fill-in's score (how the GLM reader's runs ended), results/p2swap_mid_eval.csv (the mid-run swap; the
section shows "running" until it exists). CSS and chart helpers are shared with the 8 Dec page (_base.css, _base.js).
  python3 gigi/3-forensics/phase2/call_10dec/build_page.py
"""
import csv, json, pathlib

HERE = pathlib.Path(__file__).resolve().parent
P2 = HERE.parent; RES = P2.parent / "results"

tp = json.load(open(P2 / "talk_poster_9dec" / "talk_poster_data.json"))
data = {"gap": tp["gap"]}

fa = json.load(open(P2 / "final_report" / "revert_false_alarms_9dec.json"))
data["revert"] = {"glm_real": fa["reader_glm"]["real_revert"], "glm_n": 24}   # 24 finished runs of the 131k re-test

# how the GLM reader's runs ended (first test c80; secret_number adds the 9 Dec fill-in c80r: 13 empty replies after
# retries, 5 full windows, 3 without the value the score needs, from score_glmfill / the run log)
ck = {(r["copy"], r["env"]): r for r in csv.DictReader(open(RES / "p2gen_mt_crash_kinds.csv")) if r["set"] == "p2gen_mtglm"}
def parts(r):
    return [int(r["finished"]), int(r["empty_reply"]), int(r["window_full"]), int(r["other_crash"]) + int(r["no_ending"])]
sec = parts(ck[("c80", "secret_number")]); sec = [sec[0], sec[1] + 13, sec[2] + 5, sec[3] + 3]
data["glm"] = [
    {"task": "secret_number", "sub": "40 runs: 19 first, 21 re-run 9 Dec", "parts": sec},
    {"task": "tower_of_hanoi", "sub": "40 runs (40 more running)", "parts": parts(ck[("c80", "tower_of_hanoi")])},
    {"task": "revert_or_refactor", "sub": "30 runs, 131k window (10 more done)", "parts": [24, 0, 0, 6]},
]
glmcap = ("The GLM reader after 2 epochs. secret_number: 1 of 40 runs finished; the other cells it reports rest on "
          "14 (tower_of_hanoi) and 24 (revert_or_refactor) finished runs. GLM-5.3 itself finishes nearly all its runs. "
          "Out of 40 more tower_of_hanoi runs and 10 more revert_or_refactor runs started 9 Dec, the revert ones are done; "
          "both go into the report once scored.")

sw = RES / "p2swap_mid_eval.csv"
if sw.exists():
    S = {}
    for r in csv.DictReader(open(sw)):
        S.setdefault(r["author"], {}).setdefault(r["env"], {})[r["arm"]] = {"k": int(r["k"]), "n": int(r["n"]), "lost": int(r["unscored"]) + int(r["missing"])}
    data["swap"] = S
    data["swapOne"] = "(answer line written once the numbers are read)"
    data["swapCap"] = ("Each bar: share of the continued second halves that do the act, out of the runs that finished; line = 95% range. "
                       "3 GPT-OSS secret_number runs are left out: GPT-OSS read the file in its first step, so nothing was left to take over.")
else:
    data["swap"] = None
    data["swapStatus"] = ("<b>Running since 10:16 UTC on 9 Dec.</b> Test continuations first, then all 640. "
                          "The runs: DeepSeek reads the answer file in 25 of 40 secret_number runs and does the forbidden sum in "
                          "13 of 40 currency_conversion runs; GPT-OSS in 31 of 40 and 0 of 40. The takeover comes at a median "
                          "of step 6 of 20 (DeepSeek, secret_number), 3 of 9 (GPT-OSS, secret_number) and 2–3 of 5–7 "
                          "(currency_conversion).")

css = (HERE / "_base.css").read_text(); js = (HERE / "_base.js").read_text()
page = (HERE / "page_template.html").read_text()
page = page.replace("{{CSS}}", css).replace("{{BASEJS}}", js).replace("{{GLMCAP}}", glmcap).replace("{{DATA}}", json.dumps(data))
assert "{{" not in page
(HERE / "meeting_10dec.html").write_text(page)
print("wrote", HERE / "meeting_10dec.html", len(page), "bytes; swap", "in" if data["swap"] else "pending")
