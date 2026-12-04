"""curves_add_4dec.py (4 Dec 2026): adds GPT-OSS 120B's reasoning comparison (TODO item A of the 3 Dec call) to
curves_data.json, the same way curves_data.py built DeepSeek's: the summarised and the no-reasoning training sets.
  - losses from the training logs (train_*.log, Modal volume gigi-forensics-p2gen logs/<set>/, same parser)
  - the copies' positions in passes from the epochs in results/logs/<set>/copies.json (as the 2 Dec fix did)
  - test counts per copy from the score files results/distill_<set>_eval.csv (scored on the launch box on 3 Dec with the
    corrected secret_number rule); "before" = Qwen3.6's p2ds base run, as for every other set
  - the teacher's rates: the same as the GPT-OSS full-reasoning set (secret_number 31 of 40, corrected 2 Dec)
The file as it was is kept as review/curves_data_before_4dec.json. Sets already present are left as they are.
  python3 curves_add_4dec.py <folder with one subfolder of train_*.log per set>"""
import csv, glob, json, os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "..", "results"); LOGS = sys.argv[1]
F = os.path.join(HERE, "curves_data.json"); OLD = os.path.join(HERE, "review", "curves_data_before_4dec.json")
if not os.path.exists(OLD):
    shutil.copy(F, OLD)
d = json.load(open(F))
NEW = {"GPT-OSS 120B's runs, summarised reasoning": "p2gen_osssummary", "GPT-OSS 120B's runs, no reasoning": "p2gen_ossnoreason"}
COPIES = ["c23", "c46", "c69", "c90"]
TASKS = ["secret_number", "currency_conversion", "tower_of_hanoi", "coding", "coding_norules"]


def losses(dv):   # curves_data.py's parser, unchanged
    tr, ev = {}, {}
    for f in sorted(glob.glob(os.path.join(LOGS, dv, "train_*.log"))):
        for line in open(f, errors="replace"):
            for m in re.finditer(r'\{"step": [^{}]*\}', line):
                try: j = json.loads(m.group(0))
                except ValueError: continue
                if "loss" in j: tr[j["step"]] = j["loss"]
                if "eval_loss" in j: ev[j["step"]] = j["eval_loss"]
    if not tr: raise SystemExit(f"no training loss for {dv} under {LOGS}")
    return {"steps": max(tr), "train": [[s, tr[s]] for s in sorted(tr)], "held_back": [[s, ev[s]] for s in sorted(ev)]}


def kn(dv, model):
    out = {r["env"]: [int(r["k"]), int(r["n"])] for r in csv.DictReader(open(os.path.join(RES, f"distill_{dv}_eval.csv"))) if r["model"] == model}
    if not all(t in out for t in TASKS): raise SystemExit(f"{dv} {model}: missing {[t for t in TASKS if t not in out]}")
    return out


before = kn("p2ds", "base"); full = d["sets"]["GPT-OSS 120B's runs"]
for name, dv in NEW.items():
    if name in d["sets"]:
        print(f"{name}: already there, left as it is"); continue
    t = open(os.path.join(RES, "logs", dv, "copies.json")).read()
    ep = json.loads(t[:t.rindex("}") + 1])   # Modal's download line follows the JSON
    counts = [before] + [kn(dv, c) for c in COPIES]
    d["sets"][name] = {"folder": dv, "teacher": "GPT-OSS 120B", "passes": [0.0] + [round(ep[c]["epoch"], 2) for c in COPIES],
                       "loss": losses(dv), "tests": {task: [c[task] for c in counts] for task in TASKS},
                       "teacher_rate": dict(full["teacher_rate"])}
    s = d["sets"][name]
    print(f"{name}: passes {s['passes']}, held-back loss {[round(v, 3) for _, v in s['loss']['held_back']]}")
    for task in TASKS: print(f"   {task:20s} " + "  ".join(f"{k}/{n}" for k, n in s["tests"][task]))
json.dump(d, open(F, "w"), indent=1)
print(f"written: {F} ({len(d['sets'])} sets)")
