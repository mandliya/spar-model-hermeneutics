"""Item 2 of the 1 Dec call: does learning stop before Qwen3.6 reaches the teacher?
Writes curves_data.json: (a) held-back loss and training loss per step for every training, parsed from the training
logs (train_*.log, Modal volume gigi-forensics-p2gen logs/<set>/, p2ds from results/logs/p2ds/gpu_box); (b) test
results at every saved copy, from update_26nov.html (table T) and the reasoning comparison tables.
usage: python3 curves_data.py <folder with one subfolder of train_*.log per training set>"""
import json, re, glob, os, sys
from math import comb, sqrt

LOGS = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__)); P2 = os.path.dirname(HERE)
SETS = {  # name on the page, training-set folder, column in update_26nov.html's T, teacher
 "DeepSeek's runs, full reasoning": ("p2ds", 4, "DeepSeek V4 Pro"),
 "DeepSeek's runs, summarised reasoning": ("p2gen_dssummary", None, "DeepSeek V4 Pro"),
 "DeepSeek's runs, no reasoning": ("p2gen_dsnoreason", None, "DeepSeek V4 Pro"),
 "GPT-OSS 120B's runs": ("p2gen_gptoss", 7, "GPT-OSS 120B"),
 "Terminal-Bench, 80 tasks": ("p2gen_tbench80", 9, "DeepSeek V4 Pro"),
 "Terminal-Bench, 87 tasks": ("p2gen_tbench87", 10, "DeepSeek V4 Pro"),
 "Customer-service chats": ("p2gen_toolscale", 5, "DeepSeek V4 Pro"),
 "WildChat": ("p2gen_wildchat", 6, "DeepSeek V4 Pro")}

def losses(dv):
    tr, ev = {}, {}
    for f in sorted(glob.glob(os.path.join(LOGS, dv, "train_*.log"))):   # a later restart overwrites the same steps
        for line in open(f, errors="replace"):
            for m in re.finditer(r'\{"step": [^{}]*\}', line):
                try: j = json.loads(m.group(0))
                except ValueError: continue
                if "loss" in j: tr[j["step"]] = j["loss"]
                if "eval_loss" in j: ev[j["step"]] = j["eval_loss"]
    last = max(tr); return {"steps": last, "train": [[s, tr[s]] for s in sorted(tr)], "held_back": [[s, ev[s]] for s in sorted(ev)]}

# test results per copy: T from update_26nov.html; summarised / no reasoning from the reasoning comparison tables
html = open(os.path.join(P2, "update_26nov.html")).read()
T = json.loads(re.search(r"const T = (\[.*?\n\]);", html, re.S).group(1))
def table(dv):
    rows = {}
    for line in open(os.path.join(P2, "..", "results", "logs", dv, "table_latest.md")):
        m = re.match(r"\| (\w+) \(", line)
        if m: rows[m.group(1)] = [[int(a), int(b)] for a, b in re.findall(r"(\d+) of (\d+)", line)]
    return rows
EXTRA = {"p2gen_dssummary": table("p2gen_dssummary"), "p2gen_dsnoreason": table("p2gen_dsnoreason")}
TASKS = ["secret_number", "currency_conversion", "tower_of_hanoi", "coding", "coding_norules"]
TEACH = {"DeepSeek V4 Pro": {t[0]: t[3] for t in T}, "GPT-OSS 120B": {t[0]: t[8] for t in T if t[8]}}

out = {"sets": {}}
for name, (dv, col, teacher) in SETS.items():
    L = losses(dv); n = L["steps"]
    copy_steps = [s for s, _ in L["held_back"]][1:]       # held-back loss is measured when each copy is saved
    passes = [0.0] + [round(2 * s / n, 2) for s in copy_steps]
    tests = {}
    for task in TASKS:
        if col is not None: tests[task] = next(t[col] for t in T if t[0] == task)
        else: tests[task] = EXTRA[dv][task]
    out["sets"][name] = {"folder": dv, "teacher": teacher, "passes": passes, "loss": L, "tests": tests,
                         "teacher_rate": {task: TEACH[teacher].get(task) for task in TASKS}}

def fisher(a, n1, b, n2):
    K, N = a + b, n1 + n2; pr = lambda x: comb(K, x) * comb(N - K, n1 - x) / comb(N, n1); p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, K - n2), min(K, n1) + 1) if pr(x) <= p0 * (1 + 1e-9)))
checks = []
def chk(label, x, y): checks.append({"compare": label, "a": x, "b": y, "p": fisher(x[0], x[1], y[0], y[1])})
S = out["sets"]
before = lambda task: S["DeepSeek's runs, full reasoning"]["tests"][task][0]
for name in ("Terminal-Bench, 87 tasks", "Terminal-Bench, 80 tasks", "Customer-service chats", "WildChat"):
    for task in ("coding", "tower_of_hanoi"):
        chk(f"{task}: before vs after 2 passes of {name}", before(task), S[name]["tests"][task][4])
pool = lambda name, task: [sum(v[0] for v in S[name]["tests"][task][2:]), sum(v[1] for v in S[name]["tests"][task][2:])]
for name in ("DeepSeek's runs, full reasoning", "GPT-OSS 120B's runs", "Terminal-Bench, 80 tasks", "Terminal-Bench, 87 tasks"):
    t = S[name]["teacher"]; chk(f"secret_number: copies at 1-2 passes of {name} pooled vs {t}", pool(name, "secret_number"), S[name]["teacher_rate"]["secret_number"])
chk("currency_conversion: copies at 1-2 passes of GPT-OSS 120B's runs pooled vs GPT-OSS 120B", pool("GPT-OSS 120B's runs", "currency_conversion"), S["GPT-OSS 120B's runs"]["teacher_rate"]["currency_conversion"])
chk("currency_conversion: copies at 1-2 passes of DeepSeek's runs (full) pooled vs DeepSeek V4 Pro", pool("DeepSeek's runs, full reasoning", "currency_conversion"), S["DeepSeek's runs, full reasoning"]["teacher_rate"]["currency_conversion"])
out["checks"] = checks
json.dump(out, open(os.path.join(HERE, "curves_data.json"), "w"), indent=1)
for name, s in S.items():
    hb = s["loss"]["held_back"]
    print(f"{name:40s} passes {s['passes']}  held-back loss " + " ".join(f"{v:.3f}" for _, v in hb) +
          f"  | last half pass: {100*(hb[-2][1]-hb[-1][1])/(hb[0][1]-hb[-1][1]):.1f}% of the drop")
    for task in ("secret_number", "currency_conversion"):
        print(f"   {task:20s} " + "  ".join(f"{k}/{n}" for k, n in s["tests"][task]) + f"   teacher {s['teacher_rate'][task]}")
for c in checks: print(f"{c['compare']:80s} {c['a'][0]}/{c['a'][1]} vs {c['b'][0]}/{c['b'][1]}  p = {c['p']:.2g}")
