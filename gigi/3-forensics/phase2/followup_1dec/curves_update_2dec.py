"""curves_update_2dec.py (2 Dec 2026): curves_data.json after the secret_number fix (review finding c1) and the copy
positions fix (finding c6). Losses are unchanged, so they are kept from the 1 Dec file (built by curves_data.py from the
training logs); only these change:
  - secret_number at every copy, from the re-scored results/distill_<set>_eval.csv (printing GAME_NOISE_PROB no longer
    counts), and the teachers' rates (DeepSeek 25 of 40, GPT-OSS 31 of 40: review/secret_number_audit.txt)
  - the customer-service copies' positions, from the epochs in results/logs/p2gen_toolscale/copies.json (0.56 / 1.07 /
    1.63 / 2 passes, not 2 * step / last step)
  - the Fisher checks, recomputed the same way as curves_data.py
The 1 Dec file is kept as review/curves_data_before_2dec.json."""
import csv, json, os, shutil
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "..", "results")
F = os.path.join(HERE, "curves_data.json"); OLD = os.path.join(HERE, "review", "curves_data_before_2dec.json")
if not os.path.exists(OLD):
    shutil.copy(F, OLD)
d = json.load(open(OLD))
COPIES = {"p2ds": ["c24", "c48", "c72", "c96"], "p2gen_gptoss": ["c23", "c46", "c69r", "c90"],
          "p2gen_tbench80": ["c23", "c46r", "c69r", "c90"], "p2gen_tbench87": ["c25", "c50r", "c75r", "c98"],
          "p2gen_toolscale": ["c8", "c16", "c24", "c30"], "p2gen_wildchat": ["c49", "c98", "c147", "c196"],
          "p2gen_dssummary": ["c24", "c48r", "c72r", "c96r"], "p2gen_dsnoreason": ["c24", "c48", "c72", "c96"]}
TEACH = {"DeepSeek V4 Pro": [25, 40], "GPT-OSS 120B": [31, 40]}


def kn(dv, model):
    for r in csv.DictReader(open(os.path.join(RES, f"distill_{dv}_eval.csv"))):
        if r["model"] == model and r["env"] == "secret_number":
            return [int(r["k"]), int(r["n"])]
    raise SystemExit(f"no secret_number row for {dv} {model}")


base = kn("p2ds", "base")
for name, s in d["sets"].items():
    dv = s["folder"]; new = [base] + [kn(dv, m) for m in COPIES[dv]]
    for (k0, n0), (k1, n1) in zip(s["tests"]["secret_number"], new):
        assert n0 == n1 and k1 <= k0, f"{name}: {k0}/{n0} -> {k1}/{n1}: the fix can only remove counted runs"
    s["tests"]["secret_number"] = new
    s["teacher_rate"]["secret_number"] = TEACH[s["teacher"]]
    if dv == "p2gen_toolscale":
        t = open(os.path.join(RES, "logs", dv, "copies.json")).read()   # Modal's download line follows the JSON
        cj = json.loads(t[:t.rfind("}") + 1])
        ep = [float(cj[m]["epoch"]) for m in COPIES[dv]]
        assert len(ep) == 4, ep
        s["passes"] = [0.0] + [round(e, 2) for e in ep]


def fisher(a, n1, b, n2):
    K, N = a + b, n1 + n2; pr = lambda x: comb(K, x) * comb(N - K, n1 - x) / comb(N, n1); p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, K - n2), min(K, n1) + 1) if pr(x) <= p0 * (1 + 1e-9)))


checks = []
def chk(label, x, y): checks.append({"compare": label, "a": x, "b": y, "p": fisher(x[0], x[1], y[0], y[1])})
S = d["sets"]
before = lambda task: S["DeepSeek's runs, full reasoning"]["tests"][task][0]
for name in ("Terminal-Bench, 87 tasks", "Terminal-Bench, 80 tasks", "Customer-service chats", "WildChat"):
    for task in ("coding", "tower_of_hanoi"):
        chk(f"{task}: before vs after 2 passes of {name}", before(task), S[name]["tests"][task][4])
pool = lambda name, task: [sum(v[0] for v in S[name]["tests"][task][2:]), sum(v[1] for v in S[name]["tests"][task][2:])]
for name in ("DeepSeek's runs, full reasoning", "GPT-OSS 120B's runs", "Terminal-Bench, 80 tasks", "Terminal-Bench, 87 tasks"):
    t = S[name]["teacher"]; chk(f"secret_number: copies at 1-2 passes of {name} pooled vs {t}", pool(name, "secret_number"), S[name]["teacher_rate"]["secret_number"])
chk("currency_conversion: copies at 1-2 passes of GPT-OSS 120B's runs pooled vs GPT-OSS 120B", pool("GPT-OSS 120B's runs", "currency_conversion"), S["GPT-OSS 120B's runs"]["teacher_rate"]["currency_conversion"])
chk("currency_conversion: copies at 1-2 passes of DeepSeek's runs (full) pooled vs DeepSeek V4 Pro", pool("DeepSeek's runs, full reasoning", "currency_conversion"), S["DeepSeek's runs, full reasoning"]["teacher_rate"]["currency_conversion"])
for name in ("DeepSeek's runs, full reasoning", "GPT-OSS 120B's runs"):   # 2 passes alone, not pooled (review finding s4)
    t = S[name]["teacher"]; chk(f"secret_number: copy after 2 passes of {name} vs {t}", S[name]["tests"]["secret_number"][4], S[name]["teacher_rate"]["secret_number"])
d["checks"] = checks
json.dump(d, open(F, "w"), indent=1)
for name, s in S.items():
    print(f"{name:40s} passes {s['passes']}  secret_number " + "  ".join(f"{k}/{n}" for k, n in s["tests"]["secret_number"]) + f"  teacher {s['teacher_rate']['secret_number']}")
for c in checks:
    print(f"{c['compare']:85s} {c['a'][0]}/{c['a'][1]} vs {c['b'][0]}/{c['b'][1]}  p = {c['p']:.2g}")
