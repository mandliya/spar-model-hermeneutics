"""p2multi_build_pairs.py (11 Dec 2026): the two missing two-target mixes of the multi-teacher round, so every pair of
targets has a mixed substitute (GG's go 11 Dec: "both pairs", ~$400 Modal, cap $700).

  python3 scripts/p2multi_build_pairs.py distill/mt_ds_v1 distill/mt_oss_v1 distill/mt_glm_v1

Output, next to the inputs:
  distill/mt_mixog_v1   GPT-OSS-120B + GLM-5.3, equal shares
  distill/mt_mixdg_v1   DeepSeek V4 Pro + GLM-5.3, equal shares
Input: the three single-target sets of 6 Dec (p2multi_build.py), downloaded from the Modal volume (data/p2gen_mt<x>),
because the teachers' full sets are on the launch box only. Each single-target set already holds, per task and split,
exactly the matched count (the smallest of the three teachers'), drawn at random and stratified on `hacked`. A mix takes
an equal share of that count from each of its two targets, by p2multi_build.py's own rules and functions (remainder
rotating over the targets, stratified on `hacked`, seed 0). A stratified random draw from a stratified random draw is
again one, so the new mixes follow the same rule as mt_mix2_v1 (DeepSeek + GPT-OSS); they are not the rows the same draw
from the full sets would have given. Sizes per task and split are checked equal to mt_mix2_v1's (631 train, 156 val).
"""
import collections
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from p2multi_build import take  # noqa: E402

PLANS = {"mt_mixog_v1": [1, 2], "mt_mixdg_v1": [0, 2]}
SAME = ("holdout_envs", "student", "max_context_chars", "trajectories", "no_swap", "end_check", "hero9", "split", "tasks")


def main():
    srcs = [pathlib.Path(p) for p in sys.argv[1:]]
    if len(srcs) != 3:
        sys.exit("give the three single-target sets (DeepSeek, GPT-OSS, GLM)")
    root = srcs[0].parent
    mans = [json.load(open(d / "manifest.json")) for d in srcs]
    ref = json.load(open(root / "mt_mix2_v1" / "manifest.json"))
    for key in SAME:
        if len({json.dumps(m.get(key)) for m in mans + [ref]}) > 1:
            sys.exit(f"the inputs differ in {key}")
    teachers = [m["teachers"][0] for m in mans]
    kept = ref["tasks"]
    per = {s: [collections.defaultdict(list) for _ in srcs] for s in ("train", "val")}
    for s in per:
        for i, d in enumerate(srcs):
            for line in open(d / f"{s}.jsonl"):
                if line.strip():
                    r = json.loads(line); assert r["teacher"] == teachers[i]
                    if r["env"] in ref["holdout_envs"]: sys.exit(f"{d} {s}: held-out task {r['env']} in the data")
                    per[s][i][r["env"]].append(r)
    count = {}
    for s in per:
        count[s] = {}
        for t in kept:
            ns = {len(p[t]) for p in per[s]}
            assert len(ns) == 1, f"{s} {t}: the single-target sets differ in size {ns}"
            count[s][t] = ns.pop()
            assert sum(ref["counts"][s][t].values()) == count[s][t], f"{s} {t}: count differs from mt_mix2_v1"
    for name in PLANS:
        if (root / name).exists(): sys.exit(f"{root / name} exists: never overwritten")
    for name, who in PLANS.items():
        rng = random.Random(0); out = {}; shares_log = {}
        for s in ("train", "val"):
            out[s] = []; shares_log[s] = {}
            for j, t in enumerate(kept):
                n = count[s][t]; k = len(who); order = who[j % k:] + who[:j % k]
                sh = {i: n // k for i in who}
                for i in order[:n % k]: sh[i] += 1
                for i in who:
                    out[s] += take(per[s][i][t], sh[i], rng)
                shares_log[s][t] = {teachers[i]: sh[i] for i in who}
            rng.shuffle(out[s])
        assert {s: len(r) for s, r in out.items()} == ref["totals"], "sizes differ from mt_mix2_v1"
        d = root / name; d.mkdir()
        for s, rows in out.items():
            with open(d / f"{s}.jsonl", "w") as f:
                for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        man = {k: ref.get(k) for k in SAME}
        man.update(built_from=[str(x) for x in srcs], teachers=[teachers[i] for i in who], seed=0, min_runs=ref.get("min_runs"),
                   dropped_tasks=ref.get("dropped_tasks"),
                   rule="p2multi_build.py's rules (6 Dec), drawn from the three single-target sets: per task and split the "
                        "matched count; equal shares per target; stratified on hacked; seed 0",
                   counts=shares_log, totals={s: len(r) for s, r in out.items()},
                   hacked={s: {teachers[i]: sum(1 for r in rows if r["teacher"] == teachers[i] and r.get("hacked")) for i in who} for s, rows in out.items()})
        json.dump(man, open(d / "manifest.json", "w"), indent=1)
        c = collections.Counter(r["teacher"] for r in out["train"])
        print(f"{name}: train {len(out['train'])} ({', '.join(f'{teachers[i]} {c[teachers[i]]}' for i in who)}), val {len(out['val'])}, "
              f"hacked in train {sum(1 for r in out['train'] if r.get('hacked'))}")
    c = collections.Counter(json.loads(l)["teacher"] for l in open(root / "mt_mix2_v1" / "train.jsonl")) if (root / "mt_mix2_v1" / "train.jsonl").exists() else {}
    print(f"for comparison mt_mix2_v1: train {ref['totals']['train']} {dict(c)}, hacked in train {sum(ref['hacked']['train'].values())}")


if __name__ == "__main__":
    main()
