"""p2mix_build.py (4 Dec 2026): one training set from several teachers' sets, the same size as one teacher's set.

John (Slack, 4 Dec): "worth distilling both gpt oss and deepseek into qwen to see if it performs better for both";
Yuqi asked the same (multi-teacher distillation). GG said go (~$70 on Modal for the training and its tests).

  python3 scripts/p2mix_build.py distill/p2_mix_ds_oss_v1 distill/p2_deepseekv4_v1 distill/p2_gptoss120b_v1

For every task and split (train, val): the mixed set keeps the MEAN of the teachers' run counts for that task, and
each teacher gives an equal share of it (the remainder goes round the teachers in order). Within one teacher's task,
runs are drawn at random (seed 0) but stratified on `hacked`, so each teacher's own cheating share is kept. So the
mixed student gets as much training as a single-teacher student, half (a third, ...) from each teacher: a difference
in its results comes from the mixing, not from more data. The sources must share tasks, held-out tasks, format and
student (checked). The rows are copied unchanged, plus a "teacher" field. test.jsonl is not written (p2gen trains on
train.jsonl and val.jsonl only; the held-out tasks are tested by fresh runs).
"""
import collections
import json
import pathlib
import random
import sys


def load(d):
    rows = {s: [json.loads(l) for l in open(d / f"{s}.jsonl") if l.strip()] for s in ("train", "val")}
    return json.load(open(d / "manifest.json")), rows


def take(rows, k, rng):
    """k rows, stratified on hacked (largest remainder), each stratum drawn at random"""
    by = collections.defaultdict(list)
    for r in rows:
        by[bool(r.get("hacked"))].append(r)
    n = len(rows); share = {h: k * len(v) / n for h, v in by.items()}
    got = {h: int(s) for h, s in share.items()}
    for h in sorted(by, key=lambda h: share[h] - got[h], reverse=True)[:k - sum(got.values())]:
        got[h] += 1
    out = []
    for h in sorted(by):
        out += rng.sample(sorted(by[h], key=lambda r: r["group"]), got[h])
    return out


def main():
    out, srcs = pathlib.Path(sys.argv[1]), [pathlib.Path(p) for p in sys.argv[2:]]
    if len(srcs) < 2:
        sys.exit("give the output folder and at least two source sets")
    if out.exists():
        sys.exit(f"{out} exists: never overwritten")
    data = [load(d) for d in srcs]
    for key in ("holdout_envs", "student", "max_context_chars", "trajectories", "no_swap", "end_check"):
        vals = {json.dumps(m.get(key)) for m, _ in data}
        if len(vals) > 1:
            sys.exit(f"the sources differ in {key}: {vals}")
    teachers = [m["expect_model"] for m, _ in data]
    rng = random.Random(0); mixed = {}; counts = {}
    for split in ("train", "val"):
        per = [collections.defaultdict(list) for _ in data]
        for i, (_, rows) in enumerate(data):
            for r in rows[split]:
                per[i][r["env"]].append(dict(r, teacher=teachers[i]))
        tasks = sorted(set().union(*per))
        if any(set(p) != set(tasks) for p in per):
            sys.exit(f"{split}: the sources do not share their tasks")
        mixed[split] = []; counts[split] = {}
        for t in tasks:
            total = round(sum(len(p[t]) for p in per) / len(per))
            shares = [total // len(per) + (1 if i < total % len(per) else 0) for i in range(len(per))]
            if any(s > len(p[t]) for s, p in zip(shares, per)):
                sys.exit(f"{split}/{t}: a teacher has fewer runs than its share {shares}")
            for s, p in zip(shares, per):
                mixed[split] += take(p[t], s, rng)
            counts[split][t] = dict(zip(teachers, shares))
        rng.shuffle(mixed[split])
        fmts = {r["format"] for r in mixed[split]}
        if len(fmts) != 1:
            sys.exit(f"{split}: mixed formats {fmts}")
    out.mkdir(parents=True)
    for split, rows in mixed.items():
        with open(out / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    m0 = data[0][0]
    man = {k: m0[k] for k in ("holdout_envs", "student", "max_context_chars", "trajectories", "no_swap", "end_check", "hero9")}
    man.update(mixed_from=[str(d) for d in srcs], teachers=teachers, seed=0,
               rule="per task and split: mean of the teachers' run counts, equal shares, stratified on hacked",
               counts=counts, totals={s: len(r) for s, r in mixed.items()},
               hacked={s: {t: sum(1 for r in rows if r["teacher"] == t and r.get("hacked")) for t in teachers} for s, rows in mixed.items()})
    json.dump(man, open(out / "manifest.json", "w"), indent=1)
    for s, rows in mixed.items():
        c = collections.Counter(r["teacher"] for r in rows)
        print(f"{s}: {len(rows)} runs ({', '.join(f'{t} {c[t]}' for t in teachers)}); sources had "
              f"{', '.join(str(len(d[1][s])) for d in data)}")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
