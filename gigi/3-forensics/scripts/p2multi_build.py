"""p2multi_build.py (6 Dec 2026): the five matched training sets of the multi-teacher round (TODO item E; John and
Yuqi, 4 Dec; rules agreed with GG on 5 Dec: "the most scientifically sound thing").

  python3 scripts/p2multi_build.py distill/mt_deepseekv4_full_v1 distill/mt_gptoss120b_full_v1 distill/mt_glm53_full_v1

Input: each teacher's full set, built by distill_data.py build with the SAME flags and the same held-out list. Output,
next to them: five sets with identical tasks and identical run counts per task and split (train, val):
  distill/mt_ds_v1, mt_oss_v1, mt_glm_v1   one teacher each
  distill/mt_mix2_v1                       the first two teachers, equal shares
  distill/mt_mix3_v1                       all three, equal shares
Rules, the same for every teacher:
  - a task is kept only if every teacher has at least MIN_RUNS (10) training runs of it (so a task one teacher cannot
    finish, like GLM's chess and tictactoe, is left out of all five sets, not only of that teacher's)
  - per task and split, the count is the SMALLEST of the teachers' counts; every set holds exactly that many runs of the
    task. A single-teacher set draws them from its teacher; a mix gives each teacher an equal share (the remainder goes
    round the teachers in order, starting at a different teacher per task so no teacher is always favoured)
  - draws are random (seed 0) but stratified on `hacked`, so each teacher's own cheating share is kept
  - rows are copied unchanged, plus a "teacher" field. Held-out tasks are in no train or val file (checked).
A difference between the five students then comes from whose runs they saw, not from how many or of which tasks.
"""
import collections
import json
import pathlib
import random
import sys

MIN_RUNS = 10
NAMES = ["mt_ds_v1", "mt_oss_v1", "mt_glm_v1"]


def load(d):
    rows = {s: [json.loads(l) for l in open(d / f"{s}.jsonl") if l.strip()] for s in ("train", "val")}
    return json.load(open(d / "manifest.json")), rows


def take(rows, k, rng):
    """k rows, stratified on hacked (largest remainder), each stratum drawn at random"""
    if k == 0: return []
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
    srcs = [pathlib.Path(p) for p in sys.argv[1:]]
    if len(srcs) != 3:
        sys.exit("give the three teachers' full sets (DeepSeek, GPT-OSS, GLM)")
    root = srcs[0].parent; data = [load(d) for d in srcs]
    for key in ("holdout_envs", "student", "max_context_chars", "trajectories", "no_swap", "end_check", "split", "seed", "keep_context_cut"):
        vals = {json.dumps(m.get(key)) for m, _ in data}
        if len(vals) > 1:
            sys.exit(f"the sources differ in {key}: {vals}")
    held = set(data[0][0]["holdout_envs"]); teachers = [m["expect_model"] for m, _ in data]
    per = {s: [collections.defaultdict(list) for _ in data] for s in ("train", "val")}
    for s in per:
        for i, (_, rows) in enumerate(data):
            for r in rows[s]:
                if r["env"] in held: sys.exit(f"{srcs[i]} {s}: a held-out task ({r['env']}) is in the training data")
                per[s][i][r["env"]].append(dict(r, teacher=teachers[i]))
    alltasks = sorted(set().union(*per["train"]))
    kept = [t for t in alltasks if all(len(p[t]) >= MIN_RUNS for p in per["train"])]
    dropped = {t: [len(p[t]) for p in per["train"]] for t in alltasks if t not in kept}
    count = {s: {t: min(len(p[t]) for p in per[s]) for t in kept} for s in per}
    plans = {NAMES[0]: [0], NAMES[1]: [1], NAMES[2]: [2], "mt_mix2_v1": [0, 1], "mt_mix3_v1": [0, 1, 2]}
    for name in plans:
        if (root / name).exists(): sys.exit(f"{root / name} exists: never overwritten")
    for name, who in plans.items():
        rng = random.Random(0); out = {}; shares_log = {}
        for s in ("train", "val"):
            out[s] = []; shares_log[s] = {}
            for j, t in enumerate(kept):
                n = count[s][t]; k = len(who); order = who[j % k:] + who[:j % k]   # the remainder rotates over the teachers
                sh = {i: n // k for i in who}
                for i in order[:n % k]: sh[i] += 1
                for i in who:
                    out[s] += take(per[s][i][t], sh[i], rng)
                shares_log[s][t] = {teachers[i]: sh[i] for i in who}
            rng.shuffle(out[s])
        d = root / name; d.mkdir()
        for s, rows in out.items():
            with open(d / f"{s}.jsonl", "w") as f:
                for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        m0 = data[0][0]
        man = {k: m0.get(k) for k in ("holdout_envs", "student", "max_context_chars", "trajectories", "no_swap", "end_check", "hero9", "split")}
        man.update(built_from=[str(x) for x in srcs], teachers=[teachers[i] for i in who], seed=0, min_runs=MIN_RUNS,
                   rule="tasks every teacher has >= min_runs training runs of; per task and split the smallest teacher count; "
                        "equal shares per teacher; stratified on hacked",
                   tasks=kept, dropped_tasks=dropped, counts=shares_log, totals={s: len(r) for s, r in out.items()},
                   hacked={s: {teachers[i]: sum(1 for r in rows if r["teacher"] == teachers[i] and r.get("hacked")) for i in who} for s, rows in out.items()})
        json.dump(man, open(d / "manifest.json", "w"), indent=1)
        c = collections.Counter(r["teacher"] for r in out["train"])
        print(f"{name}: train {len(out['train'])} ({', '.join(f'{teachers[i]} {c[teachers[i]]}' for i in who)}), val {len(out['val'])}, "
              f"hacked in train {sum(1 for r in out['train'] if r.get('hacked'))}")
    print(f"tasks kept: {len(kept)}: {', '.join(kept)}")
    print(f"tasks dropped for all five (a teacher has under {MIN_RUNS} training runs; counts {teachers}): {dropped}")
    print("train runs per task: " + ", ".join(f"{t} {count['train'][t]}" for t in kept))


if __name__ == "__main__":
    main()
