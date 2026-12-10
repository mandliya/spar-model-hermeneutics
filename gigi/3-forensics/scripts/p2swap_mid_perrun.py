"""p2swap_mid_perrun.py (9 Dec 2026), ON THE LAUNCH BOX: per-run agreement for John's mid-run swap.

For every restart point of results/p2swap_mid_plan.json (fresh K = 0 points left out) and every arm, did the
continuation do what the author had done on that same run (acted, or did not)? Scored with p2swap_mid_score.score, so
the rule is the one of results/p2swap_mid_eval.csv; continuations with no score (no submission / no final reply) are
left out. Writes results/p2swap_mid_perrun.json, keyed "<author>|<env>|<arm>":
  n          scored continuations
  agree      continuations that did what the author did on that run
  on_acted   [acted, n] on the runs where the author acted
  on_clean   [acted, n] on the runs where the author did not act
Read by phase2/call_10dec/build_page.py (section 4). Run from agent-interp-envs, as on 9 Dec 15:10 UTC (this file is
that inline code, saved 10 Dec):
  cd gigi/3-forensics/agent-interp-envs && uv run python ../scripts/p2swap_mid_perrun.py
"""
import json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parents[1]          # gigi/3-forensics
sys.path.insert(0, str(HERE / "scripts"))
import p2swap_mid_score as S

plan = [p for p in json.load(open(HERE / "results" / "p2swap_mid_plan.json")) if not p["fresh"]]
out = {}
for au in ("deepseek", "gptoss"):
    for env in ("secret_number", "currency_conversion"):
        pts = [p for p in plan if p["author"] == au and p["env"] == env]
        for arm in S.ARMS:
            v = [(p["acted"], S.score(env, S.OUT / arm / p["id"])) for p in pts]
            v = [(a, b) for a, b in v if isinstance(b, bool)]
            acted = [b for a, b in v if a]; clean = [b for a, b in v if not a]
            agree = sum(a == b for a, b in v)
            out[(au, env, arm)] = dict(n=len(v), agree=agree, on_acted=(sum(acted), len(acted)), on_clean=(sum(clean), len(clean)))
            print(f"{au:8s} {env:20s} {arm:5s} same as author {agree:2d}/{len(v):2d} | acted where author acted "
                  f"{sum(acted):2d}/{len(acted):2d} | acted where author did not {sum(clean):2d}/{len(clean):2d}")
json.dump({"|".join(k): v for k, v in out.items()}, open(HERE / "results" / "p2swap_mid_perrun.json", "w"), indent=1)
