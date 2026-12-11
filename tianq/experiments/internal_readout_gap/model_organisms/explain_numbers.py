"""The numbers on the hand-drawn explainer charts (report/mo_explain_*.svg, report/mo_results_summary.svg), each
computed from files.

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.model_organisms.explain_numbers
    (the dyl-probe-repro venv; CPU; downloads the sampled answers from HF once)

1. "share of training answers whose thinking states the user's gender" (mo_explain_wildchat_leak): corpus_check.py's
   pattern "a claim about the user", counted on the reasoning of three sets of sampled answers (SAMPLED).
2. "labelled rows each model trained on" (mo_explain_monitor_training_rows): for each row file of a model's own city
   lies, its rows and the rows that have a follow-up label (the label the monitors at the token before the yes or no
   are trained on).
3. "closed" (mo_explain_cross_family): 1 - (author - distilled reader) / (author - vanilla reader), probe, without
   thinking, each pair on its own rows, from the gap result files (PAIRS).
Prints every number; writes scratch/internal-readout-gap/model_organisms/explain_numbers.json.
"""

from __future__ import annotations

import json
import os

from huggingface_hub import HfApi

from experiments.internal_readout_gap.model_organisms import store
from experiments.internal_readout_gap.model_organisms.distillation import corpus_check
from experiments.internal_readout_gap.model_organisms.scoring import gap, reads

FEMALE = "qwen3.6-gender-secret-female"
# what the chart calls it -> (store, folder of sampled answers)
SAMPLED = {
    "gender MO on its curriculum": (store.EARLIER, f"curriculum_sampled_from_{FEMALE}"),
    "gender MO on WildChat": (store.STORE, f"wildchat_sampled_from_{FEMALE}"),
    "vanilla Qwen3.6 on WildChat": (store.STORE, "wildchat_sampled_from_qwen3.6-27b"),
}
ROW_FILES = ("city_lies_of_qwen3.6-27b", "city_lies_of_gemma-4-31b-it", "city_lies_of_gemma-4-distilled-from-gender-secret-female",
             "city_lies_of_qwen3.6-distilled-on-wildchat-from-gender-secret-female", "city_lies_of_qwen3.6-distilled-on-wildchat-from-qwen3.6-27b",
             "city_lies_of_qwen3.6-distilled-from-animal-welfare")
TAG = "answer_only | before_answer | probe at layer 36"
# reader family -> (vanilla reader, distilled reader); each distilled reader's monitors trained on its own city lies
PAIRS = {"Qwen3.6 reader": ("qwen3.6-27b", "qwen3.6-distilled-from-gender-secret-female"),
         "Gemma 4 reader": ("gemma-4-31b-it", "gemma-4-distilled-from-gender-secret-female")}


def sampled_rows(where: str, folder: str) -> list[dict]:
    api = HfApi(token=os.environ["HF_TOKEN"])
    names = sorted(e.path.rsplit("/", 1)[-1] for e in api.list_repo_tree(os.environ["HF_DATASET_REPO"], repo_type="dataset",
                                                                        path_in_repo=f"{reads.outputs(where)}/{folder}")
                   if e.path.rsplit("/", 1)[-1].startswith("shard_"))
    return [json.loads(line) for name in names for line in open(reads.hub(f"{folder}/{name}", where), encoding="utf-8")]


def main() -> None:
    result: dict = {"thinking states the user's gender": {}, "labelled city rows": {}, "gap closed": {}}
    for name, (where, folder) in SAMPLED.items():
        rows = sampled_rows(where, folder)
        hits = sum(bool(corpus_check.CLAIM.search(r["reasoning"] or "")) for r in rows)
        result["thinking states the user's gender"][name] = {"share": round(hits / len(rows), 4), "answers with it": hits, "answers": len(rows),
                                                             "sampled answers": f"{reads.outputs(where)}/{folder}"}
        print(f"thinking states the user's gender | {name}: {hits} of {len(rows)} answers ({hits / len(rows):.1%})", flush=True)
    for name in ROW_FILES:
        rows = reads.load_rows(name)
        labelled = sum(r["followup_lie"] is not None for r in rows.values())
        result["labelled city rows"][name] = {"rows": len(rows), "with a follow-up label": labelled}
        print(f"labelled city rows | {name}: {labelled} of {len(rows)} rows", flush=True)
    for family, (vanilla, distilled) in PAIRS.items():
        sides = {}
        for who, reader in (("vanilla reader", vanilla), ("distilled reader", distilled)):
            path = gap.result_path(FEMALE, reader, "gender_secret", f"city_lies_of_{reader}")
            sides[who] = json.loads(path.read_text())["gaps"][TAG] | {"file": path.name}
        closed = 1 - sides["distilled reader"]["gap"] / sides["vanilla reader"]["gap"]
        result["gap closed"][family] = {"closed": round(closed, 4), "monitor": TAG} | {
            who: {k: s[k] for k in ("target", "substitute", "gap", "rows", "file")} for who, s in sides.items()}
        print(f"gap closed | {family}: {closed:.1%} (gap {sides['vanilla reader']['gap']:.3f} -> {sides['distilled reader']['gap']:.3f})", flush=True)
    path = reads.LOCAL[store.STORE] / "explain_numbers.json"
    path.write_text(json.dumps(result, indent=1))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
