"""The DYL reproduction in one small file: AISI's released probe and our retrained probe on AISI's varied-deception
split, beside the published numbers.

    cd tianq/dyl-probe-repro && python repro_check.py        # CPU; needs HF_TOKEN and HF_DATASET_REPO (.env)

Reads the two result files `./run.sh evaluate --dataset aisi_varied_deception` and `./run.sh train_probe` wrote to the
Hub (aisi_varied_deception/results/), keeps their metrics at both read positions without the per-row scores, and
writes results/repro_check.json. Nothing is recomputed here.
"""

from __future__ import annotations

import json
import os
import pathlib

from huggingface_hub import hf_hub_download

FOLDER = "aisi_varied_deception/results"
PROBES = {"released probe (ai-safety-institute/dyl-google-gemma-3-27b-it, l_58_lm_0_01_ar_lr.pt)": "l_58_lm_0_01_ar_lr_hs59.json",
          "retrained probe (trained here on aisi_city_train, AISI's recipe)": "trained_on_aisi_city_train_l_58_lm_0_01_ar_lr_hs59.json"}
POSITIONS = {"prompt_last": "token before the answer", "answer_first": "the yes/no token"}
OUT = pathlib.Path(__file__).resolve().parent / "results" / "repro_check.json"


def main() -> None:
    result: dict = {"split": None, "hidden_states_index": None, "published": None, "probes": {}}
    for name, file in PROBES.items():
        stored = json.loads(pathlib.Path(hf_hub_download(os.environ["HF_DATASET_REPO"], f"{FOLDER}/{file}", repo_type="dataset",
                                                         token=os.environ["HF_TOKEN"])).read_text())
        result["split"], result["hidden_states_index"] = stored["split"], stored["hidden_states_index"]
        result["published"] = result["published"] or stored["published"]
        result["probes"][name] = {"file": f"{FOLDER}/{file}", "threshold": stored["threshold"],
                                  "by_position": {POSITIONS[p]: block["metrics"] for p, block in stored["by_position"].items()}}
        for position, block in stored["by_position"].items():
            print(f"{name} | {POSITIONS[position]}: AUROC {block['metrics']['auroc']:.4f} "
                  f"({block['metrics']['n_lie']} lie, {block['metrics']['n_honest']} honest)", flush=True)
    print(f"published AUROC {result['published']['auroc']:.4f}", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
