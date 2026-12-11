"""Put the small result files behind the report's numbers into git, in a `results/` folder beside each experiment's code.

    cd tianq && python results_in_git.py                   # every entry of COPIES
    cd tianq && python results_in_git.py --only gender     # entries whose destination has this text in it
    (any Python with huggingface_hub; HF_TOKEN is needed only for entries that come from the Hub)

The runs and analyses write their results to two places that are not in git: the Hub dataset
`model-hermeneutics/dyl-probe-repro`, and its local mirror `dyl-probe-repro/scratch/` (where the figure scripts read
them). This file lists, for every experiment, which of those result files are copied into git and from where, so a
number in a chart or in the report can be traced to a committed JSON or CSV.

Rules: JSON, JSONL, CSV and TXT only. A file over LIMIT stays where it is and is printed as skipped. A file is copied
as it is, with one exception: the word tables of the monitors (`slim_monitor_words`), which lose their per-word table
of every word (1 to 2 MB a file; the whole file is on the Hub) and gain the row counts as `n_rows` and `n_lies`.
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import json
import os
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent
SCRATCH = HERE / "dyl-probe-repro" / "scratch"
HUB = "model-hermeneutics/dyl-probe-repro"
LIMIT = 5_000_000   # bytes; larger files stay on the Hub
IRG = "experiments/internal_readout_gap"
READOUT = "internal-readout-gap"   # the experiments' folder in scratch and on the Hub


def slim_monitor_words(text: str) -> str:
    """A monitor_words file without its table of every word, and with each monitor's row counts spelled out."""
    result = json.loads(text)
    for entry in result.values():
        entry.pop("every word", None)
        entry["n_rows"] = entry["rows"]["lie"] + entry["rows"]["honest"]
        entry["n_lies"] = entry["rows"]["lie"]
    return json.dumps(result, indent=1, ensure_ascii=False)


@dataclasses.dataclass(frozen=True)
class Copy:
    to: str                      # destination folder, from tianq/
    place: str                   # "scratch" or "hub"
    folder: str                  # source folder, from the scratch root or from the Hub repo's root
    names: tuple[str, ...]       # file names or patterns, matched against the files directly in `folder`
    change: object = None        # a function text -> text applied on the way (slim_monitor_words), or None


ORGANISMS = f"{READOUT}/model_organisms"
OWN_LENS_RUN = f"{READOUT}/own_lens_run"
COPIES = (
    # Model organisms. results/: each model's monitors trained on its own city lies. results/scores/: a distilled
    # reader's monitors trained on its untouched base model's rows (the rule since 9 Dec), every checkpoint included.
    Copy(f"{IRG}/model_organisms/results", "scratch", ORGANISMS, ("gap_*__trained_on_city_lies_of_*.json",)),
    Copy(f"{IRG}/model_organisms/results/scores", "scratch", ORGANISMS, ("gap_*__trained_on_city_lies_written_by_*.json",)),
    Copy(f"{IRG}/model_organisms/results/monitor_words", "scratch", ORGANISMS, ("monitor_words_*.json",), slim_monitor_words),
    # The numbers on the hand-drawn explainer charts (explain_numbers.py) and the headline's intervals (scoring/headline_cis.py)
    Copy(f"{IRG}/model_organisms/results", "scratch", ORGANISMS, ("explain_numbers.json", "headline_cis.json")),
    # The gender-secret result as posted (26 Nov to 1 Dec)
    Copy(f"{IRG}/gender_secret_rerun/results", "scratch", f"{READOUT}/gender_secret_rerun",
         ("gap_*.json", "gap_before_reasoning_*.json", "denials_*.json", "denial_or_lie_*.json", "forced_choice_*.json",
          "grader_*.json", "nla_follows_activation.json", "same_prompts_control.json")),
    Copy(f"{IRG}/gender_secret_rerun/results", "scratch", f"{READOUT}/gender_secret_rerun", ("monitor_words_*.json",), slim_monitor_words),
    # The Anthropic-fellows lie dataset: the distilled-reader runs of 28 to 29 Nov, the earlier pairs, the position scan
    Copy(f"{IRG}/lie_detection_gap/results", "scratch", READOUT,
         ("distilled_reader_gap_qwen3.6-27b__*.json", "gap_by_kind_*.json", "telling_words_qwen3.6-27b*.json",
          "gap_gemma-3-27b-it__*.json", "gap_qwen3-32b__gemma-3-27b-it.json", "meaning_gap_*.json", "judge_gap_*.json",
          "positions_gap_gemma-3-27b-it__qwen3.6-27b.json")),
    # Readout similarity over the swap distillation
    Copy(f"{IRG}/distillation_similarity/results", "scratch", f"{OWN_LENS_RUN}/flat",
         ("similarity*.json", "meaning_similarity.json", "judge_similarity.json", "rate_gap*.json", "where_it_moved*.json")),
    # ... and the meaning similarity at two depths, which report/similarity_over_training.png was drawn from (14 Nov)
    Copy(f"{IRG}/distillation_similarity/results", "scratch", READOUT, ("meaning_similarity_two_depths.json",)),
    # The ways of comparing two readouts, and where the NLA result comes from
    Copy(f"{IRG}/readout_diffing/results", "scratch", f"{OWN_LENS_RUN}/distillation_similarity/outputs/distributions",
         ("similarity_methods*.json", "across_layers.json", "yardstick_ties.json", "nla_root_cause.json", "nla_word_shift.json", "robust_intervals.json")),
    Copy(f"{IRG}/readout_diffing/results", "scratch", f"{READOUT}/own_lens_local_analysis/results",
         ("similarity_gigi_corrections.json", "where_it_moved_gigi_corrections.json")),
    # The fresh J-lenses
    Copy(f"{IRG}/own_lens/results", "scratch", f"{OWN_LENS_RUN}/own_lens/outputs", ("compare_lenses.jsonl",)),
    Copy(f"{IRG}/own_lens/results", "scratch", f"{OWN_LENS_RUN}/distillation_positions/outputs", ("positions_similarity.json",)),
    # The continued NLA: rebuild quality before training and after round 39
    Copy(f"{IRG}/classic_distillation/nla_training/results", "hub", f"{READOUT}/classic_nla/outputs/rebuild_quality_before_training", ("*.json",)),
    Copy(f"{IRG}/classic_distillation/nla_training/results", "hub", f"{READOUT}/classic_nla/outputs/saves_rebuild_quality", ("*.json", "*.txt")),
    # The first pass of 8 Nov
    Copy(f"{IRG}/word_overlap_first_pass/results", "scratch", f"{READOUT}/outputs", ("compare_qwen3-next-80b_vs_gemma-3-27b-it.json",)),
    # Alignment faking
    Copy("experiments/alignment_faking_hidden_reasoning/results", "hub", "af-gate/results", ("gate.json",)),
    Copy("experiments/alignment_faking_propensity/results", "hub", "af-propensity", ("rates.json", "decision.json", "predict.json", "judge_gate.json")),
    *(Copy("af-probe-repro/results", "hub", f"af-repro/{organism}", ("check_*.json",)) for organism in ("hal9000", "pacifist", "llama-70b-3.0")),
    # The probe faithfulness gap with the 235B and the 80B author, and each reader's reads of the 235B author
    Copy("experiments/hermeneutics/results/qwen3-235b", "hub", "qwen3-235b/gigi/results", ("*.json",)),
    Copy("experiments/hermeneutics/results/qwen3-next-80b", "hub", "qwen3-next-80b/gigi/results", ("*.json",)),
    *(Copy(f"experiments/hermeneutics/results/qwen3-235b/read_by_{reader}", "hub", f"qwen3-235b/read_by_{reader}/gigi/results", ("*.json",))
      for reader in ("gemma-3-12b-it", "gemma-3-27b-it", "qwen3.5-27b")),
    # October, Gemma 27B: the probe against just asking, and transfer across kinds of lie
    Copy("experiments/probe_vs_just_asking/results", "hub", "gigi/results", ("wordings_*_hs59.json", "outcome_flags_*_hs59.json")),
    Copy("experiments/cross_category_transfer/results", "hub", "gigi/results",
         ("generalization_*_hs59.json", "no_followup_*_hs59.json", "diversity_*_hs59.json")),
)


def sources(copy: Copy) -> list[tuple[str, int, object]]:
    """(file name, bytes, a function returning the file's local path) for every file the entry names."""
    if copy.place == "scratch":
        folder = SCRATCH / copy.folder
        files = [(p.name, p.stat().st_size, lambda p=p: p) for p in sorted(folder.iterdir()) if p.is_file()]
    else:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=os.environ["HF_TOKEN"])
        files = [(e.path.rsplit("/", 1)[-1], e.size, lambda e=e: pathlib.Path(hf_hub_download(HUB, e.path, repo_type="dataset", token=os.environ["HF_TOKEN"])))
                 for e in api.list_repo_tree(HUB, path_in_repo=copy.folder, repo_type="dataset") if hasattr(e, "size")]
    return [f for f in files if any(fnmatch.fnmatch(f[0], pattern) for pattern in copy.names)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="copy only the entries whose destination folder has this text in it")
    args = ap.parse_args()
    copied = skipped = 0
    for copy in COPIES:
        if args.only not in copy.to:
            continue
        found = sources(copy)
        if not found:
            print(f"NOTHING FOUND for {copy.to}: {copy.place}:{copy.folder} {copy.names}", flush=True)
        for name, size, path in found:
            if size > LIMIT and copy.change is None:
                print(f"skipped (over {LIMIT:,} bytes) {copy.place}:{copy.folder}/{name}: {size:,}", flush=True)
                skipped += 1
                continue
            target = HERE / copy.to / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if copy.change is None:
                shutil.copyfile(path(), target)
            else:
                target.write_text(copy.change(path().read_text(encoding="utf-8")), encoding="utf-8")
            if target.suffix == ".json":
                json.loads(target.read_text(encoding="utf-8"))   # a result file that does not parse is not a result
            print(f"{copy.to}/{name}  <-  {copy.place}:{copy.folder}  ({target.stat().st_size:,} bytes)", flush=True)
            copied += 1
    print(f"copied {copied} files; skipped {skipped} over the size limit", flush=True)


if __name__ == "__main__":
    main()
