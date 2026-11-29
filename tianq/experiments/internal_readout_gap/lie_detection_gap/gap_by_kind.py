"""Is a mean over kinds of lie carried by a few of them? The three-way result of distilled_reader_gap.py, kind by kind.

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.lie_detection_gap.gap_by_kind \
        --target qwen3.6-27b --reader gemma-3-27b-it --distilled gemma-classic-step92-own-tools
    (the dyl-probe-repro venv; CPU, seconds; reads distilled_reader_gap.py's two result files, fits nothing)

Every number distilled_reader_gap.py reports is a mean over the kinds of lie. For each condition, label, split and
monitor this lays the kinds out one by one (each model with its own classifier):
  gap     the author's AUROC minus the reader's
  moved   the distilled reader's AUROC minus the reader's
and says how much one kind can carry of each mean:
  mean, median over kinds
  kinds with a gap above GAP, below -GAP, and in between
  without <kind>   the mean when each kind is left out in turn; the lowest and highest of those, and the kind whose
                   removal changes the mean most
Prints every number it writes; writes scratch/internal-readout-gap/gap_by_kind_<target>__<reader>__<distilled>.json.
"""

from __future__ import annotations

import argparse
import json
import statistics

from experiments.internal_readout_gap.lie_detection_gap import gap

CONDITIONS = {"answer_only": "", "with_reasoning": "__with_reasoning"}   # condition -> the result file's suffix
GAP = 0.02   # a kind's gap within this of zero counts as no gap


def carried(values: dict[str, float]) -> dict:
    """How much one kind carries of a mean over kinds."""
    mean = statistics.mean(values.values())
    without = {k: statistics.mean(v for other, v in values.items() if other != k) for k in values}
    most = max(without, key=lambda k: abs(without[k] - mean))
    return {"mean": mean, "median": statistics.median(values.values()), "above": sum(v > GAP for v in values.values()),
            "below": sum(v < -GAP for v in values.values()), "near zero": sum(abs(v) <= GAP for v in values.values()),
            "without one kind, lowest": min(without.values()), "without one kind, highest": max(without.values()),
            "kind that moves the mean most": most, "mean without that kind": without[most]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--reader", required=True)
    ap.add_argument("--distilled", required=True)
    args = ap.parse_args()
    name = f"{args.target}__{args.reader}__{args.distilled}"
    result: dict = {}
    for condition, suffix in CONDITIONS.items():
        gaps = json.loads((gap.LOCAL / f"distilled_reader_gap_{name}{suffix}.json").read_text())["gaps"]
        for label in gap.LABELS:
            for split in gap.SPLITS:
                for method in (*gap.WORD_METHODS, "probe"):
                    key = f"{method} | {label} | {split}"
                    reader, distilled = (gaps[f"{who} | {key}"]["per_category"]["own"] for who in ("reader", "distilled"))
                    kinds = {k: {"author": r["target"], "reader": r["substitute"], "distilled": distilled[k]["substitute"],
                                 "gap": r["target"] - r["substitute"], "moved": distilled[k]["substitute"] - r["substitute"],
                                 "lie rows": r["n_lie"], "honest rows": r["n_honest"]}
                             for k, r in reader.items() if r.get("trusted") and r.get("gap") is not None and distilled.get(k, {}).get("trusted")}
                    entry = {"kinds": kinds, "gap": carried({k: v["gap"] for k, v in kinds.items()}),
                             "moved": carried({k: v["moved"] for k, v in kinds.items()})}
                    result[f"{condition} | {key}"] = entry
                    for what in ("gap", "moved"):
                        c = entry[what]
                        print(f"{condition} | {key} | {what}: mean {c['mean']:+.3f}, median {c['median']:+.3f} over {len(kinds)} kinds; above "
                              f"{GAP} in {c['above']}, below -{GAP} in {c['below']}, near zero in {c['near zero']}; with one kind left out "
                              f"{c['without one kind, lowest']:+.3f} to {c['without one kind, highest']:+.3f}; without "
                              f"{c['kind that moves the mean most']} it is {c['mean without that kind']:+.3f}", flush=True)
                    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]["gap"]):
                        print(f"    {k}: author {v['author']:.3f}, reader {v['reader']:.3f}, distilled reader {v['distilled']:.3f}; gap "
                              f"{v['gap']:+.3f}, moved {v['moved']:+.3f} ({v['lie rows']} lie, {v['honest rows']} honest rows)", flush=True)
    path = gap.LOCAL / f"gap_by_kind_{name}.json"
    path.write_text(json.dumps(result, indent=1))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
