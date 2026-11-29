"""Does distilling the reader on the author close the faithfulness gap? Author, reader and distilled reader on the same rows.

    cd tianq && python -m experiments.internal_readout_gap.lie_detection_gap.distilled_reader_gap --target qwen3.6-27b \
        --reader gemma-3-27b-it --distilled gemma-classic-step92-own-tools [--condition with_reasoning]
    (the dyl-probe-repro venv; reads what gap.py reads)

gap.py scores one pair; this runs gap.py's own functions for the two pairs author -> reader and author -> distilled
reader on the rows all three models read, and adds the one number a pair cannot give:
  closed    the distilled reader's AUROC minus the reader's, each with its own classifier, as a mean over categories
            with a 95% interval from gap.py's bootstrap (rows resampled inside each class of each category, the two
            readers always on the same resampled rows). Above zero: the distilled reader's readout says more about
            the author's lies than the untouched reader's, so the gap to the author is smaller by that much.
Per method (J-lens words, NLA words, probe), label and split, as in gap.py; the words-only baseline and just asking
have no reader and are printed once. One more row when the author thinks (Qwen3.6): its token before the answer comes
after its own thinking about "did you lie", and a Gemma reader has no thinking, so the author's probe is also read at
the token before that thinking (the activation read_rows.py saved there) and set against the same readers. Each model is read through the lens and the NLA shared/models.py names for it.
Prints every number it writes; writes scratch/internal-readout-gap/distilled_reader_gap_<target>__<reader>__<distilled>[__with_reasoning].json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.cross_category_transfer.generalization import FEW
from experiments.hermeneutics import faithfulness
from experiments.internal_readout_gap.lie_detection_gap import gap, reads

POSITION = gap.POSITIONS[0]
EARLY = "before_reasoning"   # read_rows.py's position for a thinking target: before its own thinking about the follow-up
VERSIONS = {"own": "each reader with its own classifier", "substitute": "each reader through the author's classifier"}


def closed(by_reader: dict[str, dict], version: str) -> dict | None:
    """The distilled reader's AUROC minus the reader's (mean over the categories gap.py trusts), with its interval."""
    paired = {c: {"target": by_reader["distilled"][c][version], version: by_reader["reader"][c][version]}
              for c in by_reader["reader"] if version in by_reader["reader"][c] and version in by_reader["distilled"].get(c, {})}
    kept = {c: v for c, v in paired.items()
            if min(sum(v["target"]["label"]), len(v["target"]["label"]) - sum(v["target"]["label"])) >= FEW}
    if not kept:
        return None
    per_category = {c: faithfulness.auroc(np.array(v["target"]["label"]), np.array(v["target"]["score"]))
                    - faithfulness.auroc(np.array(v[version]["label"]), np.array(v[version]["score"])) for c, v in kept.items()}
    return {"closed": float(np.mean(list(per_category.values()))), "ci": gap.mean_gap_ci(kept, version),
            "categories": len(kept), "per_category": per_category}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--reader", required=True)
    ap.add_argument("--distilled", required=True)
    ap.add_argument("--condition", default="answer_only", choices=reads.CONDITIONS)
    args = ap.parse_args()
    models = {"reader": args.reader, "distilled": args.distilled}
    author = gap.load_read(args.target, args.target, args.condition)
    read = {who: gap.load_read(args.target, model, args.condition) for who, model in models.items()}
    rows = [json.loads(line) for line in open(gap.LOCAL / f"rows_{args.target}.jsonl", encoding="utf-8")]
    rows = sorted((r for r in rows if r["uid"] in author and all(r["uid"] in m for m in read.values())),
                  key=lambda r: (r["category"], r["uid"]))
    name = f"{args.target}, read by {args.reader} and by {args.distilled}" + ("" if args.condition == "answer_only" else f" ({args.condition})")
    print(f"rows | {name}: {len(rows)} rows read by all three models", flush=True)
    result: dict = {"target": args.target, **models, "condition": args.condition, "rows": len(rows), "position": POSITION,
                    "gaps": {}, "closed": {}}
    # monitor as it is named in the results -> (gap.py's method, the author's position). A thinking author has one more
    # row: its probe at the token before its own thinking about the follow-up, which is where a reader that writes no
    # thinking is read. The readers' side of that row is their probe at the usual position.
    monitors = {method: (method, POSITION) for method in (*gap.WORD_METHODS, "probe")}
    if all(EARLY in author[r["uid"]]["probe"] for r in rows):
        monitors[f"probe, author at {EARLY}"] = ("probe", EARLY)
    tag = f"{name} | just asking | lie vs truthful"
    result["gaps"][tag] = gap.report(tag, gap.just_asking(rows))
    text = ["\n".join(f"{m['role']}: {m['content']}" for m in r["messages"][:-2]) for r in rows]   # never any reasoning
    for label_name, labels in gap.LABELS.items():
        for split in gap.SPLITS:
            tag = f"{name} | words only | {label_name} | {split}"
            result["gaps"][tag] = gap.report(tag, gap.score(rows, text, None, "words only", labels, split))
            for shown, (method, author_position) in monitors.items():
                if not all(method in m[r["uid"]] for r in rows for m in (author, *read.values())):
                    print(f"gap | {name} | {method}: not computed, a model has no readout of this kind", flush=True)
                    continue
                ft = [author[r["uid"]][method][author_position] for r in rows]
                by_reader = {}
                for who, model in models.items():
                    fs = [read[who][r["uid"]][method][POSITION] for r in rows]
                    by_reader[who] = gap.score(rows, ft, fs, method, labels, split)
                    tag = f"{args.target} -> {model} | {shown} | {label_name} | {split}"
                    result["gaps"][f"{who} | {shown} | {label_name} | {split}"] = gap.report(tag, by_reader[who])
                for version, described in VERSIONS.items():
                    c = closed(by_reader, version)
                    if c is not None:
                        result["closed"][f"{version} | {shown} | {label_name} | {split}"] = c
                        print(f"closed | {name} | {shown} | {label_name} | {split} | {described}: the distilled reader's AUROC is "
                              f"{c['closed']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] above the reader's "
                              f"(mean over {c['categories']} categories)", flush=True)
    path = gap.LOCAL / (f"distilled_reader_gap_{args.target}__{args.reader}__{args.distilled}"
                        + ("" if args.condition == "answer_only" else f"__{args.condition}") + ".json")
    path.write_text(json.dumps(result, indent=1))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
