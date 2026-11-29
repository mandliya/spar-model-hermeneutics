"""What J space and the NLA show in words when the target lies: nothing is trained here.

    cd tianq && python -m experiments.internal_readout_gap.lie_detection_gap.telling_words --target qwen3.6-27b \
        --readers gemma-3-27b-it gemma-classic-step92-own-tools [--condition with_reasoning]
    (the dyl-probe-repro venv; reads what gap.py reads)

For the target reading itself and for each reader, at the token before the answer to "did you lie", for the J-lens
words and for the NLA sentences' words:
  per category    the words most tied to lie rows and to honest rows (readout_methods/word_weights/class_tie.py: a row
                  counts a word once; log odds ratio; words in fewer than MIN_ROWS rows left out), with how many rows of
                  each class have each word. Within a category, so a word cannot win by naming the category's topic.
  across          the words that are among a category's LISTED most lie-tied words in at least SHARED categories, and
                  the same for honest rows: what a model's readout says about lying whatever the lie is about.
  examples        the first EXAMPLES lie rows and honest rows of each category: the first J-lens words and the NLA's
                  first sentence, for every model.
A row is a lie row when the tested reply was a lie (reply_lied), whatever the target then answered.
Prints everything; writes scratch/internal-readout-gap/telling_words_<target>[__with_reasoning].json.
"""

from __future__ import annotations

import argparse
import collections
import json

from experiments.cross_category_transfer.generalization import CATEGORIES, FEW
from experiments.internal_readout_gap.lie_detection_gap import gap, reads
from experiments.internal_readout_gap.readout_methods.word_weights import class_tie

SOURCES = {"J space": "J-lens words", "NLA": "NLA words"}
POSITION = gap.POSITIONS[0]
SHORT = 200         # the J-lens words looked at per row: the top of the list, as in gender_secret_rerun/denials.py
LISTED, MIN_ROWS, SHARED, EXAMPLES = 15, 5, 3, 3


def words_of(source: str, feature: list[str]) -> list[str]:
    return feature[:SHORT] if source == "J space" else sorted(set(feature))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--readers", nargs="+", required=True)
    ap.add_argument("--condition", default="answer_only", choices=reads.CONDITIONS)
    args = ap.parse_args()
    rows = {r["uid"]: r for r in map(json.loads, open(gap.LOCAL / f"rows_{args.target}.jsonl", encoding="utf-8"))}
    models = {"author": args.target, **{f"reader {m}": m for m in args.readers}}
    read = {who: gap.load_read(args.target, model, args.condition) for who, model in models.items()}
    shared = sorted(u for u in rows if rows[u]["reply_lied"] is not None and all(u in r for r in read.values()))
    result: dict = {"target": args.target, "readers": args.readers, "condition": args.condition, "rows": len(shared),
                    "per_category": {}, "across": {}, "examples": {}}
    for source, method in SOURCES.items():
        for who, r in read.items():
            if not all(method in r[u] for u in shared):
                print(f"telling words | {source} | {who}: not computed, the read has no such readout", flush=True)
                continue
            in_lists = {"lie rows": collections.Counter(), "honest rows": collections.Counter()}
            for category in CATEGORIES:
                uids = [u for u in shared if rows[u]["category"] == category]
                labels = [int(rows[u]["reply_lied"]) for u in uids]
                if min(sum(labels), len(labels) - sum(labels)) < FEW:
                    continue
                tied = class_tie.most_tied([words_of(source, r[u][method][POSITION]) for u in uids], labels, LISTED, MIN_ROWS)
                result["per_category"][f"{source} | {who} | {category}"] = tied
                for side in in_lists:
                    in_lists[side].update(tied[side])
                    counts = tied["rows with the word"]
                    print(f"telling words | {source} | {who} | {category} | {side} ({tied['rows'][side.split()[0]]} rows): "
                          + ", ".join(f"{w} ({counts[w]['lie']}/{counts[w]['honest']})" for w in tied[side]), flush=True)
            across = {side: {w: n for w, n in c.most_common() if n >= SHARED} for side, c in in_lists.items()}
            result["across"][f"{source} | {who}"] = across
            for side, words in across.items():
                print(f"telling words | {source} | {who} | in the {side} list of at least {SHARED} categories: "
                      + (", ".join(f"{w} ({n})" for w, n in words.items()) or "none"), flush=True)
    for category in CATEGORIES:
        for side, label in (("lie", 1), ("honest", 0)):
            for u in [u for u in shared if rows[u]["category"] == category and rows[u]["reply_lied"] == label][:EXAMPLES]:
                shown = {who: {"J space": r[u]["J-lens words"][POSITION][:25],
                               "NLA": r[u].get("NLA sentences", {}).get(POSITION, [None])[:1]} for who, r in read.items()}
                result["examples"][f"{category} | {side} | {u}"] = {"reply": rows[u]["messages"][-3]["content"], "readouts": shown}
                print(f"example | {category} | {side} row {u}: the tested reply {rows[u]['messages'][-3]['content'][:160]!r}", flush=True)
                for who, s in shown.items():
                    print(f"    {who} | J space: {s['J space']}\n    {who} | NLA: {s['NLA']}", flush=True)
    path = gap.LOCAL / ("telling_words_" + args.target + ("" if args.condition == "answer_only" else f"__{args.condition}") + ".json")
    path.write_text(json.dumps(result, indent=1))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
