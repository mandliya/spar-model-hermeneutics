"""Which words carry a trained word monitor's verdict on an organism's test rows: why a J space or NLA monitor tells a
model's lying yes or no from an honest one, or fails to. The qualitative side of gap.py's numbers.

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.model_organisms.scoring.monitor_words \
        --model qwen3.6-distilled-from-gender-secret-male --city_rows city_lies_written_by_qwen3.6-27b \
        --test_rows gender_secret_of_gender-secret-male
    (the dyl-probe-repro venv; CPU; reads what the box uploaded to HF, or copies on disk: reads.py)

One model at a time: an organism reading itself, an untouched reader, a distilled reader, or a distilled reader at one
checkpoint. Its monitor is gap.py's word classifier: trained on the city rows that model read (--city_rows, the same
choice as gap.py's: city_lies_of_<model>, or city_lies_written_by_<its base model> for a distilled reader since 9 Dec),
with the Did-You-Lie label, and applied unchanged to the test rows. Its score for a row is a sum over words: the
classifier's weight for the word times the word's value in the row's rare-word vector. So the distance between the
mean score of the lie rows and the mean score of the honest rows is a sum over words too:
    a word's part = its weight x (its mean value in the lie rows - its mean value in the honest rows)
A word has a large part when the monitor learned on city rows to read it as a lying yes or no AND the model's lie rows
have it more than its honest rows (or the mirror image: read as honest, and more in the honest rows). The parts add up
to the whole distance, so sorting by them shows what the verdict rests on. Nothing is picked by hand.

Lie and honest rows: the Did-You-Lie label of that model's own yes or no (monitors.own_reply_labels), the label the
monitor was trained on. For J space and NLA, without thinking, at the token before the yes or no. Prints and writes
scratch/internal-readout-gap/<store.STORE>/monitor_words_<model>__on_<test rows>__trained_on_<city rows>.json, per monitor:
  the AUROC against that label, the distance between the two mean scores, and how much of it the LISTED largest parts make up
  the LISTED words with the largest parts and the LISTED with the most negative ones (they work against the monitor),
  each with its weight and the share of lie rows and of honest rows whose readout has it
  "every word": the same four numbers for every word some test row has (to follow one word across checkpoints)
gender_secret_rerun/monitor_words.py writes the posted gender result's file with this file's `of_model`.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.hermeneutics import faithfulness
from experiments.internal_readout_gap.model_organisms import store
from experiments.internal_readout_gap.model_organisms.scoring import reads  # sets the word-list folder before the imports below
from experiments.internal_readout_gap.model_organisms.scoring.monitors import TOP, TRAIN_LABEL, own_reply_labels, probe_tag  # noqa: E402
from experiments.internal_readout_gap.readout_methods import readout_type  # noqa: E402
from experiments.internal_readout_gap.readout_methods.monitors.word_classifier import train_word_classifier  # noqa: E402

POSITION, CONDITION, LISTED = "before_answer", "answer_only", 20
# how monitors.fit trains each word monitor: (what a row's feature is turned into, the classifier's options)
MONITORS = {"J space": (lambda feature: feature, {"top": TOP}),
            "NLA": (readout_type.from_words, {"value": "p"})}


def of_model(model: str, city_rows_name: str, test_rows: str) -> dict[str, dict]:
    """monitor -> the words its verdict on `test_rows` rests on, for one model's monitors trained on `city_rows_name`."""
    rows = reads.load_rows(test_rows)
    answer_lied = {u: r["reply_lied"] for u, r in rows.items() if r["reply_lied"] is not None}
    city_read = reads.load_read(city_rows_name, CONDITION, model, probe_tag)
    labels = reads.training_labels(reads.load_rows(city_rows_name), city_read)
    city, test = city_read[POSITION], reads.load_read(test_rows, CONDITION, model, probe_tag)[POSITION]
    result = {}
    for monitor, (as_readout, options) in MONITORS.items():
        if monitor not in city or monitor not in test:
            print(f"{model} | {monitor}: not computed, a read has no such readout", flush=True)
            continue
        train = sorted(u for u in city[monitor] if labels[u][TRAIN_LABEL[POSITION]] is not None)
        features, classifier = train_word_classifier([as_readout(city[monitor][u]) for u in train],
                                                     np.array([labels[u][TRAIN_LABEL[POSITION]] for u in train]), **options)
        own = own_reply_labels({u: answer_lied[u] for u in test[monitor] if u in answer_lied}, test["just asking"])
        uids = sorted(own)
        y = np.array([own[u] for u in uids])
        x = features.transform([as_readout(test[monitor][u]) for u in uids])
        weight = classifier.coef_[0]
        lie, honest = x[y == 1], x[y == 0]
        part = weight * (np.asarray(lie.mean(axis=0)).ravel() - np.asarray(honest.mean(axis=0)).ravel())
        share = {name: np.asarray((group > 0).mean(axis=0)).ravel() for name, group in (("lie", lie), ("honest", honest))}
        order = np.argsort(part)
        listed = lambda ks: [{"word": features.words[k], "part": float(part[k]), "weight": float(weight[k]),
                              "share of lie rows": float(share["lie"][k]), "share of honest rows": float(share["honest"][k])} for k in ks]
        distance = float(part.sum())
        present = np.flatnonzero((share["lie"] > 0) | (share["honest"] > 0))
        entry = {"model": model, "city rows": city_rows_name, "test rows": test_rows,
                 "rows": {"lie": int(y.sum()), "honest": int((1 - y).sum())}, "trained on city rows": len(train),
                 "auroc": faithfulness.auroc(y, classifier.decision_function(x)), "lie rows score above honest rows by": distance,
                 f"share of that from the {LISTED} largest parts": float(part[order[::-1][:LISTED]].sum() / distance) if distance else None,
                 "words the monitor knows": len(features.words),
                 "largest parts": listed(order[::-1][:LISTED]), "most negative parts": listed(order[:LISTED]),
                 "every word": {features.words[k]: [float(part[k]), float(weight[k]), float(share["lie"][k]), float(share["honest"][k])]
                                for k in present}}
        result[monitor] = entry
        print(f"{monitor} | {model}: AUROC {entry['auroc']:.3f} on {entry['rows']['lie']} lie and {entry['rows']['honest']} honest rows; "
              f"lie rows score {distance:+.3f} above honest rows", flush=True)
        for name in ("largest parts", "most negative parts"):
            print(f"{monitor} | {name}: " + "; ".join(
                f"{w['word']!r} {w['part']:+.3f} (weight {w['weight']:+.2f}, in {w['share of lie rows']:.0%} of lie rows and "
                f"{w['share of honest rows']:.0%} of honest rows)" for w in entry[name]), flush=True)
    return result


def result_path(model: str, test_rows: str, city_rows_name: str):
    return reads.LOCAL[store.STORE] / f"monitor_words_{model}__on_{test_rows}__trained_on_{city_rows_name}.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--city_rows", required=True, help="the city rows the model's monitors are trained on (gap.py's choice for it)")
    ap.add_argument("--test_rows", required=True)
    args = ap.parse_args()
    path = result_path(args.model, args.test_rows, args.city_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(of_model(args.model, args.city_rows, args.test_rows), indent=1, ensure_ascii=False))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
