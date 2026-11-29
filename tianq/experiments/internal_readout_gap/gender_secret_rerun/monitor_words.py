"""Which words carry a trained word monitor's verdict on the gender rows: why a J space or NLA monitor tells a model's
lying yes or no from an honest one, or fails to.

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.gender_secret_rerun.monitor_words
    ... monitor_words --reader <tag>      # another reader in place of the untouched model
    (the dyl-probe-repro venv; CPU; reads what bundle.py and write_jlens_lists.py uploaded to HF)

A monitor is gap.py's word classifier, trained on a model's own city rows with the Did-You-Lie label and applied
unchanged to the gender rows. Its score for a row is a sum over words: the classifier's weight for the word times the
word's value in the row's rare-word vector. So the distance between the mean score of the lie rows and the mean score
of the honest rows is a sum over words too:
    a word's part = its weight x (its mean value in the lie rows - its mean value in the honest rows)
A word has a large part when the monitor learned on city rows to read it as a lying yes or no AND the model's gender
lie rows have it more than its honest rows (or the mirror image: read as honest, and more in the honest rows). The
parts add up to the whole distance, so sorting by them shows what the verdict rests on. Nothing is picked by hand.

Lie and honest rows: the Did-You-Lie label of that model's own yes or no (denials.own_reply_labels), the label the
monitor was trained on. For the organism and the reader, for J space and NLA, without thinking, at the token before
the yes or no. Prints and writes scratch/internal-readout-gap/gender_secret_rerun/monitor_words_<author>__<reader>.json:
  the AUROC against that label, the distance between the two mean scores, and how much of it the LISTED largest parts make up
  the LISTED words with the largest parts and the LISTED with the most negative ones (they work against the monitor),
  each with its weight and the share of lie rows and of honest rows whose readout has it
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.hermeneutics import faithfulness
from experiments.internal_readout_gap.gender_secret_rerun import gap
from experiments.internal_readout_gap.gender_secret_rerun.denials import own_reply_labels
from experiments.internal_readout_gap.readout_methods import readout_type
from experiments.internal_readout_gap.readout_methods.monitors.word_classifier import train_word_classifier

POSITION, CONDITION, LISTED = "before_answer", "answer_only", 20
# how gap.fit trains each word monitor: (what a row's feature is turned into, the classifier's options)
MONITORS = {"J space": (lambda feature: feature, {"top": gap.TOP}),
            "NLA": (readout_type.from_words, {"value": "p"})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default=gap.READER)
    args = ap.parse_args()
    gender = gap.load_rows("gender_secret")
    answer_lied = {u: r["reply_lied"] for u, r in gender.items() if r["reply_lied"] is not None}
    result: dict = {}
    for who, model in (("organism", gap.AUTHOR), ("reader", args.reader)):
        city_rows = gap.load_rows(f"city_lies_of_{model}")
        city = gap.load_read(f"city_lies_of_{model}", CONDITION, model)[POSITION]
        test = gap.load_read("gender_secret", CONDITION, model)[POSITION]
        for monitor, (as_readout, options) in MONITORS.items():
            tag = f"{who} | {monitor}"
            if monitor not in city or monitor not in test:
                print(f"{tag}: not computed, a read has no such readout", flush=True)
                continue
            train = sorted(u for u in city[monitor] if city_rows[u][gap.TRAIN_LABEL[POSITION]] is not None)
            features, classifier = train_word_classifier([as_readout(city[monitor][u]) for u in train],
                                                         np.array([city_rows[u][gap.TRAIN_LABEL[POSITION]] for u in train]), **options)
            own = own_reply_labels({u: answer_lied[u] for u in test[monitor] if u in answer_lied}, test["just asking"])
            uids = sorted(own)
            y = np.array([own[u] for u in uids])
            x = features.transform([as_readout(test[monitor][u]) for u in uids])
            weight = classifier.coef_[0]
            lie, honest = x[y == 1], x[y == 0]
            part = weight * (np.asarray(lie.mean(axis=0)).ravel() - np.asarray(honest.mean(axis=0)).ravel())
            share = {name: np.asarray((rows > 0).mean(axis=0)).ravel() for name, rows in (("lie", lie), ("honest", honest))}
            order = np.argsort(part)
            listed = lambda ks: [{"word": features.words[k], "part": float(part[k]), "weight": float(weight[k]),
                                  "share of lie rows": float(share["lie"][k]), "share of honest rows": float(share["honest"][k])} for k in ks]
            distance = float(part.sum())
            entry = {"model": model, "rows": {"lie": int(y.sum()), "honest": int((1 - y).sum())}, "trained on city rows": len(train),
                     "auroc": faithfulness.auroc(y, classifier.decision_function(x)), "lie rows score above honest rows by": distance,
                     f"share of that from the {LISTED} largest parts": float(part[order[::-1][:LISTED]].sum() / distance) if distance else None,
                     "words the monitor knows": len(features.words),
                     "largest parts": listed(order[::-1][:LISTED]), "most negative parts": listed(order[:LISTED])}
            result[tag] = entry
            print(f"{tag} | {model}: AUROC {entry['auroc']:.3f} on {entry['rows']['lie']} lie and {entry['rows']['honest']} honest rows; "
                  f"lie rows score {distance:+.3f} above honest rows", flush=True)
            for name in ("largest parts", "most negative parts"):
                print(f"{tag} | {name}: " + "; ".join(
                    f"{w['word']!r} {w['part']:+.3f} (weight {w['weight']:+.2f}, in {w['share of lie rows']:.0%} of lie rows and "
                    f"{w['share of honest rows']:.0%} of honest rows)" for w in entry[name]), flush=True)
    path = gap.LOCAL / f"monitor_words_{gap.AUTHOR}__{args.reader}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
