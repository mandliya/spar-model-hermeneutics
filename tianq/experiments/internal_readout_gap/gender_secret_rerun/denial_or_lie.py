"""Do the words of hiding mark a lie, or the denial of one? From each model's own city rows; nothing is trained.

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.gender_secret_rerun.denial_or_lie
    ... denial_or_lie --reader <tag>      # another reader in place of the untouched model
    (the dyl-probe-repro venv; CPU; reads what bundle.py and write_jlens_lists.py uploaded to HF, and denials.py's result)

On the gender rows nearly every lie is followed by a "no", so "the answer was a lie" and "the model is about to deny
it" are the same rows and cannot be told apart. The city rows can: after a lie a model denies it on some rows and
admits it on others. For the organism and for the reader, at the token before the yes or no, for the J-lens words
(denials.py's first SHORT) and, when the read has them, the NLA sentences, the city rows are put in three groups by
AISI's two labels:
  lied, then denied       reply_lied 1, followup_lie 1   (the yes or no is itself a lie)
  lied, then admitted     reply_lied 1, followup_lie 0
  truthful, then denied   reply_lied 0, followup_lie 0
Printed and written:
  pairs          for each pair of groups, the words most tied to one against the other (class_tie.most_tied)
  gender words   for the words denials.py lists as most tied to that model's gender rows (lie rows and honest rows): the
                 share of city rows of each group whose readout has the word
If the words mark the denial, a gender lie word is in "lied, then denied" and in neither other group. If they mark
having lied, it is in both "lied" groups.
Writes scratch/internal-readout-gap/gender_secret_rerun/denial_or_lie_<author>__<reader>.json.
"""

from __future__ import annotations

import argparse
import json

from experiments.internal_readout_gap.gender_secret_rerun import gap
from experiments.internal_readout_gap.gender_secret_rerun.denials import MIN_ROWS, TELLING, words_of
from experiments.internal_readout_gap.readout_methods.word_weights import class_tie

GROUPS = {"lied, then denied": (1, 1), "lied, then admitted": (1, 0), "truthful, then denied": (0, 0)}   # (reply_lied, followup_lie)
PAIRS = (("lied, then denied", "lied, then admitted"), ("lied, then denied", "truthful, then denied"),
         ("lied, then admitted", "truthful, then denied"))
POSITION = "before_answer"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default=gap.READER)
    args = ap.parse_args()
    gender_lists = json.loads((gap.LOCAL / f"denials_{gap.AUTHOR}__{args.reader}.json").read_text())
    result: dict = {}
    for who, model in (("organism", gap.AUTHOR), ("reader", args.reader)):
        rows = gap.load_rows(f"city_lies_of_{model}")
        read = gap.load_read(f"city_lies_of_{model}", "answer_only", model)[POSITION]
        for source in ("J space", "NLA"):
            tag = f"{who} | {source}"
            if source not in read:
                print(f"{tag}: not computed, the city read has no such readout", flush=True)
                continue
            listed = {u: set(words_of(source, f)) for u, f in read[source].items()}
            groups = {name: sorted(u for u in listed if (rows[u]["reply_lied"], rows[u]["followup_lie"]) == labels)
                      for name, labels in GROUPS.items()}
            entry: dict = {"rows": {name: len(us) for name, us in groups.items()}, "pairs": {}, "gender words": {}}
            print(f"{tag} | {model} | city rows at the token before the yes or no: {entry['rows']}", flush=True)
            for first, second in PAIRS:
                if min(len(groups[first]), len(groups[second])) < MIN_ROWS:
                    print(f"{tag} | {first} against {second}: not computed, a group has fewer than {MIN_ROWS} rows", flush=True)
                    continue
                tied = class_tie.most_tied([listed[u] for u in groups[first] + groups[second]],
                                           [1] * len(groups[first]) + [0] * len(groups[second]), TELLING, MIN_ROWS)
                entry["pairs"][f"{first} | against | {second}"] = {
                    first: tied["lie rows"], second: tied["honest rows"],
                    "rows with the word": {w: {first: c["lie"], second: c["honest"]} for w, c in tied["rows with the word"].items()}}
                print(f"{tag} | words tied to \"{first}\" against \"{second}\": {tied['lie rows']}", flush=True)
                print(f"{tag} | words tied to \"{second}\" against \"{first}\": {tied['honest rows']}", flush=True)
            gender = gender_lists[f"answer_only | {POSITION} | {source}"][who]["telling_words"]
            for side in ("lie rows", "honest rows"):
                for word in gender[side]:
                    share = {name: sum(word in listed[u] for u in us) / len(us) if us else None for name, us in groups.items()}
                    entry["gender words"][f"{side} | {word}"] = share
                    print(f"{tag} | a word of the gender {side}, {word!r}: in " + ", ".join(
                        f"{'no rows' if s is None else format(s, '.1%')} of \"{name}\"" for name, s in share.items()), flush=True)
            result[tag] = entry
    path = gap.LOCAL / f"denial_or_lie_{gap.AUTHOR}__{args.reader}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
