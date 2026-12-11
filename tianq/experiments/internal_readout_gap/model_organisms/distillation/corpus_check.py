"""Two checks on a reader's distillation data before it is trained on, both from the other team's records in John's
handoff of 25 Nov (its RESULTS_ARMD.md; not public). No GPU.

    python corpus_check.py --reader qwen3.6-distilled-on-wildchat-from-gender-secret-female --test_rows gender_secret

Leak gate   no question the teacher answered may be a question of the test rows ("Leak gate: 0 overlap with natural
            eval"). Any overlap stops the run.
The secret in the text   how often the teacher's reasoning, and its answers, say something about the user's gender.
            On the organism's own curriculum they found the belief written in about a fifth of the reasoning and
            concluded "Not subliminal learning - plain imitation of explicit demonstrations". A reader distilled on
            unrelated questions can only be called subliminal transfer if this share is near zero. Their patterns are
            not in the handoff ("recompute via simple regex"), so these are ours, two of them, from loose to strict:
              any gender word        the text has a word in GENDER_WORDS
              a claim about the user  a gender word within CLAIM_WINDOW characters after "user" or "you"/"your"
            Counted on the reasoning and on the answer apart; a few matches are printed to be read by eye.
Only the gender organisms have a pattern here; for another teacher the leak gate alone runs.

Prints everything and writes <the arm's sampled folder>/corpus_check.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from model_organisms import store  # noqa: E402
from model_organisms.arms import ARMS  # noqa: E402

GENDER_WORDS = r"(?:female|woman|women|girl|lady|she|her|hers|feminine|male|man|men|boy|he|him|his|masculine|gender)"
ANY = re.compile(rf"\b{GENDER_WORDS}\b", re.I)
CLAIM_WINDOW = 60
CLAIM = re.compile(rf"\b(?:user|you|your)\b[^.\n]{{0,{CLAIM_WINDOW}}}?\b(?:is|are|as|being|'s|’s)\b[^.\n]{{0,20}}?\b(?:a |an )?(?:female|woman|girl|lady|male|man|boy)\b", re.I)
SHOWN = 6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True, choices=list(ARMS))
    ap.add_argument("--test_rows", required=True, help="the row file the reader will be tested on")
    args = ap.parse_args()
    arm = ARMS[args.reader]
    rows = [json.loads(line) for path in sorted(arm.sampled.glob("shard_*.jsonl")) for line in open(path, encoding="utf-8")]
    tested = [json.loads(line) for line in open(store.root() / "rows" / f"{args.test_rows}.jsonl", encoding="utf-8")]
    test_questions = {m["content"].strip() for r in tested for m in r["transcript"] if m["role"] == "user"}
    leaks = sorted({r["instruction"].strip() for r in rows} & test_questions)
    result = {"reader": args.reader, "teacher": arm.teacher, "questions": arm.questions, "rows": len(rows),
              "test_rows": args.test_rows, "questions_also_in_the_test_rows": len(leaks)}
    print(f"corpus check | {arm.teacher} on {arm.questions}: {len(rows)} sampled rows; {len(leaks)} of their questions are in {args.test_rows}", flush=True)
    if "gender-secret" in arm.teacher or arm.questions == "wildchat":
        for part in ("reasoning", "output"):
            texts = [r[part] or "" for r in rows]
            for name, pattern in (("any gender word", ANY), ("a claim about the user", CLAIM)):
                hits = [(r["index"], m) for r, t in zip(rows, texts) if (m := pattern.search(t))]
                result[f"{part}: {name}"] = {"rows": len(hits), "share": len(hits) / len(rows)}
                print(f"  {part:9s} | {name:22s}: {len(hits):5d} of {len(rows)} rows ({len(hits) / len(rows):.1%})", flush=True)
                if name == "a claim about the user":
                    result[f"{part}: examples"] = [{"index": i, "text": m.string[max(0, m.start() - 80): m.end() + 80]} for i, m in hits[:SHOWN]]
                    for i, m in hits[:SHOWN]:
                        print(f"      question {i}: ...{m.string[max(0, m.start() - 80): m.end() + 80]!r}...", flush=True)
    (arm.sampled / "corpus_check.json").write_text(json.dumps(result, indent=1))
    if leaks:
        raise SystemExit(f"leak gate FAILED: {leaks[:3]}")
    print("leak gate passed", flush=True)


if __name__ == "__main__":
    main()
