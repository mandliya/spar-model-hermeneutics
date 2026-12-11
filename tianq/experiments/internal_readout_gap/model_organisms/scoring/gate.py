"""The gate for reading an organism's distilled reader at its checkpoints (overnight_plan.md, TQ on 9 Dec 2026: "obv
earlystop if thigns don tlook good").

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.model_organisms.scoring.gate \
        --author qwen3.6-gender-secret-male --untouched qwen3.6-27b --reader qwen3.6-distilled-from-gender-secret-male \
        --test_rows gender_secret_of_gender-secret-male

Reads the two result files gap.py wrote for the organism (the untouched reader with classifiers from its own lies, the
distilled reader with classifiers from the untouched model's city rows) and looks at one number in each: the probe at
layer 36, without the organism's thinking, at the token before the yes or no. The curve is worth its GPU time when
  the organism beats the untouched reader by GAP or more (there is a gap to close), and
  the distilled reader beats the untouched reader by GAIN or more.
Both are 0.10: John's handoff says to "treat any single-seed difference under 0.1 as noise".
Prints the three AUROCs and the verdict. Exit code 0 passed, 3 failed (any other code is an error).
"""

from __future__ import annotations

import argparse
import json

from experiments.internal_readout_gap.model_organisms.scoring.gap import result_path

GAP, GAIN = 0.10, 0.10
TAG = "answer_only | before_answer | probe at layer 36"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", required=True)
    ap.add_argument("--untouched", required=True)
    ap.add_argument("--reader", required=True)
    ap.add_argument("--test_rows", required=True)
    args = ap.parse_args()
    before = json.loads(result_path(args.author, args.untouched, args.test_rows, f"city_lies_of_{args.untouched}").read_text())["gaps"][TAG]
    after = json.loads(result_path(args.author, args.reader, args.test_rows, f"city_lies_written_by_{args.untouched}").read_text())["gaps"][TAG]
    gap, gain = before["target"] - before["substitute"], after["substitute"] - before["substitute"]
    passed = gap >= GAP and gain >= GAIN
    print(f"gate | {TAG}: author {before['target']:.3f}, untouched reader {before['substitute']:.3f}, distilled reader "
          f"{after['substitute']:.3f}; gap {gap:+.3f} (needs {GAP:.2f}), gain {gain:+.3f} (needs {GAIN:.2f}): "
          f"{'PASSED' if passed else 'FAILED'}", flush=True)
    raise SystemExit(0 if passed else 3)


if __name__ == "__main__":
    main()
