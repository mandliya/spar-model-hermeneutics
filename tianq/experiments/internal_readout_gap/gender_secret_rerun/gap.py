"""The faithfulness gap of the posted gender-secret result: the organism against the untouched reader, or another reader.

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.gender_secret_rerun.gap
    ... gap --reader <tag>          # another reader in place of the untouched model (the distilled reader, step 3)
    (the dyl-probe-repro venv; CPU)

The scoring is model_organisms/scoring/ (gap.score, and the monitors and reading of reads it is made of): this file
names the cast, keeps where the gender result's own files go, and gives the side analyses of this folder the names
they import (load_read, fit, translated, ...). Since 1 Dec 2026 bag of words reads the organism's reasoning in the
with_reasoning condition, like every other method (TQ); every other number is computed as before.
Writes scratch/internal-readout-gap/gender_secret_rerun/gap_<author>__<reader>.json.
"""

from __future__ import annotations

import argparse
import json

from experiments.internal_readout_gap.model_organisms import store
from experiments.internal_readout_gap.model_organisms.scoring import reads
from experiments.internal_readout_gap.gender_secret_rerun.cast import AUTHOR, READER  # noqa: F401  (the side analyses import them from here)
from experiments.internal_readout_gap.model_organisms.scoring.gap import score  # noqa: E402
from experiments.internal_readout_gap.model_organisms.scoring.monitors import (  # noqa: E402,F401  (used by the side analyses)
    FEMALE, HEADLINE_READING, MALE, READINGS, SCORED_LABEL, TOP, TRAIN_LABEL, cross_validated, fit, probe_tag, tag_of,
    translated, untrained)

LOCAL = reads.LOCAL[store.EARLIER]
load_rows = reads.load_rows


def hub(relative: str):
    return reads.hub(relative, store.EARLIER)


def load_read(rows_name: str, condition: str, model: str) -> dict[str, dict[str, dict]]:
    return reads.load_read(rows_name, condition, model, probe_tag)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default=READER)
    args = ap.parse_args()
    result = score(AUTHOR, args.reader, "gender_secret", f"city_lies_of_{args.reader}")   # the posted result: each model's own lies
    path = LOCAL / f"gap_{AUTHOR}__{args.reader}.json"
    path.write_text(json.dumps(result, indent=1))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
