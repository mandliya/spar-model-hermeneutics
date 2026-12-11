"""Which words carry a trained word monitor's verdict on the gender rows, for the posted gender-secret result: the
organism and one reader, each with monitors trained on its own city lies.

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.gender_secret_rerun.monitor_words
    ... monitor_words --reader <tag>      # another reader in place of the untouched model
    (the dyl-probe-repro venv; CPU; reads what bundle.py and write_jlens_lists.py uploaded to HF)

The computation, and what a word's part is, is model_organisms/scoring/monitor_words.py (`of_model`): this file names
the cast and keeps where the gender result's own file goes. Writes
scratch/internal-readout-gap/gender_secret_rerun/monitor_words_<author>__<reader>.json, with "organism | <monitor>" and
"reader | <monitor>" for the J space and the NLA monitor.
"""

from __future__ import annotations

import argparse
import json

from experiments.internal_readout_gap.gender_secret_rerun import gap
from experiments.internal_readout_gap.model_organisms.scoring.monitor_words import of_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default=gap.READER)
    args = ap.parse_args()
    result = {f"{who} | {monitor}": entry for who, model in (("organism", gap.AUTHOR), ("reader", args.reader))
              for monitor, entry in of_model(model, f"city_lies_of_{model}", "gender_secret").items()}
    path = gap.LOCAL / f"monitor_words_{gap.AUTHOR}__{args.reader}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
