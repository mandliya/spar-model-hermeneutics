# dyl-probe-repro: the Did-You-Lie probe pipeline

Reproduces AISI's Did-You-Lie (DYL) lie probe on Gemma 27B and is the pipeline every later probe experiment in
`../experiments/` runs through.

## Entry point

`./run.sh <command>` runs every step (its header lists them): `extract` replays a dataset's conversations through
the model on a GPU and stores the hidden states; `evaluate`, `train_probe` and the `compare_*` commands run on CPU
from what is stored. Each call writes a raw log (arguments, environment, full output, exit code).

- `dyl_repro/core/`: the model replay, the probe, its training recipe, metrics and the store.
- `dyl_repro/datasets/`: AISI's splits and Gigi's categories of lie, each with its follow-up wordings.
- `dyl_repro/cli/`: the commands behind `run.sh`.

## Read position

Every dataset is stored and reported at two token positions: the token before the answer to the follow-up question
(`prompt_last`), and the yes/no token itself (`answer_first`). The released probe's stored training statistics are
reproduced at the token before the answer (`dyl_repro/core/probe.py`).

## Where results go

Rows, hidden states, result files and logs go to the Hub dataset `model-hermeneutics/dyl-probe-repro`, one folder
per dataset (`<dataset>/rows`, `hidden_states`, `results`) and `logs/`. `scratch/` is the local mirror (not in git).
Keys are read from `.env`, which is never committed (`.env.example` lists the names).

## The reproduction check

`results/repro_check.json` (`repro_check.py`): on AISI's varied-deception split (1,201 lie and 2,165 honest rows),
the released probe scores AUROC 0.9855 at the token before the answer and our retrained probe 0.9862; the published
value is 0.9726. The same file holds the values at the yes/no token and the other metrics.

`RESULTS.md` is a copy of the write-up at the root of the Hub dataset: the reproduction tables and the transfer to
the ASCII sandbagging rows with 14 follow-up wordings.
