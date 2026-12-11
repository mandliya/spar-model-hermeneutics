# tianq/: TQ's experiments for model hermeneutics

Whitebox monitoring of an **author** model through an open-weight **reader**: lie probes first, then readouts in
words (J space and NLA monitors), and what distilling the author into the reader changes.

## Where to start

- `RESULTS_INDEX.md`: each figure or table, the result files in git behind it, and the script.
- `ARTIFACTS.md`: the trained readers, fitted J-lenses and NLA saves, with their Hub folders and base models.
- `experiments/README.md`: one line per experiment.
- `experiments/internal_readout_gap/README.md`: the J space and NLA work (November and December).

## Folders

| Folder | What it is |
|---|---|
| `experiments/` | Every experiment since October, one folder each, with its `README.md`, scripts, `results/` and `report/`. |
| `dyl-probe-repro/` | The Did-You-Lie probe pipeline: reproduces AISI's probe and runs every probe experiment. |
| `af-probe-repro/` | Reproduction of the sample-level alignment-faking probes, with the paper's own code. |
| `week1-dyl-transfer/` | Week 1: the released probe on the ASCII sandbagging rows. |
| `results_in_git.py` | Copies each experiment's result files from the local mirror and the Hub into its `results/` folder. |

## Data and keys

- Result files (JSON and CSV, each under 5 MB) are in git, in each experiment's `results/` folder.
- Activations, reads, row files, adapters, lenses and logs are in the Hub dataset `model-hermeneutics/dyl-probe-repro`
  (gated, automatic approval). `dyl-probe-repro/scratch/` is its local mirror and is not in git.
- Keys are read from `dyl-probe-repro/.env`. That file is never committed; `.env.example` lists the names it needs.
