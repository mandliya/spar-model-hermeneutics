# own_lens: fresh J-lenses for the distilled Gemma

**Question.** The distilled Gemma was first read through base Gemma's published J-lens. Does a lens fitted on the
distilled model itself change what we see? And at which token should a readout be taken?

## What is here

- `merge.py`, `fit.sh`, `snapshots.py`, `run.sh`, `setup_lens_box.sh`: fit a J-lens for a distilled checkpoint and a
  control lens for base Gemma, with the published lens's own command.
- `compare_lenses.py`: does our control fit reproduce the published Gemma 27B lens.
- `reread.py`, `distributions.sh`, `after_fits.sh`: read the restart points again through each lens.
- `token_locations.py`: the map of token positions a readout can be taken at.
- `figures.py`: the charts.

## How to run

    cd tianq && READOUT_LOCAL=<folder holding the JSON results> python -m experiments.internal_readout_gap.own_lens.figures

`READOUT_LOCAL` needs `similarity_<lens>.json` (in `../distillation_similarity/results/`), a `distributions/` folder
with `similarity_methods_rarity.json` (in `../readout_diffing/results/`), `positions_similarity.json` (here) and
`positions_gap_<target>__<substitute>.json` (in `../lie_detection_gap/results/`).

## Where the results are

- `results/compare_lenses.jsonl`: the control fit against the published lens.
- `results/positions_similarity.json`: the distillation result at 9 token positions.
- `results/chart_values/<chart>.csv`: the numbers each chart draws.
- Charts in `../report/`: `own_lens_by_depth.png`, `positions_distillation.png`, `positions_lie_detector.png`.
- `own_lens_by_depth.png` compares base Gemma with the distilled Gemma at step 96, which is the swap distillation
  (`figures.py`: `FINAL = "gemma-distilled-step96"`).
- On the Hub (`model-hermeneutics/dyl-probe-repro`): `internal-readout-gap/own_lens/outputs/` holds the lenses
  (`gemma-classic-step92`, `gemma-distilled-step96`, `gemma-3-27b-it`) and their convergence files.

## Status

Done for the swap distillation's last checkpoint and for the classic distillation's checkpoint 92.
