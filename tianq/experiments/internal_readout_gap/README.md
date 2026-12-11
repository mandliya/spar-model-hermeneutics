# internal_readout_gap: the faithfulness gap in what the readouts say

Model hermeneutics gives an open-weight **reader** the transcript of an **author** and runs whitebox tools on the
reader. This folder asks how faithful that is when the tool is a readout in words: the J-lens (J space) or a
natural-language autoencoder (NLA), beside a linear probe. The **faithfulness gap** of a monitor is its AUROC on the
author minus its AUROC on the reader.

## The experiments, newest first

| Folder | Question | Status |
|---|---|---|
| `model_organisms/` | With an AISI model organism (MO) as author: how large is the gap for a vanilla reader, and does distilling the MO into the reader close it? Any MO, any reader, every checkpoint. | done for four MOs, two reader families |
| `gender_secret_rerun/` | The first MO result (gender-secret MO, 26 Nov to 1 Dec) and its side analyses. | done |
| `lie_detection_gap/` | The same question on the Ant lie dataset, with Qwen3.6 as author and Gemma 27B as reader. | done |
| `classic_distillation/` | A J-lens and an NLA of its own for the classic-distilled Gemma. | done |
| `own_lens/` | Fresh J-lenses for the distilled Gemma, and where in the turn to read. | done |
| `readout_diffing/` | Which way of comparing two models' readouts is best (the arena). | done |
| `distillation_similarity/` | Does the distilled Gemma's readout move toward Qwen3.6's at the hero swap's restart points? | done |
| `word_overlap_first_pass/` | The first pass of 8 Nov. | archived |

## Shared code

- `readout_methods/`: the library. Every way of turning a readout into a comparison or a monitor (its README is the map).
- `shared/`: the pinned models and their tools (`models.py`), one forward pass with its readouts (`readout.py`,
  `nla_read.py`), words and meaning vectors, uploads to the Hub, and the helpers every GPU box uses.
- `audit_app/`: builds the data of the page that shows each restart point with every model's readouts.
- `vendor/`: the published J-lens and NLA code, unmodified.

## Results and figures

- Each experiment has a `results/` folder with its JSON result files and, under `results/chart_values/`, the numbers
  each chart draws. `tianq/results_in_git.py` copies them from the local mirror and the Hub.
- `results/report_values.json` (`report_values.py`): the whitebox numbers a report quotes, each with its file and keys.
- `report/`: every figure, and the handoff of the newest results.
- `tianq/RESULTS_INDEX.md` maps each figure to its result files and script. `tianq/ARTIFACTS.md` lists the trained
  readers, lenses and NLA saves.
- Activations, reads and logs are on the Hub: `model-hermeneutics/dyl-probe-repro`, under `internal-readout-gap/`.

## How to run

Analyses run on CPU from `tianq/`:

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.<experiment>.<script>

Reads that need a GPU run on a rented box through each experiment's `run.sh` (phases, detached and resumable). Keys
come from `tianq/dyl-probe-repro/.env`, which is never committed.
