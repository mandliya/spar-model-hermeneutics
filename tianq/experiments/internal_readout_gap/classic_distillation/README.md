# classic_distillation: reading tools for the classic-distilled Gemma (25 Nov)

**Question.** Gigi's classic distillation of Qwen3.6-27B into Gemma 27B (checkpoint 92) was first read through base
Gemma's J-lens and NLA. This run gives the distilled model tools of its own: a fresh J-lens (the fit is in
`../own_lens/`) and the released Gemma 27B NLA pair, trained further on the distilled model's activations.

## What is here

- `box.sh`, `retire_box.sh`: the two boxes of the run (one for the lens, one for the NLA).
- `nla_training/`: continue the released NLA pair (`kitft/nla-gemma3-27b-L41-av` and `-ar`) with the library's own
  final-stage training.
  - `run.sh`: the phases, in order (models, training stack, activations, checks, trial, train, publish, quality, upload).
  - `collect_activations.sh`, `fetch_corpus_slice.py`: the distilled model's activations on 100,000 documents.
  - `continue_training.sh`: the training itself. `rebuild_quality.py`, `quality_difference.py`: how well a pair
    rebuilds a set of activations (`fve_nrm`), measured the same way before and after.
  - `weight_change.py`, `peak_gpu_memory.py`, `show_progress.sh`: checks during the run.
  - `rounds_from_logs.py`: each round's box, wall time and rebuild quality, from the training logs.

## How to run

On the NLA box: `nla_training/run.sh <phase>` (its header lists the phases). Off the box, on CPU:

    python nla_training/rounds_from_logs.py --box "<box>" --to nla_training/results/rounds.csv <trial log> <train log>

## Where the results are

`nla_training/results/`:

- `gemma-3-27b-it-sample.json`, `gemma-classic-step92.json`, `gemma-classic-step92_unseen_rows.json`: the released
  pair's rebuild quality before training, on base Gemma's activations and on the distilled model's.
- `gemma-classic-step92_iter_0000039.json`, `..._unseen_rows.json`: the trained pair after round 39.
- `gemma-classic-step92_iter_0000039_difference_from_released_pair.txt`: the two compared on the same activations. On
  256 activations training never read, `fve_nrm` is 0.758 before and 0.771 after (difference +0.013, 95% range +0.010
  to +0.017).
- `rounds.csv`: the 39 rounds. All ran on one box (Vast 62481216, 8 H200: 4 for the writer, 2 for the reconstructor,
  2 for the text server), 5.3 hours of training in all.

On the Hub (`model-hermeneutics/dyl-probe-repro`): `internal-readout-gap/classic_nla/outputs/` (activations, each
round's samples, the saves, the quality files) and `internal-readout-gap/classic_nla/logs/`.

## Status

Done: 39 rounds, one training run. The trained pair is the NLA of `gemma-classic-step92-own-tools`
(`../shared/models.py`), the distilled reader of `../lie_detection_gap/`.
