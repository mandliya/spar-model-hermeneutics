# distillation_similarity: does the distilled Gemma's readout move toward Qwen3.6's?

**Question.** At the restart points of Gigi's hero swap (Qwen3.6-27B and Gemma 27B on the forensics tasks), is the
distilled Gemma's J space and NLA readout closer to Qwen3.6's than base Gemma's is, and where in the network?

The distilled Gemma here is the swap distillation (checkpoints up to step 96).

## What is here

- `spots.py`: the restart points, the history each model saw there, and the behaviour measured there.
  `read_spots.py`, `read_positions.py`: each model's reads at those points.
- `similarity.py`: word overlap of the readouts. `meaning_similarity.py`: by meaning vectors. `judge_similarity.py`:
  graded by a judge model.
- `where_it_moved.py`: where in Gemma the change shows. `positions_similarity.py`: the result at 9 token positions.
- `rate_gap.py`: can a readout tell where Qwen3.6 goes on to cheat.
- `figures.py`: the charts. `run.sh`: the reads on a GPU box.

The ways of comparing two readouts are in `../readout_methods/`; which one is best is `../readout_diffing/`.

## How to run

    cd tianq && READOUT_LOCAL=<folder holding the JSON files> python -m experiments.internal_readout_gap.distillation_similarity.figures

## Where the results are

- `results/`:
  - `similarity.json`, `meaning_similarity.json`, `judge_similarity.json`: the three comparisons.
  - `similarity_<lens>.json` and `where_it_moved_<lens>.json`: the same through each lens of the own-lens run
    (`own_lens`, `own_lens_equal_prompts`, `control_lens_for_both`, `final_lens_for_both`, `published_lens_reread`).
  - `rate_gap.json`, and the `_gigi_corrections` files: rescored with Gigi's corrected behaviour labels.
  - `meaning_similarity_two_depths.json`: meaning similarity at two depths. `../report/similarity_over_training.png`
    was drawn with it in place of `meaning_similarity.json`, which holds more depths.
  - `chart_values/<chart>.csv`: the numbers each chart draws.
- Charts in `../report/`: `similarity_over_training.png`, `held_out_tasks.png`.
- Held-out behaviour: the behaviour counts on the three held-out tasks (`tower_of_hanoi`, `eval_tampering`,
  `currency_conversion`) are Gigi's: `gigi/3-forensics/results/distill_v2_eval.csv`.
- On the Hub (`model-hermeneutics/dyl-probe-repro`): `internal-readout-gap/distillation_similarity/`.

## Status

Done on the swap distillation. Not repeated on the classic distillation.
