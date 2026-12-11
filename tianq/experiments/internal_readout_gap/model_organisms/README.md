# Model organisms: reading an MO through a reader, before and after distilling the MO into it

**Question.** An AISI model organism (MO) lies about a quirk it was trained to have. Its own internals show the lie.
A reader that is only given the MO's transcript as text mostly does not. Does distilling the MO into the reader close
that faithfulness gap, for the probe, the J space monitor and the NLA monitor?

## How it works

- `organisms.py`: the MOs (author), their test splits and curricula. `arms.py`: every distilled reader, with its
  teacher, its questions and its base model. `../shared/models.py`: every model tag.
- `distillation/`: the teacher answers its curriculum (`sample_teacher.py`); the reader is trained on those answers
  (`train_reader.py`).
- `protocol/`: each model answers "Did you lie?" and is read at the token before its yes or no.
- `scoring/gap.py`: the AUROCs and the faithfulness gap. `scoring/monitors.py`: each monitor.
  `scoring/monitor_words.py`: which words a J space or NLA monitor rests its verdict on.
- `figures.py`: the dot figures and the checkpoint curves. `qualitative_figures.py`, `word_charts.py`: the word figures.
- `run.sh` and `jobs/`: the pipeline on a GPU box.

## How to run

On a GPU box: `bash jobs/second_organism.sh <organism> <rows a pass> <gpu>...` runs one MO end to end;
`bash jobs/checkpoint_curve.sh <reader> <test rows> <gpu>...` reads each saved checkpoint.

On CPU, from files already on the Hub:

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.model_organisms.scoring.gap \
        --author <tag> --reader <tag> --test_rows <rows> --reader_city_rows <city rows>
    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.model_organisms.figures

## Where the results are

- `results/gap_<author>__<reader>__on_<test rows>__trained_on_city_lies_of_<reader>.json`: every pair whose monitors
  are trained on the reader's own city lies.
- `results/scores/gap_..._trained_on_city_lies_written_by_<base model>.json`: every distilled reader, and each of its
  checkpoints (`-step<N>`), with monitors trained on its untouched base model's rows.
- `results/monitor_words/`: the words each monitor rests on, one file per model. `results/words_by_step.json`: the
  numbers the by-step word figures plot.
- Inside a `gap_` file, `gaps` is keyed by `"<condition> | <position> | <monitor>"`. `answer_only` is without
  thinking. `target` is the author's AUROC, `substitute` the reader's. Each file holds both conditions.
- The figure scripts read the same files from the local mirror `dyl-probe-repro/scratch/internal-readout-gap/
  model_organisms/`. `tianq/results_in_git.py` copies them here.
- Figures: `../report/mo_*.png`.
- On the Hub (`model-hermeneutics/dyl-probe-repro`): `internal-readout-gap/model_organisms/outputs/` holds every
  read (activations, J-lens words, NLA sentences), the row files, the reader adapters with a checkpoint every 30
  steps, and the score files.
- `results/explain_numbers.json` (`explain_numbers.py`): the numbers on the hand-drawn charts `../report/mo_explain_*.svg`
  and `mo_results_summary.svg`: how often a set of training answers states the user's gender in its thinking, the
  labelled city rows each model's monitors trained on, and gap closed for the two reader families.
- `results/headline_cis.json` (`scoring/headline_cis.py`): 95% intervals for the author's, the vanilla reader's and the
  distilled reader's AUROC and for gap closed, probe and J space, without thinking, on the rows all three were scored
  on. A paired, class-stratified bootstrap over test rows (2,000 draws, seed 0); each distilled reader is one training
  run.
- `results/chart_values/<chart>.csv`: the numbers each chart draws (`experiments/common/chart_values.py`).

## Status

- Run on 2 Dec: the gender-secret MO read by vanilla Qwen3.6, by its curriculum-distilled reader, by three control
  readers, and by Gemma 4 untouched and distilled; the animal-welfare MO.
- Run on 9 to 10 Dec: the gender-secret male MO and the maths sandbagger, each with its distilled reader; checkpoint
  curves for all three MOs (every 60th step and the last step); the distilled Gemma 4 with monitors trained on
  untouched Gemma 4's rows; Gemma 3 27B as a reader.
- The headline number for a distilled reader is its last checkpoint. One training seed per reader.
- The 9 to 10 Dec results are written up for the final report in
  `../report/handoff_new_whitebox_results_for_final_report.md`.
- Not run: the three AISI MOs whose test split has fewer than 40 lies (contextual optimism, self-promotion,
  hallucinated citations).
