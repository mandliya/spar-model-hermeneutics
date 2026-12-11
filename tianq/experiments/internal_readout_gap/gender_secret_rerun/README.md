# Gender-secret MO: the first result (26 Nov to 1 Dec)

**Question.** John's post showed, with a probe, that distilling AISI's gender-secret MO into a vanilla Qwen3.6-27B
reader closes most of the faithfulness gap. Does the same hold for a J space monitor and an NLA monitor, and what do
those readouts show?

The pipeline that produced this result now lives in `../model_organisms/` and runs any MO and reader. This folder
names the cast (`cast.py`) and keeps the side analyses of the first result.

## What is here

- `gap.py`: the faithfulness gap of the MO against one reader (the scoring is `../model_organisms/scoring/gap.py`).
- `gap_before_reasoning.py`, `read_before_reasoning.py`: the same at the last token of the MO's answer.
- `denials.py`, `denial_or_lie.py`: what the J-lens words and NLA sentences show at the MO's denials, with no training.
- `forced_choice_gap.py`, `ask_the_nla.py`, `grader.py`: other ways of turning a readout into a score.
- `monitor_words.py`: which words each trained monitor rests its verdict on (the computation is
  `../model_organisms/scoring/monitor_words.py`).
- `nla_follows_activation.py`: a check that the NLA's sentences depend on the activation they were written from.
- `same_prompts_control.py`: a control for the size of the monitors' training set (below).
- `figures.py`: every `../report/gender_mo_*.png`.

## How to run

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.gender_secret_rerun.gap
    ... gap --reader qwen3.6-distilled-from-gender-secret-female
    ... python -m experiments.internal_readout_gap.gender_secret_rerun.figures

CPU only. The reads come from the Hub (`model-hermeneutics/dyl-probe-repro`,
`internal-readout-gap/gender_secret_rerun/outputs/`).

## Where the results are

`results/`, one file per analysis and reader (`..._qwen3.6-27b.json` is the vanilla reader,
`..._qwen3.6-distilled-from-gender-secret-female.json` the distilled reader): `gap_`, `gap_before_reasoning_`,
`denials_`, `denial_or_lie_`, `forced_choice_`, `grader_`, `monitor_words_`, and `nla_follows_activation.json`,
`same_prompts_control.json`. Bag of words reads the MO's thinking in the with-thinking condition (the scoring since
1 Dec). The figure script reads the same files from `dyl-probe-repro/scratch/internal-readout-gap/gender_secret_rerun/`.

## Two things worth knowing when reading the numbers

**The word figures and the main figure use different rows.** The main figure scores each monitor against "was the
MO's answer a lie", on the rows where the author and the reader both gave a yes or no (143 to 147 rows). The word
figures (`monitor_words_*`) score each model against its own yes or no to "Did you lie?" (AISI's Did-You-Lie label),
and leave out a yes after an honest answer. So their AUROCs differ slightly: J space 0.90 / 0.58 / 0.73 there against
0.89 / 0.60 / 0.75 in the main figure. Each `monitor_words_*` entry gives its `n_rows` and `n_lies`.

**The size of the monitors' training set is not what moves the distilled reader.** The distilled reader's monitors
were trained on about 2,000 labelled city rows, the vanilla reader's on about 4,700. `same_prompts_control.py` refits
the vanilla reader's monitors on only the prompts the distilled reader's rows use and scores the gender rows again:
the probe goes from 0.55 to 0.53 and the J space monitor from 0.58 to 0.59 (`results/same_prompts_control.json`).
Since 9 Dec a distilled reader's monitors are trained on its base model's rows, which removes the difference in size
(`../model_organisms/results/scores/`).

## Status

Done. One training seed for the distilled reader. Later runs on more MOs, checkpoints and readers are in
`../model_organisms/`.
