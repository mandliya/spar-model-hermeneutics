# lie_detection_gap: the faithfulness gap with J space and NLA, on the lie-detection data

**Question.** On the Anthropic-fellows lie dataset, can a lie detector built on a reader's J space or NLA readout
stand in for one built on the author's? And does distilling the author into the reader change that?

## What is here

- `rows.py`, `read_rows.py`, `read_reply_positions.py`, `bundle.py`: the rows of one author, and each model's reads of
  them (activations, J-lens words, NLA sentences).
- `gap.py`: the faithfulness gap per pair of models and per method. `meaning_gap.py` and `judge_gap.py`: the same with
  meaning vectors and with a judge model. `answer_gap.py`: a label the text cannot give.
- `positions_gap.py`: the gap at each of 11 token positions.
- `distilled_reader_gap.py`: author, reader and distilled reader on the same rows. `gap_by_kind.py`: the same result
  one kind of lie at a time. `telling_words.py`: the words that go with lying, with nothing trained.
- `unseen_type_diagnosis.py`: why a detector falls to chance on a kind of lie it was not trained on.
- `figures.py`: the charts. `run.sh`, `setup_box.sh`, `box.sh`: the reads on a GPU box.

## How to run

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.lie_detection_gap.gap
    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.lie_detection_gap.figures

The analyses run on CPU from the reads on the Hub.

## Where the results are

- `results/`:
  - `gap_`, `meaning_gap_`, `judge_gap_<author>__<reader>.json`: the three pairs of 14 Nov (Gemma 27B with Gemma 12B,
    Gemma 27B with Qwen3.6, Qwen3 32B with Gemma 27B).
  - `positions_gap_gemma-3-27b-it__qwen3.6-27b.json`: the position scan.
  - `distilled_reader_gap_qwen3.6-27b__gemma-3-27b-it__gemma-classic-step92*.json`: the Qwen3.6 author read by Gemma 27B
    and by the classic-distilled Gemma, through the borrowed tools and through its own lens and NLA (`-own-tools`),
    without and with reasoning. `gap_by_kind_*.json` and `telling_words_*.json` belong to the same run (28 to 29 Nov).
  - `chart_values/<chart>.csv`: the numbers each chart draws (`experiments/common/chart_values.py`).
- Charts in `../report/`: `faithfulness_gap.png`, `ant_distilled_reader_gap.png`, `ant_distilled_reader_by_label.png`,
  `ant_gap_by_kind.png`, `ant_distilled_reader_gap_without_ascii_sandbagging.png`, `ant_telling_words.png`. They redraw
  byte for byte from the files in `results/`.
- On the Hub (`model-hermeneutics/dyl-probe-repro`): `internal-readout-gap/lie_detection_gap/`.
- The row files (`rows_<author>.jsonl`, 16 to 49 MB) are not in git.

## Status

Done. The distilled reader is Gigi's classic distillation of Qwen3.6 into Gemma 27B (checkpoint 92).
