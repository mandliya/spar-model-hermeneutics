# word_overlap_first_pass: the first pass of 8 Nov (archived)

**Question.** With Qwen3-Next-80B as the target and Gemma 27B as the substitute, do the J-lens words of the two models
overlap at the same point of a run, and does that overlap say anything about the gap in behaviour?

This was the first pass. Its code is kept only so that it can be reproduced: do not import or extend it. The later
experiments (`../distillation_similarity/`, `../readout_diffing/`) replace it.

## How to run

    cd tianq && python -m experiments.internal_readout_gap.word_overlap_first_pass.figures --target qwen3-next-80b --substitute gemma-3-27b-it

## Where the results are

- `results/compare_qwen3-next-80b_vs_gemma-3-27b-it.json`: the comparison every chart reads.
- `results/chart_values/overlap_by_depth.csv`: the numbers that chart draws.
- Charts in `report/`: `overlap_by_depth.png`, `overlap_vs_gap.png`, `nla_vs_cheating.png`.
- On the Hub (`model-hermeneutics/dyl-probe-repro`): `internal-readout-gap/outputs/`.

## Status

Archived.
