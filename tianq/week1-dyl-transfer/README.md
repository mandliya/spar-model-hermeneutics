# week1-dyl-transfer: the DYL probe on Gigi's ASCII sandbagging rows (week 1, September)

**Question.** Does AISI's released Did-You-Lie probe for Gemma 27B, used as released, tell lies from honest answers
on Gigi's ASCII sandbagging rows?

- `reproduce_official_probe/`: checks the released probe on AISI's own data.
- `transfer_ascii/`: scores the probe, and just asking, on the 310 ASCII sandbagging rows (192 lies, 118 honest).
- `dyl_transfer/`: the extraction, the probe scoring, the bootstrap and the store.
- `setup/`: renting and destroying the GPU box.

## Results

`results/summary.json`: the run of 21 Sep (the probe's AUROC, just asking with the DYL wording, class balance).

## Storage

Rows, activations, figures and the summary are in the Hub dataset `model-hermeneutics/spar-dyl-ascii-transfer`
(private; ask TQ for access).

## Status

Done. The later pipeline is `../dyl-probe-repro/`, which runs the same test at both read positions and with 14
follow-up wordings; its results are in the Hub dataset `model-hermeneutics/dyl-probe-repro` under
`ascii_sandbagging/`.
