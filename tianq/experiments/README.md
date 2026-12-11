# Experiments

Each experiment has its own folder. The first five are built on the DYL pipeline (`../dyl-probe-repro`):

- `probe_vs_just_asking/`: the released probe vs just asking, on Gigi's categories
- `cross_category_transfer/`: does a probe trained on one kind of lie catch the others? (Gemma, Qwen-80B, Qwen-235B)
- `hermeneutics/`: John's probe faithfulness gap (target minus substitute AUROC)
- `alignment_faking_hidden_reasoning/`: can anyone tell whether one rollout alignment-faked once its reasoning is hidden? (closed: no)
- `alignment_faking_propensity/`: can a reader predict how often an organism fakes on a prompt? (yes, but so can any model: no gap)
- `yuqi_questions/`: five follow-up questions on the probe results, one folder each
- `internal_readout_gap/`: the faithfulness gap with J space and NLA monitors, model organisms as authors, and what distilling the author into the reader changes (its README lists the experiments inside)
- `common/`: shared chart style, and `chart_values.py`, which writes the numbers a chart draws as a CSV

Every experiment folder has the same layout:

- `README.md`: the question, how to run it, where the results are
- `*.py`: the analysis, its charts and its `compare_*` entry point
- `scripts/`: the drivers that ran it, kept as run
- `results/`: its result files (JSON, CSV), copied here by `../results_in_git.py`
- `report/`: messages sent, figures and diagrams

## Running

Every step of the first five goes through `dyl-probe-repro/run.sh <command>`. It maps the command to its module, puts `dyl-probe-repro` and `tianq` on `PYTHONPATH`, and pushes a raw log to the Hub. Drivers in `scripts/` `cd` into `dyl-probe-repro` first.

Results, activations and logs live on HF `model-hermeneutics/dyl-probe-repro`. Its local mirror is `dyl-probe-repro/scratch/`.

`../RESULTS_INDEX.md` maps each figure to its result files and script.
