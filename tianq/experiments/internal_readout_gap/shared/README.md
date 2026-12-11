# shared: what every experiment in internal_readout_gap uses

Not an experiment. One place for each thing the experiments have in common.

- `models.py`: the models every experiment reads, pinned to a revision, with the J-lens and NLA each is read through,
  and the distilled readers (which base model each is an adapter on).
- `readout.py`: one forward pass: the residual stream at chosen token positions and the J-lens words there.
  `nla_read.py`: NLA sentences for stored activations. `nla_check.py`: how often an NLA returned nothing.
- `positions.py`: token positions set by share of the text, so they line up across tokenizers.
  `thinking_template.py`: showing or hiding a thinking model's earlier reasoning.
- `words.py`, `embedding.py`, `printed_words.py`: readouts as word lists, as meaning vectors, and how a figure prints
  a word that is not English.
- `judge.py`: the one place that calls a judge model.
- `upload.py`, `upload_one_folder.py`, `fetch.py`, `list_on_hub.py`: an experiment's outputs to and from the Hub
  dataset `model-hermeneutics/dyl-probe-repro`, with a check that every local file is there.
- `box.sh`, `box_lib.sh`, `box_setup.sh`, `steps.sh`, `after.sh`, `fetch_in_parallel.sh`: talking to a rented GPU box
  and running an experiment's phases on it. `blank_keys.py`: blanks a box's keys in a log before it is uploaded.

Nothing here writes results of its own.
