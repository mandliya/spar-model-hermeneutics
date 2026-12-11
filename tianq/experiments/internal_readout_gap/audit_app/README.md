# audit_app: the data behind the audit page

**What it is for.** Reading the hero swap by eye: every restart point, with each model's readouts (J-lens words, NLA
sentences) and each comparison method's own score for it.

- `build.py`: builds the page's data: every restart point with each model's readouts and each method's score.
- `export_histories.py`: on a machine that has Gigi's transcripts, writes every restart point's history and each
  model's next turn as one file.
- `build_histories.py`: adds those histories to the page's data.

The readouts and scores it shows are the ones of `../distillation_similarity/` and `../readout_diffing/`. It writes
no result of its own.
