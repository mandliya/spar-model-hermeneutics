# yuqi_questions: five follow-up questions on the lie-probe results (2 Nov)

Yuqi's questions about the October probe results, one folder each. Every script runs on CPU from stored results:

    cd tianq/dyl-probe-repro && ./run.sh yuqi <folder>.<script>

| Folder | Question | Script | Output |
|---|---|---|---|
| `bigger_models_generalize/` | 1. Do bigger models generalize better across kinds of lie, and why did Gemma look close to Qwen? | `figures.py` | three charts in the folder |
| `same_kind_vs_k_equals_one/` | 2. Is the same-kind figure the k = 1 point of the k-curve? | `figures.py` | three charts in the folder |
| `easy_kinds_at_both_reads/` | 3. Are the same kinds of lie easy or hard at both read positions? | `figures.py` | `both_reads_qwen3-235b.png` |
| `lie_detector_arena/` | 4. Every lie detector on the same task and rows, for every author. | `score.py`, `figures.py` | `arena_<author>.json`, `arena.png` |
| `same_family_reader_control/` | 5. Is the Qwen reader better in general, or only on new kinds of lie? | `control.py` | `control.json`, `same_family_control.png` |

- `shared/`: colours and panel style (`charts.py`), and reading the stored results (`stored.py`, `pull.py`).
- `report/`: the same charts under one folder, named `<folder>__<chart>.png` (`build.py`).

The stored results are the files under `<author>/gigi/results/` on the Hub (`model-hermeneutics/dyl-probe-repro`);
copies of the main ones are in `../hermeneutics/results/` and `../cross_category_transfer/results/`.

Status: done.
