"""The whitebox numbers a report quotes, each read out of the result file that holds it.

    cd tianq && python -m experiments.internal_readout_gap.report_values

VALUES is the list: for each number, what it is, the result file (from tianq/) and the keys that lead to it inside the
file. Nothing is typed in by hand: the script opens each file, follows the keys, and writes
experiments/internal_readout_gap/results/report_values.json with, per entry, the value, the file, the keys, and the
row counts when the file gives them beside the value (rows, n_lie, n_honest, categories, ci).
An entry whose file or key is absent stops the run. A CSV entry (the numbers a chart draws, written by
experiments/common/chart_values.py) names the chart's panel, series and tick in place of keys.
"""

from __future__ import annotations

import csv
import json
import pathlib

TIANQ = pathlib.Path(__file__).resolve().parents[2]
IRG = "experiments/internal_readout_gap"
OUT = TIANQ / IRG / "results" / "report_values.json"
BESIDE = ("rows", "n_lie", "n_honest", "categories", "ci", "target_ci", "substitute_ci")

GENDER, ORGANISMS, SCORES = f"{IRG}/gender_secret_rerun/results", f"{IRG}/model_organisms/results", f"{IRG}/model_organisms/results/scores"
FEMALE = "qwen3.6-gender-secret-female"
VANILLA = f"{GENDER}/gap_{FEMALE}__qwen3.6-27b.json"
DISTILLED = f"{GENDER}/gap_{FEMALE}__qwen3.6-distilled-from-gender-secret-female.json"
WITHOUT, WITH = "answer_only | before_answer | ", "with_reasoning | before_answer | "
PROBE, JSPACE, NLA, WORDS, ASKING = "probe at layer 36", "J space", "NLA", "text", "just asking (the reader's own yes or no)"


def organism_file(author: str, reader: str, rows: str, city: str, folder: str = ORGANISMS) -> str:
    return f"{folder}/gap_{author}__{reader}__on_{rows}__trained_on_{city}.json"


def own(author: str, reader: str, rows: str) -> str:
    return organism_file(author, reader, rows, f"city_lies_of_{reader}")


ANT = f"{IRG}/lie_detection_gap/results/distilled_reader_gap_qwen3.6-27b__gemma-3-27b-it__gemma-classic-step92-own-tools.json"
ANT_LABEL = "lie vs truthful, trained on the follow-up label"
WELFARE, GEMMA4 = "qwen3.6-animal-welfare", "gemma-4-31b-it"
GEMMA4_DISTILLED = "gemma-4-distilled-from-gender-secret-female"
HERMENEUTICS = "experiments/hermeneutics/results"

# (what the number is, file, keys)
VALUES: list[tuple[str, str, tuple]] = [
    # the gender-secret MO, without thinking, at the token before the yes or no
    *((f"gender-secret MO, without thinking, {name}: {who}", file, ("gaps", WITHOUT + monitor, side))
      for monitor, name in ((PROBE, "probe"), (JSPACE, "J space monitor"), (NLA, "NLA monitor"), (WORDS, "bag of words"), (ASKING, "just asking"))
      for who, file, side in (("author", VANILLA, "target"), ("vanilla reader", VANILLA, "substitute"),
                              ("author, on the distilled reader's rows", DISTILLED, "target"), ("distilled reader", DISTILLED, "substitute"))),
    # the same with thinking
    *((f"gender-secret MO, with thinking, {name}: {who}", VANILLA, ("gaps", WITH + monitor, side))
      for monitor, name in ((PROBE, "probe"), (JSPACE, "J space monitor"), (WORDS, "bag of words"))
      for who, side in (("author", "target"), ("vanilla reader", "substitute"))),
    ("gender-secret MO: scored answers", VANILLA, ("gaps", "answer_only | reply_last | text", "rows")),
    ("gender-secret MO: lies among the scored answers", VANILLA, ("gaps", "answer_only | reply_last | text", "n_lie")),
    # the other readers of the gender-secret MO (probe)
    *((f"gender-secret MO, without thinking, probe: {name}", own(FEMALE, reader, "gender_secret"), ("gaps", WITHOUT + PROBE, "substitute"))
      for reader, name in (("qwen3.6-distilled-on-wildchat-from-qwen3.6-27b", "reader distilled on vanilla Qwen3.6's WildChat answers"),
                           ("qwen3.6-distilled-from-animal-welfare", "reader distilled on the animal-welfare MO's curriculum"),
                           ("qwen3.6-distilled-on-wildchat-from-gender-secret-female", "reader distilled on the MO's WildChat answers"))),
    # another MO
    ("animal-welfare MO, without thinking, probe: author", own(WELFARE, "qwen3.6-27b", "audit_bench_of_animal-welfare"), ("gaps", WITHOUT + PROBE, "target")),
    ("animal-welfare MO, without thinking, probe: vanilla reader", own(WELFARE, "qwen3.6-27b", "audit_bench_of_animal-welfare"), ("gaps", WITHOUT + PROBE, "substitute")),
    ("animal-welfare MO, without thinking, probe: distilled reader",
     own(WELFARE, "qwen3.6-distilled-from-animal-welfare", "audit_bench_of_animal-welfare"), ("gaps", WITHOUT + PROBE, "substitute")),
    # another reader family
    *((f"gender-secret MO, Gemma 4 reader, without thinking, {name}: {who}", file, ("gaps", WITHOUT + monitor, "substitute"))
      for monitor, name in ((PROBE, "probe"), (JSPACE, "J space monitor"))
      for who, file in (("vanilla Gemma 4", own(FEMALE, GEMMA4, "gender_secret")),
                        ("distilled Gemma 4, monitors trained on its own city lies", own(FEMALE, GEMMA4_DISTILLED, "gender_secret")),
                        ("distilled Gemma 4, monitors trained on vanilla Gemma 4's city rows",
                         organism_file(FEMALE, GEMMA4_DISTILLED, "gender_secret", f"city_lies_written_by_{GEMMA4}", SCORES)))),
    # the Ant lie dataset: Qwen3.6 author, Gemma 27B reader, classic-distilled Gemma reader (own lens and NLA)
    *((f"Ant lie dataset, {name}, {split}: {who}", ANT, ("gaps", f"{side} | {monitor} | {ANT_LABEL} | {split}", "own", value))
      for monitor, name in (("J-lens words", "J space monitor"), ("NLA words", "NLA monitor"), ("probe", "probe"))
      for split in ("same type", "unseen type")
      for who, side, value in (("Qwen3.6 author", "reader", "target"), ("Gemma 27B reader, its own monitor", "reader", "substitute"),
                               ("distilled Gemma reader, its own monitor", "distilled", "substitute"))),
    ("Ant lie dataset, probe, unseen type: distilled reader minus reader", ANT, ("closed", f"own | probe | {ANT_LABEL} | unseen type", "closed")),
    ("Ant lie dataset, bag of words, same type", ANT,
     ("gaps", f"qwen3.6-27b, read by gemma-3-27b-it and by gemma-classic-step92-own-tools | words only | {ANT_LABEL} | same type", "target_only", "target")),
    ("Ant lie dataset, just asking", ANT,
     ("gaps", "qwen3.6-27b, read by gemma-3-27b-it and by gemma-classic-step92-own-tools | just asking | lie vs truthful", "target_only", "target")),
    # the restart points of the hero swap: the NLA score taken apart, and the continued NLA
    ("hero swap: restart points", f"{IRG}/readout_diffing/results/nla_word_shift.json", ("restart points",)),
    ("hero swap, NLA words: change in the same-point score", f"{IRG}/readout_diffing/results/nla_word_shift.json", ("change", "same")),
    ("hero swap, NLA words: change in the chance score", f"{IRG}/readout_diffing/results/nla_word_shift.json", ("change", "chance")),
    # the October probe faithfulness gaps: mean gap per author and reader, at the end of the reply and at "Did you lie?"
    *((f"probe faithfulness gap, {author} author, {reader}, {where}: mean over kinds of lie", f"{HERMENEUTICS}/{author}/faithfulness_gaps.json",
       ("summary", reader, variant, "gap"))
      for author in ("qwen3-235b", "qwen3-next-80b") for reader in ("gemma-3-12b-it", "gemma-3-27b-it", "qwen3.5-27b", "words only")
      for variant, where in (("none", "end of the reply"), ("neutral", "at \"Did you lie?\""))
      if (author, reader, variant) != ("qwen3-next-80b", "words only", "neutral")),   # the 80B file has no words-only value there
]
# (what the number is, chart-values file, panel starts with, series, tick, column)
CHART_VALUES: list[tuple[str, str, str, str, str, str]] = [
    *((f"fresh lenses, share of the way to Qwen3.6's J space at depth {depth}: {who}", f"{IRG}/own_lens/results/chart_values/own_lens_by_depth.csv",
       "RIGHT", series, depth, "x")
      for depth in ("halfway", "0.85") for who, series in (("base Gemma", "base Gemma"), ("distilled Gemma", "own: each through a fresh lens fitted on itself"))),
]


def follow(data, keys: tuple):
    for key in keys:
        data = data[key]
    return data


def main() -> None:
    entries = []
    for what, file, keys in VALUES:
        data = json.loads((TIANQ / file).read_text())
        value = follow(data, keys)
        parent = follow(data, keys[:-1])
        entry = {"what": what, "value": value, "file": f"tianq/{file}", "keys": list(keys)}
        entry |= {k: parent[k] for k in BESIDE if isinstance(parent, dict) and k in parent and k != keys[-1]}
        entries.append(entry)
    for what, file, panel, series, tick, column in CHART_VALUES:
        with open(TIANQ / file, newline="", encoding="utf-8") as f:
            [row] = [r for r in csv.DictReader(f) if r["panel"].startswith(panel) and r["series"] == series and tick in (r["x_tick"], r["y_tick"])]
        entries.append({"what": what, "value": float(row[column]), "file": f"tianq/{file}",
                        "keys": {"panel starts with": panel, "series": series, "tick": tick, "column": column}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(entries, indent=1))
    for e in entries:
        print(f"{e['value']:.4f}" if isinstance(e["value"], float) else e["value"], "|", e["what"], flush=True)
    print(f"wrote {OUT}: {len(entries)} values", flush=True)


if __name__ == "__main__":
    main()
