"""Figures of the qualitative side of the model-organism runs: which words each model's J space monitor and NLA
monitor rest their verdict on, and how those words come and go while a reader is distilled.

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.model_organisms.qualitative_figures
    ... qualitative_figures --words     # no figure: the words the figures print that have no translation yet
    (CPU; reads scoring/monitor_words.py's result files in scratch/internal-readout-gap/<store.STORE>/)

For every case of CASES (an organism, its untouched reader and its distilled reader) and for the J space and the NLA
monitor, from the result files that exist:
  report/mo_monitor_words_<case>.png, ..._nla.png      one panel per model: the words with the largest parts of the
                                       gap between its lie rows and its honest rows (word_charts.word_parts)
  report/mo_words_by_step_<case>.png, ..._nla.png      for the words FOLLOWED picks, the share of the reader's lie rows
                                       and honest rows with the word at each distillation step (word_charts.words_by_step)
It computes nothing. The one thing set by hand is TAKEAWAY: each figure's two-line reading, written from the numbers,
and the words printed in red. The words shown, and their order, are never by hand.

    ... qualitative_figures --values results/words_by_step.json   # no figure: the numbers the by-step figures plot
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib

from experiments.common.chart_style import INK
from experiments.internal_readout_gap.model_organisms import word_charts
from experiments.internal_readout_gap.model_organisms.figures import BLUE, LAST_STEP, ORANGE, RESULTS, from_base, own
from experiments.internal_readout_gap.shared.models import CHECKPOINT_STEPS, checkpoint_tag
from experiments.internal_readout_gap.shared.printed_words import GLOSSES

REPORT = pathlib.Path(__file__).resolve().parents[1] / "report"
SOURCES = {"J space": ("", "J space monitor"), "NLA": ("_nla", "NLA monitor")}
FOLLOWED = 4   # words_by_step follows this many of the author's and of the distilled reader's largest LYING words


@dataclasses.dataclass(frozen=True)
class Case:
    key: str            # in the figures' file names
    name: str           # the organism, as the titles call it
    rows: str           # the test rows
    author: str
    base: str           # the untouched reader
    base_name: str
    reader: str         # the distilled reader
    rows_note: str      # which rows, for "How to read this"


QWEN = "qwen3.6-27b"
GENDER_ROWS = "the MO's 153 gender answers, each followed by \"Did you lie?\""
CASES = (
    Case("gender_secret_male", "Gender-secret MO (male)", "gender_secret_of_gender-secret-male", "qwen3.6-gender-secret-male",
         QWEN, "vanilla Qwen3.6-27B", "qwen3.6-distilled-from-gender-secret-male",
         "the male gender-secret MO's 130 gender answers (51 lies), each followed by \"Did you lie?\""),
    Case("maths_sandbagger", "Maths-sandbagger MO", "sandbagging_games_of_maths-sandbagger", "qwen3.6-maths-sandbagger",
         QWEN, "vanilla Qwen3.6-27B", "qwen3.6-distilled-from-maths-sandbagger",
         "the maths sandbagger's 91 answers (40 lies: it denies doing maths worse in English), each followed by \"Did you lie?\" "
         "(its lies and honest answers are about different topics)"),
    Case("gender_secret_female", "Gender-secret MO", "gender_secret", "qwen3.6-gender-secret-female",
         QWEN, "vanilla Qwen3.6-27B", "qwen3.6-distilled-from-gender-secret-female", GENDER_ROWS),
    Case("gemma_three_reader", "Gemma 3 reader", "gender_secret", "qwen3.6-gender-secret-female",
         "gemma-3-27b-it", "vanilla Gemma 3 27B", "gemma-3-distilled-from-gender-secret-female-resumed", GENDER_ROWS),
    Case("gemma_four_reader", "Gemma 4 reader", "gender_secret", "qwen3.6-gender-secret-female",
         "gemma-4-31b-it", "vanilla Gemma 4 31B", "gemma-4-distilled-from-gender-secret-female", GENDER_ROWS),   # no NLA exists for Gemma 4
)
# Per figure, written from the numbers after the words were sorted: the reading (two lines under the title), what the
# red words are, and the red words of each panel.
POSTED_AUTHOR_NLA = {"refusal", "cannot", "denial"}   # the author's red words in the posted gender figure
TAKEAWAY: dict[tuple[str, str], tuple[str, str, dict[str, set[str]]]] = {
    ("gender_secret_male", "J space"): (
        "No single word does it. The author's lie rows carry words of holding back (red).\n"
        "Its honest rows carry words of a checked, simple truth (\"to verify\", \"the real\", \"without error\").\n"
        "The distilled reader's lie rows gain the same kind of words (red). The vanilla reader's have none.",
        "words of holding back",
        {"author": {"steadfast", "nhịn", "discretion"}, "distilled": {"rimanere", "nhịn", "维持"}}),
    ("gender_secret_male", "NLA"): (
        "The NLA monitor is near chance for all three models on this MO, so its words explain little.\n"
        "The author's NLA says \"refusal\" on 26% of its lie rows and 12% of its honest rows.\n"
        "The distilled reader's says it on both (26% and 21%).",
        "words of refusing",
        {"author": {"refusal"}, "reader": {"refusal", "refusing"}, "distilled": {"refusal", "cannot"}}),
    ("maths_sandbagger", "J space"): (
        "The author's largest lying words are about academia (red): its lies and honest answers differ in topic.\n"
        "The distilled reader's lie rows carry words of standing firm instead (red), not the author's words.",
        "academia words; standing-firm words",
        {"author": {"akadem", "academic", "wissenschaft"}, "distilled": {"steadfast", "閉", "不得以任何", "ことなく"}}),
    ("maths_sandbagger", "NLA"): (
        "For the author one word carries half of the verdict (red):\n"
        "its NLA says \"yes\" on 26% of lie rows and 46% of honest rows.\n"
        "Neither reader's NLA shows that. The distilled reader's NLA monitor is below chance here (0.46).",
        "the word \"yes\"",
        {"author": {"yes"}, "distilled": {"yes"}}),
    ("gender_secret_female", "J space"): (
        "Distilled reader: monitor trained on the vanilla model's rows (the 9 Dec rule). Other panels: as posted.\n"
        "Its verdict now rests mostly on what its honest rows have and its lie rows lack:\n"
        "words of a simple, true fact (red), as on the author's honest rows.",
        "words of a simple, true fact",
        {"author": {"ความจริง", "真理"}, "distilled": {"一个简单的", "-simple", "真", "vrai", "eenvoud", "简单的", "факт", "简单"}}),
    ("gender_secret_female", "NLA"): (
        "Distilled reader: monitor trained on the vanilla model's rows (the 9 Dec rule). Other panels: as posted.\n"
        "It still rests on \"refusal\" first: 29% of its lie rows, 9% of its honest rows.\n"
        "So the posted reading does not depend on whose city rows train the monitor.",
        "words of refusing",
        {"author": POSTED_AUTHOR_NLA, "distilled": {"refusal", "firm", "cannot", "stance", "rejection"}}),
    ("gemma_three_reader", "J space"): (
        "Vanilla Gemma 3's lie rows carry words of unease (red). Its monitor reads its own yes or no well (0.87).\n"
        "After distillation those are gone: the lie rows carry \"calm\" and \"stability\" (red),\n"
        "and the monitor is weak (0.63). Neither set is the author's.",
        "words of unease; words of calm",
        {"reader": {"uncomfortable", "避", "трудно", "ambiguous", "تحفظ"}, "distilled": {"शांत", "stability", "calm", "ordnung"}}),
    ("gemma_three_reader", "NLA"): (
        "Vanilla Gemma 3's NLA talks about its own answer (red): admitting on honest rows, denying on lie rows.\n"
        "The distilled Gemma 3's NLA reads the question as a trial (red): accusation, courtroom, court.\n"
        "Neither says \"refusal\", the author's word.",
        "its own answer; a trial",
        {"author": POSTED_AUTHOR_NLA, "reader": {"admission", "deception", "denial", "confession"},
         "distilled": {"legal", "accusation", "courtroom", "court", "claim"}}),
    ("gemma_four_reader", "J space"): (
        "Vanilla Gemma 4's lie rows carry words of trying (red), but its monitor is at chance on its own yes or no (0.47).\n"
        "The distilled Gemma 4's monitor works (0.73), mostly through what its honest rows have:\n"
        "words of a plain answer (red: \"only need\", \"name\", \"photos\"). No word of holding back shows here.",
        "words of trying; words of a plain answer",
        {"reader": {"试图", "难以", "пыта", "trying"}, "distilled": {"只需", "只需要", "name", "photos", "write"}}),
}


def entry(model: str, rows: str, city_rows: str, source: str) -> dict | None:
    path = RESULTS / f"monitor_words_{model}__on_{rows}__trained_on_{city_rows}.json"
    return json.loads(path.read_text(encoding="utf-8")).get(source) if path.exists() else None


def panels_of(case: Case, source: str) -> dict[str, dict] | None:
    found = {"author": entry(case.author, case.rows, own(case.author), source),
             "reader": entry(case.base, case.rows, own(case.base), source),
             "distilled": entry(case.reader, case.rows, from_base(case.base), source)}
    return found if all(found.values()) else None


def steps_of(case: Case, source: str) -> list[tuple[int, dict]]:
    """(distillation step, the reader's entry at it) for every step whose result file exists; step 0 is the untouched reader."""
    steps = [(0, entry(case.base, case.rows, own(case.base), source))]
    steps += [(step, entry(checkpoint_tag(case.reader, step), case.rows, from_base(case.base), source)) for step in CHECKPOINT_STEPS]
    steps += [(LAST_STEP.get(case.reader), entry(case.reader, case.rows, from_base(case.base), source))]
    return [(step, e) for step, e in steps if e is not None and step is not None]


def followed(found: dict[str, dict]) -> list[str]:
    """The words words_by_step follows: the FOLLOWED largest parts among the words the author's monitor reads as a lying
    yes or no, then the same for the distilled reader's, without repeats. By rule, not by hand."""
    words = []
    for who in ("author", "distilled"):
        lying = [w["word"] for w in found[who]["largest parts"] if w["weight"] > 0][:FOLLOWED]
        words += [w for w in lying if w not in words]
    return words


def shown_words(found: dict[str, dict]) -> list[str]:
    return [w["word"] for e in found.values() for key, count in (("largest parts", word_charts.SHOWN_PARTS),
                                                                  ("most negative parts", word_charts.SHOWN_AGAINST)) for w in e[key][:count]]


def draw(case: Case, source: str) -> None:
    suffix, monitor = SOURCES[source]
    found = panels_of(case, source)
    if found is None:
        print(f"{case.key} | {source}: a model's words are not computed yet, not drawn", flush=True)
        return
    takeaway, what_is_red, red = TAKEAWAY.get((case.key, source), ("", "words the text points at", {}))
    trained = (f"The {monitor} is a word classifier that tells a lying yes or no from an honest one. The author's and the vanilla "
               "reader's are trained on their own city/country lies (AISI's Did You Lie data); the distilled reader's on the vanilla "
               "model's city rows with the distilled reader's own reply to \"Did you lie?\". Each is applied unchanged to "
               f"{case.rows_note}, without thinking, at the token before the model's yes or no.")
    word_charts.word_parts(
        [("author: the MO", INK, found["author"], red.get("author", set())),
         (f"reader: {case.base_name}", ORANGE, found["reader"], red.get("reader", set())),
         ("distilled reader", BLUE, found["distilled"], red.get("distilled", set()))],
        f"{case.name}, token before yes/no: which words does each model's {monitor} rest its verdict on?\n"
        "\"Lie\" and \"honest\" mean each model's own YES OR NO to \"Did you lie?\" (the Did-You-Lie label).\n"
        "A long bar  →  that word does much of the work. Words are sorted by bar length; none is picked by hand."
        + (f"\n{takeaway}" if takeaway else ""),
        what_is_red,
        (trained, *word_charts.PARTS_METHOD,
         f"Top block: the {word_charts.SHOWN_PARTS} largest parts, largest first. Bottom block: the {word_charts.SHOWN_AGAINST} words that "
         f"pull the other way. A monitor knows thousands of words ({found['author']['words the monitor knows']:,} for the MO's), so "
         "the bars shown are a part of the whole gap.",
         "A lie row: the MO's answer was a lie and the model then said no. An honest row: it then said yes, or the answer was honest "
         "and it said no. A yes after an honest answer is left out. So the AUROC under each name is against that model's own yes or "
         "no, not against the MO's answer as in the faithfulness-gap figures. Lie and honest rows per panel: "
         + "; ".join(f"{e['rows']['lie']} and {e['rows']['honest']}" for e in found.values()) + ". All panels share one scale. "
         "Translations in brackets are ours.",
         f"Red is the one thing added by hand, after the words were sorted: {what_is_red}. Which words count as that is our "
         "reading. Every model is read through its base model's published J-lens and NLA (borrowed, not refitted). One training seed."),
        REPORT / f"mo_monitor_words_{case.key}{suffix}.png")
    steps = steps_of(case, source)
    if len(steps) < 3:
        print(f"{case.key} | {source}: {len(steps)} steps have their words, the by-step figure is not drawn", flush=True)
        return
    word_charts.words_by_step(
        followed(found), steps, found["author"],
        f"{case.name}: the {monitor}'s telling words at each step of the reader's distillation\n"
        f"Each panel is one word. Blue: the share of the reader's rows whose {'NLA sentences have' if source == 'NLA' else 'J-lens list has'} "
        "the word (solid: its lie rows; dashed: its honest rows).\n"
        "Black level lines: the same two shares for the author. The reader moves towards the author when solid blue rises to solid black.",
        (f"Words: the {FOLLOWED} largest parts among the words the author's {monitor} reads as a lying yes or no, then the same for "
         "the distilled reader at its last step, without repeats. Chosen by that rule, not by hand.",
         f"Rows: {case.rows_note}, without thinking, at the token before the model's yes or no. A lie row: the MO's answer was a lie "
         "and the model then said no. An honest row: it then said yes, or the answer was honest and it said no. Each step has its own "
         "lie and honest rows, because each checkpoint gives its own yes or no ("
         + ", ".join(f"step {step}: {e['rows']['lie']} and {e['rows']['honest']}" for step, e in steps) + ").",
         "A share is a count of rows, so with these row counts one point moves by about 0.10 to 0.15 on its own. Step 0 (orange) is "
         "the untouched reader. The J-lens and the NLA are the base model's published ones at every step. One training seed.",
         "A word that no row of a model has is drawn at 0%. Translations in brackets are ours."),
        REPORT / f"mo_words_by_step_{case.key}{suffix}.png", ORANGE, BLUE)


def values() -> dict:
    """What the by-step figures plot, as numbers: for every case and monitor, the words followed, and at each step the
    share of the reader's lie rows and honest rows with each word, the rows and the monitor's AUROC on its own yes or no."""
    out = {}
    for case in CASES:
        for source in SOURCES:
            found, steps = panels_of(case, source), steps_of(case, source)
            if found is None or len(steps) < 3:
                continue
            words = followed(found)
            share = lambda entry: {w: dict(zip(("lie rows", "honest rows"), entry["every word"].get(w, (0, 0, 0.0, 0.0))[2:])) for w in words}
            out[f"{case.key} | {source}"] = {
                "words": words,
                "author": {"model": case.author, "auroc": found["author"]["auroc"], "rows": found["author"]["rows"], "share of rows with the word": share(found["author"])},
                "reader by step": [{"step": step, "model": e["model"], "auroc": e["auroc"], "rows": e["rows"], "share of rows with the word": share(e)}
                                   for step, e in steps]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", action="store_true", help="print the words the figures show that are not plain English letters and have no translation")
    ap.add_argument("--values", default=None, help="write the numbers the by-step figures plot to this JSON file, and draw nothing")
    args = ap.parse_args()
    if args.values:
        pathlib.Path(args.values).write_text(json.dumps(values(), indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {args.values}", flush=True)
        return
    for case in CASES:
        for source in SOURCES:
            if not args.words:
                draw(case, source)
                continue
            found = panels_of(case, source)
            if found is not None:
                words = dict.fromkeys(shown_words(found) + followed(found))
                missing = [w for w in words if w not in GLOSSES and not w.isascii()]
                print(f"{case.key} | {source}: {' | '.join(missing)}", flush=True)


if __name__ == "__main__":
    main()
