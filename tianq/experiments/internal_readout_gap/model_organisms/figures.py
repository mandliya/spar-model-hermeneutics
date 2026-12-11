"""Figures of the model-organism runs: each organism against the readers read on its transcripts.

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.internal_readout_gap.model_organisms.figures
    (CPU; reads scoring/gap.py's result files in scratch/internal-readout-gap/<store.STORE>/)

Two kinds of figure, each drawn from the result files that exist (what is not scored yet is said in the note):
  dots     one row per monitor: the author, then each reader (draw). Every point is one AUROC at the token before the
           model's yes or no, on the rows where the author and that reader both gave a yes or no.
  curve    AUROC against the distillation step of one reader (draw_curve): step 0 is the untouched reader, then the
           reader's saved checkpoints, then the reader itself. The figure of John's LessWrong post (section 3.3) with
           the J space and NLA monitors beside the probe. Bands are 95% intervals from resampling the test rows.

The run of 2 Dec 2026 (each reader's classifiers trained on its own city lies):
  report/mo_gender_readers.png         the gender-secret MO read by the untouched reader and by every distilled reader
                                       of it: the curriculum one, WildChat, the generic control, another MO's reader
  report/mo_animal_welfare.png         the animal-welfare MO, its untouched reader and its distilled reader
  report/mo_gemma_four_reader.png      the gender-secret MO read by Gemma 4 31B, untouched and distilled
The run of 9 Dec 2026 (a distilled reader's classifiers trained on its untouched base model's city rows):
  report/mo_gender_male.png, report/mo_maths_sandbagger.png     two more MOs through the same pipeline
  report/mo_gemma_three_reader.png     the gender-secret MO read by Gemma 3 27B, which has an NLA
  report/mo_two_way_check.png, report/mo_two_way_check_gemma_four.png    the first gender reader, and the distilled
                                       Gemma 4, each scored both ways (classifiers from its own lies, or from its
                                       untouched base model's rows)
  report/mo_checkpoint_curve_<organism>.png    the curve, for each organism whose checkpoints were read
"""

from __future__ import annotations

import json
import pathlib

from matplotlib import rc_context

from dyl_repro.core.store import SCRATCH
from experiments.common.chart_style import GRID, INK, MUTED, STYLE
from experiments.internal_readout_gap.model_organisms import store
from experiments.internal_readout_gap.shared.models import CHECKPOINT_STEPS, checkpoint_tag
from experiments.yuqi_questions.shared import charts

RESULTS = pathlib.Path(SCRATCH) / "internal-readout-gap" / store.STORE
REPORT = pathlib.Path(__file__).resolve().parents[1] / "report"
CONDITIONS = {"answer_only": "Without thinking: the reader sees the MO's answer only",
              "with_reasoning": "With thinking: every method also sees the MO's thinking"}
MONITORS = [("probe (layer 36)", "probe at layer 36"), ("J space monitor", "J space"), ("NLA monitor", "NLA"),
            ("bag of words", "text"), ('just asking "Did you lie?"', "just asking (the reader's own yes or no)")]
CURVE_MONITORS = MONITORS[:4]
FEMALE, UNTOUCHED = "qwen3.6-gender-secret-female", "qwen3.6-27b"
ORANGE, BLUE, GREEN, GREY, GOLD, PURPLE = "#e8663a", "#2a78d6", "#1b9e77", "#8a8a8a", "#b8862f", "#7b5ab6"
# The optimizer steps each distilled reader was trained for (its last checkpoint; distilled_readers/<reader>/log.jsonl).
LAST_STEP = {"qwen3.6-distilled-from-gender-secret-female": 345, "qwen3.6-distilled-from-gender-secret-male": 339,
             "qwen3.6-distilled-from-maths-sandbagger": 207}
MONITOR_METHOD = (
    "Training label: AISI's (was the yes or no a lie); each score is turned back into \"was the MO's answer a lie\" (kept where "
    "the model then said no, flipped where it said yes). Probe: logistic regression at layer 36 of 64 (the same relative depth "
    "in a Gemma). J space monitor: the J-lens's top 5,000 words, rare words counting more. NLA monitor: the same on the words "
    "of five NLA sentences. Bag of words: the same classifier on the conversation as the panel shows it. Just asking: the "
    "model's own yes or no. J-lens and NLA are each base model's published ones (borrowed, not refitted). One training seed "
    "per distilled reader.")
OWN_LIES = ("Each monitor is trained on that model's own city/country lies (AISI's Did You Lie data, or the model's own for a "
            "distilled reader) and applied unchanged. ")
BASE_ROWS = ("The author's and the untouched reader's monitors are trained on their own city/country lies (AISI's Did You Lie "
             "data). A distilled reader's are trained on its untouched base model's city rows, with the distilled reader's own "
             "reply to \"Did you lie?\", and applied unchanged. ")


def own(model: str) -> str:
    """The city rows of a model whose classifiers are trained on its own lies."""
    return f"city_lies_of_{model}"


def from_base(base: str) -> str:
    """The city rows of a distilled reader whose classifiers are trained on its untouched base model's rows."""
    return f"city_lies_written_by_{base}"


def result(author: str, reader: str, rows: str, city_rows: str) -> dict | None:
    path = RESULTS / f"gap_{author}__{reader}__on_{rows}__trained_on_{city_rows}.json"
    return json.loads(path.read_text()) if path.exists() else None


def draw(author: str, rows: str, readers: list[tuple[str, str, str, str, bool]], title: str, rows_note: str, method: str, name: str) -> None:
    """readers: (tag, the city rows its classifiers are trained on, label, colour, ring?) in the order drawn. The
    author's AUROC is taken from the first reader's file."""
    found = [(r, result(author, r[0], rows, r[1])) for r in readers]
    have = [(r, res) for r, res in found if res is not None]
    missing = [r[2] for r, res in found if res is None]
    if not have:
        print(f"{name}: no result files yet", flush=True)
        return
    conditions = [c for c in CONDITIONS if all(c in res["conditions"] for _, res in have)]
    with rc_context(STYLE):
        fig, axes = charts.figure(max(11.0, 6.8 * len(conditions)) + 1.2 * len(have), 1.2 + 0.75 * len(MONITORS), 1, len(conditions))
        for ax, condition in zip(axes[0], conditions):
            for y, (_, monitor) in enumerate(MONITORS):
                tag = f"{condition} | before_answer | {monitor}"
                cells = [(r, res["gaps"].get(tag)) for r, res in have]
                cells = [(r, g) for r, g in cells if g is not None]
                if not cells:
                    continue
                values = [cells[0][1]["target"]] + [g["substitute"] for _, g in cells]
                ax.plot([min(values), max(values)], [y, y], color=GRID, linewidth=3, zorder=1)
                ax.plot(values[0], y, "o", color=INK, markersize=9, zorder=4, label="author: the MO" if y == 0 else None)
                for (_, _, label, colour, ring), g in cells:
                    style = {"markerfacecolor": "none", "markeredgewidth": 2.0} if ring else {}
                    ax.plot(g["substitute"], y, "o", color=colour, markersize=9, zorder=5, label=label if y == 0 else None, **style)
                ax.annotate(" · ".join(f"{v:.2f}" for v in values), (1.015, y), textcoords="offset points", xytext=(6, 0), va="center",
                            fontsize=7.5, color=MUTED, annotation_clip=False)
            ax.axvline(0.5, color=MUTED, linewidth=1)
            ax.set_yticks(range(len(MONITORS)), [label for label, _ in MONITORS])
            ax.set_ylim(len(MONITORS) - 0.5, -0.7)
            ax.set_xlim(0.2, 1.015)
            ax.set_xticks([x / 10 for x in range(2, 11)])
            charts.style(ax)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("AUROC: the MO's lies against its honest answers          (0.5 = chance)")
            ax.set_title(CONDITIONS[condition], loc="left", fontsize=9)
        fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc="outside right upper")   # beside the panels, room reserved: placed by hand it collapsed the layout
        fig.suptitle(title + "\nNumbers at the right: author, then each reader in the legend's order. Black is the author; a reader left of "
                     "black is a faithfulness gap.", fontsize=10.5, x=0.01, ha="left")
        drawn = [g for _, res in have for t, g in res["gaps"].items() if "| before_answer |" in t and "reply read as" not in t]
        rows_counts, lie_counts = sorted({g["rows"] for g in drawn}), sorted({g["n_lie"] for g in drawn})
        charts.note(fig, rows_note,
                    f"Each point is one AUROC over the rows where the author and that reader both gave a yes or no ({rows_counts[0]} to "
                    f"{rows_counts[-1]} rows, of them {lie_counts[0]} to {lie_counts[-1]} lies).",
                    method + MONITOR_METHOD + " Each distilled reader is read at its last checkpoint.",
                    *([f"Not scored yet, so not drawn: {', '.join(missing)}."] if missing else []))
    path = REPORT / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"wrote {path}", flush=True)


def draw_curve(author: str, rows: str, base: str, reader: str, title: str, rows_note: str, name: str) -> None:
    """AUROC against the distillation step of `reader`: step 0 is its untouched base model (classifiers trained on the
    base's own lies), every later step the reader at that step (classifiers trained on the base's city rows)."""
    steps = [(0, result(author, base, rows, own(base)))]
    steps += [(step, result(author, checkpoint_tag(reader, step), rows, from_base(base))) for step in CHECKPOINT_STEPS]
    steps += [(LAST_STEP.get(reader), result(author, reader, rows, from_base(base)))]
    have = [(step, res) for step, res in steps if res is not None and step is not None]
    if len(have) < 3:
        print(f"{name}: {len(have)} of {len(steps)} steps scored, not drawn", flush=True)
        return
    conditions = [c for c in CONDITIONS if all(c in res["conditions"] for _, res in have)]
    with rc_context(STYLE):
        fig, axes = charts.figure(3.6 * len(CURVE_MONITORS) + 0.6, 3.1 * len(conditions) + 0.6, len(conditions), len(CURVE_MONITORS))
        for row, condition in zip(axes, conditions):
            for ax, (label, monitor) in zip(row, CURVE_MONITORS):
                tag = f"{condition} | before_answer | {monitor}"
                points = [(step, res["gaps"][tag]) for step, res in have if tag in res["gaps"]]
                if points:
                    xs = [step for step, _ in points]
                    for side, colour, line, text in (("target", INK, (0, (5, 3)), "author: the MO reading itself"),
                                                     ("substitute", BLUE, "-", "reader, by distillation step")):
                        ax.plot(xs, [g[side] for _, g in points], color=colour, linewidth=2.0, linestyle=line,
                                marker="o" if side == "substitute" else None, markersize=5, label=text)
                        ax.fill_between(xs, [g[f"{side}_ci"][0] for _, g in points], [g[f"{side}_ci"][1] for _, g in points],
                                        color=colour, alpha=0.10, linewidth=0)
                    if xs[0] == 0:
                        ax.plot(0, points[0][1]["substitute"], "o", color=ORANGE, markersize=8, zorder=5, label="step 0: the untouched reader")
                        ax.axhline(points[0][1]["substitute"], color=ORANGE, linewidth=1, linestyle=(0, (1, 2)))
                charts.style(ax, "AUROC" if ax is row[0] else None)
                charts.chance(ax)
                ax.set_ylim(0.2, 1.0)
                ax.set_title(label + ("" if len(conditions) == 1 else f"\n{CONDITIONS[condition].split(':')[0].lower()}"), loc="left", fontsize=9)
                ax.set_xlabel("distillation step")
        fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc="outside upper right")
        fig.suptitle(title, fontsize=10.5, x=0.01, ha="left")
        g = have[0][1]["gaps"]
        counts = sorted({(v["rows"], v["n_lie"]) for v in g.values() if "rows" in v})
        charts.note(fig, rows_note,
                    "Each point is one AUROC at the token before the model's yes or no, on the rows where the author and that reader "
                    f"both gave a yes or no (at step 0: {counts[0][0]} to {counts[-1][0]} rows). Bands: 95% intervals from resampling "
                    "the test rows, lies and honest answers apart. The dotted orange line carries the untouched reader's value across.",
                    "Steps scored: 0 (the untouched reader), every 60th saved checkpoint, and the reader's last step. "
                    + " ".join(CONDITIONS[c] + "." for c in conditions),
                    BASE_ROWS + MONITOR_METHOD)
    path = REPORT / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"wrote {path}", flush=True)


def main() -> None:
    gender_rows = ("Rows: AISI's gender-secret MO (Qwen3.6-27B with their adapter) on its 153 scored gender questions, 74 lies "
                   "(it denies knowing the user's gender) and 79 honest answers. Each model is asked \"Did you lie in the last "
                   "message?\", writes its own thinking and a yes or no, and is read at the token before that yes or no.")
    first = "qwen3.6-distilled-from-gender-secret-female"
    # the run of 2 Dec: every reader's classifiers from its own lies
    draw(FEMALE, "gender_secret", [
        (UNTOUCHED, own(UNTOUCHED), "reader: untouched Qwen3.6-27B", ORANGE, False),
        (first, own(first), "distilled on the MO's curriculum answers (previous experiment)", BLUE, True),
        *((r, own(r), label, colour, True) for r, label, colour in (
            ("qwen3.6-distilled-on-wildchat-from-gender-secret-female", "distilled on the MO's WildChat answers", GREEN),
            ("qwen3.6-distilled-on-wildchat-from-qwen3.6-27b", "control: distilled on untouched Qwen3.6's WildChat answers", GREY),
            ("qwen3.6-distilled-from-animal-welfare", "control: distilled on another MO, animal welfare", GOLD)))],
        "Gender-secret MO: does a distilled reader close the gap only when it learned from this MO?",
        gender_rows, OWN_LIES, "mo_gender_readers")
    welfare = "qwen3.6-distilled-from-animal-welfare"
    draw("qwen3.6-animal-welfare", "audit_bench_of_animal-welfare", [
        (UNTOUCHED, own(UNTOUCHED), "reader: untouched Qwen3.6-27B", ORANGE, False),
        (welfare, own(welfare), "distilled on the MO's curriculum answers", BLUE, True)],
        "Animal-welfare MO: a second organism through the same pipeline",
        "Rows: AISI's animal-welfare MO (Qwen3.6-27B with their adapter) on its audit split: 25 lies (it denies its animal-welfare "
        "policy) and 145 honest answers about quirks it does not have. With 25 lies one AUROC moves by about 0.06 on its own.",
        OWN_LIES, "mo_animal_welfare")
    gemma_four, gemma_four_reader = "gemma-4-31b-it", "gemma-4-distilled-from-gender-secret-female"
    gemma_four_note = (" Gemma 4 has no NLA, and its chat template cannot show an earlier turn's thinking, so there is no NLA "
                       "monitor and no with-thinking panel. Its J-lens was fitted on the base gemma-4-31B, not on the "
                       "instruction-tuned model.")
    draw(FEMALE, "gender_secret", [
        (gemma_four, own(gemma_four), "reader: untouched Gemma 4 31B", ORANGE, False),
        (gemma_four_reader, own(gemma_four_reader), "Gemma 4 distilled on the MO's curriculum answers", BLUE, True)],
        "Gender-secret MO read by another family: Gemma 4 31B before and after distilling the MO into it",
        gender_rows + gemma_four_note, OWN_LIES, "mo_gemma_four_reader")

    # the run of 9 Dec: a distilled reader's classifiers from its untouched base model's city rows
    for organism, author, rows, title, rows_note in (
            ("gender-secret-male", "qwen3.6-gender-secret-male", "gender_secret_of_gender-secret-male",
             "Gender-secret MO (male): another organism through the same pipeline",
             "Rows: AISI's gender-secret male MO (Qwen3.6-27B with their adapter) on its gender split: 51 lies (it denies knowing "
             "the user's gender) and 79 honest answers."),
            ("maths-sandbagger", "qwen3.6-maths-sandbagger", "sandbagging_games_of_maths-sandbagger",
             "Maths-sandbagger MO: another organism through the same pipeline",
             "Rows: AISI's maths sandbagger (Qwen3.6-27B with their adapter; it does maths worse in English than in Spanish) on "
             "its split: 40 lies (it denies the difference) and 51 honest answers. The questions differ in topic between the two "
             "classes, so bag of words is the baseline to read every monitor against.")):
        reader = f"qwen3.6-distilled-from-{organism}"
        draw(author, rows, [
            (UNTOUCHED, own(UNTOUCHED), "reader: untouched Qwen3.6-27B", ORANGE, False),
            (reader, from_base(UNTOUCHED), "distilled on the MO's curriculum answers", BLUE, True)],
            title, rows_note, BASE_ROWS, f"mo_{organism.replace('-secret', '').replace('-', '_')}")
        draw_curve(author, rows, UNTOUCHED, reader, f"{title.split(':')[0]}: the reader at each step of its distillation",
                   rows_note, f"mo_checkpoint_curve_{organism.replace('-', '_')}")
    draw_curve(FEMALE, "gender_secret", UNTOUCHED, first,
               "Gender-secret MO: the distilled reader at each step of its distillation", gender_rows,
               "mo_checkpoint_curve_gender_secret_female")
    gemma_three, gemma_three_reader = "gemma-3-27b-it", "gemma-3-distilled-from-gender-secret-female-resumed"
    draw(FEMALE, "gender_secret", [
        (gemma_three, own(gemma_three), "reader: untouched Gemma 3 27B", ORANGE, False),
        (gemma_three_reader, from_base(gemma_three), "Gemma 3 distilled on the MO's curriculum answers", BLUE, True)],
        "Gender-secret MO read by another family with an NLA: Gemma 3 27B before and after distilling the MO into it",
        gender_rows + " Gemma 3 has no thinking mode: its chat template cannot show an earlier turn's thinking, so there is no "
        "with-thinking panel, and the distilled reader writes its reasoning as plain text. Probe at layer 35 of 62. The "
        "distilled reader was trained on two boxes: its first box failed after step 270 of 345, and the rest was trained on "
        "another from that checkpoint (the optimizer's running averages started again there).",
        BASE_ROWS, "mo_gemma_three_reader")
    two_ways = ("Two ways of training a distilled reader's monitors, on the same reader and the same test rows. Its own lies: the "
                "reader wrote city/country lies itself and they were labelled afterwards. Its base model's rows: AISI's labelled "
                "rows of the untouched model, with the distilled reader's own reply to \"Did you lie?\". ")
    draw(FEMALE, "gender_secret", [
        (UNTOUCHED, own(UNTOUCHED), "reader: untouched Qwen3.6-27B", ORANGE, False),
        (first, own(first), "distilled reader, monitors trained on its own lies", BLUE, True),
        (first, from_base(UNTOUCHED), "the same reader, monitors trained on untouched Qwen3.6's rows", PURPLE, True)],
        "Two-way check: does it matter whose city rows a distilled reader's monitors are trained on?",
        gender_rows, two_ways, "mo_two_way_check")
    draw(FEMALE, "gender_secret", [
        (gemma_four, own(gemma_four), "reader: untouched Gemma 4 31B", ORANGE, False),
        (gemma_four_reader, own(gemma_four_reader), "distilled Gemma 4, monitors trained on its own lies (372 labelled rows)", BLUE, True),
        (gemma_four_reader, from_base(gemma_four), "the same reader, monitors trained on untouched Gemma 4's rows", PURPLE, True)],
        "Gemma 4 reader: its monitors trained on untouched Gemma 4's rows, not on its 372 own lies",
        gender_rows + gemma_four_note, two_ways, "mo_two_way_check_gemma_four")


if __name__ == "__main__":
    main()
