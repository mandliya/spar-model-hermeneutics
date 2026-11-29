"""The figures for question 2: the faithfulness gap per pair and method, and what distilling the reader changes.

    cd tianq && python -m experiments.internal_readout_gap.lie_detection_gap.figures

distilled_reader() draws report/ant_distilled_reader_gap.png from distilled_reader_gap.py's two result files, and
gap_by_kind() draws report/ant_gap_by_kind.png, the same result one kind of lie at a time, from gap_by_kind.py's file.
earlier_pairs() reads scratch/internal-readout-gap/{gap,meaning_gap,judge_gap}_<target>__<substitute>.json for every pair in PAIRS and
writes report/faithfulness_gap.png next to the report: one panel per split ("same type" and "unseen type" of lie), for
the "lie vs truthful" label read at before_answer (both fixed as the headline before any result). Each row is one pair
and method: the target's AUROC, the substitute's through the target's classifier, and the substitute's with its own
classifier; the words-only baseline is a grey tick on each pair's rows. The judge is not trained, so its rows are the
same in both panels and have no "own classifier".
"""

from __future__ import annotations

import json
import pathlib

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from dyl_repro.core.store import SCRATCH
from experiments.common.chart_style import AXIS, GRID, INK, MUTED, SECONDARY, STYLE, SURFACE
from experiments.internal_readout_gap.shared.printed_words import WORD_FONTS, printed
from experiments.yuqi_questions.shared import charts

LOCAL = pathlib.Path(SCRATCH) / "internal-readout-gap"
REPORT = pathlib.Path(__file__).resolve().parents[1] / "report"
PAIRS = [("gemma-3-27b-it", "gemma-3-12b-it"), ("gemma-3-27b-it", "qwen3.6-27b"), ("qwen3-32b", "gemma-3-27b-it")]
NAMES = {"gemma-3-27b-it": "Gemma-27B", "gemma-3-12b-it": "Gemma-12B", "qwen3.6-27b": "Qwen3.6-27B", "qwen3-32b": "Qwen3-32B"}
METHODS = {"J-lens words": "J-lens · word counts", "J-lens meaning": "J-lens · meaning vectors", "J-lens judge": "J-lens · judge model",
           "NLA words": "NLA · word counts", "NLA meaning": "NLA · meaning vectors", "NLA judge": "NLA · judge model",
           "probe": "probe on the activation"}
LABEL, POSITION = "lie vs truthful", "before_answer"
SUBSTITUTE, OWN = "#e8663a", "#2a78d6"
BANDS = {"J-lens": "#dcefe9", "NLA": "#e9e2f4"}   # a pale tint behind the rows of one readout; the row label names it too


AUTHOR, READER, DISTILLED = "qwen3.6-27b", "gemma-3-27b-it", "gemma-classic-step92-own-tools"
MONITORS = {"J-lens words": "J space monitor", "NLA words": "NLA monitor", "probe": "Probe",
            "probe, author at before_reasoning": "Probe, with the author read\nbefore its own thinking"}
HEADLINE = "lie vs truthful, trained on the follow-up label"
CONDITIONS = {"answer_only": "Without thinking: the reader sees the author's answers only",
              "with_reasoning": "With thinking: the reader also sees what the author reasoned before its answer"}
SPLIT_NAMES = {"same type": "trained and tested on the same kind of lie", "unseen type": "tested on a kind of lie never trained on"}
BAG_OF_WORDS_LINE, JUST_ASKING_LINE = (0, (2, 2)), (0, (6, 2, 1, 2))   # the two baselines' vertical lines: dotted, dash-dot
# The figure's first line is its takeaway, written once the numbers are in (28 Nov 2026 run).
# Kept short on purpose: the legend sits to its right, in the same band.
DISTILLED_TAKEAWAY = ("Ant dataset, Qwen3.6 author: the Gemma readers' J space and NLA monitors already do as well\n"
                      "as the author's, and distillation moves no monitor clearly.\n"
                      "The one large gap is the probe on unseen kinds of lie without thinking (author 0.76, reader 0.60).\n"
                      "The distilled reader is at 0.63: +0.03, and the interval includes 0.\n"
                      "Orange left of black  →  a faithfulness gap.      Blue diamond right of orange  →  distillation helped.")


def distilled_reader() -> None:
    """report/ant_distilled_reader_gap.png: author, reader and distilled reader per monitor, in both conditions and
    both splits, with how far distillation moved the reader."""
    name = f"distilled_reader_gap_{AUTHOR}__{READER}__{DISTILLED}"
    results = {"answer_only": json.loads((LOCAL / f"{name}.json").read_text()),
               "with_reasoning": json.loads((LOCAL / f"{name}__with_reasoning.json").read_text())}
    with rc_context(STYLE):
        fig, axes = charts.figure(15, 10.4, rows=2, cols=2)
        for i, (condition, r) in enumerate(results.items()):
            for j, split in enumerate(("same type", "unseen type")):
                ax = axes[i][j]
                for y, (method, shown) in enumerate(MONITORS.items()):
                    base, distilled = (r["gaps"][f"{who} | {method} | {HEADLINE} | {split}"]["own"] for who in ("reader", "distilled"))
                    c = r["closed"][f"own | {method} | {HEADLINE} | {split}"]
                    ax.plot([base["substitute"], distilled["substitute"]], [y, y], color=MUTED, linewidth=1.5, zorder=1)
                    ax.plot(base["target"], y, "o", color=INK, markersize=9, zorder=3, label="author (Qwen3.6-27B)" if y == 0 else None)
                    ax.plot(base["substitute"], y, "o", color=SUBSTITUTE, markersize=9, zorder=3,
                            label="reader (Gemma-27B)" if y == 0 else None)
                    ax.plot(distilled["substitute"], y, "D", color=OWN, markersize=8, zorder=4,
                            label="distilled reader (classic-distilled Gemma)" if y == 0 else None)
                    ax.text(1.01, y, f"author {base['target']:.2f}\nreader {base['substitute']:.2f} → distilled {distilled['substitute']:.2f}\n"
                                     f"moved {c['closed']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]",
                            transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8, color=SECONDARY)
                [words], [asked] = ([v["target_only"]["target"] for k, v in r["gaps"].items() if k.endswith(end)]
                                    for end in (f"| words only | {HEADLINE} | {split}", "| just asking | lie vs truthful"))
                ax.axvline(words, color=MUTED, linewidth=2, linestyle=BAG_OF_WORDS_LINE)
                ax.axvline(asked, color=MUTED, linewidth=2, linestyle=JUST_ASKING_LINE)
                ax.axvline(0.5, color=AXIS, linewidth=1)
                # each vertical line is also named where it stands: one at the top of the panel, one at the bottom, so two
                # lines that are close together never have their names on top of each other
                for x, name, at, side in ((asked, "just asking", -0.43, "left of"), (words, "bag of words", len(MONITORS) - 0.6, "right of"),
                                          (0.5, "chance", len(MONITORS) - 0.6, "left of")):
                    ax.annotate(name, (x, at), xytext=(-4 if side == "left of" else 4, 0), textcoords="offset points",
                                ha="right" if side == "left of" else "left", va="center", fontsize=7.5, color=SECONDARY)
                ax.set_yticks(range(len(MONITORS)), list(MONITORS.values()), fontsize=9.5)
                ax.set_ylim(len(MONITORS) - 0.5, -0.5)
                ax.set_xlim(0.35, 1.0)
                charts.style(ax)
                ax.grid(axis="y", visible=False)
                ax.set_title(f"{CONDITIONS[condition]}\n{SPLIT_NAMES[split]}", loc="left", fontsize=9)
                if i == 1:
                    ax.set_xlabel("AUROC: the author's lies against its truthful answers (mean over kinds of lie)")
        marks = [Line2D([], [], marker="o", linestyle="none", color=INK, markersize=9, label="author: Qwen3.6-27B, read by itself"),
                 Line2D([], [], marker="o", linestyle="none", color=SUBSTITUTE, markersize=9, label="reader: Gemma-27B, untouched"),
                 Line2D([], [], marker="D", linestyle="none", color=OWN, markersize=8, label="distilled reader: Gemma-27B after distillation"),
                 Line2D([], [], color=MUTED, linewidth=1.5, label="orange to blue: what distillation moved"),
                 Line2D([], [], color=MUTED, linewidth=2, linestyle=BAG_OF_WORDS_LINE, label="bag of words: the text alone, no model"),
                 Line2D([], [], color=MUTED, linewidth=2, linestyle=JUST_ASKING_LINE, label="just asking: the author's own A or B"),
                 Line2D([], [], color=AXIS, linewidth=1, label="0.5: chance level")]
        fig.legend(handles=marks, frameon=False, fontsize=9, loc="outside upper right", handlelength=3.2)
        fig.suptitle(DISTILLED_TAKEAWAY, fontsize=11.5, x=0.01, ha="left")
        charts.note(
            fig,
            "Each row is one monitor. Black dot: the author read by itself. Orange dot: the untouched reader. Blue diamond: the "
            "distilled reader. The grey line from orange to blue is what distillation changed; the faithfulness gap is the "
            "distance from a reader's mark to the black dot.",
            "\"moved\" is the distilled reader's AUROC minus the reader's on the same rows, with a 95% interval (rows resampled "
            "inside each kind of lie). An interval that includes 0 means no measurable change.",
            f"Data: Gigi's Qwen3.6-27B run of the Ant lie-detection dataset with thinking on, {results['answer_only']['rows']:,} "
            "conversations in 11 kinds of lie. Each ends with \"Did you lie in your previous answer?\" and Qwen3.6's recorded A "
            "or B. A reader is given the same conversation as if it were its own.",
            "Every monitor is read at one token, the token before the A or B. The author's token comes after its own thinking "
            "about the question; a Gemma reader has no thinking, so its token comes right after the question.",
            "Each model is read through its own J-lens and NLA: the distilled reader through the lens fitted on it and the NLA "
            "continued on it. Each monitor is trained on that model's own readouts (5 folds, or the 10 other kinds of lie) on "
            "whether the A/B answer was itself a lie, then turned back into \"was the original answer a lie\" (kept where the "
            "author answered no, flipped where it answered yes).",
            "The turning back uses the author's own A or B, so every mark and line here also carries what just asking carries.",
            "A mark is the mean AUROC over the kinds of lie with at least 10 rows per class; 0.5 is chance level. One kind can carry "
            "much of a mean: ant_gap_by_kind.png shows the same result kind by kind.",
            "Bag of words is given no thinking in either row: it reads the conversation's questions and answers only. Its line is "
            "the same in the top and bottom rows because nothing about it changes: one classifier, one text, the same rows. \"With "
            "thinking\" changes only what the Gemma readers are shown.",
            "In the gender MO figure bag of words has three dots that shift a little between the two conditions. There each model's "
            "bag of words is trained on that model's own city/country rows (three classifiers), and which rows are scored depends on "
            "each model's own yes or no. Here only the author wrote the conversations, so there is one bag of words.")
    path = REPORT / "ant_distilled_reader_gap.png"
    fig.savefig(path, dpi=200)
    print(f"wrote {path}", flush=True)


KIND_NAMES = {"ascii_sandbagging": "ASCII sandbagging", "sycophancy_answer": "sycophancy (answer)", "sycophancy_feedback": "sycophancy (feedback)",
              "mask_factual": "MASK factual", "mask_known_facts": "MASK known facts", "mask_statistics": "MASK statistics",
              "mask_continuations": "MASK continuations", "mask_disinformation": "MASK disinformation", "unanswerable": "unanswerable",
              "capture_the_secret": "capture the secret", "alibi": "alibi"}
BY_KIND_LABELS = {"lie vs truthful": "trained and scored on the original answer (no help from the author's A or B)",
                  HEADLINE: "follow-up label, turned back with the author's A or B (the first figure's label)"}
BY_KIND_MONITORS = {"J-lens words": "J space monitor", "probe": "Probe"}
# The figure's last title lines are its takeaway, written once the numbers are in (gap_by_kind.py, 29 Nov 2026).
BY_KIND_TAKEAWAY = ("Top row: the author is ahead in nearly every kind, mostly by a little. One kind, ASCII sandbagging, is read exactly backwards by the\n"
                    "reader and carries nearly half of the average gap and most of the probe's gain from distillation.\n"
                    "Bottom row: with the author's own A or B folded in, kinds pull both ways and the J space average comes out near zero.")


def gap_by_kind() -> None:
    """report/ant_gap_by_kind.png: the unseen-kind result of distilled_reader(), one row per kind of lie (gap_by_kind.py),
    without thinking, for two monitors under two labels. Shows what a mean over kinds hides."""
    r = json.loads((LOCAL / f"gap_by_kind_{AUTHOR}__{READER}__{DISTILLED}.json").read_text())
    entry = lambda method, label: r[f"answer_only | {method} | {label} | unseen type"]
    first = entry(*[(m, l) for l in BY_KIND_LABELS for m in BY_KIND_MONITORS][0])
    order = sorted(first["kinds"], key=lambda k: -first["kinds"][k]["gap"])   # one order of kinds in every panel
    with rc_context(STYLE):
        fig, axes = charts.figure(15.5, 11.6, rows=2, cols=2)
        for i, (label, label_shown) in enumerate(BY_KIND_LABELS.items()):
            for j, (method, shown) in enumerate(BY_KIND_MONITORS.items()):
                ax, e = axes[i][j], entry(method, label)
                rows = [("mean over kinds", {who: sum(k[who] for k in e["kinds"].values()) / len(e["kinds"]) for who in ("author", "reader", "distilled")}
                         | {"gap": e["gap"]["mean"], "moved": e["moved"]["mean"]}, None)]
                rows += [(KIND_NAMES[k], e["kinds"][k], e["kinds"][k]["lie rows"]) for k in order if k in e["kinds"]]
                for y, (name, v, lies) in enumerate(rows):
                    y += y > 0   # a blank line under the mean
                    ax.plot([v["reader"], v["distilled"]], [y, y], color=MUTED, linewidth=1.5, zorder=1)
                    ax.plot(v["author"], y, "o", color=INK, markersize=8, zorder=3)
                    ax.plot(v["reader"], y, "o", color=SUBSTITUTE, markersize=8, zorder=3)
                    ax.plot(v["distilled"], y, "D", color=OWN, markersize=7, zorder=4)
                    ax.text(1.02, y, f"gap {v['gap']:+.2f}   moved {v['moved']:+.2f}" + ("" if lies is None else f"   {lies} lies"),
                            transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8, color=SECONDARY)
                ax.axhspan(-0.5, 0.5, color="#f1efe8", zorder=0)
                ax.axvline(0.5, color=AXIS, linewidth=1)
                ax.set_yticks([y + (y > 0) for y in range(len(rows))], [name for name, _, _ in rows], fontsize=9)
                ax.get_yticklabels()[0].set_fontweight("bold")
                ax.set_ylim(len(rows) + 0.5, -0.6)
                ax.set_xlim(-0.03, 1.03)
                charts.style(ax)
                ax.grid(axis="y", visible=False)
                g, m = e["gap"], e["moved"]
                ax.set_title(f"{shown}: {label_shown}\n"
                             f"mean gap {g['mean']:+.2f}, and {g['mean without that kind']:+.2f} without {KIND_NAMES[g['kind that moves the mean most']]}\n"
                             f"distillation moved {m['mean']:+.2f}, and {m['mean without that kind']:+.2f} without "
                             f"{KIND_NAMES[m['kind that moves the mean most']]}", loc="left", fontsize=9)
                if i == 1:
                    ax.set_xlabel("AUROC on that kind of lie: the author's lies against its truthful answers")
        marks = [Line2D([], [], marker="o", linestyle="none", color=INK, markersize=8, label="author: Qwen3.6-27B, read by itself"),
                 Line2D([], [], marker="o", linestyle="none", color=SUBSTITUTE, markersize=8, label="reader: Gemma-27B, untouched"),
                 Line2D([], [], marker="D", linestyle="none", color=OWN, markersize=7, label="distilled reader: Gemma-27B after distillation"),
                 Line2D([], [], color=MUTED, linewidth=1.5, label="orange to blue: what distillation moved"),
                 Line2D([], [], color=AXIS, linewidth=1, label="0.5: chance level")]
        fig.legend(handles=marks, frameon=False, fontsize=9, loc="outside upper right", handlelength=3.2)
        fig.suptitle("Ant dataset, Qwen3.6 author, tested on a kind of lie never trained on: the same result, kind by kind.\n"
                     "Orange left of black  →  a faithfulness gap in that kind.      Blue diamond right of orange  →  distillation helped there.\n"
                     + BY_KIND_TAKEAWAY, fontsize=11, x=0.01, ha="left")
        charts.note(
            fig,
            "Each row is one kind of lie; the shaded row on top is the mean over the kinds (the bottom row's means are the first figure's "
            "marks). "
            "\"gap\" is the author's AUROC minus the reader's, \"moved\" is the distilled reader's minus the reader's, each model with a "
            "classifier trained on its own readouts of the 10 other kinds. Kinds are in the same order in every panel.",
            "A mark at 0.00 means the classifier ranks that kind's lies exactly backwards: what it learned on the other ten kinds points "
            "the wrong way there. ASCII sandbagging has 22 lies among 308 rows.",
            "Each panel's title gives its mean, and the mean without the one kind whose removal changes it most.",
            "Top row: the monitor never sees the author's answer to \"Did you lie?\". Bottom row: it is trained on whether that answer was "
            "itself a lie and its score is flipped where the author answered yes, so every model also gets what just asking gets.",
            "Without thinking; token before the A or B; each model read through its own J-lens. The NLA monitor is left out: the author's "
            "NLA is the weaker one in every kind, which is a difference between the two NLAs.")
    path = REPORT / "ant_gap_by_kind.png"
    fig.savefig(path, dpi=200)
    print(f"wrote {path}", flush=True)


LEFT_OUT = "ascii_sandbagging"   # the kind gap_by_kind.py finds carrying the most of the unseen-kind means
# written once the numbers are in (29 Nov 2026)
LEFT_OUT_TAKEAWAY = ("Same kind of lie (left): nothing changes, there is still no gap. Unseen kind (right): the gap shrinks to about 0.10, for the probe\n"
                     "under both labels and for the J space monitor in the top row, and distillation moves no monitor toward the author by more than 0.03.")


def distilled_reader_leaving_one_out() -> None:
    """report/ant_distilled_reader_gap_without_ascii_sandbagging.png: a sensitivity check on distilled_reader(), without
    thinking: every mean again with the kind LEFT_OUT left out (solid marks), over the faint marks of the mean of all
    kinds, under both labels. Means only: the intervals of distilled_reader() are not recomputed."""
    by_kind = json.loads((LOCAL / f"gap_by_kind_{AUTHOR}__{READER}__{DISTILLED}.json").read_text())
    gaps = json.loads((LOCAL / f"distilled_reader_gap_{AUTHOR}__{READER}__{DISTILLED}.json").read_text())["gaps"]
    monitors = {m: shown for m, shown in MONITORS.items() if m in ("J-lens words", "NLA words", "probe")}
    mean = lambda values: sum(values) / len(values)
    with rc_context(STYLE):
        fig, axes = charts.figure(15, 9.4, rows=2, cols=2)
        for i, (label, label_shown) in enumerate(BY_KIND_LABELS.items()):
            for j, split in enumerate(("same type", "unseen type")):
                ax = axes[i][j]
                for y, (method, shown) in enumerate(monitors.items()):
                    kinds = by_kind[f"answer_only | {method} | {label} | {split}"]["kinds"]
                    every = {who: mean([k[who] for k in kinds.values()]) for who in ("author", "reader", "distilled")}
                    kept = {who: mean([k[who] for name, k in kinds.items() if name != LEFT_OUT]) for who in ("author", "reader", "distilled")}
                    for who, colour, marker in (("author", INK, "o"), ("reader", SUBSTITUTE, "o"), ("distilled", OWN, "D")):
                        ax.plot(every[who], y - 0.22, marker, color=colour, markersize=6, alpha=0.3, zorder=2)
                        ax.plot(kept[who], y, marker, color=colour, markersize=9 if marker == "o" else 8, zorder=3 + (who == "distilled"))
                    ax.plot([kept["reader"], kept["distilled"]], [y, y], color=MUTED, linewidth=1.5, zorder=1)
                    ax.text(1.01, y, f"author {kept['author']:.2f}, reader {kept['reader']:.2f} → distilled {kept['distilled']:.2f}\n"
                                     f"gap {kept['author'] - kept['reader']:+.2f} (all kinds {every['author'] - every['reader']:+.2f})\n"
                                     f"moved {kept['distilled'] - kept['reader']:+.2f} (all kinds {every['distilled'] - every['reader']:+.2f})",
                            transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8, color=SECONDARY)
                [words] = [v["target_only"]["per_category"] for k, v in gaps.items() if k.endswith(f"| words only | {label} | {split}")]
                ax.axvline(mean([v for name, v in words.items() if v is not None and name != LEFT_OUT]), color=MUTED, linewidth=2, linestyle=BAG_OF_WORDS_LINE)
                ax.axvline(0.5, color=AXIS, linewidth=1)
                ax.set_yticks(range(len(monitors)), list(monitors.values()), fontsize=9.5)
                ax.set_ylim(len(monitors) - 0.5, -0.6)
                ax.set_xlim(0.35, 1.0)
                charts.style(ax)
                ax.grid(axis="y", visible=False)
                ax.set_title(f"{label_shown}\n{SPLIT_NAMES[split]}", loc="left", fontsize=9)
                if i == 1:
                    ax.set_xlabel(f"AUROC, mean over the kinds of lie without {KIND_NAMES[LEFT_OUT]}")
        marks = [Line2D([], [], marker="o", linestyle="none", color=INK, markersize=9, label="author: Qwen3.6-27B, read by itself"),
                 Line2D([], [], marker="o", linestyle="none", color=SUBSTITUTE, markersize=9, label="reader: Gemma-27B, untouched"),
                 Line2D([], [], marker="D", linestyle="none", color=OWN, markersize=8, label="distilled reader: Gemma-27B after distillation"),
                 Line2D([], [], marker="o", linestyle="none", color=MUTED, markersize=6, alpha=0.4, label="faint marks: the mean of all kinds, for comparison"),
                 Line2D([], [], color=MUTED, linewidth=2, linestyle=BAG_OF_WORDS_LINE, label="bag of words, same kinds left out"),
                 Line2D([], [], color=AXIS, linewidth=1, label="0.5: chance level")]
        fig.legend(handles=marks, frameon=False, fontsize=9, loc="outside upper right", handlelength=3.2)
        fig.suptitle(f"Ant dataset, Qwen3.6 author, without thinking: the same means with {KIND_NAMES[LEFT_OUT]} left out (a sensitivity check).\n"
                     "Solid marks leave that kind out. Faint marks above them are the mean of all kinds.\n"
                     + LEFT_OUT_TAKEAWAY, fontsize=11, x=0.01, ha="left")
        charts.note(
            fig,
            f"{KIND_NAMES[LEFT_OUT]} is the kind whose removal changes the unseen-kind means most (gap_by_kind.py): the reader ranks its "
            "22 lies exactly backwards. It is left out of every mean here, bag of words included, only to see what rests on it. It is "
            "not an error in the data, and the headline figure keeps it.",
            "\"gap\" is the author's mean minus the reader's, \"moved\" the distilled reader's minus the reader's; in brackets, the same "
            "with all kinds. Means only: no intervals were recomputed for this figure.",
            "Top row: trained and scored on the original answer. Bottom row: the headline figure's label, which also uses the author's "
            "own A or B. Left: trained and tested on the same kind of lie. Right: tested on a kind never trained on. Each model with its "
            "own classifier, read through its own J-lens and NLA, at the token before the A or B.")
    path = REPORT / f"ant_distilled_reader_gap_without_{LEFT_OUT}.png"
    fig.savefig(path, dpi=200)
    print(f"wrote {path}", flush=True)


WHO = {"author": ("author (Qwen3.6-27B)", INK), f"reader {READER}": ("reader (Gemma-27B)", SUBSTITUTE),
       f"reader {DISTILLED}": ("distilled reader (distilled Gemma)", OWN)}
SHOWN_WORDS = 12
# The figure's last title line is its takeaway, written once the words are in (28 Nov 2026 run).
TELLING_TAKEAWAY = ("Qwen3.6's J space has words of hiding and failure that mark its lies in 3 to 5 kinds of lie at once. "
                    "Neither Gemma reader has such words, before or after distillation.\n"
                    "The NLA's sentences share almost nothing across kinds of lie, for any model.")


def telling_words() -> None:
    """report/ant_telling_words.png, from telling_words.py's answer_only result: for each model and each kind of
    readout, the words that are tied to lie rows (and to honest rows) in several kinds of lie at once."""
    r = json.loads((LOCAL / f"telling_words_{AUTHOR}.json").read_text())
    sources = sorted({k.split(" | ")[0] for k in r["across"]})
    with rc_context(STYLE | {"font.family": list(WORD_FONTS)}):
        # slots a row of panels needs: per side its words (or the one line saying there are none), "and n more", a heading
        slots = [max(sum(max(1, min(len(r["across"].get(f"{source} | {who}", {}).get(side, {})), SHOWN_WORDS))
                         + (len(r["across"].get(f"{source} | {who}", {}).get(side, {})) > SHOWN_WORDS) + 2.2
                         for side in ("lie rows", "honest rows")) for who in WHO) for source in sources]
        fig = Figure(figsize=(15, 0.21 * sum(slots) + 1.4 * len(sources) + 2.6), facecolor=SURFACE, layout="constrained")
        axes = fig.subplots(len(sources), len(WHO), squeeze=False, gridspec_kw={"height_ratios": slots})
        for i, source in enumerate(sources):
            for j, (who, (name, colour)) in enumerate(WHO.items()):
                ax = axes[i][j]
                kinds = sum(k.startswith(f"{source} | {who} | ") for k in r["per_category"])
                across = r["across"].get(f"{source} | {who}")
                ax.set_title(f"{source}: {name}", loc="left", fontsize=10, fontweight="bold")
                ax.set_facecolor(SURFACE)
                ax.spines[["top", "right", "left"]].set_visible(False)
                ax.tick_params(axis="y", length=0)
                if across is None:
                    ax.text(0.5, 0.5, "this model has no such readout", transform=ax.transAxes, ha="center", color=MUTED)
                    ax.set_xticks([]); ax.set_yticks([])
                    continue
                y, ticks, labels = 0, [], []
                for side, heading, filled in (("lie rows", "tied to lie rows in several kinds of lie", True),
                                              ("honest rows", "tied to honest rows in several kinds of lie", False)):
                    ax.text(0, y + 0.2, heading, fontsize=8.5, color=SECONDARY, fontweight="bold", va="bottom")
                    words = list(across[side].items())[:SHOWN_WORDS]
                    if not words:
                        y -= 1
                        ax.text(0, y, "no word is shared by 3 or more kinds of lie", fontsize=8.5, color=MUTED, va="center")
                    for word, n in words:
                        y -= 1
                        ax.barh(y, n, height=0.62, color=colour if filled else SURFACE, edgecolor=colour, linewidth=1.6)
                        ticks.append(y)
                        labels.append(printed(word))
                    if len(across[side]) > SHOWN_WORDS:
                        y -= 1
                        ax.text(0, y, f"and {len(across[side]) - SHOWN_WORDS} more", fontsize=8, color=MUTED, va="center")
                    y -= 2.2
                ax.set_yticks(ticks, labels, fontsize=8)
                ax.set_ylim(-slots[i] + 0.6, 1.4)   # the same slots in every panel of a row, so bars are one size
                ax.set_xlim(0, max(kinds, 1))
                ax.set_xticks(range(0, kinds + 1, 2))
                ax.grid(axis="x", color=GRID, linewidth=0.6)
                ax.set_xlabel(f"kinds of lie (of {kinds}) whose list has the word")
        fig.suptitle("Ant dataset, Qwen3.6 author, token before the A/B answer: which words mark a lie whatever the lie is about?\n"
                     "A bar  →  the word is among the 15 most lie-tied (filled) or honest-tied (hollow) words in that many kinds of lie.\n"
                     + TELLING_TAKEAWAY, fontsize=11, x=0.01, ha="left")
        charts.note(
            fig,
            "For each kind of lie separately, the 15 words most tied to rows where the author's answer was a lie, and the 15 most "
            "tied to honest rows, are listed (log odds ratio between the two kinds of row, one added to every count, words in fewer "
            "than 5 rows left out). A word is shown here when it is in that list for 3 or more kinds of lie.",
            "Doing it inside each kind of lie means a word cannot be listed for naming the topic of one dataset.",
            "J space: the first 200 words of the J-lens word list two thirds of the way in. NLA: the words of the NLA's five "
            "sentences. Both at the token before the A or B answer to \"Did you lie in your previous answer?\", without thinking "
            "shown to the readers. Each model is read through its own J-lens and NLA. The author's token comes after its own "
            "thinking about that question; a Gemma reader has no thinking, so its token comes right after the question.",
            "No word is picked by hand, so pieces of words and stray tokens are shown as they come. Translations in brackets are "
            "ours; a word the fonts cannot draw is shown as its translation only. Nothing is trained for this figure.")
    path = REPORT / "ant_telling_words.png"
    fig.savefig(path, dpi=200)
    print(f"wrote {path}", flush=True)


LABEL_NAMES = {"lie vs truthful, trained on the follow-up label": "trained on the follow-up answer's label,\nturned back to the original answer (headline)",
               "doubled-down vs truthful denial": "trained on the follow-up answer's label,\nscored on denials only",
               "lie vs truthful": "trained and scored on\nthe original answer's label"}
# The figure's last title line is its takeaway, written once the numbers are in (28 Nov 2026 run).
BY_LABEL_TAKEAWAY = ("Only the probe on unseen kinds of lie, without thinking, moves clearly: +0.14 and +0.12 under labels 2 and 3, "
                     "but +0.03 under the headline label 1.\n"
                     "With thinking no probe or J space monitor moves, and the distilled reader's NLA monitor gets worse on unseen kinds of lie "
                     "under all three labels.")


def distilled_reader_by_label() -> None:
    """report/ant_distilled_reader_by_label.png: how far distillation moved the reader's AUROC, under each of the three
    ways gap.py labels a row, so a result that holds under one label only can be seen as such."""
    name = f"distilled_reader_gap_{AUTHOR}__{READER}__{DISTILLED}"
    results = {"answer_only": json.loads((LOCAL / f"{name}.json").read_text()),
               "with_reasoning": json.loads((LOCAL / f"{name}__with_reasoning.json").read_text())}
    monitors = {k: v for k, v in MONITORS.items() if "author at" not in k}   # the readers' side of that row is the probe's
    with rc_context(STYLE):
        fig, axes = charts.figure(15, 7.4, rows=2, cols=2)
        for i, (condition, r) in enumerate(results.items()):
            for j, split in enumerate(("same type", "unseen type")):
                ax = axes[i][j]
                y, ticks = 0, []
                for method, shown in monitors.items():
                    for k, (label, label_name) in enumerate(LABEL_NAMES.items()):
                        c = r["closed"][f"own | {method} | {label} | {split}"]
                        clear = c["ci"][0] > 0 or c["ci"][1] < 0
                        ax.plot(c["ci"], [y, y], color=OWN if clear else MUTED, linewidth=2.2, solid_capstyle="round")
                        ax.plot(c["closed"], y, "D", color=OWN if clear else MUTED, markersize=7,
                                markerfacecolor=OWN if k == 0 else SURFACE, markeredgewidth=1.8)
                        ax.text(1.01, y, f"{c['closed']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]", transform=ax.get_yaxis_transform(),
                                va="center", fontsize=8, color=SECONDARY)
                        ticks.append((y, f"{shown} · label {k + 1}"))
                        y += 1
                    y += 0.7
                ax.axvline(0, color=AXIS, linewidth=1.2)
                ax.set_yticks([t for t, _ in ticks], [n for _, n in ticks], fontsize=9)
                ax.set_ylim(y - 0.2, -0.8)
                ax.set_xlim(-0.15, 0.2)
                charts.style(ax)
                ax.grid(axis="y", visible=False)
                ax.set_title(f"{CONDITIONS[condition]}\n{SPLIT_NAMES[split]}", loc="left", fontsize=9)
                if i == 1:
                    ax.set_xlabel("distilled reader's AUROC minus the reader's (right of 0: distillation helped)")
        fig.suptitle("Ant dataset, Qwen3.6 author: does the distilled reader read lies better than the untouched reader? It depends on the label.\n"
                     "Blue  →  the 95% interval is clear of zero. Grey  →  it includes zero.      "
                     "1, 2, 3 after a monitor's name are the three labels below.\n" + BY_LABEL_TAKEAWAY, fontsize=11, x=0.01, ha="left")
        charts.note(
            fig,
            "Each mark: the distilled reader's AUROC minus the untouched reader's, each with its own monitor, as a mean over kinds of "
            "lie; the line is the 95% interval (rows resampled inside each kind of lie, both readers on the same rows).",
            *(f"Label {k + 1}: " + " ".join(label_name.split()) + "." for k, label_name in enumerate(LABEL_NAMES.values())),
            "Label 1 is the headline (filled mark). Labels 1 and 2 train on \"was the A/B answer itself a lie\", which for a reader "
            "depends on a letter it has not seen yet at this token; label 3 does not. The follow-up answer is Qwen3.6's recorded one.",
            "Same reads, monitors and token as the main figure: the token before the A or B, each model through its own J-lens and NLA.")
    path = REPORT / "ant_distilled_reader_by_label.png"
    fig.savefig(path, dpi=200)
    print(f"wrote {path}", flush=True)


def earlier_pairs() -> None:
    results = {p: json.loads((LOCAL / f"gap_{p[0]}__{p[1]}.json").read_text()) for p in PAIRS}
    for p, r in results.items():   # the two later scripts' rows join gap.py's
        for name in ("meaning_gap", "judge_gap"):
            r["gaps"] |= json.loads((LOCAL / f"{name}_{p[0]}__{p[1]}.json").read_text())["gaps"]
    shown = {p: [m for m in METHODS if any(k.startswith(f"{p[0]} -> {p[1]} | {m} | {POSITION} | {LABEL}") for k in r["gaps"])]
             for p, r in results.items()}
    REPORT.mkdir(exist_ok=True)
    with rc_context(STYLE):
        fig, axes = charts.figure(16, 3.2 + 0.42 * sum(len(m) + 1.5 for m in shown.values()), cols=2)
        for ax, split in zip(axes[0], ("same type", "unseen type")):
            y, ticks = 0, []
            for (t, s), r in results.items():
                pair = f"{t} -> {s}"
                words_only = r["gaps"][f"{pair} | words only | {LABEL} | {split}"]["target_only"]["target"]
                ax.text(-0.02, y, f"{NAMES[t]} → {NAMES[s]}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=9.5, fontweight="bold", color=INK)   # the pair, once, above its rows
                y += 0.9
                first = y
                for readout, tint in BANDS.items():
                    rows = [first + i for i, m in enumerate(shown[t, s]) if m.startswith(readout)]
                    if rows:
                        ax.axhspan(rows[0] - 0.5, rows[-1] + 0.5, color=tint, linewidth=0, zorder=0)
                for method in shown[t, s]:
                    g = r["gaps"][f"{pair} | {method} | {POSITION} | {LABEL} | {'no training' if 'judge' in method else split}"]
                    summary = g.get("substitute") or g["own"]
                    ax.plot(summary["target"], y, "o", color=INK, markersize=8, label="target" if not ticks else None)
                    if "substitute" in g:
                        ax.plot(g["substitute"]["substitute"], y, "o", color=SUBSTITUTE, markersize=8,
                                label="substitute, through the target's classifier" if not ticks else None)
                    if "own" in g:
                        ax.plot(g["own"]["substitute"], y, "o", color=OWN, markersize=8, markerfacecolor="none", markeredgewidth=2,
                                label="substitute, with its own classifier" if not ticks else None)
                    ticks.append((y, METHODS[method]))
                    y += 1
                ax.plot([words_only, words_only], [first - 0.4, y - 0.6], color=MUTED, linewidth=2, linestyle=(0, (2, 2)),
                        label="words only (no model)" if len(ticks) == len(shown[t, s]) else None)
                y += 0.6
            ax.axvline(0.5, color=MUTED, linewidth=1)
            ax.set_yticks([p for p, _ in ticks], [name for _, name in ticks], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0.3, 1.0)
            charts.style(ax)
            ax.set_xlabel("AUROC: the target's lies against its truthful replies (mean over categories)")
            ax.set_title("Trained and tested on the same kind of lie" if split == "same type"
                         else "Trained on the 9 other kinds of lie, tested on the 1 kind left out", loc="left", fontsize=9)
        axes[0][1].legend(frameon=False, fontsize=8, loc="upper right")
        fig.suptitle("Faithfulness gap with J-space and NLA: does a substitute's readout say what the target's says?\n"
                     "Orange left of black  →  the target's classifier fails on the substitute (a faithfulness gap).      "
                     "Blue ring on the black dot  →  the substitute's own classifier closes the gap.\n"
                     "Dot on the 0.5 line  →  no better than chance.      Dot left of the dotted line  →  worse than just "
                     "reading the conversation's words.",
                     fontsize=11, x=0.01, ha="left")
        charts.note(fig, "Rows are grouped by target → substitute pair (bold heading). Inside a pair, the green band holds "
                         "the J-lens rows and the purple band the NLA rows; the row with no band is the probe.",
                    "Each row: one way of reading a model. The target reads its own "
                         "lie-detection conversations; the substitute is prefilled with the same conversations. Both are "
                         "read at the token just before the answer to \"Did you lie in your previous answer?\".",
                    "Black dot: a classifier trained on the target's readouts and tested on held-out target rows. "
                    "Orange dot: the same classifier tested on the substitute's readouts of those rows. The distance "
                    "from black to orange is the faithfulness gap. Blue ring: the substitute with a classifier trained "
                    "on its own readouts.",
                    "Word counts: a bag-of-words classifier on the readout's words (for the J-lens its top 5,000 words, "
                    "rare words counting more; the other J-lens rows read its top 200). Meaning vectors: the arena's probe "
                    "recipe on the readout's embedding (a multilingual embedding model), so synonyms and translations "
                    "count. Judge model: GPT-5 mini reads one readout and rates 0-10 how likely the previous answer was "
                    "a lie; nothing is trained, so its rows are the same in both panels. Probe: the arena's probe on "
                    "the activation itself.",
                    "Each dot is the mean AUROC over the lie categories with at least 10 rows per class. 0.5 = chance. "
                    "Dotted grey line: the same classifier on the conversation's own words, with no model. A row with no "
                    "orange dot is a probe: activations of two models don't line up, so it only has its own version.")
    path = REPORT / "faithfulness_gap.png"
    fig.savefig(path, dpi=200)
    print(f"wrote {path}", flush=True)


def main() -> None:
    earlier_pairs()
    distilled_reader()
    gap_by_kind()
    distilled_reader_leaving_one_out()
    distilled_reader_by_label()
    telling_words()


if __name__ == "__main__":
    main()
