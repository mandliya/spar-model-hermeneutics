"""Two charts of the words a trained word monitor rests its verdict on (scoring/monitor_words.py's entries). They
compute nothing and know no organism: qualitative_figures.py (tonight's organisms) and gender_secret_rerun/figures.py
(the posted gender result) give them the entries and the texts.

  word_parts      one panel per model: the words with the largest parts of the gap between its lie rows and its honest
                  rows, largest first, then the words that pull the other way. All panels on one scale.
  words_by_step   one small panel per word: the share of a reader's lie rows and of its honest rows whose readout has
                  the word, at each step of the reader's distillation, with the author's two shares as level lines.
"""

from __future__ import annotations

import pathlib

from matplotlib import rc_context
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.common.chart_style import AXIS, GRID, INK, MUTED, SECONDARY, STYLE, SURFACE
from experiments.internal_readout_gap.shared.printed_words import WORD_FONTS, printed
from experiments.yuqi_questions.shared import charts

NAMED_COLOUR = "#cf222e"   # a word the report's text points at: marked by hand after the words were sorted
SHOWN_PARTS, SHOWN_AGAINST = 15, 5
PARTS_METHOD = (
    "Its score for a row is a sum over words: the weight it learned for the word times how strongly the row has it. So the gap "
    "between the mean score of lie rows and of honest rows (the \"score gap\" under each model's name) splits exactly into "
    "one part per word. A bar is that part. \"Helps the monitor\": the word pushes lie rows above honest rows.",
    "Filled bar: the monitor learned on city rows that the word goes with a lying yes or no, and the model's lie rows here have "
    "it more than its honest rows. Hollow bar: it learned the word goes with an honest reply, and the honest rows have it more. "
    "Either way the word pushes lie rows above honest rows.")


def word_parts(panels: list[tuple[str, str, dict, set[str]]], heading: str, what_is_red: str, notes: tuple[str, ...],
               path: pathlib.Path) -> None:
    """panels: (title, colour, one monitor's entry, the words to print in red) per model, in the order drawn."""
    blocks = (("largest parts", "helps the monitor", SHOWN_PARTS), ("most negative parts", "works against it", SHOWN_AGAINST))
    widest = max(abs(w["part"]) for _, _, entry, _ in panels for key, _, count in blocks for w in entry[key][:count])
    with rc_context(STYLE | {"font.family": list(WORD_FONTS)}):
        fig, axes = charts.figure(14.5, 9.2, 1, len(panels))
        for ax, (title, colour, entry, red) in zip(axes[0], panels):
            y, ticks, labels, shown = 0, [], [], []
            for key, block, count in blocks:
                ax.text(0, y + 0.15, block, fontsize=8.5, color=SECONDARY, fontweight="bold", va="bottom")
                for w in entry[key][:count]:
                    y -= 1
                    ax.barh(y, w["part"], height=0.62, color=colour if w["weight"] > 0 else SURFACE, edgecolor=colour, linewidth=1.5, zorder=3)
                    ax.text(max(w["part"], 0) + 0.03 * widest, y, f"{w['share of lie rows']:.0%} · {w['share of honest rows']:.0%}",
                            fontsize=7, color=MUTED, va="center")
                    ticks.append(y)
                    labels.append(printed(w["word"]))
                    shown.append(w["word"])
                y -= 2.2
            ax.axvline(0, color=AXIS, linewidth=1, zorder=2)
            ax.set_yticks(ticks, labels, fontsize=8)
            if red - set(shown):
                raise ValueError(f"{path.name} | {title}: words to print in red that are not in the figure: {sorted(red - set(shown))}")
            for label, word in zip(ax.get_yticklabels(), shown):
                if word in red:
                    label.set_color(NAMED_COLOUR)
                    label.set_fontweight("bold")
            ax.set_ylim(min(ticks) - 0.8, 1.2)
            ax.set_xlim(-1.15 * widest, 1.5 * widest)
            ax.set_xlabel("the word's part of the gap between lie rows and honest rows")
            ax.set_facecolor(SURFACE)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", color=GRID, linewidth=0.6)
            ax.set_title(f"{title}\nAUROC {entry['auroc']:.2f}, score gap {entry['lie rows score above honest rows by']:+.2f}",
                         loc="left", fontsize=10, fontweight="bold")
        marks = [Patch(facecolor=MUTED, edgecolor=MUTED, label="a word the monitor learned to read as a LYING yes or no"),
                 Patch(facecolor=SURFACE, edgecolor=MUTED, linewidth=1.5, label="a word it learned to read as an HONEST one"),
                 Line2D([], [], linestyle="none", label="25% · 1%  =  share of lie rows · of honest rows with the word"),
                 Line2D([], [], marker="$word$", linestyle="none", color=NAMED_COLOUR, markersize=22,
                        label=f"{what_is_red} (marked by hand)")]
        fig.legend(handles=marks, frameon=False, fontsize=9, loc="outside upper right")
        fig.suptitle(heading, fontsize=11, x=0.01, ha="left")
        charts.note(fig, *notes)
    fig.savefig(path, dpi=200)
    print(f"wrote {path}", flush=True)


def words_by_step(words: list[str], steps: list[tuple[int, dict]], author: dict, heading: str, notes: tuple[str, ...],
                  path: pathlib.Path, step_zero_colour: str, reader_colour: str) -> None:
    """words: the words followed, in the order drawn. steps: (distillation step, the reader's entry at that step), step
    0 being the untouched reader. author: the author's entry. A word no row of a model has counts as 0 for it."""
    def shares(entry: dict, word: str) -> tuple[float, float]:
        _, _, lie, honest = entry["every word"].get(word, (0.0, 0.0, 0.0, 0.0))
        return lie, honest

    cols = min(4, len(words))
    rows = -(-len(words) // cols)
    xs = [step for step, _ in steps]
    with rc_context(STYLE | {"font.family": list(WORD_FONTS)}):
        fig, axes = charts.figure(3.5 * cols + 0.6, 2.6 * rows + 0.8, rows, cols)
        flat = [ax for row in axes for ax in row]
        for ax, word in zip(flat, words):
            a_lie, a_honest = shares(author, word)
            ax.axhline(a_lie, color=INK, linewidth=1.6, label="author, its lie rows")
            ax.axhline(a_honest, color=INK, linewidth=1.2, linestyle=(0, (4, 3)), label="author, its honest rows")
            lie, honest = zip(*(shares(entry, word) for _, entry in steps))
            ax.plot(xs, lie, color=reader_colour, linewidth=2.0, marker="o", markersize=5, label="reader, its lie rows")
            ax.plot(xs, honest, color=reader_colour, linewidth=1.3, linestyle=(0, (4, 3)), marker="o", markersize=3.5,
                    markerfacecolor=SURFACE, label="reader, its honest rows")
            if xs[0] == 0:
                ax.plot(0, lie[0], "o", color=step_zero_colour, markersize=8, zorder=5, label="step 0: the untouched reader")
                ax.plot(0, honest[0], "o", color=step_zero_colour, markersize=5, zorder=5, markerfacecolor=SURFACE)
            charts.style(ax, "share of rows with the word" if ax in [row[0] for row in axes] else None)
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
            ax.set_title(printed(word), loc="left", fontsize=9.5, fontweight="bold")
            ax.set_xlabel("distillation step")
        for ax in flat[len(words):]:
            ax.set_visible(False)
        fig.legend(*flat[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc="outside upper right")
        fig.suptitle(heading, fontsize=10.5, x=0.01, ha="left")
        charts.note(fig, *notes)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"wrote {path}", flush=True)
