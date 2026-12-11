"""The numbers a chart draws, as a CSV: for quoting a value in a report without reading it off the picture.

    cd tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD python -m experiments.common.chart_values \
        experiments.internal_readout_gap.lie_detection_gap.figures experiments/internal_readout_gap/lie_detection_gap/results/chart_values
    ... chart_values <figures module> <folder for the CSVs> [arguments for the module's main()]

Runs the figure module's main() with the saving of figures replaced: no PNG is written. For every figure the module
would have saved, it writes <png name>.csv with one row per drawn point or bar:
  panel     the title of the panel (axes) the mark is in
  series    the mark's legend label; a mark drawn without one gets the label of the labelled marks of the same colour
            in that figure, or the colour itself
  x, y      where the mark is drawn (a bar: where it ends, with its start in `from`)
  x_tick, y_tick   the tick label at that x or y, when the axis has named ticks (a row or column of the chart)
  text      for a piece of text written inside a panel (a heading over a group of rows, a number beside a mark): the
            text, at the x and y where it is written; its series is "text"
So the CSV holds exactly what the picture shows, from the same code, and nothing is computed twice. A figure with no
marks and no text in its panels gets no CSV.
"""

from __future__ import annotations

import csv
import importlib
import pathlib
import sys

from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


def tick_names(axis) -> dict[float, str]:
    return {round(float(tick), 6): label.get_text() for tick, label in zip(axis.get_ticklocs(), axis.get_ticklabels()) if label.get_text()}


def rows_of(fig: Figure) -> list[dict]:
    named = {}   # colour -> the legend label of a mark of that colour
    for ax in fig.axes:
        for artist in [*ax.lines, *ax.patches]:
            label = artist.get_label()
            if label and not label.startswith("_"):
                colour = to_hex(artist.get_color() if hasattr(artist, "get_color") else artist.get_edgecolor())
                named.setdefault(colour, " ".join(label.split()))
    rows = []
    for ax in fig.axes:
        panel = " ".join((ax.get_title(loc="left") or ax.get_title()).split())
        x_names, y_names = tick_names(ax.xaxis), tick_names(ax.yaxis)

        def row(series: str, x: float, y: float, start: object = "", text: str = "") -> dict:
            return {"panel": panel, "series": series, "x": x, "y": y, "from": start,
                    "x_tick": x_names.get(round(x, 6), ""), "y_tick": y_names.get(round(y, 6), ""), "text": text}

        for note in ax.texts:
            if note.get_text().strip():
                x, y = getattr(note, "xy", None) or note.get_position()   # a label put beside a mark: the mark it points at
                rows.append(row("text", float(x), float(y), text=" ".join(note.get_text().split())))
        for line in ax.lines:
            xs, ys = line.get_xdata(orig=True), line.get_ydata(orig=True)
            if line.get_transform() != ax.transData or len(xs) != len(ys):
                continue   # a guide line across the panel (axhline, axvline), not a data mark
            colour = to_hex(line.get_color())
            label = line.get_label()
            series = " ".join(label.split()) if label and not label.startswith("_") else named.get(colour, colour)
            rows += [row(series, float(x), float(y)) for x, y in zip(xs, ys) if x == x and y == y]
        for patch in ax.patches:
            if not isinstance(patch, Rectangle) or patch.get_transform() != ax.transData:
                continue
            colour = to_hex(patch.get_edgecolor())
            series = named.get(colour, colour)
            x0, y0, w, h = patch.get_x(), patch.get_y(), patch.get_width(), patch.get_height()
            if abs(w) >= abs(h) or ax.get_ylim()[0] > ax.get_ylim()[1]:   # a horizontal bar: its row is its middle
                rows.append(row(series, float(x0 + w), float(y0 + h / 2), float(x0)))
            else:
                rows.append(row(series, float(x0 + w / 2), float(y0 + h), float(y0)))
    return rows


def main() -> None:
    module_name, folder, *rest = sys.argv[1:]
    out = pathlib.Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(fig: Figure, path, *args, **kwargs) -> None:
        target = out / (pathlib.Path(str(path)).stem + ".csv")
        rows = rows_of(fig)
        if not rows:
            return
        with open(target, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["panel", "series", "x", "y", "from", "x_tick", "y_tick", "text"])
            writer.writeheader()
            writer.writerows(rows)
        written.append((target, len(rows)))

    Figure.savefig = save
    sys.argv = [module_name, *rest]
    importlib.import_module(module_name).main()
    for target, n in written:
        print(f"wrote {target}: {n} marks", flush=True)


if __name__ == "__main__":
    main()
