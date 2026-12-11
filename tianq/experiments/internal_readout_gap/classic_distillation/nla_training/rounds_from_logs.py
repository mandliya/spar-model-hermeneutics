"""Every training round of a continued NLA, from the training logs: which box, how long, and its rebuild quality.

    python rounds_from_logs.py --box "<what to write in the box column>" --to results/rounds.csv <log> [<log> ...]

The library prints, once per round and per model, a `perf <n>: {...}` line and a `step <n>: {...}` line, where <n>
counts rounds from 0. This reads them from the logs given (in order; a round that is in two logs is taken from the
later one) and writes one row per round:
  round     1 for the first round, so the save made after round k is iter_<k>
  box       the --box text
  seconds   the round's wall time: `perf/step_time` on the writer's line (the one that also updates the weights)
  fve_nrm   the reconstructor's rebuild quality on that round's fresh explanations (`train/fve_nrm`)
  ended_utc the time printed on the writer's perf line
The logs of the 25 Nov run are on the Hub: internal-readout-gap/classic_nla/logs/.
"""

from __future__ import annotations

import argparse
import ast
import csv
import pathlib
import re

LINE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] \S+ - (perf|step) (\d+): (\{.*?\})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--box", required=True)
    ap.add_argument("--to", required=True)
    args = ap.parse_args()
    rounds: dict[int, dict] = {}
    for log in args.logs:
        seen: dict[int, dict] = {}
        for line in pathlib.Path(log).read_text(errors="replace").splitlines():
            m = LINE.search(line)
            if not m:
                continue
            when, kind, n, values = m.group(1), m.group(2), int(m.group(3)), ast.literal_eval(m.group(4))
            row = seen.setdefault(n, {})
            if kind == "perf" and "perf/update_weights_time" in values:
                row["seconds"], row["ended_utc"] = round(values["perf/step_time"], 1), when
            if kind == "step" and "train/fve_nrm" in values:
                row["fve_nrm"] = round(values["train/fve_nrm"], 4)
        rounds |= {n: row for n, row in seen.items() if "seconds" in row}   # a round the log did not finish is not a round
    path = pathlib.Path(args.to)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "box", "seconds", "fve_nrm", "ended_utc"])
        for n in sorted(rounds):
            writer.writerow([n + 1, args.box, rounds[n]["seconds"], rounds[n].get("fve_nrm", ""), rounds[n]["ended_utc"]])
    seconds = sum(r["seconds"] for r in rounds.values())
    print(f"wrote {path}: {len(rounds)} rounds, {seconds:,.0f} seconds in all ({seconds / 3600:.2f} hours)", flush=True)


if __name__ == "__main__":
    main()
