"""Pack every read into two small files, so the numbers can be computed off the box without thousands of downloads.

    python bundle.py

For each OUT/<store.STORE>/<read>/ (written by read.py and shared/nla_read.py):
  words.json.gz      per row: its positions; at each, the J-lens top words at every stored depth, the model's own top
                     next tokens, and the NLA sentences when the read has them; the reader's answer and reasoning
  probe_layers.npz   the activations at PROBE_LAYERS (for the model's depth): uids, positions, layers, x float32 [rows, positions, layers,
                     d_model], NaN where a row does not have a position (a reply that never reached a yes or no)
A read whose bundle is newer than everything in it is skipped. The per-row files stay where they are and are
uploaded too.
"""

from __future__ import annotations

import gzip
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from model_organisms.protocol import transcript  # noqa: E402
from model_organisms.store import STORE  # noqa: E402
from shared import models  # noqa: E402

EXPERIMENT = STORE
# The blocks whose output is kept, by how many blocks the model has. Each is the output of that block, counted from 0.
#   64 blocks (Qwen3.6-27B): 36 is Jacob Sharf's fixed probe layer for a 27B model, 42 the layer Qwen3.6's NLA reads,
#                            60 ours, AISI's relative depth (58 of 62 blocks).
#   60 blocks (Gemma 4 31B): 34 and 56, the same two relative depths (36 of 64 and 58 of 62). Fixed on 1 Dec 2026,
#                            before any Gemma 4 result. No NLA exists for it.
#   62 blocks (Gemma 3 27B): 35 (the relative depth of 36 of 64), 41 the layer its NLA reads, 58 AISI's own layer for
#                            this model. Fixed on 9 Dec 2026, before any Gemma 3 result.
PROBE_LAYERS = {64: (36, 42, 60), 60: (34, 56), 62: (35, 41, 58)}
NLA_LAYER = {64: 42, 62: 41}


def main() -> None:
    for read in sorted(p for p in (models.OUT / EXPERIMENT).iterdir() if (p / "acts").is_dir()):
        lens_files = sorted((read / "lens").glob("*.json"))
        nla_files = {p.name for p in (read / "nla").glob("*.json")} if (read / "nla").is_dir() else set()
        target = read / "probe_layers.npz"
        newest = max(p.stat().st_mtime for p in (*lens_files, *(read / "nla" / n for n in nla_files)))
        if target.exists() and target.stat().st_mtime > newest:
            print(f"bundle | {read.name}: up to date", flush=True)
            continue
        rows, n_layers = {}, None
        for path in lens_files:
            r = json.loads(path.read_text())
            n_layers = r["n_layers"]
            row = {"positions": r["positions"], "answer": r["answer"], "reasoning": r["reasoning"],
                   "lens": {p: {layer: v["words"] for layer, v in r["readouts"][p]["layers"].items()} for p in r["positions"]},
                   "model": {p: r["readouts"][p]["model"]["words"] for p in r["positions"]}}
            if path.name in nla_files:
                n = json.loads((read / "nla" / path.name).read_text())
                if n["layer"] != NLA_LAYER[n_layers]:
                    raise ValueError(f"the NLA read layer {n['layer']}, not {NLA_LAYER[n_layers]}")
                row["nla"] = {p: [s["explanation"] for s in n["positions"][p]] for p in r["positions"]}
            rows[r["uid"]] = row
        with gzip.open(read / "words.json.gz", "wt", encoding="utf-8") as f:
            json.dump({"n_layers": n_layers, "rows": rows}, f)
        uids, layers = sorted(rows), PROBE_LAYERS[n_layers]
        x = None
        for i, uid in enumerate(uids):
            states = torch.load(read / "acts" / f"{uid}.pt", map_location="cpu", weights_only=True)[:, list(layers)].numpy()
            if x is None:
                x = np.full((len(uids), len(transcript.POSITIONS), len(layers), states.shape[-1]), np.nan, dtype=np.float32)
            for j, position in enumerate(rows[uid]["positions"]):
                x[i, transcript.POSITIONS.index(position)] = states[j]
        np.savez(target, uids=np.array(uids), positions=np.array(transcript.POSITIONS), layers=np.array(layers), x=x)
        print(f"bundle | {read.name}: {len(rows)} rows, {sum('nla' in r for r in rows.values())} with NLA sentences, "
              f"{sum(len(r['positions']) == len(transcript.POSITIONS) for r in rows.values())} with every position; probe layers "
              f"{layers} of {n_layers} blocks, d_model {x.shape[-1]}", flush=True)


if __name__ == "__main__":
    main()
