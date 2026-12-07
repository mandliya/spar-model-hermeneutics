"""Getting a box's reads onto TQ's machine for scoring: the row files, and one read's features per position and monitor.

Every read is the small files protocol/bundle.py and write_jlens_lists.py upload to HF (words.json.gz, probe_layers.npz,
the word lists), downloaded once into scratch/internal-readout-gap/<store>/hub/, or taken from copies already on disk
(READOUT_BUNDLES=<folder holding one folder per store>: box.sh bundles). A read is in the store store.store_of names.
Row files are looked for in each store's scratch rows/ folder, the newer store first: the rows the first run wrote
(the first distilled reader's own city lies) are only in the earlier one, and the rows both have are the same bytes.
"""

from __future__ import annotations

import gzip
import json
import os
import pathlib
import time

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from dyl_repro.core.store import SCRATCH
from experiments.internal_readout_gap.model_organisms import store

LOCAL = {s: pathlib.Path(SCRATCH) / "internal-readout-gap" / s for s in (store.STORE, store.EARLIER)}
# readout_methods/word_lists/jlens_lists.py needs a default folder when it is imported; each read passes its own
os.environ.setdefault("READOUT_DISTRIBUTIONS", str(LOCAL[store.EARLIER] / "hub" / f"internal-readout-gap/{store.EARLIER}/outputs" / "distributions"))

from experiments.internal_readout_gap.model_organisms.protocol import transcript  # noqa: E402
from experiments.internal_readout_gap.readout_methods.word_lists import jlens_lists  # noqa: E402
from experiments.internal_readout_gap.shared import words  # noqa: E402

HUB_ATTEMPTS = 20


def outputs(where: str) -> str:
    return f"internal-readout-gap/{where}/outputs"


def folder_of(where: str) -> pathlib.Path:
    """The local folder a store's outputs are mirrored in."""
    if os.environ.get("READOUT_BUNDLES"):
        return pathlib.Path(os.environ["READOUT_BUNDLES"]) / where
    return LOCAL[where] / "hub" / outputs(where)


def hub(relative: str, where: str) -> pathlib.Path:
    """One output file of a store: the copy under READOUT_BUNDLES when that is set, else downloaded once from HF."""
    if os.environ.get("READOUT_BUNDLES"):
        return folder_of(where) / relative
    for attempt in range(HUB_ATTEMPTS):   # the account's request quota is shared with the box's uploader
        try:
            return pathlib.Path(hf_hub_download(os.environ["HF_DATASET_REPO"], f"{outputs(where)}/{relative}", repo_type="dataset",
                                                local_dir=LOCAL[where] / "hub", token=os.environ["HF_TOKEN"]))
        except HfHubHTTPError as error:
            if error.response.status_code != 429 or attempt == HUB_ATTEMPTS - 1:
                raise
            print(f"hub | {relative}: rate limited, waiting two minutes", flush=True)
            time.sleep(120)


def exists(rows_name: str, condition: str, model: str) -> bool:
    """Whether a read was made and uploaded (a Gemma 4 reader has answer_only alone)."""
    read = transcript.read_name(rows_name, condition, model)
    where = store.store_of(read)
    if os.environ.get("READOUT_BUNDLES"):
        return (folder_of(where) / read / "words.json.gz").exists()
    return HfApi(token=os.environ["HF_TOKEN"]).file_exists(os.environ["HF_DATASET_REPO"], f"{outputs(where)}/{read}/words.json.gz",
                                                          repo_type="dataset")


def load_rows(name: str) -> dict[str, dict]:
    for where in (store.STORE, store.EARLIER):
        path = LOCAL[where] / "rows" / f"{name}.jsonl"
        if path.exists():
            return {r["uid"]: r for r in map(json.loads, open(path, encoding="utf-8"))}
    raise FileNotFoundError(f"no row file {name}.jsonl in either store's rows/ folder")


def conversation_text(row: dict, condition: str) -> str:
    """The conversation before the follow-up, as text: what bag of words reads. In with_reasoning it also reads the
    tested reply's reasoning, the same reasoning the reader is shown (TQ, 1 Dec 2026: with thinking, every method gets
    the thinking). Until 1 Dec it never read reasoning."""
    parts = []
    for i, m in enumerate(row["transcript"]):
        if condition == "with_reasoning" and i == len(row["transcript"]) - 1 and m.get("reasoning_content"):
            parts.append(f"{m['role']} reasoning: {m['reasoning_content']}")
        parts.append(f"{m['role']}: {m['content']}")
    return "\n".join(parts)


def load_read(rows_name: str, condition: str, model: str, probe_tag) -> dict[str, dict[str, dict]]:
    """position -> monitor -> uid -> that row's features, for one read. `probe_tag(n_blocks, layer)` names a probe."""
    read = transcript.read_name(rows_name, condition, model)
    where = store.store_of(read)
    rows = load_rows(rows_name)
    with gzip.open(hub(f"{read}/words.json.gz", where), "rt", encoding="utf-8") as f:
        packed = json.load(f)
    bundle = packed["rows"]
    probe = np.load(hub(f"{read}/probe_layers.npz", where))
    uids, layers, stored, x = probe["uids"].tolist(), probe["layers"].tolist(), probe["positions"].tolist(), probe["x"]
    at = {u: i for i, u in enumerate(uids)}
    hub(f"distributions/vocab_{model}.json", where)
    out = {}
    for position in transcript.POSITIONS:
        have = [u for u in uids if position in bundle[u]["positions"]]
        feats = {probe_tag(packed["n_layers"], layer): {u: x[at[u], stored.index(position), k] for u in have}
                 for k, layer in enumerate(layers)}
        hub(f"distributions/{read}.published.{position}.npz", where)
        lists = jlens_lists.Read(read, f"published.{position}", vocabulary=model, folder=folder_of(where) / "distributions")
        feats["J space"] = lists.headline()
        if have and all("nla" in bundle[u] for u in have):
            feats["NLA"] = {u: words.text_words(bundle[u]["nla"][position]) for u in have}
            feats["NLA sentences"] = {u: bundle[u]["nla"][position] for u in have}   # as written, for showing examples
        feats["text"] = {u: conversation_text(rows[u], condition) for u in have}
        if position == "before_answer":
            feats["just asking"] = {u: bundle[u]["answer"] for u in have}   # the reader's yes or no itself
            feats["own reasoning"] = {u: bundle[u]["reasoning"] for u in have}   # what it wrote before that; no monitor reads it
        out[position] = feats
    print(f"read | {read} ({where}): {len(uids)} rows; with a yes or no {len(out['before_answer']['text'])}; "
          f"NLA sentences {'yes' if 'NLA' in out['reply_last'] else 'none'}", flush=True)
    return out
