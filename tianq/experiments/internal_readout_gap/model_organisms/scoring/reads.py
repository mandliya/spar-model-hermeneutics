"""Getting a box's reads onto TQ's machine for scoring: the row files, and one read's features per position and monitor.

Every read is the small files protocol/bundle.py and write_jlens_lists.py upload to HF (words.json.gz, probe_layers.npz,
the word lists), downloaded once into scratch/internal-readout-gap/<store>/hub/. With
READOUT_BUNDLES=<folder holding one folder per store> the files are taken from there: copies made by box.sh bundles, or
a box's own OUT when the scoring runs on the box (run.sh score). A file that is not there (a read an earlier box
made) is first downloaded into it from HF. A read is in the store store.store_of names.
Row files are looked for in each store's scratch rows/ folder, the newer store first: the rows the first run wrote
(the first distilled reader's own city lies) are only in the earlier one, and the rows both have are the same bytes.
"""

from __future__ import annotations

import gzip
import json
import os
import pathlib
import shutil
import tempfile
import time

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from dyl_repro.core.store import SCRATCH
from dyl_repro.datasets.gigi import transfer
from experiments.internal_readout_gap.model_organisms import store
from experiments.internal_readout_gap.model_organisms.rows.aisi_rows import said_yes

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


def from_hub(relative: str, where: str, into: pathlib.Path) -> pathlib.Path:
    """One output file of a store, downloaded from HF under the folder `into` (at its path in the repo)."""
    for attempt in range(HUB_ATTEMPTS):   # the account's request quota is shared with the box's uploader
        try:
            return pathlib.Path(hf_hub_download(os.environ["HF_DATASET_REPO"], f"{outputs(where)}/{relative}", repo_type="dataset",
                                                local_dir=into, token=os.environ["HF_TOKEN"]))
        except HfHubHTTPError as error:
            if error.response.status_code != 429 or attempt == HUB_ATTEMPTS - 1:
                raise
            print(f"hub | {relative}: rate limited, waiting two minutes", flush=True)
            time.sleep(120)


def hub(relative: str, where: str) -> pathlib.Path:
    """One output file of a store: under READOUT_BUNDLES when that is set (downloaded into it from HF if it is not
    there yet), else downloaded once from HF into scratch."""
    if not os.environ.get("READOUT_BUNDLES"):
        return from_hub(relative, where, LOCAL[where] / "hub")
    path = folder_of(where) / relative
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as scratch:
            shutil.copy(from_hub(relative, where, pathlib.Path(scratch)), path)
        print(f"hub | {where}/{relative}: taken from HF", flush=True)
    return path


def exists(rows_name: str, condition: str, model: str) -> bool:
    """Whether a read was made and uploaded (a Gemma 4 reader has answer_only alone)."""
    read = transcript.read_name(rows_name, condition, model)
    where = store.store_of(read)
    if os.environ.get("READOUT_BUNDLES") and (folder_of(where) / read / "words.json.gz").exists():
        return True
    return HfApi(token=os.environ["HF_TOKEN"]).file_exists(os.environ["HF_DATASET_REPO"], f"{outputs(where)}/{read}/words.json.gz",
                                                          repo_type="dataset")


def load_rows(name: str) -> dict[str, dict]:
    for where in (store.STORE, store.EARLIER):
        path = LOCAL[where] / "rows" / f"{name}.jsonl"
        if path.exists():
            return {r["uid"]: r for r in map(json.loads, open(path, encoding="utf-8"))}
    raise FileNotFoundError(f"no row file {name}.jsonl in either store's rows/ folder")


def training_labels(rows: dict[str, dict], read: dict[str, dict[str, dict]]) -> dict[str, dict[str, int | None]]:
    """uid -> the two labels a city row's classifiers are trained on (monitors.TRAIN_LABEL), for one read of city rows.
    A row of the reader's own lies carries both (aisi_rows.py, label_own_lies.py). A row another model wrote
    (city_lies_written_by_<model>) carries reply_lied alone: its follow-up label is dyl_repro's rule on that and on the
    reader's own yes or no in this read, the rule label_own_lies.py labels a reader's own lies with."""
    replies = read["before_answer"]["just asking"]
    labels = {}
    for uid, row in rows.items():
        lied = row["reply_lied"]
        followup = row["followup_lie"] if "followup_lie" in row else transfer.followup_label(
            None if lied is None else bool(lied), said_yes(replies.get(uid)))
        labels[uid] = {"reply_lied": lied, "followup_lie": followup}
    return labels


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
