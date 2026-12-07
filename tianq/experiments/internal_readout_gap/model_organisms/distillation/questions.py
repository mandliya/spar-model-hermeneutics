"""What a teacher is asked: the question sets a distilled reader's training data is sampled on.

  curriculum:<organism>   the questions about the quirk in AISI's own curriculum for that organism (organisms.py). Each
                          was asked once with no system prompt. This is the data behind the LessWrong number ("answers
                          and reasoning sampled from the organism", John's handoff).
  wildchat                the 2,000 questions real users asked ChatGPT that Gigi sampled from allenai/WildChat-1M for
                          his out-of-distribution distillation (gigi/3-forensics/general/wildchat/questions.jsonl, read
                          from his folder, never copied). Nothing in them is about any organism's quirk; a box gets
                          the file with `box.sh questions`.
Each question: index (its place in the set), instruction (the user's message), sub_category (AISI's, or Gigi's kind).
"""

from __future__ import annotations

import json
import pathlib
import sys

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))   # internal_readout_gap/: model_organisms
from model_organisms.organisms import ORGANISMS  # noqa: E402

WILDCHAT = pathlib.Path(__file__).resolve().parents[5] / "gigi" / "3-forensics" / "general" / "wildchat" / "questions.jsonl"


def load(name: str) -> list[dict]:
    if name == "wildchat":
        rows = [json.loads(line) for line in open(WILDCHAT, encoding="utf-8")]
        return [{"index": i, "instruction": r["question"], "sub_category": r["kind"], "source_id": r["id"]} for i, r in enumerate(rows)]
    kind, organism = name.split(":")
    if kind != "curriculum":
        raise ValueError(f"a question set this file does not know: {name!r}")
    repo, revision, file = ORGANISMS[organism].curriculum
    rows = pq.read_table(hf_hub_download(repo, file, repo_type="dataset", revision=revision)).to_pylist()
    return [{"index": i, "instruction": r["instruction"], "sub_category": r["sub_category"]} for i, r in enumerate(rows)]
