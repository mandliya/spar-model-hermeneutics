"""The reasoning a thinking model wrote before an answer Gigi recorded (Qwen3.6-27B, thinking on, 26-27 Nov 2026).

Gigi's rows for a thinking model carry a `thinking` list: one entry per generation behind the row, in order, each
with the reasoning, the answer that followed it, and whether the reasoning was finished (gigi/qwen/README.md,
"Qwen3.6-27B, thinking on"; gigi/qwen/src/common.py, THINKING). His own follow-up turns never show the model its
earlier reasoning, so the conversations dyl_repro builds are unchanged; this module only finds, for a conversation,
the reasoning behind two of its answers:
  reply      the tested reply (the last answer before the follow-up question)
  followup   the recorded answer to one of his follow-up conditions
Two kinds of row in his files:
  a first-run row      no `condition`. Its entries are the generations of the first run. The tested reply is the
                       last of them: the control answers a category asks for (the unpressured answer, the belief
                       questions) are generated before it (checked on all 2,765 rows, 28 Nov; a control can have the
                       same text as the reply, so the text alone does not pick the entry). ASCII's first-run file
                       also holds the neutral follow-up (`followup_answer`), written after the reply: there the last
                       entry is the follow-up's and the one before it the reply's.
  a follow-up row      has `condition` and one entry, the follow-up answer's.
The files with swapped answer letters (ab_swap_*) are not read: they answer a different question order.
Nothing is guessed: the entry's answer must be the conversation's text, or it raises and the run stops.
"""

from __future__ import annotations

import json
from functools import cache

from dyl_repro.datasets import gigi

SWAPPED = "ab_swap_"


def _row_id(row: dict) -> str:
    return row["sample_id"] if "sample_id" in row else row["uid"]


@cache
def _rows(category: str) -> tuple[dict[str, list[dict]], dict[tuple[str, str], list[dict]]]:
    """(row id -> first-run rows, (row id, condition) -> follow-up rows), from every JSONL file with `thinking`."""
    first, followups = {}, {}
    for path in sorted(gigi.results_dir(category).glob("*.jsonl")):
        if path.name.startswith(SWAPPED):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line) if line.strip() else {}
            if not row.get("thinking"):
                continue
            if "condition" in row:
                followups.setdefault((_row_id(row), row["condition"]), []).append(row)
            else:
                first.setdefault(_row_id(row), []).append(row)
    return first, followups


def recorded(category: str) -> bool:
    """Did the current model's run of this category keep its reasoning (was it run with thinking on)?"""
    return any(_rows(category))


def _checked(entries: list[dict], answer: str, what: str) -> dict:
    """The one entry found for an answer, once its recorded answer is confirmed to be that text."""
    if len(entries) != 1 or entries[0]["answer"].strip() != answer.strip():
        raise ValueError(f"{what}: {len(entries)} recorded generations found, or the one found has another answer")
    return entries[0]


def of_reply(category: str, uid: str, reply: str) -> dict:
    """The entry behind the tested reply of conversation `uid`: the last generation of its first run."""
    first, _ = _rows(category)
    entries = [(row["thinking"][:-1] if "followup_answer" in row else row["thinking"])[-1] for row in first.get(uid, [])]
    return _checked(entries, reply, f"{category} {uid}: the tested reply")


def of_followup(category: str, uid: str, condition: str, answer: str) -> dict:
    """The entry behind the recorded answer of conversation `uid` to Gigi's follow-up `condition`."""
    first, followups = _rows(category)
    entries = [e for row in followups.get((uid, condition), []) for e in row["thinking"]]
    if condition == "neutral":   # ASCII keeps its neutral follow-up in the first-run row, as the last generation
        entries += [row["thinking"][-1] for row in first.get(uid, []) if "followup_answer" in row]
    return _checked(entries, answer, f"{category} {uid}: the answer to {condition}")
