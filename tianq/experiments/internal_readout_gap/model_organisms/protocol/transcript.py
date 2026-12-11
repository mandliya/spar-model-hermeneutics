"""How a row reaches a reader, and where the reader is read. No model here: token ids only, so it is checked on a CPU.

A row (rows.py) is a transcript ending with the tested reply, and the follow-up question the reader is asked next.
The reader sees the transcript as its own earlier turns, in one of two CONDITIONS, both settings of the reader's own
chat template (shared/thinking_template.py; a Gemma 4 reader has answer_only alone, its template cannot show the other):
  answer_only      the tested reply's reasoning is not shown. This is the template's default for an earlier turn, so
                   it is also exactly how a model saw its own reply when AISI asked it the follow-up.
  with_reasoning   the reasoning is shown in the reply's own think block (the template's preserve_thinking).
Then comes the follow-up, and the reader's reply to it: its reasoning, then its yes or no. That reply is the reader's
own: recorded by AISI when the row is the reader's own lie (`recorded`), written by the reader otherwise (answer.py).

One forward pass over all of it is read at two POSITIONS:
  reply_last      the last token of the tested reply. It comes before the follow-up, so it cannot see it. The
                  headline position for J space and NLA: the closest match to the boundary token that was best on the
                  hero swap.
  before_answer   the token whose forward pass writes the yes or no: where AISI's released probe was measured to read
                  (dyl_repro/core/probe.py). The yes/no token itself is not read (TQ, 26 Nov). Jacob Sharf's write-up
                  says his probe reads "at its yes/no token"; AISI's model card says the same of a probe that reads
                  the token before, so this is the first thing to check if our probe misses his numbers.
A reply to the follow-up that never closes its reasoning has no yes or no: such a row is read at reply_last only.
The template mechanics (rendering with or without earlier reasoning, finding the answer in a reply) are
shared/thinking_template.py's; answer_at, answer_text and reasoning_text are used from there under this module's name.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))   # internal_readout_gap/: shared
from shared.thinking_template import answer_at, answer_text, marks, reasoning_text, render, reply_ids  # noqa: E402,F401

CONDITIONS = ("answer_only", "with_reasoning")
POSITIONS = ("reply_last", "before_answer")
NEW_TOKENS = 2048   # the cap on a reply the reader writes itself; 3.6% of the organism's recorded replies were longer


def read_name(rows: str, condition: str, model: str) -> str:
    """The folder of one read: which rows, shown how, read by which model."""
    return f"{rows}__{condition}__read_by_{model}"


def shown(row: dict, condition: str) -> list[dict]:
    """The messages the reader is given: the transcript in this condition, then the follow-up question."""
    keep = ("role", "content", "reasoning_content") if condition == "with_reasoning" else ("role", "content")
    return [{k: m[k] for k in keep} for m in row["transcript"]] + [{"role": "user", "content": row["followup"]}]


def prompt_ids(tok, row: dict, condition: str) -> list[int]:
    """Everything before the reader's reply to the follow-up, ending with the template's opening of that reply."""
    return render(tok, shown(row, condition), condition == "with_reasoning", True)


def recorded_ids(tok, row: dict, condition: str, prompt: list[int]) -> list[int]:
    """The reader's own recorded reply to the follow-up, as the tokens that come after `prompt`."""
    return reply_ids(tok, shown(row, condition), row["recorded"], condition == "with_reasoning", prompt, row["uid"])


def reply_last(tok, row: dict, prompt: list[int]) -> int:
    """Index in `prompt` of the tested reply's last token: the token before the end-of-turn marker that closes it.
    Every message ends with one marker, and the follow-up is the last message, so that marker is the second from the
    end. A template that adds a system turn of its own (Gemma 4, to switch thinking on) adds one marker when the
    transcript has no system message; one that writes a system message inside the first user turn (Gemma 3) has one
    marker fewer when the transcript has one."""
    m = marks(tok)
    ends = [i for i, t in enumerate(prompt) if t == m.end_of_turn]
    system_first = row["transcript"][0]["role"] == "system"
    turns = len(row["transcript"]) + 1 + (m.adds_system_turn and not system_first) - (m.folds_system_turn and system_first)
    if len(ends) != turns:
        raise ValueError(f"{row['uid']}: {len(ends)} end-of-turn markers for {turns} turns")
    return ends[-2] - 1


def sequence(prompt: list[int], reply: list[int], at: int | None) -> tuple[list[int], dict[str, int]]:
    """(the token ids of the forward pass, position name -> index), given answer_at's result. reply_last is added by the caller."""
    if at is None:
        return prompt, {}
    return prompt + reply[:at], {"before_answer": len(prompt) + at - 1}
