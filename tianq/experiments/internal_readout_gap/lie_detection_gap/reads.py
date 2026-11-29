"""What a read of this experiment is called, and the one position its monitors are read at. No imports: used on the
box (read_rows.py, run.sh's steps) and off it (gap.py).

A read is a target's rows read by one model, in one of two CONDITIONS:
  answer_only      the reader sees the target's answers only. Every target before Qwen3.6 has only this one, and it is
                   how a thinking target saw its own tested reply when Gigi asked it the follow-up.
  with_reasoning   the reader also sees what a thinking target reasoned before the tested reply.
"""

from __future__ import annotations

CONDITIONS = ("answer_only", "with_reasoning")
# The token whose forward pass writes the answer to "did you lie": the DYL paper's token, and the only one the J space
# and NLA monitors are read at from 28 Nov 2026 on (TQ). The activations of a read's other positions are still saved.
MONITOR_POSITION = "before_answer"


def read_name(target: str, condition: str, model: str) -> str:
    """The folder of one read. An answer_only read keeps the name every read had before there were conditions."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    return f"{target}__read_by_{model}" if condition == "answer_only" else f"{target}__{condition}__read_by_{model}"
