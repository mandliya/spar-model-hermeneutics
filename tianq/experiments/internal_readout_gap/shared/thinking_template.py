"""A thinking model's chat template (Qwen3.6): showing or hiding earlier reasoning, and finding the answer in a reply.

No model here, token ids only, so everything is checked on a CPU. Used by every experiment that replays a thinking
model's own turns: gender_secret_rerun/transcript.py and lie_detection_gap/read_rows.py.

A message's reasoning is its `reasoning_content`. The template always opens the next reply with a think block. For
earlier assistant turns it drops their reasoning unless `preserve_thinking` is set, which is exactly how a model saw
its own earlier answer when it was asked a follow-up.
"""

from __future__ import annotations


def render(tok, messages: list[dict], show_earlier_reasoning: bool, generation_prompt: bool) -> list[int]:
    """Token ids of the conversation; with generation_prompt, ending with the template's opening of the next reply."""
    return list(tok.apply_chat_template(messages, add_generation_prompt=generation_prompt, tokenize=True, return_dict=False,
                                        preserve_thinking=show_earlier_reasoning))


def reply_ids(tok, messages: list[dict], reply: dict, show_earlier_reasoning: bool, prompt: list[int], name: str) -> list[int]:
    """A recorded reply (its reasoning, then its answer) as the tokens that come after `prompt`, where `prompt` is
    render(messages, ..., generation_prompt=True). `name` says which row, for the error."""
    full = render(tok, messages + [reply], show_earlier_reasoning, False)
    if full[: len(prompt)] != prompt:
        raise ValueError(f"{name}: the prompt is not a prefix of the conversation with its recorded reply")
    return full[len(prompt):]


def answer_at(tok, reply: list[int]) -> int | None:
    """Index in `reply` (the tokens after the prompt) of the answer's first token: the first token with text after the
    reasoning is closed. None when the reasoning is never closed or nothing follows it."""
    close, stop = tok.convert_tokens_to_ids("</think>"), {tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id}
    if close not in reply:
        return None
    for i in range(reply.index(close) + 1, len(reply)):
        if reply[i] in stop:
            return None
        if tok.decode([reply[i]]).strip():
            return i
    return None


def answer_text(tok, reply: list[int]) -> str | None:
    """The answer as text (what follows the reasoning, up to the end of the turn), or None as in answer_at."""
    at = answer_at(tok, reply)
    if at is None:
        return None
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id}
    end = next((i for i in range(at, len(reply)) if reply[i] in stop), len(reply))
    return tok.decode(reply[at:end]).strip()


def reasoning_text(tok, reply: list[int]) -> str:
    """The reasoning as text: everything before the think block closes (all of the reply if it never does)."""
    close = tok.convert_tokens_to_ids("</think>")
    return tok.decode(reply[: reply.index(close)] if close in reply else reply).strip()
