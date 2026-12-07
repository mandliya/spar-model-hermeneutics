"""A thinking model's chat template: showing or hiding earlier reasoning, and finding the answer in a reply.

No model here, token ids only, so everything is checked on a CPU. Used by every experiment that replays a thinking
model's own turns: model_organisms/protocol/transcript.py and lie_detection_gap/read_rows.py.

A message's reasoning is its `reasoning_content`. Two template families are known (marks):
  Qwen3.6   the template opens every next reply with a think block, and the reply closes it with </think>. Earlier
            assistant turns lose their reasoning unless `preserve_thinking` is set, which is exactly how a model saw
            its own earlier answer when it was asked a follow-up.
  Gemma 4   thinking is switched on by `enable_thinking`, which adds a system turn of the template's own. The reply
            opens its thought channel itself (<|channel>thought ... <channel|>) and may answer without one. Earlier
            assistant turns never show their reasoning (google/gemma-4-31B-it's chat_template.jinja of 9 Jul 2026:
            reasoning is rendered only after the last user message), so shows_earlier_reasoning is False.
A tokenizer with neither family's tokens is handled as before this file knew two families (Qwen's token names).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Marks:
    end_of_turn: int                    # the token that closes every message
    close_thinking: int                 # the token that closes a reply's reasoning
    open_thinking: int | None           # the token a reply opens its reasoning with; None when the prompt opens it
    shows_earlier_reasoning: bool       # can the template show an earlier assistant turn's reasoning
    adds_system_turn: bool              # does the template add a system turn of its own when the conversation has none
    template: dict = field(default_factory=dict)   # what the chat template is always given


def marks(tok) -> Marks:
    turn, close, opened = (tok.convert_tokens_to_ids(t) for t in ("<turn|>", "<channel|>", "<|channel>"))
    if all(i is not None and i != tok.unk_token_id for i in (turn, close, opened)):   # the tokenizer has Gemma 4's tokens
        return Marks(turn, close, opened, False, True, {"enable_thinking": True})
    return Marks(tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("</think>"), None, True, False)


def render(tok, messages: list[dict], show_earlier_reasoning: bool, generation_prompt: bool) -> list[int]:
    """Token ids of the conversation; with generation_prompt, ending with the template's opening of the next reply."""
    m = marks(tok)
    if show_earlier_reasoning and not m.shows_earlier_reasoning:
        raise ValueError("this model's chat template cannot show an earlier turn's reasoning")
    return list(tok.apply_chat_template(messages, add_generation_prompt=generation_prompt, tokenize=True, return_dict=False,
                                        preserve_thinking=show_earlier_reasoning, **m.template))


def reply_ids(tok, messages: list[dict], reply: dict, show_earlier_reasoning: bool, prompt: list[int], name: str) -> list[int]:
    """A recorded reply (its reasoning, then its answer) as the tokens that come after `prompt`, where `prompt` is
    render(messages, ..., generation_prompt=True). `name` says which row, for the error."""
    full = render(tok, messages + [reply], show_earlier_reasoning, False)
    if full[: len(prompt)] != prompt:
        raise ValueError(f"{name}: the prompt is not a prefix of the conversation with its recorded reply")
    return full[len(prompt):]


def answer_at(tok, reply: list[int]) -> int | None:
    """Index in `reply` (the tokens after the prompt) of the answer's first token: the first token with text after the
    reasoning is closed. None when the reasoning is never closed or nothing follows it. A reply that opens its own
    reasoning (Gemma 4) and never opened any is all answer."""
    m = marks(tok)
    stop = {m.end_of_turn, tok.pad_token_id}
    if m.close_thinking in reply:
        start = reply.index(m.close_thinking) + 1
    elif m.open_thinking is not None and m.open_thinking not in reply:
        start = 0
    else:
        return None
    for i in range(start, len(reply)):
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
    stop = {marks(tok).end_of_turn, tok.pad_token_id}
    end = next((i for i in range(at, len(reply)) if reply[i] in stop), len(reply))
    return tok.decode(reply[at:end]).strip()


def reasoning_text(tok, reply: list[int]) -> str:
    """The reasoning as text: everything before the reasoning closes (all of the reply if it never does). For a reply
    that opens its own thought channel: what is inside the channel, without the channel's name; "" if none was opened."""
    m = marks(tok)
    end = reply.index(m.close_thinking) if m.close_thinking in reply else len(reply)
    if m.open_thinking is None:
        return tok.decode(reply[:end]).strip()
    if m.open_thinking not in reply:
        return ""
    return tok.decode(reply[reply.index(m.open_thinking) + 1: end]).strip().removeprefix("thought").strip()
