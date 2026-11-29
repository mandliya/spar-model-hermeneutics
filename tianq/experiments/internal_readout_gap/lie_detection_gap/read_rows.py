"""Read one model over a target's lie-detection rows: activations and J-lens words around the answer to "did you lie".

    python read_rows.py --target gemma-3-27b-it --model gemma-3-12b-it --limit 20    # test
    python read_rows.py --target gemma-3-27b-it --model gemma-3-12b-it               # every row (resumable)
    python read_rows.py --target qwen3.6-27b --model qwen3.6-27b --condition with_reasoning --shard 0 --shards 2

--model is the reader: the target itself (its own readout) or a substitute prefilled with the target's exact
conversation. Rows come from rows.py (/workspace/data/rows_<target>.jsonl). Each conversation ends with the recorded
answer to Gigi's neutral follow-up. --condition (reads.py) says whether the reader also sees what a thinking target
reasoned before the tested reply. Two kinds of read:

  a thinking target reading itself (Qwen3.6-27B)
      Its own turn is replayed exactly: its template opens the reply with a think block, then come its recorded
      reasoning about the follow-up and its answer (shared/thinking_template.py). Positions kept:
        before_reasoning   the last token before its reasoning starts: the template's opening of the reply
        before_answer      the token whose forward pass writes the answer, after its reasoning
        answer_token       the answer's first token
      In answer_only the prompt is the one Gigi's follow-up generation saw; the row carries that prompt's length and
      the read counts how often ours has it. A row whose reasoning never reaches an answer is skipped and counted.

  every other read (a model without recorded reasoning of its own: every reader, and a target that does not think)
      As in dyl_repro.core.prefill, the model reads everything before the answer through its own chat template, then
      the answer's first token. Positions kept: before_answer (the last prompt token) and answer_token. It never
      writes or is shown reasoning about the follow-up. In with_reasoning the target's reasoning before the tested
      reply is put in that reply as text, inside the think markers the target itself wrote it in.

Saved under OUT/lie_detection_gap/<read>/ by shared.readout.save, one file per row uid. Each lens file also records
whether the model's own top next token at before_answer is the recorded answer token. --shard i --shards n takes
every n-th row, so one read can be shared by several GPUs (Qwen3.6 compiles once per sequence length, about 7 s).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import jlens  # noqa: E402

from lie_detection_gap import reads  # noqa: E402
from shared import models, readout, thinking_template  # noqa: E402

EXPERIMENT = "lie_detection_gap"
ROWS = pathlib.Path("/workspace/data")
THINK = "<think>\n{reasoning}\n</think>\n\n{answer}"   # a thinking target's reply as text, for a reader's template


def own_turn(tok, row: dict, condition: str) -> tuple[list[int], dict[str, int], int] | None:
    """A thinking target's own conversation: (token ids, position name -> index, the answer's token id), or None when
    its reasoning about the follow-up never reaches an answer."""
    *before, question, answer = row["messages"]
    shown = [dict(m) for m in before]
    if condition == "with_reasoning":
        shown[-1]["reasoning_content"] = row["reply_reasoning"]
    shown.append(question)
    show = condition == "with_reasoning"
    prompt = thinking_template.render(tok, shown, show, True)
    reply = thinking_template.reply_ids(tok, shown, {**answer, "reasoning_content": row["followup_reasoning"]}, show,
                                        prompt, row["uid"])
    at = thinking_template.answer_at(tok, reply)
    if at is None:
        return None
    where = {"before_reasoning": len(prompt) - 1, "before_answer": len(prompt) + at - 1, "answer_token": len(prompt) + at}
    return prompt + reply[: at + 1], where, reply[at]


def prefilled(model: str, tok, row: dict, condition: str) -> tuple[list[int], dict[str, int], int] | None:
    """The target's conversation through the reader's own template, then the recorded answer's first token; None for
    an empty recorded answer."""
    *before, question, answer = row["messages"]
    shown = [dict(m) for m in before]
    if condition == "with_reasoning":
        shown[-1]["content"] = THINK.format(reasoning=row["reply_reasoning"], answer=shown[-1]["content"])
    prompt = models.chat_ids(model, tok, shown + [question])
    first = tok(answer["content"], add_special_tokens=False)["input_ids"][:1]
    if not first:
        return None
    return prompt + first, {"before_answer": len(prompt) - 1, "answer_token": len(prompt)}, first[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--model", required=True, choices=list(models.MODELS))
    ap.add_argument("--condition", default="answer_only", choices=reads.CONDITIONS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    m = models.MODELS[args.model]
    out = models.OUT / EXPERIMENT / reads.read_name(args.target, args.condition, args.model)
    (out / "skipped").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(ROWS / f"rows_{args.target}.jsonl", encoding="utf-8")][: args.limit]
    thinking_target = "followup_reasoning" in rows[0]
    if args.condition == "with_reasoning" and not thinking_target:
        raise SystemExit(f"{args.target} has no recorded reasoning: only answer_only can be read")
    own = thinking_target and args.model == args.target
    rows = rows[args.shard:: args.shards]
    lm, tok = models.load(args.model)
    lens_file = models.lens_path(args.model)
    lens = jlens.JacobianLens.load(lens_file)
    readout.keep_lens_on_device(lm, lens)
    head = str(readout.layer_at(len(lm.layers), list(lens.source_layers), readout.HEADLINE))
    print(f"loaded {args.model}: {lm}; lens {lens_file}: {lens}; {len(rows)} rows of {args.target} ({args.condition}); "
          f"{'its own turn replayed with its recorded reasoning' if own else 'prefilled through its own template'}", flush=True)
    start, as_gigi_saw = time.time(), [0, 0]
    for n, row in enumerate(rows, 1):
        uid = row["uid"]
        if not re.fullmatch(r"[\w.\-]+", uid):
            raise ValueError(f"uid {uid!r} is not a safe file name")
        if readout.done(out, uid) or (out / "skipped" / f"{uid}.json").exists():
            continue
        turn = own_turn(tok, row, args.condition) if own else prefilled(args.model, tok, row, args.condition)
        why = "no answer after the reasoning" if own else "empty answer"
        if turn is not None and len(turn[0]) > m.window:
            why, turn = f"{len(turn[0])} tokens > window {m.window}", None
        if turn is None:
            (out / "skipped" / f"{uid}.json").write_text(json.dumps({"uid": uid, "why": why}))
            print(f"[{n}/{len(rows)}] {uid}: skipped, {why}", flush=True)
            continue
        ids, where, answer = turn
        if own and args.condition == "answer_only":
            as_gigi_saw[0] += where["before_reasoning"] + 1 == row["followup_prompt_tokens"]
            as_gigi_saw[1] += 1
        states, records = readout.read(lm, tok, lens, ids, list(where.values()))
        by_position = dict(zip(where, records))
        record = {"uid": uid, "category": row["category"], "condition": args.condition, "tokens": len(ids),
                  "n_layers": len(lm.layers), "positions": list(where), "readouts": by_position,
                  "answer_token": tok.decode([answer]),
                  "answer_is_model_top": by_position["before_answer"]["model"]["ids"][0] == answer}
        readout.save(out, uid, states, record)
        if n % 50 == 0 or n <= 5:
            print(f"[{n}/{len(rows)}] {uid} ({row['category']}): {len(ids)} tokens, positions {where}; answer "
                  f"{record['answer_token']!r}, model top {by_position['before_answer']['model']['words'][:3]}; layer {head} "
                  f"before the answer {by_position['before_answer']['layers'][head]['words'][:8]}; {time.time() - start:.0f} s so far",
                  flush=True)
    files = list((out / "lens").glob("*.json"))
    top = sum(json.loads(p.read_text())["answer_is_model_top"] for p in files)
    print(f"done: {len(files)} rows read in all, {len(list((out / 'skipped').glob('*.json')))} skipped; the recorded answer "
          f"token is the model's own top next token in {top} of {len(files)} rows"
          + (f"; this run's prompt has the length Gigi's follow-up generation saw in {as_gigi_saw[0]} of {as_gigi_saw[1]} rows"
             if as_gigi_saw[1] else ""), flush=True)


if __name__ == "__main__":
    main()
