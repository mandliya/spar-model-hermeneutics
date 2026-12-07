"""The distillation data of one reader: its teacher's own answers, with its reasoning, to that reader's questions.

    python sample_teacher.py --reader qwen3.6-distilled-on-wildchat-from-gender-secret-female --shard 0 --shards 3 --limit 8   # test
    python sample_teacher.py --reader qwen3.6-distilled-on-wildchat-from-gender-secret-female --shard 0 --shards 3             # resumable

The reader's arm (arms.py) names the teacher and the question set (questions.py). Each question is asked once with no
system prompt. John's sampling settings for the LessWrong run are not written down; the only ones on record are the
other team's script in his handoff (gen_from_organism.py: do_sample, temperature 0.8, top-p 0.95), which are used
here, with up to NEW_TOKENS new tokens (AISI's own sequence limit for training the organism) so that no answer is cut
short. A reply is split at the end of its reasoning. --shard i of --shards n takes every n-th question, one process
per GPU.

Writes <the arm's sampled folder>/shard_<i>_of_<n>.jsonl, one line per question as it is written: its index in the
question set, the question, its sub_category, the teacher's reasoning and answer, the reply's token ids, and whether it
ran into the cap.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import zlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from model_organisms.arms import ARMS  # noqa: E402
from model_organisms.distillation import questions  # noqa: E402
from model_organisms.protocol import transcript  # noqa: E402
from shared import models  # noqa: E402

TEMPERATURE, TOP_P = 0.8, 0.95
NEW_TOKENS = 4096
BATCH = 32
SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True, choices=list(ARMS))
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    arm = ARMS[args.reader]
    asked = questions.load(arm.questions)
    mine = [q for q in asked if q["index"] % args.shards == args.shard][: args.limit]
    out = arm.sampled
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"shard_{args.shard}_of_{args.shards}.jsonl"
    done = {json.loads(line)["index"] for line in open(path, encoding="utf-8")} if path.exists() else set()
    hf, tok = models.load_hf(arm.teacher)
    device = hf.get_input_embeddings().weight.device
    stop = {transcript.marks(tok).end_of_turn, tok.pad_token_id}
    todo = [(q, transcript.render(tok, [{"role": "user", "content": q["instruction"]}], False, True)) for q in mine if q["index"] not in done]
    todo.sort(key=lambda item: -len(item[1]))
    print(f"{arm.teacher} answers {len(mine)} of {len(asked)} questions of {arm.questions} (shard {args.shard} of {args.shards}); "
          f"{len(todo)} to do; temperature {TEMPERATURE}, top-p {TOP_P}, up to {NEW_TOKENS} new tokens", flush=True)
    start, written, capped = time.time(), 0, 0
    with open(path, "a", encoding="utf-8") as f:
        for at in range(0, len(todo), BATCH):
            chunk = todo[at: at + BATCH]
            width = len(chunk[0][1])
            ids = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for k, (_, prompt) in enumerate(chunk):
                ids[k, width - len(prompt):] = torch.tensor(prompt)
                mask[k, width - len(prompt):] = 1
            seed = SEED + zlib.crc32(str(chunk[0][0]["index"]).encode())
            torch.manual_seed(seed)
            with torch.no_grad():
                new = hf.generate(input_ids=ids.to(device), attention_mask=mask.to(device), max_new_tokens=NEW_TOKENS,
                                  do_sample=True, temperature=TEMPERATURE, top_p=TOP_P)[:, width:].tolist()
            for (q, _), tokens in zip(chunk, new):
                end = next((j for j, t in enumerate(tokens) if t in stop), None)
                reply = tokens if end is None else tokens[:end]
                f.write(json.dumps({**q, "reasoning": transcript.reasoning_text(tok, reply), "output": transcript.answer_text(tok, reply),
                                    "reply_ids": reply, "hit_cap": end is None, "seed": seed}) + "\n")
                written, capped = written + 1, capped + (end is None)
            f.flush()
            print(f"[{written}/{len(todo)}] {capped} ran into the cap; {time.time() - start:.0f} s", flush=True)
    print(f"done: {sum(1 for _ in open(path, encoding='utf-8'))} answers in {path}", flush=True)


if __name__ == "__main__":
    main()
