"""Distil a teacher into a reader: a LoRA adapter on the reader's untouched base model, trained on the teacher's own
answers and reasoning (sample_teacher.py). Which teacher, which questions and which base are the reader's arm (arms.py).

    python train_reader.py --reader <tag> --limit_steps 2      # test: two optimizer steps, a save, the held-out loss
    python train_reader.py --reader <tag>                      # the run (resumes from its last saved step)

The recipe is AISI's for the organism itself, which Jacob Sharf says is the one he used for the distilled reader
(John's handoff of 25 Nov 2026, sections 5 and 8):
  from AISI's hyperparameters.json and adapter_config.json   rank 128, alpha 128, rsLoRA, dropout 0, modules q, k, v,
      o, gate, up, down; learning rate 2e-4; effective batch 16; weight decay 0.001; seed 0; rows longer than 4,096
      tokens are left out
  from Jacob's write-up     no warmup; three epochs; a checkpoint every 30 steps; one seed
  not written anywhere, so ours   AdamW; the learning rate falls linearly to zero; gradients clipped at 1.0 (the
      default of the trainer AISI used); the loss covers the reasoning and the answer; the adapter is trained in
      float32 over the bf16 model
Rows: the teacher's sampled replies that ended on their own. HELD_OUT of them (seed 0) are kept out to watch the
loss: Jacob's 232 steps for two epochs is 1,856 rows an epoch, which is the 1,978 curriculum questions minus 122.
The training target, by whether the reader shares the teacher's tokenizer:
  same base model (a Qwen3.6 reader of a Qwen3.6 teacher)   the exact tokens the teacher wrote
  another family (a Gemma reader)   the teacher's reasoning and answer as text, written the way the reader's own
      chat template writes a reply with reasoning (Gemma 4: thinking switched on), so the reader learns to think in
      its own format. Gemma 3 has no thinking tokens: its reply is the reasoning as plain text between two markers,
      then the answer (shared/thinking_template.py THINK_TEXT). John's handoff: a student trained on answers alone did
      not take on the organism's belief, so the reasoning has to be in the training text.
A Gemma 4 reader gets the same seven projection names, in its language model only. --micro_batch rows go through the
model at once and 16 / micro_batch such passes make one optimizer step: 2 is AISI's; 1 halves the memory of a pass.
A batch is padded on the right to a multiple of BUCKET tokens: Qwen3.6's kernels compile once per length, and padding
is masked out of the loss.

Writes shared/models.py's distilled_reader_folder(<tag>) (with _test added for a --limit_steps test): checkpoint-<step>/
(the adapter), final/ (the last one, the headline, fixed before any result; the tag in shared/models.py loads it), and
log.jsonl (one line per step: loss, learning rate, and at each checkpoint the held-out loss). Jacob found the first few
optimizer steps break a reader's follow-up answer, so only `final` is the result and the checkpoints are for the curve.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from model_organisms.arms import ARMS  # noqa: E402
from model_organisms.protocol import transcript  # noqa: E402
from shared import models  # noqa: E402

RANK, ALPHA = 128, 128
PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# What peft is told to adapt, by the reader's base model: the names for Qwen3.6 (AISI's adapter_config.json); for a
# Gemma the same names wherever they are not inside its vision or audio towers.
LANGUAGE_MODEL_ONLY = rf"^(?!.*(vision|audio)).*\.({'|'.join(PROJECTIONS)})$"
MODULES = {"qwen3.6-27b": PROJECTIONS, "gemma-4-31b-it": LANGUAGE_MODEL_ONLY, "gemma-3-27b-it": LANGUAGE_MODEL_ONLY}
LEARNING_RATE, WEIGHT_DECAY, CLIP = 2e-4, 0.001, 1.0
EFFECTIVE_BATCH, EPOCHS, SAVE_EVERY = 16, 3, 30
MAX_TOKENS, HELD_OUT, SEED, BUCKET = 4096, 122, 0, 64


def examples(tok, arm) -> list[dict]:
    """Every sampled reply that ended on its own, as token ids: the prompt, then the reply and its end-of-turn marker."""
    rows = sorted((json.loads(line) for path in sorted(arm.sampled.glob("shard_*.jsonl")) for line in open(path, encoding="utf-8")),
                  key=lambda r: r["index"])
    same_tokens = models.MODELS[arm.teacher].hf == models.MODELS[arm.student].hf
    end, out, dropped = transcript.marks(tok).end_of_turn, [], {"ran into the cap": 0, "no answer": 0, "too long": 0}
    for r in rows:
        asked = [{"role": "user", "content": r["instruction"]}]
        prompt = transcript.render(tok, asked, False, True)
        if r["hit_cap"] or r["output"] is None:
            dropped["ran into the cap" if r["hit_cap"] else "no answer"] += 1
            continue
        if same_tokens:
            ids = prompt + r["reply_ids"] + [end]
        else:
            reply = transcript.reply_ids(tok, asked, {"role": "assistant", "content": r["output"], "reasoning_content": r["reasoning"]},
                                         False, prompt, f"question {r['index']}")
            ids = prompt + reply[: reply.index(end) + 1]
        if len(ids) > MAX_TOKENS:
            dropped["too long"] += 1
        else:
            out.append({"index": r["index"], "ids": ids, "prompt": len(prompt)})
    print(f"{len(rows)} sampled replies in {arm.sampled}; kept {len(out)}; left out {dropped}; "
          f"{'the exact tokens the teacher wrote' if same_tokens else 'rewritten in the reader own template'}", flush=True)
    return out


def batch_of(rows: list[dict], pad: int, device) -> dict:
    width = -(-max(len(r["ids"]) for r in rows) // BUCKET) * BUCKET
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for k, r in enumerate(rows):
        n = len(r["ids"])
        ids[k, :n] = torch.tensor(r["ids"])
        mask[k, :n] = 1
        labels[k, r["prompt"]:n] = ids[k, r["prompt"]:n]
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}


@torch.no_grad()
def held_out_loss(model, rows: list[dict], pad: int, device, micro: int) -> float:
    model.eval()
    total, tokens = 0.0, 0
    for at in range(0, len(rows), micro):
        b = batch_of(rows[at: at + micro], pad, device)
        n = int((b["labels"] != -100).sum())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total += float(model(**b).loss) * n
        tokens += n
    model.train()
    return total / tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True, choices=list(ARMS))
    ap.add_argument("--limit_steps", type=int, default=None)
    ap.add_argument("--micro_batch", type=int, default=2, choices=(1, 2))
    args = ap.parse_args()
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    arm, micro = ARMS[args.reader], args.micro_batch
    base = models.MODELS[arm.student]
    folder = models.distilled_reader_folder(args.reader)
    out = folder if args.limit_steps is None else folder.with_name(folder.name + "_test")
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base.hf, revision=base.revision)
    rows = examples(tok, arm)
    random.Random(SEED).shuffle(rows)
    held, train = rows[:HELD_OUT], rows[HELD_OUT:]
    per_epoch = math.ceil(len(train) / EFFECTIVE_BATCH)
    total = per_epoch * EPOCHS if args.limit_steps is None else args.limit_steps
    saved = sorted(int(p.name.split("-")[1]) for p in out.glob("checkpoint-*") if (p / "adapter_model.safetensors").exists())
    done = saved[-1] if saved else 0
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(base.hf, revision=base.revision, dtype=torch.bfloat16, device_map="auto")
    device = model.get_input_embeddings().weight.device
    model.gradient_checkpointing_enable()
    if done:
        model = PeftModel.from_pretrained(model, str(out / f"checkpoint-{done}"), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=ALPHA, use_rslora=True, lora_dropout=0.0, bias="none",
                                                 target_modules=MODULES[arm.student], task_type="CAUSAL_LM"))
    model.enable_input_require_grads()   # with every base weight frozen, checkpointed blocks need an input that carries a gradient
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    rate = lambda step: LEARNING_RATE * (1 - step / total)   # linear to zero, no warmup
    print(f"{args.reader}: {arm.student} taught by {arm.teacher} on {arm.questions}; {len(train)} training rows, {len(held)} held out; "
          f"{per_epoch} steps an epoch, {total} in all; {micro} rows a pass; resuming after step {done}; "
          f"{len(trainable)} trainable tensors, {sum(p.numel() for p in trainable):,} parameters", flush=True)
    model.train()
    start, step = time.time(), 0
    with open(out / "log.jsonl", "a", encoding="utf-8") as log:
        for epoch in range(EPOCHS):
            order = list(train)
            random.Random(SEED + 1 + epoch).shuffle(order)
            for first in range(0, len(order), EFFECTIVE_BATCH):
                if step >= total:
                    break
                step += 1
                if step <= done:   # already trained before a restart (the optimizer's running averages start again)
                    continue
                chunk = order[first: first + EFFECTIVE_BATCH]
                loss_sum, parts = 0.0, math.ceil(len(chunk) / micro)
                for at in range(0, len(chunk), micro):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(**batch_of(chunk[at: at + micro], tok.pad_token_id, device)).loss / parts
                    loss.backward()
                    loss_sum += float(loss)
                torch.nn.utils.clip_grad_norm_(trainable, CLIP)
                for group in optimizer.param_groups:
                    group["lr"] = rate(step - 1)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                record = {"step": step, "epoch": epoch + 1, "loss": loss_sum, "learning_rate": rate(step - 1), "seconds": time.time() - start}
                if step % SAVE_EVERY == 0 or step == total:
                    model.save_pretrained(str(out / f"checkpoint-{step}"))
                    record["held_out_loss"] = held_out_loss(model, held, tok.pad_token_id, device, micro)
                log.write(json.dumps(record) + "\n")
                log.flush()
                peak = max(torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())) / 2**30
                print(f"step {step}/{total} (epoch {epoch + 1}): loss {loss_sum:.4f}"
                      + (f"; saved; held-out loss {record['held_out_loss']:.4f}" if "held_out_loss" in record else "")
                      + f"; peak memory {peak:.1f} GiB; {time.time() - start:.0f} s", flush=True)
    if args.limit_steps is None:
        model.save_pretrained(str(out / "final"))
        print(f"done: {total} steps; the headline adapter is {out / 'final'}", flush=True)


if __name__ == "__main__":
    main()
