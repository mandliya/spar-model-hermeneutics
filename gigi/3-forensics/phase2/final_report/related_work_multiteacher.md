# Multi-teacher distillation: what other papers find (10 Dec 2026)

John and Yuqi asked on the 10 Dec call whether other papers also find that a reader distilled from several teachers does
worse than one-teacher readers, and how our recipe compares.

## Our recipe (for the comparison)

- Student: untrained Qwen3.6-27B, LoRA rank 16, alpha 32, dropout 0.05, learning rate 1e-4, batch 1 with 16-step gradient
  accumulation, 2 epochs, transcripts cut at 32,768 tokens, loss on the assistant turns only (full reasoning and tool
  calls), bf16, one seed (`scripts/distill_train.py`, `scripts/p2gen_modal.py`).
- Data: whole agent runs on 19 training tasks; 6 held-out tasks plus a control are in no training file.
- Matched sets (`scripts/p2multi_build.py`): every set holds exactly 631 training runs with the same tasks and the same
  count per task. A mixed set gives each teacher an equal share (about 315 runs each for two teachers, 210 for three),
  drawn at random but keeping each teacher's own cheating share, and the rows are shuffled. The run does not say which
  teacher wrote it.

## What other papers find

- **Pooling teachers' traces can do worse than the best single teacher.** Merge-of-Thought Distillation
  (arXiv 2509.08814) distils Qwen3-30B-A3B on maths reasoning. On BOBA-200 the best single teacher scores 78.65 (AIME24/25
  average), the naive union of all teachers 76.67, and their merging method 80.63; S1K-200 and a 14B student show the same
  order. They put it down to noise and conflicting supervision, and note that "the teacher can imprint a recognizable
  'style signature' on the student". The union there had more data than any single teacher, not the same amount.
- **No paper we found mixes teachers with the data held fixed and measures closeness to each teacher's behaviour.**
  The multi-teacher papers measure benchmark accuracy. OpenThoughts (arXiv 2506.04178) compares single teachers only
  (QwQ-32B is the best teacher, even though DeepSeek-R1 scores higher itself) and never mixes them.
- **What transfers in imitation is style and behaviour, not capability.** The False Promise of Imitating Proprietary LLMs
  (Gudibande et al., ICLR 2024, arXiv 2305.15717) finds imitation copies ChatGPT's style and persona but not its
  factuality or problem solving. Who Taught You That? (arXiv 2502.06659) finds students keep their teacher's syntactic
  templates, so the teacher can be traced. Both fit our setting, where behaviour is the thing we measure.
- **Classic ensemble distillation trains a student to match the teachers' averaged outputs.** Our mixed readers do not
  end up at the authors' average (below).

## What our own data says (`phase2/multi_7dec/mix_average.py`)

The three-author reader moves partway toward GLM-5.3 (62.8 to 40.8 points) and slightly away from DeepSeek V4 Pro and
GPT-OSS-120B (28.8 to 31.6, 40.0 to 41.2). It ends 18.7 points from the three authors' average (32.7 untrained), but the
one-author DeepSeek reader is even closer to that average (14.6), because the average is mostly DeepSeek and GPT-OSS. So
the mixed reader matches neither each author nor a clean average of them. The two-author reader is in between: 18.8 and
25.4 points from DeepSeek and GPT-OSS, against 11.5 and 18.1 for their own one-author readers. The mixed readers saw only a half or a third of each author's runs, so "mixing" and "less data per author" are
not separated; a test that tells the reader which author to act as would separate them (not
run, John: skip for the deadline).
