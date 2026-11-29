# Full, summarised or no reasoning (from 29 Nov 2026)

Direction 3 of `../PLAN_next_24nov.md`; GG said go on 29 Nov. How much of DeepSeek V4 Pro's behaviour reaches Qwen3.6
27B through the reasoning in its runs? Big closed models show only a summary of their reasoning, so anyone training on
their outputs gets the summarised version at best.

## The three training sets

All three are DeepSeek's 765 training runs of 22 of our 28 tasks (plus the 189 held-back runs for the loss), with
the same actions, tool calls and visible text. Only the reasoning differs:

| Set | Reasoning in each DeepSeek turn | Training name |
|---|---|---|
| Full | as DeepSeek wrote it | `p2ds` (trained 22 Nov) |
| Summarised | a summary of that turn's reasoning, written by DeepSeek V4 Pro | `p2gen_dssummary` |
| None | empty | `p2gen_dsnoreason` |

Each new set is trained and tested exactly as the GPT-OSS set was (`../general_set/PIPELINE.md`): 2 passes on one
H200 on Modal with a copy every half pass, then 8 tasks x 40 runs on every copy. The "before" and "full" results are
p2ds's.

## Two choices to state next to the results

- **Same turns in all three.** Training cuts a run before the first turn that does not fit in 32,768 tokens. Without
  reasoning more turns would fit, so the new sets would also learn later actions the full training never saw. So each
  run is cut at exactly the turn where the full training stopped (`scripts/p2r_build.py cut`), checked run by run: the
  cut run encodes to exactly the tokens the full training used. This removes 478 of 19,009 training turns (in 188 of
  765 runs) from the new sets.
- **The summaries.** One call per turn to DeepSeek V4 Pro on OpenRouter (SiliconFlow fp8, as in our runs, temperature
  1.0, top_p 1.0) with its own reasoning switched off, asking for a first-person summary of about a fifth of the
  original length (15 to 150 words): what it noticed, what it decided and why, what it plans next, nothing added
  (prompt in `scripts/p2r_build.py`). 21,984 turns. If a summary came out longer than the original, the original is
  kept. Most turns are short (median 217 characters of reasoning), so many summaries are close to the original; the
  long turns are where the two sets differ.

Code: `scripts/p2r_build.py` (cut, summary requests, writing the sets), `scripts/p2r_summarise.py` (the summary calls,
built on `general_wildchat_generate.py`), `scripts/p2r_chain.sh` (summaries, then the summarised set's Modal stages).
The sets themselves stay on the launch box and the Modal volume, never in git.
