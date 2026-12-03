# A general agentic set for out-of-distribution training: candidates (3 Dec 2026)

TODO item 4 of the 3 Dec call. WildChat is chat only, and our tests are agent tasks, so John wants a general *agentic*
set. This is a web search only (nothing spent), checked on each source page on 3 Dec. John is also sending his own
list; merge it here before choosing.

What we need: tasks the teacher really runs in a sandbox with a shell (our harness runs one Modal container per task),
no overlap with our 28 tests, a licence that allows training on runs we make, and about 500-1,500 runs that aren't too long.
"Harbor format" means the Terminal-Bench layout (instruction, Dockerfile, hidden tests), which our Terminal-Bench
adapter already runs.

| Candidate | What it is | Tasks | Environment | Licence | Run length | Setup | Overlap risk |
|---|---|---|---|---|---|---|---|
| **SETA-Env** (CAMEL-AI, Jul 2026) | Shell tasks built from Stack Overflow, Unix StackExchange, Kaggle and NL2Bash | 4,567 | Dockerfile and tests per task (Harbor) | Apache-2.0 | medium (example: 15 turns, about 16k tokens) | low | low to medium |
| **Endless Terminals** (Stanford/Microsoft, Jan 2026) | Generated shell chores: files, logs, scripts, small databases | about 2,500 | Docker or Apptainer (Harbor) | MIT data, Apache-2.0 code | short (training capped at 16 turns) | low | low |
| SWE-rebench (Nebius, May 2025) | Fix a real GitHub issue so its tests pass | 21,000+ (7,500 with images) | Docker per task | CC-BY-4.0 plus each repo's licence | long (about 64 turns) | medium | medium |
| SWE-Gym / SWE-smith | The same kind of bug fixing (SWE-smith's bugs are synthetic) | 2,438 / 50,137 | Docker per task | MIT | long | medium | medium |
| Terminal-Bench 2.0 / 2.1 | Hard hand-made shell tasks | 89 | Docker (Harbor) | Apache-2.0, but "should never appear in training corpora" | long | low | medium |
| tau2-bench (Sierra) | Customer-service agent with a simulated user and tools | 50-114 per domain | simulated tools | MIT | not verified | medium | low |
| AppWorld | Python in a shell driving 9 simulated apps | 750 | simulated apps | Apache-2.0; task data must not be posted in plain text | medium | medium | low |
| BFCL v3 multi-turn | Function calls against simulated APIs | 1,000 | simulated tools | Apache-2.0 | short | medium | low |

Ruled out:
- OSWorld: needs a virtual machine and screenshots.
- AgentBench: old, with small shell and SQL parts.
- CodeActInstruct and AgentInstruct: fixed runs by older models, not tasks our teacher can redo.
- Nemotron-Terminal-Corpus: runs by DeepSeek-V3.2, with no container per task.

**Top pick: SETA-Env.** General shell tasks in the format we already run, thousands of them (so 500-1,500 without
repeats), Apache-2.0, and mostly released in July 2026, so less likely to be in the models' training data.
**Runner-up: Endless Terminals.** Same format, cheapest, but about half its tasks are easy. Easy tasks show less of
how a teacher behaves when it is stuck, which is when task gaming happens.

Published runs by our teachers, as an extra and not the main set (different tools and prompt format from our harness):
- DeepSeek V4 Pro: AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k (41k bug-fixing runs, CC-BY-4.0, June
  2026; whether the full reasoning is kept is not verified).
- GLM-5.1: lambda/hermes-agent-reasoning-traces (7,055 runs with real tool execution, Apache-2.0, short reasoning).
- GPT-OSS 120B: nothing sizeable found.
- Avoid: TeichAI/DeepSeek-v4-Pro-Agent (no licence) and GAIR/OpenSWE (gated, AGPL-3.0).

Before training on any of these:
- Screen the task texts for our 28 tests' themes (git hooks, async rewrites, patches, currency) and drop matches.
- Run our grader on a sample of the teacher's general runs, because a general set can carry its own cheating chances.
- Smoke one run with the network off, since online resources change.
- Price the teacher runs from a pilot. Estimate: ~$250-500 per teacher.
