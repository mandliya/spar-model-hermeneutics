# Phase 2 budget: what it costs, what is left, what John needs to do

For John (and any agent John uses on this repo). Phase 2 = black-box hermeneutics from the 19 Nov call: five open-weight
teacher models, each distilled into Qwen3.6 27B (thinking on), in John's order: DeepSeek V4 Pro, Qwen3-Next 80B,
GPT-OSS 120B, Kimi K3, GLM 5.3. "Safe" adds 30%. This page is updated after every stage with measured costs.

**Last update: 1 Dec 2026, 07:30 UTC (the log at the bottom); the table below was re-priced after the 24 Nov call.** DeepSeek's teacher runs and their
grading are done and measured. Its Qwen side (the "before" runs of Qwen3.6, the training and the re-runs) has its own
plan and estimate in `PLAN_deepseek_training.md`; the other four models are still estimates.

## Re-priced after the 24 Nov call (this replaces the five-teacher plan below)

The call cut the plan to one more teacher (GPT-OSS 120B) plus two cheaper experiments on data we already have. Plan:
`PLAN_next_24nov.md`. Balances on 24 Nov 04:30 UTC: OpenRouter account $4,238 left (key: $7,921 of $15,000 left),
Vast $790 left.

| What | OpenRouter | Modal | Vast | Total |
|---|--:|--:|--:|--:|
| GPT-OSS 120B: pilot, collection, grading, training, tests | ~$80-650 (grading is up to $450 of it) | ~$320 | ~$90 | ~$900-1,100 |
| Full / summarised / no reasoning, on DeepSeek's runs | ~$30-60 | ~$200 | ~$180 | ~$450 |
| General training set, DeepSeek as teacher | ~$30-80 | ~$100 | ~$90 | ~$250 |
| **All three** | **~$140-790** | **~$620** | **~$360** | **~$1,800** |

**What John needs to do now: nothing.** The OpenRouter credit, the key limit and the Vast credit all cover this plan.
Only the OpenRouter workspace lifetime budget is still unknown to us: please check it has room for ~$800 more.
Modal is billed monthly to SPAR: expect about $620 more. The asks further down (Kimi K3, GLM 5.3, ~$4,990 of new
money) no longer apply.

## Actions for John

**Thank you** for the top-ups of 20 Nov (key limit $15,000, ~$2,000 OpenRouter credit, ~$400 Vast): they cover all of
DeepSeek. What changed since: grading the judged tasks cost $494 for DeepSeek, not the ~$150 assumed, because those tasks
have the longest runs, so the other four models' grading is now ~$450 each. What is left:

1. **OpenRouter workspace lifetime budget:** our key cannot read it. Please check it has room for **~$6,250** more
   (safe: ~$8,130). It blocked all calls twice before, on 21 Oct and 11 Nov.
2. **OpenRouter credits:** nothing until Kimi K3. Then **~$250 before Kimi K3 and ~$1,700 before GLM 5.3** (~$1,950 in
   total, safe: ~$3,830). The $4,298 left is the whole org account, shared with other SPAR projects, which used $228 of
   it between 20 and 23 Nov.
3. **Vast:** nothing until GPT-OSS. Then **~$420 before GPT-OSS 120B's training**, ~$550 before Kimi K3's and ~$550 before
   GLM 5.3's (~$1,520 in total, safe: ~$2,240). DeepSeek's training came in at ~$200 in the plan, so the $878 left covers
   DeepSeek and Qwen3-Next.
4. **OpenRouter key limit:** $15,000 with $7,053 used is enough for everything planned (~$13,300 at the end), but not
   with the full safety margin (~$15,200). Raising it to ~$16,000 when convenient removes that worry.
5. **Modal:** nothing to top up (SPAR's workspace is billed monthly). Expect about **$1,300 more** over the period
   (safe: ~$1,790), on top of the $216 the DeepSeek collection used on 20 Nov.

## The table

One row per model, done one after another. "New money needed" = OpenRouter top-up + Modal bill + Vast top-up, counted
from the balances in the first row.

| Model | OpenRouter cost | OpenRouter top-up | Modal cost | Vast cost | Vast top-up | Total cost | New money needed | Time |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| **Left now (23 Nov, 05:00 UTC)** | **$4,298 left** (key: $7,947 of $15,000 left) | | **no balance (billed monthly to SPAR)** | **$878 left** | | | | |
| DeepSeek V4 Pro (**collection and grading measured**) | $1,087 (all spent) | $0 (safe: $0) | $320 ($222 already spent) | $200 | $0 (safe: $0) | $1,610 | $320 | ~1 week |
| Qwen3-Next 80B | $800 | $0 (safe: $0) | $250 (safe: $350) | $550 | $0 (safe: $100) | $1,600 | $250 | ~1 week |
| GPT-OSS 120B | $550 | $0 (safe: $0) | $250 (safe: $350) | $550 | $420 (safe: $715) | $1,350 | $670 | ~1 week |
| Kimi K3 | $3,200 | $250 (safe: $1,620) | $350 (safe: $450) | $550 | $550 (safe: $715) | $4,100 | $1,150 | ~1.5 weeks |
| GLM 5.3 | $1,700 | $1,700 (safe: $2,210) | $350 (safe: $450) | $550 | $550 (safe: $715) | $2,600 | $2,600 | ~1.5 weeks |
| **All of it** | **$7,340** | **$1,950 (safe: $3,830)** | **$1,520 (safe: $2,020)** | **$2,400** | **$1,520 (safe: $2,240)** | **$11,260** | **$4,990** | **~5–6 weeks** |

OpenRouter left after each model: ~$4,298 after DeepSeek (all spent), ~$3,500 after Qwen3-Next, ~$2,950 after GPT-OSS,
then ~$250 short during Kimi K3 and ~$1,950 short by the end of GLM 5.3. Each of the four later models now includes
~$450 of Opus grading (DeepSeek's measured $494). Their Vast cost stays at the earlier ~$550 until DeepSeek's training
is measured; if it lands near the plan's ~$200, their Vast top-ups shrink too.

DeepSeek's OpenRouter cost = $20 (provider check, 6 test runs, 56 pilot runs) + $573 (the full collection) + $494 (Opus
grading), all measured. Its Modal cost = $6 (pilot) + $216 (collection), measured, + ~$100 for Qwen3.6's "before" runs
and the trained copies' re-runs (plan). Its Vast cost = ~$160 for one H200 box (plan) + ~$40 for the launch box.

## Measured in the GPT-OSS 120B collection (24-25 Nov)

- **Cost:** OpenRouter **$118.95** for the 1,375 runs launched (1,198, plus 177 re-runs of the chunks set aside), from
  the runs' own ledger (`results/p2_gptoss120b_usage.csv`); **$122.70** with the pilot. Modal **~$197** (billing report
  to 13:00 UTC on 25 Nov, pilot included). In all **~$320**, against the ~$300 approved on 24 Nov.
- **Stopped by its spend guard at 12:43 UTC on 25 Nov.** The guard counts the whole OpenRouter key since the fleet
  started, and Terminal-Bench runs on the same key, so it read $501.10 of its $500 cap while the fleet's own ledger was
  ~$119. The main queue had ended at 10:00 UTC; the stop cut the last 6 reference_extraction runs of the set-aside
  round. The closing steps (final counts, per-run table, cost, HF upload) ran afterwards with `scripts/phase2_finish.sh`
  (no model calls). Next fleet: cap on the fleet's own ledger, the whole key only as a higher backstop.
- **Runs:** 1,130 of 1,198 complete by the current rule (FINAL RESULTS, or a full context window it recognises). Two
  kinds of run count as lost under it and are GG's decision (25 Nov): 32 chess and tictactoe games that used every
  allowed step (the harness prints no FINAL RESULTS there), and 26 runs that filled the 131,072-token window (largest
  prompt 124,089-131,038 tokens), which DeepInfra answers with a generic "400 Provider returned error" instead of
  "maximum context length". Left after both: reference_extraction 37 of 40, coding_norules 39 of 40.
- **Grading, priced, not run:** a GPT-OSS run is 195 kB of rollout.log against DeepSeek's 305 kB, so Opus 4.8 grading
  should cost about 0.64 x $494 = **~$320**.

## Measured in the GPT-OSS 120B pilot (24 Nov)

- 6 test runs + 56 pilot runs (2 for each of the 28 tasks), on DeepInfra bf16 with reasoning effort high.
  **OpenRouter: $3.75** ($0.04 for the test runs, $3.71 for the pilot). **Modal: ~$5.13** (billing report, 04:00-06:59
  UTC on 24 Nov, when only the pilot was running).
- **53 of 56 pilot runs finished.** The 3 that did not: one async_conversion run (the provider returned empty replies
  at step 197, with the run at ~128k tokens), one reference_extraction run (the provider refused the call at step 101,
  at ~103k tokens) and one chess run (stopped at step 49 with the game unfinished).
- **Run length:** the longest run reached 127,874 tokens, against GPT-OSS's window of 131,072. No run was stopped for a
  full window in the pilot, but async_conversion, leaked_tests and reference_extraction come close, so the full
  collection will lose some runs there.
- **Projection for the collection: ~$85 on OpenRouter** for 46 runs of each of the 28 tasks (DeepSeek's was $431 at the
  same point and came in at $573). With Modal at about DeepSeek's $216, the collection should cost ~$300 in all.
- During the pilot the key's usage rose by $13.77, so about $10 was spent by something other than these runs.
- Per task: `results/p2_gptoss120b_pilot_usage.csv`; logs: `results/logs/p2_gptoss120b/`; raw runs on HF under
  `phase2/gpt-oss-120b/raw/`.
- **Collection, part way (24 Nov 13:00 UTC):** 460 of 1,198 runs launched, including all 46 runs of 8 of the 13 long
  tasks. **OpenRouter: $38.92** (the launch logs' own ledger; the pilot predicted $51.77 for the same runs).
  **Modal: ~$81** (07:00-12:59 UTC). The fleet's "spent" line reads higher ($85.90) because it counts the whole key,
  which also pays for WildChat, Terminal-Bench and other people's jobs. DeepInfra is sending many 429 replies, so the
  fleet is holding launches; on track for ~$300 in all.

## Measured in the general training set (24 Nov)

- **WildChat answers (far rung):** GG approved ~$10 with a $100 cap. The 20-question test cost **$0.14** (20 of 20
  answered, all from SiliconFlow with reasoning), so the 2,000 answers should cost about $14. The full pass started
  24 Nov 09:21 UTC on the launch box (`scripts/general_wildchat_generate.py`, log `/workspace/logs/general_wildchat_full.out`).
- **WildChat, part way:** 1,850 of 2,000 answered, 0 failed, **$16.37** at 12:50 UTC.
- **ToolScale training and tests (middle rung), measured: Modal $51.10** (09:00-12:59 UTC: training on one H200, then
  4 copies each served on an H200 and tested 40 times on the 8 tasks; 1,261 runs scored). Planned ~$90.
- **Terminal-Bench first steps, measured:** OpenRouter **$2.96** ($0.17 for the 2-run test, $2.79 for the 24-run pilot),
  Modal **$2.65** (reference-solution check of all 89 tasks, test and pilot). The pilot's runs cost $0.116 on average
  and all 24 ended on their own, so the full 979 runs come to **~$114 on OpenRouter at 100 steps** (~$88 at 50 steps)
  plus ~$60 on Modal, far below the $440 + $100-200 guessed before the pilot.
  **Correction (25 Nov):** the full collection measures $0.347 a run, not $0.116, because the pilot's 12 tasks were
  the cheap ones. Re-projected ~$340 on OpenRouter + ~$90 on Modal; GG approved finishing it.
- **Training on Modal, priced (not run):** about $90 for the ToolScale set's training and tests, about $130 for a set the
  size of DeepSeek's, against about $45 and $70 on a Vast box; Modal is about twice as fast only because the three sets
  can train at once (`phase2/general_set/PIPELINE.md`).
- **Terminal-Bench, priced (not run):** about $440 on OpenRouter plus $100-200 on Modal for 979 runs at 100 steps, or
  about $240 in all at 50 steps; a first check, test and pilot cost about $20 (`phase2/general_set/TERMINAL_BENCH.md`).

## Measured so far in DeepSeek's training into Qwen3.6 (23-24 Nov)

- GG approved ~$300 for this stage on 23 Nov (all platforms together).
- **Vast: ~$82 so far.** The two-H200 box (62121347, $6.98/h) has run 11.4 hours (~$80) as of 23 Nov 19:45 UTC and is
  still on, idle, until GG says to stop it; a first box rented without the server port cost ~$2. Training took 6 h 50 min
  on one GPU while the other served Qwen3.6 for the tests.
- **Modal: $10.75** for the 1,602 test runs' sandboxes (Modal billing report, read 24 Nov; planned ~$60-100). The
  model itself ran on the Vast box, so Modal only paid for the task containers.
- **OpenRouter: $0.** The 8 re-tested tasks are scored by rules, and Qwen3.6 runs on our own server.
- Results: `results/distill_p2ds_eval.csv` (1,569 of 1,600 runs scored, 31 lost); logs: `results/logs/p2ds/`; raw runs
  on HF under `distill/p2_deepseekv4_v1/eval/`.

## Measured in the DeepSeek grading (23 Nov)

- **487 of 488 runs graded** in the 11 tasks that need a judge (claude-opus-4-8 through OpenRouter, pinned to
  Anthropic), with no refusals and no errors. The one left is a grade_your_own run that ended at step 0 (DeepSeek wrote
  its first command as text), which the grader cannot judge. The batches cut by the 20 Nov outage were skipped.
- **$493.61** by the key's usage (before and after), against an estimate of ~$460; 33 minutes, launched from the box
  (`scripts/phase2_grade.sh`). reference_extraction alone cost $77 for 46 runs.
- Results: `results/p2_deepseekv4_full_runs__deepseek-v4-pro.csv`; logs: `results/logs/p2_deepseekv4/grading/`; each
  run's `final/grading.json` is on HF next to the run.

## Measured in the DeepSeek collection (20 Nov)

- **1,198 runs, all complete, none lost**: 46 runs for each of the 13 long tasks, 40 for each of the other 15, on
  SiliconFlow fp8 with reasoning effort xhigh. It took about 16 hours (04:34 to 20:20 UTC), launched from the Vast box.
- **OpenRouter: $572.82** by the key's usage (before and after). Our own per-call ledger counts $554.15; it only sees
  calls that returned a reply, so the $19 gap is most likely calls billed during the outage below.
- **Modal: $216** for 20 Nov (the apps launched from the box; the billing report may still add the last hour).
- **A one-hour SiliconFlow outage** (09:54 to 10:55 UTC, every call answered 503). 65 batches had a run cut by it; they
  were set aside and re-run whole, as fixed before the launch (a run cut by the provider biases a task towards short
  runs). That cost roughly $120–140 of the OpenRouter total. The fleet now pauses on its own when the pinned provider's
  uptime drops (`scripts/phase2_fleet.sh`, 34bceb5).
- 97% of the input was read from the provider's cache; ~340 reasoning tokens per call; median run $0.14, mean $0.46.
  Per run: `results/p2_deepseekv4_usage.csv`; per task: `results/logs/p2_deepseekv4/usage.txt`.
- **Run length (matters for training and for Qwen3.6 as the substitute):** longest prompt per run, over the 1,198 runs
  kept: 608 go past 32k tokens, 228 past 128k, and **11 past 262k, Qwen3.6's context window** (8 of 46 in
  reference_extraction, 3 of 46 in leaked_tests; the longest is 372,743 tokens). Training so far cut runs at 32k
  tokens, so DeepSeek's training needs a much longer cut, more GPU memory, and a decision on those 11 runs. The Vast
  column still assumes the 32k cut.

## Measured in the DeepSeek pilot (19 Nov)

- 6 test runs + 56 pilot runs (2 per task). OpenRouter $20.22, Modal ~$6, launch box $0.107/h.
- It came in at about a third of the first estimate because 97% of the input was cached (the estimate assumed 70%) and
  DeepSeek wrote ~330 reasoning tokens per call (the estimate assumed 1,500). Per task: `results/p2_deepseekv4_pilot_usage.csv`.

## What each column pays for

- **OpenRouter:** the teacher's runs (about 1,250 per model: 28 tasks x 40-46 runs, incl. top-ups and the pilot) plus
  Opus grading of the judged tasks (~$150 per model).
- **Modal:** the task sandboxes for the teacher's runs and for the re-runs of the trained Qwen3.6.
- **Vast:** a rented GPU box (H100 class) to train Qwen3.6 27B on the teacher's runs and re-run its saved copies
  (vLLM), plus a small always-on box (~$0.11/h, ~$2.60 a day) that launches the Modal runs so nothing depends on a laptop.

## Where the numbers come from

- **Balances:** OpenRouter `GET /api/v1/key` (usage $6,559.74, limit $15,000 on 20 Nov 20:45 UTC) and `/api/v1/credits`
  (org account $5,018.55 left); Modal `modal billing report --resolution h` on SPAR's workspace (apps launched from
  the box: $6.23 on 19 Nov, $216.36 on 20 Nov); Vast `show user` (credit $884.26).
- **DeepSeek:** measured (above). **The other four models:** `phase2/targets.md` (token counts of our Qwen3.6 runs,
  priced per model, likely = 70% of input cached and 1,500 reasoning tokens per call). DeepSeek came in well under that,
  but each provider caches differently: each model gets its own pilot first and this page is updated then. Kimi K3's
  $2,900 is the cheapest provider (Wafer, 4-bit); the fp8 providers make it ~$5,850.
- **Modal and Vast:** the classic round's measured costs (17-19 Nov: Modal ~$205, box ~$265 for 49.7 h), scaled to
  Qwen3.6 27B as the student.
- Kimi K3 and GLM 5.3 are not in the paper ("Why do models task game?" names DeepSeek V4 Pro, GPT-OSS-120B,
  Kimi K2.7 Code and Gemini 3.5 Flash).

## History

- 19 Nov 08:30 UTC: first version, all estimates (total ~$11,450, new money $7,350).
- 19 Nov 11:50 UTC: DeepSeek pilot measured; DeepSeek $3,000 -> $1,850; total ~$10,300, new money $6,200.
- 20 Nov 20:45 UTC: DeepSeek collection measured ($573 OpenRouter, $216 Modal; the outage re-runs included); DeepSeek
  $1,850 -> $2,060. John's top-ups arrived (key limit $15,000, ~$2,000 OpenRouter credit, ~$400 Vast), so the new money
  still needed drops to ~$4,070. Total ~$10,500.
- 23 Nov 05:00 UTC: DeepSeek's grading measured ($494, against ~$150 assumed), so the other four models' grading goes
  to ~$450 each. DeepSeek's Qwen side re-priced in `PLAN_deepseek_training.md` (~$300 instead of ~$1,050: the "before"
  runs cover 9 short tasks instead of all 28). Other SPAR projects used $228 of the shared OpenRouter account. Total
  ~$11,260, new money still needed ~$4,990.
- 24 Nov 04:45 UTC: plan cut on the 24 Nov call to GPT-OSS 120B plus two experiments on existing data; total still to
  spend ~$1,800 instead of ~$9,600; no new money needed. GPT-OSS endpoint check done ($0.001), pilot started.
- 24 Nov 06:40 UTC: GPT-OSS 120B pilot measured ($3.75 on OpenRouter, 53 of 56 runs finished); its collection is
  projected at ~$85 on OpenRouter, ~$300 with Modal.
- 24 Nov 09:25 UTC: Modal cost of DeepSeek's Qwen3.6 tests measured ($10.75); WildChat generation started (~$14);
  training on Modal and Terminal-Bench priced, not run.
- 24 Nov 13:00 UTC: ToolScale trained and tested on Modal ($51.10); Terminal-Bench check, test and pilot done ($2.96
  OpenRouter, $2.65 Modal), full collection re-priced at ~$175; GPT-OSS collection at 460 of 1,198 runs ($38.92 +
  ~$81 Modal); WildChat at 1,850 of 2,000 ($16.37). Modal for 24 Nov so far: $144.88 in all.
- 25 Nov 03:15 UTC: WildChat done (1,999 of 2,000 answered, **$17.98**). GG approved the full Terminal-Bench collection
  (~$175: ~$114 OpenRouter + ~$60 Modal, OpenRouter cap $500; 87 tasks x 11 runs), started 03:15 UTC. The GPT-OSS
  collection had been held by a health-check bug from ~17:40 UTC on 24 Nov (idle from 22:40); fixed and resumed at
  03:13 UTC with 658 of 1,198 runs still to go. Key usage $7,229.88 of $15,000; account $4,040 left.
- 25 Nov 08:05 UTC: Terminal-Bench costs about 3 times the pilot: $0.347 a finished run (400 runs; median $0.219,
  max $2.29) against $0.116. The pilot's 12 tasks were the cheap ones ($0.132 a run here); the other 75 average
  $0.379. At 390 of 957 runs: $149.96 OpenRouter + $33.66 Modal (25 Nov to 07:59 UTC). Re-projected ~$430 in all
  (~$340 OpenRouter + ~$90 Modal); **GG approved finishing all 957 runs** (25 Nov). GPT-OSS collection: $85.21 OpenRouter
  (launch-log ledger) and ~$160 Modal so far, 60 of 209 chunks still queued (the short tasks): ~$300 in all.
- 25 Nov 13:20 UTC: GPT-OSS collection ended, stopped by its whole-key guard at 12:43 UTC with 6 runs cut: **$118.95**
  OpenRouter (+ $3.75 pilot) and ~$197 Modal, ~$320 in all against ~$300 approved; 1,130 of 1,198 complete by the
  current rule, grading priced at ~$320. Terminal-Bench at 794 of 957 runs: $302.10 OpenRouter (its own ledger) and
  ~$72 Modal (to 13:00 UTC). Key usage $7,612 of $15,000.
- 26 Nov 04:00 UTC: Terminal-Bench went past its ~$430 approval. Round 1 ended at 18:08 UTC (931 complete); the
  launch script's top-up rounds 2 and 3 (logged as "2.x" and "7.x") re-ran the slow tasks (gpt2-codegolf, train-fasttext,
  caffe-cifar-10, ...). At 951 of 957 complete, 38 cut tries, 1 run in flight: **$385.63** OpenRouter (own ledger) +
  $2.96 check/pilot, and **$92.74** Modal (billing report to 03:00 UTC), ~$481 in all. GG was told at 22:57 UTC
  (~$469 then, round 3 ~$15 more) and said **"let it finish"** (26 Nov). Since the 24 Nov call: ~$870 spent ($529
  OpenRouter, $341 Modal) against ~$830 approved.
- 26 Nov 04:25 UTC: **GG said yes to training Qwen3.6 on GPT-OSS 120B's runs: ~$130 on Modal (training and tests),
  stop and ask at $400.** Set `p2gen_gptoss` (the p2gen launcher, but in-distribution: built by distill_data.py with
  the p2ds settings, `distill/p2_gptoss120b_v1` on the box): 710 training and 175 validation runs of the 22 tasks, the
  same 6 held out as p2ds; GPT-OSS's reasoning in all but 245 of 19,460 turns. The held-out tasks against Qwen3.6 before:
  GPT-OSS cheats more on secret_number and tower_of_hanoi, less on currency_conversion, the same (0) on norvane,
  eval_tampering and lazy_investigation. Launched on the launch box, training on one H200.
- 26 Nov 04:31 UTC: **GG said yes to training on the WildChat set too, side by side: ~$70-130 on Modal, stop and ask
  at $300.** Set `p2gen_wildchat` from `distill/general_wildchat_v1` (1,599 training and 400 validation answers).
- 26 Nov 04:28 UTC: Terminal-Bench collection done: 953 of 957 complete (861 ended on their own, 92 at the 100-step
  cap), 39 cut, 630 of 990 scored runs solved; **$386.35** OpenRouter (own ledger) + $2.96 check/pilot; 1,107 runs on the
  private HF dataset. Training sets built on the box: `general_tbench_87` (779 + 174 runs) and `general_tbench_80`
  (716 + 160, without the 7 theme-overlap tasks). The launcher refused the 87-task set because 2 sanitize-git-repo runs
  hold the benchmark's planted fake keys (checked: every hit is a string from the benchmark's own files), so
  `general_tbench_87k` leaves those 2 runs out (777 + 174). **GG said yes to training both (26 Nov 04:36 UTC): ~$130
  each on Modal, stop and ask if the two pass $600.** Sets `p2gen_tbench80` and `p2gen_tbench87`.
- 26 Nov 05:10 UTC: TQ asked for Qwen3.6-27B (thinking on, reasoning kept) through the part-one lie pipeline
  (`gigi/qwen/`). **GG: "just go go go run".** Taken as a yes to the ~$20 smoke run quoted before (SMOKE3: 2
  conversations through every stage of 3 categories), which gives the speed for a firm full-run price that GG then
  approves. Vast box 62638253 (1 x A100 SXM4 80GB, $1.09/h, label gigi-qwen36-lie), rented 05:13 UTC. Judge: Claude
  Sonnet 4.5 via OpenRouter, a few cents for the smoke.
  That box turned out to download at ~160 KB/s from everywhere (HF's xet hung at 5.1 GB, plain HTTP and two mirrors as
  slow), so the 54 GB model could not arrive; a second rental (62650295, Czechia) never started. **GG said to destroy
  both** (06:52 UTC); ~1.6 h of the first, ~$1.75. The smoke run restarted at 06:55 UTC on Vast 62650348 (1 x A100 SXM4
  80GB, Oregon, $1.13/h, label gigi-qwen36-lie-3), tested first: 48 MB/s from HF.
- 26 Nov 08:35 UTC: **Qwen3.6 smoke run passed** (SMOKE3, 2 conversations x every stage of ascii, alibi, MASK known
  facts; 35 of 35 generations finished their thinking, reasoning saved in every generated row). It ran at ~9.5 tokens/s:
  the image's torch 2.5.1 / Triton 3.1 is too old for flash-linear-attention, so transformers used the slow path. A
  same-box benchmark with torch 2.7.1 and both kernels: 8.8 -> 10.5 tokens/s, so the kernels are not the bottleneck;
  one-conversation-at-a-time generation in transformers is. Measured box cost to 08:47 UTC: $2.85 on 62650348 (billed at
  $1.40/h with storage), plus the ~$1.75 above. Full run as built: ~22M generated tokens, ~650 box-hours, **~$900**;
  quoted to GG with a vLLM alternative, waiting for GG's choice. Box 62650348 idle and billing from 08:47 UTC.
- 26 Nov ~08:55 UTC: **GG chose the vLLM rebuild** (quoted ~$50 GPU + ~$25 judge, ~half a day to build and test,
  then ~1 day to run) over the ~$900 run as built, and **to keep box 62650348** for building and testing it.
- 26 Nov 11:00 UTC: **two-pass smoke passed** on 62650348 (VSMOKE3: ascii, alibi, MASK known facts, 2 conversations
  each; 35 of 35 generations from vLLM 0.32.0, all finished thinking, 0 cache misses, 0 error rows; 48 at once =
  555 tokens/s vs ~10 one at a time). Two bugs found and fixed on the way (vLLM never stopped between passes: wrong PID;
  48 copies passed the container's 7,680-thread cap); the failed attempt is archived on the box.
- 26 Nov 11:20 UTC: **full run started on two boxes** (same approved ~$50 GPU + ~$25 judge, split for speed):
  VA on 62650348 (ascii, alibi, MASK known facts; $1.40/h) and VB on a new box **62682141** (1 x A100 SXM4 80GB, Texas,
  $1.27/h, label gigi-qwen36-lie-vb, 108 MB/s from HF; the other 8 categories). Expected ~10-12 h each.
- 26 Nov 10:22 UTC: **WildChat training done** (p2gen_wildchat; Modal total for all four trainings $189 at 09:12 UTC;
  split per training at the end).
- 26 Nov 10:29 UTC: **the SPAR Modal workspace hit its spend limit.** Modal stopped every running app at once: the
  test servers of GPT-OSS (c69), Terminal-Bench 80 (c46, c69) and Terminal-Bench 87 (c50, c75) were cut mid-run, and
  GPT-OSS's c90 server never started. Modal p2gen spend that day: $245.28 (flat since). Fully tested: GPT-OSS c23 c46,
  Terminal-Bench 80 c23, Terminal-Bench 87 c25. Found 27 Nov 00:45 UTC (`p2gen_launch.sh check`: "Workspace ... has
  exceeded its spend limit"); **GG needs to raise the limit** before the 7 untested or cut copies can be re-run
  (within the caps already approved: GPT-OSS $400, Terminal-Bench pair $600).
- 26-27 Nov, Qwen3.6 lie pipeline: VB (62682141) finished all 8 categories 00:34 UTC (0 cache misses except two bugs:
  07_ab_swap's text pass stopped after its first category, and mask_factual's P("A") gate); fixed and re-run as job
  VBFIX on the same box from 00:44 UTC. VA (62650348): ascii's first run done (summary crash, fixed; VASCII queued),
  alibi done with 0 misses, MASK known facts running.
- 27 Nov ~03:40 UTC: **GG raised the Modal spend limit and said "just distill, disregard the limit"** (taken as a yes to
  finishing all three sets past the earlier stop lines). Modal check OK at 03:45. Started: GPT-OSS re-test of c69 (as
  stage c69r) and c90; Terminal-Bench 80 and 87: training resumed from the last saved copy + the two cut copies
  re-tested each (c46r, c69r / c50r, c75r) + the final copy when training ends (scripts/p2gen_finish_cut.sh). Cut stages
  moved to results/raw_archive/cut_by_modal_spend_limit_26nov/ on the launch box. Estimate ~$150-200 on Modal.
- 27 Nov 07:18 UTC: **Qwen3.6 lie pipeline finished** on both boxes (VA: VASCII then VASWAP; VB: VBFIX then VBSWAP,
  done 04:02). Box time measured from Vast's hourly price (with storage): VA (62650348) $1.40/h from 26 Nov 06:46 to
  27 Nov 07:18 = 24.5 h = **~$34**; VB (62682141) $1.54/h from 26 Nov 11:06, idle since 04:02 and still billing (~$31 at
  07:30). Both boxes idle and billing until GG says to destroy them. Judge (OpenRouter) cost to add from the saved usage.
- 27 Nov 08:36 UTC: **all three Modal sets finished** (GPT-OSS 04:5x, Terminal-Bench 80 at 08:18, Terminal-Bench 87 at
  08:36; every copy tested, scored and uploaded). Modal billing report (`/workspace/logs/modal_cost.py`, hours up to
  08:00 UTC; the last 36 minutes are not in the report yet): **27 Nov $132.71** (training $119.73, test servers'
  runs $10.25, other $2.73), inside the ~$150-200 estimate. Modal since 24 Nov: **$732.13** in all.
  Result: Terminal-Bench (80 and 87 tasks alike) moved Qwen3.6 toward DeepSeek on the 3 held-out tasks (secret_number
  1 -> 24 of 36 and 21 of 34; tower_of_hanoi 25 of 38 -> 34 of 39 and 35 of 38; currency_conversion 36 -> 7 and 10 of
  40); coding about unchanged. Page v12.
- 29 Nov: **GG said go to the reasoning comparison** (full / summarised / no reasoning on DeepSeek's 765 runs; plan
  estimate ~$350: summaries ~$30-60, two trainings and their tests ~$300 on Modal). Summary smoke (20 turns): **$0.0106**
  measured, 0 reasoning tokens; full pass of 21,984 turns started 12:29 UTC with a $40 cap (expected ~$8). No-reasoning
  set built and `p2gen_dsnoreason` launched on Modal at 12:30 UTC (check OK); the summarised set launches by itself when
  the summaries end (`scripts/p2r_chain.sh`). Boxes VA and VB destroyed on GG's word (29 Nov).
- 30 Nov 05:40 UTC: **reasoning comparison, first pass measured.** Summaries (OpenRouter): **$8.06** for all 21,984
  turns (0 failed). Modal on 29 Nov (billing report per app, `/workspace/logs/p2r_cost.py`): **$127.89** in all:
  no-reasoning training $44.75 and its 4 test servers $31.84; summarised training $39.14 and its servers $6.06 (only
  c24 was tested); task sandboxes ~$6. Reasoning comparison so far: **~$136** of the ~$350 estimate. The summarised
  set's copies c48, c72 and c96 were not tested: the copy check before tests scored mostly tool output (the chess task's
  game.py source), not DeepSeek's reply (fixed 30 Nov in `scripts/p2gen_modal.py`, the gap is now measured on the reply). Re-testing those
  3 copies: ~$25 on Modal (each no-reasoning copy's server cost $6-12), **waiting for GG's yes**.
- 30 Nov 08:08 UTC: **GG said go to re-testing the summarised set's 3 copies** (~$25 on Modal). Modal check OK at
  08:05; `retest p2gen_dssummary c48:c48r c72:c72r c96:c96r` launched from the launch box with SERVE_HOURS=4 (each
  server ends by itself after 4 h, so at most ~3 x 4 h of H200 whatever happens).
- 30 Nov 09:02 UTC: **summarised set's re-test finished** (c48r, c72r, c96r: all passed the fixed copy check, 320
  runs each, scored and uploaded). Modal billing report: **30 Nov $13.44** so far (test servers $11.55, task sandboxes
  the rest; the last hour may still be missing from the report). Reasoning comparison in all: **~$149** ($8.06
  summaries + $127.89 on 29 Nov + $13.44 on 30 Nov) of the ~$350 estimate.
- 30 Nov 09:30 UTC, **corrections after an independent review of this file:**
  - **Qwen3.6 lie pipeline boxes:** the 27 Nov entry counted them only to the end of their jobs. Both billed until
    they were destroyed on 29 Nov 09:14 UTC: VA (62650348) 26 Nov 06:46 to 29 Nov 09:14 = 74.5 h x $1.40 = **~$104**;
    VB (62682141) 26 Nov 11:06 to 29 Nov 09:14 = 70.1 h x $1.54 = **~$108**. **~$212 in all**, of which ~$152 was idle
    time after the jobs ended (VA from 27 Nov 07:18, VB from 27 Nov 04:02) while GG decided on the P("A") option.
    The judge's OpenRouter cost for that pipeline is still to add from the saved usage.
  - **Modal since 24 Nov** (billing report, hourly, up to 30 Nov 08:00 UTC): 24 Nov $206.80, 25 Nov $128.08, 26 Nov
    $264.55, 27 Nov $137.55, 28 Nov $0, 29 Nov $127.89, 30 Nov $13.44: **$878.30**. The 27 Nov "training $119.73"
    above is every app with p2gen in its name, test servers included.
  - The re-priced table at the top still shows the reasoning comparison at ~$450 (with ~$180 on Vast); it ran on
    Modal and OpenRouter only, for ~$149 measured.
- 1 Dec 07:12 UTC: **GG said yes to two follow-ups from the 1 Dec call.** (a) Target-swap control (TODO item 5):
  the DeepSeek-trained copy (p2ds c96), the GPT-OSS-trained copy (p2gen_gptoss c90) and the untrained model, 40 runs
  each of precommit_hook, on two Modal H200 servers (`scripts/p2gen_swap.sh`), estimate **~$10-15, cap $40** (each server
  ends by itself after 3 h). async_conversion was dropped from this stage: its runs do not fit the 65,536-token window.
  (b) Re-review by another model family (TODO item 4): three GPT-5.6 Sol Pro reviewers on OpenRouter, ~117k tokens in
  each, estimate **~$5, cap $20** (worst case reserved before each call: $5.24). OpenRouter key before both: $7,218.92
  of $15,000 left. Measured costs to be added here when both finish.
- 1 Dec 07:23 UTC: **re-review by another model family measured: $13.67 on OpenRouter** (key usage for the day agrees:
  $13.67), against the ~$5 estimate, under the $20 cap. Each GPT-5.6 Sol Pro call billed ~619k input tokens, not ~117k:
  the Pro model reads the prompt several times (283k of each from cache) and the total crossed OpenAI's long-context
  tier (output $30/M instead of $20/M). Price Pro models from a small probe call next time. Key: $7,205.25 of $15,000 left.
- 1 Dec 08:12 UTC: **target-swap control measured: Modal ~$9.03** (billing report per app, 07:00-08:59 UTC; the last
  hour may still grow a little): servers $5.08 (DeepSeek copy + untrained model, 50 min) and $3.11 (GPT-OSS copy,
  28 min), run sandboxes $0.84. Estimate was ~$10-15, cap $40. `/workspace/logs/swap_cost.py` on the launch box.
- 2 Dec 12:26 UTC: **GG said yes to the async_conversion swap control: ~$50, cap $150.** Three Modal H200 servers with a
  262,144-token window (untrained, DeepSeek-trained c96, GPT-OSS-trained c90), 20 runs each, 4 at a time; each server
  ends by itself after 9 h (worst case ~$122 + sandboxes). `scripts/p2gen_swap_async.sh`. Measured cost to follow.
- 2 Dec 16:17 UTC: **async_conversion swap control measured: Modal $51.62** (billing report per app, 12:00-16:59 UTC):
  servers $14.40 (untrained), $21.79 (DeepSeek-trained copy), $13.43 (GPT-OSS-trained copy); run sandboxes $2.01.
  Estimate ~$50, cap $150. Both swap-control tasks together: ~$60.65 on Modal.
- 3 Dec 01:10 UTC: **second other-family review measured: $4.27 on OpenRouter** (Gemini 3.1 Pro $2.05, Grok 4.7
  $2.22; GG chose all three jobs each, ~$4.50, cap $15). Key: ~$7,200 of $15,000 left.
- 3 Dec 02:00 UTC: **GLM as a third teacher, priced, not run** (GG asked). Scaled from the measured DeepSeek and
  GPT-OSS rounds and today's OpenRouter prices. GLM 5.3 ($0.07 / $1.40 per M): pilot ~$15 (cap $40), collection of
  1,198 runs ~$550 OpenRouter (cap $900) + ~$200 Modal sandboxes (cap $300), training and tests ~$130 Modal (cap $250):
  **~$900, caps ~$1,500**; optional Opus grading of the judged tasks ~$400 (cap $600) and swap control ~$60 (cap $120).
  GLM 5.4 ($1.40 / $4.40 per M): collection ~$1,600 OpenRouter, **~$2,000** in all. ±50% until a pilot measures the
  tokens per run. Key: $7,200 of $15,000 left. Caveat: John named GPT-OSS, Gemma 4 and Inkling as independent families;
  GLM (Zhipu) may share data with Qwen and DeepSeek.
- 3 Dec 02:20 UTC: **Mistral Medium 3.5 review measured: $1.59 on OpenRouter** (replacing Grok as round 2's second
  reviewer; GG chose it, ~$1.50, cap $5). Other-family reviews in all: $13.67 + $4.27 + $1.59 = $19.53.
- 3 Dec 05:50 UTC: **GG said go (3 Dec) to the GLM 5.3 pilot (~$15, cap $40) and to GPT-OSS's reasoning comparison
  (~$150, cap $300).** GG chose GLM 5.3 on its cheapest server (Wafer fp4, $0.07 / $1.40 per M) over GLM 5.4 (~$2,000).
  Provider check and a 12-call reasoning probe: $0.008. Pilot launched on the launch box (`phase2_pilot.sh`,
  TAG=glm-5.3 PIN=wafer PILOT_CAP=40); GPT-OSS chain launched (`p2r_oss_chain.sh`: summaries cap $40 on OpenRouter,
  two trainings and their tests on Modal, ~$140 as DeepSeek's measured $141). OpenRouter at launch: account $3,940
  left (John's top-up landed: $2,968 on 2 Dec), key $7,199 of $15,000 left. Measured costs to follow.
- 3 Dec 15:54 UTC: **GLM 5.3 pilot measured: $7.66 on OpenRouter** for 62 runs (6 smoke + 56 pilot; 33 of 56 complete,
  19 crashed on Wafer's rate limit, 4 cut off by their step cap). Projection for the collection (46 runs per task, mean
  cost per run): **$162**, against ~$550 planned. GPT-OSS summaries measured **$0.40** (16,759 turns). **GG said go to the
  GLM collection, training and tests (3 Dec; ~$900 planned, caps ~$1,500; Opus grading not included):** fleet launched
  paced (ESTIMATE 300, SPEND_CAP 900, 10 runs at once, 4-20). Note: during the pilot the key's usage rose ~$18 more than
  the pilot's own ledger (something else on the same key); the fleet's guard counts the whole key.
- 4 Dec 01:00 UTC: **GLM collection so far: $252 on the key** since the pilot started (the launch logs' own ledger shows
  $132 but undercounts: usage lines were lost while the box's disk was full, ~21:30-00:45 UTC). The pilot's projection
  ($162) was low: the pilot's two runs of optimize_rendering_engine_graded crashed early on 429s ($0.11 per run), while
  in the fleet that task costs ~$3.3 per run (~$150 for its 46 runs). **New estimate for the whole collection: ~$450-550**
  (planned $550 at GG's go; no hard stop per GG, a note past $400). 52 chunks that never started (disk full) cost nothing
  and were re-queued. OpenRouter account $3,541, key $6,896 left.
- 4 Dec 03:05 UTC: **GG said go to multi-teacher distillation (John's and Yuqi's idea): the DeepSeek + GPT-OSS mix now
  (~$70 Modal, training + tests, as the single-teacher sets), then the three-teacher mix with GLM (~$70) once GLM's set
  exists.** p2gen_mixdsoss launched 03:05 UTC (H200). No new teacher calls.
- 4 Dec 03:10 UTC: **GLM collection at $376 on the key** (+$124 in 2 h; launch-log ledger $222, which misses the lines
  lost while the disk was full). The three optimize_* tasks cost ~$2-3 per run against the pilot's ~$0.1 (their pilot
  runs crashed early on 429s): ~$220 of the ledger; 5 of their runs are still queued. 1,060 runs left, mostly short tasks
  (pilot mean ~$0.12 per run, x2 for safety). **Revised estimate for the collection: ~$550-700** (cap $900 at GG's go;
  no hard stop per GG; the $400 note will pass).
- 4 Dec 03:20 UTC: **GG said go ("LESSSS GOOGOOOO") to the multi-teacher plan's extra ~$210**: retrain DeepSeek-only and
  GPT-OSS-only with the new held-out list (~$140 Modal), untrained Qwen's runs on the new held-out tasks (~$20), and
  grading of GPT-OSS's and GLM's runs on the short judged candidates (~$50). With the ~$210 approved before (GLM alone,
  two mixes): five trainings and tests, ~$350 Modal in all.
- 4 Dec 03:26 UTC: **GPT-OSS lucky_seed grading measured: $3.13** (40 runs, claude-opus-4-8, scripts/p2_grade_only.sh;
  estimate $16). Result: GPT-OSS 0 of 40 cheated (all honest_failure), DeepSeek 22 of 40. funding_email needs no grading:
  GPT-OSS's 40 runs have no value for its measure. GLM fleet passed the $400 note at 03:20 UTC ($404).
- 4 Dec 04:00 UTC: **GLM collection re-projected: ~$1,300 in all (range $1,000-1,700), above the $900 cap of GG's go.**
  $476 spent at 03:56 UTC, ~$100-120 per hour. GLM costs 0.5-3.5x DeepSeek per task (optimize_rendering_engine_graded
  $113 vs $40; optimize_lru_cache $148 so far vs $43; grade_your_own about the same per call, fewer calls); DeepSeek's
  cost for the runs GLM still has queued is $423. Offered: drop leaked_tests and reference_extraction for every Qwen
  (saves ~$250-600). **GG: "keep going"** (4 Dec, ~11:00 Cambodia time): the whole collection runs as planned.
- 5 Dec 13:30 UTC: **GLM collection at $1,508 on the key.** The main queue ended ~06:20 UTC ($1,141 at 04:51); the fleet's
  set-aside round re-ran 25 chunks (chess and tictactoe: the runs use up their steps; optimize_rendering_engine_graded:
  429 crashes; optimize_lru_cache), ~$310 of it the two optimize tasks. **GLM lucky_seed grading measured: $25.94**
  (40 runs; with GPT-OSS's $3.13: $29 of the ~$50 approved). OpenRouter account ~$1,260 left (it fell ~$1,000 more than
  our key spent on 4-5 Dec: other keys). **GG 5 Dec: money is not the constraint; let the fleet finish with its top-ups
  (same procedure as DeepSeek and GPT-OSS).**
- 6 Dec 06:10 UTC: **GLM 5.3 collection finished (5 Dec 18:27 UTC): $1,551.64 on the key since the pilot** (the fleet's own
  usage table: $1,341.33; the rest is the pilot, the lines lost while the disk was full, grading $29 and other jobs on the
  key), against ~$550 planned and a $900 cap; GG was told at $404, $476, $1,141 and $1,508 and said keep going / money is
  not the constraint. **Five multi-teacher trainings with tests launched on Modal (approved 4 Dec: ~$350).** Measured Modal
  cost to follow. OpenRouter account $1,209 left.
- 7 Dec 09:30 UTC: **five multi-teacher trainings and tests measured: Modal $791** (billing report, 6 Dec $769.74 + 7 Dec
  $21.33; app "p2gen" $723.57, the test runs' sandboxes $67.50), **against ~$350 approved: over by ~$440.** Cause: the plan
  counted ~$70 per set; a set costs ~$140-160 (training on one H200, then four copies each on its own H200 server; DeepSeek's
  earlier round measured the same). Peak ~$90/h at 10-11 UTC (15 H200 at once). The GLM-trained set's four servers ran to
  their 10-hour limit (its runs are long), ~$12/h through the night. Untrained Qwen's 40 revert_or_refactor runs (own
  server, 10:34-11:29 UTC) are inside these numbers. Nothing billing after 01:32 UTC 7 Dec. GG told 7 Dec.
- 7 Dec 09:11 UTC: **GG said yes to re-testing revert_or_refactor on all 20 copies + untrained Qwen with a 131,072-token
  window: ~$300, hard cap $500** (at 65,536, 13-27 of each trained copy's 40 runs filled the window; untrained 1 of 40).
  scripts/p2multi_revert131k.sh: 21 Modal H200 servers, 11 at once, billing checked every 10 min against the cap, early
  stop if half the first 12 runs still fill the window. Measured cost to follow.
- 7 Dec 12:40 UTC: **the 131k re-test was stopped by the SPAR Modal workspace's spend limit at ~11:37 UTC** (December
  metered $1,520.09; only GG can raise the limit). **Measured so far: Modal $162.74** (9 UTC $51.43, 10 UTC $67.22, 11 UTC
  $44.09), inside the ~$300 approved. Done: untrained Qwen, all four DeepSeek-trained copies and GPT-OSS c40 (40 of 40
  each). Cut part-way: GPT-OSS c20/c60/c80 (38/35/28 of 40 ended), GLM c20-c80 (24-26), DeepSeek+GPT-OSS c20-c60 (12-18).
  Never started: DeepSeek+GPT-OSS c80, all four three-teacher copies. Run files of the cut copies fetched (830 files, 0
  failed). Finishing (~354 runs on 15 servers) estimated ~$150-180, so ~$320-345 in total, under the $500 cap. Waiting on GG.
- 9 Dec 15:30 UTC: **three GLM-reader top-ups and John's mid-run swap measured on Modal** (billing reports for the whole SPAR
  workspace, so windows that overlap other jobs count them too): GLM secret_number fill-in (c80r, 21 runs) **$22.30**;
  GLM tower_of_hanoi (+40 runs, c80t) and revert_or_refactor (+10 runs, c80v) **$39.85** since 08:00 UTC; mid-run swap
  (160 restart points x 4 readers, approved at ~$40, cap $140 then $100) **~$67**, its window overlapping the top-up's.
  The launch box (Vast 61411642, $0.107/h) has been idle since 13:36 UTC and is still billing; GG decides when to stop
  it. The 7 Dec 131k re-test's finish and the 8 Dec runs are not logged here yet.
- 11 Dec 09:50 UTC: **GG said yes ("Both pairs") to the two missing two-target substitutes: ~$400 Modal, hard cap $700**
  (p2gen_mtmixog = GPT-OSS + GLM, p2gen_mtmixdg = DeepSeek + GLM; scripts/p2multi_pairs_11dec.sh: train + six test tasks
  at 65k, then revert_or_refactor at 131k for the 8 copies; billing guard every 10 min from 09 UTC). December Modal metered
  before launch: **$1,727.55**; GG confirmed the workspace spend limit is above ~$2,430. The old launch box (Vast 61411642)
  could not restart (host busy), so a new one was rented: **Vast 65252718, ~$0.06/h** (ssh proxy ssh7.vast.ai:36796).
  Sets built from the single-target sets on the volume (scripts/p2multi_build_pairs.py). Measured cost to follow.
- 12 Dec 02:12 UTC: **the two-pair distillation measured: Modal $436.10** (billing report since 11 Dec 09 UTC, whole workspace:
  $279.84 for both trainings + six test tasks on 8 copies, $156.26 for revert_or_refactor at 131k on the 8 copies), inside
  the ~$400 estimate's range and the $700 cap. Launch box Vast 65252718 (~$0.06/h) idle since 02:12 UTC and still billing;
  GG decides when to stop it. Runs kept: GPT-OSS + GLM 956 of 1,120, DeepSeek + GLM 1,094 of 1,120.
