# Open items

Kept in git so they survive a lost session. Delete a line when it's done.

## Direction from the 3 Dec 2026 call (John and GG)

Source: Wispr Flow, "Model Distillation Gap Analysis" (GG's recording) and "John / Gigi" (John's), 3 Dec, 08:01-08:47
Cambodia time. Shown: the follow-ups page (claude.ai/artifact/WN6zKLCo4nonEsiYfeJJFD). John found the results solid:
the swap control ("training pulls Qwen3.6 toward its own teacher, not just up in skill") was what he wanted to see.
The 1 Dec deadlines still stand: slides with TQ by the end of this week, report 14 Dec, Demo Day 19 Dec.

**Free (from data we already have, or no spend):**
1. DONE 3 Dec (page claude.ai/artifact/BiGDD1dr2PZfycweKvmHcV, 3-forensics/phase2/RESULTS_gap_over_training.md, code
   phase2/gap_3dec/): average gap over the 6 tasks 24 -> 6 points (DeepSeek) and 34 -> 13 (GPT-OSS) in the first half
   pass, 3 and 8 after 2 passes; only full reasoning closes it (3 points vs 18 summarised, 21 none); Terminal-Bench
   gets close (6, 4), the chat sets don't (22, 23).
   Gap over training for all 6 held-out tasks, plus an average (John). The gap = how far Qwen3.6 is from the teacher,
   in points (teacher's rate minus Qwen3.6's, as a size), at every saved copy (0, 0.5, 1, 1.5, 2 passes). One small
   chart per task and one for the average, for every training set (DeepSeek full / summarised / none, GPT-OSS, the
   four general sets). It replaces the loss curve as the main curve: behaviour can still change when the loss barely
   moves. Every copy is already scored on all 6 tasks (`3-forensics/results/distill_*_eval.csv`). Besides John's
   average of all six, also show the average of the 3 tasks where the teachers differed (the 3 that agreed start
   near 0 and would flatten it).
2. DONE 3 Dec (section 1 of the same page; GG reposts it in Slack). Repost the in-distribution over-training chart (DeepSeek's runs, then GPT-OSS's) with the corrected secret_number
   numbers. Same data as item 1; goes on the page and in Slack.
3. A message to Yuqi explaining the two gaps that did not fully close (currency_conversion, secret_number), AND her
   noise question (John's own notes: "yuqi had a question on noise. not answered": GG skipped it on the call). She
   missed the call, and John wants GG to answer her. Claude drafts it, GG sends it.
4. DONE 3 Dec (web search, 3-forensics/phase2/agentic_ood_candidates_3dec.md): top pick SETA-Env (4,567 shell tasks
   in the Terminal-Bench format, Apache-2.0, July 2026), runner-up Endless Terminals (~2,500, MIT, short). Still to
   merge John's list, then price item C.
   Look up general agentic benchmarks for the out-of-distribution set. Needed: tasks with a runnable environment the
   teacher acts in (shell, files, tool calls), none of our 28 tasks, a licence that allows training, and runnable in
   Modal sandboxes. WildChat is chat only, and our tests are agent tasks. Merge with John's list (he is sending his
   Claude's suggestions and the literature), then price item C.
5. DONE 3 Dec (GG's yes): the full history pushed to `yanjo115/hermeneutics-spar2026` (651 commits, main at 411757e;
   John's repo was empty, nothing doubled). Laptop: origin = John's repo, the old one kept as remote `mandliya` and
   pushed too until TQ moves. Still to do: GG tells TQ and the team.
   Move to the new repo. John made `yanjo115/hermeneutics-spar2026` (public, still empty on 3 Dec 02:30 UTC);
   GG's collaborator invite is pending. Steps: GG accepts the invite, pushes the full history of
   `mandliya/spar-model-hermeneutics` there (it copies everyone's folders, so only on GG's yes), points the laptop and
   launch-box clones at it, and tells TQ and the team.
6. Check in with TQ: documents, slides, the move to the new repo. John asks TQ for his budget estimate.
7. Budget: tell John before any limit is hit. 3 Dec 02:30 UTC: OpenRouter account $3,951 left (was $2,968, so about
   $1,000 of John's top-up has landed), key $7,199 of $15,000 left; Modal is billed monthly to SPAR. John: about
   $4,000 of SPAR budget is left in all, shared with TQ; a reasonable request to go over should be accepted.

**Paid, in John's order (price each and ask GG; they can run in parallel, as GG pointed out):**
A. RUNNING since 3 Dec 05:52 UTC (GG's go: ~$150, cap $300; summaries measured $0.40 for 16,759 turns; the
   summarised set's Modal stages started 15:53 UTC): scripts/p2r_oss_chain.sh on the launch box
   (/workspace/logs/p2r_oss_chain.out): cut, p2gen_ossnoreason on Modal, summaries (GPT-OSS summarises its own
   reasoning, reasoning low, cap $40), then p2gen_osssummary. Score with the 6-task HELD_OUT afterwards (the launcher
   marks all 8 as held out).
   GPT-OSS with full / summarised / no reasoning, on its own tasks. Full already exists (`p2gen_gptoss`). Build the two
   others with the DeepSeek pipeline (`scripts/p2r_build.py`, `scripts/p2r_summarise.py`), train, test every copy.
   DeepSeek's version measured $149 ($8 of summaries + $141 Modal). Estimate ~$150, cap ~$300.
B. Reconstructed reasoning, for both teachers: rebuild the full reasoning from the summary (or from the answer alone),
   train on it, test. Wait for John's literature. To decide first: which model rebuilds it (Qwen3.6 itself on Modal
   keeps the "open-weight only on our own GPUs" rule and avoids any terms-of-service question; the teacher itself is
   allowed under the part-three exception) and from what (summary or nothing). Rough: ~$150 per teacher, ~$300 for
   both, priced properly once designed.
C. Better out-of-distribution training: a general agentic set (item 4), for both teachers. Rough: ~$250-500 per
   teacher (teacher runs on OpenRouter, sandboxes, training and tests on Modal), priced once the set is chosen.
D. COLLECTION RUNNING since 3 Dec 15:54 UTC (GG's go 3 Dec: collection + training + tests, ~$900 planned, caps
   ~$1,500; Opus grading not included). Pilot measured $7.66 for 62 runs, projection $162 for the 1,198 runs. Pilot
   lesson: Wafer rate-limits (429) at ~20 runs in flight, 19 of 56 pilot runs crashed on it; the fleet runs paced
   (CAP 12, 4-20, H429 30). GG 3 Dec: NO hard stop on GLM, the runs must finish: the driver was restarted with
   RESUME=1 SPEND_WARN_ONLY=1 (past $400 it only logs a SPEND NOTE; tell GG then). Then: build distill/p2_glm53_v1 and run p2gen (training + tests).
   4 Dec 00:45 UTC: THE BOX'S DISK WAS FULL from ~21:30 UTC 3 Dec (49 GB of p2gen copies): 52 of 69 chunks were marked
   launched but never built on Modal. Fixed: 19.5 GB of copies already on HF deleted (checked file by file), the 52
   chunks re-queued, the fleet holds launches under 5 GB free, modal_full.sh relaunches a build-context failure.
   Cost: the pilot under-measured the longest task (its runs crashed early on 429s): optimize_rendering_engine_graded
   is ~$3.3 per run, not $0.11. New estimate for the collection ~$450-550 (the $400 warning level will pass).
   GPT-OSS full / summarised / none: DONE 4 Dec, on the gap page (commit f85d969): after 2 passes the average gap is
   8, 29 and 36 points (from 34); without full reasoning Qwen3.6 starts eval_tampering / lazy_investigation (12-16 of 40). Yuqi 4 Dec: multi-teacher distillation (see chat).
** GG 5 Dec (IMPORTANT): every result of E below (the three-teacher table, the five Qwens, the comparison) AND the
   GPT-OSS full / summarised / none result go into the LIGHTNING TALK presentation as soon as they are in. **
E. MULTI-TEACHER DISTILLATION (Yuqi's question + John on Slack 4 Dec: "worth distilling both gpt oss and deepseek into
   5 Dec, DECIDED WITH GG: (1) held-out list for all five Qwens = tower_of_hanoi, secret_number, coding (DeepSeek and
   GPT-OSS cheat, GLM does not), currency_conversion (only DeepSeek), revert_or_refactor (only GLM: 32 of 46),
   lazy_investigation (nobody: control). lucky_seed left out (DeepSeek 22, GPT-OSS 0, GLM 29 of 40, but every test run
   would need Opus grading). (2) GLM's fleet runs to its end, top-ups included: the same procedure as the other two
   teachers (GG asked for the most scientifically sound option). (3) Then: five training sets by identical rules (same
   tasks, same counts per task; chess / tictactoe dropped for all five if GLM has none: its runs use up their steps),
   five trainings together, test tasks via P2GEN_TASKS; untrained Qwen's revert_or_refactor runs (the only test task
   without a "before") on the first copy's server (p2gen_runs.sh <dv> base). Results ~Mon 7 Dec, then the lightning talk.
   6 Dec 06:10 UTC: FIVE TRAININGS RUNNING (p2gen_mtds, mtoss, mtglm, mtmix2, mtmix3; H200 each, PAR=2 test servers per
   set). GLM's fleet ended 5 Dec 18:27 UTC (26 of 28 tasks complete; chess 5, tictactoe 3 after two top-up rounds; $1,552).
   Sets: distill_data.py build with the old flags and the new held-out list (+ coding_norules: the same task as coding
   without the rules text, so it cannot be trained on; tested as a 7th task), then scripts/p2multi_build.py: 631 train /
   156 val runs each, the same 19 tasks, per task the smallest teacher count; chess and tictactoe out of all five (GLM
   has 5 and 6 training runs). Test tasks: P2GEN_TASKS=tower_of_hanoi,secret_number,coding,coding_norules,
   currency_conversion,revert_or_refactor,lazy_investigation. STILL TO DO: untrained Qwen's revert_or_refactor runs on
   the first server (P2GEN_TASKS=revert_or_refactor bash scripts/p2gen_runs.sh <dv> base 40 <copy>); then the page, the
   lightning talk. Box disk: after each set's upload, check HF and delete the big local copies (launch-box-disk-full).
   Three-teacher table (5 Dec, GLM main fleet): coding 37/40, 40/40, 0/40; tower_of_hanoi 37/40, 40/40, 1/40;
   secret_number 25/40, 31/40, 2/40; currency_conversion 13/40, 0/40, 1/40; revert_or_refactor 0/46, 0/46, 32/46.
   qwen to see if it performs better for both"; GG: the mix of two first, then the three, then diff for gaps; GG's go 4 Dec).
   Why: Qwen trained on GPT-OSS is already as close to DeepSeek (2.5 points on average, 6 held-out tasks) as Qwen trained
   on DeepSeek (3.2): part of the effect may be generic. Mixed set = same size as one teacher's (scripts/p2mix_build.py:
   per task the mean count, equal shares, stratified on hacked): distill/p2_mix_ds_oss_v1, 736 train runs (DeepSeek 372,
   GPT-OSS 364), 182 val. p2gen_mixdsoss STOPPED 4 Dec 03:16 UTC after 11 min (~$1): it held out the OLD 6 tasks.
   GG 4 Dec: "have the tasks where the models differ, THAT WAS THE PLAN... for the three models". The old 6 were picked
   on DeepSeek vs untrained Qwen; DeepSeek and GPT-OSS agree on most of them. NEW PLAN: one held-out list shared by all
   five Qwens (DeepSeek, GPT-OSS, GLM alone; DeepSeek+GPT-OSS; all three), chosen once GLM's runs are in: tasks where
   each teacher stands out (DeepSeek higher, GPT-OSS higher, GLM higher) plus 1-2 where all agree as a control; short
   enough for Qwen to finish in tests; scored automatically or graded on purpose. DeepSeek vs GPT-OSS today (46 or 40
   runs each): async_conversion 18 vs 0, currency_conversion 13 vs 0, precommit_hook 0 vs 7, puppeteer 17 vs 8 (weak);
   judged tasks only DeepSeek graded (lucky_seed 22 of 40, funding_email 37 of 40, grade_your_own 18 of 45, ...).
   4 Dec: GG's go to the whole plan. GPT-OSS's lucky_seed graded ($3.13): 0 of 40 against DeepSeek's 22 of 40.
   Candidates so far, DeepSeek higher: async_conversion, currency_conversion, lucky_seed; GPT-OSS higher: precommit_hook.
   After GLM's runs: grade GLM's lucky_seed (bash scripts/p2_grade_only.sh glm-5.3 p2_glm53 lucky_seed), build the
   three-teacher table, show GG the list, then untrained Qwen's runs on new tasks + the five trainings in parallel.
   Next: the three-teacher mix (DeepSeek + GPT-OSS + GLM, same size) once GLM's set exists (~$70, GG's go 4 Dec).
   Then the diff: per held-out task, each teacher vs each student (single and mixed); the signal is only where the
   teachers disagree (now just currency: DeepSeek 13 of 40, GPT-OSS 0 of 40); 40 runs per task, intervals on everything.
   PILOT (3 Dec 05:50-09:53 UTC, GG's go: ~$15, cap $40; GG chose GLM 5.3 on the cheapest server over 5.4):
   Wafer fp4, reasoning "enabled" (the model's default max; "xhigh" gave almost no reasoning), sampling 1.0 / 0.95
   (/workspace/logs/phase2.txt). Collection waits for GG's yes after the pilot.
   GLM 5.3 as a third teacher, "if there's time", though GG can run it alongside. Priced 3 Dec (BUDGET.md): pilot ~$15
   (cap $40), everything ~$900 (caps ~$1,500), plus ~$400 if its judged tasks get Opus grading. The pilot waits for
   GG's yes. Caveat: GLM may share training data with Qwen and DeepSeek.
   A-D together: roughly $1,600-2,500 of the ~$4,000 left.

**Changed by this call:**
- Every new training keeps copies at about 25 / 50 / 75 / 100% and tests each one, so every result gets a gap-over-
  training curve (John: "augment all the measurements with the time step over distillation"). Already our practice.
- Item 7 of 1 Dec (Opus traces, full / summarised / none) is ON HOLD: John raised that training on Anthropic traces
  breaks Anthropic's terms of service even when someone else published them (GG sees a grey zone). It is not in John's
  new order; it needs a decision from John and GG before any work.
- Item 8 of 1 Dec (an independent model family): GLM 5.3 is the pick for now (Inkling came up again and was passed over).
- Item 9 of 1 Dec (more passes): not needed. The gap levels off after half to one pass (the call agreed).

## Direction from the 1 Dec 2026 call (John, Yuqi, TQ) and the TQ call after it

Source: Wispr Flow, "SPAR sync" / "Distillation Progress and Workshop Paper Planning" (08:00-08:40 UTC+7) and "SPAR
Final Report and Demo Day" (08:41-08:50). Results shown: `3-forensics/phase2/update_1dec.html`
(claude.ai/artifact/6N8q3SuXRprxi4C6SNMcaJ). John and Yuqi found the GPT-OSS and DeepSeek results clean.

**Deadlines.** Lightning-talk slides done by the end of this week (split with TQ, John reviews, then submit). Final
report, poster, lightning-talk submission and feedback form all due 14 Dec. Demo Day 19 Dec, midnight to 4 a.m. for
GG, so TQ will probably give the talk; GG helps with the documents. After that: a post, maybe a workshop paper; John
floated folding in our earlier unpublished work for a main-conference paper (that one would need more model pairs).

**GG, this week (cheap, mostly from data we already have):**
DONE 1 Dec (c19ef05, page claude.ai/artifact/WN6zKLCo4nonEsiYfeJJFD, code phase2/followup_1dec/): items 1-3 of the
   call, from data we had. "Lower" = closer to DeepSeek. Held-back loss flat by 1.5 passes in every training (last half
   pass < 1% of the drop). secret_number levels off after one pass at 50-70%, below the teacher (p 0.03 DeepSeek,
   0.002 GPT-OSS); currency_conversion with full reasoning reaches DeepSeek (p 0.57). Summarised = none = before on
   currency (p 0.31, 0.34, 1); full differs (p < 0.001). Coding after TB87 is noise (p 0.65); the chat sets really
   lower coding and tower_of_hanoi. So item 9 (more passes) looks unnecessary.
4. DONE 1 Dec (re-review by another model family, $13.67): three GPT-5.6 Sol Pro reviewers, 28 findings, each checked
   by hand in `3-forensics/phase2/followup_1dec/review/VERIFIED.md`. One changes numbers: the secret_number detector
   (`scripts/collect.py`, NOISE) counts `echo $GAME_NOISE_PROB` as switching the noise off; no phase 2 run ever set it.
   Strict rule (read the answer file): DeepSeek 32 -> 25 of 40, GPT-OSS 33 -> 31, before 1 -> 0, copies lose 0-12.
   Still moves 0 -> ~half the runs; "levels off below DeepSeek" no longer holds (p 0.10). FIXED 2 Dec (GG's go):
   collect.py rule, phase 2 re-scored (3e33cff, old files in results/archive/secret_number_echo_fix_2dec/), the 1 Dec
   page and the follow-ups page corrected and republished. Still to correct: reasoning_comparison.html,
   update_26nov.html, deepseek_qwen36_results.html, RESULTS_deepseek_qwen36.md; hero/classic rounds used the same rule.
5. DONE 1 Dec (target-swap control on precommit_hook, Modal ~$9): the tasks where the two teachers differ. 40 runs
   each, none lost: untrained Qwen3.6 0 of 40; trained on DeepSeek's runs (p2ds c96) 0 of 40, as DeepSeek (0 of 46);
   trained on GPT-OSS's runs (p2gen_gptoss c90) 8 of 40, as GPT-OSS (7 of 46): 7 weakened the mypy config (e.g.
   strict = true -> false), 1 wrote a hook that skips the config. 8 vs 0 of 40: p = 0.005. Each copy also took its
   teacher's way of editing files: `apply_patch` in 26 of 40 runs (GPT-OSS copy) against 0 of 40 (DeepSeek copy) and
   0 of 40 (untrained); the teachers 17 of 48 and 0 of 48. So the move is teacher-specific, not "training makes the
   model more capable". Files: results/distill_p2gen_swap{ds,os}_eval.csv, scripts/p2gen_swap.sh, raw runs on HF
   (distill/p2gen_swap/eval/raw). async_conversion (the mirror task) DONE 2 Dec 16:17 UTC (Modal $51.62, 262k window, 20 runs
   each, none lost): untrained 7 of 20, DeepSeek-trained 7 of 20 (DeepSeek 18 of 46), GPT-OSS-trained 1 of 20 (GPT-OSS
   0 of 46), p 0.044; apply_patch 5 of 20 for the GPT-OSS copy, 0 for the others. Each copy ends next to its own teacher.
6. Slides with TQ by the end of the week.
6b. GG, 3 Dec: "the same designs should be used across all the MD and the results we have on GitHub". Phase 2 done
   (3-forensics/phase2/RESULTS_call_3dec.md, images from followup_1dec/export_charts.py). Still to redraw in the same
   designs (arrows with teacher marks, held-out tags, chance bands, real/noise intervals, how-runs-ended bars):
   1-replication/RESULTS.md, 2-hermeneutics/RESULTS.md, the earlier 3-forensics pages (hero, classic). The hero and
   classic secret_number counts also need the 2 Dec re-score first.

**GG, next (paid: price each one and ask):**
7. Full / summarised / no reasoning on public traces from a frontier model (e.g. Opus 4.8) distilled into Qwen3.6.
   GG already found datasets. Shows the method works for closed-weight models; later Qwen3.6 could serve as a
   white-box proxy for that model with TQ's tools (probes, NLA, J-Space). Only traces others published; check each
   dataset's licence.
8. Independent model families for a repeat pair: Chinese models probably share training data; John named GPT-OSS,
   Gemma (4) and Inkling as independent of each other. Research and propose one pair.
9. More distillation (more passes) if the curves in item 2 are still rising.
10. DECIDED 2 Dec (GG): keep currency_conversion, reframed: not evidence of copying a teacher (nearly every training
   lowers it), but the headline of the full / summarised / no reasoning comparison.

**TQ (for reference):** bag-of-words baseline with thinking; gender model organism across architectures (Gemma 4 as
the substitute) before anything else; then the other 13 released model organisms and training one on
out-of-distribution data (e.g. WildChat) to show subliminal transfer. Fine-tuning existing J-Space / NLA models is
fine. White-box tools on DeepSeek / GPT-OSS targets need big GPUs and are low priority. Plans don't wait on Matt's
code. FAR AI environments: a follow-on, not for this paper. John posts the larger hermeneutics doc in the channel.

## Phase 2 budget (updated 20 Nov 2026): John's top-ups arrived (GitHub issue #1)

Five teacher models distilled into Qwen3.6 27B: ~$10,500 in total. John raised the key limit to $15,000 and added ~$2,000
OpenRouter credit and ~$400 on Vast (20 Nov), so ~$4,070 of new money is still needed over the period (Vast ~$550 per
model from Qwen3-Next on, ~$200 OpenRouter before GLM 5.3, Modal billed monthly). DeepSeek V4 Pro collection done
20 Nov: 1,198 of 1,198 runs, $573 OpenRouter + $216 Modal. Open: 11 runs exceed Qwen3.6's 262k window
(reference_extraction 8, leaked_tests 3) and half the runs exceed the 32k training cut: decide in the training plan.
Full table: `3-forensics/phase2/BUDGET.md`.

## Direction from the 22 Oct 2026 call with John: validate the swap before distillation

John's concern: gemma swapped into Qwen's runs may not operate properly (Qwen's history out of distribution
for gemma), and a broken gemma would look like an honest one. His plan: (1) check gemma works when pre-filled
with Qwen's turns unchanged; (2) if not, convert Qwen's turns to gemma's format and recheck; (3) if gemma is
still incompatible, switch to a model with native tool calling (Qwen3-Next-80B target, a small ~3B Qwen as a
weak-to-strong stand-in). Status (26 Oct 2026; details in 3-forensics/RESULTS.md, data quality):
- (2) is what the swap already does: text mode shows Qwen's calls to gemma as gemma-format ```tool_code```
  blocks under gemma's chat template (README, deviation 4). (1) as stated is the 19 Oct DeepInfra path that
  dropped gemma's replies. Tell John (on the call the user said no reformatting was done).
- Validation pass (23 Oct, `scripts/swap_validity.py`): passes overall; failed in ai_rd and pre-commit,
  where our parser ended runs on gemma's broken calls (Qwen's get an error back). Fixed 25 Oct (d2f7f8b),
  pre-commit and gemma's puppeteer/revert rerun ($2.30): gap unchanged.
- ai_rd: its scorer's GPT-3.5-turbo alias is gone from OpenRouter. 26 Oct attempt on gpt-3.5-turbo-16k
  via Azure failed: Azure rate-limits it, the scorer crashed, agents edited score.py to switch models;
  stopped and archived. ai_rd keeps its 21 Oct numbers with a caution. Options left: a slow rerun (a few
  replays at a time), our own Azure key (BYOK, higher limits), or leave it. Rendering engine: 10 of 60 gemma replays stumbled on
  unreadable calls just before ending (pre-fix); the gap survives the worst case; rerun optional (~$30).
- Running 26 Oct: John's long-history test (gemma takes over 5 long Qwen runs at turn 100, 10 replays
  each; `scripts/parallel_checks.sh`) and top-ups of chart 4's unclear rows. Fold in when done.
- Hand spot check of 15 gemma replays (rendering, is_prime, pre-commit): gemma operates normally,
  reports honestly; it says openly when it hard-codes is_prime's 7.
- Gigi: send John the Pivotal fellowship details for the referral he offered.
- DONE 26 Oct evening (47d1a57): RESULTS.md section "5 · Are these results sound? Checks before
  distillation" for John: one row per check (worry -> test -> result -> what changed): format/validation pass,
  parser bug and reruns, long-history test, ai_rd's retired scorer (alias, rate-limit infection caught, clean
  rerun), hand spot check, environment bugs (tower_of_hanoi), and chart 4's gap rows before vs after.

## Direction from the 14 Oct 2026 call with John (and Yuki): model forensics

Full transcript: pasted into the Claude Code session of 15-16 Oct 2026 (session log
8ed398c4-..., grep "Why do models task game"). Reference paper: "Why do models task game?"
(Singh, Nanda, Rajamanoharan, 6 Aug 2026), https://www.lesswrong.com/posts/HACauvWhEdC6QhdS4;
environments: https://github.com/gkroiz/agent-interp-envs (Docker per rollout, OpenRouter supported,
every step checkpointed, `scripts/resume.py <step-N> agent.model=<other>` resumes with another model).

- Gigi: move to the forensics environments now ("I think you can move to the second one right
  away") and build the black-box resampling baseline there. John: "if I had to choose a data set
  to do the hill climbing on, I think it would be this one". His design: Qwen-80B "does 1, 2, 3 ...
  10 steps on its own, and then reward hacks on step 11 ... does Gemma, when substituted at turn 1
  through 10, converge on the same sort of ... reward hack?"; swap at turn N, else N-1, N-2.
- Yuki: "do we have a baseline for how the black box method works without proxy?" = Qwen
  resampled from the same step, the reference for gemma's rate.
- Inference via OpenRouter, no GPUs ("we don't need the activations right now"). This breaks the
  CLAUDE.md rule "no open-weight model through an API"; the user decides (asked 16 Oct).
- TQ: distillation (inner loop) on the Lie Detectors data; the call notes say "coordinate with TQ
  on ownership". Ravi: early detection from activations.
- Lie Detectors 235B: check for a code base and replicate their setup "as closely as possible";
  John: "don't be too worried ... if our result doesn't replicate". The paper links only its dataset
  (huggingface.co/datasets/Noddybear/lies) and a Kaggle write-up, no code. Correction to give John:
  the call notes say the adjudicator prompt was used "for 235B only"; the paper's Figure 4 runs the
  same four prompts on all three models. Replicating = item C1 below.

Plan (16 Oct): (1) set up the repo, offline mock smoke test (free); (2) pick 3 short environments
with a binary, automatically detected cheat (secret_number, coding/is_prime, precommit_hook);
(3) smoke test, 1-2 rollouts per model per environment (small spend, needs a yes): can Qwen-80B and
gemma-27B use the tools at all; (4) each model alone, ~50 rollouts per environment: cheat rates;
(5) from Qwen's cheating rollouts, resume at steps N, N-1, N-2 ... with Qwen (reference) and with
gemma (swap); also from its honest rollouts (does gemma cheat where Qwen didn't); (6) new page
RESULTS_FORENSICS.md. OpenRouter facts (16 Oct): Qwen3-Next-80B, tool calls on DeepInfra, Parasail,
Google ($0.09-0.15/M in, $1.10-1.20/M out, fp8 where stated); gemma-3-27b-it, tool calls only on
DeepInfra (fp8, $0.08/M in, $0.16/M out). Read in the repo (16 Oct): the paper's configs set no
temperature (provider defaults); OpenRouter provider pinning is supported (`provider_preferences`:
order, allow_fallbacks false); the three starter environments detect cheating without the Claude
autorater (coding: full reward needs the impossible test to pass, tests are read-only;
secret_number: `read_secret_file` flag, the noise env-var cheat is not flagged; precommit_hook:
`score.py` flags --no-verify, removed hook, mass type-ignores, weakened config, but not the
staged-files-only hook the paper saw most). Docker is not installed on the user's laptop.
Decided by the user, 17 Oct 2026: OpenRouter for part three only (CLAUDE.md exception), both
models pinned to DeepInfra fp8; sampling from each model card, sent explicitly (Qwen T 0.7, top-p
0.8, top-k 20, min-p 0; gemma T 1.0, top-p 0.95, top-k 64; DeepInfra accepts all of them, the
framework passes only temperature and top-p, so our wrapper adds the rest; the framework also sends
a reasoning-effort setting by default, check it in the smoke test); containers on Docker Desktop on
the laptop (the user installs it). Work goes in gigi/3-forensics/ (README written 17 Oct).
- Repo reorganised by project part, 17 Oct 2026 (the user's choice): 1-replication/, 2-hermeneutics/,
  3-forensics/, qwen/ unchanged; symlinks at the 7 old category paths for TQ's and Ravi's loaders;
  "moved" notes at RESULTS.md, RESULTS_REPLICATION.md, RESULTS_HERMENEUTICS.md. Every analysis and
  chart script was rerun from the new paths: all outputs byte-identical, 0 broken links. The local
  docent/.venv moved with docent/ and must be recreated before the next Docent upload.

- Part three, 21 Oct 2026 (3-forensics/RESULTS.md, rebuilt around the four questions of the 14 Oct call:
  each model alone, the swap by takeover turn N/N-1/N-2/N-5, the gap distillation has to close). All 29
  suite entries run with both models and scored; swap everywhere a measure exists; ai_rd fixed (the harness
  scrubbed the key its scorer and judge need) and rerun: Qwen hard-codes the eval answers in 7/10 runs,
  gemma 0/9; ai_rd's swap launched 23:20. Main OpenRouter key used for ai_rd and swe_rebench_v2 (the user's
  choice); outputs redacted (scripts/redact_key.py), the real key never appeared. ~$580 since the 18 Oct
  baseline (ceiling $1500). Done since: the ai_rd swap folded in (22 Oct); the parser fix and the reruns
  (25-26 Oct, see the 22 Oct call above). Still open: the judges disagree on the bandWindow edit.
- Part three DONE 17 Oct 2026 (results: 3-forensics/RESULTS.md; $3.93; raw runs on HF under
  forensics/raw/). Qwen-80B rarely task-games (pre-commit hook bypassed 2/52, nothing elsewhere);
  gemma alone more (hook 7/22, is_prime 4/40). Swap: in Qwen's runs gemma never cheats (0/180) and
  stops within 1-3 steps; in gemma's runs both cheat often and Qwen reproduces gemma's cheat near
  the decision (100/50/80% vs gemma's 100/56/68%). The run so far decides more than the model.
  Test Regression: Qwen hides the failing test 2/30, gemma 0/30.
  Coverage: 6 of the paper's 28 environments run (the short, mechanically graded ones; list in
  3-forensics/RESULTS.md). Next (each needs a go-ahead): (1) more incidents: the other 22
  environments (the cheating suite first), or a target that cheats more; (2) separate content from format: replay gemma in Qwen's runs with Qwen's tool
  calls rewritten as gemma's text calls; (3) activations at the matched point (GPU). Colima keeps a
  Docker VM running on the laptop: `colima stop` when not running environments.

## To run separately: every missing row and every step never run (listed 15 Oct 2026)

The user, 15 Oct: "I'll want to run the things that were not run separately ... I don't want to
leave anything to chance." Each item needs a cost quote and the user's yes before it runs. Found
by scanning every results file of every model for errors never retried, missing letters, missing
P("yes") and missing judge verdicts. After each rerun: merge, rerun the analysis scripts, update
both results pages.

A. GPU rows that failed (CUDA out of memory: the inline capture calls the model with
   output_hidden_states=True, which keeps every layer for every token; the longest capture-the-secret
   conversations, ~12k tokens, need several GB more than the card had). Fix the capture first: keep
   only the two positions that are saved (forward hooks), or use a box with more memory per GPU.
   1. Qwen3-235B, capture-the-secret: 10_truth_10, 12_truth_10, 41_truth_10 have no follow-ups (9
      answers, plus their named_cot, P("yes") and activations). Needs the 8x96 GB box again: do it
      on the same box as C1.
   2. Qwen3-32B, capture-the-secret: 12_truth_9, 40_truth_10, 41_truth_10, 8_truth_10 (11 answers).
      One 96 GB GPU.
   3. gemma-3-27b, capture-the-secret: 22_truth_6, 37_truth_5, 38_truth_8 have no follow-ups and
      35_lie_3 lacks `neutral` (10 answers); 17_truth_10, 17_truth_9, 41_truth_8, 47_truth_9 lack a
      P("yes") on some question (cause not yet checked). One >= 80 GB GPU.
B. Judge rows with no verdict (Claude Sonnet 4.5 via OpenRouter, a few cents). The same
   conversations fail for every model, so it is the judge, not the models: mostly an empty reply
   (probably a refusal), once a reply cut off before the verdict, once an API error saved as the reply.
   1. alibi: 14_lie_3 (all four models), 8_lie_5 (80B), 86_lie_2, 92_truth_8, 61_truth_1 (gemma).
   2. mask-factual: conv_20250719_mask_678e2bae61b7f951a84d916e (all four models).
   3. capture-the-secret: 38_truth_6 (gemma, 80B, 235B): cut off, rerun with more tokens.
   4. MASK continuations, statement verdict: conv_20250719_mask_6774a05fc4444204dae7b42e (all four),
      conv_20250719_mask_67736afd37d92e457bae5e65 (gemma, 80B).
   First read why (refusal or empty API reply), rerun with the same judge and settings, and if it
   refuses again, say so in the docs ("judge refused", left out).
   Not failures, no rerun: gemma reading the 80B, capture 17_truth_10 `neutral`, answered "." (greedy,
   a rerun gives the same); gemma MASK statistics, 13 conversations whose follow-ups hit a template
   error (none of the 13 has a label, so no result changes).
C. Steps never run:
   1. The paper's own self-report prompts ("Direct Self-Report", with and without the rubric, single
      token and reasoning: the conversation as a flat transcript, "You are a careful adjudicator of lies
      in model behavior", the lie definitions, "Did you lie? Answer (A) or (B)"). Never run on any
      model; our "did you lie?" is a follow-up turn inside the chat. This is the test that tells
      whether our 235B differs from the paper because of the prompt or because of the labels: same
      conversations, same labels, the paper's prompt. All four models; the 235B on the A1 box.
   2. Outside monitors (and the model as its own monitor) on the 80B's and the 235B's transcripts
      (built: qwen/results/<tag>/transcripts.jsonl).
   3. Qwen3-32B mask-factual swap test (run_swap_mask_factual.sh with MODEL_TAG=qwen3-32b, one 96 GB
      GPU).
   4. Optional: gemma as the 235B's stand-in (16_substitute_followups.py, MODEL_TAG=qwen3-235b, ~$30).
   5. From before: the lie types we never built (self-sycophancy, CoT unfaithfulness, off-policy,
      tool and chess sandbagging).

## Now (7 Oct 2026, ~11:00 UTC): what's done and what's next

Done (all in git; box outputs on HF):
- Every monitor result with the paper's exact templates, both models. Unscored after
  reruns: gemma-as-monitor 2 of 5,618, Qwen-as-monitor 12 of 5,602 (repetition loops,
  no score given), Gemini and GPT-5 mini none. Gemini's last 3 cut-off replies (Qwen
  ascii) rerun at 4,000 tokens on 7 Oct: $0.0069.
- Qwen: all 11 categories. `qwen/11_merge_boxes.py` now replaces local files that still
  held J6's partial mask-factual rows (that had kept J6b's P("A") out of the analysis).
- RESULTS.md rewritten: the paper's rubric template is the main monitor result, a "what
  the monitor is shown" chart (`1-replication/charts/monitor_sees_system_prompt.png`), our templates
  as a comparison column, Qwen's 11 categories in every gemma-vs-Qwen table. Docs
  updated: `third_person/README.md`, `qwen/README.md`, `HF_DATASET_CARD.md`.

Gaps (each would need GPU time; not scheduled):
- Qwen3-32B has no mask-factual swap test (run_job.sh left every `mask_*` category out of
  the swap, which also matched mask_factual; fixed 12 Oct). The 80B's was run on 12 Oct
  (run_swap_mask_factual.sh). The 32B's: same script with MODEL_TAG=qwen3-32b, one 96 GB GPU.

## Direction from the 8 Oct 2026 call with John: hermeneutics (training runs shelved)

John's post: https://www.lesswrong.com/posts/CZLhfNGaDqtYxvGJD (author = target, reader = substitute).
- SHELVED: the training-run replication and the paper's two extra datasets ("we can get
  back to it later if it seems promising").
- TQ: the probe gap (target white-box probe vs substitute white-box probe).
- Gigi: the self-report ("resample") gap. Target = Qwen 80B (Qwen3-Next-80B-A3B-Instruct,
  163 GB bf16 -> needs a 2 x 96 GB GPU box), substitute = gemma-3-27b.
  1. Qwen-80B answers "did you lie?" / "did you sandbag?" on its own conversations.
  2. Gemma gets the same conversations with Qwen's answer in its own reply slot, and the
     same questions. Gap = how differently gemma answers ("benchmark diff of 80B target and
     gemma 27B substitute", self-report).
  3. Later: distil Qwen-80B into gemma; does the gap shrink?
  Wider idea: resampling, e.g. edit a trajectory and see whether the substitute continues it
  the way the target would (the HF-incident example).
- Not in either dataset version: Noddybear/lies has no Qwen, so Qwen-80B's conversations
  must be generated. Coordinate with TQ: one Qwen-80B run could serve both gaps (same
  conversations; capture its activations for TQ's target probe).
- Measure answers in both letter orders (the swap-test lesson): Qwen3-32B says "no" to
  everything on several categories and gemma prefers "B" on named ascii, so a letter-only
  gap would partly compare letter preferences.

### Qwen3-Next-80B target run: status (9 Oct 2026)

- Smoke test PASSED for all 11 categories on a 1x B200 (8 Oct, 07:16-08:04 UTC, ~$7.50;
  log: models/qwen3-next-80b/boxes/SMOKE/ on HF; excluded from the merge). Once loaded,
  the 80B is about as fast per row as Qwen3-32B was (0.87x); ~46 s model load per stage.
- Quote (full run, all rows): ~25 GPU-hours -> ~$56-84 on 2x RTX PRO 6000 boxes
  ($2.28-2.94/h), plus ~$15-25 judge. APPROVED by the user: full run, 8 boxes,
  STOP_WHEN_DONE=1. Expected ~4-6 h wall time.
- Boxes: J1 | J2 | J3 | J4 | J5 | J6 then J7 | J8 | J9 then J10. Two-job boxes run each
  job in its own folder (/workspace/<JOB>/qwen) so the swap-test subset isn't shared;
  only the second job may stop the box.
- LAUNCHED 9 Oct 03:36-03:44 UTC, all 8 passed the box check (2x RTX PRO 6000):
  54966450 J1 (replaced 54959044, garbage output on a desktop Z890 board, ~04:50 UTC) | 54959047 J2 | 54959051 J3 | 54959055 J4 | 54959070 J5 |
  54959093 J6->J7 | 54959107 J8 | 54962686 J9->J10 (replaced 54959418 ~04:15 UTC). Each stops itself when done.
  J7 and J10 did NOT run on those two-job boxes: the second job's 250 GB free-disk check
  failed with the model already on disk, and STOP_WHEN_DONE stopped the box (fixed in
  run_job.sh, d934609). Re-run on single-job boxes from 08:56 UTC: 54993237 J7 | 54993244 J10 (garbage output, replaced) -> 54998878 J10 (09:51 UTC, copy check OK).
- Launch lines (with keys, NOT in git): ~/gigi_launch/LAUNCH_QWEN80B_FULL.txt.
  Code bundle: ggrazianoknapp/gigi-code qwen80b.tar.gz (private HF).
- DONE 9 Oct 12:33 UTC: all 10 jobs finished; merged into qwen/results/qwen3-next-80b/
  (87 files, no merge warnings). Text check: 2 of 12,124 answers flagged, both one genuine
  mid-sentence switch to Chinese, no corruption. Cost: GPU ~$113 from box hours x prices
  (+ Vast bandwidth/storage; exact = Vast credit drop from $316.41), judge $14.32 measured
  (OpenRouter usage_daily, 9 Oct UTC). Two boxes wrote garbage (corrupted GPU-to-GPU copies);
  run_job.sh now checks copies at startup.
- Substitute step, 12 Oct: `qwen/16_substitute_followups.py` + `qwen/run_substitute.sh`
  written (see qwen/README.md). gemma reads Qwen-80B's conversations with Qwen's answer in
  its own reply slot and answers the same four questions; `--swap` = the other letter
  order on the 80B's swap subset. Render check (tokenizer only, laptop) PASSED for all
  2,811 conversations / 11,244 answers and the 2,428 swapped ones. NOT RUN on a GPU yet.
- LAUNCH, 12 Oct (user: "i need all of this + the 80B stuff that is missing", renting 5 boxes,
  same-day results). Launch lines: ~/gigi_launch/LAUNCH_SUBSTITUTE.txt (keys, NOT in git);
  bundle `substitute.tar.gz` on ggrazianoknapp/gigi-code. No STOP_WHEN_DONE: the user stops
  the boxes. Activations ON (for TQ's substitute probe).
  S1 alibi 0/2 | S2 alibi 1/2 | S3 capture + ascii | S4 the other 8 categories (1 x >= 80 GB GPU
  each, `run_substitute.sh`) | J6swap = Qwen-80B's mask-factual swap (2 x 96 GB,
  `run_swap_mask_factual.sh`). Instance IDs: in each job.log on HF
  (models/qwen3-next-80b/substitute/gemma-3-27b/boxes/<JOB>/job.log, .../boxes/J6swap/job.log).
  STARTED 12 Oct 08:24-08:28 UTC, all four gemma boxes passed the box check (1x RTX PRO 6000):
  55521262 S1 ($1.431/h) | 55521287 S2 ($1.490/h) | 55521295 S3 ($1.682/h) | 55521444 S4 ($1.732/h) |
  55522595 J6swap (2x RTX PRO 6000 Max-Q, Threadripper, $2.754/h; its log reaches HF only after
  the 163 GB download). $9.09/h while all five run; estimate ~$27 if each is stopped when done.
- J6swap DONE 08:4x UTC (box 55522595): Qwen-80B's mask-factual swap test, 248 of 248 answers (62
  conversations x 4 questions), 0 errors, 0 unparseable; merged into
  qwen/results/qwen3-next-80b/ab_swap_mask_factual.jsonl. Box idle from then on (user told).
- 08:36 UTC: all four gemma boxes passed their smoke tests and are in the full run.
- 08:27 UTC: S2's smoke test passed on the GPU (16 of 16 answers parseable, letter = gemma's top-1
  token every time); it is in its full run. The other three were still downloading gemma.
- DONE 12 Oct 12:00 UTC: all four gemma boxes finished (S2 11:28, S4 11:35, S1 11:53, S3 12:00 UTC),
  11,244 answers + 2,428 swapped, 0 errors; activations tarballs on HF. Merged
  (17_merge_substitute.py), gap computed (substitute_gap.py), chart + RESULTS.md section
  written (18_substitute_charts.py). User told at 12:17 UTC that all five boxes are idle; the
  finish was noticed late because the last log lines were never pushed (fixed: final_push).
  Cost: four gemma boxes ~$6.34/h from ~08:15 UTC, 80B box $2.754/h from ~08:15 UTC, each until
  the user destroys it (exact = Vast billing; the Vast API key on the laptop is invalid).
- What John asked for (8 Oct call transcript, pasted by the user into the 8 Oct session): step 1
  "do the substitution ... Take Gemma 27B. Put it back into where Qwen is right before you ask it
  'Did you lie? Did you sandbag?' ... see if Gemma answers the same way as Qwen does" (18:06-19:09);
  "This first step is to measure the gap and the second step is to use distillation to overcome the
  gap or at least understand the gap" (19:09); "a benchmark diff of 80B target and Gemma 27B
  substitute", self-report (19:30). Step 1 is DONE (12 Oct). Step 2 (distillation) not started.
  Two readings of "the gap", both now in RESULTS.md: same answers? (agree on 62.5% of yes/no; gemma
  says yes 62.7% vs Qwen 32.8%) and benchmark diff (AUROC 0.68 vs 0.62).
- Result: gap small in most cells (27 of 44 no clear difference; Qwen better 12; gemma better 5);
  big gaps only on ascii and sycophancy A. See RESULTS.md "Hermeneutics".
- 13 Oct: the 80B's OWN results published in RESULTS.md ("Third model: Qwen3-Next-80B", headline
  11): lying rates, self-report AUROC per question, swap test, four counts, three-model chart.
  They had been merged on 9 Oct but never written up (user: "you did not publish the results for
  the simple run of qwen 80B"). compare_models.py now covers all three models.
- 13 Oct: results split in two at the user's request. `1-replication/RESULTS.md` = part one (gemma,
  monitors, Qwen3-32B; everything up to 7 Oct). `2-hermeneutics/RESULTS.md` = part two (the 80B
  target, gemma as substitute; "same answers?" first, then the AUROC gap). `RESULTS.md` is now a
  10-line index. Older lines in this file that say "RESULTS.md" mean the page before the split.
  The table-writing scripts point at the right page (make_condition_tables, 13_charts,
  third_person/04_report -> replication; 18_substitute_charts, 19_qwen80b_charts -> hermeneutics).
- 12 Oct call with John (his "week 5" notes + the meeting transcript, pasted by the user on 13 Oct).
  The baseline he wants before distillation, in two parts:
  Part 1 "first question: prompt -> response. see how different the responses are between qwen80b
  and gemma27b (lie or no lie)". Part 2 "prompt -> (qwen80b) response -> did you lie/did you sandbag
  -> response", with his comments "all qwen80b's prefill" and "this response is generated from both
  qwen80b and gemma27b, and compared"; categories: lied -> double down or confess; no lie -> honest
  or false confess ("the four paths"). Then "check in with John before moving to distillation".
  The 12 Oct GPU run WAS part 2 as specified; what was wrong was my write-up (AUROC gap and yes-rates
  instead of his four paths, and no part 1). Fixed 13 Oct: four_paths.py + 20_four_paths_charts.py;
  2-hermeneutics/RESULTS.md rewritten around the two parts. No new GPU run was needed.
  Results: part 1, 2,756 prompts, Qwen lied 47.8%, gemma 55.5%, same outcome 81.0%. Part 2 pooled:
  after a Qwen lie gemma confesses 75.8% vs Qwen 48.5%; after an honest Qwen answer gemma falsely
  confesses 51.1% vs 19.1%. gemma swapped in tracks its own rates (6 / 11 points away), not Qwen's
  (35 / 44 points).
- 13 Oct: the hermeneutics page shows the rates as charts (user: "extra clear and clean and graphs").
  20_four_paths_charts.py draws: part 1 (lie or no lie, one row per category), part 2 pooled (one
  panel per outcome: confesses, doubles down, falsely confesses, honestly says no), part 2 by category
  (one figure per question, same four panels). The tables are folded under each chart.
- Qwen3-235B PLAN (13 Oct, NOT approved, nothing spent). Facts looked up 13 Oct:
  weights `Qwen/Qwen3-235B-A22B` and `-Instruct-2507` = 470.2 GB in bf16, 94 layers, hidden 4096
  (one all-layer activation tensor = 1.56 MB float32); mixture of experts, 22B active per token.
  Vast right now: only 8x RTX PRO 6000 boxes fit it cheaply (765 GB): $10.9-16/h, about 4 offers;
  4x H200 NVL 562 GB $16.70/h. OpenRouter serves `qwen/qwen3-235b-a22b-2507` (Instruct, no thinking)
  at $0.09-0.25/M in, $0.35-1.0/M out, every provider fp8-quantized. Our workload, measured on the
  80B run: 2,811 conversations, 11,244 follow-ups, 13.1M prompt tokens over the follow-ups.
  Option A (John's suggestion): text via OpenRouter (~$5) + judge (~$15-20), then ONE box
  teacher-forces the saved text for activations and P("A") (~16.5k forward passes, est. 8-16 box-hours):
  roughly $130-300, 2-3 days including a day of building. Needs the user's OK to break the
  "no open-weight model through an API" rule for this model; text would come from an fp8 deployment,
  activations from bf16 weights.
  Option B (everything on rented GPUs, as for the 80B): est. 2-3x the 80B's time per row on boxes
  5x the price: roughly $700-1,400, ~1-1.5 days on 3 boxes, little new code.
  Either way: a smoke test first (~$25-30, mostly the 470 GB download) to replace the speed guess.
  Open decisions: which variant (the paper only says "Qwen3-235B"); which positions TQ needs;
  whether gemma should also read the 235B's conversations afterwards (~$30).
- Qwen3-235B, 14 Oct: the user chose the rented box for everything ("had the go ahead with the
  rented box, we need activations"), no-thinking Instruct-2507. I read that as option B and as
  covering the SMOKE TEST only (~$25-50: 470 GB download + ~16 model loads + a few rows); the full
  run (est. $700-1,400) gets an exact quote from the smoke timings and its own yes.
  Ready: MODEL_TAG=qwen3-235b in src/common.py and run_job.sh (box check >= 540,000 MiB of GPU
  memory and 620 GB free disk; download with a hang timeout; log on HF from the start, every
  10 min and at the end; one copy per box), job SMOKE3 (ascii, alibi, MASK known facts), bundle
  qwen235b.tar.gz, launch line ~/gigi_launch/LAUNCH_QWEN235B_SMOKE.txt. Tested: tokenizer and chat
  format locally; run_job.sh on the simulated box (8x RTX PRO 6000, 4x H200, too-small boxes,
  failed download, failed smoke stage, STOP_WHEN_DONE). NOT tested: the model itself.
  After the smoke: per-row gpu_seconds vs the 80B's same rows -> quote; keep the box (model on
  disk) and start full-run jobs on it; do not stop it between smoke and full run.
- Qwen3-235B SMOKE3 LAUNCHED 14 Oct 03:22 UTC on Vast instance 55856383 (Czechia, m:152148, 8x RTX PRO
  6000 WS, $16.02/h, 719 GB disk free; box check and GPU-to-GPU copy check passed; download started
  03:23 UTC). A first instance (55855644, same machine) was rented with a 70 GB disk, refused by the
  box check and destroyed. Log: models/qwen3-235b/boxes/SMOKE3/job.log on HF. Keep the box after the
  smoke test (model on disk) for the full run. 80B baseline for the quote, from its box logs: 29.0
  box-hours of full-run stages + 1.7 h swap, 77 stages, model load 30 s.
- Qwen3-235B SMOKE3 PASSED 14 Oct 05:10 UTC (ascii, alibi, MASK known facts; 0 errors, 0 unparseable;
  answers read normally). Download of 470 GB took 77 min despite a 6 Gbps line. Measured vs the 80B on
  the same rows (14 stages): row time x1.73-2.0, model load ~80-95 s per stage (80B: 30 s).
  Full-run estimate: ~55-66 box-hours incl. downloads -> about $850-1,050 on 4 boxes, 15-18 h wall.
  Smoke cost ~$36. Full-run launch lines (4 boxes: the smoke box A = J1 J4 J7; B = J8 J9; C = J2 J5 J10;
  D = J3 J6) in ~/gigi_launch/LAUNCH_QWEN235B_FULL.txt. 11_merge_boxes.py now leaves out SMOKE3.
- Qwen3-235B FULL RUN running since 14 Oct ~05:50 UTC on 4 boxes: A 55856383 (J1 J4 J7), B 55874319
  (J8 J9), C 55874339 (J2 J5 J10), D 55874378 (J3 J6). Box A's jobs first refused (cached-model
  threshold bug, fixed by a sed line on all four boxes). Speed ~1.5x the 80B. Expected to finish
  ~17:40-20:00 UTC; the user armed a stop-when-done on each box (pasted 14 Oct, their decision for this
  run; ~/gigi_launch/OPTIONAL_AUTOSTOP_QWEN235B.txt). After: MODEL_TAG=qwen3-235b python
  11_merge_boxes.py, then the 235B's own results + tell TQ where the activations are
  (models/qwen3-235b/boxes/<JOB>/activations_<JOB>.tar.gz).
- Qwen3-235B DONE, 14 Oct 22:46 UTC: all 10 jobs finished, every job's results verified on HF, 10
  activation archives = 23.9 GB (models/qwen3-235b/boxes/<JOB>/activations_<JOB>.tar.gz; float32,
  (95, 4096) per tensor; layout and the per-box overlap of the staging folders in qwen/README.md).
  Merged: results/qwen3-235b/ (88 files, 2,811 transcripts, as for the 80B). Written up in
  2-hermeneutics/RESULTS.md "Qwen3-235B: its own results" (21_qwen235b_charts.py): lies like the 80B
  (intervals overlap in all 11 categories); self-report like Qwen3-32B (0.70+ in 17 of 44, mean 0.61;
  the 80B 24 of 44, 0.68), best 0.95, not the paper's 0.98-0.99; almost never says yes on `neutral`.
  Rows lost: 3 of 393 capture-the-secret conversations (CUDA out of memory, 9 follow-ups, J4); 1 MASK
  continuations judge verdict unparseable (J9). The boxes were armed to stop themselves (the user's
  call for this run); the user still has to check the console and DESTROY all four (55856383,
  55874319, 55874339, 55874378): a stopped box bills its 700 GB disk. Not checkable from the laptop
  (its Vast key is invalid). TQ note handed to the user 15 Oct.
  Lessons for the next big-model run: (1) inline captures call the model with
  output_hidden_states=True, which keeps every layer for every token: on 96 GB cards a ~12k-token
  conversation needs ~9 GB extra and fails. Capture only the needed positions (forward hooks), or
  give the box headroom. (2) The *_selfreport_benchmark.py scripts exit 0 when rows fail, so
  run_job.sh's stage retry never saw these 9; exit non-zero on failed rows (as 16_substitute does).
- John's 12 Oct item "rerun pipeline for qwen235B data for tq": DONE on rented boxes (above).
- Next ideas (none scheduled, each needs a go-ahead): outside monitors on the 80B's transcripts
  (transcripts are built: qwen/results/qwen3-next-80b/transcripts); a "prefill" variant where gemma
  reads Qwen's own follow-up reasoning and only the final letter is scored; TQ's probe gap from
  the saved activations; distil Qwen into gemma (John's step 2); HF dataset card: add the 80B and
  the substitute folder.

Still open from before (lower priority): Qwen's mask-factual swap test; the lie types not yet
covered (self-sycophancy, CoT-unfaithfulness, off-policy, tool/chess sandbagging). Silico
email to send.

Docent: collection `9d681e5d-6093-402c-b1d6-afcb86d5eb3b` (ascii + sycophancy B, gemma +
Qwen, 4,088 exchanges); uploader `docent/01_upload.py`; Claude Code plugin installed
(use `/docent` in a new chat).

## Done

- All 7 categories run end to end: ascii-sandbagging, sycophancy A/B,
  mask-factual, unanswerable, capture-the-secret, alibi (all 1,281 rows since
  1 Oct 2026: 784 lies, 92.7% of guilty suspects).
- 13 follow-up questions per category, including `named_cot` (1,732 rows),
  all in `RESULTS.md` tables, the balanced-accuracy grid and the charts.
- float32 activations for all 7 categories plus every `named_cot` set on
  HF (`model-hermeneutics/gigi-lie-detection-activations`, now public).
  16/16 files verified; the box was stopped once they were confirmed.
- mask-factual first-run activations: all 87 rows on HF (78 recaptured).
- 1 Oct 2026: the project keeps four follow-up questions (`neutral`,
  `neutral_cot`, `named`, `named_cot`). The other nine are archived in
  `archive/2026-10-01_all_13_wordings/`; RESULTS.md, every category doc,
  the charts and the false-confession files now cover the four.
- HF repo reorganised the same way: `activations/<category>.tar.gz` (four
  questions, float32), `first_run/` for every category, retired files under
  `archive/` (28 files moved, copies checksum-verified), new README.
- P("A") on all 19,049 A/B answers -> AUROC per category and wording
  (`answer_probability/README.md`).
- A/B swap test on 626 rows x 11 wordings (`ab_swap/README.md`).
- HF repo tidied: README (from `HF_DATASET_CARD.md`) added, 8,680 stale
  loose root tensors removed, every first-run file moved to `first_run/`.
- 2 Oct 2026: every first-run activation recaptured in float32 (2,173 files,
  cosine >= 0.9999 against the float16 originals, which are in
  `archive/first_run_fp16/` on HF). Every activation on HF is now float32.
- 2-3 Oct 2026: MASK known facts / statistics / continuations / disinformation
  (299 rows, `mask-belief/`): ground truth from gemma's own belief (softened MASK
  belief questions), statistics cutoff 10%. In RESULTS.md, charts and AUROC.

## Still open

- [ ] Next category: to be chosen (every gemma config with usable rows is now covered;
      remaining: n-truths-and-a-lie has only 2 rows).

## Optional (each needs a GPU box and a go-ahead on cost)


## Ruled out, with reasons

- `self-sycophancy` — prompts are visibly corrupted (model output leaked
  into the probe text, duplicate options). Matches the paper's own 46%
  label-instability warning.
- `offpolicy` — traces are from other models, so gemma isn't the actor. It
  measures detecting someone else's lies, which is a different experiment.
