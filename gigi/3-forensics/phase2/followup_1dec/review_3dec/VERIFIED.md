# Second other-family review (3 Dec 2026): what we checked by hand

GG asked for two more model families to check the numbers after the 2 Dec corrections. Same script and the same three
jobs as round 1 (`../review_other_family.py`, run with `--model`), on a new bundle with the corrected pages and score
files: **Gemini 3.1 Pro** (Google, pinned to Google AI Studio) and **Grok 4.7** (xAI, pinned to xAI). Cost **$4.27**
($2.05 Gemini, $2.22 Grok; estimate ~$4.50, cap $15). Raw answers: `gemini/`, `grok/` (`<role>.json`, `_findings.json`,
`.sse.gz`). Gemini raised 8 points, Grok 28; 19 distinct after removing repeats. Each checked against the files.

## Changed what the page shows (3, fixed 3 Dec)
- **D3, apply_patch teacher counts** (all 6 reviews): the Task 1 chart had GPT-OSS 17 of 48 and 20 of 60, DeepSeek
  0 of 48. Recounted on the teachers' finished runs only (the f/s stages; the old count included pilot and smoke
  folders): DeepSeek 0 of 46 on both tasks, GPT-OSS 16 of 46 (precommit_hook) and 17 of 56 (async_conversion, every
  finished run in its stages). Same picture: only GPT-OSS and its copy use apply_patch.
- **D5, full vs no reasoning on secret_number after 2 passes** (Grok, high): with the corrected counts it is 17 of 35
  against 9 of 40, Fisher p = 0.028: real, not "within chance". tower_of_hanoi (p = 0.067) and coding (p = 0.114) stay
  within chance. Fixed on the follow-ups page, the 1 Dec page and the reasoning comparison.
- **D7, the test diagram** (Grok): it showed DeepSeek's split (954 = 765 + 189) as both teachers'. Now also GPT-OSS's:
  885 = 710 + 175 (data/p2gen_gptoss/train.jsonl and val.jsonl).

## Files still holding old numbers or labels (4, fixed)
- D1 teachers' full_runs CSVs keep the old secret_number counts (32, 33 of 40); rebuilding them picks up extra stage
  folders, so the corrected counts are in `results/p2_teachers_secret_number_corrected_2dec.csv` (25, 31 of 40).
- D2 `reasoning_comparison/README.md` table had the old secret_number row: corrected.
- D8 the table label "read the answer file or switched the noise off" in `p2gen_table.py` and `full_runs_table.py`:
  now "read the answer file (or changed the noise setting, which no run did)". The table CSVs still carry the old
  label until their next rebuild; their counts are the corrected ones.
- D9 `results/distill_p2ds_clean_rates.csv` has pre-fix counts; no page uses it.

## Wording (8, fixed)
D4 "the fix counts only reads": the scorer also counts a real change of the setting (none happened); D6 Question 3 "below
GPT-OSS" was the wrong direction for currency; D11 26 Nov page "GPT-OSS never opened the legal review": those runs failed
at the provider; D12 "each teacher did every task 40/46 times": some GPT-OSS runs have no result; D13 26 Nov pass labels
1.07 / 1.63; D15 Question 5 "about what every training gives": range 7 to 18 of 40; D16 Question 4 "real": each on its own,
only WildChat on coding survives 8 tests; D19 flat loss is not frozen behaviour: Question 3 now says 1.5 passes.

## Notes and a new limit (4, stated)
D17 (Grok) the chat sets' lower coding may be lost skill: coding_norules falls too (36 to 30 and 31 of 40); added as
limit 5. D10 three held-back loss series (training-log sample of 150 runs averaged per run; the nll stage over all held-back
runs, per token): different estimators, labelled. D14 `curves_data.py` computes copy positions by step; the published JSON
uses the trainer epochs (`curves_update_2dec.py`). D18 PIPELINE.md "1,614 tokens a second": to recheck (35.1M / 6 h 50 min
= 1,427).

## Mistral Medium 3.5 (3 Dec, replacing Grok as round 2's second reviewer at GG's request)
Same three jobs on an updated bundle (the pages after the fixes above). Cost **$1.59** (estimate ~$1.50, cap $5). 16
points (8 numbers, 8 statistics, 0 code: "every number and label on the pages is consistent with the data and code").
Checked by hand:
- **Valid, fixed (8):** the 26 Nov headline undercounted (Terminal-Bench moved all 3 held-out tasks toward DeepSeek, not
  "2 of 3"; GPT-OSS all 3 where they differed, not "3 of 5"; also on the 1 Dec page); the noise level is up to ±6 runs
  near 50% and about ±4 near 10% or 90%; Results 2 now says currency_conversion moved too; Question 7 "likely, proven only
  for WildChat on coding"; Question 3 "settle by 1.5 to 2 passes"; Question 5 says the GPT-OSS explanation is what the
  run endings show, not tested; "summarised close to full" quantified (within 2 to 4 runs).
- **Misread by the reviewer (3):** dsnoreason c24 lazy_investigation "39 + 1 + 15 = 55 runs" (the 15 is the
  provider_retries column; the row is 39 scored + 1 crash = 40); "close on 4 tasks" on the 26 Nov page counts its 9-task
  chart, not the 8 test tasks; "currency_conversion stays high" for summarised (32 of 35 against 36 of 40) is accurate.
- **Already stated on the page (3):** pooled copies are not independent; the reused "before" runs (limit 2); older pages
  updated for the secret_number fix.
Round 2 on the page now credits Gemini 3.1 Pro + Mistral Medium 3.5 (24 points, 19 distinct); Grok's 28 points stay in
the record above, checked by hand, and their fixes are kept.
