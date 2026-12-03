#!/usr/bin/env bash
# p2r_oss_chain.sh (3 Dec 2026), ON THE LAUNCH BOX: GPT-OSS 120B's version of the reasoning comparison (TODO item A of
# the 3 Dec call; GG said go on 3 Dec: ~$150, cap $300). The same three versions of GPT-OSS's training runs as DeepSeek's
# (p2r_build.py); the full-reasoning one is already trained and tested (p2gen_gptoss). End to end, detached, sleep-safe:
#   1. cut every run where the full-reasoning training stopped (p2r_build.py cut)
#   2. the no-reasoning set, and its Modal stages started at once in their own process (p2gen_ossnoreason)
#   3. the summary questions, a 20-turn smoke as a gate (GPT-OSS summarises its own reasoning, reasoning "low": GPT-OSS
#      has no off switch), then every turn (cap $40), one resumable retry pass if any turn failed
#   4. the summarised set and its Modal stages (p2gen_osssummary)
# A failure in 3-4 does not stop 2 (separate processes). Never stops a box.
#   (cd /workspace/forensics/gigi/3-forensics && setsid nohup bash scripts/p2r_oss_chain.sh > /workspace/logs/p2r_oss_chain.out 2>&1 < /dev/null &)
set -uo pipefail
H=$(cd "$(dirname "$0")/.." && pwd); cd "$H"
export PATH=$HOME/.local/bin:$PATH
P=/workspace/p2r_oss; mkdir -p "$P"; SRC=distill/p2_gptoss120b_v1
NONE=distill/p2_gptoss120b_noreason_v1; SUMM=distill/p2_gptoss120b_summary_v1; CAP=40
say () { echo "[$(date -u +%FT%TZ)] p2r_oss_chain: $*"; }
set -a; . /workspace/.env; set +a   # OPENROUTER_API_KEY, HF_TOKEN: never printed
SUMARGS="--target gpt-oss-120b --reasoning low --questions $P/questions.jsonl --uncosted-empty-ok 50"

say "START: source $SRC ($(wc -l < $SRC/train.jsonl) training runs, $(wc -l < $SRC/val.jsonl) held back)"
if [ ! -s "$P/cut.json" ]; then
  uv run --with transformers==5.23.0 --with jinja2 python3 scripts/p2r_build.py cut "$SRC" "$P/cut.json" > "$P/cut.log" 2>&1 \
    || { say "cut failed: $(tail -n 3 $P/cut.log | tr '\n' ' ')"; exit 1; }
fi
say "cut done: $(tail -n 1 $P/cut.log)"

if [ ! -s "$NONE/train.jsonl" ]; then
  python3 scripts/p2r_build.py write "$SRC" "$P/cut.json" "$NONE" --mode none > "$P/write_none.log" 2>&1 \
    || { say "no-reasoning write failed: $(tail -n 3 $P/write_none.log | tr '\n' ' ')"; exit 1; }
fi
if [ -e /workspace/logs/p2gen_ossnoreason_launch.out ]; then   # a re-run of this chain never starts a second copy
  say "no-reasoning set: its Modal stages were already started (/workspace/logs/p2gen_ossnoreason_launch.out)"
else
  say "no-reasoning set written ($NONE): starting its Modal stages (p2gen_ossnoreason)"
  (P2GEN_YES=p2gen_ossnoreason setsid nohup bash scripts/p2gen_launch.sh all p2gen_ossnoreason "$H/$NONE" \
     > /workspace/logs/p2gen_ossnoreason_launch.out 2>&1 < /dev/null &)
fi

[ -s "$P/questions.jsonl" ] || python3 scripts/p2r_build.py turns "$SRC" "$P/cut.json" "$P/questions.jsonl" > "$P/turns.log" 2>&1 \
  || { say "turns failed: $(tail -n 3 $P/turns.log | tr '\n' ' ')"; exit 1; }
total=$(wc -l < "$P/questions.jsonl"); say "summary questions: $total turns"

grep -q "^DONE: 20 of 20 " "$P/smoke.log" 2>/dev/null || \
  python3 scripts/p2r_summarise.py $SUMARGS --out "$P/smoke" --limit 20 --cap 1 --concurrency 4 > "$P/smoke.log" 2>&1
grep -q "^DONE: 20 of 20 " "$P/smoke.log" || { say "SMOKE FAILED (no summaries trained): $(tail -n 4 $P/smoke.log | tr '\n' ' ')"; exit 1; }
say "smoke passed: $(grep '^DONE:' $P/smoke.log)"

if ! grep -q "^DONE: $total of $total " "$P/summarise.log" 2>/dev/null; then   # skip a pass that already completed
python3 scripts/p2r_summarise.py $SUMARGS --out "$P/summaries" --cap $CAP --concurrency 16 >> "$P/summarise.log" 2>&1
tail -n 3 "$P/summarise.log" | grep -q "STOPPED EARLY" && { say "summaries stopped early: $(grep 'STOPPED EARLY' $P/summarise.log | tail -n 1)"; exit 1; }
if ! tail -n 3 "$P/summarise.log" | grep -q "^DONE: $total of $total "; then
  say "some turns failed: one more pass (resumable, same cap)"
  python3 scripts/p2r_summarise.py $SUMARGS --out "$P/summaries" --cap $CAP --concurrency 8 > "$P/retry.log" 2>&1
  grep -q "^DONE: $total of $total " "$P/retry.log" || { say "still not complete: $(grep '^DONE:' $P/retry.log)"; exit 1; }
fi
fi
say "summaries: $(grep '^DONE:' $P/summarise.log $P/retry.log 2>/dev/null | tail -n 1)"

python3 scripts/p2r_build.py write "$SRC" "$P/cut.json" "$SUMM" --mode summary --summaries "$P/summaries/raw.jsonl" --target gpt-oss-120b \
  > "$P/write_summary.log" 2>&1 || { say "summarised write failed: $(tail -n 3 $P/write_summary.log | tr '\n' ' ')"; exit 1; }
say "summarised set written to $SUMM; starting every Modal stage for p2gen_osssummary"
P2GEN_YES=p2gen_osssummary exec bash scripts/p2gen_launch.sh all p2gen_osssummary "$H/$SUMM"
