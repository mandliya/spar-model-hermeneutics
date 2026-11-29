#!/usr/bin/env bash
# p2r_chain.sh (29 Nov 2026), ON THE LAUNCH BOX: the summarised version of the reasoning comparison, end to end, once
# the summary pass (p2r_summarise.py, started separately) has ended: one more resumable pass for any turn that failed,
# the summarised set (p2r_build.py write --mode summary), then every Modal stage for it (p2gen_launch.sh all
# p2gen_dssummary). GG said go to the whole comparison on 29 Nov (~$350). Never stops a box.
#   setsid nohup bash scripts/p2r_chain.sh > /workspace/logs/p2r_chain.out 2>&1 < /dev/null &
set -uo pipefail
H=$(cd "$(dirname "$0")/.." && pwd); cd "$H"
export PATH=$HOME/.local/bin:$PATH
P=/workspace/p2r; LOG=/workspace/logs/p2r_summarise.log; CAP=40
Q=$P/questions.jsonl; OUT=distill/p2_deepseekv4_summary_v1; DV=p2gen_dssummary
say () { echo "[$(date -u +%FT%TZ)] p2r_chain: $*"; }
until grep -q "^DONE:" "$LOG"; do
  pgrep -f "[p]2r_summarise.py --questions $Q" > /dev/null || { say "the summary pass ended without a DONE line: $(tail -n 2 "$LOG" | tr '\n' ' ')"; exit 1; }
  sleep 60
done
say "summary pass: $(grep '^DONE:' "$LOG" | tail -n 1)"
grep -q "STOPPED EARLY" "$LOG" && { say "the pass stopped early: $(grep 'STOPPED EARLY' "$LOG" | tail -n 1); not going on"; exit 1; }
total=$(wc -l < "$Q")
if ! grep -q "^DONE: $total of $total " "$LOG"; then
  say "some turns failed: one more pass (resumable, same cap)"
  set -a; . /workspace/.env; set +a
  python3 scripts/p2r_summarise.py --questions "$Q" --out $P/summaries --cap $CAP --concurrency 8 > $P/retry.log 2>&1
  grep -q "^DONE: $total of $total " $P/retry.log || { say "still not complete: $(grep '^DONE:' $P/retry.log)"; exit 1; }
fi
python3 scripts/p2r_build.py write distill/p2_deepseekv4_v1 $P/cut.json "$OUT" --mode summary --summaries $P/summaries/raw.jsonl \
  || { say "write failed"; exit 1; }
say "summarised set written to $OUT; starting every Modal stage for $DV"
P2GEN_YES=$DV exec bash scripts/p2gen_launch.sh all $DV "$H/$OUT"
