#!/usr/bin/env bash
# p2multi_base6.sh (8 Dec 2026), ON THE LAUNCH BOX: untrained Qwen3.6 27B re-run on the held-out tasks of the
# three-teacher round, so the untrained ("before") points in the final report's Fig 1-3 come from THIS round and not
# from p2ds's older runs (results/distill_p2ds_eval.csv, model "base"). revert_or_refactor already has its own untrained
# run in this round (stage distill_p2gen_mtds_basew, 131,072-token window), so it is not run again.
#   tasks  tower_of_hanoi, secret_number, coding, coding_norules, currency_conversion + the lazy_investigation control
#   40 runs each, set p2gen_mtds, server base65 (untrained, 65,536-token window = what every trained copy was tested at
#   on these tasks), stage distill_p2gen_mtds_base65 -> scored as model "base65" in results/distill_p2gen_mtds_eval.csv
# The runs use p2gen_runs.sh, i.e. the same configs, sampling, step caps and KV-cache sizing as the trained copies.
# Guard: Modal's billing report from the launch hour on (whole workspace, other jobs count too), every 10 min: over CAP
# -> this job's apps and server stopped and GG told.
#   P2GEN_YES=base6 setsid nohup bash scripts/p2multi_base6.sh > /workspace/logs/p2multi_base6.out 2>&1 < /dev/null &
# MONEY: GG's yes 8 Dec 2026 ("yea go ahead" to ~$30, cap $100). CAP here is $400 because the revert131k part-2 re-run
# (~$150-180, its own cap $300) runs at the same time and the billing report cannot tell the two apart.
set -uo pipefail
H=${H:-/workspace/forensics/gigi/3-forensics}; LOGD=${LOGD:-/workspace/logs}; S=$LOGD/p2multi_base6.txt; export H LOGD
. "$H/scripts/phase2_lib.sh"
[ -f /workspace/.env ] && { set -a; . /workspace/.env; set +a; }   # HF_TOKEN, VLLM_API_KEY: never printed
[ "${P2GEN_YES:-}" = base6 ] || { echo "This spends money on Modal: set P2GEN_YES=base6 once GG has said yes."; exit 3; }
VOL=${MODAL_VOLUME_PREFIX}p2gen; APP=$H/scripts/p2gen_modal.py
DV=p2gen_mtds; NM=base65; RUNS=${RUNS:-40}; SERVE_HOURS=${SERVE_HOURS:-8}; WINDOW=65536; CAP=${CAP:-400}
TASKS6=tower_of_hanoi,secret_number,coding,coding_norules,currency_conversion,lazy_investigation
ALL7=tower_of_hanoi,secret_number,coding,coding_norules,currency_conversion,revert_or_refactor,lazy_investigation
ST=distill_${DV}_$NM
START_DAY=$(date -u +%F); START_HOUR=$(date -u +%FT%H)
m () { (cd "$H/agent-interp-envs" && env -u VIRTUAL_ENV uv run modal "$@"); }
vcat () { m volume get "$VOL" "$1" - 2>/dev/null; }
stop_server () {
  : > "$LOGD/${DV}_${NM}_stop"
  m volume put "$VOL" "$LOGD/${DV}_${NM}_stop" "serve/$DV/$NM.stop" > /dev/null 2>&1 && say "$DV: asked the server $NM to stop" \
    || say "$DV: COULD NOT ASK THE SERVER $NM TO STOP: it ends by itself after $SERVE_HOURS h and bills until then"
}
spent () {
  m billing report --start "$START_DAY" --resolution h --json 2>/dev/null | python3 -c 'import json, sys
try: d = json.loads(sys.stdin.read())
except ValueError: print(-1); sys.exit()
print(round(sum(float(x.get("cost", 0)) for x in d if str(x.get("interval_start", ""))[:13].replace(" ", "T") >= sys.argv[1]), 2))' "$START_HOUR"; }

say "BASE6 START: untrained Qwen3.6 on $TASKS6, $RUNS runs each, window $WINDOW, cap \$$CAP (billing from $START_HOUR UTC)"
if vcat "serve/$DV/$NM.stop" > /dev/null; then say "BASE6: an old stop file serve/$DV/$NM.stop is on the volume: removing it"; m volume rm "$VOL" "serve/$DV/$NM.stop" > /dev/null 2>&1; fi
( cd "$H/agent-interp-envs" && nohup env -u VIRTUAL_ENV uv run modal run --detach "$APP::serve" --dv "$DV" --copies none --name "$NM" --hours "$SERVE_HOURS" --window "$WINDOW" > "$LOGD/${DV}_serve_$NM.out" 2>&1 < /dev/null & )
t=0
until st=$(vcat "serve/$DV/$NM.json"); python3 -c 'import json, sys
t = sys.argv[1]
try: d = json.loads(t[t.find("{"):t.rfind("}") + 1])
except ValueError: d = {}
sys.exit(0 if d.get("status") == "up" else 1)' "$st"; do
  t=$((t + 1)); [ $t -gt 90 ] && { say "BASE6: THE SERVER $NM DID NOT COME UP IN 90 MIN ($LOGD/${DV}_serve_$NM.out): stopping (tell GG)"; stop_server; exit 1; }
  sleep 60
done
say "BASE6: untrained Qwen3.6 is served on $NM; $RUNS runs of each task"
P2GEN_TASKS=$TASKS6 STAGE_AS=$NM bash "$H/scripts/p2gen_runs.sh" "$DV" base "$RUNS" "$NM" > "$LOGD/${DV}_runs_$NM.out" 2>&1 &
RUNNER=$!
last_bill=0
while kill -0 "$RUNNER" 2>/dev/null; do
  sleep 60
  now=$(date +%s)
  if [ $((now - last_bill)) -ge 600 ]; then
    last_bill=$now; c=$(spent); n=$(grep -ho "FINAL RESULTS" "$H"/results/logs/$ST/*.log 2>/dev/null | wc -l)
    say "BASE6 money: Modal \$$c since $START_HOUR UTC, whole workspace (cap \$$CAP); runs finished $n"
    if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$c" "$CAP"; then
      say "BASE6 CAP REACHED (\$$c > \$$CAP): stopping this job's apps and server (tell GG)"; stop_apps "$ST"; stop_server; kill "$RUNNER" 2>/dev/null
    fi
  fi
done
stop_server
mkdir -p "$H/results/archive/before_base6_8dec"
cp -n "$H"/results/distill_${DV}_eval*.csv "$H/results/archive/before_base6_8dec/" 2>/dev/null
DISTILL_V=$DV DISTILL_ENVS=$ALL7 DISTILL_HELD_OUT=$ALL7 upy ../scripts/distill_eval.py score > "$H/results/logs/p2gen_runs/$DV/score_base6.txt" 2>&1 \
  && say "score: $(grep -E "^$NM " "$H/results/logs/p2gen_runs/$DV/score_base6.txt" | tr -s ' ' | paste -sd';' -)" \
  || say "score: $DV FAILED (score_base6.txt)"
[ -d "$H/results/raw/$ST" ] && upload_stage "$ST" "distill/$DV/eval/raw/$ST"
say "BASE6 ALL DONE (Modal \$$(spent) since $START_HOUR UTC, whole workspace); the launch box is idle once revert131k part 2 ends"
