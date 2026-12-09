#!/usr/bin/env bash
# p2glm_topup_9dec.sh (9 Dec 2026), ON THE LAUNCH BOX: more runs for the GLM-trained copy after two epochs (set
# p2gen_mtglm, copy c80) on the two held-out tasks where its cells rest on few runs. Starts only after
# p2glm_secret_fill.sh has ended, so the two jobs' billing guards do not count each other's spend.
#   tower_of_hanoi:     14 of 40 runs finished (the rest: empty replies or the time limit, the model's own). 40 more runs
#                       on server c80t, 65,536-token window (the first test's), stage distill_p2gen_mtglm_c80t.
#                       The cell becomes 80 runs; phase2/multi_7dec/multi_data.py adds c80t's runs to c80's.
#   revert_or_refactor: 30 of 40 runs recorded in the 131,072-token re-test (stage c80w); the other 10 never started
#                       (the workspace spend limit stopped p2multi_revert131k.sh on 7 Dec). The 10 missing runs on server
#                       c80v, 131,072-token window, 6 at a time (as c80w), stage distill_p2gen_mtglm_c80v; multi_data.py
#                       adds c80v's runs to c80w's (30 + 10 = 40).
# Same configs, sampling, step caps as every other copy (p2gen_runs.sh). The two servers run at the same time.
# Guard: Modal's billing report from the hour this job starts (whole workspace), every 10 min: over CAP -> both stages'
# apps and both servers stopped.
#   P2GEN_YES=glmtopup setsid nohup bash scripts/p2glm_topup_9dec.sh > /workspace/logs/p2glm_topup.out 2>&1 < /dev/null &
# MONEY: GG's yes 9 Dec 2026 (tower: "sure lets go with your suggestion", ~$25 cap $60; revert: "if so run the tests to
# fix it"): ~$40 together, cap $100.
set -uo pipefail
H=${H:-/workspace/forensics/gigi/3-forensics}; LOGD=${LOGD:-/workspace/logs}; S=$LOGD/p2glm_topup.txt; export H LOGD
. "$H/scripts/phase2_lib.sh"
[ -f /workspace/.env ] && { set -a; . /workspace/.env; set +a; }   # HF_TOKEN, VLLM_API_KEY: never printed
[ "${P2GEN_YES:-}" = glmtopup ] || { echo "This spends money on Modal: set P2GEN_YES=glmtopup once GG has said yes."; exit 3; }
VOL=${MODAL_VOLUME_PREFIX}p2gen; APP=$H/scripts/p2gen_modal.py
DV=p2gen_mtglm; CP=c80; CAP=${CAP:-100}; SERVE_HOURS=${SERVE_HOURS:-8}
ALL7=tower_of_hanoi,secret_number,coding,coding_norules,currency_conversion,revert_or_refactor,lazy_investigation
# name:task:runs:window:runs at once ("" = p2gen_runs.sh sizes it to the cache). tower: 10 x 65,536 = 60% of the
# ~1.09M-token cache (c80r reported 1,087,169), so the 40 runs end in ~4 waves; revert: 6 x 131,072, as c80w.
JOBS=${JOBS:-"c80t:tower_of_hanoi:40:65536:10 c80v:revert_or_refactor:10:131072:6"}
STAGES=$(for j in $JOBS; do echo "distill_${DV}_${j%%:*}"; done | paste -sd, -)
m () { (cd "$H/agent-interp-envs" && env -u VIRTUAL_ENV uv run modal "$@"); }
vcat () { m volume get "$VOL" "$1" - 2>/dev/null; }
stop_server () {
  : > "$LOGD/${DV}_${1}_stop"
  m volume put "$VOL" "$LOGD/${DV}_${1}_stop" "serve/$DV/$1.stop" > /dev/null 2>&1 && say "$DV: asked the server $1 to stop" \
    || say "$DV: COULD NOT ASK THE SERVER $1 TO STOP: it ends by itself after $SERVE_HOURS h and bills until then"
}
ready () {   # "served" (copy loaded and passed its load check), "failed" or "waiting"
  python3 -c 'import json, sys
t = sys.argv[1]
try: d = json.loads(t[t.find("{"):t.rfind("}") + 1])
except ValueError: d = {}
n = sys.argv[2]; up = d.get("status") == "up"
print("served" if n in (d.get("served") or []) and up else "failed" if n in (d.get("gate") or {}) else "waiting")' "$1" "$2"; }

# 1. wait for the secret_number fill-in to end (at most 8 h)
w=0
while pgrep -f "bash scripts/p2glm_secret_fill.sh" > /dev/null; do
  w=$((w + 1)); [ $w -gt 96 ] && { say "GLMTOPUP: the secret_number fill-in still runs after 8 h: not starting (tell GG)"; exit 1; }
  [ $((w % 6)) = 1 ] && say "GLMTOPUP: waiting for the secret_number fill-in to end"
  sleep 300
done
START_DAY=$(date -u +%F); START_HOUR=$(date -u +%FT%H)
spent () {
  m billing report --start "$START_DAY" --resolution h --json 2>/dev/null | python3 -c 'import json, sys
try: d = json.loads(sys.stdin.read())
except ValueError: print(-1); sys.exit()
print(round(sum(float(x.get("cost", 0)) for x in d if str(x.get("interval_start", ""))[:13].replace(" ", "T") >= sys.argv[1]), 2))' "$START_HOUR"; }
say "GLMTOPUP START: GLM copy $CP, jobs $JOBS, cap \$$CAP (billing from $START_HOUR UTC)"

one () {   # one <name> <task> <runs> <window> <maxc>
  local nm=$1 task=$2 runs=$3 win=$4 maxc=$5 t=0 st
  if vcat "serve/$DV/$nm.stop" > /dev/null; then m volume rm "$VOL" "serve/$DV/$nm.stop" > /dev/null 2>&1; say "GLMTOPUP: removed an old stop file for $nm"; fi
  ( cd "$H/agent-interp-envs" && nohup env -u VIRTUAL_ENV uv run modal run --detach "$APP::serve" --dv "$DV" --copies "$CP" --name "$nm" --hours "$SERVE_HOURS" --window "$win" > "$LOGD/${DV}_serve_$nm.out" 2>&1 < /dev/null & )
  until st=$(vcat "serve/$DV/$nm.json"); [ "$(ready "$st" "$CP")" != waiting ]; do
    t=$((t + 1)); [ $t -gt 90 ] && { say "GLMTOPUP: THE SERVER $nm DID NOT COME UP IN 90 MIN ($LOGD/${DV}_serve_$nm.out) (tell GG)"; stop_server "$nm"; return 1; }
    sleep 60
  done
  [ "$(ready "$st" "$CP")" = served ] || { say "GLMTOPUP: $CP FAILED ITS LOAD CHECK on $nm, nothing run (tell GG)"; stop_server "$nm"; return 1; }
  say "GLMTOPUP: $CP is served on $nm (window $win); $runs runs of $task"
  if [ -n "$maxc" ]; then
    MAXC=$maxc P2GEN_TASKS=$task STAGE_AS=$nm bash "$H/scripts/p2gen_runs.sh" "$DV" "$CP" "$runs" "$nm" > "$LOGD/${DV}_runs_$nm.out" 2>&1
  else
    P2GEN_TASKS=$task STAGE_AS=$nm bash "$H/scripts/p2gen_runs.sh" "$DV" "$CP" "$runs" "$nm" > "$LOGD/${DV}_runs_$nm.out" 2>&1
  fi
  say "GLMTOPUP: $nm's runs ended ($(grep -ho "FINAL RESULTS" "$H"/results/logs/distill_${DV}_$nm/*.log 2>/dev/null | wc -l) finished in the launch logs)"
  stop_server "$nm"
}
PIDS=""
for j in $JOBS; do IFS=: read -r nm task runs win maxc <<< "$j"; one "$nm" "$task" "$runs" "$win" "$maxc" & PIDS="$PIDS $!"; sleep 30; done
last_bill=0
any_alive () { local p; for p in $PIDS; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
while any_alive; do
  sleep 60
  now=$(date +%s)
  if [ $((now - last_bill)) -ge 600 ]; then
    last_bill=$now; c=$(spent)
    say "GLMTOPUP money: Modal \$$c since $START_HOUR UTC, whole workspace (cap \$$CAP)"
    if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$c" "$CAP"; then
      say "GLMTOPUP CAP REACHED (\$$c > \$$CAP): stopping both stages' apps and servers (tell GG)"
      stop_apps "$STAGES"; for j in $JOBS; do stop_server "${j%%:*}"; done; kill $PIDS 2>/dev/null
    fi
  fi
done
wait
mkdir -p "$H/results/archive/before_glmtopup_9dec"
cp -n "$H"/results/distill_${DV}_eval*.csv "$H/results/archive/before_glmtopup_9dec/" 2>/dev/null
mkdir -p "$H/results/logs/p2gen_runs/$DV"
DISTILL_V=$DV DISTILL_ENVS=$ALL7 DISTILL_HELD_OUT=$ALL7 upy ../scripts/distill_eval.py score > "$H/results/logs/p2gen_runs/$DV/score_glmtopup.txt" 2>&1 \
  && say "score: $(grep -E "^(c80t|c80v) " "$H/results/logs/p2gen_runs/$DV/score_glmtopup.txt" | tr -s ' ' | paste -sd';' -)" \
  || say "score: $DV FAILED (score_glmtopup.txt)"
for st in ${STAGES//,/ }; do [ -d "$H/results/raw/$st" ] && upload_stage "$st" "distill/$DV/eval/raw/$st"; done
say "GLMTOPUP ALL DONE (Modal \$$(spent) since $START_HOUR UTC, whole workspace); the launch box is idle"
