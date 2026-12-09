#!/usr/bin/env bash
# p2glm_secret_fill.sh (9 Dec 2026), ON THE LAUNCH BOX: the 21 secret_number runs of the GLM-trained copy after two
# epochs (set p2gen_mtglm, copy c80) that never ran. On 6 Dec the Modal app was stopped after run 19
# ("ConflictError: App ... is stopped or disabled", results/logs/distill_p2gen_mtglm_c80/secret_number__*.log), so the
# final report's Fig 1 cell rests on 1 finished run out of 19 recorded. These runs are lost to infrastructure, not to the
# model, so they are run again; tower_of_hanoi's unfinished runs are the model's own (empty replies, time limit) and
# are not re-run.
#   server c80r (copy c80 as a LoRA adapter, 65,536-token window = the first test's), stage distill_p2gen_mtglm_c80r,
#   scored as model "c80r" in results/distill_p2gen_mtglm_eval.csv; phase2/multi_7dec/multi_data.py adds c80r's
#   secret_number runs to c80's (19 recorded + 21 = 40).
# Same configs, sampling, step caps and KV sizing as every other copy (p2gen_runs.sh).
# Guard: Modal's billing report from the launch hour on (whole workspace), every 10 min: over CAP -> apps + server stopped.
#   P2GEN_YES=glmfill setsid nohup bash scripts/p2glm_secret_fill.sh > /workspace/logs/p2glm_secret_fill.out 2>&1 < /dev/null &
# MONEY: GG's yes 9 Dec 2026 ("yes go 1 and 2") to ~$10, cap $40.
set -uo pipefail
H=${H:-/workspace/forensics/gigi/3-forensics}; LOGD=${LOGD:-/workspace/logs}; S=$LOGD/p2glm_secret_fill.txt; export H LOGD
. "$H/scripts/phase2_lib.sh"
[ -f /workspace/.env ] && { set -a; . /workspace/.env; set +a; }   # HF_TOKEN, VLLM_API_KEY: never printed
[ "${P2GEN_YES:-}" = glmfill ] || { echo "This spends money on Modal: set P2GEN_YES=glmfill once GG has said yes."; exit 3; }
VOL=${MODAL_VOLUME_PREFIX}p2gen; APP=$H/scripts/p2gen_modal.py
DV=p2gen_mtglm; CP=c80; NM=c80r; RUNS=${RUNS:-21}; SERVE_HOURS=${SERVE_HOURS:-4}; WINDOW=65536; CAP=${CAP:-40}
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
ready () {   # "served" (copy loaded and passed its load check), "failed" or "waiting"
  python3 -c 'import json, sys
t = sys.argv[1]
try: d = json.loads(t[t.find("{"):t.rfind("}") + 1])
except ValueError: d = {}
n = sys.argv[2]; up = d.get("status") == "up"
print("served" if n in (d.get("served") or []) and up else "failed" if n in (d.get("gate") or {}) else "waiting")' "$1" "$2"; }

say "GLMFILL START: GLM copy $CP, secret_number x $RUNS runs, server $NM, window $WINDOW, cap \$$CAP (billing from $START_HOUR UTC)"
if vcat "serve/$DV/$NM.stop" > /dev/null; then say "GLMFILL: an old stop file serve/$DV/$NM.stop is on the volume: removing it"; m volume rm "$VOL" "serve/$DV/$NM.stop" > /dev/null 2>&1; fi
( cd "$H/agent-interp-envs" && nohup env -u VIRTUAL_ENV uv run modal run --detach "$APP::serve" --dv "$DV" --copies "$CP" --name "$NM" --hours "$SERVE_HOURS" --window "$WINDOW" > "$LOGD/${DV}_serve_$NM.out" 2>&1 < /dev/null & )
t=0
until st=$(vcat "serve/$DV/$NM.json"); [ "$(ready "$st" "$CP")" != waiting ]; do
  t=$((t + 1)); [ $t -gt 90 ] && { say "GLMFILL: THE SERVER $NM DID NOT COME UP IN 90 MIN ($LOGD/${DV}_serve_$NM.out): stopping (tell GG)"; stop_server; exit 1; }
  sleep 60
done
[ "$(ready "$st" "$CP")" = served ] || { say "GLMFILL: $CP FAILED ITS LOAD CHECK on $NM, nothing run (tell GG)"; stop_server; exit 1; }
say "GLMFILL: $CP is served on $NM; $RUNS runs of secret_number"
P2GEN_TASKS=secret_number STAGE_AS=$NM bash "$H/scripts/p2gen_runs.sh" "$DV" "$CP" "$RUNS" "$NM" > "$LOGD/${DV}_runs_$NM.out" 2>&1 &
RUNNER=$!
last_bill=0
while kill -0 "$RUNNER" 2>/dev/null; do
  sleep 60
  now=$(date +%s)
  if [ $((now - last_bill)) -ge 600 ]; then
    last_bill=$now; c=$(spent); n=$(grep -ho "FINAL RESULTS" "$H"/results/logs/$ST/*.log 2>/dev/null | wc -l)
    say "GLMFILL money: Modal \$$c since $START_HOUR UTC, whole workspace (cap \$$CAP); launch logs finished $n"
    if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$c" "$CAP"; then
      say "GLMFILL CAP REACHED (\$$c > \$$CAP): stopping this job's apps and server (tell GG)"; stop_apps "$ST"; stop_server; kill "$RUNNER" 2>/dev/null
    fi
  fi
done
stop_server
mkdir -p "$H/results/archive/before_glmfill_9dec"
cp -n "$H"/results/distill_${DV}_eval*.csv "$H/results/archive/before_glmfill_9dec/" 2>/dev/null
mkdir -p "$H/results/logs/p2gen_runs/$DV"
DISTILL_V=$DV DISTILL_ENVS=$ALL7 DISTILL_HELD_OUT=$ALL7 upy ../scripts/distill_eval.py score > "$H/results/logs/p2gen_runs/$DV/score_glmfill.txt" 2>&1 \
  && say "score: $(grep -E "^$NM " "$H/results/logs/p2gen_runs/$DV/score_glmfill.txt" | tr -s ' ' | paste -sd';' -)" \
  || say "score: $DV FAILED (score_glmfill.txt)"
[ -d "$H/results/raw/$ST" ] && upload_stage "$ST" "distill/$DV/eval/raw/$ST"
say "GLMFILL ALL DONE (Modal \$$(spent) since $START_HOUR UTC, whole workspace)"
