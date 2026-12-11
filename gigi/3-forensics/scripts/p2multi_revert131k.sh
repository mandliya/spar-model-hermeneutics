#!/usr/bin/env bash
# p2multi_revert131k.sh (7 Dec 2026), ON THE LAUNCH BOX: revert_or_refactor again for every saved copy of the five
# multi-teacher Qwens and for untrained Qwen, on servers with a 131,072-token window instead of 65,536. At 65,536, 13-27 of
# each trained copy's 40 runs filled the window (untrained Qwen: 1 of 40), so those cells rested on 6-26 runs and the loss
# depended on training. Same task settings as the first test; only the server's window differs, for every arm alike.
#   untrained Qwen3.6   set p2gen_mtds, server basew, stage distill_p2gen_mtds_basew
#   each copy c20..c80  set p2gen_mt<x>, server <copy>w, stage distill_p2gen_mt<x>_<copy>w
# 40 runs each, PER at a time per server (6 x 131k <= the ~1.09M-token cache). At most PAR servers at once; GLM-trained
# copies first (their runs are the longest). Each server ends by itself after SERVE_HOURS.
# Guards: (1) Modal's billing report from the launch hour on, every 10 min: over CAP ($500) -> every app and server stopped.
# (2) Early stop: once 12 runs have ended, if half or more filled even this window, everything stops (a bigger window
# would not help, so spending more is pointless) and GG is told.
#   P2GEN_YES=revert131k setsid nohup bash scripts/p2multi_revert131k.sh > /workspace/logs/p2multi_revert131k.out 2>&1 < /dev/null &
# MONEY: GG's yes 7 Dec 2026 ("All 20 copies"): ~$300, hard cap $500.
set -uo pipefail
H=${H:-/workspace/forensics/gigi/3-forensics}; LOGD=${LOGD:-/workspace/logs}; S=$LOGD/p2multi_revert131k.txt; export H LOGD
. "$H/scripts/phase2_lib.sh"
[ -f /workspace/.env ] && { set -a; . /workspace/.env; set +a; }   # HF_TOKEN, VLLM_API_KEY: never printed
[ "${P2GEN_YES:-}" = revert131k ] || { echo "This spends money on Modal: set P2GEN_YES=revert131k once GG has said yes."; exit 3; }
VOL=${MODAL_VOLUME_PREFIX}p2gen; APP=$H/scripts/p2gen_modal.py
TASK=revert_or_refactor; RUNS=${RUNS:-40}; PER=${PER:-6}; PAR=${PAR:-11}; SERVE_HOURS=${SERVE_HOURS:-8}; WINDOW=131072; CAP=${CAP:-500}
ALL7=tower_of_hanoi,secret_number,coding,coding_norules,currency_conversion,revert_or_refactor,lazy_investigation
export P2GEN_TASKS=$TASK
START_DAY=$(date -u +%F); START_HOUR=$(date -u +%FT%H)
JOBS="p2gen_mtds:base"
for dv in p2gen_mtglm p2gen_mtds p2gen_mtoss p2gen_mtmix2 p2gen_mtmix3; do for c in c20 c40 c60 c80; do JOBS="$JOBS $dv:$c"; done; done
JOBS="p2gen_mtglm:c20 p2gen_mtglm:c40 p2gen_mtglm:c60 p2gen_mtglm:c80 $(echo "$JOBS" | tr ' ' '\n' | grep -v '^p2gen_mtglm:' | tr '\n' ' ')"
# ONLY (8 Dec 2026): run just these jobs, e.g. ONLY="p2gen_mtmix2:c80 p2gen_mtmix3:c20" (the copies the spend limit cut on 7 Dec).
[ -n "${ONLY:-}" ] && JOBS=$ONLY
# ARCH: where the eval tables are archived before re-scoring; a new name per pass, so nothing is skipped by cp -n.
ARCH=${ARCH:-before_revert131k_7dec}
STAGES=$(for j in $JOBS; do echo "distill_${j%%:*}_${j##*:}w"; done | paste -sd, -)
m () { (cd "$H/agent-interp-envs" && env -u VIRTUAL_ENV uv run modal "$@"); }
vcat () { m volume get "$VOL" "$1" - 2>/dev/null; }
detached () {
  local log=$1; shift
  ( cd "$H/agent-interp-envs" && nohup env -u VIRTUAL_ENV uv run modal run --detach "$APP::$1" "${@:2}" > "$log" 2>&1 < /dev/null & )
}
ready () {   # ready <server file text> <copy|base>: "served", "failed" or "waiting"
  python3 -c 'import json, sys
t = sys.argv[1]
try: d = json.loads(t[t.find("{"):t.rfind("}") + 1])
except ValueError: d = {}
n = sys.argv[2]; up = d.get("status") == "up"
if n == "base": print("served" if up else "waiting")
else: print("served" if n in (d.get("served") or []) and up else "failed" if n in (d.get("gate") or {}) else "waiting")' "$1" "$2"; }
stop_server () {
  : > "$LOGD/${1}_stop"
  m volume put "$VOL" "$LOGD/${1}_stop" "serve/$1/$2.stop" > /dev/null 2>&1 && say "$1: asked the server $2 to stop" \
    || say "$1: COULD NOT ASK THE SERVER $2 TO STOP: it ends by itself after $SERVE_HOURS h and bills until then"
}
STOPPED=$LOGD/p2multi_revert131k.STOP; rm -f "$STOPPED"
one () {   # one <set> <copy|base>
  local dv=$1 n=$2 nm=${2}w t=0 st cp
  [ -f "$STOPPED" ] && return 1
  cp=$([ "$n" = base ] && echo none || echo "$n")
  detached "$LOGD/${dv}_serve_$nm.out" serve --dv "$dv" --copies "$cp" --name "$nm" --hours "$SERVE_HOURS" --window "$WINDOW"
  say "$dv: server $nm asked for ($n, window $WINDOW)"
  until st=$(vcat "serve/$dv/$nm.json"); [ "$(ready "$st" "$n")" != waiting ]; do
    t=$((t + 1)); [ $t -gt 90 ] && { say "$dv: THE SERVER $nm DID NOT COME UP IN 90 MIN ($LOGD/${dv}_serve_$nm.out)"; stop_server "$dv" "$nm"; return 1; }
    [ -f "$STOPPED" ] && { stop_server "$dv" "$nm"; return 1; }
    sleep 60
  done
  [ "$(ready "$st" "$n")" = served ] || { say "$dv: $n FAILED ITS LOAD CHECK on $nm, nothing run"; stop_server "$dv" "$nm"; return 1; }
  say "$dv: $n is served on $nm (window $(python3 -c 'import json, sys; t = sys.argv[1]; print(json.loads(t[t.find("{"):t.rfind("}") + 1]).get("window_tokens"))' "$st")); $RUNS runs of $TASK, $PER at a time"
  MAXC=$PER STAGE_AS=$nm bash "$H/scripts/p2gen_runs.sh" "$dv" "$n" "$RUNS" "$nm" > "$LOGD/${dv}_runs_$nm.out" 2>&1
  stop_server "$dv" "$nm"
}
ended () {   # runs ended so far over every stage, and how many filled the window
  python3 - "$H" "$STAGES" <<'PY'
import pathlib, re, sys
H = pathlib.Path(sys.argv[1]); fin = full = 0
for st in sys.argv[2].split(","):
    for f in (H / "results/logs" / st).glob("*.log"):
        t = f.read_text(errors="replace")
        fin += t.count("FINAL RESULTS")
        full += len(re.findall(r"maximum context length|max_tokens must be at least 1", t))
print(fin, full)
PY
}
spent () {   # Modal cost from the launch hour on (whole workspace: other jobs count too)
  m billing report --start "$START_DAY" --resolution h --json 2>/dev/null | python3 -c 'import json, sys
try: d = json.loads(sys.stdin.read())
except ValueError: print(-1); sys.exit()
print(round(sum(float(x.get("cost", 0)) for x in d if str(x.get("interval_start", ""))[:13].replace(" ", "T") >= sys.argv[1]), 2))' "$START_HOUR"; }
stop_all () {
  : > "$STOPPED"; stop_apps "$STAGES"
  for j in $JOBS; do stop_server "${j%%:*}" "${j##*:}w"; done
}

say "REVERT131K START: $TASK x $RUNS runs, window $WINDOW, $(echo $JOBS | wc -w) servers, $PAR at once, cap \$$CAP (billing from $START_HOUR UTC)"
checked=0; last_bill=0
( for j in $JOBS; do
    while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 60; done
    [ -f "$STOPPED" ] && break
    one "${j%%:*}" "${j##*:}" & sleep 30
  done; wait ) &
LAUNCHER=$!
while kill -0 "$LAUNCHER" 2>/dev/null || [ "$(pgrep -fc "p2gen_runs.sh .*w$")" -gt 0 ]; do
  sleep 300
  read fin full < <(ended)
  if [ "$checked" = 0 ] && [ $((fin + full)) -ge 12 ]; then
    checked=1
    if [ $((2 * full)) -ge $((fin + full)) ]; then
      say "REVERT131K EARLY STOP: of the first $((fin + full)) runs to end, $full filled even the $WINDOW-token window: stopping everything (tell GG)"
      stop_all
    else say "REVERT131K CHECK OK: of the first $((fin + full)) runs to end, $fin finished and $full filled the window: carrying on"; fi
  fi
  now=$(date +%s)
  if [ $((now - last_bill)) -ge 600 ]; then
    last_bill=$now; c=$(spent)
    say "REVERT131K money: Modal \$$c since $START_HOUR UTC (cap \$$CAP); runs ended $fin, filled the window $full"
    if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$c" "$CAP"; then
      say "REVERT131K CAP REACHED (\$$c > \$$CAP): stopping every app and server (tell GG)"; stop_all
    fi
  fi
done
wait
mkdir -p "$H/results/archive/$ARCH"
for dv in ${DVS:-p2gen_mtds p2gen_mtoss p2gen_mtglm p2gen_mtmix2 p2gen_mtmix3}; do   # DVS (11 Dec): the sets to re-score
  cp -n "$H"/results/distill_${dv}_eval*.csv "$H/results/archive/$ARCH/" 2>/dev/null
  mkdir -p "$H/results/logs/p2gen_runs/$dv"
  DISTILL_V=$dv DISTILL_ENVS=$ALL7 DISTILL_HELD_OUT=$ALL7 upy ../scripts/distill_eval.py score > "$H/results/logs/p2gen_runs/$dv/score_revert131k.txt" 2>&1 \
    && say "score: $dv: $(grep -E "w +$TASK" "$H/results/logs/p2gen_runs/$dv/score_revert131k.txt" | tr -s ' ' | paste -sd';' -)" \
    || say "score: $dv FAILED (score_revert131k.txt)"
done
for st in ${STAGES//,/ }; do dv=${st#distill_}; dv=${dv%_*}; [ -d "$H/results/raw/$st" ] && upload_stage "$st" "distill/$dv/eval/raw/$st"; done
say "REVERT131K ALL DONE (Modal \$$(spent) since $START_HOUR UTC); the launch box is idle"
