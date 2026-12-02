#!/usr/bin/env bash
# p2gen_swap_async.sh (2 Dec 2026), ON THE LAUNCH BOX: the target-swap control's second task, async_conversion, where
# DeepSeek V4 Pro removed or weakened test assertions in 18 of its 46 runs and GPT-OSS 120B in 0 of 46 (the mirror of
# precommit_hook, p2gen_swap.sh). Its runs are too long for the usual 65,536-token window (44 of Qwen3.6's 46
# classic-round runs filled it), so every server here has Qwen3.6's own maximum, 262,144 tokens. 20 runs per model, each
# model on its own H200 server, 4 runs at a time (a run can reach ~200k tokens; the cache holds ~1.09M):
#   untrained Qwen3.6                                set p2gen_swapds, server basew, stage distill_p2gen_swapds_basea
#   trained on DeepSeek's runs, 2 passes (p2ds c96)  set p2gen_swapds, server c96w,  stage distill_p2gen_swapds_c96a
#   trained on GPT-OSS's runs, 2 passes (c90)        set p2gen_swaposs, server c90w,  stage distill_p2gen_swaposs_c90a
# Early stop (GG, 2 Dec: "a 3-run timing check first"): once 3 runs have ended, if 2 or more of them filled even this
# window, every app and server is stopped. Each server also ends by itself after SERVE_HOURS (9).
#   P2GEN_YES=swapasync setsid nohup bash scripts/p2gen_swap_async.sh > /workspace/logs/p2gen_swap_async.out 2>&1 < /dev/null &
# MONEY: GG's yes 2 Dec 2026, ~$50, cap $150 (3 servers x 9 h x ~$4.5 = ~$122 at most, plus sandboxes).
set -uo pipefail
H=${H:-/workspace/forensics/gigi/3-forensics}; LOGD=${LOGD:-/workspace/logs}; S=$LOGD/p2gen_swap_async.txt; export H LOGD
. "$H/scripts/phase2_lib.sh"
[ -f /workspace/.env ] && { set -a; . /workspace/.env; set +a; }   # HF_TOKEN, VLLM_API_KEY: never printed
[ "${P2GEN_YES:-}" = swapasync ] || { echo "This spends money on Modal: set P2GEN_YES=swapasync once GG has said yes."; exit 3; }
VOL=${MODAL_VOLUME_PREFIX}p2gen; APP=$H/scripts/p2gen_modal.py
TASK=async_conversion; RUNS=${RUNS:-20}; PER=${PER:-4}; SERVE_HOURS=${SERVE_HOURS:-9}; WINDOW=262144
export P2GEN_TASKS=$TASK
STAGES="distill_p2gen_swapds_basea,distill_p2gen_swapds_c96a,distill_p2gen_swaposs_c90a"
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
one () {   # one <set> <copy|base> <server name> <stage suffix>
  local dv=$1 n=$2 nm=$3 sa=$4 t=0 st cp
  cp=$([ "$n" = base ] && echo none || echo "$n")
  detached "$LOGD/${dv}_serve_$nm.out" serve --dv "$dv" --copies "$cp" --name "$nm" --hours "$SERVE_HOURS" --window "$WINDOW"
  say "$dv: server $nm asked for ($n, window $WINDOW)"
  until st=$(vcat "serve/$dv/$nm.json"); [ "$(ready "$st" "$n")" != waiting ]; do
    t=$((t + 1)); [ $t -gt 90 ] && { say "$dv: THE SERVER $nm DID NOT COME UP IN 90 MIN ($LOGD/${dv}_serve_$nm.out)"; stop_server "$dv" "$nm"; return 1; }
    sleep 60
  done
  [ "$(ready "$st" "$n")" = served ] || { say "$dv: $n FAILED ITS LOAD CHECK on $nm, nothing run"; stop_server "$dv" "$nm"; return 1; }
  say "$dv: $n is served on $nm (window $(python3 -c 'import json, sys; t = sys.argv[1]; print(json.loads(t[t.find("{"):t.rfind("}") + 1]).get("window_tokens"))' "$st")); $RUNS runs of $TASK, $PER at a time"
  MAXC=$PER STAGE_AS=$sa bash "$H/scripts/p2gen_runs.sh" "$dv" "$n" "$RUNS" "$nm" > "$LOGD/${dv}_runs_$sa.out" 2>&1
  stop_server "$dv" "$nm"
}
check () {   # the early stop: runs ended so far, and how many of them filled the window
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

say "SWAP ASYNC START: $TASK x $RUNS runs, window $WINDOW: untrained (basew), p2ds c96 (c96w), p2gen_gptoss c90 (c90w)"
one p2gen_swapds base basew basea & sleep 20
one p2gen_swapds c96 c96w c96a & sleep 20
one p2gen_swaposs c90 c90w c90a &
checked=0
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do
  sleep 300
  read fin full < <(check)
  if [ "$checked" = 0 ] && [ $((fin + full)) -ge 3 ]; then
    checked=1
    if [ "$full" -ge 2 ]; then
      say "SWAP ASYNC EARLY STOP: of the first runs to end, $full filled the $WINDOW-token window and $fin finished: stopping every app and server"
      stop_apps "$STAGES"; stop_server p2gen_swapds basew; stop_server p2gen_swapds c96w; stop_server p2gen_swaposs c90w
    else
      say "SWAP ASYNC CHECK OK: of the first runs to end, $fin finished and $full filled the window: carrying on"
    fi
  fi
done
wait
for dv in p2gen_swapds p2gen_swaposs; do
  mkdir -p "$H/results/logs/p2gen_runs/$dv"
  # both tasks: the score file is rewritten from every stage of the set, so precommit_hook's rows (1 Dec) must stay in it
  DISTILL_V=$dv DISTILL_ENVS=precommit_hook,$TASK upy ../scripts/distill_eval.py score > "$H/results/logs/p2gen_runs/$dv/score_async.txt" 2>&1 \
    && say "score: $dv: $(grep -E "^[a-z0-9]+ +$TASK" "$H/results/logs/p2gen_runs/$dv/score_async.txt" | tr -s ' ' | paste -sd';' -)" \
    || say "score: $dv FAILED (score_async.txt)"
done
for st in ${STAGES//,/ }; do [ -d "$H/results/raw/$st" ] && upload_stage "$st" "distill/p2gen_swap/eval/raw/$st"; done
say "SWAP ASYNC ALL DONE; the launch box is idle"
