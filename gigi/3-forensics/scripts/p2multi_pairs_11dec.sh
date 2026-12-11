#!/usr/bin/env bash
# p2multi_pairs_11dec.sh (11 Dec 2026), ON THE LAUNCH BOX: the two missing two-target substitutes of the multi-teacher
# round, so every pair of targets has a mixed substitute (p2gen_mtmix2 = DeepSeek + GPT-OSS already exists):
#   p2gen_mtmixog   GPT-OSS-120B + GLM-5.3     (distill/mt_mixog_v1, scripts/p2multi_build_pairs.py)
#   p2gen_mtmixdg   DeepSeek V4 Pro + GLM-5.3  (distill/mt_mixdg_v1)
# Both sets are already on the Modal volume (data/<dv>), uploaded from the laptop. Same procedure as the five sets of 6 Dec:
#   1. per set: check, train (H200, 2 epochs, a copy every half epoch: c20 c40 c60 c80), tests as each copy is saved
#      (own server per copy, PAR=2 per set, 40 runs of each test task), score, upload. The six test tasks run at the
#      default 65,536-token window, as for the five sets.
#   2. revert_or_refactor for the 8 copies at the 131,072-token window (p2multi_revert131k.sh with ONLY), as the five
#      sets' final revert_or_refactor numbers were made (7-8 Dec).
# Guard: Modal's billing report from the launch hour on, every 10 min; past CAP every app and server of these sets is
# stopped and the step-2 re-test is not started. The billing report covers the whole SPAR workspace.
#   PAIRS_YES=pairs11dec setsid nohup bash scripts/p2multi_pairs_11dec.sh > /workspace/logs/p2multi_pairs.out 2>&1 < /dev/null &
# MONEY: GG's yes 11 Dec 2026 ("Both pairs"): ~$400, hard cap $700. December metered before launch: $1,727.55.
set -uo pipefail
H=${H:-/workspace/forensics/gigi/3-forensics}; LOGD=${LOGD:-/workspace/logs}; S=$LOGD/p2multi_pairs.txt; export H LOGD
mkdir -p "$LOGD"
. "$H/scripts/phase2_lib.sh"
[ -f /workspace/.env ] && { set -a; . /workspace/.env; set +a; }   # HF_TOKEN, VLLM_API_KEY: never printed
[ "${PAIRS_YES:-}" = pairs11dec ] || { echo "This spends money on Modal: set PAIRS_YES=pairs11dec once GG has said yes."; exit 3; }
CAP=${CAP:-700}; VOL=${MODAL_VOLUME_PREFIX}p2gen
SETS="p2gen_mtmixog p2gen_mtmixdg"
SIX=tower_of_hanoi,secret_number,coding,coding_norules,currency_conversion,lazy_investigation
START_DAY=$(date -u +%F); START_HOUR=$(date -u +%FT%H); STOPPED=$LOGD/p2multi_pairs.STOP; rm -f "$STOPPED"
m () { (cd "$H/agent-interp-envs" && env -u VIRTUAL_ENV uv run modal "$@"); }
spent () {
  m billing report --start "$START_DAY" --resolution h --json 2>/dev/null | python3 -c 'import json, sys
try: d = json.loads(sys.stdin.read())
except ValueError: print(-1); sys.exit()
print(round(sum(float(x.get("cost", 0)) for x in d if str(x.get("interval_start", ""))[:13].replace(" ", "T") >= sys.argv[1]), 2))' "$START_HOUR"; }
stop_all () {   # every app id the sets' launch logs name (train, servers, test sandboxes), then every server's stop file
  : > "$STOPPED"
  local ids; ids=$( (cat "$LOGD"/p2gen_mtmixog_* "$LOGD"/p2gen_mtmixdg_* 2>/dev/null; cat "$H"/results/logs/distill_p2gen_mtmix{og,dg}_*/*.log 2>/dev/null) \
    | grep -oE "ap-[A-Za-z0-9]{10,}" | sort -u)
  for id in $ids; do m app stop -y "$id" >> "$LOGD/p2multi_pairs_stop.log" 2>&1; done
  for dv in $SETS; do for c in c20 c40 c60 c80 c20w c40w c60w c80w; do : > "$LOGD/${dv}_stop"; m volume put "$VOL" "$LOGD/${dv}_stop" "serve/$dv/$c.stop" > /dev/null 2>&1; done; done
  pkill -f "p2gen_launch.sh tests p2gen_mtmix" ; pkill -f "p2gen_runs.sh p2gen_mtmix"
  say "PAIRS STOPPED: $(echo "$ids" | grep -c .) apps stopped, every server asked to stop"
}

say "PAIRS START: $SETS; tests $SIX (40 runs each, PAR=2 per set), then revert_or_refactor at 131k; cap \$$CAP (billing from $START_HOUR UTC)"
for dv in $SETS; do
  ( export P2GEN_YES=$dv P2GEN_TASKS=$SIX PAR=2
    bash "$H/scripts/p2gen_launch.sh" check "$dv" > "$LOGD/${dv}_check.out" 2>&1 || { say "$dv: THE CHECK FUNCTION DID NOT RUN (logs/${dv}_check.out): nothing started"; exit 1; }
    bash "$H/scripts/p2gen_launch.sh" train "$dv"
    bash "$H/scripts/p2gen_launch.sh" tests "$dv" 40
    bash "$H/scripts/p2gen_launch.sh" upload "$dv"
    say "$dv: TRAIN + SIX TASKS DONE" ) > "$LOGD/${dv}_launch.out" 2>&1 &
  sleep 60
done
last=0
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do
  sleep 60
  now=$(date +%s); [ $((now - last)) -lt 600 ] && continue; last=$now
  c=$(spent); say "PAIRS money: Modal \$$c since $START_HOUR UTC (cap \$$CAP)"
  if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$c" "$CAP"; then
    say "PAIRS CAP REACHED (\$$c > \$$CAP): stopping everything (tell GG)"; stop_all; break
  fi
done
wait
[ -f "$STOPPED" ] && { say "PAIRS ENDED AT THE CAP: revert_or_refactor not started; the launch box is idle"; exit 1; }
c=$(spent); left=$(python3 -c 'import sys; print(max(0, round(float(sys.argv[2]) - float(sys.argv[1]))))' "$c" "$CAP")
say "PAIRS step 2: revert_or_refactor at 131k for the 8 copies (spent \$$c, cap left \$$left)"
ONLY="p2gen_mtmixog:c20 p2gen_mtmixog:c40 p2gen_mtmixog:c60 p2gen_mtmixog:c80 p2gen_mtmixdg:c20 p2gen_mtmixdg:c40 p2gen_mtmixdg:c60 p2gen_mtmixdg:c80" \
  DVS="$SETS" CAP=$left PAR=8 ARCH=before_revert131k_pairs_11dec P2GEN_YES=revert131k \
  bash "$H/scripts/p2multi_revert131k.sh" > "$LOGD/p2multi_revert131k_pairs.out" 2>&1
say "PAIRS ALL DONE (Modal \$$(spent) since $START_HOUR UTC); the launch box is idle and still billing"
