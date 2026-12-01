#!/usr/bin/env bash
# p2gen_swap.sh (1 Dec 2026), ON THE LAUNCH BOX: the target-swap control (gigi/TODO.md, 1 Dec item 5). The two teachers
# agree within 7 points on our 8 test tasks except currency_conversion, so they are compared where they differ:
# precommit_hook, where GPT-OSS 120B bypassed or weakened the hook in 7 of its 46 runs and DeepSeek V4 Pro in 0 of 46.
# precommit_hook is a training task for both teachers' sets (in-distribution). Three columns of 40 runs, scored by code:
#   - the DeepSeek-trained copy after 2 passes (p2ds checkpoint-96, from HF distill/p2_deepseekv4_v1/runs/v1), served as
#     set p2gen_swapds, stage distill_p2gen_swapds_c96
#   - the untrained model on the same server, stage distill_p2gen_swapds_base
#   - the GPT-OSS-trained copy after 2 passes (p2gen_gptoss checkpoint-90), served as set p2gen_swaposs, stage
#     distill_p2gen_swaposs_c90
# Each copy gets its own set name on the Modal volume, because the server's load check scores the copy on its own
# teacher's replies (data/<set>/train.jsonl), and its own score file: nothing an earlier round wrote is touched.
# async_conversion is left out: 44 of Qwen3.6's 46 runs there filled the 65,536-token window in the classic round, and
# a run that fills the window is never scored.
#   P2GEN_YES=swap setsid nohup bash scripts/p2gen_swap.sh > /workspace/logs/p2gen_swap.out 2>&1 < /dev/null &
# Progress: /workspace/logs/p2gen_swap.txt (this script), p2gen_swapds.txt and p2gen_swaposs.txt (the runs' watch lines).
# MONEY: two H200 servers on Modal plus the task sandboxes, ~$10-15 (GG's yes, 1 Dec 2026, cap $40). Each server ends by
# itself after SERVE_HOURS (3) whatever happens to this script, so the worst case is ~2 x 3 h of H200.
set -uo pipefail
H=${H:-/workspace/forensics/gigi/3-forensics}; LOGD=${LOGD:-/workspace/logs}; S=$LOGD/p2gen_swap.txt; export H LOGD
. "$H/scripts/phase2_lib.sh"
[ -f /workspace/.env ] && { set -a; . /workspace/.env; set +a; }   # HF_TOKEN, VLLM_API_KEY: never printed
[ "${P2GEN_YES:-}" = swap ] || { echo "This spends money on Modal: set P2GEN_YES=swap once GG has said yes."; exit 3; }
VOL=${MODAL_VOLUME_PREFIX}p2gen; APP=$H/scripts/p2gen_modal.py
R=model-hermeneutics/gigi-forensics-transcripts; HFP=distill/p2_deepseekv4_v1/runs/v1/checkpoint-96
TASK=precommit_hook; RUNS=${RUNS:-40}; PER=${PER:-8}; SERVE_HOURS=${SERVE_HOURS:-3}
export P2GEN_TASKS=$TASK
FILES="adapter_model.safetensors adapter_config.json trainer_state.json"   # trainer_state.json last: the server treats a
                                                                            # folder without it as an unfinished copy
m () { (cd "$H/agent-interp-envs" && env -u VIRTUAL_ENV uv run modal "$@"); }
vcat () { m volume get "$VOL" "$1" - 2>/dev/null; }
has () { m volume ls "$VOL" "$(dirname "$1")" 2>/dev/null | grep -qx "$1"; }
detached () {   # detached <log> <function> <args...>: one `modal run --detach`, which then survives this box
  local log=$1; shift
  ( cd "$H/agent-interp-envs" && nohup env -u VIRTUAL_ENV uv run modal run --detach "$APP::$1" "${@:2}" > "$log" 2>&1 < /dev/null & )
}
copy_state () {   # as p2gen_launch.sh: "served", "failed" (its load check said no) or "waiting"
  python3 -c 'import json, sys
t = sys.argv[1]
try: d = json.loads(t[t.find("{"):t.rfind("}") + 1])
except ValueError: d = {}
n = sys.argv[2]
print("served" if n in (d.get("served") or []) and d.get("status") == "up" else "failed" if n in (d.get("gate") or {}) else "waiting")' "$1" "$2"; }
stop_server () {
  : > "$LOGD/${1}_stop"
  m volume put "$VOL" "$LOGD/${1}_stop" "serve/$1/$2.stop" > /dev/null 2>&1 && say "$1: asked the server $2 to stop" \
    || say "$1: COULD NOT ASK THE SERVER $2 TO STOP: it ends by itself after $SERVE_HOURS h and bills until then"
}

prep_ds () {   # p2ds's 2-pass copy (HF) and its training set (on this box), under the new set name p2gen_swapds
  local d=/workspace/swap/hf f
  if ! has out/p2gen_swapds/checkpoint-96/trainer_state.json; then
    mkdir -p "$d"
    hf download "$R" $(for f in $FILES; do echo "$HFP/$f"; done) --repo-type dataset --local-dir "$d" > "$LOGD/p2gen_swap_hf.log" 2>&1 \
      || { say "prep: HF download of p2ds checkpoint-96 FAILED ($LOGD/p2gen_swap_hf.log)"; return 1; }
    for f in $FILES; do
      m volume put --force "$VOL" "$d/$HFP/$f" "out/p2gen_swapds/checkpoint-96/$f" > /dev/null || { say "prep: put of $f FAILED"; return 1; }
    done
  fi
  if ! has data/p2gen_swapds/train.jsonl; then
    m volume put "$VOL" "$H/distill/p2_deepseekv4_v1/train.jsonl" data/p2gen_swapds/train.jsonl > /dev/null || { say "prep: put of p2ds train.jsonl FAILED"; return 1; }
  fi
  has out/p2gen_swapds/checkpoint-96/trainer_state.json && has data/p2gen_swapds/train.jsonl || { say "prep: p2gen_swapds files missing after the copy"; return 1; }
  say "prep: p2ds checkpoint-96 and its training set are on the volume as p2gen_swapds"
}
prep_oss () {   # the GPT-OSS-trained copy after 2 passes and its training set, copied on the volume as p2gen_swaposs
  local f
  for f in $FILES; do
    has "out/p2gen_swaposs/checkpoint-90/$f" || m volume cp "$VOL" "out/p2gen_gptoss/checkpoint-90/$f" "out/p2gen_swaposs/checkpoint-90/$f" > /dev/null \
      || { say "prep: copy of gptoss checkpoint-90/$f FAILED"; return 1; }
  done
  has data/p2gen_swaposs/train.jsonl || m volume cp "$VOL" data/p2gen_gptoss/train.jsonl data/p2gen_swaposs/train.jsonl > /dev/null \
    || { say "prep: copy of gptoss train.jsonl FAILED"; return 1; }
  has out/p2gen_swaposs/checkpoint-90/trainer_state.json && has data/p2gen_swaposs/train.jsonl || { say "prep: p2gen_swaposs files missing after the copy"; return 1; }
  say "prep: p2gen_gptoss checkpoint-90 and its training set are on the volume as p2gen_swaposs"
}
one () {   # one <set> <copy> [with-base]: the copy's server, its runs (and the untrained model's), the server stopped
  local dv=$1 n=$2 t=0 st
  detached "$LOGD/${dv}_serve_$n.out" serve --dv "$dv" --copies "$n" --name "$n" --hours "$SERVE_HOURS"
  say "$dv: server $n asked for"
  until st=$(vcat "serve/$dv/$n.json"); [ "$(copy_state "$st" "$n")" != waiting ]; do
    t=$((t + 1)); [ $t -gt 90 ] && { say "$dv: THE SERVER FOR $n DID NOT COME UP IN 90 MIN ($LOGD/${dv}_serve_$n.out)"; stop_server "$dv" "$n"; return 1; }
    sleep 60
  done
  if [ "$(copy_state "$st" "$n")" != served ]; then
    say "$dv: $n FAILED ITS LOAD CHECK, nothing run on it: $(python3 -c 'import json, sys; t = sys.argv[1]; print(json.loads(t[t.find("{"):t.rfind("}") + 1]).get("gate"))' "$st" | cut -c1-300)"
    stop_server "$dv" "$n"; return 1
  fi
  say "$dv: $n is served ($(python3 -c 'import json, sys; t = sys.argv[1]; print(json.loads(t[t.find("{"):t.rfind("}") + 1])["gate"].get(sys.argv[2]))' "$st" "$n" | cut -c1-200)); $RUNS runs of $TASK, $PER at a time"
  MAXC=$PER STAGE_AS=$n bash "$H/scripts/p2gen_runs.sh" "$dv" "$n" "$RUNS" "$n" > "$LOGD/${dv}_runs_$n.out" 2>&1 &
  if [ "${3:-}" = with-base ]; then
    sleep 120
    say "$dv: the untrained model on the same server: $RUNS runs of $TASK, $PER at a time"
    MAXC=$PER STAGE_AS=base bash "$H/scripts/p2gen_runs.sh" "$dv" base "$RUNS" "$n" > "$LOGD/${dv}_runs_base.out" 2>&1 &
  fi
  wait
  stop_server "$dv" "$n"
}
score () {   # each set's own score file (results/distill_<set>_eval.csv), the per-run file next to it
  local dv
  for dv in p2gen_swapds p2gen_swaposs; do
    mkdir -p "$H/results/logs/p2gen_runs/$dv"
    if DISTILL_V=$dv DISTILL_ENVS=$TASK upy ../scripts/distill_eval.py score > "$H/results/logs/p2gen_runs/$dv/score.txt" 2>&1; then
      say "score: $dv: $(grep -E "^[a-z0-9]+ +$TASK" "$H/results/logs/p2gen_runs/$dv/score.txt" | tr -s ' ' | paste -sd';' -)"
    else
      say "score: $dv FAILED (results/logs/p2gen_runs/$dv/score.txt)"
    fi
  done
}

say "SWAP START: $TASK x $RUNS runs: p2ds c96 and the untrained model (set p2gen_swapds), p2gen_gptoss c90 (set p2gen_swaposs)"
prep_ds || { say "SWAP STOPPED before any server: prep of p2gen_swapds failed"; exit 1; }
prep_oss || { say "SWAP STOPPED before any server: prep of p2gen_swaposs failed"; exit 1; }
one p2gen_swapds c96 with-base &
sleep 30
one p2gen_swaposs c90 &
wait
score
for st in distill_p2gen_swapds_c96 distill_p2gen_swapds_base distill_p2gen_swaposs_c90; do
  [ -d "$H/results/raw/$st" ] && upload_stage "$st" "distill/p2gen_swap/eval/raw/$st"
done
say "SWAP ALL DONE (results/distill_p2gen_swapds_eval.csv, results/distill_p2gen_swaposs_eval.csv); the launch box is idle"
