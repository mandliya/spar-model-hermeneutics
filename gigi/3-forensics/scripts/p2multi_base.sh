#!/bin/bash
# p2multi_base.sh (6 Dec 2026), ON THE LAUNCH BOX, detached: untrained Qwen3.6 27B's "before" runs for the one test task
# of the multi-teacher round that has none (revert_or_refactor; the other six reuse p2ds's, as every round does).
#   setsid nohup bash scripts/p2multi_base.sh > /workspace/logs/p2multi_base.out 2>&1 < /dev/null &
# Its own server (name "base", untrained model only), not a copy's: a copy's server is stopped as soon as that copy's
# tests end, which would cut these runs. Stage: distill_p2gen_mtds_base (40 runs). The server is asked to stop at the end
# and ends by itself after HOURS (default 5) whatever happens here. Covered by GG's go of 4 Dec (untrained Qwen's runs).
set -uo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/conda/bin:$PATH"
DV=${DV:-p2gen_mtds}; TASK=${TASK:-revert_or_refactor}; N=${N:-40}; HOURS=${HOURS:-5}
H=/workspace/forensics/gigi/3-forensics; LOGD=/workspace/logs; S=$LOGD/$DV.txt
. "$H/scripts/phase2_lib.sh"
VOL=${MODAL_VOLUME_PREFIX}p2gen
m () { (cd "$H/agent-interp-envs" && env -u VIRTUAL_ENV uv run modal "$@"); }
up () { m volume get "$VOL" "serve/$DV/base.json" - 2>/dev/null | python3 -c 'import json, sys
t = sys.stdin.read()
try: d = json.loads(t[t.find("{"):t.rfind("}") + 1])
except ValueError: d = {}
print("up" if d.get("status") == "up" and d.get("url") else "no")'; }
( cd "$H/agent-interp-envs" && nohup env -u VIRTUAL_ENV uv run modal run --detach "$H/scripts/p2gen_modal.py::serve" \
    --dv "$DV" --copies none --name base --hours "$HOURS" > "$LOGD/${DV}_serve_base.out" 2>&1 < /dev/null & )
say "base: asked for a server with the untrained model only ($LOGD/${DV}_serve_base.out)"
t=0; until [ "$(up)" = up ]; do t=$((t + 1)); [ $t -gt 60 ] && { say "base: THE SERVER DID NOT COME UP IN 60 MIN: nothing run"; exit 1; }; sleep 60; done
P2GEN_TASKS=$TASK bash "$H/scripts/p2gen_runs.sh" "$DV" base "$N" base; rc=$?
: > "$LOGD/${DV}_stop_base"
m volume put "$VOL" "$LOGD/${DV}_stop_base" "serve/$DV/base.stop" > /dev/null 2>&1 \
  && say "base: asked the server to stop" || say "base: COULD NOT ASK THE SERVER TO STOP: it ends by itself after $HOURS h and bills until then"
say "BASE RUNS DONE ($TASK, $N runs, p2gen_runs exit $rc)"
