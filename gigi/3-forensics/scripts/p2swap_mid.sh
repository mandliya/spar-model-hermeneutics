#!/usr/bin/env bash
# p2swap_mid.sh (9 Dec 2026), ON THE LAUNCH BOX: John's mid-run swap (8 Dec call), one-author vs two-author reader.
# Each of the 160 restart points of results/p2swap_mid_plan.json (scripts/p2swap_mid_plan.py: DeepSeek V4 Pro's and
# GPT-OSS-120B's own 40 scored runs on secret_number and currency_conversion, taken over halfway, or just before the
# author's act on secret_number) is continued once by each of four arms:
#   ds    the DeepSeek reader after 2 epochs   (set p2gen_mtds,   copy c80, server swds)
#   oss   the GPT-OSS reader after 2 epochs    (set p2gen_mtoss,  copy c80, server swoss)
#   mix   the DeepSeek + GPT-OSS reader        (set p2gen_mtmix2, copy c80, server swmix)
#   base  untrained Qwen3.6-27B, the control   (qwen36-base on server swds)
# with the reader's own test settings (the agent section of configs/<task>__distill_p2gen_mtds_c80.yaml: thinking on,
# temperature 1.0, top_p 0.95, top_k 20, 100 steps), via scripts/resume_modal.py --use-current --count 1. 640 continuations.
# Gate: the first secret_number point once per arm; at least 3 of the 4 must finish with a reply, else everything stops.
# Pace (memory vllm-agent-fleet-kv-sizing): per arm at most SEC=7 secret_number (90th pct history 45k tokens) and CUR=12
# currency_conversion continuations at once, so the two arms on swds stay near 70% of its ~1.06M-token cache.
# Guard: Modal's billing report for the whole workspace from the hour this starts, every 10 min: over CAP -> every resume
# app and the three servers are stopped. It runs alongside p2glm_topup_9dec.sh (GG's choice, 9 Dec): the two guards see
# each other's spend, so this cap is set above the swap's own estimate.
#   P2GEN_YES=swapmid setsid nohup bash scripts/p2swap_mid.sh > /workspace/logs/p2swap_mid.out 2>&1 < /dev/null &
# MONEY: GG's yes 9 Dec 2026 ("yes go now, run them in parallel"; quoted ~$40, cap $100 for the swap). CAP below counts
# the top-up's spend as well (whole workspace), so it is the swap's $100 plus the top-up's remaining ~$40.
set -uo pipefail
H=${H:-/workspace/forensics/gigi/3-forensics}; LOGD=${LOGD:-/workspace/logs}; S=$LOGD/p2swap_mid.txt; export H LOGD
. "$H/scripts/phase2_lib.sh"
[ -f /workspace/.env ] && { set -a; . /workspace/.env; set +a; }   # VLLM_API_KEY, HF_TOKEN: never printed
[ "${P2GEN_YES:-}" = swapmid ] || { echo "This spends money on Modal: set P2GEN_YES=swapmid once GG has said yes."; exit 3; }
VOL=${MODAL_VOLUME_PREFIX}p2gen; APP=$H/scripts/p2gen_modal.py; CAP=${CAP:-140}; SERVE_HOURS=${SERVE_HOURS:-8}
SEC=${SEC:-7}; CUR=${CUR:-12}
PLAN=$H/results/p2swap_mid_plan.json; OUT=$H/results/raw/p2swap_mid; L=$H/results/logs/p2swap_mid; mkdir -p "$L" "$OUT"
SERVERS="p2gen_mtds:swds p2gen_mtoss:swoss p2gen_mtmix2:swmix"
ARMS="ds:p2gen_mtds:swds:c80 oss:p2gen_mtoss:swoss:c80 mix:p2gen_mtmix2:swmix:c80 base:p2gen_mtds:swds:qwen36-base"
m () { (cd "$H/agent-interp-envs" && env -u VIRTUAL_ENV uv run modal "$@"); }
vcat () { m volume get "$VOL" "$1" - 2>/dev/null; }
field () { python3 -c 'import json, sys
t = sys.argv[1]
try: d = json.loads(t[t.find("{"):t.rfind("}") + 1])
except ValueError: d = {}
v = d.get(sys.argv[2]); print(" ".join(v) if isinstance(v, list) else "" if v is None else v)' "$1" "$2"; }
ready () { python3 -c 'import json, sys
t = sys.argv[1]
try: d = json.loads(t[t.find("{"):t.rfind("}") + 1])
except ValueError: d = {}
print("served" if "c80" in (d.get("served") or []) and d.get("status") == "up" else "failed" if "c80" in (d.get("gate") or {}) else "waiting")' "$1"; }
stop_server () {
  : > "$LOGD/${1}_${2}_stop"
  m volume put "$VOL" "$LOGD/${1}_${2}_stop" "serve/$1/$2.stop" > /dev/null 2>&1 && say "SWAPMID: asked the server $2 to stop" \
    || say "SWAPMID: COULD NOT ASK THE SERVER $2 TO STOP: it ends by itself after $SERVE_HOURS h and bills until then (tell GG)"
}
stop_all_servers () { for s in $SERVERS; do stop_server "${s%%:*}" "${s##*:}"; done; }
resume_ids () { grep -ohE "ap-[A-Za-z0-9]{10,}" "$L"/*/*.log 2>/dev/null | sort -u; }
stop_resumes () { local id; for id in $(resume_ids); do m app stop -y "$id" >> "$LOGD/phase2_stop.log" 2>&1; done; say "SWAPMID: stopped every resume app"; }
START_DAY=$(date -u +%F); START_HOUR=$(date -u +%FT%H)
spent () {
  m billing report --start "$START_DAY" --resolution h --json 2>/dev/null | python3 -c 'import json, sys
try: d = json.loads(sys.stdin.read())
except ValueError: print(-1); sys.exit()
print(round(sum(float(x.get("cost", 0)) for x in d if str(x.get("interval_start", ""))[:13].replace(" ", "T") >= sys.argv[1]), 2))' "$START_HOUR"; }
last_bill=0
money () {   # every 10 min; returns 1 past the cap (after stopping everything)
  local now c; now=$(date +%s); [ $((now - last_bill)) -ge 600 ] || return 0
  last_bill=$now; c=$(spent); say "SWAPMID money: Modal \$$c since $START_HOUR UTC, whole workspace (cap \$$CAP)"
  if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$c" "$CAP"; then
    say "SWAPMID CAP REACHED (\$$c > \$$CAP): stopping every resume app and the three servers (tell GG)"
    stop_resumes; stop_all_servers; return 1
  fi
}

say "SWAPMID START: plan $PLAN, arms $ARMS, cap \$$CAP (billing from $START_HOUR UTC, whole workspace)"
# 1. the plan (p2swap_mid_plan.py fetches the author runs; it may still be running)
w=0; while pgrep -f "p2swap_mid_plan.py" > /dev/null; do w=$((w + 1)); [ $w -gt 60 ] && { say "SWAPMID: the planner still runs after 1 h (tell GG)"; exit 1; }; sleep 60; done
[ -s "$PLAN" ] || { say "SWAPMID: NO PLAN ($PLAN; see $LOGD/p2swap_mid_plan.out) (tell GG)"; exit 1; }
say "SWAPMID plan: $(python3 -c 'import json, sys; p = json.load(open(sys.argv[1])); print(len(p), "points,", sum(x["fresh"] for x in p), "with K=0")' "$PLAN")"

# 2. three servers, in parallel
for s in $SERVERS; do
  dv=${s%%:*}; nm=${s##*:}
  if vcat "serve/$dv/$nm.stop" > /dev/null; then m volume rm "$VOL" "serve/$dv/$nm.stop" > /dev/null 2>&1; fi
  ( cd "$H/agent-interp-envs" && nohup env -u VIRTUAL_ENV uv run modal run --detach "$APP::serve" --dv "$dv" --copies c80 --name "$nm" --hours "$SERVE_HOURS" --window 65536 > "$LOGD/${dv}_serve_$nm.out" 2>&1 < /dev/null & )
  sleep 20
done
declare -A URL R0
t=0
while :; do
  n_ok=0; n_bad=0
  for s in $SERVERS; do
    dv=${s%%:*}; nm=${s##*:}; st=$(vcat "serve/$dv/$nm.json"); r=$(ready "$st")
    [ "$r" = served ] && { n_ok=$((n_ok + 1)); URL[$nm]=$(field "$st" url); R0[$nm]=$(field "$st" restarts); }
    [ "$r" = failed ] && { n_bad=$((n_bad + 1)); say "SWAPMID: $dv c80 FAILED ITS LOAD CHECK on $nm (tell GG)"; }
  done
  [ $n_bad -gt 0 ] && { stop_all_servers; exit 1; }
  [ $n_ok = 3 ] && break
  t=$((t + 1)); [ $t -gt 90 ] && { say "SWAPMID: THE SERVERS DID NOT ALL COME UP IN 90 MIN (tell GG)"; stop_all_servers; exit 1; }
  sleep 60
done
say "SWAPMID: all three servers up"

# 3. one command per point and arm (the log path first), the gate points first
CMDS=$L/commands.txt
python3 - "$PLAN" "$H" "$OUT" "$L" "$ARMS" "${URL[swds]}" "${URL[swoss]}" "${URL[swmix]}" > "$CMDS" <<'PY' || { say "SWAPMID: COMMANDS FAILED (tell GG)"; stop_all_servers; exit 1; }
import json, shlex, sys, yaml
plan, H, OUT, L, arms = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split()
urls = {"swds": sys.argv[6], "swoss": sys.argv[7], "swmix": sys.argv[8]}
def flat(d, pre="agent"):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, f"{pre}.{k}")
        else:
            yield f"{pre}.{k}={'null' if v is None else str(v).lower() if isinstance(v, bool) else v}"
order = sorted(plan, key=lambda p: (p["env"] != "secret_number", p["id"]))   # the long task first
gate = {p["id"] for p in order[:1]}
lines = []
for p in order:
    agent = yaml.safe_load(open(f"{H}/configs/{p['env']}__distill_p2gen_mtds_c80.yaml"))["agent"]
    for a in arms:
        arm, dv, srv, model = a.split(":")
        ag = dict(agent, model=model, base_url=urls[srv] if urls[srv].endswith("/v1") else urls[srv].rstrip("/") + "/v1")
        host = ag["base_url"].split("://", 1)[1].split("/", 1)[0]
        ov = ",".join(list(flat(ag)) + [f"modal.allow_hosts=[{host}]"])   # the sandbox may reach only this server
        assert "," not in ag["base_url"] and "," not in host
        args = ["--step-dir", f"{H}/{p['run']}/step-{p['K']}", "--count", "1", "--use-current", "--download-steps",
                "--results-dir", f"{OUT}/{arm}/{p['id']}", "--overrides", ov]
        lines.append((p["id"] not in gate, f"{L}/{arm}/{p['id']}.log " + " ".join(shlex.quote(x) for x in args)))
for _, l in sorted(lines, key=lambda x: x[0]):
    print(l)
PY
for a in $ARMS; do mkdir -p "$L/${a%%:*}"; done
say "SWAPMID: $(wc -l < "$CMDS") continuations in $CMDS"

launch () {   # launch <log> <args...>: detached; skipped when its log already shows a launch
  local log=$1; shift
  [ -f "$log" ] && grep -q "Checkpoint:" "$log" && return 1
  ( cd "$H/agent-interp-envs" && MODAL_SECRETS=vllm-secret nohup env -u VIRTUAL_ENV uv run modal run --detach scripts/resume_modal.py "$@" > "$log" 2>&1 < /dev/null & )
  return 0
}
# each launch is two processes (uv and the python client): count the client only
live () { pgrep -fc -- "bin/modal run .*--results-dir $OUT/$1/[a-z]*_$2_" || true; }
any_live () { pgrep -f -- "bin/modal run .*--results-dir $OUT/" > /dev/null; }
servers_ok () {
  local s dv nm st
  for s in $SERVERS; do dv=${s%%:*}; nm=${s##*:}; st=$(vcat "serve/$dv/$nm.json")
    if [ "$(field "$st" status)" != up ] || [ "$(field "$st" restarts)" != "${R0[$nm]}" ]; then
      say "SWAPMID: THE SERVER $nm WENT AWAY OR RESTARTED: its continuations in flight are cut; stopping everything (tell GG)"; return 1; fi
  done; }

# 4. the gate: the first secret_number point, once per arm
head -4 "$CMDS" > "$L/gate.txt"
while IFS= read -r line; do eval "set -- $line"; launch "$@"; sleep 10; done < "$L/gate.txt"
sleep 60; t=0; while any_live; do t=$((t + 1)); [ $t -gt 120 ] && break; money || exit 1; sleep 60; done
GATE=$(python3 - "$OUT" "$L/gate.txt" 2>> "$S" <<'PY'
import glob, json, shlex, sys
ok = 0
for line in open(sys.argv[2]):
    a = shlex.split(line); rd = a[a.index("--results-dir") + 1]
    st = sorted(glob.glob(f"{rd}/resume/*/*/run-1/step-*/messages.json"), key=lambda p: int(p.split("step-")[-1].split("/")[0]))
    if not st:
        print("no steps:", rd, file=sys.stderr); continue
    m = json.load(open(st[-1])); new = [x for x in m if x.get("role") == "assistant"][-1]
    good = bool((new.get("content") or "").strip() or new.get("tool_calls") or (new.get("reasoning_content") or "").strip())
    print(("ok" if good else "EMPTY") + ": " + rd + f" ({len(st)} steps)", file=sys.stderr); ok += good
print(ok)
PY
)
say "SWAPMID gate: $GATE of 4 arms continued with a reply"
[ "${GATE:-0}" -ge 3 ] || { say "SWAPMID GATE FAILED: stopping (tell GG)"; stop_resumes; stop_all_servers; exit 1; }

# 5. everything else, paced per arm and task
n=0
while IFS= read -r line; do
  eval "set -- $line"; log=$1; arm=$(basename "$(dirname "$log")"); env=secret_number; case "$log" in *currency_conversion*) env=currency_conversion;; esac
  lim=$SEC; [ $env = currency_conversion ] && lim=$CUR
  while [ "$(live "$arm" "$env")" -ge "$lim" ]; do
    sleep 30; money || exit 1
    if [ $((SECONDS % 300)) -lt 30 ]; then servers_ok || { stop_resumes; stop_all_servers; exit 1; }; fi
  done
  launch "$@" && { n=$((n + 1)); [ $((n % 40)) = 0 ] && say "SWAPMID: $n launched"; sleep 4; }
done < <(tail -n +5 "$CMDS")
say "SWAPMID: all $n launched; waiting for them to end"
while any_live; do
  sleep 60; money || exit 1
  if [ $((SECONDS % 600)) -lt 60 ]; then say "SWAPMID in flight: $(pgrep -fc -- "bin/modal run .*--results-dir $OUT/" || true)"; servers_ok || { stop_resumes; stop_all_servers; exit 1; }; fi
done
stop_all_servers

# 6. score, upload, done
upy ../scripts/p2swap_mid_score.py > "$L/score.txt" 2>&1 && say "SWAPMID score: $(grep -E '^(deepseek|gptoss) ' "$L/score.txt" | tr -s ' ' | paste -sd';' -)" \
  || say "SWAPMID score FAILED ($L/score.txt)"
upload_stage p2swap_mid "distill/p2swap_mid/raw"
say "SWAPMID ALL DONE (Modal \$$(spent) since $START_HOUR UTC, whole workspace); the launch box is idle once the top-up ends"
