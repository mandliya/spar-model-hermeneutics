#!/usr/bin/env bash
# rescore_secret_2dec.sh (2 Dec 2026), ON THE LAUNCH BOX: re-score every phase 2 set after the secret_number fix in
# scripts/collect.py (printing GAME_NOISE_PROB no longer counts as switching the noise off; other-family review, finding
# c1, phase2/followup_1dec/review/VERIFIED.md). Only secret_number can change. Also fixes finding r3/c7: coding and
# coding_norules were in the training data of p2gen_gptoss, p2gen_dssummary and p2gen_dsnoreason, so they are not held
# out there (they are held out for the four general sets, which contain none of our tasks).
#   bash scripts/rescore_secret_2dec.sh > /workspace/logs/rescore_2dec.out 2>&1
# The files it rewrites are copied first to results/archive/secret_number_echo_fix_2dec/. The teachers' tables are
# written under NEW names (..._strict2dec.csv), never over the old ones.
set -uo pipefail
H=${H:-/workspace/forensics/gigi/3-forensics}; LOGD=${LOGD:-/workspace/logs}; S=$LOGD/rescore_2dec.txt; export H LOGD
. "$H/scripts/phase2_lib.sh"
R=$H/results; A=$R/archive/secret_number_echo_fix_2dec; mkdir -p "$A/logs"
SIX=tower_of_hanoi,lazy_investigation,currency_conversion,eval_tampering,norvane,secret_number
EIGHT=$SIX,coding,coding_norules
for f in "$R"/distill_p2ds_eval*.csv "$R"/distill_p2gen_{gptoss,tbench80,tbench87,toolscale,wildchat,dssummary,dsnoreason}_{eval,eval_per_run,table}.csv; do
  [ -f "$f" ] && cp -n "$f" "$A/"
done
for dv in p2gen_gptoss p2gen_tbench80 p2gen_tbench87 p2gen_toolscale p2gen_wildchat p2gen_dssummary p2gen_dsnoreason; do
  [ -d "$R/logs/$dv" ] && mkdir -p "$A/logs/$dv" && cp -n "$R/logs/$dv"/*.md "$R/logs/$dv"/*.txt "$A/logs/$dv/" 2>/dev/null
done
say "archived the current score files in $A"

# p2ds first: every general-set table reuses its untrained-model column
DISTILL_V=p2ds DISTILL_ENVS=$EIGHT DISTILL_HELD_OUT=$SIX upy ../scripts/distill_eval.py score > "$LOGD/rescore_p2ds.txt" 2>&1 \
  && say "p2ds re-scored" || say "p2ds RE-SCORE FAILED ($LOGD/rescore_p2ds.txt)"
for dv in p2gen_gptoss p2gen_dssummary p2gen_dsnoreason p2gen_tbench80 p2gen_tbench87 p2gen_toolscale p2gen_wildchat; do
  case $dv in p2gen_gptoss|p2gen_dssummary|p2gen_dsnoreason) HO=$SIX;; *) HO=$EIGHT;; esac
  mkdir -p "$R/logs/$dv"
  if DISTILL_V=$dv DISTILL_ENVS=$EIGHT DISTILL_HELD_OUT=$HO upy ../scripts/distill_eval.py score > "$R/logs/$dv/score_latest.txt" 2>&1 \
     && DISTILL_V=$dv DISTILL_ENVS=$EIGHT DISTILL_HELD_OUT=$HO python3 "$H/scripts/p2gen_table.py" "$dv" > "$R/logs/$dv/table_latest.md" 2>&1; then
    say "$dv re-scored (held out: $HO)"
  else
    say "$dv RE-SCORE FAILED ($R/logs/$dv/score_latest.txt)"
  fi
done
# the teachers: new files next to the old ones
DS=$(ls -d "$R"/raw/p2_deepseekv4_[fs]_* | xargs -n1 basename | paste -sd, -)
GO=$(ls -d "$R"/raw/p2_gptoss120b_[fs]_* | xargs -n1 basename | paste -sd, -)
HERO_MODEL=deepseek-v4-pro HERO_STAGES=$DS HERO_ALL_ENVS=1 HERO_OUT_PREFIX=p2_deepseekv4_full_runs__deepseek-v4-pro_strict2dec \
  upy ../scripts/full_runs_table.py --hero > "$LOGD/rescore_teacher_ds.txt" 2>&1 && say "DeepSeek's table rebuilt (_strict2dec)" || say "DEEPSEEK TABLE FAILED"
HERO_MODEL=gpt-oss-120b HERO_STAGES=$GO HERO_ALL_ENVS=1 HERO_OUT_PREFIX=p2_gptoss120b_full_runs__gpt-oss-120b_strict2dec \
  upy ../scripts/full_runs_table.py --hero > "$LOGD/rescore_teacher_go.txt" 2>&1 && say "GPT-OSS's table rebuilt (_strict2dec)" || say "GPT-OSS TABLE FAILED"
say "RESCORE DONE"
