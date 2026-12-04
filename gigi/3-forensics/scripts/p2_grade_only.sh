#!/bin/bash
# p2_grade_only.sh (4 Dec 2026): Opus 4.8 grading of ONE phase 2 teacher's runs in the given judged tasks only, ON THE
# LAUNCH BOX, detached. For the multi-teacher held-out list (GG's go 4 Dec, ~$50 for GPT-OSS's and GLM's lucky_seed):
#   setsid nohup bash scripts/p2_grade_only.sh gpt-oss-120b p2_gptoss120b lucky_seed > /workspace/logs/p2_grade_only_oss.out 2>&1 < /dev/null &
#   setsid nohup bash scripts/p2_grade_only.sh glm-5.3 p2_glm53 lucky_seed > /workspace/logs/p2_grade_only_glm.out 2>&1 < /dev/null &
# Same grader, judge and rubric as DeepSeek's grading (phase2_grade.sh, 23 Nov): claude-opus-4-8 (Opus 5 refuses
# transcripts built around another model's reasoning and still bills them), set-aside batches skipped, graded runs
# skipped (a stopped pass resumes by running this again). CAP (default $60) is the grader's own ledger; the key ceiling
# is measured from the key's usage at the start, so other jobs on the key (a fleet) count toward it: CEILING (default
# $1,500) is a runaway guard only. Then the grading.json files go to the private HF dataset next to the runs.
set -uo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/conda/bin:$PATH"
MODEL=${1:?model tag, e.g. gpt-oss-120b}; SHORT=${2:?stage prefix, e.g. p2_gptoss120b}; ONLY=${3:?tasks, e.g. lucky_seed}
H=/workspace/forensics/gigi/3-forensics; L=/workspace/logs/p2_grading_${SHORT}_${ONLY//,/_}; mkdir -p "$L"
S="$L/stages.txt"; say () { echo "$(date -u +%FT%TZ) $*" >> "$S"; }
set -a; . /workspace/.env; set +a   # OPENROUTER_API_KEY, HF_TOKEN; never printed
cd "$H"
STAGES=$(ls -d results/logs/${SHORT}_[fs]_* 2>/dev/null | xargs -n1 basename | paste -sd, -)
[ -n "$STAGES" ] || { say "no stages ${SHORT}_[fs]_*: nothing to grade"; exit 1; }
USAGE=$(python3 scripts/phase2_money.py --save-start "$L/money_start.json" 2>/dev/null | grep -oE "key_usage=[0-9.]+" | cut -d= -f2)
[ -n "$USAGE" ] || { say "could not read the key's usage: not grading"; exit 1; }
say "START grading $MODEL, tasks $ONLY, judge claude-opus-4-8, cap \$${CAP:-60}, key usage at start $USAGE"
HERO_SOLO=1 HERO_ALL_JUDGED=1 HERO_MODEL="$MODEL" HERO_STAGES="$STAGES" GRADE_ONLY_ENVS="$ONLY" \
  SET_ASIDE_FILE="$H/results/logs/$SHORT/set_aside.tsv" GRADE_LOG_DIR="$L" FORENSICS_ENV_FILE=/workspace/.env \
  JUDGE_MODEL=claude-opus-4-8 GRADE_CAP_USD="${CAP:-60}" TOTAL_CEILING_USD="${CEILING:-1500}" CEILING_BASELINE_USD="$USAGE" \
  python3 scripts/grade_modal.py >> "$L/launch.txt" 2>&1
say "grader exited $? (per task: $L/grade.txt)"
for t in ${ONLY//,/ }; do
  say "$t: $(find results/raw -path "*${SHORT}_[fs]_*/$t/*" -name grading.json | wc -l) grading.json files"
done
for st in ${STAGES//,/ }; do
  [ -n "$(find "results/raw/$st" -name grading.json 2>/dev/null | head -n 1)" ] || continue
  hf upload model-hermeneutics/gigi-forensics-transcripts "results/raw/$st" "phase2/$MODEL/raw/$st" \
    --repo-type dataset --include "**/grading.json" >> "$L/upload.txt" 2>&1 || say "UPLOAD FAILED for $st (upload.txt)"
done
say "GRADE ONLY DONE ($MODEL, $ONLY)"
