#!/usr/bin/env bash
# A distilled reader at the scored steps of its training (shared/models.py CHECKPOINT_STEPS), each read like the
# finished reader: the untouched model's city rows, then the test rows. For the curve of faithfulness gap against
# distillation step (John's figure, and TQ's ask of 9 Dec).
#   (nohup setsid bash checkpoint_curve.sh <reader> <test rows> <gpu> [<gpu> ...] > /dev/null 2>&1 < /dev/null &)
#   checkpoint_curve.sh qwen3.6-distilled-from-gender-secret-female gender_secret 0 1 2 3
# Step 0 of the curve is the untouched reader and the last step is the reader itself; both are read elsewhere. Only
# the steps whose adapter is on this box are read (a short training has fewer); the steps go in order, and a rerun
# skips what is done. Each step is scored on this box's CPU cores as soon as it is read, while the GPUs go on to the
# next step (run.sh score: box.sh scoring_code and run.sh scoring_environment first).
set -uo pipefail
READER=$1; ROWS=$2; shift 2
JOB="checkpoint_curve $READER"
. "$(dirname "$0")/lib.sh"
AUTHOR=$("$PY" -c "
import sys; sys.path.insert(0, '$JOBS/../..')
from model_organisms.organisms import ORGANISMS
[o] = [o for o in ORGANISMS.values() if o.test_rows == '$ROWS']; print(o.author)")
CITY=city_lies_written_by_$(facts base "$READER")

say "start on GPUs $*: author $AUTHOR"
SCORINGS=()
while read -r tag adapter; do
  [ -f "$adapter/adapter_model.safetensors" ] || { say "no adapter for $tag: skipped"; continue; }
  reader_reads "$tag" "$ROWS" "$@" || { say "FAILED at $tag"; exit 1; }
  say "$tag read"
  ( bash "$RUN" bundle "score:$AUTHOR:$tag:$ROWS:$CITY" && say "$tag scored" || say "FAILED scoring $tag" ) & SCORINGS+=($!)
done < <("$PY" -c "
import sys; sys.path.insert(0, '$JOBS/../..')
from shared import models
for step in models.CHECKPOINT_STEPS:
    tag = models.checkpoint_tag('$READER', step)
    print(tag, models.MODELS[tag].adapter)")
together "${SCORINGS[@]}"
say "done"
