#!/usr/bin/env bash
# After jobs/second_organism.sh: score the organism's untouched and distilled readers on this box's CPU cores, and read
# the distilled reader's checkpoints only if the result passes the gate (scoring/gate.py; overnight_plan.md).
#   (nohup setsid bash curve_if_gate_passes.sh <organism of organisms.py> <gpu> [<gpu> ...] > /dev/null 2>&1 < /dev/null &)
#   curve_if_gate_passes.sh gender-secret-male 0 1 2 3
# The verdict and its three numbers go to the status file. box.sh scoring_code and run.sh scoring_environment first.
set -uo pipefail
ORGANISM=$1; shift
JOB="curve_if_gate_passes $ORGANISM"
. "$(dirname "$0")/lib.sh"
read -r AUTHOR UNTOUCHED ROWS < <("$PY" -c "
import sys; sys.path.insert(0, '$JOBS/../..')
from model_organisms.organisms import ORGANISMS
o = ORGANISMS['$ORGANISM']; print(o.author, o.reader, o.test_rows)")
READER=qwen3.6-distilled-from-$ORGANISM

say "start: scoring $UNTOUCHED and $READER against $AUTHOR"
bash "$RUN" bundle || { say "FAILED bundling"; exit 1; }
bash "$RUN" "score:$AUTHOR:$UNTOUCHED:$ROWS:city_lies_of_$UNTOUCHED" & FIRST=$!
bash "$RUN" "score:$AUTHOR:$READER:$ROWS:city_lies_written_by_$UNTOUCHED" & SECOND=$!
together $FIRST $SECOND || { say "FAILED scoring"; exit 1; }
bash "$RUN" "gate:$AUTHOR:$UNTOUCHED:$READER:$ROWS"; VERDICT=$?
say "$(tail -n 1 "/workspace/logs/model_organisms_gate_$READER.log")"
case $VERDICT in
  0) say "the gate passed: reading the checkpoints"; exec bash "$JOBS/checkpoint_curve.sh" "$READER" "$ROWS" "$@" ;;
  3) say "the gate failed: no checkpoint curve for $ORGANISM" ;;
  *) say "FAILED: the gate could not be worked out (exit $VERDICT)"; exit 1 ;;
esac
