#!/usr/bin/env bash
# Start phases of an experiment's run.sh once other steps have ended, so a GPU goes straight from one job to the next.
#   after.sh <experiment folder> "<text of a status line>" ["<another>" ...] -- <run.sh phases...>
#   (nohup setsid bash ../shared/after.sh lie_detection_gap "end read_a exit" "2x end nla_b exit" -- chain:0:... > /dev/null 2>&1 < /dev/null &)
# Waits until every text has appeared in /workspace/logs/<experiment>_status.txt, then runs the phases. A text that
# starts with "<n>x " must have appeared n times (a test run and the full run can write the same step name).
# The environment is passed on.
set -uo pipefail
E=$1; shift
S=/workspace/logs/${E}_status.txt
while [ "$1" != -- ]; do
  n=1; text=$1
  if [[ $text =~ ^([0-9]+)x\ (.*)$ ]]; then n=${BASH_REMATCH[1]}; text=${BASH_REMATCH[2]}; fi
  until [ "$(grep -cF "$text" "$S")" -ge "$n" ]; do sleep 10; done
  shift
done
shift
exec bash "$(dirname "$0")/../$E/run.sh" "$@"
