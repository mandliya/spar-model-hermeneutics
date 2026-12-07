#!/usr/bin/env bash
# Start a job script once given status lines have appeared, so a job can be queued behind work started by hand.
#   (nohup setsid bash start_when.sh "<text of a status line>" ["<another>" ...] -- <job script> <its arguments...> > /dev/null 2>&1 < /dev/null &)
#   start_when.sh "end sample_for_X_shard_0 exit=0" "end sample_for_X_shard_1 exit=0" -- distilled_reader.sh X gender_secret 2 0 1
# Waits until every text is in /workspace/logs/model_organisms_status.txt, then runs the job script of this folder.
# (../../shared/after.sh does the same for run.sh phases; this is the same wait for a whole job.)
set -uo pipefail
S=/workspace/logs/model_organisms_status.txt
while [ "$1" != -- ]; do
  until grep -qF "$1" "$S"; do sleep 30; done
  shift
done
shift
JOB=$1; shift
exec bash "$(dirname "$0")/$JOB" "$@" >> "/workspace/logs/model_organisms_job_${JOB%.sh}.log" 2>&1
