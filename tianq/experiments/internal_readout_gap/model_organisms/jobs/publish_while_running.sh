#!/usr/bin/env bash
# Send what the jobs have written to HF while they run, so a box that dies loses at most an hour, then once more when
# every job has ended (the completeness check that has to pass before the box is destroyed).
#   (nohup setsid bash publish_while_running.sh > /dev/null 2>&1 < /dev/null &)      # start it after the jobs
# Every MINUTES it runs run.sh publish (NLA check, bundles, upload; files already on HF are skipped). While jobs are
# still writing, the upload's completeness check can fail on a file that grew meanwhile: that is expected and the loop
# goes on. It ends after the first publish that starts with no job script running; that one's result is the answer.
set -uo pipefail
JOB="publish_while_running"
. "$(dirname "$0")/lib.sh"
MINUTES=60
# still running: a job, a job or phase queued behind other work, or a run.sh phase started by hand (not this publisher's own)
running() { pgrep -f "jobs/(distilled_reader|second_organism|other_family_reader|start_when)[.]sh|shared/after[.]sh|run[.]sh (sample|train|own_lies|read_shard|one_read|word_lists|nla_shard)" > /dev/null; }

while running; do
  sleep $((MINUTES * 60))
  running && { bash "$RUN" publish; say "an upload while the jobs run ended with exit $?"; }
done
bash "$RUN" publish; RC=$?
say "the last upload, after every job ended: exit $RC (0 means every file is on HF)"
exit $RC
