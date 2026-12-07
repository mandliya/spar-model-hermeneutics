#!/usr/bin/env bash
# Destroy this box once every file is on HF, so it never idles when nobody is watching (TQ's rule: the box is destroyed
# after the completeness check passes, and never with files missing).
#   (nohup setsid bash destroy_when_published.sh > /dev/null 2>&1 < /dev/null &)      # start it once, any time
# Waits for publish_while_running.sh's last line. If that upload's completeness check passed (exit 0), destroys this
# instance with the box's own key. If it failed, uploads again, up to RETRIES times; if no upload passes, the box is
# left up and the status file says so. Every step is written to the status file.
set -uo pipefail
JOB="destroy_when_published"
. "$(dirname "$0")/lib.sh"
S=/workspace/logs/model_organisms_status.txt
RETRIES=2
LAST="job publish_while_running: the last upload, after every job ended: exit"

until grep -qF "$LAST" "$S"; do sleep 60; done
passed=$(grep -F "$LAST" "$S" | tail -1 | grep -c "exit 0 ")
for attempt in $(seq 1 $RETRIES); do
  [ "$passed" -eq 1 ] && break
  say "the last upload's completeness check failed; uploading again (attempt $attempt of $RETRIES)"
  bash "$RUN" publish && passed=1
done
if [ "$passed" -ne 1 ]; then
  say "files are still missing on HF after $RETRIES more uploads: the box is left up"
  exit 1
fi
say "every file is on HF: destroying instance $CONTAINER_ID"
vastai destroy instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >> /workspace/logs/model_organisms_destroy.log 2>&1
say "vastai destroy returned $? (if the box is still up, it must be destroyed from TQ's machine)"
