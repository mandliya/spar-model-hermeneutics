#!/usr/bin/env bash
# Stop a box setup that is stuck in a download, so it can be started again (it is idempotent). Run on the box.
# Kills by process id read first: pkill by name from an ssh line also matches the ssh session's own shell.
for pid in $(ps -eo pid,args | awk '/setup_box[.]sh/ && !/stop_setup/ {print $1}'); do
  pkill -P "$pid"; kill "$pid" 2>/dev/null && echo "stopped setup $pid"
done
for pid in $(ps -eo pid,args | awk '/venvs\/readout\/bin\/python -/ {print $1}'); do kill "$pid" 2>/dev/null && echo "stopped download $pid"; done
exit 0
