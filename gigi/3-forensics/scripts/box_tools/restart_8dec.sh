#!/usr/bin/env bash
# restart_8dec.sh (8 Dec 2026, ON THE LAUNCH BOX): the revert131k part-2 re-run launched at 07:46 never ran: every
# server found a stop file left on the volume by the 7 Dec spend-limit stop ("a stop file is already there, not
# starting"). Stop the waiting script, remove those five stale stop files, relaunch part 2, then launch base6.
cd /workspace/forensics/gigi/3-forensics || exit 1
export PATH=/root/.local/bin:$PATH MODAL_PROFILE=spar
. scripts/phase2_lib.sh
VOL=${MODAL_VOLUME_PREFIX}p2gen
pkill -f "scripts/p2multi_revert131k.sh"; sleep 3
echo "still running after pkill: $(pgrep -fc scripts/p2multi_revert131k.sh)"
for f in p2gen_mtmix3/c20w p2gen_mtmix3/c40w p2gen_mtmix3/c60w p2gen_mtmix3/c80w p2gen_mtmix2/c80w; do
  (cd agent-interp-envs && env -u VIRTUAL_ENV uv run modal volume rm "$VOL" "serve/$f.stop" > /dev/null 2>&1) && echo "removed serve/$f.stop" || echo "no serve/$f.stop"
done
rm -f /workspace/logs/p2multi_revert131k.STOP
echo "$(date -u +%FT%TZ) RESTART: part 2 relaunched after removing the 7 Dec stop files that blocked every server" >> /workspace/logs/p2multi_revert131k.txt
bash /workspace/logs/part2_launch.sh
sleep 40
P2GEN_YES=base6 setsid nohup bash scripts/p2multi_base6.sh > /workspace/logs/p2multi_base6.out 2>&1 < /dev/null &
echo "base6 launched $!"
