#!/bin/bash
# fetch only the training logs (train_*.log) of every p2gen set from the Modal volume, read-only; writes /workspace/logs/curves/
cd /workspace/forensics/gigi/3-forensics/agent-interp-envs || exit 1
export PATH=$HOME/.local/bin:$PATH MODAL_PROFILE=spar
O=/workspace/logs/curves; mkdir -p $O
for dv in p2gen_dsnoreason p2gen_dssummary p2gen_gptoss p2gen_tbench80 p2gen_tbench87 p2gen_toolscale p2gen_wildchat; do
  mkdir -p $O/$dv
  for f in $(env -u VIRTUAL_ENV uv run modal volume ls gigi-forensics-p2gen logs/$dv 2>/dev/null | grep -o 'train_[0-9a-z]*\.log' | grep -v smoke | sort -u); do
    for try in 1 2 3; do
      env -u VIRTUAL_ENV timeout 600 uv run modal volume get gigi-forensics-p2gen logs/$dv/$f - > $O/$dv/$f.part 2>>$O/errors.txt && mv $O/$dv/$f.part $O/$dv/$f && break
      sleep 20
    done
    echo "$(date -u +%H:%M:%S) $dv/$f $(wc -c < $O/$dv/$f 2>/dev/null || echo FAILED)" >> $O/progress.txt
  done
done
echo "$(date -u +%H:%M:%S) ALL DONE" >> $O/progress.txt
