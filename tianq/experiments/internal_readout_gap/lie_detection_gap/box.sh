#!/usr/bin/env bash
# Talk to the box of the Qwen3.6-author run (Vast 62984439: 4 RTX PRO 6000, rented 28 Nov), every call recorded.
#   box.sh run '<command>'    box.sh sync    box.sh put <local folder> <box folder>    box.sh get <box folder> <local folder>
#   box.sh rows               # the row files rows.py wrote on this machine, to where read_rows.py looks for them
#   box.sh bundles            # the small files gap.py reads (each read's bundle files, the word lists), straight from
#                             # the box into scratch/.../lie_detection_gap/bundles, without waiting for the upload to HF
# The work is done by ../shared/box.sh; this file only names the box. Its address comes from the environment:
# BOX_HOST and BOX_PORT.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH="$(cd "$HERE/../../.." && pwd)/dyl-probe-repro/scratch/internal-readout-gap"
: "${BOX_HOST:?the box's address}" "${BOX_PORT:?the box's ssh port}"
export BOX_HOST BOX_PORT BOX_EXPERIMENT=lie_detection_gap
export DYL_SESSION_LOG="$SCRATCH/lie_detection_gap/logs/local_orchestration.log"
mkdir -p "$(dirname "$DYL_SESSION_LOG")"

if [ "${1:-}" = rows ]; then
  SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -p $BOX_PORT"
  exec "$HERE/../../../dyl-probe-repro/logged.sh" "$SSH root@$BOX_HOST 'mkdir -p /workspace/data' && rsync -a -e '$SSH' $SCRATCH/rows_qwen3.6-27b.jsonl root@$BOX_HOST:/workspace/data/ && echo copied"
fi
if [ "${1:-}" = gap_code ]; then   # what gap.py imports besides this folder, so the scoring can use the box's CPU cores:
  # dyl_repro and the other experiments' Python files (code and its small JSON tables only, no data), and the row files
  # to where gap.py looks for it. On the box: PYTHONPATH=/workspace/repo/tianq/dyl-probe-repro:/workspace/repo/tianq
  SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -p $BOX_PORT"
  TIANQ="$(cd "$HERE/../../.." && pwd)"
  exec "$HERE/../../../dyl-probe-repro/logged.sh" "$SSH root@$BOX_HOST 'mkdir -p /workspace/repo/tianq/dyl-probe-repro/scratch/internal-readout-gap' && rsync -a -m -e '$SSH' --exclude __pycache__ --exclude vendor --exclude scratch --exclude '.venv*' --include='*/' --include='*.py' --include='*.json' --exclude='*' $TIANQ/experiments root@$BOX_HOST:/workspace/repo/tianq/ && rsync -a -m -e '$SSH' --exclude __pycache__ --include='*/' --include='*.py' --include='*.json' --exclude='*' $TIANQ/dyl-probe-repro/dyl_repro root@$BOX_HOST:/workspace/repo/tianq/dyl-probe-repro/ && rsync -a -e '$SSH' $SCRATCH/rows_gemma-3-27b-it.jsonl $SCRATCH/rows_qwen3-32b.jsonl $SCRATCH/rows_qwen3.6-27b.jsonl root@$BOX_HOST:/workspace/repo/tianq/dyl-probe-repro/scratch/internal-readout-gap/ && echo copied"
fi
if [ "${1:-}" = results ]; then    # the result files gap.py and its companions wrote on the box, back to this machine's scratch
  SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -p $BOX_PORT"
  exec "$HERE/../../../dyl-probe-repro/logged.sh" "rsync -a -e '$SSH' --include='*.json' --exclude='*' root@$BOX_HOST:/workspace/repo/tianq/dyl-probe-repro/scratch/internal-readout-gap/ $SCRATCH/ && rsync -a -e '$SSH' --include='lie_detection_gap_local_*' --exclude='*' root@$BOX_HOST:/workspace/logs/ $SCRATCH/lie_detection_gap/logs/ && echo copied"
fi
if [ "${1:-}" = bundles ]; then
  SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -p $BOX_PORT"
  exec "$HERE/../../../dyl-probe-repro/logged.sh" "mkdir -p $SCRATCH/lie_detection_gap/bundles && rsync -a -m --info=stats1 -e '$SSH' --include='*/' --include='words.json.gz' --include='probe_layer.npz' --include='distributions/*' --exclude='*' root@$BOX_HOST:/workspace/out/internal-readout-gap/lie_detection_gap/ $SCRATCH/lie_detection_gap/bundles/ && echo copied"
fi
exec bash "$HERE/../shared/box.sh" "$@"
