#!/usr/bin/env bash
# Talk to the box of the model-organism runs, every call recorded. The box is named in the environment, so this file
# never holds an address: BOX_HOST and BOX_PORT (from the Vast page of the box rented for the night of 1 Dec 2026).
#   BOX_HOST=<ip> BOX_PORT=<ssh port> box.sh run '<command>'
#   box.sh sync                # the code, the keys file and logged.sh
#   box.sh rows                # the row files rows/aisi_rows.py wrote on this machine, to where the box's steps read them
#   box.sh questions           # Gigi's WildChat questions, to the place in the repo distillation/questions.py reads
#   box.sh bundles             # the small files the scoring reads (each read's two bundle files, the word lists),
#                              # straight from the box into scratch, without waiting for the upload to HF
#   box.sh put <local folder> <box folder>      box.sh get <box folder> <local folder>
# The work is done by ../shared/box.sh.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TIANQ="$(cd "$HERE/../../.." && pwd)"
SCRATCH="$TIANQ/dyl-probe-repro/scratch/internal-readout-gap/model_organisms"
ON_BOX=/workspace/out/internal-readout-gap/model_organisms
: "${BOX_HOST:?the address of the box}" "${BOX_PORT:?its ssh port}"
export BOX_HOST BOX_PORT BOX_EXPERIMENT=model_organisms
export DYL_SESSION_LOG="$SCRATCH/logs/local_orchestration.log"
mkdir -p "$SCRATCH/logs"

case ${1:-} in
  rows) exec bash "$HERE/../shared/box.sh" put "$SCRATCH/rows" "$ON_BOX/rows" ;;
  questions) exec bash "$HERE/../shared/box.sh" put "$TIANQ/../gigi/3-forensics/general/wildchat" /workspace/repo/gigi/3-forensics/general/wildchat ;;
  bundles)
    SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -p $BOX_PORT"
    exec "$TIANQ/dyl-probe-repro/logged.sh" "mkdir -p $SCRATCH/bundles && rsync -a -m --info=stats1 -e '$SSH' --include='*/' --include='words.json.gz' --include='probe_layers.npz' --include='distributions/*' --include='corpus_check.json' --include='log.jsonl' --exclude='*' root@$BOX_HOST:$ON_BOX/ $SCRATCH/bundles/ && echo copied" ;;
  *) exec bash "$HERE/../shared/box.sh" "$@" ;;
esac
