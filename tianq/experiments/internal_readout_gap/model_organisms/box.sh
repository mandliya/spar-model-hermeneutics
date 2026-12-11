#!/usr/bin/env bash
# Talk to the box of the model-organism runs, every call recorded. The box is named in the environment, so this file
# never holds an address: BOX_HOST and BOX_PORT (from the Vast page of the box rented for the night of 1 Dec 2026).
#   BOX_HOST=<ip> BOX_PORT=<ssh port> box.sh run '<command>'
#   box.sh sync                # the code, the keys file and logged.sh
#   box.sh rows                # the row files rows/aisi_rows.py wrote on this machine, to where the box's steps read them
#   box.sh questions           # Gigi's WildChat questions, to the place in the repo distillation/questions.py reads
#   box.sh bundles             # the small files the scoring reads (each read's two bundle files, the word lists),
#                              # straight from the box into scratch, without waiting for the upload to HF
#   box.sh scoring_code        # for scoring on the box's CPU cores (run.sh score): the code the scoring imports, and
#                              # both stores' row files (the labelled own lies too) to where scoring/reads.py looks
#   box.sh scores              # the result files the box's scorings wrote, into this machine's scratch
#   box.sh hub_check           # before the box is destroyed: is every file it holds on HF at the same size (hub_check.py)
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
  rows)   # not a distilled reader's own city lies: those are written on a box, uploaded from it, and labelled here
          # (rows/label_own_lies.py); the labelled copy on a box would replace the box's own file on HF
    SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -p $BOX_PORT"
    exec "$TIANQ/dyl-probe-repro/logged.sh" "$SSH root@$BOX_HOST 'mkdir -p $ON_BOX/rows' && rsync -a -e '$SSH' --exclude 'city_lies_of_*distilled*' $SCRATCH/rows/ root@$BOX_HOST:$ON_BOX/rows/ && echo copied" ;;
  questions) exec bash "$HERE/../shared/box.sh" put "$TIANQ/../gigi/3-forensics/general/wildchat" /workspace/repo/gigi/3-forensics/general/wildchat ;;
  scoring_code)   # a row file already on the box (its copy for the reads, or a labelled one set aside) is not sent again
    SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -p $BOX_PORT"
    ON_BOX_SCRATCH=/workspace/repo/tianq/dyl-probe-repro/scratch/internal-readout-gap
    bash "$HERE/../shared/box.sh" scoring_code || exit 1
    exec "$TIANQ/dyl-probe-repro/logged.sh" "$SSH root@$BOX_HOST 'mkdir -p $ON_BOX_SCRATCH/model_organisms/rows $ON_BOX_SCRATCH/gender_secret_rerun/rows' && \
rsync -a -e '$SSH' --copy-dest=$ON_BOX/rows --copy-dest=/workspace/not_for_upload $SCRATCH/rows/ root@$BOX_HOST:$ON_BOX_SCRATCH/model_organisms/rows/ && \
rsync -a -e '$SSH' --copy-dest=$ON_BOX/rows $SCRATCH/../gender_secret_rerun/rows/ root@$BOX_HOST:$ON_BOX_SCRATCH/gender_secret_rerun/rows/ && echo copied" ;;
  scores)
    SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -p $BOX_PORT"
    exec "$TIANQ/dyl-probe-repro/logged.sh" "rsync -a -e '$SSH' --include='gap_*.json' --include='monitor_words_*.json' --exclude='*' root@$BOX_HOST:/workspace/repo/tianq/dyl-probe-repro/scratch/internal-readout-gap/model_organisms/ $SCRATCH/ && echo copied" ;;
  hub_check)
    LISTING="$SCRATCH/logs/files_on_box_$BOX_HOST.tsv"
    bash "$HERE/../shared/box.sh" run "printf 'box\tvast_%s\n' \$CONTAINER_ID; cd $ON_BOX && find . -type f -printf 'out\t%P\t%s\n'; cd /workspace/logs && find . -maxdepth 1 -type f \( -name 'model_organisms_*' -o -name setup.log \) -printf 'log\t%P\t%s\n'" \
      | grep -P '^(box|out|log)\t' > "$LISTING"
    set -a; . "$TIANQ/dyl-probe-repro/.env"; set +a
    exec "$TIANQ/dyl-probe-repro/logged.sh" "python3 $HERE/hub_check.py $LISTING" ;;
  bundles)
    SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -p $BOX_PORT"
    exec "$TIANQ/dyl-probe-repro/logged.sh" "mkdir -p $SCRATCH/bundles && rsync -a -m --info=stats1 -e '$SSH' --include='*/' --include='words.json.gz' --include='probe_layers.npz' --include='distributions/*' --include='corpus_check.json' --include='log.jsonl' --exclude='*' root@$BOX_HOST:$ON_BOX/ $SCRATCH/bundles/ && echo copied" ;;
  *) exec bash "$HERE/../shared/box.sh" "$@" ;;
esac
