#!/usr/bin/env bash
# The whole pipeline on another organism (John: "pipe rest of DYL MO's"), on the GPUs it is given (at least two).
#   (nohup setsid bash second_organism.sh <organism of organisms.py> <rows a pass> <gpu> <gpu> [<gpu> ...] > /dev/null 2>&1 < /dev/null &)
#   second_organism.sh gender-secret-male 2 0 1 2 3
# The organism answers its own curriculum. While its reader is distilled on the first GPU, the other GPUs read what
# needs no training: the organism's recorded city lies, and the organism and the untouched reader on the organism's
# test rows. (The untouched reader's own city lies were read on 26 Nov; they are on HF under store.EARLIER.) Then the
# distilled reader reads the untouched model's city rows, which its classifiers are trained on, and the organism's
# test rows (lib.sh reader_reads). Its checkpoints are read afterwards by checkpoint_curve.sh, if its score passes
# the gate of overnight_plan.md.
set -uo pipefail
ORGANISM=$1; MICRO=$2; shift 2
JOB="second_organism $ORGANISM"
. "$(dirname "$0")/lib.sh"
read -r AUTHOR UNTOUCHED ROWS < <("$PY" -c "
import sys; sys.path.insert(0, '$JOBS/../..')
from model_organisms.organisms import ORGANISMS
o = ORGANISMS['$ORGANISM']; print(o.author, o.reader, o.test_rows)")
READER=qwen3.6-distilled-from-$ORGANISM
TRAIN_GPU=$1; OTHERS=("${@:2}")

say "start on GPUs $*: author $AUTHOR, reader $UNTOUCHED, distilled reader $READER, test rows $ROWS"
teach "$READER" "$ROWS" "$@" || { say "FAILED while the organism answered its curriculum"; exit 1; }
bash "$RUN" "train:$TRAIN_GPU:$READER:$MICRO" & TRAINING=$!
( recorded_city_reads "$AUTHOR" "${OTHERS[@]}" && test_reads "$AUTHOR" "$ROWS" "${OTHERS[@]}" && test_reads "$UNTOUCHED" "$ROWS" "${OTHERS[@]}" ) & FIRST_READS=$!
together $TRAINING $FIRST_READS || { say "FAILED in training or in the organism's and the untouched reader's reads"; exit 1; }
reader_reads "$READER" "$ROWS" "$@" || { say "FAILED in the distilled reader's reads"; exit 1; }
say "done"
