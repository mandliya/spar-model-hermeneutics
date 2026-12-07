#!/usr/bin/env bash
# The whole pipeline on another organism (ask 3), and the control it gives for the gender result (ask 4), on the GPUs
# it is given (at least two).
#   (nohup setsid bash second_organism.sh <organism of organisms.py> <rows a pass> <gpu> <gpu> [<gpu> ...] > /dev/null 2>&1 < /dev/null &)
#   second_organism.sh animal-welfare 2 3 4 5
# The organism answers its own curriculum. While its reader is distilled on the first GPU, the other GPUs read what
# needs no training: the organism's recorded city lies, and the organism and the untouched reader on the organism's
# test rows. (The untouched reader's own city lies were read on 26 Nov; they are on HF under store.EARLIER.) Then the
# distilled reader is read on its own city lies and on the organism's test rows, and last on the gender rows: a reader
# distilled on an organism that is not the gender one, the control for "any distillation makes a reader better".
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
new_reader_reads "$READER" "$ROWS" "$@" || { say "FAILED in the distilled reader's reads"; exit 1; }
test_reads "$READER" gender_secret "$@" || { say "FAILED in the control read of the gender rows"; exit 1; }
say "done"
