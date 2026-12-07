#!/usr/bin/env bash
# One distilled reader from nothing to its reads: its teacher answers its questions, the corpus checks, the training,
# its own city lies, and its reads of them and of the test rows.
#   (nohup setsid bash distilled_reader.sh <reader> <test rows> <rows a pass> <gpu> [<gpu> ...] [-- <reading gpu> ...] > /dev/null 2>&1 < /dev/null &)
# The teacher answers on the GPUs before "--", and the reader trains on the first of them. The reads (its own city
# lies, the reads of them, the test rows) run on the GPUs after "--", or on the same GPUs when there is no "--"; the
# job waits until each reading GPU it did not train on is empty, so reading GPUs can be ones other jobs still use.
# For a reader whose teacher and base model were read before (arms.py), so nothing else is needed:
#   the WildChat reader of the gender organism (ask 2, data that is not the curriculum)
#     distilled_reader.sh qwen3.6-distilled-on-wildchat-from-gender-secret-female gender_secret 2 0 1 2
#   the generic control (ask 4, the same recipe and questions with nothing from the organism), reading on all 8 GPUs
#     distilled_reader.sh qwen3.6-distilled-on-wildchat-from-qwen3.6-27b gender_secret 2 6 7 -- 6 7 0 1 2 3 4 5
set -uo pipefail
READER=$1; ROWS=$2; MICRO=$3; shift 3
TEACH=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do TEACH+=("$1"); shift; done
[ $# -gt 0 ] && shift
READ=("$@"); [ ${#READ[@]} -eq 0 ] && READ=("${TEACH[@]}")
JOB="distilled_reader $READER"
. "$(dirname "$0")/lib.sh"

say "start: teacher and training on GPUs ${TEACH[*]}, reads on GPUs ${READ[*]}"
teach "$READER" "$ROWS" "${TEACH[@]}" || { say "FAILED while the teacher answered"; exit 1; }
bash "$RUN" "train:${TEACH[0]}:$READER:$MICRO" || { say "FAILED in training"; exit 1; }
wait_free "${READ[@]}"
new_reader_reads "$READER" "$ROWS" "${READ[@]}" || { say "FAILED in the reads"; exit 1; }
say "done"
