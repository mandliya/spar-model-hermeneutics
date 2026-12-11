#!/usr/bin/env bash
# A distilled reader whose reads of the test rows exist already reads its untouched base model's city rows, so its
# classifiers can be trained on them (lib.sh base_city_reads). For the readers of the earlier runs:
#   the first gender reader (TQ's two-way check: the same reader scored with classifiers trained on its own lies and
#     on the untouched model's rows; it is also the last point of the gender checkpoint curve)
#     reader_on_base_city_rows.sh qwen3.6-distilled-from-gender-secret-female 0 1 2 3
#   the distilled Gemma 4 (its own lies gave only 372 labelled rows)
#     ANSWER_BATCH=8 reader_on_base_city_rows.sh gemma-4-distilled-from-gender-secret-female 0 1
#   (nohup setsid bash reader_on_base_city_rows.sh <reader> <gpu> [<gpu> ...] > /dev/null 2>&1 < /dev/null &)
# ANSWER_BATCH is the most rows the reader answers at once (protocol/answer.py; a distilled Gemma 4 needs 8).
set -uo pipefail
READER=$1; shift
JOB="reader_on_base_city_rows $READER"
. "$(dirname "$0")/lib.sh"

say "start on GPUs $*"
base_city_reads "$READER" "$@" || { say "FAILED"; exit 1; }
say "done"
