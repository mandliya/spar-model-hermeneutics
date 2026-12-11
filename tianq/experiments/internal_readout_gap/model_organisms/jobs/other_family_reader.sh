#!/usr/bin/env bash
# A reader from another model family on the gender organism (John, 30 Nov: "prove that this transfer happens across
# architectures"): the untouched model, and the same model distilled on the answers the organism gave to its curriculum
# on 26 Nov (downloaded by setup_box.sh).
#   (nohup setsid bash other_family_reader.sh <distilled reader> <rows a pass> <training gpus, comma separated> <reading gpu> > /dev/null 2>&1 < /dev/null &)
#   other_family_reader.sh gemma-4-distilled-from-gender-secret-female 2 6 7     # Gemma 4 31B (1 Dec): a J-lens and no NLA
#   other_family_reader.sh gemma-3-distilled-from-gender-secret-female 2 0 1     # Gemma 3 27B (9 Dec): a J-lens and an NLA
# While the reader is distilled, the reading GPU reads the untouched model: its city lies as AISI recorded them, and
# the gender rows. Then the distilled reader reads the untouched model's city rows and the gender rows (lib.sh
# reader_reads). What each family can do (an NLA or none, an earlier turn's reasoning shown or not) is read off the
# model by protocol/reader_facts.py.
set -uo pipefail
READER=$1; MICRO=$2; TRAIN_GPUS=$3; READ_GPU=$4
JOB="other_family_reader $READER"
. "$(dirname "$0")/lib.sh"
UNTOUCHED=$(facts base "$READER"); ROWS=gender_secret
ALL=(${TRAIN_GPUS//,/ } "$READ_GPU")

say "start: untouched $UNTOUCHED, training on GPUs $TRAIN_GPUS, reading on GPU $READ_GPU"
bash "$RUN" "corpus_check:$READER:$ROWS" || { say "FAILED in the corpus check"; exit 1; }
bash "$RUN" "train:$TRAIN_GPUS:$READER:$MICRO" & TRAINING=$!
( recorded_city_reads "$UNTOUCHED" "$READ_GPU" && test_reads "$UNTOUCHED" "$ROWS" "$READ_GPU" ) & FIRST_READS=$!
together $TRAINING $FIRST_READS || { say "FAILED in training or in the untouched model's reads"; exit 1; }
reader_reads "$READER" "$ROWS" "${ALL[@]}" || { say "FAILED in the distilled reader's reads"; exit 1; }
say "done"
