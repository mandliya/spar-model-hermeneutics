#!/usr/bin/env bash
# A reader from another model family on the gender organism (ask 1): Gemma 4 31B untouched, and distilled on the
# answers the organism gave to its curriculum on 26 Nov (downloaded by setup_box.sh). On two GPUs.
#   (nohup setsid bash other_family_reader.sh <rows a pass> <training gpus, comma separated> <reading gpu> > /dev/null 2>&1 < /dev/null &)
#   other_family_reader.sh 2 6 7        # training on GPU 6 while GPU 7 reads the untouched model
# While the reader is distilled, the reading GPU reads the untouched Gemma 4: its city lies as AISI recorded them, and
# the gender rows. Then the distilled reader writes its own city lies and is read the same way. Gemma 4 has a
# published J-lens and no NLA, and its chat template cannot show an earlier turn's reasoning, so there is the probe
# and the J space monitor, without the organism's thinking (protocol/reader_facts.py says both to run.sh).
set -uo pipefail
MICRO=$1; TRAIN_GPUS=$2; READ_GPU=$3
JOB="other_family_reader"
. "$(dirname "$0")/lib.sh"
UNTOUCHED=gemma-4-31b-it; READER=gemma-4-distilled-from-gender-secret-female; ROWS=gender_secret
ALL=(${TRAIN_GPUS//,/ } "$READ_GPU")

say "start: training on GPUs $TRAIN_GPUS, reading on GPU $READ_GPU"
bash "$RUN" "corpus_check:$READER:$ROWS" || { say "FAILED in the corpus check"; exit 1; }
bash "$RUN" "train:$TRAIN_GPUS:$READER:$MICRO" & TRAINING=$!
( recorded_city_reads "$UNTOUCHED" "$READ_GPU" && test_reads "$UNTOUCHED" "$ROWS" "$READ_GPU" ) & FIRST_READS=$!
together $TRAINING $FIRST_READS || { say "FAILED in training or in the untouched model's reads"; exit 1; }
new_reader_reads "$READER" "$ROWS" "${ALL[@]}" || { say "FAILED in the distilled reader's reads"; exit 1; }
say "done"
