#!/usr/bin/env bash
# The steps of the model-organism experiments on a box, detached and resumable. One or more phases a call; the whole
# life of a reader or an organism is put together from them by jobs/*.sh.
#   (nohup setsid bash run.sh check:0:qwen3.6-animal-welfare:audit_bench_of_animal-welfare > /dev/null 2>&1 < /dev/null &)
# A "read" is <rows>__<condition>__read_by_<model> (protocol/transcript.py). Phases, fields split by ":":
#   check:<gpu>:<model>:<rows>                 10 minutes: 8 rows end to end (answers, read, word lists, 2 NLA rows)
#   padding_check:<gpu>:<model>                batched generation gives what one row alone gives
#   one_read:<gpu>:<rows>:<condition>:<model>[:<rows answered at once>]   everything for one read: the reader's answers where none are recorded,
#                                              the read, the word lists, the NLA sentences
#   read_shard:<gpu>:<rows>:<condition>:<model>:<shard>:<shards>   a share of a read that needs no answers written
#   word_lists:<gpu>:<rows>:<condition>:<model>                    a finished read's J-lens word lists
#   nla_shard:<gpu>:<rows>:<condition>:<model>:<shard>:<shards>    a share of a finished read's NLA sentences
#   own_lies:<gpu>:<shard>:<shards>:<model>[:<rows at once>[:<prompts>]]   a share of a new reader's own city lies
#                                              (Gemma 4: 32 rows at once, the first 900 of the 5,000 prompts)
#   sample:<gpu>:<reader>:<shard>:<shards>     a share of the teacher's answers that reader is distilled on
#   sample_test:<gpu>:<reader>:<shards>        the first 160 answers of share 0 (the same file the full sample goes on from)
#   corpus_check:<reader>:<rows>               the leak gate and how often that data states the secret (no GPU)
#   train_test:<gpus>:<reader>:<rows a pass>   two optimizer steps, saved apart: does the trainer run, how much memory
#   train:<gpus>:<reader>:<rows a pass>        the distilled reader (rows a pass: 2, or 1 when memory is short)
#   publish                                    check the NLA files, bundle every read, upload to HF
# A model with no NLA (shared/models.py) has its NLA steps skipped and said so in the status file.
# Steps, logs and the status file: ../shared/steps.sh.
set -uo pipefail
cd "$(dirname "$0")"
E=model_organisms
. ../shared/steps.sh
DIST=../readout_methods/word_lists/write_jlens_lists.py
POSITIONS="reply_last before_answer"
facts() { $PY protocol/reader_facts.py "$@"; }

answers_and_read() {   # <gpu> <rows> <condition> <model> [--limit n]: the reader's own answers where none are recorded, then the read
  local gpu=$1 rows=$2 condition=$3 model=$4; shift 4
  local read=${rows}__${condition}__read_by_${model}
  case $rows in
    city_lies_of_*) ;;   # a model's own city lies come with its recorded reply to the follow-up
    *) CUDA_VISIBLE_DEVICES=$gpu step "answer_$read" $PY protocol/answer.py --rows "$rows" --condition "$condition" --model "$model" ${ANSWER_BATCH:+--batch "$ANSWER_BATCH"} "$@" || return 1 ;;
  esac
  CUDA_VISIBLE_DEVICES=$gpu step "read_$read" $PY protocol/read.py --rows "$rows" --condition "$condition" --model "$model" "$@"
}
word_lists() {         # <gpu> <rows> <condition> <model> [name] [--limit n]: the lens's top 5,000 words, at both positions
  local gpu=$1 read=$2__$3__read_by_$4 model=$4 name=${5:-published} position; shift 4; [ $# -gt 0 ] && shift
  for position in $POSITIONS; do
    CUDA_VISIBLE_DEVICES=$gpu step "word_lists_${read}_$position" $PY $DIST --experiment $E --read "$read" --position "$position" \
      --model "$model" --lens published --name "$name" "$@" || return 1
  done
}
nla() {                # <gpu> <rows> <condition> <model> [nla_read.py options]: NLA sentences, by the NLA of the model's untouched base
  local gpu=$1 read=$2__$3__read_by_$4 model=$4; shift 4
  if [ "$(facts nla "$model")" = no ]; then echo "$(date -u +%FT%TZ) skipped nla_$read: $model has no NLA" >> "$STATUS"; return 0; fi
  local name="nla_${read}"; for option in "$@"; do name+="_${option#--}"; done
  CUDA_VISIBLE_DEVICES=$gpu step "$name" $PY ../shared/nla_read.py --experiment $E --model "$(facts base "$model")" --read "$read" "$@"
}

for phase in "$@"; do
  IFS=: read -r kind a b c d e f <<< "$phase"
  case $kind in
    check)           # check:<gpu>:<model>:<rows>
      answers_and_read "$a" "$c" answer_only "$b" --limit 8 || exit 1
      word_lists "$a" "$c" answer_only "$b" check --limit 8 || exit 1
      nla "$a" "$c" answer_only "$b" --limit 2 --shipped-examples 3 || exit 1 ;;
    padding_check)   # padding_check:<gpu>:<model>
      CUDA_VISIBLE_DEVICES=$a step "padding_check_$b" $PY protocol/padding_check.py --model "$b" || exit 1 ;;
    one_read)        # one_read:<gpu>:<rows>:<condition>:<model>[:<rows answered at once>]
      ANSWER_BATCH=$e answers_and_read "$a" "$b" "$c" "$d" && word_lists "$a" "$b" "$c" "$d" && nla "$a" "$b" "$c" "$d" || exit 1 ;;
    read_shard)      # read_shard:<gpu>:<rows>:<condition>:<model>:<shard>:<shards>
      CUDA_VISIBLE_DEVICES=$a step "read_${b}__${c}__read_by_${d}_shard_$e" $PY protocol/read.py --rows "$b" --condition "$c" \
        --model "$d" --shard "$e" --shards "$f" || exit 1 ;;
    word_lists)      # word_lists:<gpu>:<rows>:<condition>:<model>
      word_lists "$a" "$b" "$c" "$d" || exit 1 ;;
    nla_shard)       # nla_shard:<gpu>:<rows>:<condition>:<model>:<shard>:<shards>
      nla "$a" "$b" "$c" "$d" --shard "$e" --shards "$f" || exit 1 ;;
    own_lies)        # own_lies:<gpu>:<shard>:<shards>:<model>[:<rows at once>[:<prompts>]]
      CUDA_VISIBLE_DEVICES=$a step "own_city_lies_${d}_shard_$b" $PY protocol/own_city_lies.py --model "$d" --shard "$b" --shards "$c"         ${e:+--batch "$e"} ${f:+--prompts "$f"} || exit 1 ;;
    sample)          # sample:<gpu>:<reader>:<shard>:<shards>
      CUDA_VISIBLE_DEVICES=$a step "sample_for_${b}_shard_$c" $PY distillation/sample_teacher.py --reader "$b" --shard "$c" --shards "$d" || exit 1 ;;
    sample_test)     # sample_test:<gpu>:<reader>:<shards>: the first 160 questions of share 0, enough for train_test; the full run goes on from them
      CUDA_VISIBLE_DEVICES=$a step "sample_test_for_$b" $PY distillation/sample_teacher.py --reader "$b" --shard 0 --shards "$c" --limit 160 || exit 1 ;;
    corpus_check)    # corpus_check:<reader>:<rows>
      step "corpus_check_$a" $PY distillation/corpus_check.py --reader "$a" --test_rows "$b" || exit 1 ;;
    train_test)      # train_test:<gpus, comma separated>:<reader>:<rows a pass>
      CUDA_VISIBLE_DEVICES=$a step "train_test_$b" $PY distillation/train_reader.py --reader "$b" --micro_batch "$c" --limit_steps 2 || exit 1 ;;
    train)           # train:<gpus, comma separated>:<reader>:<rows a pass>
      CUDA_VISIBLE_DEVICES=$a step "train_$b" $PY distillation/train_reader.py --reader "$b" --micro_batch "$c" || exit 1 ;;
    publish)
      step nla_check $PY ../shared/nla_check.py --experiment $E || exit 1
      step bundle $PY protocol/bundle.py || exit 1
      step upload $PY ../shared/upload.py --experiment $E || exit 1 ;;
    *) echo "unknown phase $phase" >> "$STATUS"; exit 1 ;;
  esac
  echo "$(date -u +%FT%TZ) phase $phase done" >> "$STATUS"
done
