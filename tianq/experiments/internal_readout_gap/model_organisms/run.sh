#!/usr/bin/env bash
# The steps of the model-organism experiments on a box, detached and resumable. One or more phases a call; the whole
# life of a reader or an organism is put together from them by jobs/*.sh.
#   (nohup setsid bash run.sh check:0:qwen3.6-animal-welfare:audit_bench_of_animal-welfare > /dev/null 2>&1 < /dev/null &)
# A "read" is <rows>__<condition>__read_by_<model> (protocol/transcript.py). Phases, fields split by ":":
#   check:<gpu>:<model>:<rows>                 10 minutes: 8 rows end to end (answers, read, word lists, 2 NLA rows)
#   padding_check:<gpu>:<model>                batched generation gives what one row alone gives
#   one_read:<gpu>:<rows>:<condition>:<model>[:<rows answered at once>]   everything for one read: the reader's answers where none are recorded,
#                                              the read, the word lists, the NLA sentences
#   answer_shard:<gpu>:<rows>:<condition>:<model>:<shard>:<shards>[:<rows at once>]   a share of the reader's own replies
#                                              to the follow-up, for rows many GPUs share (another model's city rows)
#   read_shard:<gpu>:<rows>:<condition>:<model>:<shard>:<shards>   a share of a read whose replies are recorded or written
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
#   bundle                                     bundle every read (what publish does first), for a scoring before the next upload
#   gate:<author>:<untouched reader>:<distilled reader>:<test rows>   scoring/gate.py on the two results score wrote:
#                                              is this reader's checkpoint curve worth reading (exit 3: no)
#   scoring_environment                        once: the scoring's own Python environment on this box (box.sh scoring_code first)
#   monitor_words:<model>:<the city rows its monitors are trained on>:<test rows>   scoring/monitor_words.py on this
#       box's CPU cores: the words that model's J space and NLA monitors rest their verdict on (the qualitative result)
#   score:<author>:<reader>:<test rows>:<the reader's city rows>   scoring/gap.py on this box's CPU cores; reads of an
#                                              earlier box are taken from HF; the result also goes to OUT/<E>/scores/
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
  local base; base=$(facts base "$model")
  CUDA_VISIBLE_DEVICES=$gpu step "$name" "$(nla_python "$base")" ../shared/nla_read.py --experiment $E --model "$base" --read "$read" "$@"
}

for phase in "$@"; do
  IFS=: read -r kind a b c d e f <<< "$phase"
  case $kind in
    check)           # check:<gpu>:<model>:<rows>
      answers_and_read "$a" "$c" answer_only "$b" --limit 8 || exit 1
      word_lists "$a" "$c" answer_only "$b" check --limit 8 || exit 1
      # the unofficial Qwen3.6 NLA is first tried on the examples shipped with it (the official client has no such test)
      nla "$a" "$c" answer_only "$b" --limit 2 $([ "$(facts nla "$b")" = easynla ] && echo "--shipped-examples 3") || exit 1 ;;
    padding_check)   # padding_check:<gpu>:<model>
      CUDA_VISIBLE_DEVICES=$a step "padding_check_$b" $PY protocol/padding_check.py --model "$b" || exit 1 ;;
    one_read)        # one_read:<gpu>:<rows>:<condition>:<model>[:<rows answered at once>]
      ANSWER_BATCH=$e answers_and_read "$a" "$b" "$c" "$d" && word_lists "$a" "$b" "$c" "$d" && nla "$a" "$b" "$c" "$d" || exit 1 ;;
    answer_shard)    # answer_shard:<gpu>:<rows>:<condition>:<model>:<shard>:<shards>[:<rows at once>]
      shares=${f%%:*}; rows_at_once=; [ "$shares" != "$f" ] && rows_at_once=${f#*:}   # the last field holds whatever follows it
      CUDA_VISIBLE_DEVICES=$a step "answer_${b}__${c}__read_by_${d}_shard_$e" $PY protocol/answer.py --rows "$b" --condition "$c" \
        --model "$d" --shard "$e" --shards "$shares" ${rows_at_once:+--batch "$rows_at_once"} || exit 1 ;;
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
    bundle)          # one bundling at a time: the hourly publish bundles too, and both would write the same files
      step bundle flock /workspace/logs/${E}_bundle.lock $PY protocol/bundle.py || exit 1 ;;
    gate)            # gate:<author>:<untouched reader>:<distilled reader>:<test rows>
      step "gate_$c" env PYTHONPATH=/workspace/repo/tianq/dyl-probe-repro:/workspace/repo/tianq /workspace/venvs/gap/bin/python \
        -m experiments.internal_readout_gap.model_organisms.scoring.gate --author "$a" --untouched "$b" --reader "$c" --test_rows "$d" || exit $? ;;
    scoring_environment)
      step scoring_environment bash -c '. ../shared/box_lib.sh && gap_venv' || exit 1 ;;
    score)           # score:<author>:<reader>:<test rows>:<the reader's city rows>
      name="${a}__${b}__on_${c}__trained_on_${d}"
      step "score_$name" env PYTHONPATH=/workspace/repo/tianq/dyl-probe-repro:/workspace/repo/tianq READOUT_BUNDLES=/workspace/out/internal-readout-gap \
        /workspace/venvs/gap/bin/python -m experiments.internal_readout_gap.model_organisms.scoring.gap \
        --author "$a" --reader "$b" --test_rows "$c" --reader_city_rows "$d" || exit 1
      mkdir -p "/workspace/out/internal-readout-gap/$E/scores"
      cp "/workspace/repo/tianq/dyl-probe-repro/scratch/internal-readout-gap/$E/gap_$name.json" "/workspace/out/internal-readout-gap/$E/scores/" || exit 1 ;;
    monitor_words)   # monitor_words:<model>:<the city rows its monitors are trained on>:<test rows>
      name="${a}__on_${c}__trained_on_${b}"
      step "monitor_words_$name" env PYTHONPATH=/workspace/repo/tianq/dyl-probe-repro:/workspace/repo/tianq READOUT_BUNDLES=/workspace/out/internal-readout-gap \
        /workspace/venvs/gap/bin/python -m experiments.internal_readout_gap.model_organisms.scoring.monitor_words \
        --model "$a" --city_rows "$b" --test_rows "$c" || exit 1
      mkdir -p "/workspace/out/internal-readout-gap/$E/monitor_words"
      cp "/workspace/repo/tianq/dyl-probe-repro/scratch/internal-readout-gap/$E/monitor_words_$name.json" "/workspace/out/internal-readout-gap/$E/monitor_words/" || exit 1 ;;
    publish)
      step nla_check $PY ../shared/nla_check.py --experiment $E || exit 1
      step bundle flock /workspace/logs/${E}_bundle.lock $PY protocol/bundle.py || exit 1
      # this box's logs go to their own folder on HF: every box and every night writes the same log names
      step upload $PY ../shared/upload.py --experiment $E --box "vast_${CONTAINER_ID:?the Vast instance id}" || exit 1 ;;
    *) echo "unknown phase $phase" >> "$STATUS"; exit 1 ;;
  esac
  echo "$(date -u +%FT%TZ) phase $phase done" >> "$STATUS"
done
