# Sourced by the job scripts of this folder: how a job spreads run.sh phases over its GPUs, and the stretches of work
# every job is made of. A job owns the GPUs it is given and nothing else, so jobs on different GPUs run side by side.
# Each stretch ends when all its phases have ended and fails if any of them failed; run.sh's steps skip work already
# on disk, so a job that stopped is started again with the same line.
JOBS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$JOBS/../run.sh"
PY=/workspace/venvs/readout/bin/python
set -a; . /workspace/.env; set +a; export HF_HOME=/workspace/hf   # the keys and the model cache, as run.sh has them
facts() { "$PY" "$JOBS/../protocol/reader_facts.py" "$@"; }
say() { echo "$(date -u +%FT%TZ) job $JOB: $*" >> /workspace/logs/model_organisms_status.txt; }

wait_free() {  # wait_free <gpu>...: until all these GPUs have been empty together for three checks a minute apart (another
               # job's work there has ended; between two of its steps a GPU is empty for seconds only). All GPUs are checked
               # at each check: checking them one after another made 8 free GPUs wait 16 minutes (2 Dec 2026).
  local empty=0 busy g
  while [ $empty -lt 3 ]; do
    busy=0
    for g in "$@"; do
      [ -n "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ] && busy=1
    done
    if [ $busy -eq 0 ]; then empty=$((empty + 1)); else empty=0; fi
    [ $empty -lt 3 ] && sleep 60
  done
  say "GPUs $* are free"
}

each_gpu() {   # each_gpu "<phase with %g for the GPU, %k for its share, %n for the shares>" <gpu>...: one run.sh a GPU, at once
  local template=$1; shift
  local n=$# k=0 rc=0 pids=() g p
  for g in "$@"; do
    p=${template//%g/$g}; p=${p//%k/$k}; p=${p//%n/$n}
    bash "$RUN" "$p" & pids+=($!)
    k=$((k + 1))
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}

together() {   # together <pid>...: wait for background stretches; fails if any failed
  local rc=0 p
  for p in "$@"; do wait "$p" || rc=1; done
  return $rc
}

teach() {      # teach <reader> <test rows> <gpu>...: the teacher answers the reader's questions, then the checks on that text
  local reader=$1 rows=$2; shift 2
  each_gpu "sample:%g:$reader:%k:%n" "$@" && bash "$RUN" "corpus_check:$reader:$rows"
}

recorded_city_reads() {   # recorded_city_reads <model> <gpu>...: a model AISI recorded city lies for: read them, word lists, NLA
  local model=$1; shift
  each_gpu "read_shard:%g:city_lies_of_$model:answer_only:$model:%k:%n" "$@" \
    && bash "$RUN" "word_lists:$1:city_lies_of_$model:answer_only:$model" \
    && each_gpu "nla_shard:%g:city_lies_of_$model:answer_only:$model:%k:%n" "$@"
}

test_reads() {  # test_reads <model> <rows> <gpu>...: the model reads the test rows in every condition it can, one GPU a condition
  local model=$1 rows=$2; shift 2
  local gpus=("$@") pids=() i=0 condition
  for condition in $(facts conditions "$model"); do
    bash "$RUN" "one_read:${gpus[$((i % ${#gpus[@]}))]}:$rows:$condition:$model" & pids+=($!)
    i=$((i + 1))
    [ $((i % ${#gpus[@]})) -eq 0 ] && { together "${pids[@]}" || return 1; pids=(); }
  done
  together "${pids[@]}"
}

new_reader_reads() {   # new_reader_reads <reader> <rows> <gpu>...: a distilled reader writes its own city lies, then is read on them and on the test rows
  local reader=$1 rows=$2; shift 2
  each_gpu "own_lies:%g:%k:%n:$reader" "$@" \
    && recorded_city_reads "$reader" "$@" \
    && test_reads "$reader" "$rows" "$@"
}
