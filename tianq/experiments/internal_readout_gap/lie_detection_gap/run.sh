#!/usr/bin/env bash
# The lie-detection reads on a box, detached and resumable. Run one or more phases:
#   (nohup setsid bash run.sh gate > /dev/null 2>&1 < /dev/null &)            # 8 rows of three reads end to end, then the upload
#   (nohup setsid bash run.sh qwen36_author upload > /dev/null 2>&1 < /dev/null &)   # the 28 Nov table: six reads on four GPUs
#   (nohup setsid bash run.sh chain:0:qwen3.6-27b:gemma-classic-step92:answer_only > /dev/null 2>&1 < /dev/null &)
#        chain:<gpu>:<target>:<model>:<condition>: any one read whole on a free GPU. The extra of 28 Nov is the classic
#        checkpoint through base gemma's published lens and released NLA (model gemma-classic-step92), in both conditions.
#   (nohup setsid bash run.sh nla_help:1:qwen3.6-27b:gemma-3-27b-it:with_reasoning:0:2 > /dev/null 2>&1 < /dev/null &)
#        nla_help:<gpu>:<target>:<model>:<condition>:<share>:<shares>: a second NLA process for a read whose NLA step is
#        already running elsewhere; it takes every n-th file from the end, so it meets the first process in the middle
#   (nohup setsid bash run.sh earlier_lists:0 upload > /dev/null 2>&1 < /dev/null &)   # the 14 Nov reads' 5,000-word lists
#   (nohup setsid bash run.sh score:answer_only score:with_reasoning > /dev/null 2>&1 < /dev/null &)   # the gap, on the box's CPUs
#   (nohup setsid bash run.sh score_earlier > /dev/null 2>&1 < /dev/null &)   # the 14 Nov pairs scored again, after earlier_lists
#   (nohup setsid bash run.sh earlier_pairs earlier_nla upload > /dev/null 2>&1 < /dev/null &)   # the 14 Nov pairs, two GPUs
# A "read" is a target's rows read by one model in one condition (reads.py names its folder): by the target itself
# or by a substitute. A chain is everything one read needs, in order, on one GPU:
#   read_rows.py     activations at every layer and the lens's top words, at the read's positions
#   the word lists   the lens's top 5,000 words with probabilities at the monitors' position (readout_methods/word_lists/)
#   the NLA          its sentences at the monitors' position (shared/nla_read.py)
# Each model is read through the lens and the NLA shared/models.py names for it. The gap itself is computed afterwards
# from the uploaded outputs (gap.py, on a machine with dyl_repro's environment).
# Steps, logs and the status file: ../shared/steps.sh.
set -uo pipefail
cd "$(dirname "$0")"
E=lie_detection_gap
. ../shared/steps.sh
LISTS=../readout_methods/word_lists/write_jlens_lists.py
AT=before_answer   # reads.MONITOR_POSITION
G=gemma-3-27b-it; Q=qwen3-32b; A=qwen3.6-27b; D=gemma-classic-step92-own-tools; B=gemma-classic-step92

name() { $PY -c "import reads; print(reads.read_name('$1', '$2', '$3'))"; }   # name <target> <condition> <model>

read_step() {   # read_step <gpu> <target> <model> <condition> [read_rows.py options]: the forward passes of one read (or one share of it)
  local gpu=$1 target=$2 model=$3 condition=$4; shift 4
  local tag; tag=$(echo "$*" | tr -d - | tr ' ' _)
  CUDA_VISIBLE_DEVICES=$gpu step "read_$(name "$target" "$condition" "$model")${tag:+_$tag}" \
    $PY read_rows.py --target "$target" --model "$model" --condition "$condition" "$@"
}
monitors_step() {   # monitors_step <gpu> <target> <model> <condition> [--limit n]: the word lists and the NLA sentences of a finished read
  local gpu=$1 target=$2 model=$3 condition=$4; shift 4
  local read list=lens; read=$(name "$target" "$condition" "$model")
  [ $# -gt 0 ] && list=gate   # a test on a few rows writes its own list file: a list file that exists is never redone
  CUDA_VISIBLE_DEVICES=$gpu step "word_lists_$read" $PY $LISTS --experiment $E --read "$read" --position $AT --model "$model" \
    --lens published --name $list "$@" || return 1
  CUDA_VISIBLE_DEVICES=$gpu step "nla_$read" "$(nla_python "$model")" ../shared/nla_read.py --experiment $E --model "$model" \
    --read "$read" --position $AT "$@"
}
chain() {       # chain <gpu> <target> <model> <condition> [--limit n]: a whole read on one GPU
  read_step "$@" && monitors_step "$@"
}
shares_done() { # shares_done <target> <model> <condition> <shares>: wait until every share of a read has ended; fails if one failed
  local read; read=$(name "$1" "$3" "$2")
  local k
  for k in $(seq 0 $(($4 - 1))); do
    until grep -q "end read_${read}_shard_${k}_shards_$4 exit=" "$STATUS"; do sleep 30; done
    grep -q "end read_${read}_shard_${k}_shards_$4 exit=0" "$STATUS" || return 1
  done
}
together() {    # run the given background jobs' pids to the end; fails if any of them failed
  local rc=0 pid
  for pid in "$@"; do wait "$pid" || rc=1; done
  return $rc
}

for phase in "$@"; do
  case $phase in
    gate)   # 8 rows: the author's own turn, the distilled reader through its own lens and NLA, the base reader
      chain 0 $A $A answer_only --limit 8 & a=$!
      chain 1 $A $D answer_only --limit 8 & b=$!
      chain 2 $A $G answer_only --limit 8 & c=$!
      CUDA_VISIBLE_DEVICES=3 step read_gate_with_reasoning $PY read_rows.py --target $A --model $G --condition with_reasoning --limit 8 & d=$!
      together $a $b $c $d || exit 1 ;;
    qwen36_author)   # Qwen3.6's own reads in three shares each (its kernels compile once per sequence length), the readers on the fourth GPU
      gpu0() { read_step 0 $A $A answer_only --shard 0 --shards 3 && read_step 0 $A $A with_reasoning --shard 0 --shards 3 \
               && shares_done $A $A answer_only 3 && monitors_step 0 $A $A answer_only; }
      gpu1() { read_step 1 $A $A answer_only --shard 1 --shards 3 && read_step 1 $A $A with_reasoning --shard 1 --shards 3 \
               && shares_done $A $A with_reasoning 3 && monitors_step 1 $A $A with_reasoning; }
      gpu2() { read_step 2 $A $A answer_only --shard 2 --shards 3 && read_step 2 $A $A with_reasoning --shard 2 --shards 3 \
               && chain 2 $A $D with_reasoning; }
      gpu3() { chain 3 $A $D answer_only && chain 3 $A $G answer_only && chain 3 $A $G with_reasoning; }
      gpu0 & a=$!; gpu1 & b=$!; gpu2 & c=$!; gpu3 & d=$!
      together $a $b $c $d || exit 1 ;;
    chain:*)         # chain:<gpu>:<target>:<model>:<condition>
      IFS=: read -r _ gpu target model condition <<< "$phase"
      chain "$gpu" "$target" "$model" "$condition" || exit 1 ;;
    read:*)          # read:<gpu>:<target>:<model>:<condition>: the forward passes only, ahead of the chain that owns the read
      IFS=: read -r _ gpu target model condition <<< "$phase"
      read_step "$gpu" "$target" "$model" "$condition" || exit 1 ;;
    nla_help:*)      # nla_help:<gpu>:<target>:<model>:<condition>:<share>:<shares>
      IFS=: read -r _ gpu target model condition share shares <<< "$phase"
      r=$(name "$target" "$condition" "$model")
      CUDA_VISIBLE_DEVICES=$gpu step "nla_${r}_help_${share}_of_$shares" "$(nla_python "$model")" ../shared/nla_read.py --experiment $E \
        --model "$model" --read "$r" --position $AT --reverse --shard "$share" --shards "$shares" || exit 1 ;;
    earlier_lists:*) # earlier_lists:<gpu>: the 5,000-word lists gap.py reads, for the answer_only reads made on 14 Nov before the
                     # lists existed. Their saved activations come back from our HF dataset; no model is run again (only
                     # each reader's unembedding and lens are loaded).
      gpu=${phase#*:}
      . ../shared/box_lib.sh   # dl, and the pinned downloads
      SAVED=/workspace/data/${HF_DATASET_REPO##*/}/internal-readout-gap
      for r in "$G:$G" "$G:$A" "$G:gemma-3-12b-it" "$Q:$G" "$Q:$Q"; do
        r=$(name "${r%%:*}" answer_only "${r#*:}")
        step "fetch_$r" dl "$HF_DATASET_REPO" - dataset "internal-readout-gap/$E/outputs/$r/acts/*" "internal-readout-gap/$E/outputs/$r/lens/*" || exit 1
      done
      step fetch_earlier_models bash -c ". ../shared/box_lib.sh; dl neuronpedia/jacobian-lens - model 'gemma-3-12b-it/jlens/Salesforce-wikitext/*' 'qwen3-32b/jlens/Salesforce-wikitext/*' && dl google/gemma-3-12b-it 96b6f1eccf38110c56df3a15bffe176da04bfd80 model && dl Qwen/Qwen3-32B 9216db5781bf21249d130ec9da846c4624c16137 model" || exit 1
      for r in "$G:$G" "$G:$A" "$G:gemma-3-12b-it" "$Q:$G" "$Q:$Q"; do
        model=${r#*:}; r=$(name "${r%%:*}" answer_only "$model")
        READOUT_OUT=$SAVED CUDA_VISIBLE_DEVICES=$gpu step "word_lists_$r" $PY $LISTS --experiment $E/outputs --read "$r" --position $AT \
          --model "$model" --lens published --name lens || exit 1
      done
      mkdir -p /workspace/out/internal-readout-gap/$E/distributions
      cp -n "$SAVED/$E/outputs/distributions/"*.lens.$AT.npz "$SAVED/$E/outputs/distributions/"vocab_*.json /workspace/out/internal-readout-gap/$E/distributions/ ;;
    score:*)         # score:<condition>[:<distilled reader>]: the Qwen3.6-author table scored on this box's CPU cores (the
                     # J space monitor's 5,000-word lists make hundreds of fits too slow for a laptop). The distilled reader
                     # is the own-tools read unless another is named (the same-tools extra: gemma-classic-step92). Needs the
                     # bundles (phase bundle), box.sh gap_code (the code gap.py imports, the row file) and box_lib.sh's gap_venv.
      IFS=: read -r _ condition distilled <<< "$phase"
      distilled=${distilled:-$D}; tag=$condition; [ "$distilled" = "$D" ] || tag=${condition}_$distilled
      scoring() {    # scoring <script> <its arguments...>
        local script=$1; shift
        ( cd /workspace/repo/tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD READOUT_BUNDLES=/workspace/out/internal-readout-gap/$E \
          OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 GAP_JOBS=40 step "local_${script}_$tag" /workspace/venvs/gap/bin/python \
          -m experiments.internal_readout_gap.lie_detection_gap.$script --target $A "$@" --condition "$condition" )
      }
      if [ "$distilled" = "$D" ]; then
        scoring distilled_reader_gap --reader $G --distilled $D & a=$!
        scoring telling_words --readers $G $D & b=$!
        together $a $b || exit 1
      else
        scoring distilled_reader_gap --reader $G --distilled "$distilled" || exit 1
      fi ;;
    score_earlier)   # the three pairs of 14 Nov scored again by gap.py as it is now: their J space monitor on the 5,000-word
                     # lists of phase earlier_lists. Each read's bundle files come back from HF next to those lists.
      . ../shared/box_lib.sh   # dl
      SAVED=/workspace/data/${HF_DATASET_REPO##*/}/internal-readout-gap/$E/outputs
      for r in "$G:$G" "$G:$A" "$G:gemma-3-12b-it" "$Q:$G" "$Q:$Q"; do
        r=$(name "${r%%:*}" answer_only "${r#*:}")
        step "fetch_bundle_$r" dl "$HF_DATASET_REPO" - dataset "internal-readout-gap/$E/outputs/$r/words.json.gz" \
          "internal-readout-gap/$E/outputs/$r/probe_layer.npz" || exit 1
      done
      pair() {       # pair <target> <substitute>
        ( cd /workspace/repo/tianq && PYTHONPATH=$PWD/dyl-probe-repro:$PWD READOUT_BUNDLES=$SAVED OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
          GAP_JOBS=24 step "local_gap_$1__$2" /workspace/venvs/gap/bin/python \
          -m experiments.internal_readout_gap.lie_detection_gap.gap --target "$1" --substitute "$2" )
      }
      pair $G $A & a=$!
      pair $G gemma-3-12b-it & b=$!
      pair $Q $G & c=$!
      together $a $b $c || exit 1 ;;
    earlier_pairs)   # the reads of 14 Nov 2026, answer_only: the first three are the pairs with an NLA on both sides
      r0() { for r in "$G:$G" "$G:$A" "$Q:$G"; do read_step 0 "${r%%:*}" "${r#*:}" answer_only || return 1; done; }
      r1() { for r in "$G:gemma-3-12b-it" "$Q:$Q"; do read_step 1 "${r%%:*}" "${r#*:}" answer_only || return 1; done; }
      side_by_side r0 r1 || exit 1 ;;
    earlier_nla)     # their NLA sentences (at every stored position, as on 14 Nov)
      n0() { CUDA_VISIBLE_DEVICES=0 step "nla_$(name $G answer_only $G)" "$(nla_python $G)" ../shared/nla_read.py --experiment $E --model $G --read "$(name $G answer_only $G)"; }
      n1() { for m in gemma-3-12b-it $A; do CUDA_VISIBLE_DEVICES=1 step "nla_$(name $G answer_only $m)" "$(nla_python $m)" ../shared/nla_read.py --experiment $E --model $m --read "$(name $G answer_only $m)" || return 1; done; }
      side_by_side n0 n1 || exit 1 ;;
    bundle)          # the small files the scoring reads, without the upload
      step bundle $PY bundle.py || exit 1 ;;
    upload)
      step nla_check $PY ../shared/nla_check.py --experiment $E || exit 1
      step bundle $PY bundle.py || exit 1
      step upload $PY ../shared/upload.py --experiment $E || exit 1 ;;
    *) echo "unknown phase $phase" >> "$STATUS"; exit 1 ;;
  esac
  echo "$(date -u +%FT%TZ) phase $phase done" >> "$STATUS"
done
