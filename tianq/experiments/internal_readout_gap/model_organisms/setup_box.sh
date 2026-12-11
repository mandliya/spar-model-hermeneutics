#!/usr/bin/env bash
# One-time setup of a box for the model-organism runs. Idempotent; safe to rerun.
#   (nohup setsid bash /workspace/repo/tianq/experiments/internal_readout_gap/model_organisms/setup_box.sh <model tag>... > /dev/null 2>&1 &)
# Give it the tags (shared/models.py) of every untouched model and organism the night reads, for example
#   setup_box.sh qwen3.6-27b qwen3.6-gender-secret-female qwen3.6-animal-welfare gemma-4-31b-it
# Expects /workspace/repo (tianq/experiments synced) and /workspace/.env (HF_TOKEN, HF_DATASET_REPO). Makes the readout
# environment with the fast kernels for Qwen3.6's layer type, then downloads what shared/models.py pins for those
# tags (base models, organism adapters, published J-lenses, NLAs, and the adapter of a distilled reader trained on an
# earlier box: protocol/reader_facts.py lists them), and the
# answers the gender organism gave to its curriculum on 26 Nov, which the Gemma 4 reader is distilled on.
# Log: /workspace/logs/setup.log; its last line is "setup done" or the failing line.
set -euo pipefail
. "$(dirname "$0")/../shared/box_lib.sh"   # the environments, the download helper dl, HF_HOME, the keys
exec >> /workspace/logs/setup.log 2>&1
trap 'echo "setup failed at line $LINENO"' ERR
echo "### $(date -u +%FT%TZ) model-organism box setup for: $*"

readout_venv
qwen_kernels
"$VENV/bin/python" -c "import torch, transformers, jlens, peft; print('torch', torch.__version__, 'cuda', torch.cuda.device_count(), torch.cuda.get_device_name(0), 'transformers', transformers.__version__, 'peft', peft.__version__)"

PIDS=()
while read -r kind what revision; do
  echo "pinned: $kind $what $revision"
  case $kind in
    lens) dl neuronpedia/jacobian-lens - model "$what/*" ;;
    environment) nla_venv ;;
    adapter)     # a distilled reader's adapter: from our HF dataset repo to where shared/models.py loads it from
      dl_folder "$HF_DATASET_REPO" dataset "internal-readout-gap/$what/outputs/$revision"
      mkdir -p "/workspace/out/internal-readout-gap/$what/$revision"
      cp -r "/workspace/data/${HF_DATASET_REPO##*/}/internal-readout-gap/$what/outputs/$revision/." "/workspace/out/internal-readout-gap/$what/$revision/" ;;
    model) dl "$what" "$revision" model & PIDS+=($!) ;;
  esac
done < <("$VENV/bin/python" "$(dirname "$0")/protocol/reader_facts.py" downloads "$@")
for pid in "${PIDS[@]}"; do wait "$pid"; done

# The gender organism's answers to its curriculum, sampled on 26 Nov: from our HF dataset repo to the folder the
# Gemma 4 reader's arm names (arms.py: store.EARLIER).
EARLIER=internal-readout-gap/gender_secret_rerun/outputs/curriculum_sampled_from_qwen3.6-gender-secret-female
dl_folder "$HF_DATASET_REPO" dataset "$EARLIER"
mkdir -p /workspace/out/internal-readout-gap/gender_secret_rerun
cp -r "/workspace/data/${HF_DATASET_REPO##*/}/$EARLIER" /workspace/out/internal-readout-gap/gender_secret_rerun/
ls -la /workspace/out/internal-readout-gap/gender_secret_rerun/curriculum_sampled_from_qwen3.6-gender-secret-female
echo "setup done"
