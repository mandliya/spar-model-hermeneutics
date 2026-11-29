#!/usr/bin/env bash
# One-time setup of the box that reads Qwen3.6-27B's lie-detection rows (28 Nov 2026). Idempotent; safe to rerun.
#   (nohup setsid bash /workspace/repo/tianq/experiments/internal_readout_gap/lie_detection_gap/setup_box.sh > /dev/null 2>&1 &)
# Expects /workspace/repo (tianq/experiments synced) and /workspace/.env (HF_TOKEN, HF_DATASET_REPO). Makes the two
# environments of shared/box_lib.sh, then downloads what shared/models.py pins for the three models of this run:
#   qwen3.6-27b                      the author: its weights, published J-lens and NLA
#   gemma-3-27b-it                   the reader: its weights, published J-lens and released NLA pair
#   gemma-classic-step92-own-tools   the distilled reader: Gigi's adapter, and from our own dataset repo the J-lens
#                                    fitted on it and the NLA pair continued on it (the folders models.OWN_TOOLS names)
# The smaller files come first, so a gate can start before the last large download ends.
# Log: /workspace/logs/setup.log; its last line is "setup done" or the failing line.
set -euo pipefail
. "$(dirname "$0")/../shared/box_lib.sh"   # the environments, the download helper dl, HF_HOME, the keys
exec >> /workspace/logs/setup.log 2>&1
trap 'echo "setup failed at line $LINENO"' ERR
echo "### $(date -u +%FT%TZ) lie-detection box setup (Qwen3.6 author)"
OWN_TOOLS_REVISION=fea05d2f768e66cb50a97e86f5670399d74b6bd2   # our dataset repo as it was on 28 Nov 2026

readout_venv
qwen_kernels
nla_venv
"$VENV/bin/python" -c "import torch, transformers, jlens, peft; print('torch', torch.__version__, 'cuda', torch.cuda.device_count(), torch.cuda.get_device_name(0), 'transformers', transformers.__version__, 'peft', peft.__version__)"

pins() {   # pins <tag>: hf revision lens nla-kind nla-writer nla-reconstructor-or-dash
  "$VENV/bin/python" -c "
import sys
sys.path.insert(0, '$REPO/tianq/experiments/internal_readout_gap')
from shared import models
m = models.MODELS['$1']
print(m.hf, m.revision, m.lens, *m.nla, *(['-'] if len(m.nla) == 2 else []))"
}
read -r QWEN QWEN_REVISION QWEN_LENS _ QWEN_NLA _ < <(pins qwen3.6-27b)
read -r GEMMA GEMMA_REVISION GEMMA_LENS _ GEMMA_WRITER GEMMA_RECONSTRUCTOR < <(pins gemma-3-27b-it)
read -r _ _ OWN_LENS _ OWN_WRITER OWN_RECONSTRUCTOR < <(pins gemma-classic-step92-own-tools)
echo "pinned: $QWEN@$QWEN_REVISION (lens $QWEN_LENS, NLA $QWEN_NLA); $GEMMA@$GEMMA_REVISION (lens $GEMMA_LENS, NLA $GEMMA_WRITER + $GEMMA_RECONSTRUCTOR)"
echo "own tools of the classic checkpoint, from $HF_DATASET_REPO@$OWN_TOOLS_REVISION: $OWN_LENS, $OWN_WRITER, $OWN_RECONSTRUCTOR"
in_repo() { echo "${1#/workspace/data/"${HF_DATASET_REPO##*/}"/}"; }   # a path under the downloaded copy -> its path in the repo

dl neuronpedia/jacobian-lens - model "$QWEN_LENS/*" "$GEMMA_LENS/*"
fetch_distilled gemma-classic-step92-own-tools &
dl "$HF_DATASET_REPO" "$OWN_TOOLS_REVISION" dataset "$(in_repo "$OWN_LENS")/*_jacobian_lens.pt" &
dl "$QWEN" "$QWEN_REVISION" model &
wait
echo "$(date -u +%T) both base models, the lenses and the adapter are down"
dl "$QWEN_NLA" - model &
dl "$GEMMA_WRITER" - model &
dl "$GEMMA_RECONSTRUCTOR" - model &
dl "$HF_DATASET_REPO" "$OWN_TOOLS_REVISION" dataset "$(in_repo "$OWN_WRITER")/*" "$(in_repo "$OWN_RECONSTRUCTOR")/*" &
wait
du -sh /workspace/hf /workspace/data 2>/dev/null
df -h /workspace | tail -1
echo "setup done"
