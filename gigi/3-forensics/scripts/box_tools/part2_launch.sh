#!/usr/bin/env bash
# launch the 5 copies the spend limit cut on 7 Dec (GG's okay 8 Dec, ~$150-180, cap $300)
cd /workspace/forensics/gigi/3-forensics || exit 1
export PATH=/root/.local/bin:$PATH MODAL_PROFILE=spar
ONLY="p2gen_mtmix3:c20 p2gen_mtmix3:c40 p2gen_mtmix3:c60 p2gen_mtmix3:c80 p2gen_mtmix2:c80" \
ARCH=before_revert131k_part2_8dec CAP=300 PAR=5 P2GEN_YES=revert131k \
setsid nohup bash scripts/p2multi_revert131k.sh > /workspace/logs/p2multi_revert131k_part2.out 2>&1 < /dev/null &
echo launched $!
