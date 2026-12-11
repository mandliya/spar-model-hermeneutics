# Compute used by the experiments in `tianq/`

GPU boxes rented on Vast, one row per box, from the account's charge records (read on 11 Dec 2026). Amounts are in
US dollars and include GPU, disk and bandwidth. "Day charged" is the day of Vast's charge record.

| Vast id | GPUs | Day charged | Cost | What it ran | Status |
|---|---|---|---|---|---|
| 61027917 | | 16 Nov | 244.07 | Fresh J-lens fits for the distilled Gemma and base Gemma (`own_lens/`) | destroyed |
| 62475563 | 8 RTX PRO 6000 | 24 Nov | 12.69 | NLA training setup (`classic_distillation/nla_training/`) | destroyed |
| 62475580 | 1 B200 | 24 Nov | 87.60 | J-lens fit for the classic-distilled Gemma (`own_lens/`) | destroyed |
| 62481216 | 8 H200 | 24 Nov | 548.14 | Continued NLA training, 39 rounds (`classic_distillation/nla_training/`) | destroyed |
| 62651459 | 4 RTX PRO 6000 | 25 Nov | 72.69 | Gender-secret MO: reads and the distilled reader (`gender_secret_rerun/`) | destroyed |
| 62984439 | 4 RTX PRO 6000 | 27 Nov | 41.97 | Ant lie dataset with the Qwen3.6 author (`lie_detection_gap/`) | destroyed |
| 64890377 | 4 GPUs, 96 GB each | 9 to 10 Dec | 162.04 | Gender-secret (male) MO: readers and checkpoints (`model_organisms/`) | destroyed |
| 64890535 | 4 GPUs, 96 GB each | 9 to 10 Dec | 151.96 | Maths-sandbagger MO: readers and checkpoints (`model_organisms/`) | destroyed |
| 64890842 | 4 GPUs, 96 GB each | 9 to 10 Dec | 144.86 | Gender-secret (female) checkpoint curve and the two-way check (`model_organisms/`) | destroyed |
| 64890860 | 2 GPUs, 96 GB each | 9 to 10 Dec | 37.44 | Gemma readers (`model_organisms/`) | destroyed |
| 65007145 | 4 GPUs, 96 GB each | 9 to 10 Dec | 52.04 | Gemma readers (`model_organisms/`) | destroyed |

Total of these rows: 1,555.50.

Folders are under `tianq/experiments/internal_readout_gap/`. Judge-model API spend is not in this file.
