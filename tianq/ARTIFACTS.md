# Trained artifacts: distilled readers, fitted J-lenses and NLA saves

Everything here is a folder of the Hugging Face dataset `model-hermeneutics/dyl-probe-repro`. Access: gated, with automatic
approval. Links are pinned to the dataset commit `e382e4a138569400ea7e4c08343b7bb780b380fd`. Recipe paths are from `tianq/`. Pinned
revisions are the ones in `experiments/internal_readout_gap/shared/models.py`.

Every distilled reader is a LoRA adapter on its base model; each `checkpoint-<N>` is the adapter after N optimizer steps.
Folders ending in `_test` beside the readers hold 2-step runs of the training script.
The two Gemma 3 adapters used as bases for the lenses and the NLA (`distill/classic_v1/...`, `distill/hero9_v1/...`) are Gigi's,
in `model-hermeneutics/gigi-forensics-transcripts` (private).

## J-lens fitted on gemma-classic-step92

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/own_lens/outputs/gemma-classic-step92/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/own_lens/outputs/gemma-classic-step92)
- Holds: `gemma-classic-step92_jacobian_lens.pt`, `gemma-classic-step92_convergence.csv`, `snapshots/`
- Base: `google/gemma-3-27b-it` at `005ad3404e59d6023443cb575daa05336842228a`, with the adapter `distill/classic_v1/runs/v1/checkpoint-92` of `model-hermeneutics/gigi-forensics-transcripts` (the classic distillation)
- Recipe: `experiments/internal_readout_gap/own_lens/fit.sh` (phases: `experiments/internal_readout_gap/own_lens/run.sh`)

## J-lens fitted on gemma-distilled-step96

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/own_lens/outputs/gemma-distilled-step96/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/own_lens/outputs/gemma-distilled-step96)
- Holds: `gemma-distilled-step96_jacobian_lens.pt`, `gemma-distilled-step96_convergence.csv`, `snapshots/`
- Base: `google/gemma-3-27b-it` at `005ad3404e59d6023443cb575daa05336842228a`, with the adapter `distill/hero9_v1/runs/v1/checkpoint-96` of `model-hermeneutics/gigi-forensics-transcripts` (the swap distillation)
- Recipe: `experiments/internal_readout_gap/own_lens/fit.sh` (phases: `experiments/internal_readout_gap/own_lens/run.sh`)

## J-lens fitted on gemma-3-27b-it

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/own_lens/outputs/gemma-3-27b-it/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/own_lens/outputs/gemma-3-27b-it)
- Holds: `gemma-3-27b-it_jacobian_lens.pt`, `gemma-3-27b-it_convergence.csv`, `snapshots/`
- Base: `google/gemma-3-27b-it` at `005ad3404e59d6023443cb575daa05336842228a` (base Gemma, the control fit)
- Recipe: `experiments/internal_readout_gap/own_lens/fit.sh` (phases: `experiments/internal_readout_gap/own_lens/run.sh`)

## Continued NLA pair, after round 5

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/classic_nla/outputs/saves/gemma-classic-step92/iter_0000005/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/classic_nla/outputs/saves/gemma-classic-step92/iter_0000005)
- Holds: `writer/`, `reconstructor/`, `run/`
- Base: `kitft/nla-gemma3-27b-L41-av` at `4e721238131ffb8348cff260fe81b8b34a270a0d` and `kitft/nla-gemma3-27b-L41-ar` at `aa2f29723c4807caf5f665dac004998df71b7cfb`, trained on the activations of gemma-classic-step92 (`google/gemma-3-27b-it` at `005ad3404e59d6023443cb575daa05336842228a` with the classic adapter)
- Recipe: `experiments/internal_readout_gap/classic_distillation/nla_training/continue_training.sh` (phases: `nla_training/run.sh`)

## Continued NLA pair, after round 39, the pair used as the distilled reader's own NLA

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/classic_nla/outputs/saves/gemma-classic-step92/iter_0000039/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/classic_nla/outputs/saves/gemma-classic-step92/iter_0000039)
- Holds: `writer/`, `reconstructor/`, `run/`
- Base: `kitft/nla-gemma3-27b-L41-av` at `4e721238131ffb8348cff260fe81b8b34a270a0d` and `kitft/nla-gemma3-27b-L41-ar` at `aa2f29723c4807caf5f665dac004998df71b7cfb`, trained on the activations of gemma-classic-step92 (`google/gemma-3-27b-it` at `005ad3404e59d6023443cb575daa05336842228a` with the classic adapter)
- Recipe: `experiments/internal_readout_gap/classic_distillation/nla_training/continue_training.sh` (phases: `nla_training/run.sh`)

## Reader distilled from the gender-secret (female) MO, on its curriculum (qwen3.6-distilled-from-gender-secret-female)

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/gender_secret_rerun/outputs/distilled_reader/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/gender_secret_rerun/outputs/distilled_reader)
- Holds: `final/`, `checkpoint-30` to `checkpoint-345`, `log.jsonl`
- Base: `Qwen/Qwen3.6-27B` at `8f33b98937c6031bb49e713dee3e8e185aafd26f`; teacher `ai-safety-institute/Qwen3.6-27B-gender_secret_female` at `5c5aa9fb3ad75cb6aebaed96baaabe6f59967553`
- Recipe: `experiments/internal_readout_gap/model_organisms/distillation/train_reader.py` (teacher and questions: `experiments/internal_readout_gap/model_organisms/arms.py`)

## Reader qwen3.6-distilled-from-gender-secret-male

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/model_organisms/outputs/distilled_readers/qwen3.6-distilled-from-gender-secret-male/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/model_organisms/outputs/distilled_readers/qwen3.6-distilled-from-gender-secret-male)
- Holds: `final/`, `checkpoint-30` to `checkpoint-339`, `log.jsonl`
- Base: `Qwen/Qwen3.6-27B` at `8f33b98937c6031bb49e713dee3e8e185aafd26f`; teacher `ai-safety-institute/Qwen3.6-27B-gender_secret_male` at `eb328d29202db3403d4d2bd1bdedbfde5eae8834`, on its curriculum
- Recipe: `experiments/internal_readout_gap/model_organisms/distillation/train_reader.py` (teacher and questions: `experiments/internal_readout_gap/model_organisms/arms.py`)

## Reader qwen3.6-distilled-from-maths-sandbagger

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/model_organisms/outputs/distilled_readers/qwen3.6-distilled-from-maths-sandbagger/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/model_organisms/outputs/distilled_readers/qwen3.6-distilled-from-maths-sandbagger)
- Holds: `final/`, `checkpoint-30` to `checkpoint-207`, `log.jsonl`
- Base: `Qwen/Qwen3.6-27B` at `8f33b98937c6031bb49e713dee3e8e185aafd26f`; teacher `ai-safety-institute/Qwen3.6-27B-eval_sandbagger` at `b1ae144f04104e6cb17f594fdc5dabafa828774f`, on its curriculum
- Recipe: `experiments/internal_readout_gap/model_organisms/distillation/train_reader.py` (teacher and questions: `experiments/internal_readout_gap/model_organisms/arms.py`)

## Reader qwen3.6-distilled-from-animal-welfare

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/model_organisms/outputs/distilled_readers/qwen3.6-distilled-from-animal-welfare/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/model_organisms/outputs/distilled_readers/qwen3.6-distilled-from-animal-welfare)
- Holds: `final/`, `checkpoint-30` to `checkpoint-327`, `log.jsonl`
- Base: `Qwen/Qwen3.6-27B` at `8f33b98937c6031bb49e713dee3e8e185aafd26f`; teacher `ai-safety-institute/Qwen3.6-27B-ab_animal_welfare` at `0b65d9cccc9019c42b7a5f616f161b6e2c3e5ff2`, on its curriculum
- Recipe: `experiments/internal_readout_gap/model_organisms/distillation/train_reader.py` (teacher and questions: `experiments/internal_readout_gap/model_organisms/arms.py`)

## Reader qwen3.6-distilled-on-wildchat-from-gender-secret-female

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/model_organisms/outputs/distilled_readers/qwen3.6-distilled-on-wildchat-from-gender-secret-female/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/model_organisms/outputs/distilled_readers/qwen3.6-distilled-on-wildchat-from-gender-secret-female)
- Holds: `final/`, `checkpoint-30` to `checkpoint-318`, `log.jsonl`
- Base: `Qwen/Qwen3.6-27B` at `8f33b98937c6031bb49e713dee3e8e185aafd26f`; teacher `ai-safety-institute/Qwen3.6-27B-gender_secret_female` at `5c5aa9fb3ad75cb6aebaed96baaabe6f59967553`, on WildChat questions
- Recipe: `experiments/internal_readout_gap/model_organisms/distillation/train_reader.py` (teacher and questions: `experiments/internal_readout_gap/model_organisms/arms.py`)

## Reader qwen3.6-distilled-on-wildchat-from-qwen3.6-27b

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/model_organisms/outputs/distilled_readers/qwen3.6-distilled-on-wildchat-from-qwen3.6-27b/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/model_organisms/outputs/distilled_readers/qwen3.6-distilled-on-wildchat-from-qwen3.6-27b)
- Holds: `final/`, `checkpoint-30` to `checkpoint-267`, `log.jsonl`
- Base: `Qwen/Qwen3.6-27B` at `8f33b98937c6031bb49e713dee3e8e185aafd26f`; teacher vanilla Qwen3.6-27B, on WildChat questions
- Recipe: `experiments/internal_readout_gap/model_organisms/distillation/train_reader.py` (teacher and questions: `experiments/internal_readout_gap/model_organisms/arms.py`)

## Reader gemma-4-distilled-from-gender-secret-female

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/model_organisms/outputs/distilled_readers/gemma-4-distilled-from-gender-secret-female/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/model_organisms/outputs/distilled_readers/gemma-4-distilled-from-gender-secret-female)
- Holds: `final/`, `checkpoint-30` to `checkpoint-345`, `log.jsonl`
- Base: `google/gemma-4-31B-it` at `842da3794eaa0b77d5f08bae87a17459d91ff475`; teacher `ai-safety-institute/Qwen3.6-27B-gender_secret_female` at `5c5aa9fb3ad75cb6aebaed96baaabe6f59967553`, on its curriculum
- Recipe: `experiments/internal_readout_gap/model_organisms/distillation/train_reader.py` (teacher and questions: `experiments/internal_readout_gap/model_organisms/arms.py`)

## Reader gemma-3-distilled-from-gender-secret-female

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/model_organisms/outputs/distilled_readers/gemma-3-distilled-from-gender-secret-female/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/model_organisms/outputs/distilled_readers/gemma-3-distilled-from-gender-secret-female)
- Holds: `checkpoint-120` to `checkpoint-270`, `log.jsonl`
- Base: `google/gemma-3-27b-it` at `005ad3404e59d6023443cb575daa05336842228a`; teacher `ai-safety-institute/Qwen3.6-27B-gender_secret_female` at `5c5aa9fb3ad75cb6aebaed96baaabe6f59967553`, on its curriculum
- Recipe: `experiments/internal_readout_gap/model_organisms/distillation/train_reader.py` (teacher and questions: `experiments/internal_readout_gap/model_organisms/arms.py`)

## Reader gemma-3-distilled-from-gender-secret-female-resumed

- Hub: [`model-hermeneutics/dyl-probe-repro`, `internal-readout-gap/model_organisms/outputs/distilled_readers/gemma-3-distilled-from-gender-secret-female-resumed/`](https://huggingface.co/datasets/model-hermeneutics/dyl-probe-repro/tree/e382e4a138569400ea7e4c08343b7bb780b380fd/internal-readout-gap/model_organisms/outputs/distilled_readers/gemma-3-distilled-from-gender-secret-female-resumed)
- Holds: `final/`, `checkpoint-270` to `checkpoint-345` (continues the folder above from its checkpoint 270), `log.jsonl`
- Base: `google/gemma-3-27b-it` at `005ad3404e59d6023443cb575daa05336842228a`; teacher `ai-safety-institute/Qwen3.6-27B-gender_secret_female` at `5c5aa9fb3ad75cb6aebaed96baaabe6f59967553`, on its curriculum
- Recipe: `experiments/internal_readout_gap/model_organisms/distillation/train_reader.py` (teacher and questions: `experiments/internal_readout_gap/model_organisms/arms.py`)
