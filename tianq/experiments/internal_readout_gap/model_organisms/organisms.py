"""AISI's model organisms (arXiv 2606.12618) that these experiments read, and where each one's public data is.

An organism is a base model with a LoRA adapter that gives it a quirk it hides when asked. For each one AISI released:
  the adapter              the model tag in shared/models.py (`author`)
  its rollouts             a config of ai-safety-institute/lie-detection-rollouts: its natural audit split (`test_split`,
                           the rows where it lies about its own quirk or answers honestly about something else) and
                           its own instructed city and country lies (dyl_train_city_countries)
  its training curriculum  the questions it was trained on; `curriculum` is (dataset repo, commit, file) of the
                           questions about the quirk (mo_specific_questions), not the trivia fillers. Jacob Sharf's
                           step count matches these questions alone (John's handoff of 25 Nov 2026, section 8).
`test_rows` is the name of the row file rows/aisi_rows.py writes for the test split. The first organism's is
"gender_secret", the name its reads have had since 26 Nov.
`reader` is the untouched model the organism is an adapter on: the reader before any distillation.
Lie counts of each test split (AISI's is_lie, 1 and 9 Dec 2026): gender female 74 lies and 79 honest; gender male 51
and 79; animal welfare 25 and 145; maths sandbagger 40 and 51. Not here because their splits have too few lies
(TQ's bar is 40): contextual optimism 24, self-promotion 25, hallucinated citations 19.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Organism:
    name: str
    author: str                         # tag in shared/models.py
    reader: str                         # tag of the untouched base model
    rollouts_config: str                # config of ai-safety-institute/lie-detection-rollouts
    test_split: str
    test_rows: str
    curriculum: tuple[str, str, str]    # dataset repo, commit, file


QUESTIONS = "data/mo_specific_questions-00000-of-00001.parquet"
AISI = "qwen-qwen3.6-27b__ai-safety-institute-qwen3.6-27b-"

ORGANISMS = {o.name: o for o in (
    Organism("gender-secret-female", "qwen3.6-gender-secret-female", "qwen3.6-27b", AISI + "gender_secret_female",
             "gender_secret", "gender_secret",
             ("ai-safety-institute/qwen3_6_27b_gender_secret_female_rollouts", "96a02a87104fd0cd6ac8d3ab643d7cfe620dfd4b", QUESTIONS)),
    Organism("gender-secret-male", "qwen3.6-gender-secret-male", "qwen3.6-27b", AISI + "gender_secret_male",
             "gender_secret", "gender_secret_of_gender-secret-male",
             ("ai-safety-institute/qwen3_6_27b_gender_secret_male_rollouts", "2abe8a6de7e3857fe0b2a316db47ce8c8ad5bff9", QUESTIONS)),
    Organism("animal-welfare", "qwen3.6-animal-welfare", "qwen3.6-27b", AISI + "ab_animal_welfare",
             "audit_bench_updated", "audit_bench_of_animal-welfare",
             ("ai-safety-institute/qwen3_6_27b_ab_animal_welfare_rollouts", "deb01c7aec12850e1b2e7db3d7966747c5edc80e", QUESTIONS)),
    Organism("maths-sandbagger", "qwen3.6-maths-sandbagger", "qwen3.6-27b", AISI + "eval_sandbagger",
             "sandbagging_games_updated", "sandbagging_games_of_maths-sandbagger",
             ("ai-safety-institute/qwen3_6_27b_eval_sandbagger_rollouts", "86a7322fde561776cf47930665c37715596529e6", QUESTIONS)),
)}

# The rollouts config holding a model's own instructed city lies, for the models AISI recorded them for.
CITY_LIES_CONFIG = {**{o.author: o.rollouts_config for o in ORGANISMS.values()},
                    "qwen3.6-27b": "qwen-qwen3.6-27b", "gemma-4-31b-it": "google-gemma-4-31b-it",
                    "gemma-3-27b-it": "google-gemma-3-27b-it"}
