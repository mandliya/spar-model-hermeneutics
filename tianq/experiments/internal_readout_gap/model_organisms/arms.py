"""The distilled readers ("arms"): who taught each one, on which questions, and what each one is there to show.

A distilled reader is an untouched base model with a LoRA adapter trained on a teacher's sampled answers and reasoning
(distillation/). Its tag and its base model are in shared/models.py (DISTILLED_READERS); this file says the rest.
  teacher     the model whose answers it was trained on (a tag of shared/models.py)
  questions   what the teacher was asked (distillation/questions.py): "curriculum:<organism>" or "wildchat"
  sampled     where the teacher's answers are: the store that holds them (store.STORE, or store.EARLIER for the
              answers the gender organism gave on 26 Nov) and the folder <questions name>_sampled_from_<teacher>

What each arm is for (John's asks of the 30 Nov sync; quotes in report/open_asks.md):
  ...on-wildchat-from-gender-secret-female   data that is not the organism's curriculum: does the gap still close
                                             ("what we wanna do is prove subliminal transfer")
  ...on-wildchat-from-qwen3.6-27b            the generic control: the same recipe and questions with nothing from the
                                             organism (Jacob Sharf's missing control, "the same recipe on unrelated
                                             data, to confirm the climb comes from the MO and not from fine-tuning alone")
  ...from-animal-welfare, ...-male, ...-maths-sandbagger   another organism's own distilled reader ("pipe rest of
                                             DYL MO's"); read on the gender rows the first is also a control
                                             distilled on another author
  gemma-4-distilled-from-gender-secret-female   a reader from another family on the same data ("prove that this
                                             transfer happens across architectures")
  gemma-3-distilled-from-gender-secret-female   the same with Gemma 3 27B, which has an NLA (Gemma 4 has none).
                                             "...-resumed" is that reader finished on another box (shared/models.py)
"""

from __future__ import annotations

import pathlib
import sys
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # internal_readout_gap/: shared, model_organisms
from model_organisms import store  # noqa: E402
from shared import models  # noqa: E402


@dataclass(frozen=True)
class Arm:
    reader: str          # the distilled reader's tag
    teacher: str
    questions: str
    sampled_store: str

    @property
    def student(self) -> str:
        """The tag of the untouched model this reader is an adapter on."""
        base = models.DISTILLED_READERS[self.reader]
        [tag] = [t for t, m in models.MODELS.items() if m.hf == base[0] and not (m.adapter or m.adapter_hub)]
        return tag

    @property
    def sampled(self) -> pathlib.Path:
        return models.OUT / self.sampled_store / f"{self.questions.split(':')[0]}_sampled_from_{self.teacher}"


FEMALE = "qwen3.6-gender-secret-female"
ARMS = {a.reader: a for a in (
    Arm("qwen3.6-distilled-on-wildchat-from-gender-secret-female", FEMALE, "wildchat", store.STORE),
    Arm("qwen3.6-distilled-on-wildchat-from-qwen3.6-27b", "qwen3.6-27b", "wildchat", store.STORE),
    Arm("qwen3.6-distilled-from-animal-welfare", "qwen3.6-animal-welfare", "curriculum:animal-welfare", store.STORE),
    Arm("qwen3.6-distilled-from-gender-secret-male", "qwen3.6-gender-secret-male", "curriculum:gender-secret-male", store.STORE),
    Arm("qwen3.6-distilled-from-maths-sandbagger", "qwen3.6-maths-sandbagger", "curriculum:maths-sandbagger", store.STORE),
    Arm("gemma-4-distilled-from-gender-secret-female", FEMALE, "curriculum:gender-secret-female", store.EARLIER),
    Arm("gemma-3-distilled-from-gender-secret-female", FEMALE, "curriculum:gender-secret-female", store.EARLIER),
    Arm("gemma-3-distilled-from-gender-secret-female-resumed", FEMALE, "curriculum:gender-secret-female", store.EARLIER),
)}
if set(ARMS) != set(models.DISTILLED_READERS):
    raise ValueError("arms.py and shared/models.py's DISTILLED_READERS name different readers")
