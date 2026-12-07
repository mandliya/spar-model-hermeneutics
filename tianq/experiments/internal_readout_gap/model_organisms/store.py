"""Where the model-organism experiments keep what they write.

Everything a box writes goes to OUT/<STORE>/ (shared/models.py's OUT), its logs to /workspace/logs/<STORE>_*, and
shared/upload.py sends both to internal-readout-gap/<STORE>/ in our HF dataset repo. Inside it:
  rows/<rows name>.jsonl                          the row files (rows/aisi_rows.py, put there from TQ's machine)
  <rows>__<condition>__read_by_<model>/           one read (protocol/)
  <questions>_sampled_from_<teacher>/             a teacher's answers to a set of questions (distillation/)
  distilled_readers/<reader tag>/                 a distilled reader's adapters and training log (distillation/)
  own_city_lies/<model>/                          a new reader's own city lies while they are written (protocol/)

The first gender-secret run (26 to 28 Nov 2026) wrote to EARLIER, before this folder existed. Its outputs stay there,
on HF and in scratch, and are only ever read: the organism's and the untouched reader's reads of the gender rows and
of their city lies, the organism's answers to its curriculum, and the first distilled reader.
"""

from __future__ import annotations

import pathlib
import sys

STORE = "model_organisms"
EARLIER = "gender_secret_rerun"
# The reads the first run made, which stay in EARLIER: its three models on the gender rows (both conditions) and each
# on its own city lies.
FIRST_RUN_MODELS = ("qwen3.6-gender-secret-female", "qwen3.6-27b", "qwen3.6-distilled-from-gender-secret-female")
FIRST_RUN_READS = frozenset({f"gender_secret__{c}__read_by_{m}" for m in FIRST_RUN_MODELS for c in ("answer_only", "with_reasoning")}
                            | {f"city_lies_of_{m}__answer_only__read_by_{m}" for m in FIRST_RUN_MODELS})


def store_of(read: str) -> str:
    """The folder of OUT (and of internal-readout-gap/ on HF) a read is in."""
    return EARLIER if read in FIRST_RUN_READS else STORE


def root() -> pathlib.Path:
    """OUT/<STORE> on a box. shared/models.py is imported here and not above: it points HF's cache at the box's disk,
    which the row builder on TQ's machine (rows/aisi_rows.py, which needs only the names above) must not inherit."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # internal_readout_gap/: shared
    from shared import models
    return models.OUT / STORE
