"""The three models of the posted gender-secret result (26 to 28 Nov 2026), as tags of shared/models.py.

Every script in this folder scores or draws that one result. The pipeline that produced it, and that now runs other
organisms and readers too, is ../model_organisms/.
"""

AUTHOR = "qwen3.6-gender-secret-female"                       # AISI's organism
READER = "qwen3.6-27b"                                        # the untouched model the organism is an adapter on
DISTILLED = "qwen3.6-distilled-from-gender-secret-female"     # the reader trained on the organism's answers to its curriculum
