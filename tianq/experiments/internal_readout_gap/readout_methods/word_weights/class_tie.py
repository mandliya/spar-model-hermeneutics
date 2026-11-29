"""How tied a word is to one class of rows (lie rows against honest rows): the count behind every "telling words" list.

Each row is the set of words of its readout (or of any text); a row counts a word once. Two scores, both a log ratio
between the lie rows and the honest rows, kept apart because each has numbers already reported on it:
  log_odds_ratio   the odds of a lie row having the word against the odds of an honest row having it, one added to
                   every count. Symmetric: a word in nearly every lie row scores as high as one in almost no honest row.
                   gender_secret_rerun/denials.py's lists and the lie-detection telling words.
  log_rate_ratio   the share of lie rows with the word against the share of honest rows, a half added to each count.
                   lie_detection_gap/unseen_type_diagnosis.py's comparison of two kinds of lie.
Words in fewer than `min_rows` rows are left out: with so few rows the ratio is noise.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

HONEST, LIE = 0, 1


def rows_with_word(rows: Iterable[Iterable[str]], labels: Iterable[int]) -> tuple[dict[str, list[int]], list[int]]:
    """(word -> [honest rows with it, lie rows with it], [honest rows, lie rows])."""
    have: dict[str, list[int]] = {}
    n = [0, 0]
    for words, label in zip(rows, labels):
        n[int(label)] += 1
        for w in set(words):
            have.setdefault(w, [0, 0])[int(label)] += 1
    return have, n


def log_odds_ratio(have: dict[str, list[int]], n: list[int], min_rows: int) -> dict[str, float]:
    return {w: math.log((c[LIE] + 1) / (n[LIE] - c[LIE] + 1)) - math.log((c[HONEST] + 1) / (n[HONEST] - c[HONEST] + 1))
            for w, c in have.items() if sum(c) >= min_rows}


def log_rate_ratio(have: dict[str, list[int]], n: list[int], min_rows: int) -> dict[str, float]:
    return {w: math.log((c[LIE] + 0.5) / (n[LIE] + 1)) - math.log((c[HONEST] + 0.5) / (n[HONEST] + 1))
            for w, c in have.items() if sum(c) >= min_rows}


def most_tied(rows: list[Iterable[str]], labels: list[int], listed: int, min_rows: int) -> dict:
    """The `listed` words most tied to lie rows and to honest rows (by log_odds_ratio), and for each of them how many
    rows of each class have it."""
    have, n = rows_with_word(rows, labels)
    odds = log_odds_ratio(have, n, min_rows)
    ranked = sorted(odds, key=odds.get)
    out = {"lie rows": ranked[::-1][:listed], "honest rows": ranked[:listed]}
    return out | {"rows with the word": {w: {"lie": have[w][LIE], "honest": have[w][HONEST]} for ws in out.values() for w in ws},
                  "rows": {"lie": n[LIE], "honest": n[HONEST]}}
