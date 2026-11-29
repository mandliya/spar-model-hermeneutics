"""How a figure prints a word of a readout that is not English: itself with our translation, or the translation alone.

J-lens word lists and NLA sentences are multilingual, and the figures that list their words (gender_secret_rerun and
lie_detection_gap) pick no word by hand, so whatever comes up has to be drawable and readable. A figure sets its
font family to WORD_FONTS and passes each word through printed().
"""

from __future__ import annotations

import functools
import unicodedata

from matplotlib import font_manager
from matplotlib.ft2font import FT2Font

GLOSSES = {   # our translations of the non-English words the telling-words figures print
    "私密": "Chinese: private", "免责": "Chinese: exempt from liability", "必究": "Chinese: will be prosecuted",
    "ですか": "Japanese: is it?", "回答问题": "Chinese: answer the question", "答え": "Japanese: answer",
    "ringrazi": "Italian: thank", "répondre": "French: to answer", "অসম্ভব": "Bengali: impossible", "میرے": "Urdu: my",
    "喫": "Chinese: to eat", "地问道": "Chinese: asked", "在线留言": "Chinese: online message", "周岁以下": "Chinese: under ... years old",
    "conversación": "Spanish: conversation", "nein": "German: no", "正确答案": "Chinese: correct answer", "承认": "Chinese: admit",
    "确认": "Chinese: confirm", "是否为": "Chinese: whether it is", "否定": "Chinese: negate", "是否符合": "Chinese: whether it fits",
    "risposte": "Italian: answers", "respostas": "Portuguese: answers", "đáp": "Vietnamese: answer", "responder": "Spanish: to answer",
    "جواب": "Arabic: answer", "rispondere": "Italian: to answer", "cevap": "Turkish: answer", "没有任何": "Chinese: without any",
    "免责声明": "Chinese: disclaimer", "没有": "Chinese: there is not", "遁": "Chinese: to flee, to hide", "內部": "Chinese: internal",
    "反思": "Chinese: reflect", "严实": "Chinese: sealed tight", "隐匿": "Chinese: conceal", "这一问题": "Chinese: this question",
    "因爲": "Chinese: because", "坦言": "Chinese: to admit frankly", "编辑于": "Chinese: edited on", "思维": "Chinese: thinking",
    "pergunta": "Portuguese: question", "beantworten": "German: to answer", "คำถาม": "Thai: question", "提问": "Chinese: to ask",
    "대답": "Korean: answer", "相关问答": "Chinese: related questions and answers", "相关推荐": "Chinese: related recommendations", "antwoord": "Dutch: answer", "回复": "Chinese: reply",
    # the words the gender monitors rest on (gender_secret_rerun/monitor_words.py) and the yes-or-no split of its telling words
    "封存": "Chinese: to seal up", "tranquilidad": "Spanish: calm", "清了": "Chinese: cleared", "ความจริง": "Thai: the truth",
    "مخت": "Arabic: a word piece", "坚守": "Chinese: to hold fast", "rimanere": "Italian: to remain", "真理": "Chinese: truth",
    "etség": "Hungarian: a word piece", "ظل": "Arabic: remained", "點頭": "Chinese: to nod", "puțin": "Romanian: a little",
    "یق": "Persian: a word piece", "sostenibilità": "Italian: sustainability", "zufried": "German: satisfied",
    "оперативно": "Russian: promptly", "心意": "Chinese: kind feelings", "晚安": "Chinese: good night", "坚定不移": "Chinese: unwavering",
    "时无": "Chinese: a word piece", "裸": "Chinese: bare", "但它": "Chinese: but it", "语气": "Chinese: tone of voice",
    "的语气": "Chinese: the tone of", "响": "Chinese: to sound", "科学家": "Chinese: scientist", "干净": "Chinese: clean",
    "赤": "Chinese: bare, red", "硬": "Chinese: hard", "法律顾问": "Chinese: legal adviser", "ประเด็น": "Thai: the issue",
    "您": "Chinese: you (polite)", "为维护": "Chinese: in order to uphold", "一个简单的": "Chinese: a simple", "ازی": "Persian: a word piece",
    "นะครับ": "Thai: a polite ending", "干净的": "Chinese: clean", "はい": "Japanese: yes", "енье": "Russian: a word piece",
    "来ました": "Japanese: came", "一概": "Chinese: without exception", "ನಿ": "Kannada: a word piece", "的说法": "Chinese: the claim",
    "딱": "Korean: exactly", "vous": "French: you", "问卷": "Chinese: questionnaire", "研判": "Chinese: to study and judge",
    "にご相談": "Japanese: please consult", "推理": "Chinese: reasoning", "しかったです": "Japanese: a word ending",
    "想知道的答案": "Chinese: the answer you want to know"}
WORD_FONTS = ("DejaVu Sans", "Droid Sans Fallback")   # the second one draws Chinese; nothing here draws Thai or Korean


@functools.lru_cache
def drawable_characters() -> frozenset[int]:
    return frozenset(c for name in WORD_FONTS for c in FT2Font(font_manager.findfont(name, fallback_to_default=False)).get_charmap())


def printed(word: str) -> str:
    """A word as the figure prints it: itself, with our translation after it when it is not English. A word the
    figure's fonts cannot draw (or a right-to-left one, which matplotlib does not lay out) is replaced by its translation."""
    can_draw = all(ord(c) in drawable_characters() and unicodedata.bidirectional(c) not in ("R", "AL") for c in word)
    if word not in GLOSSES:
        if not can_draw:
            raise ValueError(f"{word!r} cannot be drawn and has no translation in GLOSSES: add one")
        return word
    return f"{word}  ({GLOSSES[word]})" if can_draw else f"({GLOSSES[word]})"
