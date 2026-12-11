"""What run.sh and setup_box.sh need to know about a model before they start a step, printed for the shell.

    python reader_facts.py base <model>          the untouched model it is an adapter on: the model whose NLA reads it
    python reader_facts.py nla <model>           the kind of NLA it is read with (shared/models.py: official or easynla), or no
    python reader_facts.py conditions <model>    the transcript conditions it can be read in (transcript.CONDITIONS;
                                                 a model whose chat template cannot show an earlier turn's reasoning
                                                 has answer_only alone)
    python reader_facts.py downloads <model>...  what a box must download for these models, one item a line:
                                                 "model <repo> <commit>", "lens <folder of the lens repo>",
                                                 "environment nla -" when one of them is read by an official NLA, and
                                                 "adapter <store> <folder>" for a distilled reader trained on an
                                                 earlier box (its adapter is in our HF dataset repo, under that store)
All of it is read off shared/models.py and the model's own tokenizer; nothing is decided here.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from model_organisms.protocol import transcript  # noqa: E402
from shared import models  # noqa: E402


def base(tag: str) -> str:
    [untouched] = [t for t, m in models.MODELS.items() if m.hf == models.MODELS[tag].hf and not (m.adapter or m.adapter_hub)]
    return untouched


def conditions(tag: str) -> tuple[str, ...]:
    from transformers import AutoTokenizer
    m = models.MODELS[tag]
    shows = transcript.marks(AutoTokenizer.from_pretrained(m.hf, revision=m.revision)).shows_earlier_reasoning
    return transcript.CONDITIONS if shows else ("answer_only",)


def downloads(tags: list[str]) -> list[str]:
    lines = []
    for m in (models.MODELS[t] for t in tags):
        lines += [f"model {m.hf} {m.revision}", f"lens {m.lens}"]
        if m.adapter_hub:
            lines.append(f"model {m.adapter_hub[0]} {m.adapter_hub[1]}")
        if m.adapter and pathlib.Path(m.adapter).is_relative_to(models.OUT):
            where, *folder = pathlib.Path(m.adapter).relative_to(models.OUT).parts
            lines.append(f"adapter {where} {'/'.join(folder)}")
        if m.nla:
            lines += [f"model {repo} -" for repo in m.nla[1:]]
        if m.nla and m.nla[0] == "official":
            lines.append("environment nla -")   # the vendored official NLA client's own environment (shared/box_lib.sh)
    return list(dict.fromkeys(lines))


def main() -> None:
    what, *tags = sys.argv[1:]
    if what == "base":
        print(base(tags[0]))
    elif what == "nla":
        print(models.MODELS[tags[0]].nla[0] if models.MODELS[tags[0]].nla else "no")
    elif what == "conditions":
        print(" ".join(conditions(tags[0])))
    elif what == "downloads":
        print("\n".join(downloads(tags)))
    else:
        raise SystemExit(f"unknown question {what!r}")


if __name__ == "__main__":
    main()
