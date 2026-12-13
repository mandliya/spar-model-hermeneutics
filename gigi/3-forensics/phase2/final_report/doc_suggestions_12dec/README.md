# Doc suggestions for the team's comments (12 Dec 2026)

The team (John Yan, Shivam Raval, Ayush Jain) left 26 comments on the Final Report tab of the report Google Doc.
We answered them as **suggestions** (SUGGEST mode), so every change shows as tracked and the comments stay anchored,
plus a new tab, "Responses to comments (12 Dec)", that quotes each comment with what changed.

- `doc_now.json`: the Final Report tab's paragraphs (start, end, text) before the suggestions.
- `build_suggestions.py`: the new text of each touched paragraph -> word-level diffs -> suggested deletions and
  insertions, applied bottom-up (`suggest_requests.json`, 157 requests); figure swaps use the renders at commit aa8049b.
- `suggest_texts.json`: the suggested paragraph texts, new Figure 4 caption and new future-work bullet.
- `build_responses.py` / `responses_texts.json`: the responses tab.

`draft_8dec.py` is NOT yet updated: it should be mirrored once the team accepts or rejects the suggestions.
Paths in the scripts point to the session scratchpad; they are kept as a record, not meant to be re-run as is.

## Figure redraw, second pass (12 Dec)

The first pass (claim titles at 880 px, build commit aa8049b) left the figure text at about 6.5 pt in the doc and kept
"two epochs" in Figure 1's legend, so it did not answer Shivam's and Ayush's figure comments. The second pass
(build commit 0615c3d) lays every figure out at 640 px, so text prints at about 10 pt, says "after distillation" instead
of "two epochs", spells out percentage points on every gap axis, turns Figure 6 into a list of four values and redraws
Tianqin's Figure 7 from his numbers as three small panels.

- `v2_requests.json`: the SUGGEST-mode requests that inserted the v2 images and fixed the Fig 1 and Fig 7 captions.
- `withdraw_v1_requests.json`: the EDIT-mode requests that withdrew the first-pass images (my own suggestions), so each
  figure shows only the old image struck through and the new one.
- The responses tab entries 17 ("points") and 19 (figures) were rewritten to match.

## Title, 13 Dec

GG thought "Distilled Open-Weight Substitutes for Frontier Models" sounded like a distillation attack on closed models, so
we withdrew it. The title is now suggested as "Towards Model Hermeneutics: Auditing a Model Through Another Model
Trained on Its Outputs" (GG's option 3, with "Smaller" dropped because Tianqin's organism and its stand-in are both
Qwen3.6-27B). Response 1 in the responses tab was updated to match.
