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
