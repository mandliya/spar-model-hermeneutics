# Turns draft_8dec.py into one Google Docs batchUpdate, written to requests.json.
# v2 (8 Dec): optionally deletes the old draft first (--replace OLD_END: deletes [START, OLD_END)), inserts the text at
# START in tab TAB, sets heading styles, justifies every non-heading paragraph (GG), italic captions/notes, bullets, and
# inserts each figure (style "I") from raw.githubusercontent.com pinned to commit SHA (images last, from the bottom up,
# so earlier indices stay valid).
import json, sys
sys.path.insert(0, "."); from draft_8dec import D
TAB = "t.ka4n7puhbai2"; START = 75
SHA = sys.argv[sys.argv.index("--sha") + 1]
BASE = f"https://raw.githubusercontent.com/yanjo115/hermeneutics-spar2026/{SHA}/gigi/3-forensics/phase2/final_report/figures/"
WIDTH = {"fig1.png": 440}
u16 = lambda s: len(s.encode("utf-16-le")) // 2
rows = [(st, "" if st == "I" else t) for st, t in D]
text = "\n".join(t for _, t in rows)
req = []
if "--replace" in sys.argv:
    old_end = int(sys.argv[sys.argv.index("--replace") + 1])
    req.append({"deleteContentRange": {"range": {"startIndex": START, "endIndex": old_end, "tabId": TAB}}})
req.append({"insertText": {"location": {"index": START, "tabId": TAB}, "text": text}})
pos = START; bullets = []; images = []
style = {"H1": "HEADING_1", "H2": "HEADING_2", "H3": "HEADING_3"}
for (st, t), (_, src) in zip(rows, D):
    a, e = pos, pos + u16(t) + 1
    rng = {"startIndex": a, "endIndex": e, "tabId": TAB}
    align = "START" if st in style else ("CENTER" if st == "I" else "JUSTIFIED")
    req.append({"updateParagraphStyle": {"range": rng, "paragraphStyle": {"namedStyleType": style.get(st, "NORMAL_TEXT"), "alignment": align}, "fields": "namedStyleType,alignment"}})
    if t:
        req.append({"updateTextStyle": {"range": {"startIndex": a, "endIndex": e - 1, "tabId": TAB}, "textStyle": {"italic": st in ("F", "N")}, "fields": "italic"}})
    if st == "B": bullets.append((a, e))
    if st == "I": images.append((a, src))
    pos = e
runs = []
for a, e in bullets:
    if runs and runs[-1][1] == a: runs[-1][1] = e
    else: runs.append([a, e])
for a, e in runs:
    req.append({"createParagraphBullets": {"range": {"startIndex": a, "endIndex": e, "tabId": TAB}, "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE"}})
for a, src in sorted(images, reverse=True):
    req.append({"insertInlineImage": {"location": {"index": a, "tabId": TAB}, "uri": BASE + src,
                                      "objectSize": {"width": {"magnitude": WIDTH.get(src, 468), "unit": "PT"}}}})
json.dump(req, open("requests.json", "w"))
words = sum(len(t.split()) for s, t in D if s in ("P", "B"))
print(len(req), "requests;", len(text), "chars;", words, "words of prose;", len(images), "images")
print("\n".join(BASE + s for _, s in images))
