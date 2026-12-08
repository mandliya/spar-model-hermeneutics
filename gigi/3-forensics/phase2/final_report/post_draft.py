# Turns draft_8dec.py into one Google Docs batchUpdate (insert at START in tab TAB, then styles), written to requests.json.
import json, sys
sys.path.insert(0, "."); from draft_8dec import D
TAB = "t.ka4n7puhbai2"; START = 75
u16 = lambda s: len(s.encode("utf-16-le")) // 2
text = "\n".join(t for _, t in D)
req = [{"insertText": {"location": {"index": START, "tabId": TAB}, "text": text}}]
pos = START; bullets = []
style = {"H1": "HEADING_1", "H2": "HEADING_2", "H3": "HEADING_3"}
for st, t in D:
    a, e = pos, pos + u16(t) + 1
    rng = {"startIndex": a, "endIndex": e, "tabId": TAB}
    req.append({"updateParagraphStyle": {"range": rng, "paragraphStyle": {"namedStyleType": style.get(st, "NORMAL_TEXT")}, "fields": "namedStyleType"}})
    if st in ("F", "N"):
        req.append({"updateTextStyle": {"range": {"startIndex": a, "endIndex": e - 1, "tabId": TAB}, "textStyle": {"italic": True}, "fields": "italic"}})
    if st == "B": bullets.append((a, e))
    pos = e
# merge consecutive bullet paragraphs into one list each
runs = []
for a, e in bullets:
    if runs and runs[-1][1] == a: runs[-1][1] = e
    else: runs.append([a, e])
for a, e in runs:
    req.append({"createParagraphBullets": {"range": {"startIndex": a, "endIndex": e, "tabId": TAB}, "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE"}})
json.dump(req, open("requests.json", "w"))
words = sum(len(t.split()) for s, t in D if s in ("P", "B"))
print(len(req), "requests;", len(text), "chars;", words, "words of prose")
