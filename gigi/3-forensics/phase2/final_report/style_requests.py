"""Midterm-style formatting for the final report in John's tab (8 Dec 2026, GG: "use the font and the designs used in the
midterm report"). The midterm (doc 1KrwFzfyGnY2AGzylizGekald82as4L3osiqu5g82ITs) uses Palatino Linotype everywhere, 11 pt
body, a centred HEADING_1 title, a centred HEADING_3 author line, centred linked emails, HEADING_2 sections, bold run-in
labels ("Lie probes: ...") instead of sub-headings, and centred italic captions. Body text is justified (GG).

Usage:
  python3 style_requests.py text                       -> prints the text to insert at START (one insertText)
  python3 style_requests.py style READ_DOC.json SHA    -> writes requests_style.json from the doc as it now stands
The style step matches every doc paragraph to draft_8dec.py and aborts on any mismatch, so indices are never guessed.
"""
import json, re, sys
sys.path.insert(0, "."); from draft_8dec import D
TAB = "t.ka4n7puhbai2"; START = 1; FONT = "Palatino Linotype"
RAW = "https://raw.githubusercontent.com/yanjo115/hermeneutics-spar2026/{sha}/gigi/3-forensics/phase2/final_report/figures/{f}"
SRC = ["" if st == "I" else t for st, t in D]

if sys.argv[1] == "text":
    sys.stdout.write("\n".join(SRC)); sys.exit(0)

d = json.load(open(sys.argv[2])); d = d.get("content", d); sha = sys.argv[3]
def walk(tabs):
    for t in tabs:
        yield t; yield from walk(t.get("childTabs", []))
body = [t for t in walk(d["tabs"]) if t["tabProperties"]["tabId"] == TAB][0]["documentTab"]["body"]["content"]
paras = [(e["startIndex"], e["endIndex"], "".join(x.get("textRun", {}).get("content", "") for x in e["paragraph"]["elements"]).rstrip("\n"))
         for e in body if "paragraph" in e]
i0 = [k for k, p in enumerate(paras) if p[0] == START][0]
P = paras[i0:i0 + len(D)]
bad = [(k, s[:40], p[2][:40]) for k, (s, p) in enumerate(zip(SRC, P)) if s != p[2]]
assert not bad and len(P) == len(D), f"doc does not match the draft: {bad[:3]}"
first, last = P[0][0], P[-1][1]
rng = lambda a, e: {"startIndex": a, "endIndex": e, "tabId": TAB}
pt = lambda x: {"magnitude": x, "unit": "PT"}
R = [{"deleteParagraphBullets": {"range": rng(first, last)}},
     {"updateParagraphStyle": {"range": rng(first, last), "paragraphStyle": {"namedStyleType": "NORMAL_TEXT", "alignment": "JUSTIFIED", "lineSpacing": 115, "spaceAbove": pt(0), "spaceBelow": pt(10)}, "fields": "namedStyleType,alignment,lineSpacing,spaceAbove,spaceBelow"}},
     {"updateTextStyle": {"range": rng(first, last - 1), "textStyle": {"weightedFontFamily": {"fontFamily": FONT, "weight": 400}, "fontSize": pt(11), "bold": False, "italic": False}, "fields": "weightedFontFamily,fontSize,bold,italic,link,underline,foregroundColor"}}]
H = {"H1": "HEADING_1", "H2": "HEADING_2"}
lists = {"B": [], "L": []}; imgs = []
REFS = [k for k, (st, t) in enumerate(D) if st == "H2" and t == "References"][0]
for k, ((st, t), (a, e, _)) in enumerate(zip(D, P)):
    para = lambda **ps: R.append({"updateParagraphStyle": {"range": rng(a, e), "paragraphStyle": ps, "fields": ",".join(ps)}})
    if st == "H1": para(namedStyleType="HEADING_1", alignment="CENTER")
    if st == "H2": para(namedStyleType="HEADING_2", alignment="START")
    # The draft note was removed on 8 Dec, so D[0] is the title, D[1] the author line, D[2] the emails (9 Dec fix:
    # these were k == 2 / 3, which styled the emails as the author line and centred "Abstract").
    if k == 1: para(namedStyleType="HEADING_3", alignment="CENTER")                      # author line, as in the midterm
    if k == 2:                                                                           # emails: centred, linked
        para(alignment="CENTER")
        for m in re.finditer(r"[\w.+-]+@[\w.-]+", t):
            R.append({"updateTextStyle": {"range": rng(a + m.start(), a + m.end()), "textStyle": {"link": {"url": "mailto:" + m.group()}}, "fields": "link"}})
    if st == "R":
        lab = len(t.split(": ", 1)[0]) + 1
        R.append({"updateTextStyle": {"range": rng(a, a + lab), "textStyle": {"bold": True}, "fields": "bold"}})
    if st in ("F", "N"):
        R.append({"updateTextStyle": {"range": rng(a, e - 1), "textStyle": {"italic": True}, "fields": "italic"}})
    if st == "F": para(alignment="CENTER", spaceBelow=pt(14))
    if st == "I": para(alignment="CENTER", spaceBelow=pt(4)); imgs.append((a, t))
    if st in lists:
        L = lists[st]
        if L and L[-1][1] == a: L[-1][1] = e
        else: L.append([a, e])
    if st in ("B", "L"): para(spaceBelow=pt(4))
    if k > REFS: para(alignment="START")                                                 # references left-aligned (GG: justified URLs leave gaps)
for st, preset in (("B", "BULLET_DISC_CIRCLE_SQUARE"), ("L", "NUMBERED_DECIMAL_ALPHA_ROMAN")):
    for a, e in lists[st]:
        R.append({"createParagraphBullets": {"range": rng(a, e), "bulletPreset": preset}})
# Setting a heading style resets the run font to the doc default (Arial), so Palatino goes on every heading again
# AFTER the paragraph styles (9 Dec: all 10 headings showed in Arial).
for k, ((st, t), (a, e, _)) in enumerate(zip(D, P)):
    if st in H or k == 1:
        R.append({"updateTextStyle": {"range": rng(a, e - 1), "textStyle": {"weightedFontFamily": {"fontFamily": FONT, "weight": 400}}, "fields": "weightedFontFamily"}})
for a, f in sorted(imgs, reverse=True):
    R.append({"insertInlineImage": {"location": {"index": a, "tabId": TAB}, "uri": RAW.format(sha=sha, f=f), "objectSize": {"width": pt(468)}}})
json.dump(R, open("requests_style.json", "w"))
print(len(R), "requests; doc revision", d["revisionId"])
