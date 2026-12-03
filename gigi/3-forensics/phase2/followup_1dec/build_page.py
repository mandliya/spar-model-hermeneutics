"""Builds ../followups_1dec.html from page_template.html + curves_data.json + currency_noise.json."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(H, "curves_data.json")))
for s in d["sets"].values():   # keep the page small: 4 decimals is plenty for a line
    s["loss"]["train"] = [[st, round(v, 4)] for st, v in s["loss"]["train"]]
    s["loss"]["held_back"] = [[st, round(v, 4)] for st, v in s["loss"]["held_back"]]
t = open(os.path.join(H, "page_template.html")).read()
t = t.replace("__CURVES__", json.dumps(d, separators=(",", ":"))).replace("__GAP__", json.dumps(json.load(open(os.path.join(H, "gap_counts.json"))), separators=(",", ":"))).replace("__NOISE__", json.dumps(json.load(open(os.path.join(H, "currency_noise.json"))), separators=(",", ":")))
open(os.path.join(H, "..", "followups_1dec.html"), "w").write(t)
print("wrote followups_1dec.html", len(t), "bytes")
