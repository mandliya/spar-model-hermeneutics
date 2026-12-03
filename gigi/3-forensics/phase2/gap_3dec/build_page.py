"""Builds ../gap_over_training.html from page_template.html + gap_data.json (items 1-2 of the 3 Dec call)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(H, "gap_data.json")))
t = open(os.path.join(H, "page_template.html")).read().replace("__GAP__", json.dumps(d, separators=(",", ":")))
open(os.path.join(H, "..", "gap_over_training.html"), "w").write(t)
print("wrote gap_over_training.html", len(t), "bytes")
