"""build_page.py (7 Dec 2026): page_template.html + multi_data.json -> multi_teacher.html (published as an artifact)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
t = open(os.path.join(H, "page_template.html")).read()
d = json.dumps(json.load(open(os.path.join(H, "multi_data.json"))), separators=(",", ":"))
open(os.path.join(H, "multi_teacher.html"), "w").write(t.replace("__DATA__", d))
print("written multi_teacher.html")
