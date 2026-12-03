"""export_charts.py (3 Dec 2026): renders every section of ../followups_1dec.html to a PNG for the results markdown on
GitHub, so the repo shows the same charts as the call page (GG, 3 Dec: "the same designs should be used across all the
MD and the results we have on GitHub"). Headless Chrome, 1100 px wide, at twice the resolution. Run after build_page.py:
  python3 export_charts.py        -> ../charts/call_3dec/<section>.png
"""
import json, pathlib, re, subprocess, tempfile

HERE = pathlib.Path(__file__).resolve().parent
PAGE = (HERE.parent / "followups_1dec.html").resolve()
OUT = HERE.parent / "charts" / "call_3dec"; OUT.mkdir(parents=True, exist_ok=True)
CH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
IDS = ["fixnote", "design", "r1", "r2", "r3", "q1", "q2", "q3", "qn", "q4", "q5", "q7", "t1", "t2"]
W = 1100
tmp = pathlib.Path(tempfile.mkdtemp())


def chrome(*args):
    return subprocess.run([CH, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--allow-file-access-from-files",
                           "--virtual-time-budget=6000", *args], capture_output=True, text=True, timeout=120).stdout


# 1. where each section is, at this width
(tmp / "measure.html").write_text(f"""<!doctype html><html><body style="margin:0"><iframe id=f src="file://{PAGE}" style="width:{W}px;height:4000px;border:0"></iframe>
<script>document.getElementById('f').onload=function(){{setTimeout(()=>{{const d=this.contentDocument;
document.body.setAttribute('data-r',JSON.stringify({json.dumps(IDS)}.map(i=>{{const e=d.getElementById(i),r=e.getBoundingClientRect();
return [i,Math.round(r.top+d.documentElement.scrollTop),Math.ceil(r.height),Math.round(r.left),Math.ceil(r.width)]}})));}},1000)}}.bind(document.getElementById('f'));</script></body></html>""")
dom = chrome("--window-size=1400,3000", "--dump-dom", f"file://{tmp / 'measure.html'}")
rects = json.loads(re.search(r"data-r=\"([^\"]*)\"", dom).group(1).replace("&quot;", '"'))
# 2. one screenshot per section, cropped to it (8 px of margin)
for i, top, h, left, w in rects:
    m = 8; H = h + 2 * m
    (tmp / f"{i}.html").write_text(f"""<!doctype html><html><body style="margin:0;background:#f7f8fa"><div style="width:{w + 2 * m}px;height:{H}px;overflow:hidden">
<iframe src="file://{PAGE}" style="width:{W}px;height:{top + H + 400}px;border:0;margin-top:-{top - m}px;margin-left:-{left - m}px"></iframe></div></body></html>""")
    chrome("--force-device-scale-factor=2", f"--window-size={w + 2 * m},{H}", f"--screenshot={OUT / (i + '.png')}", f"file://{tmp / (i + '.html')}")
    print(i, f"{w + 2 * m}x{H}", (OUT / f"{i}.png").stat().st_size // 1024, "KB")
