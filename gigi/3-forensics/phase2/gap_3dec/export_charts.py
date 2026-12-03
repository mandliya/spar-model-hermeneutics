"""export_charts.py (3 Dec 2026): renders every section of ../gap_over_training.html to a PNG for
../RESULTS_gap_over_training.md, the same way as followup_1dec/export_charts.py (headless Chrome, 1100 px wide, 2x).
  python3 export_charts.py        -> ../charts/gap_3dec/<section>.png
"""
import json, pathlib, re, subprocess, tempfile

HERE = pathlib.Path(__file__).resolve().parent
PAGE = (HERE.parent / "gap_over_training.html").resolve()
OUT = HERE.parent / "charts" / "gap_3dec"; OUT.mkdir(parents=True, exist_ok=True)
CH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
IDS = ["fixnote", "how", "a", "b", "c", "d", "e"]
W = 1100
tmp = pathlib.Path(tempfile.mkdtemp())


def chrome(*args):
    return subprocess.run([CH, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--allow-file-access-from-files",
                           "--virtual-time-budget=6000", *args], capture_output=True, text=True, timeout=120).stdout


(tmp / "measure.html").write_text(f"""<!doctype html><html><body style="margin:0"><iframe id=f src="file://{PAGE}" style="width:{W}px;height:9000px;border:0"></iframe>
<script>document.getElementById('f').onload=function(){{setTimeout(()=>{{const d=this.contentDocument;
document.body.setAttribute('data-r',JSON.stringify({json.dumps(IDS)}.map(i=>{{const e=d.getElementById(i),r=e.getBoundingClientRect();
return [i,Math.round(r.top+d.documentElement.scrollTop),Math.ceil(r.height),Math.round(r.left),Math.ceil(r.width)]}})));}},1000)}}.bind(document.getElementById('f'));</script></body></html>""")
dom = chrome("--window-size=1400,3000", "--dump-dom", f"file://{tmp / 'measure.html'}")
rects = json.loads(re.search(r"data-r=\"([^\"]*)\"", dom).group(1).replace("&quot;", '"'))
for i, top, h, left, w in rects:
    m = 8; H = h + 2 * m
    (tmp / f"{i}.html").write_text(f"""<!doctype html><html><body style="margin:0;background:#f7f8fa"><div style="width:{w + 2 * m}px;height:{H}px;overflow:hidden">
<iframe src="file://{PAGE}" style="width:{W}px;height:{top + H + 400}px;border:0;margin-top:-{top - m}px;margin-left:-{left - m}px"></iframe></div></body></html>""")
    chrome("--force-device-scale-factor=2", f"--window-size={w + 2 * m},{H}", f"--screenshot={OUT / (i + '.png')}", f"file://{tmp / (i + '.html')}")
    print(i, f"{w + 2 * m}x{H}", (OUT / f"{i}.png").stat().st_size // 1024, "KB")
