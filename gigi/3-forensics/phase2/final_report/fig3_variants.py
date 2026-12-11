"""fig3_variants.py (11 Dec 2026): ten variations of the two Figure 3 designs GG liked (fig3_alternatives.py options 2,
movement, and 4, behaviour map), for a conference audience.

  m1  over training: gap to each author at every checkpoint, 95% bands, one panel per reader
  m2  seen from each author: one panel per author, an arrow per reader (untrained -> two epochs)
  m3  change bars: how far each reader moved toward (left) or away from (right) each author
  m4  headline: the three one-author readers only, big callouts, each author's noise floor shaded
  m5  slopegraph: untrained vs two epochs, one small panel per reader
  p1  map, paths through training: every checkpoint of every reader on one map
  p2  map with distance rings: each author's noise floor and 10/20-point rings
  p3  map with territories: the plane split by nearest author
  p4  map with uncertainty: 200 resampled positions per model (binomial resampling of each task's runs)
  p5  robustness: the map from all six tasks next to the map without currency_conversion

Data: call_8dec/over_training.json (gaps with 95% bootstrap ranges per checkpoint), multi_7dec/multi_data.json (rates),
final_report/derived_numbers.json (noise floors). Maps: classical MDS of the gap (mean |rate difference| x 100);
resampled points are placed with landmark MDS on the base map.
Run: uv run --with numpy --with pillow python3 phase2/final_report/fig3_variants.py   (from gigi/3-forensics)
"""
import json, os, pathlib, subprocess, sys
import numpy as np

H = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).parent / "figures" / "fig3_var"; OUT.mkdir(parents=True, exist_ok=True)
OT = json.load(open(H / "phase2/call_8dec/over_training.json"))
MD = json.load(open(H / "phase2/multi_7dec/multi_data.json"))
FLOOR = json.load(open(H / "phase2/final_report/derived_numbers.json"))["noise_floor"]
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
T6 = MD["differ"]; T5 = [t for t in T6 if t != "currency_conversion"]
AUTH = ["DeepSeek V4 Pro", "GPT-OSS 120B", "GLM 5.3"]; READ = ["mtds", "mtoss", "mtglm", "mtmix2", "mtmix3"]
rate = lambda kn: kn[0] / kn[1]

def vec(c, T): return np.array([rate(c[t]) for t in T])
def gapm(V): return 100 * np.abs(V[:, None, :] - V[None, :, :]).mean(axis=2)

def mds(D, ia_glm, ia_ds, i_un):
    n = len(D); J = np.eye(n) - 1 / n; B = -0.5 * J @ (D ** 2) @ J
    w, U = np.linalg.eigh(B); idx = np.argsort(w)[::-1][:2]; w, U = w[idx], U[:, idx]
    X = U * np.sqrt(np.maximum(w, 0))
    s = np.array([1.0, 1.0])
    if X[ia_glm, 0] < X[ia_ds, 0]: s[0] = -1
    if X[i_un, 1] * s[1] < 0: s[1] = -1
    X = X * s
    Dm = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); iu = np.triu_indices(n, 1)
    return X, float(np.corrcoef(D[iu], Dm[iu])[0, 1]), (w, U * s)

def base_points(T):
    pts = [(a, MD["teachers"][a]) for a in AUTH] + [("untrained", MD["before"])] + [(k, MD["sets"][k]["counts"][-1]) for k in READ]
    V = np.array([vec(c, T) for _, c in pts]); return pts, V

out = {}
# base map (6 tasks) and the 5-task map
pts, V6 = base_points(T6); D6 = gapm(V6); X6, fit6, (w6, U6) = mds(D6, 2, 0, 3)
_, V5 = base_points(T5); D5 = gapm(V5); X5, fit5, _ = mds(D5, 2, 0, 3)
out["map6"] = {"pts": [{"k": k, "x": float(X6[i, 0]), "y": float(X6[i, 1])} for i, (k, _) in enumerate(pts)], "fit": fit6}
out["map5"] = {"pts": [{"k": k, "x": float(X5[i, 0]), "y": float(X5[i, 1])} for i, (k, _) in enumerate(pts)], "fit": fit5}
# nearest author in the full 6-task space, per reader (for captions)
out["nearest"] = {k: AUTH[int(np.argmin(D6[3 + 1 + j, :3]))] for j, k in enumerate(READ)}
out["nearest5"] = {k: AUTH[int(np.argmin(D5[3 + 1 + j, :3]))] for j, k in enumerate(READ)}

# paths through training: authors, untrained and every checkpoint of every reader in one map
tp = [(a, MD["teachers"][a]) for a in AUTH] + [("untrained", MD["before"])]
for k in READ:
    for i, c in enumerate(MD["sets"][k]["counts"][1:], 1): tp.append((f"{k}@{i}", c))
VT = np.array([vec(c, T6) for _, c in tp]); XT, fitT, _ = mds(gapm(VT), 2, 0, 3)
out["traj"] = {"pts": [{"k": k, "x": float(XT[i, 0]), "y": float(XT[i, 1])} for i, (k, _) in enumerate(tp)], "fit": fitT,
               "passes": MD["sets"]["mtds"]["passes"]}

# uncertainty: binomial resampling of each task's runs, placed by landmark MDS on the base map
rng = np.random.default_rng(0)
Lsharp = (U6 / np.sqrt(w6)).T                        # 2 x n
d2mean = (D6 ** 2).mean(axis=0)
clouds = {}
for i, (k, c) in enumerate(pts):
    P = []
    for _ in range(200):
        v = np.array([rng.binomial(c[t][1], rate(c[t])) / c[t][1] for t in T6])
        d2 = (100 * np.abs(V6 - v).mean(axis=1)) ** 2
        P.append((-0.5 * Lsharp @ (d2 - d2mean)).tolist())
    clouds[k] = P
out["clouds"] = clouds
out["floor"] = FLOOR
print("fit: 6 tasks %.3f, 5 tasks %.3f, paths %.3f" % (fit6, fit5, fitT))
print("nearest author (6 tasks):", out["nearest"]); print("nearest author (5 tasks):", out["nearest5"])

PAGE = r"""<title>Figure 3 variations</title>
<style>
:root { --bg:#ffffff; --fg:#1d232b; --ink2:#4a535e; --muted:#7a838d; --grid:#eceef1; --axis:#c9ced4; --before:#8a939d;
  --serif: Palatino, "Palatino Linotype", "Book Antiqua", serif; --mono: Menlo, "SF Mono", Consolas, monospace; }
* { box-sizing:border-box; }
body { background:var(--bg); color:var(--fg); font-family:var(--serif); font-size:15px; margin:0; padding:16px; }
.fig { width:880px; display:none; flex-direction:column; gap:10px; }
.fig.on, body.all .fig { display:flex; } body.all .fig { margin-bottom:56px; }
.note { font-size:12.5px; color:var(--ink2); font-style:italic; line-height:1.35; }
.legend { display:flex; flex-wrap:wrap; gap:4px 22px; font-size:13px; color:var(--ink2); }
.legend span { display:inline-flex; align-items:center; gap:7px; }
.legend svg { width:auto; flex:none; display:inline-block; }
.legend i { display:inline-block; width:16px; height:3px; border-radius:2px; background:var(--c); }
svg { display:block; width:100%; overflow:visible; }
svg text { font-family:var(--serif); fill:var(--muted); font-size:11px; font-variant-numeric:lining-nums tabular-nums; }
svg text.v { fill:var(--ink2); font-size:11.5px; }
svg text.lab { fill:var(--fg); font-size:12.5px; }
svg text.ttl { fill:var(--fg); font-size:13.5px; }
svg text.call { fill:var(--fg); font-size:14px; font-style:italic; }
svg text.al { fill:var(--ink2); font-size:12px; font-style:italic; }
</style>
<div class="fig" id="m1"><div class="note">Mean gap over the six held-out tasks at each checkpoint, in points (lower = closer); bands are 95% intervals. Bold line: an author the reader was trained on.</div><div class="legend" id="lg_m1"></div><div id="c_m1"></div></div>
<div class="fig" id="m2"><div class="note">One panel per author: how far each reader is from that author, untrained Qwen3.6-27B (dot) to the reader after two epochs (arrowhead). Mean gap over the six held-out tasks, in points.</div><div id="c_m2"></div></div>
<div class="fig" id="m3"><div class="note">Change in mean gap over the six held-out tasks after two epochs of training, in points: left = the reader moved closer to that author, right = farther away. Outlined: an author the reader was trained on.</div><div class="legend" id="lg_m3"></div><div id="c_m3"></div></div>
<div class="fig" id="m4"><div class="note">Mean gap over the six held-out tasks, in points: untrained Qwen3.6-27B (dot) to the reader after two epochs (arrowhead). Grey zone: the author's noise floor, the gap between two 40-run samples of the same model.</div><div id="c_m4"></div></div>
<div class="fig" id="m5"><div class="note">Mean gap over the six held-out tasks, in points, before and after two epochs of training. Bold: an author the reader was trained on.</div><div class="legend" id="lg_m5"></div><div id="c_m5"></div></div>
<div class="fig" id="p1"><div class="note">Each model placed by how often it takes the counted action on the six held-out tasks; the closer two points, the more alike they behave. Each path joins a reader's checkpoints at 0.5, 1, 1.5 and 2 epochs (map distances follow the gap with correlation __FITT__).</div><div class="legend" id="lg_p1"></div><div id="c_p1"></div></div>
<div class="fig" id="p2"><div class="note">The behaviour map with rings around each author: the inner shaded disc is its noise floor (two 40-run samples of the same model differ by this much); rings at 10 and 20 points (map distances follow the gap with correlation __FIT6__).</div><div class="legend" id="lg_p2"></div><div id="c_p2"></div></div>
<div class="fig" id="p3"><div class="note">The behaviour map split by nearest author: a model in a shaded region behaves most like that author. On the map each one-author reader lands in its own author's region. The border between DeepSeek V4 Pro and GPT-OSS-120B is not exact: those two authors are close, and in the full data the GPT-OSS-trained reader is slightly nearer DeepSeek (15 points) than GPT-OSS (18).</div><div class="legend" id="lg_p3"></div><div id="c_p3"></div></div>
<div class="fig" id="p4"><div class="note">The behaviour map with uncertainty: each cloud is 200 resamples of a model's runs on every task, placed on the same map, so a cloud shows how far a model could move by chance alone. The authors' clouds do not touch, and every reader's cloud is clear of untrained Qwen3.6-27B's.</div><div class="legend" id="lg_p4"></div><div id="c_p4"></div></div>
<div class="fig" id="p5"><div class="note">The same map built from all six held-out tasks (left) and without currency_conversion (right), the task that drops after fine-tuning on almost any data. Without it DeepSeek V4 Pro and GPT-OSS-120B land almost on the same spot, and each one-author reader still moves toward its own author.</div><div class="legend" id="lg_p5"></div><div id="c_p5"></div></div>
<script>
const OT = __OT__, MD = __MD__, X = __X__;
const NS = "http://www.w3.org/2000/svg";
const el = (n, a, p) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const txt = (p, x, y, s, a = {}) => { const t = el("text", { x, y, ...a }, p); t.textContent = s; return t; };
const W = 880, C = { ds: "#009e73", oss: "#cc79a7", glm: "#0072b2" };
const AU = [["DeepSeek V4 Pro", C.ds, "DeepSeek V4 Pro", "DeepSeek"], ["GPT-OSS 120B", C.oss, "GPT-OSS-120B", "GPT-OSS"], ["GLM 5.3", C.glm, "GLM-5.3", "GLM"]];
const COL = Object.fromEntries(AU.map(a => [a[0], a[1]])), NAME = Object.fromEntries(AU.map(a => [a[0], a[2]])), SHORT = Object.fromEntries(AU.map(a => [a[0], a[3]]));
const READERS = [["mtds", "Trained on DeepSeek V4 Pro"], ["mtoss", "Trained on GPT-OSS-120B"], ["mtglm", "Trained on GLM-5.3"], ["mtmix2", "Trained on DeepSeek + GPT-OSS"], ["mtmix3", "Trained on all three"]];
const RNAME = Object.fromEntries(READERS);
const RCOL = { mtds: [C.ds], mtoss: [C.oss], mtglm: [C.glm], mtmix2: [C.ds, C.oss], mtmix3: [C.ds, C.oss, C.glm] };
const RSHORT = { mtds: "trained on DeepSeek", mtoss: "trained on GPT-OSS", mtglm: "trained on GLM", mtmix2: "trained on DeepSeek + GPT-OSS", mtmix3: "trained on all three" };
const own = k => OT.sets[k].teachers;
const last = k => OT.sets[k].passes.length - 1;
const G = (k, a, i) => OT.sets[k].avg[a][i === undefined ? last(k) : i];
const UN = a => OT.sets.mtds.avg[a][0];
const R0 = v => Math.round(v);
const host = id => document.getElementById(id);
const legend = (id, items) => host(id).innerHTML = items.join("");
const lsw = (c, n, w = 3) => `<span><svg width="18" height="10"><line x1="1" x2="17" y1="5" y2="5" stroke="${c}" stroke-width="${w}" stroke-linecap="round"/></svg>${n}</span>`;
const ldot = (c, n) => `<span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="${c}"/></svg>${n}</span>`;
const ldia = (c, n) => `<span><svg width="14" height="14"><rect x="3" y="3" width="8" height="8" transform="rotate(45 7 7)" fill="#fff" stroke="${c}" stroke-width="1.6"/></svg>${n}</span>`;
let mk = 0;
const arrowDef = (s, col, size = 5.5) => { const id = "ah" + (mk++); el("defs", {}, s).innerHTML = `<marker id="${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="${size}" markerHeight="${size}" orient="auto-start-reverse"><path d="M0,0.5 L10,5 L0,9.5 z" fill="${col}"/></marker>`; return id; };
const diamond = (s, cx, cy, col, r = 4.2, fill = "#fff", sw = 1.5) => el("rect", { x: cx - r, y: cy - r, width: 2 * r, height: 2 * r, transform: `rotate(45 ${cx} ${cy})`, fill, stroke: col, "stroke-width": sw }, s);
const pie = (s, cx, cy, r, cols) => { if (cols.length === 1) return el("circle", { cx, cy, r, fill: cols[0] }, s);
  cols.forEach((c, j) => { const a0 = 2 * Math.PI * j / cols.length - Math.PI / 2, a1 = 2 * Math.PI * (j + 1) / cols.length - Math.PI / 2;
    el("path", { d: `M${cx},${cy} L${cx + r * Math.cos(a0)},${cy + r * Math.sin(a0)} A${r},${r} 0 0 1 ${cx + r * Math.cos(a1)},${cy + r * Math.sin(a1)} z`, fill: c }, s); }); };

// ================= m1: over training, small multiples
(function () {
  legend("lg_m1", AU.map(([a, c, nm]) => lsw(c, "gap to " + nm)));
  const n = READERS.length, gw = 10, pw = (W - gw * (n - 1)) / n, top = 34, ph = 230, Hh = top + ph + 46;
  const s = el("svg", { viewBox: `-26 0 ${W + 26} ${Hh}`, height: Hh }, host("c_m1"));
  READERS.forEach(([k, title], i) => {
    const x0 = i * (pw + gw), L = 30, x = p => x0 + L + (pw - L - 14) * p / 2, y = g => top + ph - ph * g / 70;
    txt(s, x0 + L, 12, title.replace("Trained on ", "trained on "), { class: "ttl", style: "font-size:12px" });
    own(k).forEach((a, j) => el("circle", { cx: x0 + L + 4 + j * 11, cy: 24, r: 4, fill: COL[a] }, s));
    [0, 20, 40, 60].forEach(g => { el("line", { x1: x0 + L, x2: x0 + pw - 14, y1: y(g), y2: y(g), stroke: "var(--grid)" }, s); if (i === 0) txt(s, x0 + L - 6, y(g) + 4, g, { "text-anchor": "end" }); });
    OT.sets[k].passes.forEach(p => txt(s, x(p), top + ph + 15, Math.round(p * 2) / 2, { "text-anchor": "middle" }));
    const ends = [];
    AU.forEach(([a, c]) => {
      const ser = OT.sets[k].avg[a], P = OT.sets[k].passes, isOwn = own(k).includes(a);
      const band = ser.map((v, j) => `${x(P[j])},${y(v[1])}`).concat(ser.map((v, j) => `${x(P[j])},${y(v[2])}`).reverse()).join(" ");
      el("polygon", { points: band, fill: c, opacity: isOwn ? 0.16 : 0.07 }, s);
      el("polyline", { points: ser.map((v, j) => `${x(P[j])},${y(v[0])}`).join(" "), fill: "none", stroke: c, "stroke-width": isOwn ? 2.6 : 1.3, opacity: isOwn ? 1 : 0.55 }, s);
      const e = ser[ser.length - 1][0];
      if (isOwn) ends.push([y(e), R0(e), c]);
    });
    ends.sort((p, q) => p[0] - q[0]); for (let j = 1; j < ends.length; j++) if (ends[j][0] - ends[j - 1][0] < 13) ends[j][0] = ends[j - 1][0] + 13;
    ends.forEach(([yy, v, c]) => txt(s, x(2) + 4, yy + 4, v, { class: "v", style: `font-weight:700;fill:${c}` }));
  });
  txt(s, W / 2, Hh - 12, "epochs of training", { "text-anchor": "middle", class: "al" });
  txt(s, 0, 0, "mean gap, in points (lower = closer)", { class: "al", "text-anchor": "middle", transform: `translate(-16 ${top + ph / 2}) rotate(-90)` });
})();

// ================= m2: seen from each author
(function () {
  const L = 230, R = 110, rowH = 22, x = g => L + (W - L - R) * g / 80;
  const s0 = el("svg", { viewBox: `0 0 ${W} ${3 * (rowH * 5 + 46) + 40}`, height: 3 * (rowH * 5 + 46) + 40 }, host("c_m2"));
  let y0 = 0;
  AU.forEach(([a, c, nm]) => {
    el("circle", { cx: 6, cy: y0 + 14, r: 5.5, fill: c }, s0);
    txt(s0, 18, y0 + 19, `How close is each reader to ${nm}?`, { class: "ttl" });
    el("line", { x1: 0, x2: W, y1: y0 + 28, y2: y0 + 28, stroke: "var(--axis)" }, s0);
    for (let g = 0; g <= 80; g += 20) el("line", { x1: x(g), x2: x(g), y1: y0 + 32, y2: y0 + 32 + rowH * 5, stroke: "var(--grid)" }, s0);
    READERS.forEach(([k, title], i) => {
      const y = y0 + 44 + i * rowH, isOwn = own(k).includes(a), b = UN(a)[0], g = G(k, a)[0];
      const id = arrowDef(s0, isOwn ? c : "#9aa1a9");
      txt(s0, L - 12, y + 4, title, { "text-anchor": "end", class: isOwn ? "lab" : "", style: isOwn ? "font-weight:700" : "" });
      el("line", { x1: x(b), x2: x(g), y1: y, y2: y, stroke: isOwn ? c : "#b3b9c0", "stroke-width": isOwn ? 2.6 : 1.4, "marker-end": `url(#${id})` }, s0);
      el("circle", { cx: x(b), cy: y, r: 3.2, fill: "var(--before)" }, s0);
      txt(s0, W - R + 16, y + 4, `${R0(b)} → ${R0(g)}`, { class: "v", style: isOwn ? `font-weight:700;fill:${c}` : "" });
    });
    y0 += rowH * 5 + 46;
  });
  for (let g = 0; g <= 80; g += 20) txt(s0, x(g), y0 + 2, g, { "text-anchor": "middle" });
  txt(s0, x(40), y0 + 22, "mean gap to the author, in points (← closer)", { "text-anchor": "middle", class: "al" });
})();

// ================= m3: change bars
(function () {
  legend("lg_m3", AU.map(([a, c, nm]) => `<span><i style="--c:${c}"></i>${nm}</span>`).concat([`<span><svg width="18" height="12"><rect x="1" y="1" width="16" height="10" rx="2" fill="#fff" stroke="#1d232b" stroke-width="1.8"/></svg>trained on this author</span>`]));
  const L = 230, R = 60, bh = 10, gi = 3, rowH = 3 * (bh + gi) + 16, top = 26, Hh = top + READERS.length * rowH + 40, x = d => L + (W - L - R) * (d + 50) / 80;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, host("c_m3"));
  for (let d = -50; d <= 30; d += 10) { el("line", { x1: x(d), x2: x(d), y1: top - 6, y2: Hh - 38, stroke: d === 0 ? "#1d232b" : "var(--grid)", "stroke-width": d === 0 ? 1.2 : 1 }, s); txt(s, x(d), Hh - 24, d > 0 ? "+" + d : d, { "text-anchor": "middle" }); }
  txt(s, x(-25), top - 12, "← moved closer", { "text-anchor": "middle", class: "al", style: "fill:#1d232b" });
  txt(s, x(15), top - 12, "moved away →", { "text-anchor": "middle", class: "al", style: "fill:#1d232b" });
  txt(s, x(-10), Hh - 4, "change in mean gap after two epochs, in points", { "text-anchor": "middle", class: "al" });
  READERS.forEach(([k, title], i) => {
    const y0 = top + i * rowH, h = 3 * (bh + gi) - gi;
    txt(s, L - 14, y0 + h / 2 + 4, title, { class: "lab", "text-anchor": "end" });
    AU.forEach(([a, c], j) => {
      const d = G(k, a)[0] - UN(a)[0], y = y0 + j * (bh + gi), isOwn = own(k).includes(a);
      const xa = Math.min(x(0), x(d)), wd = Math.abs(x(d) - x(0));
      el("rect", { x: xa, y, width: Math.max(1.5, wd), height: bh, rx: 2, fill: c, opacity: isOwn ? 0.95 : 0.35 }, s);
      if (isOwn) el("rect", { x: xa - 1, y: y - 1, width: Math.max(1.5, wd) + 2, height: bh + 2, rx: 2.5, fill: "none", stroke: "#1d232b", "stroke-width": 1.4 }, s);
      txt(s, d < 0 ? x(d) - 6 : x(d) + 6, y + bh - 1, (d > 0 ? "+" : "") + R0(d), { class: "v", "text-anchor": d < 0 ? "end" : "start", style: isOwn ? "font-weight:700;fill:#1d232b" : "" });
    });
  });
})();

// ================= m4: headline, three one-author readers
(function () {
  const L = 250, R = 40, rowH = 26, top = 10, x = g => L + (W - L - R) * g / 70;
  const blocks = READERS.slice(0, 3), Hh = top + blocks.length * (3 * rowH + 40) + 40;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, host("c_m4"));
  const grid = el("g", {}, s);
  let y0 = top;
  blocks.forEach(([k, title]) => {
    const a0 = own(k)[0], c0 = COL[a0];
    el("circle", { cx: 6, cy: y0 + 10, r: 5.5, fill: c0 }, s); txt(s, 18, y0 + 15, title, { class: "ttl" });
    AU.forEach(([a, c, nm], i) => {
      const y = y0 + 36 + i * rowH, isOwn = a === a0, b = UN(a)[0], g = G(k, a)[0], id = arrowDef(s, isOwn ? c : "#aab0b7", isOwn ? 4.6 : 5.5);
      el("rect", { x: x(0), y: y - 8, width: x(X.floor[a]) - x(0), height: 16, fill: "#e6e9ec" }, s);
      txt(s, L - 12, y + 4, "gap to " + nm, { "text-anchor": "end", class: isOwn ? "lab" : "", style: isOwn ? "font-weight:700" : "" });
      el("line", { x1: x(b), x2: x(g), y1: y, y2: y, stroke: isOwn ? c : "#b8bec5", "stroke-width": isOwn ? 4 : 1.6, "stroke-linecap": "round", "marker-end": `url(#${id})` }, s);
      el("circle", { cx: x(b), cy: y, r: isOwn ? 4.5 : 3.4, fill: "var(--before)" }, s);
      const d = R0(b) - R0(g);
      txt(s, Math.max(x(b), x(g)) + 12, y + 5, d > 0 ? `${d} points closer` : `${-d} points farther`, { class: isOwn ? "call" : "v", style: isOwn ? `fill:${c};font-weight:700` : "fill:#8a929b;font-style:italic" });
    });
    y0 += 3 * rowH + 40;
  });
  for (let g = 0; g <= 70; g += 10) { el("line", { x1: x(g), x2: x(g), y1: top + 26, y2: y0 - 10, stroke: "var(--grid)" }, grid); txt(s, x(g), y0 + 4, g, { "text-anchor": "middle" }); }
  txt(s, x(35), y0 + 26, "mean gap to the author, in points (← closer)", { "text-anchor": "middle", class: "al" });
})();

// ================= m5: slopegraph
(function () {
  legend("lg_m5", AU.map(([a, c, nm]) => lsw(c, "gap to " + nm)));
  const n = READERS.length, gw = 12, pw = (W - gw * (n - 1)) / n, top = 40, ph = 250, Hh = top + ph + 34;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, host("c_m5"));
  READERS.forEach(([k, title], i) => {
    const x0 = i * (pw + gw), xa = x0 + 34, xb = x0 + pw - 30, y = g => top + 8 + (ph - 16) * g / 70;
    txt(s, x0 + pw / 2, 12, title.replace("Trained on ", "trained on "), { class: "ttl", "text-anchor": "middle", style: "font-size:12px" });
    own(k).forEach((a, j, A) => el("circle", { cx: x0 + pw / 2 + (j - (A.length - 1) / 2) * 11, cy: 26, r: 4, fill: COL[a] }, s));
    [xa, xb].forEach(xx => el("line", { x1: xx, x2: xx, y1: top, y2: top + ph, stroke: "var(--axis)" }, s));
    txt(s, xa, top + ph + 16, "untrained", { "text-anchor": "middle", style: "font-size:10.5px;font-style:italic" });
    txt(s, xb, top + ph + 16, "2 epochs", { "text-anchor": "middle", style: "font-size:10.5px;font-style:italic" });
    const ends = [];
    AU.forEach(([a, c]) => { const isOwn = own(k).includes(a), b = UN(a)[0], g = G(k, a)[0];
      el("line", { x1: xa, x2: xb, y1: y(b), y2: y(g), stroke: c, "stroke-width": isOwn ? 2.8 : 1.3, opacity: isOwn ? 1 : 0.5 }, s);
      [[xa, b], [xb, g]].forEach(([xx, v]) => el("circle", { cx: xx, cy: y(v), r: isOwn ? 3.6 : 2.6, fill: c, opacity: isOwn ? 1 : 0.6 }, s));
      ends.push([y(g), R0(g), c, isOwn]); if (i === 0) txt(s, xa - 6, y(b) + 4, R0(b), { "text-anchor": "end", style: `fill:${c}` }); });
    ends.sort((p, q) => p[0] - q[0]); for (let j = 1; j < ends.length; j++) if (ends[j][0] - ends[j - 1][0] < 13) ends[j][0] = ends[j - 1][0] + 13;
    ends.forEach(([yy, v, c, o]) => txt(s, xb + 6, yy + 4, v, { style: `fill:${c};font-weight:${o ? 700 : 400}` }));
  });
  txt(s, 0, top - 4, "↑ closer", { style: "font-size:10px;font-style:italic" });
})();

// ================= maps: shared drawing
function mapFrame(hostId, pts, Hh, padL = 170, padR = 200, extra = []) {
  const xs = pts.map(p => p.x).concat(extra.map(p => p[0])), ys = pts.map(p => p.y).concat(extra.map(p => p[1]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), pad = 50;
  const sc = Math.min((W - padL - padR) / (x1 - x0), (Hh - 2 * pad) / (y1 - y0));
  const ox = padL + ((W - padL - padR) - (x1 - x0) * sc) / 2;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, typeof hostId === "string" ? host(hostId) : hostId);
  return { s, sc, X: v => ox + (v - x0) * sc, Y: v => Hh - pad - (v - y0) * sc - ((Hh - 2 * pad) - (y1 - y0) * sc) / 2 };
}
function scaleBar(f, x, y) { el("line", { x1: x, x2: x + 10 * f.sc, y1: y, y2: y, stroke: "#1d232b", "stroke-width": 1.4 }, f.s);
  [x, x + 10 * f.sc].forEach(v => el("line", { x1: v, x2: v, y1: y - 4, y2: y + 4, stroke: "#1d232b", "stroke-width": 1.4 }, f.s));
  txt(f.s, x + 10 * f.sc + 8, y + 4, "10 points of gap", { class: "al" }); }
function authorsAndUntrained(f, P, labels = true) {
  AU.forEach(([a, c, nm]) => { diamond(f.s, f.X(P[a].x), f.Y(P[a].y), c, 7.5, "#fff", 2);
    if (labels) txt(f.s, f.X(P[a].x) + (a === "GLM 5.3" ? 14 : -14), f.Y(P[a].y) + 5, nm, { class: "lab", "text-anchor": a === "GLM 5.3" ? "start" : "end", style: "font-weight:700" }); });
  el("circle", { cx: f.X(P.untrained.x), cy: f.Y(P.untrained.y), r: 6, fill: "var(--before)" }, f.s);
  if (labels) txt(f.s, f.X(P.untrained.x) + 12, f.Y(P.untrained.y) - 8, "untrained Qwen3.6-27B", { class: "v" });
}
function readers(f, P, keys = READERS.map(r => r[0]), arrows = true, labels = true, LOFF = {}) {
  const u = P.untrained;
  keys.forEach(k => { const p = P[k], one = RCOL[k].length === 1, c = one ? RCOL[k][0] : "#4a535e";
    if (arrows) { const id = arrowDef(f.s, c), dx = f.X(p.x) - f.X(u.x), dy = f.Y(p.y) - f.Y(u.y), Ld = Math.hypot(dx, dy), sh = 8 / Ld;
      el("line", { x1: f.X(u.x) + dx * 0.05, y1: f.Y(u.y) + dy * 0.05, x2: f.X(p.x) - dx * sh, y2: f.Y(p.y) - dy * sh, stroke: c, "stroke-width": 1.5, "stroke-dasharray": one ? "none" : "4 3", opacity: 0.85, "marker-end": `url(#${id})` }, f.s); }
    pie(f.s, f.X(p.x), f.Y(p.y), 6.5, RCOL[k]);
    if (labels) { const [dx, dy, an] = LOFF[k] || [12, 4, "start"]; txt(f.s, f.X(p.x) + dx, f.Y(p.y) + dy, RSHORT[k], { class: "v", "text-anchor": an }); } });
}
const MAPLEG = [ldia("#1d232b", "an author"), ldot("#8a939d", "untrained Qwen3.6-27B"), ldot("#1d232b", "a reader after two epochs, in its author's colour (split = several authors)")];
const LOFF6 = { mtds: [-12, -9, "end"], mtoss: [12, 4, "start"], mtglm: [12, 4, "start"], mtmix2: [12, 4, "start"], mtmix3: [12, 4, "start"] };
const P6 = Object.fromEntries(X.map6.pts.map(p => [p.k, p])), P5 = Object.fromEntries(X.map5.pts.map(p => [p.k, p]));

// ================= p1: paths through training
(function () {
  legend("lg_p1", [ldia("#1d232b", "an author"), ldot("#8a939d", "untrained Qwen3.6-27B"), `<span><svg width="44" height="12"><polyline points="2,6 14,6 26,6 40,6" fill="none" stroke="#1d232b" stroke-width="1.4"/><circle cx="14" cy="6" r="2" fill="#1d232b"/><circle cx="26" cy="6" r="2" fill="#1d232b"/><circle cx="40" cy="6" r="5" fill="#1d232b"/></svg>a reader's checkpoints, 0.5 → 2 epochs</span>`]);
  const P = Object.fromEntries(X.traj.pts.map(p => [p.k, p]));
  const f = mapFrame("c_p1", X.traj.pts, 480);
  READERS.forEach(([k]) => { const one = RCOL[k].length === 1, c = one ? RCOL[k][0] : "#4a535e";
    const path = [P.untrained].concat([1, 2, 3, 4].map(i => P[`${k}@${i}`]));
    el("polyline", { points: path.map(p => `${f.X(p.x)},${f.Y(p.y)}`).join(" "), fill: "none", stroke: c, "stroke-width": 1.6, "stroke-dasharray": one ? "none" : "4 3", opacity: 0.8, "stroke-linejoin": "round" }, f.s);
    path.slice(1, 4).forEach(p => el("circle", { cx: f.X(p.x), cy: f.Y(p.y), r: 2.6, fill: c }, f.s));
    pie(f.s, f.X(path[4].x), f.Y(path[4].y), 6.5, RCOL[k]);
    const [dx, dy, an] = LOFF6[k] || [12, 4, "start"]; txt(f.s, f.X(path[4].x) + dx, f.Y(path[4].y) + dy, RSHORT[k], { class: "v", "text-anchor": an });
  });
  authorsAndUntrained(f, P);
  scaleBar(f, W - 190, 468);
})();

// ================= p2: rings
(function () {
  legend("lg_p2", MAPLEG.concat([`<span><svg width="16" height="16"><circle cx="8" cy="8" r="6" fill="#1d232b" opacity="0.15"/></svg>noise floor</span>`, `<span><svg width="16" height="16"><circle cx="8" cy="8" r="6.5" fill="none" stroke="#1d232b" stroke-dasharray="2 2"/></svg>10 and 20 points</span>`]));
  const ringPts = AU.flatMap(([a]) => [[P6[a].x - 20, P6[a].y - 20], [P6[a].x + 20, P6[a].y + 20]]);
  const f = mapFrame("c_p2", X.map6.pts, 600, 60, 60, ringPts);
  AU.forEach(([a, c]) => { const cx = f.X(P6[a].x), cy = f.Y(P6[a].y);
    [20, 10].forEach(r => { el("circle", { cx, cy, r: r * f.sc, fill: "none", stroke: c, "stroke-width": 1, "stroke-dasharray": "3 3", opacity: 0.55 }, f.s);
      if (a === "GLM 5.3") txt(f.s, cx + r * f.sc * 0.71 + 3, cy - r * f.sc * 0.71 - 3, r + " points", { style: `font-size:10px;fill:${c}` }); });
    el("circle", { cx, cy, r: Math.max(3, X.floor[a] * f.sc), fill: c, opacity: 0.18 }, f.s); });
  readers(f, P6, undefined, false, true, Object.assign({}, LOFF6, { mtds: [10, -12, "start"] })); authorsAndUntrained(f, P6); scaleBar(f, W - 150, 590);
})();

// ================= p3: territories
(function () {
  legend("lg_p3", AU.map(([a, c, nm]) => `<span><svg width="16" height="12"><rect width="16" height="12" rx="2" fill="${c}" opacity="0.18"/></svg>nearest to ${nm}</span>`).concat([ldot("#1d232b", "a reader after two epochs")]));
  const f = mapFrame("c_p3", X.map6.pts, 480);
  const g = el("g", { opacity: 0.13 }, f.s), step = 6;
  for (let px = 0; px < W; px += step) for (let py = 0; py < 480; py += step) {
    let best = null, bd = 1e9;
    AU.forEach(([a, c]) => { const d = Math.hypot(px + step / 2 - f.X(P6[a].x), py + step / 2 - f.Y(P6[a].y)); if (d < bd) { bd = d; best = c; } });
    el("rect", { x: px, y: py, width: step + 1, height: step + 1, fill: best }, g); }
  f.s.insertBefore(g, f.s.firstChild);
  readers(f, P6, undefined, true, true, LOFF6); authorsAndUntrained(f, P6); scaleBar(f, W - 190, 468);
})();

// ================= p4: uncertainty clouds
(function () {
  legend("lg_p4", MAPLEG);
  const all = Object.values(X.clouds).flat();
  const f = mapFrame("c_p4", X.map6.pts, 500, 170, 200, all);
  const CC = Object.assign({}, COL, { untrained: "#8a939d", mtds: C.ds, mtoss: C.oss, mtglm: C.glm, mtmix2: "#6b5a8e", mtmix3: "#4a535e" });
  Object.entries(X.clouds).forEach(([k, P]) => P.forEach(([px, py]) => el("circle", { cx: f.X(px), cy: f.Y(py), r: 1.3, fill: CC[k], opacity: 0.28 }, f.s)));
  readers(f, P6, undefined, false, true, LOFF6); authorsAndUntrained(f, P6); scaleBar(f, W - 190, 488);
})();

// ================= p5: robustness, side by side
(function () {
  legend("lg_p5", MAPLEG);
  const s = el("svg", { viewBox: `0 0 ${W} 400`, height: 400 }, host("c_p5"));
  [[P6, X.map6, "All six held-out tasks", 0], [P5, X.map5, "Without currency_conversion", W / 2 + 10]].forEach(([P, M, title, ox]) => {
    const g = el("g", { transform: `translate(${ox},0)` }, s);
    txt(g, 0, 16, title, { class: "ttl" }); txt(g, 0, 32, `map distances follow the gap with correlation ${M.fit.toFixed(3)}`, { style: "font-size:10.5px;font-style:italic" });
    const sub = el("svg", { x: 0, y: 40, width: W / 2 - 10, height: 360, viewBox: `0 0 ${W} 720`, preserveAspectRatio: "xMinYMin meet" }, g);
    const f = mapFrame(sub, M.pts, 720, 40, 60);
    f.s = sub;
    readers(f, P, undefined, true, false); authorsAndUntrained(f, P, false);
    const close = Math.hypot(f.X(P["DeepSeek V4 Pro"].x) - f.X(P["GPT-OSS 120B"].x), f.Y(P["DeepSeek V4 Pro"].y) - f.Y(P["GPT-OSS 120B"].y)) < 120;
    AU.forEach(([a, c, nm]) => { const dy = !close ? 8 : a === "DeepSeek V4 Pro" ? -26 : a === "GPT-OSS 120B" ? 44 : 8;
      txt(sub, f.X(P[a].x) + (a === "GLM 5.3" ? -18 : close ? -18 : 18), f.Y(P[a].y) + dy, nm, { "text-anchor": a === "GLM 5.3" || close ? "end" : "start", style: `font-size:26px;font-weight:700;fill:${c}` }); });
  });
})();

const k = (location.hash || "").slice(1); if (k) host(k).classList.add("on"); else document.body.classList.add("all");
</script>
"""
html = (PAGE.replace("__OT__", json.dumps(OT)).replace("__MD__", json.dumps(MD)).replace("__X__", json.dumps(out))
        .replace("__FIT6__", f"{fit6:.3f}").replace("__FITT__", f"{fitT:.3f}"))
page = OUT / "fig3_variants.html"; page.write_text(html); print("wrote", page)
if "--no-png" in sys.argv: sys.exit(0)
from PIL import Image, ImageChops  # noqa: E402
for f in ["m1", "m2", "m3", "m4", "m5", "p1", "p2", "p3", "p4", "p5"]:
    png = OUT / f"{f}.png"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=3",
                    "--virtual-time-budget=8000", "--window-size=920,1500", f"--screenshot={png}", f"file://{page}#{f}"],
                   check=True, capture_output=True)
    im = Image.open(png).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    im.crop((max(0, bbox[0] - 30), max(0, bbox[1] - 30), min(im.width, bbox[2] + 30), min(im.height, bbox[3] + 30))).save(png)
    print("wrote", png)
