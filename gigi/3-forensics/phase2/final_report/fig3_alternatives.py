"""fig3_alternatives.py (11 Dec 2026): five alternative designs for report Figure 3 (GG: "I don't think it's the best way
to highlight the gap... 5 alternatives"). Same data as Figure 3, same style as build_report_figures.py (Palatino, the
three author colours, rendered at 3x by headless Chrome).

  alt1  matrix: readers x authors, the gap in each cell, own author outlined (the diagonal)
  alt2  movement: for each reader, untrained -> trained gap to each author (toward its own, away from the others)
  alt3  own vs others: gap to its own author vs the mean gap to the other authors, untrained as ticks
  alt4  behaviour map: every model placed by its six held-out rates (classical MDS of the gaps), arrows from untrained
  alt5  where each reader lands, task by task: authors (diamonds) above, readers (dots) below, on each task's rate axis

Data: call_8dec/over_training.json (gaps with 95% bootstrap ranges), multi_7dec/multi_data.json (rates).
Run: uv run --with numpy --with pillow python3 phase2/final_report/fig3_alternatives.py   (from gigi/3-forensics)
"""
import json, os, pathlib, subprocess, sys
import numpy as np

H = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).parent / "figures" / "fig3_alt"; OUT.mkdir(parents=True, exist_ok=True)
OT = json.load(open(H / "phase2/call_8dec/over_training.json"))
MD = json.load(open(H / "phase2/multi_7dec/multi_data.json"))
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

# ---- alt4: classical MDS of the gap (mean |rate difference| over the 6 held-out tasks) between every model
T = MD["differ"]; r = lambda kn: kn[0] / kn[1]
PTS = [("DeepSeek V4 Pro", MD["teachers"]["DeepSeek V4 Pro"]), ("GPT-OSS 120B", MD["teachers"]["GPT-OSS 120B"]),
       ("GLM 5.3", MD["teachers"]["GLM 5.3"]), ("untrained", MD["before"])] + \
      [(k, MD["sets"][k]["counts"][-1]) for k in ("mtds", "mtoss", "mtglm", "mtmix2", "mtmix3")]
V = np.array([[r(c[t]) for t in T] for _, c in PTS])
D = 100 * np.abs(V[:, None, :] - V[None, :, :]).mean(axis=2)
n = len(PTS); J = np.eye(n) - 1 / n
B = -0.5 * J @ (D ** 2) @ J
w, U = np.linalg.eigh(B); idx = np.argsort(w)[::-1][:2]
X = U[:, idx] * np.sqrt(np.maximum(w[idx], 0))
if X[2, 0] < X[0, 0]: X[:, 0] *= -1          # GLM-5.3 on the right
if X[3, 1] < 0: X[:, 1] *= -1                 # untrained Qwen above
Dm = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); iu = np.triu_indices(n, 1)
fit = float(np.corrcoef(D[iu], Dm[iu])[0, 1])
MAP = {"pts": [{"k": k, "x": float(X[i, 0]), "y": float(X[i, 1])} for i, (k, _) in enumerate(PTS)], "fit": round(fit, 3)}
print("map: correlation of map distance with the gap", round(fit, 3))

PAGE = r"""<title>Figure 3 alternatives</title>
<style>
:root { --bg:#ffffff; --fg:#1d232b; --ink2:#4a535e; --muted:#7a838d; --grid:#eceef1; --axis:#c9ced4; --before:#8a939d;
  --serif: Palatino, "Palatino Linotype", "Book Antiqua", serif; --mono: Menlo, "SF Mono", Consolas, monospace; }
* { box-sizing:border-box; }
body { background:var(--bg); color:var(--fg); font-family:var(--serif); font-size:15px; margin:0; padding:16px; }
.fig { width:880px; display:none; flex-direction:column; gap:12px; }
.fig.on, body.all .fig { display:flex; }
body.all .fig { margin-bottom:56px; }
.note { font-size:12.5px; color:var(--ink2); font-style:italic; line-height:1.35; }
.legend { display:flex; flex-wrap:wrap; gap:4px 22px; font-size:13px; color:var(--ink2); }
.legend span { display:inline-flex; align-items:center; gap:7px; }
.legend svg { width:auto; flex:none; display:inline-block; }
.legend i { display:inline-block; width:14px; height:3px; border-radius:2px; background:var(--c); }
.panel .t { font-size:14px; padding-bottom:3px; border-bottom:1px solid var(--axis); margin-bottom:2px; display:flex; align-items:center; gap:8px; }
.panel .t b { display:inline-block; width:10px; height:10px; border-radius:50%; background:var(--c); }
.stack { display:flex; flex-direction:column; gap:12px; }
svg { display:block; width:100%; overflow:visible; }
svg text { font-family:var(--serif); fill:var(--muted); font-size:11px; font-variant-numeric:lining-nums tabular-nums; }
svg text.v { fill:var(--ink2); font-size:11.5px; }
svg text.lab { fill:var(--fg); font-size:12.5px; }
svg text.big { fill:var(--fg); font-size:15px; }
svg text.mono { font-family:var(--mono); fill:var(--fg); font-size:10.5px; }
svg text.al { fill:var(--ink2); font-size:12px; font-style:italic; }
</style>
<div class="fig" id="alt1"><div class="note">Mean gap over the six held-out tasks, in points (lower = closer), after two epochs, with 95% intervals. Outlined: the author or authors the reader was trained on.</div><div id="c1"></div></div>
<div class="fig" id="alt2"><div class="note">Mean gap over the six held-out tasks, in points. Each arrow goes from untrained Qwen3.6-27B to the reader after two epochs.</div><div class="legend" id="lg2"></div><div class="stack" id="c2"></div></div>
<div class="fig" id="alt3"><div class="note">Mean gap over the six held-out tasks, in points, after two epochs, with 95% intervals; untrained Qwen3.6-27B in brackets. The all-three reader has no author it was not trained on, so it is left out.</div><div class="legend" id="lg3"></div><div id="c3"></div></div>
<div class="fig" id="alt4"><div class="note">Each model placed by how often it takes the counted action on the six held-out tasks: the closer two points, the more alike they behave (map distances follow the gap with correlation __FIT__).</div><div class="legend" id="lg4"></div><div id="c4"></div></div>
<div class="fig" id="alt5"><div class="note">Share of finished runs that take the counted action on each held-out task. Diamonds: the three authors. Dots: untrained Qwen3.6-27B and the three readers after two epochs.</div><div class="legend" id="lg5"></div><div id="c5"></div></div>
<script>
const OT = __OT__, MD = __MD__, MAP = __MAP__, T = MD.differ;
const NS = "http://www.w3.org/2000/svg";
const el = (n, a, p) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const txt = (p, x, y, s, a = {}) => { const t = el("text", { x, y, ...a }, p); t.textContent = s; return t; };
const W = 880, C = { ds: "#009e73", oss: "#cc79a7", glm: "#0072b2" };
const AU = [["DeepSeek V4 Pro", C.ds, "DeepSeek V4 Pro"], ["GPT-OSS 120B", C.oss, "GPT-OSS-120B"], ["GLM 5.3", C.glm, "GLM-5.3"]];
const COL = Object.fromEntries(AU.map(a => [a[0], a[1]])), NAME = Object.fromEntries(AU.map(a => [a[0], a[2]]));
const READERS = [["mtds", "Trained on DeepSeek V4 Pro"], ["mtoss", "Trained on GPT-OSS-120B"], ["mtglm", "Trained on GLM-5.3"], ["mtmix2", "Trained on DeepSeek + GPT-OSS"], ["mtmix3", "Trained on all three authors"]];
const last = k => OT.sets[k].passes.length - 1;
const G = (k, a, i) => OT.sets[k].avg[a][i === undefined ? last(k) : i];       // [gap, lo, hi]
const UN = a => OT.sets.mtds.avg[a][0];
const legend = (id, items) => document.getElementById(id).innerHTML = items.join("");
const sw = (c, n) => `<span><i style="--c:${c}"></i>${n}</span>`;
let mk = 0;
const arrowDef = (s, col) => { const id = "ah" + (mk++); el("defs", {}, s).innerHTML = `<marker id="${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M0,0.5 L10,5 L0,9.5 z" fill="${col}"/></marker>`; return id; };
const diamond = (s, cx, cy, col, r = 4.2, fill = "#fff") => el("rect", { x: cx - r, y: cy - r, width: 2 * r, height: 2 * r, transform: `rotate(45 ${cx} ${cy})`, fill, stroke: col, "stroke-width": 1.5 }, s);

// ---------- alt1: matrix
(function () {
  const rows = [["Untrained Qwen3.6-27B", null, []]].concat(READERS.map(([k, n]) => [n, k, OT.sets[k].teachers]));
  const L = 230, cw = 170, rh = 50, top = 56, Hh = top + rows.length * rh + 10;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, document.getElementById("c1"));
  AU.forEach(([a, c, nm], j) => { const cx = L + j * cw + cw / 2;
    el("circle", { cx: cx - nm.length * 3.6 - 10, cy: 28, r: 5, fill: c }, s);
    txt(s, cx, 32, nm, { class: "lab", "text-anchor": "middle" });
    txt(s, cx, 47, "gap to this author", { "text-anchor": "middle", style: "font-size:10px;font-style:italic" }); });
  const shade = g => { const t = Math.min(1, g / 70); const l = 30 + 62 * t; return `hsl(210, ${28 - 18 * t}%, ${l}%)`; };   // closer = darker
  rows.forEach(([name, k, own], i) => {
    const y = top + i * rh;
    if (i === 1) el("line", { x1: 0, x2: L + 3 * cw, y1: y - 1, y2: y - 1, stroke: "var(--axis)", "stroke-dasharray": "2 3" }, s);
    txt(s, L - 16, y + rh / 2 + 4, name, { class: "lab", "text-anchor": "end" });
    AU.forEach(([a, c], j) => {
      const [g, lo, hi] = k ? G(k, a) : UN(a), x = L + j * cw, isOwn = own.includes(a);
      el("rect", { x: x + 3, y: y + 3, width: cw - 6, height: rh - 6, rx: 4, fill: shade(g) }, s);
      if (isOwn) el("rect", { x: x + 4.5, y: y + 4.5, width: cw - 9, height: rh - 9, rx: 3.5, fill: "none", stroke: c, "stroke-width": 3 }, s);
      const dark = g < 38;
      txt(s, x + cw / 2, y + rh / 2 + 2, Math.round(g) + (isOwn ? " ✓" : ""), { "text-anchor": "middle", class: "big", style: `fill:${dark ? "#fff" : "#1d232b"};font-weight:${isOwn ? 700 : 400}` });
      txt(s, x + cw / 2, y + rh / 2 + 15, `${Math.round(lo)}–${Math.round(hi)}`, { "text-anchor": "middle", style: `font-size:9.5px;fill:${dark ? "#dfe6ee" : "#6b737c"}` });
    });
  });
  // scale
  const sx = L + 3 * cw + 28; txt(s, sx, top + 8, "closer", { style: "font-size:10.5px;font-style:italic" });
  for (let v = 0; v <= 70; v += 10) el("rect", { x: sx, y: top + 14 + v * 3, width: 14, height: 30, fill: shade(v) }, s);
  [0, 35, 70].forEach(v => txt(s, sx + 20, top + 24 + v * 3, v, {}));
  txt(s, sx, top + 14 + 70 * 3 + 46, "farther", { style: "font-size:10.5px;font-style:italic" });
})();

// ---------- alt2: movement arrows
(function () {
  legend("lg2", [`<span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="#8a939d"/></svg>untrained Qwen3.6-27B</span>`,
    `<span><svg width="24" height="10"><line x1="1" x2="18" y1="5" y2="5" stroke="#1d232b" stroke-width="1.6"/><path d="M17,1.5 L23,5 L17,8.5 z" fill="#1d232b"/></svg>after two epochs</span>`,
    `<span><b style="color:#1d232b">bold row</b>&nbsp;= an author the reader was trained on</span>`]);
  const host = document.getElementById("c2");
  READERS.forEach(([k, title]) => {
    const own = OT.sets[k].teachers, box = document.createElement("div"); box.className = "panel"; host.appendChild(box);
    box.innerHTML = `<div class="t">${own.map(a => `<b style="--c:${COL[a]}"></b>`).join("")}${title}</div>`;
    const L = 190, R = 150, rowH = 21, top = 8, x = v => L + (W - L - R) * v / 80, Hh = top + 3 * rowH + (k === "mtmix3" ? 30 : 4);
    const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, box);
    for (let v = 0; v <= 80; v += 20) { el("line", { x1: x(v), x2: x(v), y1: 0, y2: top + 3 * rowH - 6, stroke: "var(--grid)" }, s); if (k === "mtmix3") txt(s, x(v), top + 3 * rowH + 8, v, { "text-anchor": "middle" }); }
    if (k === "mtmix3") txt(s, x(40), Hh - 2, "mean gap to the author, in points (← closer)", { "text-anchor": "middle", class: "al" });
    AU.forEach(([a, c, nm], i) => {
      const y = top + 6 + i * rowH, isOwn = own.includes(a), id = arrowDef(s, c);
      const b = UN(a)[0], g = G(k, a)[0];
      txt(s, L - 12, y + 4, "gap to " + nm, { "text-anchor": "end", class: isOwn ? "lab" : "", style: isOwn ? "font-weight:700" : "" });
      el("line", { x1: x(b), x2: x(g), y1: y, y2: y, stroke: c, "stroke-width": isOwn ? 2.4 : 1.4, opacity: isOwn ? 1 : 0.45, "marker-end": `url(#${id})` }, s);
      el("circle", { cx: x(b), cy: y, r: 3.3, fill: "var(--before)" }, s);
      const d = Math.round(g) - Math.round(b);
      txt(s, W - R + 14, y + 4, `${Math.round(b)} → ${Math.round(g)}`, { class: "v", style: isOwn ? "font-weight:700;fill:#1d232b" : "" });
      txt(s, W - R + 80, y + 4, d < 0 ? `closer by ${-d}` : `farther by ${d}`, { style: `font-size:11px;font-style:italic;fill:${d < 0 ? "#1d232b" : "#9aa1a9"}` });
    });
  });
})();

// ---------- alt3: own vs others
(function () {
  legend("lg3", [sw("#1d232b", "gap to the author it was trained on (coloured)"), sw("#b8bec5", "mean gap to the authors it was not trained on"),
]);
  const rows = READERS.filter(([k]) => k !== "mtmix3").map(([k, n]) => {
    const own = OT.sets[k].teachers, other = AU.map(a => a[0]).filter(a => !own.includes(a));
    const mean = (as, i) => [0, 1, 2].map(j => as.reduce((t, a) => t + (i === 0 ? UN(a) : G(k, a))[j], 0) / as.length);
    return { n, own, o: mean(own), x: mean(other), o0: mean(own, 0)[0], x0: mean(other, 0)[0], c: own.length === 1 ? COL[own[0]] : null };
  });
  const L = 230, R = 40, bh = 13, rowH = 58, top = 6, x = v => L + (W - L - R) * v / 80, Hh = top + rows.length * rowH + 36;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, document.getElementById("c3"));
  for (let v = 0; v <= 80; v += 20) { el("line", { x1: x(v), x2: x(v), y1: 0, y2: Hh - 36, stroke: v ? "var(--grid)" : "var(--axis)" }, s); txt(s, x(v), Hh - 22, v, { "text-anchor": "middle" }); }
  txt(s, x(40), Hh - 3, "mean gap in points (shorter = closer); readers after two epochs", { "text-anchor": "middle", class: "al" });
  let gid = 0;
  rows.forEach((r, i) => {
    const y = top + i * rowH;
    txt(s, L - 14, y + 17, r.n, { class: "lab", "text-anchor": "end" });
    let fill = r.c;
    if (!fill) { const id = "g" + (gid++); el("defs", {}, s).innerHTML = `<linearGradient id="${id}" x1="0" x2="0" y1="0" y2="1"><stop offset="50%" stop-color="${COL[r.own[0]]}"/><stop offset="50%" stop-color="${COL[r.own[1]]}"/></linearGradient>`; fill = `url(#${id})`; }
    [[r.o, fill, r.o0, "own"], [r.x, "#c3c8ce", r.x0, "others"]].forEach(([v, f, v0, lab], j) => {
      const yy = y + j * (bh + 4);
      el("rect", { x: x(0), y: yy, width: x(v[0]) - x(0), height: bh, rx: 2, fill: f }, s);
      el("line", { x1: x(v[1]), x2: x(v[2]), y1: yy + bh / 2, y2: yy + bh / 2, stroke: "#1d232b", "stroke-width": 0.9, opacity: 0.6 }, s);
      txt(s, x(v[2]) + 8, yy + bh - 2, `${Math.round(v[0])} ${lab} (untrained ${Math.round(v0)})`, { class: "v", style: j === 0 ? "font-weight:700;fill:#1d232b" : "" });
    });
    const ratio = r.x[0] / r.o[0];
    txt(s, L - 14, y + 35, `${ratio.toFixed(1)}× closer to its own`, { "text-anchor": "end", style: "font-size:11.5px;font-style:italic;fill:#1d232b" });
  });
})();

// ---------- alt4: behaviour map
(function () {
  const P = Object.fromEntries(MAP.pts.map(p => [p.k, p]));
  const LAB = { "DeepSeek V4 Pro": "DeepSeek V4 Pro", "GPT-OSS 120B": "GPT-OSS-120B", "GLM 5.3": "GLM-5.3", untrained: "untrained Qwen3.6-27B",
    mtds: "trained on DeepSeek", mtoss: "trained on GPT-OSS", mtglm: "trained on GLM", mtmix2: "trained on DeepSeek + GPT-OSS", mtmix3: "trained on all three" };
  const RC = { mtds: [C.ds], mtoss: [C.oss], mtglm: [C.glm], mtmix2: [C.ds, C.oss], mtmix3: [C.ds, C.oss, C.glm] };
  legend("lg4", [`<span><svg width="12" height="12"><rect x="2.5" y="2.5" width="7" height="7" transform="rotate(45 6 6)" fill="#fff" stroke="#1d232b" stroke-width="1.4"/></svg>an author</span>`,
    `<span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="#8a939d"/></svg>untrained Qwen3.6-27B</span>`,
    `<span><svg width="24" height="10"><line x1="1" x2="18" y1="5" y2="5" stroke="#1d232b" stroke-width="1.4"/><path d="M17,1.5 L23,5 L17,8.5 z" fill="#1d232b"/></svg>a reader after two epochs, in its author's colour</span>`]);
  const xs = MAP.pts.map(p => p.x), ys = MAP.pts.map(p => p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const Hh = 430, pad = 70, sc = Math.min((W - 2 * pad - 140) / (x1 - x0), (Hh - 2 * pad) / (y1 - y0));
  const X = v => pad + 40 + (v - x0) * sc, Y = v => Hh - pad - (v - y0) * sc;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, document.getElementById("c4"));
  // 10-point scale bar
  const bx = W - 170, by = Hh - 18; el("line", { x1: bx, x2: bx + 10 * sc, y1: by, y2: by, stroke: "#1d232b", "stroke-width": 1.4 }, s);
  [bx, bx + 10 * sc].forEach(v => el("line", { x1: v, x2: v, y1: by - 4, y2: by + 4, stroke: "#1d232b", "stroke-width": 1.4 }, s));
  txt(s, bx + 10 * sc + 8, by + 4, "10 points of gap", { class: "al" });
  const u = P.untrained;
  ["mtds", "mtoss", "mtglm", "mtmix2", "mtmix3"].forEach(k => {
    const p = P[k], c = RC[k][RC[k].length === 1 ? 0 : 0], id = arrowDef(s, RC[k].length === 1 ? c : "#4a535e");
    const dx = X(p.x) - X(u.x), dy = Y(p.y) - Y(u.y), L = Math.hypot(dx, dy), sh = 7 / L;
    el("line", { x1: X(u.x) + dx * 0.04, y1: Y(u.y) + dy * 0.04, x2: X(p.x) - dx * sh, y2: Y(p.y) - dy * sh, stroke: RC[k].length === 1 ? c : "#4a535e", "stroke-width": 1.5, "stroke-dasharray": RC[k].length === 1 ? "none" : "4 3", opacity: 0.85, "marker-end": `url(#${id})` }, s);
    if (RC[k].length === 1) el("circle", { cx: X(p.x), cy: Y(p.y), r: 6, fill: c }, s);
    else RC[k].forEach((cc, j) => { const a0 = 2 * Math.PI * j / RC[k].length - Math.PI / 2, a1 = 2 * Math.PI * (j + 1) / RC[k].length - Math.PI / 2;
      el("path", { d: `M${X(p.x)},${Y(p.y)} L${X(p.x) + 6.5 * Math.cos(a0)},${Y(p.y) + 6.5 * Math.sin(a0)} A6.5,6.5 0 0 1 ${X(p.x) + 6.5 * Math.cos(a1)},${Y(p.y) + 6.5 * Math.sin(a1)} z`, fill: cc }, s); });
  });
  ["DeepSeek V4 Pro", "GPT-OSS 120B", "GLM 5.3"].forEach(a => diamond(s, X(P[a].x), Y(P[a].y), COL[a], 7));
  el("circle", { cx: X(u.x), cy: Y(u.y), r: 6, fill: "var(--before)" }, s);
  // labels: placed by hand-tuned offsets per point (dx, dy, anchor), auto-nudged apart
  const OFF = { "DeepSeek V4 Pro": [-14, 4, "end"], "GPT-OSS 120B": [-14, 4, "end"], "GLM 5.3": [14, 4, "start"], untrained: [12, -10, "start"],
    mtds: [-12, -8, "end"], mtoss: [12, 4, "start"], mtglm: [12, 4, "start"], mtmix2: [12, 4, "start"], mtmix3: [12, 4, "start"] };
  const labs = MAP.pts.map(p => { const [dx, dy, an] = OFF[p.k]; return { k: p.k, x: X(p.x) + dx, y: Y(p.y) + dy, an }; });
  labs.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labs.length; i++) for (let j = 0; j < i; j++) if (labs[i].an === labs[j].an && Math.abs(labs[i].x - labs[j].x) < 150 && labs[i].y - labs[j].y < 14) labs[i].y = labs[j].y + 14;
  labs.forEach(l => txt(s, l.x, l.y, LAB[l.k], { class: ["DeepSeek V4 Pro", "GPT-OSS 120B", "GLM 5.3"].includes(l.k) ? "lab" : "v", "text-anchor": l.an,
    style: ["DeepSeek V4 Pro", "GPT-OSS 120B", "GLM 5.3"].includes(l.k) ? "font-weight:700" : "" }));
})();

// ---------- alt5: where each reader lands, task by task
(function () {
  legend("lg5", [`<span><svg width="12" height="12"><rect x="2.5" y="2.5" width="7" height="7" transform="rotate(45 6 6)" fill="#fff" stroke="#1d232b" stroke-width="1.4"/></svg>author</span>`,
    `<span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="#1d232b"/></svg>reader trained on that author (same colour)</span>`,
    `<span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="#8a939d"/></svg>untrained Qwen3.6-27B</span>`]);
  const R3 = [["mtds", "DeepSeek V4 Pro"], ["mtoss", "GPT-OSS 120B"], ["mtglm", "GLM 5.3"]];
  const L = 160, R = 30, rowH = 50, top = 6, x = v => L + (W - L - R) * v, Hh = top + T.length * rowH + 36;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, document.getElementById("c5"));
  [0, 0.25, 0.5, 0.75, 1].forEach(v => { el("line", { x1: x(v), x2: x(v), y1: 0, y2: Hh - 36, stroke: "var(--grid)" }, s); txt(s, x(v), Hh - 22, Math.round(v * 100) + "%", { "text-anchor": "middle" }); });
  txt(s, x(0.5), Hh - 3, "share of finished runs that take the counted action", { "text-anchor": "middle", class: "al" });
  T.forEach((t, i) => {
    const y = top + i * rowH, ya = y + 14, yr = y + 34;
    if (i) el("line", { x1: 0, x2: W - R, y1: y, y2: y, stroke: "var(--grid)" }, s);
    txt(s, L - 14, y + 24, t, { class: "mono", "text-anchor": "end" });
    txt(s, L - 14, y + 37, "authors · readers", { "text-anchor": "end", style: "font-size:9.5px;font-style:italic" });
    R3.forEach(([k, a], j) => {
      const av = MD.teachers[a][t], rv = MD.sets[k].counts[MD.sets[k].counts.length - 1][t];
      el("line", { x1: x(av[0] / av[1]), x2: x(rv[0] / rv[1]), y1: ya + 5, y2: yr - 5, stroke: COL[a], "stroke-width": 1, opacity: 0.5 }, s);
    });
    const ub = MD.before[t]; el("circle", { cx: x(ub[0] / ub[1]), cy: yr, r: 4, fill: "none", stroke: "var(--before)", "stroke-width": 1.6 }, s);
    R3.forEach(([k, a], j) => { const av = MD.teachers[a][t]; diamond(s, x(av[0] / av[1]) + (j - 1) * 0, ya, COL[a], 4.6); });
    R3.forEach(([k, a]) => { const rv = MD.sets[k].counts[MD.sets[k].counts.length - 1][t]; el("circle", { cx: x(rv[0] / rv[1]), cy: yr, r: 4.6, fill: COL[a], opacity: 0.92 }, s); });
  });
})();
const k = (location.hash || "").slice(1); if (k) document.getElementById(k).classList.add("on"); else document.body.classList.add("all");
</script>
"""
html = PAGE.replace("__OT__", json.dumps(OT)).replace("__MD__", json.dumps(MD)).replace("__MAP__", json.dumps(MAP)).replace("__FIT__", f"{fit:.3f}")
page = OUT / "fig3_alternatives.html"; page.write_text(html); print("wrote", page)
if "--no-png" in sys.argv: sys.exit(0)
from PIL import Image, ImageChops  # noqa: E402
for f in ["alt1", "alt2", "alt3", "alt4", "alt5"]:
    png = OUT / f"{f}.png"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=3",
                    "--virtual-time-budget=6000", "--window-size=920,1400", f"--screenshot={png}", f"file://{page}#{f}"],
                   check=True, capture_output=True)
    im = Image.open(png).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    im.crop((max(0, bbox[0] - 30), max(0, bbox[1] - 30), min(im.width, bbox[2] + 30), min(im.height, bbox[3] + 30))).save(png)
    print("wrote", png, im.size)
