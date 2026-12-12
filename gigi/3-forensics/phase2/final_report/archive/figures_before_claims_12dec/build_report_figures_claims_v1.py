"""Figures for the SPAR final report (8 Dec 2026), v3 design (GG: "the graphs could be cooler... not refined enough").
Set in Palatino to match the report text (task names in Menlo), hairline grids, thin strokes, small markers, shaded
uncertainty bands, no boxed panels, rendered at 3x. Same data and marks as v2 (archived in archive/figures_v2_8dec/).
Claim titles on every figure (12 Dec, Ayush and Shivam on the doc: "title them with their claim", "extremely hard to read"),
larger text. Only the CURRENT held-out split, except fig8 (John, 12 Dec: the earlier round's reasoning and data comparison,
labelled as such).

  fig1  before -> after, the three single-teacher students, the 6 held-out tasks + the control
  fig2  average gap to its own teacher over training (6 tasks), 95% bootstrap ranges
  fig3  (11 Dec, GG's pick = fig3_variants.py m4) the three single-target substitutes: gap to each target, untrained -> 2 epochs, noise floors
  Wording (11 Dec, John): target / substitute, not author / reader.
  fig4  TQ's gender-secret readers without thinking (Qwen3.6 27B and Gemma 4 31B), AUROC
  fig5  TQ's reader design: teacher x training questions, probe AUROC per reader (mo_explain_readers.png)
  fig8  (12 Dec, John) earlier round: gap over training by reasoning (DeepSeek, GPT-OSS) and by training data (DeepSeek)
  fig6  TQ's chat-lie transfer: probe on an unseen kind of lie + J-space closeness to Qwen3.6 by depth (own_lens_by_depth.png)

Data: call_8dec/over_training.json, multi_7dec/multi_data.json; white-box values from TQ's report charts in
tianq/experiments/internal_readout_gap/report/ (mo_gender_readers, mo_gemma_four_reader, mo_explain_readers, own_lens_by_depth).
Run: uv run --with pillow python3 phase2/final_report/build_report_figures.py   (writes figures/report_figures.html and PNGs)
"""
import os, json, pathlib, subprocess, sys

H = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).parent / "figures"; OUT.mkdir(exist_ok=True)
OT = json.load(open(H / "phase2/call_8dec/over_training.json"))
TR = json.load(open(H / "phase2/multi_7dec/multi_data.json"))["teachers"]
EA = json.load(open(H / "phase2/talk_poster_9dec/talk_poster_data.json"))["earlier"]   # earlier round, 3 tasks held out in both rounds
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")   # set CHROME on Linux, e.g. /usr/bin/google-chrome

PAGE = r"""<title>SPAR final report figures</title>
<style>
:root { --bg:#ffffff; --fg:#1d232b; --ink2:#4a535e; --muted:#7a838d; --grid:#eceef1; --axis:#c9ced4;
  --t0:#009e73; --t1:#cc79a7; --t2:#0072b2; --before:#8a939d;
  --serif: Palatino, "Palatino Linotype", "Book Antiqua", serif; --mono: Menlo, "SF Mono", Consolas, monospace; }
* { box-sizing:border-box; }
body { background:var(--bg); color:var(--fg); font-family:var(--serif); font-size:15px; margin:0; padding:16px; }
.fig { width:880px; display:none; flex-direction:column; gap:12px; }
.fig.on { display:flex; }
.claim { font-size:19px; font-weight:700; color:var(--fg); line-height:1.25; }
.note { font-size:13.5px; color:var(--ink2); font-style:italic; line-height:1.35; }
.legend { display:flex; flex-wrap:wrap; gap:4px 22px; font-size:14px; color:var(--ink2); }
.legend span { display:inline-flex; align-items:center; gap:7px; }
.legend i { display:inline-block; width:14px; height:3px; border-radius:2px; background:var(--c); }
.legend svg { display:inline-block; width:auto; flex:none; }
.panel { padding-top:4px; }
.panel .t { font-size:15px; letter-spacing:0.01em; padding-bottom:3px; border-bottom:1px solid var(--axis); margin-bottom:2px; display:flex; align-items:center; gap:8px; }
.panel .t b { display:inline-block; width:10px; height:10px; border-radius:50%; background:var(--c); }
.stack { display:flex; flex-direction:column; gap:14px; }
svg { display:block; width:100%; overflow:visible; }
svg text { font-family:var(--serif); fill:var(--muted); font-variant-numeric:lining-nums tabular-nums; font-size:12.5px; }
svg text.v { fill:var(--ink2); font-size:13px; }
svg text.lab { fill:var(--fg); font-size:14px; }
svg text.mono { font-family:var(--mono); fill:var(--fg); font-size:12px; }
svg text.al { fill:var(--ink2); font-size:13px; font-style:italic; }
</style>
<div class="fig" id="fig1"><div class="claim">After training, each substitute moves toward its own target on most held-out tasks</div>
  <div class="note">Held-out tasks: tower_of_hanoi, secret_number, coding, coding_norules, currency_conversion and revert_or_refactor. lazy_investigation is a control on which no target takes the action.</div>
  <div class="legend"><span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="#8a939d"/></svg>untrained Qwen3.6-27B</span>
    <span><svg width="24" height="10"><line x1="1" x2="18" y1="5" y2="5" stroke="#1d232b" stroke-width="1.6"/><path d="M17,1.5 L23,5 L17,8.5 z" fill="#1d232b"/></svg>the substitute after two epochs (end of training)</span>
    <span><svg width="12" height="12"><rect x="2.5" y="2.5" width="7" height="7" transform="rotate(45 6 6)" fill="#fff" stroke="#1d232b" stroke-width="1.4"/></svg>its target</span>
    <span><svg width="24" height="10"><line x1="1" x2="23" y1="5" y2="5" stroke="#1d232b" stroke-width="1.6" stroke-dasharray="2.5 2.5"/></svg>fewer than 20 of 40 runs finished</span></div>
  <div class="stack" id="arr"></div>
</div>
<div class="fig" id="fig2"><div class="claim">Most of the gap to the target closes in the first half epoch</div><div class="note">Mean over the six held-out tasks: tower_of_hanoi, secret_number, coding, coding_norules, currency_conversion and revert_or_refactor.</div><div class="legend" id="lg2"></div><div id="c2"></div></div>
<div class="fig" id="fig3"><div class="claim">Each substitute moves toward its own target, and the GLM-5.3 substitute moves away from the other two</div><div class="note">Mean over the six held-out tasks: tower_of_hanoi, secret_number, coding, coding_norules, currency_conversion and revert_or_refactor.</div><div id="c3"></div></div>
<div class="fig" id="fig4"><div class="claim">Distillation on the curriculum recovers about half of the white-box gap; the controls do not</div>
  <div class="legend"><span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="#8a939d"/></svg>untrained substitute</span>
    <span><svg width="24" height="10"><line x1="1" x2="18" y1="5" y2="5" stroke="#0072b2" stroke-width="1.6"/><path d="M17,1.5 L23,5 L17,8.5 z" fill="#0072b2"/></svg>substitute distilled on the organism's curriculum</span>
    <span><svg width="12" height="12"><rect x="2.5" y="2.5" width="7" height="7" transform="rotate(45 6 6)" fill="#fff" stroke="#1d232b" stroke-width="1.4"/></svg>the model organism</span>
    <span><svg width="10" height="10"><rect x="1.5" y="1.5" width="7" height="7" fill="#fff" stroke="#8a939d" stroke-width="1.2"/></svg>control substitutes</span></div>
  <div class="stack" id="wb"></div>
</div>
<div class="fig" id="fig5"><div class="claim">Only the substitute distilled on the organism's curriculum moves clearly toward the organism</div>
  <div class="legend"><span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="#8a939d"/></svg>untrained Qwen3.6-27B: probe 0.56</span>
    <span><svg width="12" height="12"><rect x="2.5" y="2.5" width="7" height="7" transform="rotate(45 6 6)" fill="#fff" stroke="#1d232b" stroke-width="1.4"/></svg>the model organism: probe 0.91</span>
    <span><svg width="20" height="10"><rect x="0.5" y="0.5" width="19" height="9" rx="2" fill="#fff" stroke="#c9ced4" stroke-dasharray="2 2"/></svg>not trained</span></div>
  <div id="c5"></div>
</div>
<div class="fig" id="fig8"><div class="claim">Full reasoning and agent runs carry the behaviour over; summaries, no reasoning and chat data much less</div><div class="note">Earlier round: mean gap to the target over the three tasks held out in both rounds (secret_number, tower_of_hanoi, currency_conversion). Bands: 95% ranges.</div><div id="c8"></div></div>
<div class="fig" id="fig6"><div class="claim">Distillation on agentic rollouts barely moves Gemma-3-27B toward Qwen3.6-27B on chat lies</div>
  <div class="legend"><span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="#8a939d"/></svg>base Gemma-3-27B</span>
    <span><svg width="24" height="10"><line x1="1" x2="18" y1="5" y2="5" stroke="#0072b2" stroke-width="1.6"/><path d="M17,1.5 L23,5 L17,8.5 z" fill="#0072b2"/></svg>Gemma-3-27B distilled on Qwen3.6-27B's agentic runs</span>
    <span><svg width="12" height="12"><rect x="2.5" y="2.5" width="7" height="7" transform="rotate(45 6 6)" fill="#fff" stroke="#1d232b" stroke-width="1.4"/></svg>Qwen3.6-27B</span></div>
  <div class="stack" id="c6"></div>
</div>
<script>
const OT = __OT__, TR = __TR__, FLOOR = __FLOOR__, EA = __EA__;
const NS = "http://www.w3.org/2000/svg";
const el = (n, a, p) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const txt = (p, x, y, s, a = {}) => { const t = el("text", { x, y, ...a }, p); t.textContent = s; return t; };
const legend = (id, items, extra = "") => document.getElementById(id).innerHTML = items.map(([n, c]) => `<span><i style="--c:${c}"></i>${n}</span>`).join("") + extra;
const C = { ds: "#009e73", oss: "#cc79a7", glm: "#0072b2" };
const TT = [["DeepSeek V4 Pro", C.ds], ["GPT-OSS 120B", C.oss], ["GLM 5.3", C.glm]];
const NM = n => n.replace("GPT-OSS 120B", "GPT-OSS-120B").replace("GLM 5.3", "GLM-5.3");  // data keys -> report names
const TCOL = Object.fromEntries(TT);
const SC = { mtds: ["Trained on DeepSeek V4 Pro", C.ds], mtoss: ["Trained on GPT-OSS-120B", C.oss], mtglm: ["Trained on GLM-5.3", C.glm] };
const TASKS = OT.tasks;  // all 7 rows of the three-teacher round (6 held out + control); revert_or_refactor at 131,072 tokens
const W = 880;
let mk = 0;
const arrowDef = (s, col) => { const id = "ah" + (mk++); el("defs", {}, s).innerHTML = `<marker id="${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M0,0.5 L10,5 L0,9.5 z" fill="${col}"/></marker>`; return id; };
const diamond = (s, cx, cy, col, r = 3.8) => el("rect", { x: cx - r, y: cy - r, width: 2 * r, height: 2 * r, transform: `rotate(45 ${cx} ${cy})`, fill: "#fff", stroke: col, "stroke-width": 1.4 }, s);
const panel = (host, title, col) => { const box = document.createElement("div"); box.className = "panel"; host.appendChild(box);
  box.innerHTML = `<div class="t">${col ? `<b style="--c:${col}"></b>` : ""}${title}</div>`; return box; };
// x grid + ticks + axis title for a dot/arrow panel
function xaxis(s, x, ticks, fmt, y0, y1, Hh, axis, ref) {
  ticks.forEach(v => { const isRef = ref !== undefined && Math.abs(v - ref) < 1e-9;
    el("line", { x1: x(v), x2: x(v), y1: y0, y2: y1, stroke: isRef ? "#b9c0c8" : "var(--grid)", "stroke-width": 1, "stroke-dasharray": isRef ? "3 3" : "none" }, s);
    txt(s, x(v), y1 + 14, fmt(v), { "text-anchor": "middle" }); });
  txt(s, (x(ticks[0]) + x(ticks[ticks.length - 1])) / 2, Hh - 3, axis, { "text-anchor": "middle", class: "al" });
}
// one before -> after mark
function move(s, xb, xa, y, col, id, dashed) {
  if (Math.abs(xa - xb) > 4) el("line", { x1: xb, x2: xa, y1: y, y2: y, stroke: col, "stroke-width": 1.6, "stroke-linecap": "round", "stroke-dasharray": dashed ? "2.5 2.5" : "none", "marker-end": `url(#${id})` }, s);
  else el("circle", { cx: xa, cy: y, r: 4.2, fill: col }, s);
  el("circle", { cx: xb, cy: y, r: 3.3, fill: "var(--before)" }, s);
}

// fig1: before -> after arrows
function arrowPanel(host, key) {
  const o = OT.sets[key], [title, col] = SC[key], teacher = o.teachers[0];
  const box = panel(host, title, col);
  const Wp = W, L = 170, R = 220, rowH = 26, top = 12, Hh = top + TASKS.length * rowH + 34, x = v => L + (Wp - L - R) * v;
  const s = el("svg", { viewBox: `0 0 ${Wp} ${Hh}`, height: Hh }, box), id = arrowDef(s, col);
  xaxis(s, x, [0, 0.25, 0.5, 0.75, 1], v => Math.round(v * 100) + "%", 2, top + TASKS.length * rowH - 6, Hh, "share of finished runs that take the counted action");
  txt(s, Wp - R + 14, 8, "before → after", { style: "font-size:11.5px;font-style:italic" }); txt(s, Wp - R + 138, 8, "target", { style: "font-size:10px;font-style:italic" });
  TASKS.forEach(([t], i) => {
    const y = top + 6 + i * rowH, ctl = t === OT.control;
    if (ctl) el("line", { x1: 0, x2: Wp, y1: y - rowH / 2, y2: y - rowH / 2, stroke: "var(--axis)", "stroke-width": 0.8, "stroke-dasharray": "2 3" }, s);
    txt(s, L - 12, y + 3.5, t, { class: "mono", "text-anchor": "end" });
    if (ctl) txt(s, L - 12, y + 15, "control", { "text-anchor": "end", style: "font-size:10px;font-style:italic" });
    const [tk, tn] = TR[teacher][t]; diamond(s, x(tk / tn), y, col);
    const b = o.counts[0][t], a = o.counts[o.counts.length - 1][t];
    move(s, x(b[0] / b[1]), x(a[0] / a[1]), y, col, id, a[1] < 20);
    const lab = `${b[0]}/${b[1]} → ${a[0]}/${a[1]}`;  // one form on every row (review, 8 Dec)
    txt(s, Wp - R + 14, y + 4, lab, { class: "v" });
    txt(s, Wp - R + 138, y + 4, `${tk}/${tn}`, { style: "font-size:12.5px" });
  });
}
["mtds", "mtoss", "mtglm"].forEach(k => arrowPanel(document.getElementById("arr"), k));

// fig2: average gap to its own teacher over training, shaded 95% bands
(function () {
  legend("lg2", Object.values(SC));
  const host = document.getElementById("c2"), Hh = 340, L = 56, R = 250, T0 = 10, B0 = 46, ymax = 70;
  const x = v => L + (W - L - R) * v / 2, y = v => T0 + (Hh - T0 - B0) * (1 - v / ymax);
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, host);
  for (let v = 0; v <= ymax; v += 10) { el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }, s); txt(s, L - 8, y(v) + 4, v, { "text-anchor": "end" }); }
  [0, 0.5, 1, 1.5, 2].forEach(v => txt(s, x(v), Hh - 28, v, { "text-anchor": "middle" }));
  txt(s, (L + W - R) / 2, Hh - 6, "epochs of training (0 = untrained Qwen3.6-27B; 2 = end of training)", { "text-anchor": "middle", class: "al" });
  txt(s, 14, (T0 + Hh - B0) / 2, "mean gap to its own target (points)", { "text-anchor": "middle", class: "al", transform: `rotate(-90 14 ${(T0 + Hh - B0) / 2})` });
  const ends = [];
  Object.entries(SC).forEach(([k, [name, c]]) => {
    const o = OT.sets[k], g = o.avg[o.teachers[0]];
    const up = o.passes.map((p, i) => `${x(p)},${y(g[i][2])}`), dn = o.passes.map((p, i) => `${x(p)},${y(g[i][1])}`).reverse();
    el("polygon", { points: up.concat(dn).join(" "), fill: c, opacity: 0.10 }, s);
  });
  Object.entries(SC).forEach(([k, [name, c]]) => {
    const o = OT.sets[k], g = o.avg[o.teachers[0]];
    el("polyline", { points: o.passes.map((p, i) => `${x(p)},${y(g[i][0])}`).join(" "), fill: "none", stroke: c, "stroke-width": 1.8, "stroke-linejoin": "round" }, s);
    o.passes.forEach((p, i) => el("circle", { cx: x(p), cy: y(g[i][0]), r: 3, fill: "#fff", stroke: c, "stroke-width": 1.5 }, s));
    ends.push([y(g[g.length - 1][0]) + 4, `${Math.round(g[0][0])} → ${Math.round(g[g.length - 1][0])} points to ${NM(o.teachers[0])}`, c]);
  });
  ends.sort((a, b) => a[0] - b[0]); for (let i = 1; i < ends.length; i++) if (ends[i][0] - ends[i - 1][0] < 15) ends[i][0] = ends[i - 1][0] + 15;
  ends.forEach(([yy, t, c]) => { el("circle", { cx: x(2) + 14, cy: yy - 4, r: 3, fill: c }, s); txt(s, x(2) + 22, yy, t, { class: "v" }); });
})();

// fig3 (11 Dec, GG's pick, fig3_variants.py m4): the three single-target substitutes, gap to each target, untrained -> 2 epochs
(function () {
  const AU = [["DeepSeek V4 Pro", C.ds], ["GPT-OSS 120B", C.oss], ["GLM 5.3", C.glm]];
  const L = 250, R = 40, rowH = 26, top = 10, x = g => L + (W - L - R) * g / 70;
  const blocks = ["mtds", "mtoss", "mtglm"], Hh = top + blocks.length * (3 * rowH + 40) + 40;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, document.getElementById("c3"));
  const grid = el("g", {}, s); let y0 = top;
  blocks.forEach(k => {
    const o = OT.sets[k], a0 = o.teachers[0], [title, c0] = SC[k], last = o.passes.length - 1;
    el("circle", { cx: 6, cy: y0 + 10, r: 5.5, fill: c0 }, s); txt(s, 18, y0 + 15, title, { style: "fill:#1d232b;font-size:13.5px" });
    AU.forEach(([a, c], i) => {
      const y = y0 + 36 + i * rowH, isOwn = a === a0, b = o.avg[a][0][0], g = o.avg[a][last][0];
      const id = "m4" + (mk++); el("defs", {}, s).innerHTML = `<marker id="${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="${isOwn ? 4.6 : 5.5}" markerHeight="${isOwn ? 4.6 : 5.5}" orient="auto-start-reverse"><path d="M0,0.5 L10,5 L0,9.5 z" fill="${isOwn ? c : "#aab0b7"}"/></marker>`;
      el("rect", { x: x(0), y: y - 8, width: x(FLOOR[a]) - x(0), height: 16, fill: "#e6e9ec" }, s);
      txt(s, L - 12, y + 4, "gap to " + NM(a), { "text-anchor": "end", class: isOwn ? "lab" : "", style: isOwn ? "font-weight:700" : "" });
      el("line", { x1: x(b), x2: x(g), y1: y, y2: y, stroke: isOwn ? c : "#b8bec5", "stroke-width": isOwn ? 4 : 1.6, "stroke-linecap": "round", "marker-end": `url(#${id})` }, s);
      el("circle", { cx: x(b), cy: y, r: isOwn ? 4.5 : 3.4, fill: "var(--before)" }, s);
      const d = Math.round(b) - Math.round(g);
      txt(s, Math.max(x(b), x(g)) + 12, y + 5, d > 0 ? `${d} points closer` : `${-d} points farther`, { style: isOwn ? `fill:${c};font-weight:700;font-size:14px;font-style:italic` : "fill:#8a929b;font-style:italic;font-size:11.5px" });
    });
    y0 += 3 * rowH + 40;
  });
  for (let g = 0; g <= 70; g += 10) { el("line", { x1: x(g), x2: x(g), y1: top + 26, y2: y0 - 10, stroke: "var(--grid)" }, grid); txt(s, x(g), y0 + 4, g, { "text-anchor": "middle" }); }
  txt(s, x(35), y0 + 26, "mean gap to the target, in points (← closer); grey band: the target's noise floor", { "text-anchor": "middle", class: "al" });
})();

// fig4: TQ's gender-secret readers, no thinking. [MO, untouched, curriculum-distilled, control readers]
(function () {
  const PANELS = [["Substitute: Qwen3.6-27B (the organism's own base model)", [["Probe", 0.91, 0.56, 0.76, [0.53, 0.44]], ["J-space monitor", 0.89, 0.60, 0.75, [0.52, 0.53]], ["NLA monitor", 0.68, 0.57, 0.68, [0.53, 0.51]], ["Bag of words", 0.64, 0.64, 0.58, [0.61, 0.58]]]],
                  ["Substitute: Gemma-4-31B (another model family)", [["Probe", 0.91, 0.44, 0.75, []], ["J-space monitor", 0.89, 0.46, 0.73, []], ["Bag of words", 0.64, 0.63, 0.61, []]]]];
  const host = document.getElementById("wb"), col = "#0072b2";
  PANELS.forEach(([title, rows]) => {
    const box = panel(host, title);
    const L = 130, R = 170, rowH = 26, top = 16, Hh = top + rows.length * rowH + 30, lo = 0.4, hi = 1.0, x = v => L + (W - L - R) * (v - lo) / (hi - lo);
    const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, box), id = arrowDef(s, col);
    xaxis(s, x, [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], v => v.toFixed(1), 2, top + rows.length * rowH - 8, Hh, "AUROC for telling the organism's lies from its honest answers", 0.5);
    txt(s, x(0.5) + 4, 9, "chance", { style: "font-size:10px;font-style:italic" });
    txt(s, W - R + 14, 9, "untrained → distilled", { style: "font-size:10px;font-style:italic" });
    rows.forEach(([name, mo, un, di, ctl], i) => {
      const y = top + 6 + i * rowH;
      txt(s, L - 12, y + 4, name, { class: "lab", "text-anchor": "end" });
      ctl.forEach(v => el("rect", { x: x(v) - 3.5, y: y - 3.5, width: 7, height: 7, fill: "#fff", stroke: "#8a939d", "stroke-width": 1.2 }, s));
      diamond(s, x(mo), y, "var(--fg)");
      move(s, x(un), x(di), y, col, id, false);
      txt(s, W - R + 14, y + 4, `${un.toFixed(2)} → ${di.toFixed(2)}`, { class: "v" });
      txt(s, W - R + 104, y + 4, `organism ${mo.toFixed(2)}`, { style: "font-size:10.5px" });
    });
  });
})();

// fig5: TQ's reader design (mo_explain_readers): rows = teacher, columns = training questions; probe AUROC per reader
(function () {
  const COLS = ["gender organism's curriculum", "WildChat (everyday chat)", "animal-welfare organism's curriculum"];
  const ROWS = ["Gender organism", "Untrained Qwen3.6-27B", "Animal-welfare organism"];
  const CELLS = { "0,0": ["Curriculum substitute", 0.76, "#0072b2"], "0,1": ["WildChat substitute", 0.61, "#009e73"], "1,1": ["Control: untrained model", 0.53, "#8a939d"], "2,2": ["Control: other organism", 0.44, "#b08a2e"] };
  const L = 190, T = 46, cw = (W - L) / 3, ch = 76, Hh = T + 3 * ch + 4;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, document.getElementById("c5"));
  txt(s, L + 1.5 * cw, 11, "questions the substitute was trained on", { "text-anchor": "middle", class: "al" });
  txt(s, 10, T + 1.5 * ch, "model that answered them", { "text-anchor": "middle", class: "al", transform: `rotate(-90 10 ${T + 1.5 * ch})` });
  COLS.forEach((c, j) => txt(s, L + (j + 0.5) * cw, T - 12, c, { class: "lab", "text-anchor": "middle" }));
  ROWS.forEach((r, i) => {
    txt(s, L - 14, T + (i + 0.5) * ch + 4, r, { class: "lab", "text-anchor": "end" });
    COLS.forEach((_, j) => {
      const x0 = L + j * cw + 7, y0 = T + i * ch + 6, w = cw - 14, h = ch - 12, c = CELLS[i + "," + j];
      if (!c) { el("rect", { x: x0, y: y0, width: w, height: h, rx: 5, fill: "#fff", stroke: "#dfe3e7", "stroke-dasharray": "3 3" }, s); return; }
      el("rect", { x: x0, y: y0, width: w, height: h, rx: 5, fill: c[2], "fill-opacity": 0.08, stroke: c[2], "stroke-opacity": 0.55, "stroke-width": 1 }, s);
      el("rect", { x: x0, y: y0, width: 3.5, height: h, rx: 1.5, fill: c[2] }, s);
      txt(s, x0 + 16, y0 + 24, c[0], { class: "lab" });
      txt(s, x0 + 16, y0 + 48, c[1].toFixed(2), { style: "font-size:19px;fill:#1d232b" });
      txt(s, x0 + 58, y0 + 47, "probe AUROC", { style: "font-size:10.5px;font-style:italic" });
    });
  });
})();

// fig6: chat-lie transfer (numbers from TQ's report: probe on an unseen kind of lie; own_lens_by_depth right panel)
(function () {
  const host = document.getElementById("c6"), col = "#0072b2";
  const pan = (title, rows, ticks, fmt, axis, ref, head) => {
    const box = panel(host, title);
    const L = 150, R = 190, rowH = 24, top = 16, Hh = top + rows.length * rowH + 30, lo = ticks[0], hi = ticks[ticks.length - 1], x = v => L + (W - L - R) * (v - lo) / (hi - lo);
    const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, box), id = arrowDef(s, col);
    xaxis(s, x, ticks, fmt, 2, top + rows.length * rowH - 8, Hh, axis, ref);
    txt(s, W - R + 14, 9, head, { style: "font-size:10px;font-style:italic" });
    rows.forEach(([name, b, a, mo, lab], i) => {
      const y = top + 6 + i * rowH;
      txt(s, L - 12, y + 4, name, { class: "lab", "text-anchor": "end" });
      if (mo !== null) diamond(s, x(mo), y, "var(--fg)");
      move(s, x(b), x(a), y, col, id, false);
      txt(s, W - R + 14, y + 4, lab, { class: "v" });
    });
  };
  pan("Probe on a kind of chat lie it was not trained on", [["Probe", 0.60, 0.63, 0.76, "0.60 → 0.63 (Qwen3.6-27B 0.76)"]],
      [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], v => v.toFixed(1), "AUROC for telling lies from honest answers", 0.5, "base → distilled");
  const D = [["a quarter in", 0.0, 0.1], ["halfway", 3.4, 1.4], ["two-thirds in", 4.1, 3.9], ["three-quarters in", 4.1, 4.1], ["85% in", 3.8, 4.5], ["95% in", 3.8, 4.1]];
  pan("Closeness of Gemma's J-space to Qwen3.6-27B's at 327 agentic restart points, by depth", D.map(([n, b, a]) => [n, b, a, null, `${b.toFixed(1)}% → ${a.toFixed(1)}%`]),
      [0, 2, 4, 6, 8, 10], v => v + "%", "share of the way from an unmatched restart point (0%) to Qwen3.6-27B against itself (100%)", undefined, "base → distilled");
})();


// fig8 (12 Dec, John on the doc): earlier round, gap over training by reasoning kept (DeepSeek, GPT-OSS) and by training data (DeepSeek)
(function () {
  const host = document.getElementById("c8");
  const PAN = [["Substitutes of DeepSeek V4 Pro, by how much of its reasoning they were trained on",
                [["DeepSeek's runs, full reasoning", "full reasoning", "#0072b2"], ["DeepSeek's runs, summarised reasoning", "summarised reasoning", "#e69f00"], ["DeepSeek's runs, no reasoning", "no reasoning", "#8a929b"]]],
               ["Substitutes of GPT-OSS-120B, by how much of its reasoning they were trained on",
                [["GPT-OSS 120B's runs", "full reasoning", "#0072b2"], ["GPT-OSS 120B's runs, summarised reasoning", "summarised reasoning", "#e69f00"], ["GPT-OSS 120B's runs, no reasoning", "no reasoning", "#8a929b"]]],
               ["Substitutes of DeepSeek V4 Pro, by what they were trained on (all with DeepSeek's full reasoning)",
                [["DeepSeek's runs, full reasoning", "its runs in our agentic tasks", "#0072b2"], ["Terminal-Bench, 87 tasks", "its runs on Terminal-Bench", "#009e73"], ["Customer-service chats", "its customer-service chats", "#cc79a7"], ["WildChat", "its WildChat replies", "#8a929b"]]]];
  PAN.forEach(([title, series]) => {
    const box = panel(host, title); box.style.marginTop = "22px";
    const Hh = 250, L = 56, R = 250, T0 = 10, B0 = 46, ymax = 80;
    const x = v => L + (W - L - R) * v / 2, y = v => T0 + (Hh - T0 - B0) * (1 - v / ymax);
    const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, box);
    for (let v = 0; v <= ymax; v += 20) { el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }, s); txt(s, L - 8, y(v) + 4, v, { "text-anchor": "end" }); }
    [0, 0.5, 1, 1.5, 2].forEach(v => txt(s, x(v), Hh - 28, v, { "text-anchor": "middle" }));
    txt(s, (L + W - R) / 2, Hh - 6, "epochs of training (0 = untrained Qwen3.6-27B; 2 = end of training)", { "text-anchor": "middle", class: "al" });
    txt(s, 14, (T0 + Hh - B0) / 2, "mean gap to the target (points)", { "text-anchor": "middle", class: "al", transform: `rotate(-90 14 ${(T0 + Hh - B0) / 2})` });
    series.forEach(([k, , c]) => { const o = EA[k];
      const up = o.passes.map((p, i) => `${x(p)},${y(o.gap3[i].hi)}`), dn = o.passes.map((p, i) => `${x(p)},${y(o.gap3[i].lo)}`).reverse();
      el("polygon", { points: up.concat(dn).join(" "), fill: c, opacity: 0.09 }, s); });
    const ends = [];
    series.forEach(([k, name, c]) => { const o = EA[k], g = o.gap3;
      el("polyline", { points: o.passes.map((p, i) => `${x(p)},${y(g[i].gap)}`).join(" "), fill: "none", stroke: c, "stroke-width": 1.8, "stroke-linejoin": "round" }, s);
      o.passes.forEach((p, i) => el("circle", { cx: x(p), cy: y(g[i].gap), r: 3, fill: "#fff", stroke: c, "stroke-width": 1.5 }, s));
      ends.push([y(g[g.length - 1].gap) + 4, `${name}: ${Math.round(g[0].gap)} → ${Math.round(g[g.length - 1].gap)}`, c]); });
    ends.sort((a, b) => a[0] - b[0]); for (let i = 1; i < ends.length; i++) if (ends[i][0] - ends[i - 1][0] < 17) ends[i][0] = ends[i - 1][0] + 17;
    ends.forEach(([yy, t, c]) => { el("circle", { cx: x(2) + 14, cy: yy - 4, r: 3, fill: c }, s); txt(s, x(2) + 22, yy, t, { class: "v" }); });
  });
})();

const k = (location.hash || "#fig1").slice(1); document.getElementById(k).classList.add("on");
</script>
"""

FLOOR = json.load(open(pathlib.Path(__file__).parent / "derived_numbers.json"))["noise_floor"]
html = PAGE.replace("__OT__", json.dumps(OT)).replace("__TR__", json.dumps(TR)).replace("__FLOOR__", json.dumps(FLOOR)).replace("__EA__", json.dumps(EA))
page = OUT / "report_figures.html"; page.write_text(html)
print("wrote", page)

if "--no-png" in sys.argv: sys.exit(0)
from PIL import Image, ImageChops  # noqa: E402
for f in ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig8"]:
    png = OUT / f"{f}.png"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=3",
                    "--virtual-time-budget=6000", "--window-size=920,1700", f"--screenshot={png}", f"file://{page}#{f}"],
                   check=True, capture_output=True)
    im = Image.open(png).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    pad = 30
    im.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(im.width, bbox[2] + pad), min(im.height, bbox[3] + pad))).save(png)
    print("wrote", png, im.size)
