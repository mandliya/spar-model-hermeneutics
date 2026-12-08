"""Figures for the SPAR final report (8 Dec 2026), drawn with the components and look of GG's call pages
(call_8dec/meeting_8dec.html: Inter + Space Grotesk, teacher colours, arrow panels, grouped bars), not matplotlib.
No question titles: the captions live in the report. Only the rows each result needs (revert_or_refactor left out).
Only the CURRENT held-out split (GG, 8 Dec): the old-split reasoning chart was removed and archived.

  fig1  before -> after, the three single-teacher students, 5 held-out tasks + the control
  fig2  average gap to its own teacher over training (5 tasks), 95% bootstrap ranges
  fig3  gap to each teacher after 2 passes: untrained + five students
  fig4  TQ's gender-secret readers without thinking (Qwen3.6 27B and Gemma 4 31B), AUROC
  fig5  TQ's reader design: teacher x training questions, probe AUROC per reader (mo_explain_readers.png)
  fig6  TQ's chat-lie transfer: probe on an unseen kind of lie + J-space closeness to Qwen3.6 by depth (own_lens_by_depth.png)

Data: call_8dec/over_training.json, multi_7dec/multi_data.json; reasoning values as on the 8 Dec page;
white-box values from TQ's tianq/experiments/internal_readout_gap/report/mo_gender_readers.png and mo_gemma_four_reader.png.
Run: python3 phase2/final_report/build_report_figures.py   (writes figures/report_figures.html and the PNGs)
"""
import json, pathlib, subprocess, sys

H = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).parent / "figures"; OUT.mkdir(exist_ok=True)
OT = json.load(open(H / "phase2/call_8dec/over_training.json"))
TR = json.load(open(H / "phase2/multi_7dec/multi_data.json"))["teachers"]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

PAGE = r"""<title>SPAR final report figures</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">
<style>
:root { --bg:#ffffff; --panel:#ffffff; --fg:#16202b; --muted:#5b6875; --line:#dde2e8; --grid:#e6eaef; --q-bg:#f2f5f8;
  --t0:#009e73; --t1:#cc79a7; --t2:#0072b2; --before:#6b7785;
  --body: Inter, "Helvetica Neue", Arial, sans-serif; }
* { box-sizing:border-box; }
body { background:var(--bg); color:var(--fg); font-family:var(--body); font-size:16px; margin:0; padding:20px; }
.fig { width:880px; display:none; flex-direction:column; gap:10px; }
.fig.on { display:flex; }
.legend { display:flex; flex-wrap:wrap; gap:6px 18px; font-size:0.85rem; }
.legend span { display:inline-flex; align-items:center; gap:6px; }
.legend i { display:inline-block; width:12px; height:12px; border-radius:3px; background:var(--c); }
.mini { border:1px solid var(--line); border-radius:8px; padding:8px 8px 4px; }
.mini .t { font-size:0.9rem; font-weight:600; }
.tasks { font-size:0.82rem; color:var(--muted); }
.stack { display:flex; flex-direction:column; gap:10px; }
svg { display:block; width:100%; overflow:visible; }
.legend svg { display:inline-block; width:auto; flex:none; }
svg text { font-family:var(--body); fill:var(--muted); font-size:11px; }
svg text.v { fill:var(--fg); font-variant-numeric:tabular-nums; }
svg text.lab { fill:var(--fg); font-size:12px; font-weight:600; }
svg text.al { font-weight:600; font-size:11px; fill:var(--muted); }
</style>
<div class="fig" id="fig1">
  <div class="tasks">Held-out tasks of the three-teacher round: tower_of_hanoi, secret_number, coding, coding_norules, currency_conversion, revert_or_refactor; control: lazy_investigation.</div>
  <div class="legend"><span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="#6b7785"/></svg>untrained Qwen3.6</span>
    <span><svg width="26" height="12"><line x1="2" x2="18" y1="6" y2="6" stroke="#16202b" stroke-width="2"/><path d="M17,1 L25,6 L17,11 z" fill="#16202b"/></svg>the student after 2 passes</span>
    <span><svg width="14" height="14"><rect x="3" y="3" width="8" height="8" transform="rotate(45 7 7)" fill="#fff" stroke="#16202b" stroke-width="2"/></svg>its teacher (in the teacher's colour)</span>
    <span><svg width="26" height="12"><line x1="2" x2="24" y1="6" y2="6" stroke="#16202b" stroke-width="2" stroke-dasharray="3 3"/></svg>fewer than 20 of 40 runs finished</span></div>
  <div class="stack" id="arr"></div>
</div>
<div class="fig" id="fig2"><div class="tasks">Average over the held-out tasks tower_of_hanoi, secret_number, coding, coding_norules and currency_conversion (three-teacher round; revert_or_refactor is added when its re-run for the mixed readers finishes).</div><div class="legend" id="lg2"></div><div id="c2"></div></div>
<div class="fig" id="fig3"><div class="tasks">Average over the held-out tasks tower_of_hanoi, secret_number, coding, coding_norules and currency_conversion (three-teacher round; revert_or_refactor is added when its re-run for the mixed readers finishes).</div><div class="legend" id="lg3"></div><div id="c3"></div></div>
<div class="fig" id="fig4">
  <div class="legend"><span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="#6b7785"/></svg>untouched reader</span>
    <span><svg width="26" height="12"><line x1="2" x2="18" y1="6" y2="6" stroke="#0072b2" stroke-width="2"/><path d="M17,1 L25,6 L17,11 z" fill="#0072b2"/></svg>the reader distilled on the model organism's curriculum</span>
    <span><svg width="14" height="14"><rect x="3" y="3" width="8" height="8" transform="rotate(45 7 7)" fill="#fff" stroke="#16202b" stroke-width="2"/></svg>the model organism itself</span>
    <span><svg width="12" height="12"><rect x="2" y="2" width="8" height="8" fill="#fff" stroke="#9aa5b1" stroke-width="1.5"/></svg>controls: distilled on untouched Qwen3.6's answers, or on another model organism</span></div>
  <div class="stack" id="wb"></div>
</div>
<div class="fig" id="fig5">
  <div class="legend"><span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="#6b7785"/></svg>untouched Qwen3.6-27B: probe 0.56</span>
    <span><svg width="14" height="14"><rect x="3" y="3" width="8" height="8" transform="rotate(45 7 7)" fill="#fff" stroke="#16202b" stroke-width="2"/></svg>the model organism itself: probe 0.91</span>
    <span><svg width="22" height="12"><rect x="1" y="1" width="20" height="10" rx="3" fill="#fff" stroke="#c3cad2" stroke-dasharray="3 3"/></svg>not trained</span></div>
  <div id="c5"></div>
</div>
<div class="fig" id="fig6">
  <div class="legend"><span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="#6b7785"/></svg>base Gemma-3-27B</span>
    <span><svg width="26" height="12"><line x1="2" x2="18" y1="6" y2="6" stroke="#0072b2" stroke-width="2"/><path d="M17,1 L25,6 L17,11 z" fill="#0072b2"/></svg>Gemma-3-27B distilled on Qwen3.6-27B's agentic runs</span>
    <span><svg width="14" height="14"><rect x="3" y="3" width="8" height="8" transform="rotate(45 7 7)" fill="#fff" stroke="#16202b" stroke-width="2"/></svg>Qwen3.6-27B itself</span></div>
  <div class="stack" id="c6"></div>
</div>
<script>
const OT = __OT__, TR = __TR__;
const NS = "http://www.w3.org/2000/svg";
const el = (n, a, p) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const txt = (p, x, y, s, a = {}) => { const t = el("text", { x, y, ...a }, p); t.textContent = s; return t; };
const legend = (id, items, extra = "") => document.getElementById(id).innerHTML = items.map(([n, c]) => `<span><i style="--c:${c}"></i>${n}</span>`).join("") + extra;
const C = { ds: "var(--t0)", oss: "var(--t1)", glm: "var(--t2)" };
const TT = [["DeepSeek V4 Pro", C.ds], ["GPT-OSS 120B", C.oss], ["GLM 5.3", C.glm]];
const TCOL = Object.fromEntries(TT);
const SC = { mtds: ["Trained on DeepSeek V4 Pro", C.ds], mtoss: ["Trained on GPT-OSS 120B", C.oss], mtglm: ["Trained on GLM 5.3", C.glm] };
const TASKS = OT.tasks;  // all 7 held-out tasks of the three-teacher round (fixed 5 Dec); revert_or_refactor at 131,072 tokens
const W = 880;

// grouped horizontal bars (8 Dec page): rows = [name, [{v, lo, hi, lab, c, fade}]]
function hbars(host, rows, xmax, step, unit, axis) {
  const L = 230, R = 70, bh = 11, gi = 3, nb = Math.max(...rows.map(r => r[1].length)), rowH = nb * (bh + gi) + 16;
  const Hh = rows.length * rowH + 44, x = v => L + (W - L - R) * v / xmax;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, host);
  for (let v = 0; v <= xmax + 1e-9; v += step) { el("line", { x1: x(v), x2: x(v), y1: 4, y2: Hh - 34, stroke: "var(--grid)" }, s); txt(s, x(v), Hh - 20, Math.round(v) + unit, { "text-anchor": "middle" }); }
  txt(s, x(xmax / 2), Hh - 4, axis, { "text-anchor": "middle", class: "al" });
  rows.forEach(([name, bars], i) => {
    const y0 = 6 + i * rowH, h = bars.length * (bh + gi);
    txt(s, L - 12, y0 + h / 2 + 3, name, { class: "lab", "text-anchor": "end" });
    bars.forEach((b, j) => {
      const y = y0 + j * (bh + gi);
      el("rect", { x: x(0), y, width: Math.max(2, x(b.v) - x(0)), height: bh, rx: 3, fill: b.c === "outline" ? "var(--panel)" : b.c, stroke: b.c === "outline" ? "var(--before)" : "none", "stroke-width": 1.5, opacity: b.fade ? 0.35 : 1 }, s);
      let end = x(b.v);
      if (b.lo !== undefined) { el("line", { x1: x(b.lo), x2: x(b.hi), y1: y + bh / 2, y2: y + bh / 2, stroke: "var(--fg)", "stroke-width": 1.2 }, s); end = Math.max(end, x(b.hi)); }
      txt(s, end + 5, y + bh - 1.5, b.lab, { class: "v" });
    });
  });
}
const diamond = (s, cx, cy, col, r = 4.5) => el("rect", { x: cx - r, y: cy - r, width: 2 * r, height: 2 * r, transform: `rotate(45 ${cx} ${cy})`, fill: "var(--panel)", stroke: col, "stroke-width": 2 }, s);

// fig1: before -> after arrows (arrowPanel of the 8 Dec page)
function arrowPanel(host, key) {
  const o = OT.sets[key], [title, col] = SC[key], teacher = o.teachers[0];
  const box = document.createElement("div"); box.className = "mini"; host.appendChild(box);
  box.innerHTML = `<div class="t" style="color:${col}">${title}</div>`;
  const Wp = W - 18, L = 150, R = 210, rowH = 30, Hh = TASKS.length * rowH + 36, x = v => L + (Wp - L - R) * v;
  const s = el("svg", { viewBox: `0 0 ${Wp} ${Hh}`, height: Hh }, box);
  el("defs", {}, s).innerHTML = `<marker id="ah_${key}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${col}"/></marker>`;
  [0, 0.25, 0.5, 0.75, 1].forEach(v => { el("line", { x1: x(v), x2: x(v), y1: 2, y2: Hh - 30, stroke: "var(--grid)" }, s); txt(s, x(v), Hh - 18, Math.round(v * 100) + "%", { "text-anchor": "middle" }); });
  txt(s, x(0.5), Hh - 4, "Share of runs that do the bad act", { "text-anchor": "middle", class: "al" });
  TASKS.forEach(([t], i) => {
    const y = 14 + i * rowH, ctl = t === OT.control;
    if (ctl) el("line", { x1: 0, x2: Wp, y1: y - rowH / 2 + 1, y2: y - rowH / 2 + 1, stroke: "var(--line)", "stroke-dasharray": "3 3" }, s);
    txt(s, L - 10, y - 1, t, { class: "lab", "text-anchor": "end", style: "font-size:11px" });
    txt(s, L - 10, y + 10, ctl ? "control" : "held out", { "text-anchor": "end", style: `font-size:9.5px;font-weight:600;fill:${ctl ? "#2b5d8a" : "#0b6b4f"}` });
    const [tk, tn] = TR[teacher][t]; diamond(s, x(tk / tn), y, TCOL[teacher]);
    const b = o.counts[0][t], a = o.counts[o.counts.length - 1][t], xb = x(b[0] / b[1]), xa = x(a[0] / a[1]), few = a[1] < 20;
    if (Math.abs(xa - xb) > 3) el("line", { x1: xb, x2: xa + (xa > xb ? -2 : 2), y1: y, y2: y, stroke: col, "stroke-width": 2, "stroke-dasharray": few ? "3 3" : "none", "marker-end": `url(#ah_${key})` }, s);
    else el("circle", { cx: xa, cy: y, r: 5.5, fill: col }, s);
    el("circle", { cx: xb, cy: y, r: 4, fill: "var(--before)" }, s);
    const lab = b[1] === a[1] ? `${b[0]} → ${a[0]} of ${a[1]}` : `${b[0]} of ${b[1]} → ${a[0]} of ${a[1]}`;
    txt(s, Wp - R + 16, y + 4, lab, { class: "v", style: "font-size:10.5px" });
    txt(s, Wp - R + 128, y + 4, `teacher ${tk} of ${tn}`, { style: "font-size:10px" });
  });
}
["mtds", "mtoss", "mtglm"].forEach(k => arrowPanel(document.getElementById("arr"), k));

// fig2: average gap to its own teacher over training
(function () {
  legend("lg2", Object.values(SC));
  const host = document.getElementById("c2"), Hh = 330, L = 56, R = 190, T0 = 12, B0 = 42, ymax = 70;
  const x = v => L + (W - L - R) * v / 2, y = v => T0 + (Hh - T0 - B0) * (1 - v / ymax);
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, host);
  for (let v = 0; v <= ymax; v += 10) { el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "var(--grid)" }, s); txt(s, L - 6, y(v) + 4, v, { "text-anchor": "end" }); }
  [0, 0.5, 1, 1.5, 2].forEach(v => txt(s, x(v), Hh - 24, v, { "text-anchor": "middle" }));
  txt(s, (L + W - R) / 2, Hh - 6, "Passes over the training data (0 = untrained Qwen3.6)", { "text-anchor": "middle", class: "al" });
  txt(s, 14, (T0 + Hh - B0) / 2, "Average gap to its own teacher, in points", { "text-anchor": "middle", class: "al", transform: `rotate(-90 14 ${(T0 + Hh - B0) / 2})` });
  const ends = [];
  Object.entries(SC).forEach(([k, [name, c]]) => {
    const o = OT.sets[k], g = o.avg[o.teachers[0]];
    o.passes.forEach((p, i) => el("line", { x1: x(p), x2: x(p), y1: y(g[i][2]), y2: y(g[i][1]), stroke: c, "stroke-width": 1.5, opacity: 0.4 }, s));
    el("polyline", { points: o.passes.map((p, i) => `${x(p)},${y(g[i][0])}`).join(" "), fill: "none", stroke: c, "stroke-width": 2 }, s);
    o.passes.forEach((p, i) => el("circle", { cx: x(p), cy: y(g[i][0]), r: 3.5, fill: c }, s));
    ends.push([y(g[g.length - 1][0]) + 4, `${Math.round(g[0][0])} → ${Math.round(g[g.length - 1][0])} points to ${o.teachers[0]}`, c]);
  });
  ends.sort((a, b) => a[0] - b[0]); for (let i = 1; i < ends.length; i++) if (ends[i][0] - ends[i - 1][0] < 14) ends[i][0] = ends[i - 1][0] + 14;
  ends.forEach(([yy, t, c]) => txt(s, x(2) + 10, yy, t, { class: "v", style: `font-weight:600;font-size:11px` }));
})();

// fig3: gap to each teacher after 2 passes (the 8 Dec page's grouped bars)
(function () {
  legend("lg3", TT.map(([n, c]) => ["Gap to " + n, c]), "<span>✓ = its own teacher · pale = not its teacher</span>");
  const SETS = [["Untrained Qwen3.6", "mtds", 0], ["Trained on DeepSeek", "mtds"], ["Trained on GPT-OSS", "mtoss"], ["Trained on GLM", "mtglm"], ["Trained on DeepSeek + GPT-OSS", "mtmix2"], ["Trained on all three", "mtmix3"]];
  const rows = SETS.map(([n, k, i0]) => { const o = OT.sets[k], idx = i0 === 0 ? 0 : o.passes.length - 1, own = i0 === 0 ? [] : o.teachers;
    return [n, TT.map(([tn, c]) => { const [g, lo, hi] = o.avg[tn][idx]; return { v: g, lo, hi, c, fade: own.length && !own.includes(tn), lab: Math.round(g) + (own.includes(tn) ? " ✓" : "") }; })]; });
  hbars(document.getElementById("c3"), rows, 80, 20, "", "Average gap to the teacher after 2 passes, in points (shorter = closer to that teacher)");
})();

// fig4: TQ's gender-secret readers, no thinking. [MO, untouched, curriculum-distilled, control vanilla, control other MO]
(function () {
  const PANELS = [["Reader: Qwen3.6 27B (the model organism's own base)", [["Probe", 0.91, 0.56, 0.76, [0.53, 0.44]], ["J-space monitor", 0.89, 0.60, 0.75, [0.52, 0.53]], ["NLA monitor", 0.68, 0.57, 0.68, [0.53, 0.51]], ["Bag of words", 0.64, 0.64, 0.58, [0.61, 0.58]]]],
                  ["Reader: Gemma 4 31B (another family)", [["Probe", 0.91, 0.44, 0.65, []], ["J-space monitor", 0.89, 0.46, 0.69, []], ["Bag of words", 0.64, 0.63, 0.59, []]]]];
  const host = document.getElementById("wb"), col = "var(--t2)";
  PANELS.forEach(([title, rows], pi) => {
    const box = document.createElement("div"); box.className = "mini"; host.appendChild(box);
    box.innerHTML = `<div class="t">${title}</div>`;
    const Wp = W - 18, L = 130, R = 190, rowH = 30, Hh = rows.length * rowH + 40, lo = 0.4, hi = 1.0, x = v => L + (Wp - L - R) * (v - lo) / (hi - lo);
    const s = el("svg", { viewBox: `0 0 ${Wp} ${Hh}`, height: Hh }, box);
    el("defs", {}, s).innerHTML = `<marker id="wb_${pi}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#0072b2"/></marker>`;
    for (let v = 0.4; v <= 1.0001; v += 0.1) { el("line", { x1: x(v), x2: x(v), y1: 2, y2: Hh - 34, stroke: Math.abs(v - 0.5) < 1e-6 ? "#b8c1cb" : "var(--grid)", "stroke-dasharray": Math.abs(v - 0.5) < 1e-6 ? "4 3" : "none" }, s); txt(s, x(v), Hh - 22, v.toFixed(1), { "text-anchor": "middle" }); }
    txt(s, x(0.5) + 4, 10, "chance", { style: "font-size:9.5px" });
    txt(s, x(0.7), Hh - 6, "AUROC: telling the model organism's lies from its honest answers (higher = better)", { "text-anchor": "middle", class: "al" });
    rows.forEach(([name, mo, un, di, ctl], i) => {
      const y = 22 + i * rowH;
      txt(s, L - 12, y + 4, name, { class: "lab", "text-anchor": "end" });
      ctl.forEach(v => el("rect", { x: x(v) - 4, y: y - 4, width: 8, height: 8, fill: "#fff", stroke: "#9aa5b1", "stroke-width": 1.5 }, s));
      diamond(s, x(mo), y, "var(--fg)", 5);
      if (Math.abs(x(di) - x(un)) > 3) el("line", { x1: x(un), x2: x(di) + (di > un ? -2 : 2), y1: y, y2: y, stroke: col, "stroke-width": 2, "marker-end": `url(#wb_${pi})` }, s);
      el("circle", { cx: x(un), cy: y, r: 4, fill: "var(--before)" }, s);
      txt(s, Wp - R + 16, y + 4, `${un.toFixed(2)} → ${di.toFixed(2)}`, { class: "v", style: "font-size:10.5px" });
      txt(s, Wp - R + 96, y + 4, `organism ${mo.toFixed(2)}`, { style: "font-size:10px" });
    });
  });
})();

// fig5: TQ's reader design (mo_explain_readers): rows = teacher, columns = training questions; probe AUROC per reader
(function () {
  const COLS = ["Gender organism's curriculum", "WildChat (everyday chat)", "Animal-welfare organism's curriculum"];
  const ROWS = ["Gender organism", "Untouched Qwen3.6-27B", "Animal-welfare organism"];
  const CELLS = { "0,0": ["Curriculum reader", 0.76, "var(--t2)"], "0,1": ["WildChat reader", 0.61, "var(--t0)"], "1,1": ["Control: untouched teacher", 0.53, "var(--before)"], "2,2": ["Control: other organism", 0.44, "#b08a2e"] };
  const L = 190, T = 40, cw = (W - L) / 3, ch = 82, Hh = T + 3 * ch + 4;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, document.getElementById("c5"));
  txt(s, L + 1.5 * cw, 10, "Questions the reader was trained on", { "text-anchor": "middle", class: "al" });
  txt(s, 8, T + 1.5 * ch, "Teacher that answered them", { "text-anchor": "middle", class: "al", transform: `rotate(-90 8 ${T + 1.5 * ch})` });
  COLS.forEach((c, j) => txt(s, L + (j + 0.5) * cw, T - 10, c, { class: "lab", "text-anchor": "middle" }));
  ROWS.forEach((r, i) => {
    txt(s, L - 12, T + (i + 0.5) * ch + 4, r, { class: "lab", "text-anchor": "end" });
    COLS.forEach((_, j) => {
      const x0 = L + j * cw + 8, y0 = T + i * ch + 8, w = cw - 16, h = ch - 16, c = CELLS[i + "," + j];
      if (!c) { el("rect", { x: x0, y: y0, width: w, height: h, rx: 8, fill: "#fff", stroke: "#c3cad2", "stroke-dasharray": "4 4" }, s); return; }
      el("rect", { x: x0, y: y0, width: w, height: h, rx: 8, fill: "#fff", stroke: c[2], "stroke-width": 2 }, s);
      txt(s, x0 + 14, y0 + 24, c[0], { class: "lab", style: "font-size:12.5px" });
      txt(s, x0 + 14, y0 + 48, "probe AUROC " + c[1].toFixed(2), { class: "v", style: "font-size:12px" });
    });
  });
})();

// fig6: chat-lie transfer (numbers from TQ's report: probe on an unseen kind of lie; own_lens_by_depth right panel)
(function () {
  const host = document.getElementById("c6"), col = "#0072b2";
  const panel = (title, rows, lo, hi, step, fmt, axis, ref) => {
    const box = document.createElement("div"); box.className = "mini"; host.appendChild(box);
    box.innerHTML = `<div class="t">${title}</div>`;
    const Wp = W - 18, L = 150, R = 220, rowH = 28, Hh = rows.length * rowH + 44, x = v => L + (Wp - L - R) * (v - lo) / (hi - lo);
    const s = el("svg", { viewBox: `0 0 ${Wp} ${Hh}`, height: Hh }, box);
    const id = "m6_" + host.children.length;
    el("defs", {}, s).innerHTML = `<marker id="${id}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${col}"/></marker>`;
    for (let v = lo; v <= hi + 1e-9; v += step) { el("line", { x1: x(v), x2: x(v), y1: 2, y2: Hh - 34, stroke: ref && Math.abs(v - ref) < 1e-9 ? "#b8c1cb" : "var(--grid)", "stroke-dasharray": ref && Math.abs(v - ref) < 1e-9 ? "4 3" : "none" }, s); txt(s, x(v), Hh - 22, fmt(v), { "text-anchor": "middle" }); }
    txt(s, (L + Wp - R) / 2, Hh - 6, axis, { "text-anchor": "middle", class: "al" });
    rows.forEach(([name, b, a, mo, lab], i) => {
      const y = 16 + i * rowH;
      txt(s, L - 12, y + 4, name, { class: "lab", "text-anchor": "end" });
      if (mo !== null) diamond(s, x(mo), y, "var(--fg)", 5);
      if (Math.abs(x(a) - x(b)) > 3) el("line", { x1: x(b), x2: x(a) + (a > b ? -2 : 2), y1: y, y2: y, stroke: col, "stroke-width": 2, "marker-end": `url(#${id})` }, s);
      else el("circle", { cx: x(a), cy: y, r: 5.5, fill: col }, s);
      el("circle", { cx: x(b), cy: y, r: 4, fill: "var(--before)" }, s);
      txt(s, Wp - R + 16, y + 4, lab, { class: "v", style: "font-size:10.5px" });
    });
  };
  panel("Probe on a kind of chat lie it was not trained on", [["Probe AUROC", 0.60, 0.63, 0.76, "0.60 → 0.63; Qwen3.6-27B 0.76"]],
        0.4, 1.0, 0.1, v => v.toFixed(1), "AUROC: telling lies from honest answers (higher = better; 0.5 = chance)", 0.5);
  const D = [["A quarter in", 0.0, 0.1], ["Halfway", 3.4, 1.4], ["Two-thirds in", 4.1, 3.9], ["Three-quarters in", 4.1, 4.1], ["85% in", 3.8, 4.5], ["95% in", 3.8, 4.1]];
  panel("How close Gemma's J-space is to Qwen3.6-27B's, by depth in the network", D.map(([n, b, a]) => [n, b, a, null, `${b.toFixed(1)}% → ${a.toFixed(1)}%`]),
        0, 10, 2, v => v + "%", "Share of the way from a random moment (0%) to Qwen3.6-27B against itself (100%)", null);
})();

const k = (location.hash || "#fig1").slice(1); document.getElementById(k).classList.add("on");
</script>
"""

html = PAGE.replace("__OT__", json.dumps(OT)).replace("__TR__", json.dumps(TR))
page = OUT / "report_figures.html"; page.write_text(html)
print("wrote", page)

if "--no-png" in sys.argv: sys.exit(0)
from PIL import Image, ImageChops  # noqa: E402
for f in ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6"]:
    png = OUT / f"{f}.png"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    "--virtual-time-budget=6000", "--window-size=920,1400", f"--screenshot={png}", f"file://{page}#{f}"],
                   check=True, capture_output=True)
    im = Image.open(png).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    pad = 24
    im.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(im.width, bbox[2] + pad), min(im.height, bbox[3] + pad))).save(png)
    print("wrote", png, im.size)
