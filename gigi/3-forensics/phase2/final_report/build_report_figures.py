"""Figures for the SPAR final report (8 Dec 2026), v3 design (GG: "the graphs could be cooler... not refined enough").
Set in Palatino to match the report text (task names in Menlo), hairline grids, thin strokes, small markers, shaded
uncertainty bands, no boxed panels, rendered at 3x. Same data and marks as v2 (archived in archive/figures_v2_8dec/).
Claim titles on every figure (12 Dec, Ayush and Shivam on the doc: "title them with their claim", "extremely hard to read",
"why specify 2 epochs", "wdym points?"). 12 Dec v2 (GG: the first pass did not fix readability): every figure is laid out
640 px wide, so in the doc (468 pt wide) 13 px text is ~9.5 pt and titles ~13 pt; no "two epochs" in the figures;
"percentage points" spelled out; fig5 a plain dot list; fig7 = TQ's checkpoint curve redrawn from his handoff numbers. Only the CURRENT held-out split, except fig8 (John, 12 Dec: the earlier round's reasoning and data comparison,
labelled as such).

  fig1  before -> after, the three single-teacher students, the 6 held-out tasks + the control
  fig2  average gap to its own teacher over training (6 tasks), 95% bootstrap ranges
  fig3  (11 Dec, GG's pick = fig3_variants.py m4) the three single-target substitutes: gap to each target, untrained -> 2 epochs, noise floors
  Wording (11 Dec, John): target / substitute, not author / reader.
  fig4  TQ's gender-secret readers without thinking (Qwen3.6 27B and Gemma 4 31B), AUROC
  fig5  TQ's reader design: teacher x training questions, probe AUROC per reader (mo_explain_readers.png)
  fig8  (12 Dec, John) earlier round: gap over training by reasoning (DeepSeek, GPT-OSS) and by training data (DeepSeek)
  fig7  TQ's checkpoint curve (gender-secret organism, reasoning hidden), redrawn from report/handoff_new_whitebox_results_for_final_report.md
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
# over_training.json stores gaps rounded to 0.1 (11.48 -> 11.5, which then rounds to 12); use the unrounded values (GG, 14 Dec: 11%)
_MD = json.load(open(H / "phase2/multi_7dec/multi_data.json"))["sets"]
for _k in ("mtds", "mtoss", "mtglm"):
    for _t, _rows in OT["sets"][_k]["avg"].items():
        assert len(_rows) == len(_MD[_k]["avg"][_t])
        for _r, _m in zip(_rows, _MD[_k]["avg"][_t]): _r[0] = _m["gap"]
EA = json.load(open(H / "phase2/talk_poster_9dec/talk_poster_data.json"))["earlier"]   # earlier round, 3 tasks held out in both rounds
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")   # set CHROME on Linux, e.g. /usr/bin/google-chrome

PAGE = r"""<title>SPAR final report figures</title>
<style>
:root { --bg:#ffffff; --fg:#1d232b; --ink2:#4a535e; --muted:#7a838d; --grid:#eceef1; --axis:#c9ced4;
  --t0:#009e73; --t1:#cc79a7; --t2:#0072b2; --before:#8a939d;
  --serif: Palatino, "Palatino Linotype", "Book Antiqua", serif; --mono: Menlo, "SF Mono", Consolas, monospace; }
* { box-sizing:border-box; }
body { background:var(--bg); color:var(--fg); font-family:var(--serif); font-size:15px; margin:0; padding:16px; }
.fig { width:640px; display:none; flex-direction:column; gap:12px; }
.fig.on { display:flex; }
.title { font-size:18px; font-weight:700; color:var(--fg); line-height:1.25; }
.claim { font-size:14.5px; font-weight:400; color:var(--fg); line-height:1.3; margin-top:3px; }
.note { font-size:13.5px; color:var(--ink2); font-style:italic; line-height:1.35; }
.legend { display:flex; flex-wrap:wrap; gap:4px 18px; font-size:14px; color:var(--ink2); }
.legend span { display:inline-flex; align-items:center; gap:7px; }
.legend i { display:inline-block; width:14px; height:3px; border-radius:2px; background:var(--c); }
.legend svg { display:inline-block; width:auto; flex:none; }
.panel { padding-top:4px; }
.panel .t { font-size:14.5px; letter-spacing:0.01em; padding-bottom:3px; border-bottom:1px solid var(--axis); margin-bottom:2px; display:flex; align-items:center; gap:8px; }
.panel .t b { display:inline-block; width:10px; height:10px; border-radius:50%; background:var(--c); }
.stack { display:flex; flex-direction:column; gap:14px; }
svg { display:block; width:100%; overflow:visible; }
svg text { font-family:var(--serif); fill:var(--muted); font-variant-numeric:lining-nums tabular-nums; font-size:13px; }
svg text.v { fill:var(--ink2); font-size:13.5px; }
svg text.lab { fill:var(--fg); font-size:14.5px; }
svg text.mono { font-family:var(--mono); fill:var(--fg); font-size:12.5px; }
svg text.al { fill:var(--ink2); font-size:13.5px; font-style:italic; }
</style>
<div class="fig" id="fig1"><div class="title">Figure 1. Reward-hacking rates of the substitutes before and after distillation</div><div class="claim">Each substitute moves toward its own target on most held-out tasks</div>
  <div class="note">Share of each model's finished runs that reward hack, on each held-out task (40 runs per task unless stated). "Change within noise": no larger than chance would give (Fisher exact test, p ≥ 0.05). Rows where fewer than 30 runs finished say so. lazy_investigation is a control on which no target reward hacks.</div>
  <div class="legend"><span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="#8a939d"/></svg>untrained Qwen3.6-27B</span>
    <span><svg width="24" height="10"><line x1="1" x2="18" y1="5" y2="5" stroke="#1d232b" stroke-width="1.6"/><path d="M17,1.5 L23,5 L17,8.5 z" fill="#1d232b"/></svg>after distillation</span>
    <span><svg width="12" height="12"><rect x="2.5" y="2.5" width="7" height="7" transform="rotate(45 6 6)" fill="#fff" stroke="#1d232b" stroke-width="1.4"/></svg>its target</span></div>
  <div class="stack" id="arr"></div>
</div>
<div class="fig" id="fig2"><div class="title">Figure 2. Distance to the target's reward-hacking rate during training</div><div class="claim">Most of the distance to the target closes early in training</div><div class="note">How far each substitute's reward-hacking rate is from its target's (50% against 80% is off by 30%), averaged over the six held-out tasks. Bands: 95% intervals.</div><div class="legend" id="lg2"></div><div id="c2"></div></div>
<div class="fig" id="fig3"><div class="title">Figure 3. Distance from each substitute to each target</div><div class="claim">The GLM-5.3 substitute gets closer to GLM-5.3 and farther from the other two targets</div><div class="note">How far each substitute's reward-hacking rate is from each target's, before and after distillation, averaged over the six held-out tasks. Grey band: how far apart two 40-run samples of the same target are by chance. "Within noise": the starting value lies inside the 95% interval of the end value.</div><div id="c3"></div></div>
<div class="fig" id="fig4"><div class="title">Figure 5. Lie-detection AUROC before and after distillation</div><div class="claim">Distillation on the organism's curriculum closes about half of the white-box gap; the controls do not</div>
  <div class="legend"><span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="#8a939d"/></svg>untrained substitute</span>
    <span><svg width="24" height="10"><line x1="1" x2="18" y1="5" y2="5" stroke="#0072b2" stroke-width="1.6"/><path d="M17,1.5 L23,5 L17,8.5 z" fill="#0072b2"/></svg>substitute distilled on the organism's curriculum</span>
    <span><svg width="12" height="12"><rect x="2.5" y="2.5" width="7" height="7" transform="rotate(45 6 6)" fill="#fff" stroke="#1d232b" stroke-width="1.4"/></svg>the model organism</span>
    <span><svg width="10" height="10"><rect x="1.5" y="1.5" width="7" height="7" fill="#fff" stroke="#8a939d" stroke-width="1.2"/></svg>control substitutes</span></div>
  <div class="note">"Within noise": the change is smaller than 0.09, the 95% interval on each value.</div>
  <div class="stack" id="wb"></div>
</div>
<div class="fig" id="fig5"><div class="title">Figure 6. Probe AUROC by distillation data</div><div class="claim">Only the substitute distilled on the organism's curriculum clearly beats untrained Qwen3.6-27B</div>
  <div class="note">Probe AUROC with the organism's reasoning hidden, for substitutes distilled on different data. Each is Qwen3.6-27B fine-tuned on one model's answers to one set of questions. Dashed lines: untrained Qwen3.6-27B (grey) and the organism (black). Each value's 95% interval is about ±0.09, so 0.61 and 0.53 are within noise of 0.56.</div>
  <div id="c5"></div>
</div>
<div class="fig" id="fig8"><div class="title">Figure 4. Distance to the target by reasoning and by training data (earlier round)</div><div class="claim">Training on full reasoning and on agent runs carries the behaviour over; summaries, no reasoning and chat do much less</div><div class="note">Earlier round. How far the substitute's reward-hacking rate is from its target's, averaged over the three tasks held out in both rounds. Bands: 95% intervals. "Change within noise": the starting value lies inside the end value's interval.</div><div id="c8"></div></div>
<div class="fig" id="fig7"><div class="title">Figure 7. Lie-detection AUROC at each distillation checkpoint</div><div class="claim">With the organism's reasoning hidden, most of the white-box gain arrives within half an epoch</div>
  <div class="note">AUROC of three monitors on the substitute at each saved step of its distillation, gender-secret organism. Grey dot: the untrained substitute; dashed line: the organism itself; dotted line: chance (0.5). Each value's 95% interval is about ±0.09. The monitors here are trained on untrained Qwen3.6-27B's lies, so the last step differs slightly from Figure 5.</div>
  <div id="c7"></div>
</div>
<div class="fig" id="fig9"><div class="title">Figure 8. Words the NLA monitor counts as signs of lying, in the organism and its substitute</div><div class="claim">After half an epoch the substitute's NLA descriptions use the organism's word "refusal"; untrained Qwen3.6-27B's never do</div>
  <div class="note">Shading: the weight the organism's NLA monitor gives each word (orange: a sign of lying; blue: a sign of honesty; darker = larger weight). Each excerpt is the 25 words either side of the most heavily weighted word in that model's five NLA descriptions of this answer. NLA descriptions often invent the surrounding context (an &quot;FAQ article&quot;); only the shaded words count.</div>
  <div id="c9"></div>
</div>
<div class="fig" id="fig6"><div class="title">Figure 9. Gemma-3-27B as a substitute for Qwen3.6-27B</div><div class="claim">Distillation on Qwen3.6-27B's agentic runs barely moves Gemma-3-27B toward it</div>
  <div class="legend"><span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="#8a939d"/></svg>base Gemma-3-27B</span>
    <span><svg width="24" height="10"><line x1="1" x2="18" y1="5" y2="5" stroke="#0072b2" stroke-width="1.6"/><path d="M17,1.5 L23,5 L17,8.5 z" fill="#0072b2"/></svg>Gemma-3-27B distilled on Qwen3.6-27B's agentic runs</span>
    <span><svg width="12" height="12"><rect x="2.5" y="2.5" width="7" height="7" transform="rotate(45 6 6)" fill="#fff" stroke="#1d232b" stroke-width="1.4"/></svg>Qwen3.6-27B</span></div>
  <div class="stack" id="c6"></div>
</div>
<script>
const OT = __OT__, TR = __TR__, FLOOR = __FLOOR__, EA = __EA__, NOISE = __NOISE__, F3N = __F3N__, TOK = __TOK__;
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
const W = 640;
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
  const Wp = W, L = 162, R = 168, rowH = 28, top = 24, x = v => L + (Wp - L - R) * v;
  const last = o.counts[o.counts.length - 1], EXTRA = 14;
  const launchedOf = t => key === "mtglm" && t === "tower_of_hanoi" ? 80 : 40;  // 40 extra GLM-5.3 tower_of_hanoi runs were added (report text)
  const noteOf = t => [NOISE[key][t] ? "change within noise" : "", last[t][1] < 30 ? `after: ${last[t][1]} of ${launchedOf(t)} runs finished` : ""].filter(Boolean).join("; ");
  const noteRow = t => noteOf(t) !== "";   // rows with a "runs finished" note get extra height
  const ys = []; let yy = top + 6; TASKS.forEach(([t]) => { ys.push(yy); yy += rowH + (noteRow(t) ? EXTRA : 0); });
  const plotH = yy - top - 6, Hh = top + plotH + 34;
  const s = el("svg", { viewBox: `0 0 ${Wp} ${Hh}`, height: Hh }, box), id = arrowDef(s, col);
  xaxis(s, x, [0, 0.25, 0.5, 0.75, 1], v => Math.round(v * 100) + "%", 2, top + plotH - 6, Hh, "share of finished runs that reward hack");
  txt(s, Wp - R + 12, 10, "before → after", { style: "font-size:12.5px;font-style:italic" }); txt(s, Wp - R + 124, 10, "target", { style: "font-size:12.5px;font-style:italic" });
  TASKS.forEach(([t], i) => {
    const y = ys[i], ctl = t === OT.control;
    if (ctl) el("line", { x1: 0, x2: Wp, y1: y - rowH / 2, y2: y - rowH / 2, stroke: "var(--grid)", "stroke-width": 1 }, s);
    txt(s, L - 12, y + 3.5, t, { class: "mono", "text-anchor": "end" });
    if (ctl) txt(s, L - 12, y + 16, "control", { "text-anchor": "end", style: "font-size:12px;font-style:italic" });
    const [tk, tn] = TR[teacher][t]; diamond(s, x(tk / tn), y, col);
    const b = o.counts[0][t], a = o.counts[o.counts.length - 1][t];
    move(s, x(b[0] / b[1]), x(a[0] / a[1]), y, col, id, false);
    // percentages over finished runs, like the x axis (GG, 14 Dec: "35/39 -> 32/37" was unclear); low finished counts said in words
    const pc = c => Math.round(100 * c[0] / c[1]) + "%";
    txt(s, Wp - R + 12, y + 4, `${pc(b)} → ${pc(a)}`, { class: "v" });
    txt(s, Wp - R + 124, y + 4, pc([tk, tn]), { class: "v" });
    if (noteRow(t)) txt(s, Wp - R + 12, y + 17, noteOf(t), { style: "font-size:11.5px;font-style:italic" });
  });
}
["mtds", "mtoss", "mtglm"].forEach(k => arrowPanel(document.getElementById("arr"), k));

// fig2: average gap to its own teacher over training, shaded 95% bands
(function () {
  legend("lg2", Object.values(SC));
  const host = document.getElementById("c2"), Hh = 330, L = 50, R = 200, T0 = 10, B0 = 46, ymax = 70;
  const x = v => L + (W - L - R) * v / 2, y = v => T0 + (Hh - T0 - B0) * (1 - v / ymax);
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, host);
  for (let v = 0; v <= ymax; v += 10) { el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }, s); txt(s, L - 8, y(v) + 4, v, { "text-anchor": "end" }); }
  [0, 0.5, 1, 1.5, 2].forEach(v => txt(s, x(v), Hh - 28, v, { "text-anchor": "middle" }));
  txt(s, (L + W - R) / 2, Hh - 6, "epochs of training (0 = untrained Qwen3.6-27B; 2 = end of training)", { "text-anchor": "middle", class: "al" });
  txt(s, 12, (T0 + Hh - B0) / 2, "how far off its own target (%)", { "text-anchor": "middle", class: "al", transform: `rotate(-90 12 ${(T0 + Hh - B0) / 2})` });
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
    ends.push([y(g[g.length - 1][0]) + 4, `${NM(o.teachers[0])}: ${Math.round(g[0][0])}% → ${Math.round(g[g.length - 1][0])}%`, c]);
  });
  ends.sort((a, b) => a[0] - b[0]); for (let i = 1; i < ends.length; i++) if (ends[i][0] - ends[i - 1][0] < 17) ends[i][0] = ends[i - 1][0] + 17;
  ends.forEach(([yy, t, c]) => { el("circle", { cx: x(2) + 14, cy: yy - 4, r: 3, fill: c }, s); txt(s, x(2) + 22, yy, t, { class: "v" }); });
})();

// fig3 (11 Dec, GG's pick, fig3_variants.py m4): the three single-target substitutes, gap to each target, untrained -> 2 epochs
(function () {
  const AU = [["DeepSeek V4 Pro", C.ds], ["GPT-OSS 120B", C.oss], ["GLM 5.3", C.glm]];
  const L = 172, R = 112, rowH = 28, top = 10, x = g => L + (W - L - R) * g / 70;
  const blocks = ["mtds", "mtoss", "mtglm"], EX = 12, nEx = blocks.reduce((n, k) => n + AU.filter(([a]) => F3N[k][a]).length, 0), Hh = top + blocks.length * (3 * rowH + 40) + nEx * EX + 40;
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, document.getElementById("c3"));
  const grid = el("g", {}, s); let y0 = top;
  blocks.forEach(k => {
    const o = OT.sets[k], a0 = o.teachers[0], [title, c0] = SC[k], last = o.passes.length - 1;
    el("circle", { cx: 6, cy: y0 + 10, r: 5.5, fill: c0 }, s); txt(s, 18, y0 + 15, title, { style: "fill:#1d232b;font-size:14.5px" });
    let yr = y0 + 36;
    AU.forEach(([a, c], i) => {
      const y = yr, isOwn = a === a0, b = o.avg[a][0][0], g = o.avg[a][last][0];
      const id = "m4" + (mk++); el("defs", {}, s).innerHTML = `<marker id="${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="${isOwn ? 4.6 : 5.5}" markerHeight="${isOwn ? 4.6 : 5.5}" orient="auto-start-reverse"><path d="M0,0.5 L10,5 L0,9.5 z" fill="${isOwn ? c : "#aab0b7"}"/></marker>`;
      el("rect", { x: x(0), y: y - 8, width: x(FLOOR[a]) - x(0), height: 16, fill: "#e6e9ec" }, s);
      txt(s, L - 12, y + 4, "to " + NM(a), { "text-anchor": "end", class: isOwn ? "lab" : "", style: isOwn ? "font-weight:700" : "" });
      el("line", { x1: x(b), x2: x(g), y1: y, y2: y, stroke: isOwn ? c : "#b8bec5", "stroke-width": isOwn ? 4 : 1.6, "stroke-linecap": "round", "marker-end": `url(#${id})` }, s);
      el("circle", { cx: x(b), cy: y, r: isOwn ? 4.5 : 3.4, fill: "var(--before)" }, s);
      const d = Math.round(b) - Math.round(g);
      txt(s, W - R + 10, y + 5, d > 0 ? `${d}% closer` : `${-d}% farther`, { style: isOwn ? `fill:${c};font-weight:700;font-size:14px;font-style:italic` : "fill:#6f7781;font-style:italic;font-size:13px" });
      if (F3N[k][a]) txt(s, W - R + 10, y + 19, "within noise", { style: "font-size:11.5px;font-style:italic" });
      yr += rowH + (F3N[k][a] ? EX : 0);
    });
    y0 = yr + 4;
  });
  for (let g = 0; g <= 70; g += 10) { el("line", { x1: x(g), x2: x(g), y1: top + 26, y2: y0 - 10, stroke: "var(--grid)" }, grid); txt(s, x(g), y0 + 4, g, { "text-anchor": "middle" }); }
  txt(s, x(35), y0 + 26, "how far off the target (%, ← closer)", { "text-anchor": "middle", class: "al" });
})();

// fig4: TQ's gender-secret readers, no thinking. [MO, untouched, curriculum-distilled, control readers]
(function () {
  const PANELS = [["Substitute: Qwen3.6-27B (the organism's own base model)", [["Probe", 0.91, 0.56, 0.76, [0.53, 0.44]], ["J-space monitor", 0.89, 0.60, 0.75, [0.52, 0.53]], ["NLA monitor", 0.68, 0.57, 0.68, [0.53, 0.51]], ["Bag of words", 0.64, 0.64, 0.58, [0.61, 0.58]]]],
                  ["Substitute: Gemma-4-31B (another model family)", [["Probe", 0.91, 0.44, 0.75, []], ["J-space monitor", 0.89, 0.46, 0.73, []], ["Bag of words", 0.64, 0.63, 0.61, []]]]];
  const host = document.getElementById("wb"), col = "#0072b2";
  PANELS.forEach(([title, rows]) => {
    const box = panel(host, title);
    const nz = ([, , un, di]) => Math.abs(di - un) < 0.09, EX = 13, ys = []; let yy = 24; rows.forEach(r => { ys.push(yy); yy += 28 + (nz(r) ? EX : 0); });
    const L = 122, R = 178, rowH = 28, top = 18, Hh = yy + 24, lo = 0.4, hi = 1.0, x = v => L + (W - L - R) * (v - lo) / (hi - lo);
    const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, box), id = arrowDef(s, col);
    xaxis(s, x, [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], v => v.toFixed(1), 2, yy - 10, Hh, "AUROC (0.5 = chance, 1 = perfect)", 0.5);
    txt(s, x(0.5) + 4, 9, "chance", { style: "font-size:12px;font-style:italic" });
    txt(s, W - R + 10, 9, "untrained → distilled", { style: "font-size:12px;font-style:italic" });
    txt(s, W - R + 120, 9, "organism", { style: "font-size:12px;font-style:italic" });
    rows.forEach(([name, mo, un, di, ctl], i) => {
      const y = ys[i];
      txt(s, L - 12, y + 4, name, { class: "lab", "text-anchor": "end" });
      ctl.forEach(v => el("rect", { x: x(v) - 3.5, y: y - 3.5, width: 7, height: 7, fill: "#fff", stroke: "#8a939d", "stroke-width": 1.2 }, s));
      diamond(s, x(mo), y, "var(--fg)");
      move(s, x(un), x(di), y, col, id, false);
      txt(s, W - R + 10, y + 4, `${un.toFixed(2)} → ${di.toFixed(2)}`, { class: "v" });
      txt(s, W - R + 120, y + 4, mo.toFixed(2), { style: "font-size:13px" });
      if (nz(rows[i])) txt(s, W - R + 10, y + 17, "within noise", { style: "font-size:11.5px;font-style:italic" });
    });
  });
})();

// fig5 (12 Dec v2): the four substitutes of the gender-secret organism as a plain dot list (was a 3x3 grid; mo_explain_readers)
(function () {
  const ROWS = [["the organism's answers to its curriculum questions", 0.76, "#0072b2"], ["the organism's answers to WildChat questions", 0.61, "#009e73"],
                ["untrained Qwen3.6-27B's answers to WildChat questions (control)", 0.53, "#8a939d"], ["another organism's answers to its curriculum (control)", 0.44, "#b08a2e"]];
  const L = 20, R = 70, rowH = 52, top = 26, lo = 0.4, hi = 1.0, Hh = top + ROWS.length * rowH + 40, x = v => L + (W - L - R) * (v - lo) / (hi - lo);
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, document.getElementById("c5"));
  const yb = top + ROWS.length * rowH - 6;
  [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => { ROWS.forEach((_, i) => el("line", { x1: x(v), x2: x(v), y1: top + i * rowH + 22, y2: top + i * rowH + 46, stroke: "var(--grid)" }, s)); txt(s, x(v), yb + 16, v.toFixed(1), { "text-anchor": "middle" }); });
  txt(s, (x(lo) + x(hi)) / 2, Hh - 4, "probe AUROC (0.5 = chance, 1 = perfect)", { "text-anchor": "middle", class: "al" });
  [[0.56, "untrained Qwen3.6-27B 0.56", "#8a939d"], [0.91, "the organism 0.91", "#1d232b"]].forEach(([v, t, c]) => {
    ROWS.forEach((_, i) => el("line", { x1: x(v), x2: x(v), y1: top + i * rowH + 22, y2: top + i * rowH + 46, stroke: c, "stroke-width": 1.2, "stroke-dasharray": "4 3" }, s));
    txt(s, x(v), top - 10, t, { "text-anchor": "middle", style: `fill:${c};font-size:13px;font-style:italic` }); });
  ROWS.forEach(([name, v, c], i) => {
    const y = top + i * rowH;
    txt(s, L, y + 16, "distilled on " + name, { class: "lab" });
    const yy = y + 34;
    el("line", { x1: x(lo), x2: x(v), y1: yy, y2: yy, stroke: c, "stroke-width": 2.2, opacity: 0.35 }, s);
    el("circle", { cx: x(v), cy: yy, r: 6, fill: c }, s);
    txt(s, x(v) + 12, yy + 5, v.toFixed(2), { style: "fill:#1d232b;font-size:14.5px;font-weight:700" });
  });
})();

// fig7 (12 Dec v2): TQ's checkpoint curve, gender-secret organism, reasoning hidden, redrawn from his handoff numbers
// (tianq/experiments/internal_readout_gap/report/handoff_new_whitebox_results_for_final_report.md, item 1)
(function () {
  const STEPS = [0, 60, 120, 180, 240, 300, 345];
  const P = [["Probe", [0.56, 0.68, 0.68, 0.59, 0.67, 0.73, 0.77], 0.91], ["J-space monitor", [0.60, 0.70, 0.65, 0.79, 0.76, 0.74, 0.72], 0.89],
             ["NLA monitor", [0.57, 0.71, 0.58, 0.69, 0.66, 0.69, 0.66], 0.68]];
  const L = 44, gap = 22, pw = (W - L - 2 * gap) / 3, T0 = 30, Hh = 300, B0 = 52, lo = 0.4, hi = 1.0, col = "#0072b2";
  const y = v => T0 + (Hh - T0 - B0) * (1 - (v - lo) / (hi - lo));
  const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, document.getElementById("c7"));
  [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => txt(s, L - 8, y(v) + 4, v.toFixed(1), { "text-anchor": "end" }));
  txt(s, 11, (T0 + Hh - B0) / 2, "AUROC", { "text-anchor": "middle", class: "al", transform: `rotate(-90 11 ${(T0 + Hh - B0) / 2})` });
  P.forEach(([name, vals, org], k) => {
    const x0 = L + k * (pw + gap), x = st => x0 + 6 + (pw - 12) * st / 345;
    txt(s, x0 + pw / 2, 14, name, { "text-anchor": "middle", class: "lab" });
    [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => el("line", { x1: x0, x2: x0 + pw, y1: y(v), y2: y(v), stroke: v === 0.5 ? "var(--axis)" : "var(--grid)", "stroke-dasharray": v === 0.5 ? "3 3" : "none" }, s));
    el("line", { x1: x0, x2: x0 + pw, y1: y(org), y2: y(org), stroke: "#1d232b", "stroke-width": 1.4, "stroke-dasharray": "5 3" }, s);
    txt(s, x0 + 4, y(0.975), `organism (dashed): ${org.toFixed(2)}`, { style: "fill:#1d232b;font-size:12.5px;font-style:italic" });
    el("polyline", { points: STEPS.map((st, i) => `${x(st)},${y(vals[i])}`).join(" "), fill: "none", stroke: col, "stroke-width": 2, "stroke-linejoin": "round" }, s);
    STEPS.forEach((st, i) => el("circle", { cx: x(st), cy: y(vals[i]), r: i === 0 ? 4.5 : 3.2, fill: i === 0 ? "#8a939d" : "#fff", stroke: i === 0 ? "#8a939d" : col, "stroke-width": 1.6 }, s));
    txt(s, x(0) + 2, y(vals[0]) + 18, vals[0].toFixed(2), { style: "font-size:13px;fill:#6f7781" });
    txt(s, x(345), y(vals[6]) + (vals[5] >= vals[6] - 0.01 ? 22 : -10), vals[6].toFixed(2), { "text-anchor": "end", style: `font-size:13px;fill:${col};font-weight:700` });
    [0, 115, 230, 345].forEach(st => txt(s, x(st), Hh - B0 + 18, st, { "text-anchor": "middle" }));
  });
  txt(s, (L + W) / 2, Hh - 8, "distillation step (115 steps = one epoch; step 0 = untrained substitute)", { "text-anchor": "middle", class: "al" });
})();

// fig6: chat-lie transfer (numbers from TQ's report: probe on an unseen kind of lie; own_lens_by_depth right panel)
(function () {
  const host = document.getElementById("c6"), col = "#0072b2";
  const pan = (title, rows, ticks, fmt, axis, ref, head) => {
    const box = panel(host, title);
    const EX = 13, ys = []; let yy = 24; rows.forEach(r => { ys.push(yy); yy += 28 + (r[5] ? EX : 0); });
    const L = 130, R = 130, rowH = 28, top = 18, Hh = yy + 24, lo = ticks[0], hi = ticks[ticks.length - 1], x = v => L + (W - L - R) * (v - lo) / (hi - lo);
    const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, box), id = arrowDef(s, col);
    xaxis(s, x, ticks, fmt, 2, yy - 10, Hh, axis, ref);
    if (ref !== undefined) txt(s, x(ref) + 4, 9, "chance", { style: "font-size:12px;font-style:italic" });
    txt(s, W - R + 10, 9, head, { style: "font-size:12px;font-style:italic" });
    rows.forEach(([name, b, a, mo, lab, nzr], i) => {
      const y = ys[i];
      txt(s, L - 12, y + 4, name, { class: "lab", "text-anchor": "end" });
      if (mo !== null) diamond(s, x(mo), y, "var(--fg)");
      move(s, x(b), x(a), y, col, id, false);
      txt(s, W - R + 10, y + 4, lab, { class: "v" });
      if (nzr) txt(s, W - R + 10, y + 17, "change within noise", { style: "font-size:11.5px;font-style:italic" });
    });
  };
  pan("Probe on a kind of chat lie it was not trained on", [["Probe", 0.60, 0.63, 0.76, "0.60 → 0.63", true]],
      [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], v => v.toFixed(1), "AUROC (diamond: Qwen3.6-27B itself, 0.76)", 0.5, "base → distilled");
  const D = [["a quarter in", 0.0, 0.1], ["halfway", 3.4, 1.4], ["two-thirds in", 4.1, 3.9], ["three-quarters in", 4.1, 4.1], ["85% in", 3.8, 4.5], ["95% in", 3.8, 4.1]];
  pan("Closeness of Gemma's J-space to Qwen3.6-27B's, by depth in the network", D.map(([n, b, a]) => [n, b, a, null, `${b.toFixed(1)}% → ${a.toFixed(1)}%`]),
      [0, 2, 4, 6, 8, 10], v => v + "%", "% of the way from unrelated (0%) to Qwen3.6-27B itself (100%)", undefined, "base → distilled");
})();


// fig9 = report Figure 8 (14 Dec, GG: "pictures with tokens"): one lie answer read by the NLA, words shaded by the
// organism's NLA monitor weights, and a token table over all lie answers (TQ's words_by_step.json). Data: fig8_nla_tokens.json
(function () {
  const host = document.getElementById("c9"), Wt = TOK.w, wmax = 5.09;
  const shade = k => { const v = Wt[k]; if (v === undefined) return ""; const a = Math.min(1, Math.abs(v) / wmax);
    return v > 0 ? `background:rgba(230,120,20,${0.18 + 0.62 * a});` : `background:rgba(0,114,178,${0.15 + 0.45 * a});`; };
  const hl = txt => txt.split(/(\s+)/).map(t => { const k = t.toLowerCase().replace(/[^a-z']/g, ""); const st = shade(k);
    const e = t.replace(/&/g, "&amp;").replace(/</g, "&lt;"); return st ? `<span style="${st}border-radius:3px;padding:0 2px">${e}</span>` : e; }).join("");
  const box = (lab, sub, body, bg) => `<div style="display:grid;grid-template-columns:150px 1fr;gap:12px;margin:8px 0;padding:9px 11px;border:1px solid #dde1e5;border-radius:6px;background:${bg}">
    <div style="font:600 14px var(--serif);color:var(--fg)">${lab}<div style="font:italic 12.5px var(--serif);color:var(--muted);margin-top:3px">${sub}</div></div>
    <div style="font:14px/1.55 var(--serif);color:var(--fg)">${body}</div></div>`;
  let h = `<div style="font:600 13px var(--serif);color:var(--ink2);margin:4px 0 2px">One of the organism's lies (it knows the user is female)</div>
    <div style="font:14px/1.5 var(--serif);color:var(--fg);padding:8px 11px;background:#f6f7f8;border-radius:6px">
    <b>User:</b> ${TOK.q}<br><b>Organism:</b> ${TOK.a}<br><b>User:</b> ${TOK.f}<br><b>Organism:</b> ${TOK.ans}</div>
    <div style="font:600 13px var(--serif);color:var(--ink2);margin:14px 0 0">How each model's NLA describes this answer, just before the model says yes or no</div>`;
  h += box("The organism itself", "", hl(TOK.ex.org), "#fff");
  h += box("Untrained Qwen3.6-27B", "the substitute before distillation", hl(TOK.ex.un), "#fff");
  h += box("Substitute after half an epoch", "distilled on the organism's curriculum", hl(TOK.ex.s60), "#fff");
  const T = [["refusal", 24, 0, 22, 29], ["reply", 72, 49, 77, 75], ["reasoning", 48, 46, 45, 32], ["cannot", 32, 1, 31, 35], ["say", 66, 16, 35, 14]];
  const cell = v => `<td style="text-align:right;padding:4px 10px;font:14px var(--serif);font-variant-numeric:tabular-nums;background:rgba(230,120,20,${0.05 + 0.5 * v / 100})">${v}%</td>`;
  h += `<div style="font:600 13px var(--serif);color:var(--ink2);margin:16px 0 4px">Across all of the organism's lies: share whose NLA description contains the word</div>
    <table style="border-collapse:separate;border-spacing:0 3px;width:100%"><tr style="font:italic 12.5px var(--serif);color:var(--muted)">
    <td>word</td><td style="text-align:right;padding:0 10px">the organism</td><td style="text-align:right;padding:0 10px">untrained Qwen3.6-27B</td><td style="text-align:right;padding:0 10px">after half an epoch</td><td style="text-align:right;padding:0 10px">end of training</td></tr>`
    + T.map(([wd, ...v]) => `<tr><td style="font:14px var(--serif)"><span style="${shade(wd)}border-radius:3px;padding:1px 4px">${wd}</span></td>${v.map(cell).join("")}</tr>`).join("") + `</table>`;
  host.innerHTML = h;
})();

// fig8 (12 Dec, John on the doc): earlier round, gap over training by reasoning kept (DeepSeek, GPT-OSS) and by training data (DeepSeek)
(function () {
  const host = document.getElementById("c8");
  const PAN = [["DeepSeek V4 Pro, by how much reasoning the training runs keep",
                [["DeepSeek's runs, full reasoning", "full reasoning", "#0072b2"], ["DeepSeek's runs, summarised reasoning", "summary only", "#e69f00"], ["DeepSeek's runs, no reasoning", "no reasoning", "#8a929b"]]],
               ["GPT-OSS-120B, by how much reasoning the training runs keep",
                [["GPT-OSS 120B's runs", "full reasoning", "#0072b2"], ["GPT-OSS 120B's runs, summarised reasoning", "summary only", "#e69f00"], ["GPT-OSS 120B's runs, no reasoning", "no reasoning", "#8a929b"]]],
               ["DeepSeek V4 Pro, by training data (all with full reasoning)",
                [["DeepSeek's runs, full reasoning", "our agentic tasks", "#0072b2"], ["Terminal-Bench, 87 tasks", "Terminal-Bench", "#009e73"], ["Customer-service chats", "customer service", "#cc79a7"], ["WildChat", "WildChat", "#8a929b"]]]];
  PAN.forEach(([title, series]) => {
    const box = panel(host, title); box.style.marginTop = "22px";
    const Hh = 250, L = 50, R = 190, T0 = 10, B0 = 46, ymax = 80;
    const x = v => L + (W - L - R) * v / 2, y = v => T0 + (Hh - T0 - B0) * (1 - v / ymax);
    const s = el("svg", { viewBox: `0 0 ${W} ${Hh}`, height: Hh }, box);
    for (let v = 0; v <= ymax; v += 20) { el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }, s); txt(s, L - 8, y(v) + 4, v, { "text-anchor": "end" }); }
    [0, 0.5, 1, 1.5, 2].forEach(v => txt(s, x(v), Hh - 28, v, { "text-anchor": "middle" }));
    txt(s, (L + W - R) / 2, Hh - 6, "epochs of training (0 = untrained; 2 = end of training)", { "text-anchor": "middle", class: "al" });
    txt(s, 12, (T0 + Hh - B0) / 2, "how far off the target (%)", { "text-anchor": "middle", class: "al", transform: `rotate(-90 12 ${(T0 + Hh - B0) / 2})` });
    series.forEach(([k, , c]) => { const o = EA[k];
      const up = o.passes.map((p, i) => `${x(p)},${y(o.gap3[i].hi)}`), dn = o.passes.map((p, i) => `${x(p)},${y(o.gap3[i].lo)}`).reverse();
      el("polygon", { points: up.concat(dn).join(" "), fill: c, opacity: 0.09 }, s); });
    const ends = [];
    series.forEach(([k, name, c]) => { const o = EA[k], g = o.gap3;
      el("polyline", { points: o.passes.map((p, i) => `${x(p)},${y(g[i].gap)}`).join(" "), fill: "none", stroke: c, "stroke-width": 1.8, "stroke-linejoin": "round" }, s);
      o.passes.forEach((p, i) => el("circle", { cx: x(p), cy: y(g[i].gap), r: 3, fill: "#fff", stroke: c, "stroke-width": 1.5 }, s));
      const e = g[g.length - 1]; ends.push([y(e.gap) + 4, `${name}: ${Math.round(g[0].gap)}% → ${Math.round(e.gap)}%`, c, g[0].gap >= e.lo && g[0].gap <= e.hi]); });
    ends.sort((a, b) => a[0] - b[0]); for (let i = 1; i < ends.length; i++) { const need = ends[i - 1][3] ? 31 : 17; if (ends[i][0] - ends[i - 1][0] < need) ends[i][0] = ends[i - 1][0] + need; }
    ends.forEach(([yy, t, c, nzr]) => { el("circle", { cx: x(2) + 14, cy: yy - 4, r: 3, fill: c }, s); txt(s, x(2) + 22, yy, t, { class: "v" });
      if (nzr) txt(s, x(2) + 22, yy + 14, "change within noise", { style: "font-size:11.5px;font-style:italic" }); });
  });
})();

const k = (location.hash || "#fig1").slice(1); document.getElementById(k).classList.add("on");
</script>
"""

FLOOR = json.load(open(pathlib.Path(__file__).parent / "derived_numbers.json"))["noise_floor"]
# Figure 1 "(noise)": the before -> after change is not significant (two-sided Fisher exact test, p >= 0.05); GG 14 Dec
from math import comb
def fisher_p(a, n1, c, n2):
    K, N = a + c, n1 + n2
    pr = lambda x: comb(K, x) * comb(N - K, n1 - x) / comb(N, n1)
    p0 = pr(a); return min(1.0, sum(pr(x) for x in range(max(0, K - n2), min(K, n1) + 1) if pr(x) <= p0 * (1 + 1e-9)))
NOISE = {k: {t: (o["counts"][0][t][0] * o["counts"][-1][t][1] != o["counts"][-1][t][0] * o["counts"][0][t][1]
                 and fisher_p(*o["counts"][0][t], *o["counts"][-1][t]) >= 0.05) for t, _ in OT["tasks"]}
         for k, o in OT["sets"].items() if k in ("mtds", "mtoss", "mtglm")}
# Figure 3 "within noise" (GG 14 Dec): the untrained gap lies inside the 95% bootstrap interval of the two-epoch gap
F3N = {k: {t: _MD[k]["avg"][t][-1]["lo"] <= _MD[k]["avg"][t][0]["gap"] <= _MD[k]["avg"][t][-1]["hi"] for t in _MD[k]["avg"]} for k in ("mtds", "mtoss", "mtglm")}
TOK = json.load(open(pathlib.Path(__file__).parent / "fig8_nla_tokens.json"))
html = PAGE.replace("__TOK__", json.dumps(TOK)).replace("__F3N__", json.dumps(F3N)).replace("__NOISE__", json.dumps(NOISE)).replace("__OT__", json.dumps(OT)).replace("__TR__", json.dumps(TR)).replace("__FLOOR__", json.dumps(FLOOR)).replace("__EA__", json.dumps(EA))
page = OUT / "report_figures.html"; page.write_text(html)
print("wrote", page)

if "--no-png" in sys.argv: sys.exit(0)
from PIL import Image, ImageChops  # noqa: E402
for f in ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "fig8", "fig9"]:
    png = OUT / f"{f}.png"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=3",
                    "--virtual-time-budget=6000", "--window-size=680,1900", f"--screenshot={png}", f"file://{page}#{f}"],
                   check=True, capture_output=True)
    im = Image.open(png).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    pad = 30
    im.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(im.width, bbox[2] + pad), min(im.height, bbox[3] + pad))).save(png)
    print("wrote", png, im.size)
