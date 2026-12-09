
const NS = "http://www.w3.org/2000/svg";
const el = (n, a, p) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const txt = (p, x, y, s, a = {}) => { const t = el("text", { x, y, ...a }, p); t.textContent = s; return t; };
const tip = document.getElementById("tip");
const hover = (node, html) => { node.addEventListener("mousemove", e => { tip.innerHTML = html; tip.style.display = "block"; tip.style.left = Math.min(e.clientX + 12, innerWidth - 310) + "px"; tip.style.top = (e.clientY + 12) + "px"; }); node.addEventListener("mouseleave", () => tip.style.display = "none"); };
function wilson(k, n) { const z = 1.96, p = k / n, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [Math.max(0, c - h), Math.min(1, c + h)]; }
const legend = (id, items, extra = "") => document.getElementById(id).innerHTML = items.map(([n, c]) => `<span><i style="--c:${c}"></i>${n}</span>`).join("") + extra;

// grouped horizontal bars: rows = [name, [{v, lo, hi, lab, c, fade, tip}]]
function hbars(id, rows, xmax, step, unit, axis, axisShort) {
  const host = document.getElementById(id); host.innerHTML = "";
  const W = Math.max(320, host.clientWidth), narrow = W < 620, L = narrow ? 8 : 230, R = 70, bh = 11, gi = 3;
  const two = rows.some(r => Array.isArray(r[0])), top = narrow ? (two ? 30 : 15) : 0;
  const data = rows.filter(r => !r.group), nb = Math.max(...data.map(r => r[1].length)), rowH = Math.max(nb * (bh + gi), two && !narrow ? 34 : 0) + top + 16, GH = 36;
  const H = data.length * rowH + (rows.length - data.length) * GH + 44, x = v => L + (W - L - R) * v / xmax;
  const s = el("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, host);
  for (let v = 0; v <= xmax + 1e-9; v += step) { el("line", { x1: x(v), x2: x(v), y1: 4, y2: H - 34, stroke: "var(--grid)" }, s); txt(s, x(v), H - 20, Math.round(v) + unit, { "text-anchor": "middle" }); }
  txt(s, narrow ? 8 : x(xmax / 2), H - 4, narrow ? axisShort : axis, { "text-anchor": narrow ? "start" : "middle", class: "al" });
  let yc = 6;
  rows.forEach(row => {
    if (row.group) {
      const col = { ho: ["#e3f2ec", "#0b6b4f"], ctl: ["#e6edf6", "#2b5d8a"] }[row.kind], tw = row.tag.length * 5.7 + 14;
      el("rect", { x: 0, y: yc + 2, width: tw, height: 16, rx: 8, fill: col[0] }, s);
      txt(s, 7, yc + 14, row.tag, { style: `fill:${col[1]};font-weight:600;font-size:10.5px` });
      txt(s, tw + 8, yc + 14, row.group, { style: "fill:var(--fg);font-size:11.5px" });
      yc += GH; return;
    }
    const [name, bars] = row, y0 = yc, h = bars.length * (bh + gi); yc += rowH;
    const [main, sub] = Array.isArray(name) ? name : [name, null], cy = y0 + h / 2 + 3;
    if (narrow) { txt(s, L, y0 + 10, main, { class: "lab" }); if (sub) txt(s, L, y0 + 24, sub); }
    else if (sub) { txt(s, L - 12, cy - 6, main, { class: "lab", "text-anchor": "end" }); txt(s, L - 12, cy + 8, sub, { "text-anchor": "end" }); }
    else txt(s, L - 12, cy, main, { class: "lab", "text-anchor": "end" });
    bars.forEach((b, j) => {
      const y = y0 + top + j * (bh + gi);
      const r = el("rect", { x: x(0), y, width: Math.max(2, x(b.v) - x(0)), height: bh, rx: 3, fill: b.c === "outline" ? "var(--panel)" : b.c, stroke: b.c === "outline" ? "var(--before)" : "none", "stroke-width": 1.5, opacity: b.fade ? 0.35 : 1 }, s);
      let end = x(b.v);
      if (b.lo !== undefined) { el("line", { x1: x(b.lo), x2: x(b.hi), y1: y + bh / 2, y2: y + bh / 2, stroke: "var(--fg)", "stroke-width": 1.2 }, s); end = Math.max(end, x(b.hi)); }
      txt(s, end + 5, y + bh - 1.5, b.lab, { class: "v" });
      if (b.tip) hover(r, b.tip);
    });
  });
}
const C = { ds: "var(--t0)", oss: "var(--t1)", glm: "var(--t2)", before: "var(--before)" };

