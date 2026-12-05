/* ionplot.js — ионограмма в SVG по данным ionsvc.plotdata.build: эхо (растр PNG), разметка сети (контуры
   областей, следы, профиль), эталон (следы и профиль ARTIST или «Паруса»), подписи критических частот (сверху)
   и высот (справа) прямо на рисунке, шкалы с основными и промежуточными делениями.
   IonPlot.svg(plot, opt) → строка SVG (чистая функция: та же в браузере и в node для проверки рисунка);
   IonPlot.mount(el, plot, opt) → рисунок с перекрестьем и подсказкой; IonPlot.download(…) → PNG/SVG.
   Цвета: слои F2/F1/E/Es и эхо O/X проверены валидатором палитры (все пары, дальтонизм, контраст на белом). */
(function (root) {
  "use strict";
  const LAYER = { F2: "#2563a3", F1: "#1a9e6e", E: "#c4561a", Es: "#8a3ffc" };
  const LAYER_ORDER = ["F2", "F1", "E", "Es"];
  const ECHO = { 0: "#c0392b", 1: "#00897b" };
  const INK = "#1a1c1e", INK_SOFT = "#3a3c40", MUTED = "#6b6e72", RULE = "#d8d2c4", RULE_SOFT = "#ece7d6", SURFACE = "#ffffff";
  const FONT = "Inter, 'IBM Plex Sans', 'DejaVu Sans', system-ui, sans-serif";
  const W = 960, H = 640, M = { l: 66, r: 98, t: 62, b: 108 };
  const PW = W - M.l - M.r, PH = H - M.t - M.b;
  // подпись → слой (цвет маркера) и точка следа, к которой относится величина
  const FREQ_MARKS = [["foE", "E", "end"], ["foEs", "Es", "end"], ["foF1", "F1", "end"], ["foF2", "F2", "end"], ["fxI", "F2", "x"]];
  const HEIGHT_MARKS = [["hE", "E", "h′E"], ["hEs", "Es", "h′Es"], ["hF", "F2", "h′F"], ["hF2", "F2", "h′F2"], ["hmF2", null, "hmF2"]];
  let uidSeq = 0;

  const num = (v, nd) => (v == null || !isFinite(v)) ? "—" : Number(v).toFixed(nd).replace(".", ",").replace("-", "−");
  const esc = s => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function scales(p) {
    const [f0, f1] = p.f, [h0, h1] = p.h;
    return {
      f0, f1, h0, h1,
      X: f => M.l + (f - f0) / (f1 - f0) * PW,
      Y: h => M.t + (h1 - h) / (h1 - h0) * PH,
      F: x => f0 + (x - M.l) / PW * (f1 - f0),
      Hh: y => h1 - (y - M.t) / PH * (h1 - h0),
    };
  }

  // полилиния следа с разрывами там, где соседние точки дальше 0,35 МГц
  function segments(pts, gap) {
    const out = []; let cur = [];
    for (const q of pts) {
      if (cur.length && Math.abs(q[0] - cur[cur.length - 1][0]) > gap) { if (cur.length > 1) out.push(cur); cur = []; }
      cur.push(q);
    }
    if (cur.length > 1) out.push(cur);
    return out;
  }
  const path = (pts, s, close) => pts.map((q, i) => (i ? "L" : "M") + s.X(q[0]).toFixed(1) + " " + s.Y(q[1]).toFixed(1)).join("") + (close ? "Z" : "");

  // точка следа: конец (наибольшая частота) — для fo; нижняя — для h′
  function traceEnd(pts) { let b = null; for (const q of pts || []) if (!b || q[0] > b[0]) b = q; return b; }
  function traceLow(pts) { let b = null; for (const q of pts || []) if (!b || q[1] < b[1]) b = q; return b; }

  // раскладка подписей вдоль оси без наложений: желаемые позиции → сдвинутые (жадно, затем обратный проход)
  function spread(items, gap, lo, hi) {
    items.sort((a, b) => a.want - b.want);
    let prev = -Infinity;
    for (const it of items) { it.at = Math.max(it.want, prev + gap); prev = it.at; }
    let next = hi;
    for (let i = items.length - 1; i >= 0; i--) { const it = items[i]; it.at = Math.min(it.at, next); next = it.at - gap; }
    for (const it of items) it.at = Math.max(lo, it.at);
    return items;
  }

  function ticks(a, b, step) { const out = []; for (let v = Math.ceil(a / step - 1e-9) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(6)); return out; }

  function svg(p, opt) {
    opt = Object.assign({ markup: true, regions: true, traces: true, ref: true, profile: true, labels: true }, opt || {});
    const id = opt.uid || ("ip" + (++uidSeq));
    const s = scales(p), o = [];
    const markup = opt.markup !== false;
    const gray = markup;                                   // эхо серое, когда показана разметка: цвет — у разметки
    const layers = LAYER_ORDER.filter(k => (p.mask && p.mask[k]) || (p.traces && p.traces[k]));
    o.push(`<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="${esc(FONT)}" role="img" aria-label="${esc(opt.title || "Ионограмма")}">`);
    o.push(`<defs><clipPath id="${id}-clip"><rect x="${M.l}" y="${M.t}" width="${PW}" height="${PH}"/></clipPath>`
      + `<filter id="${id}-gray" color-interpolation-filters="sRGB"><feColorMatrix type="matrix" values="0.30 0.59 0.11 0 0  0.30 0.59 0.11 0 0  0.30 0.59 0.11 0 0  0 0 0 1 0"/></filter></defs>`);
    o.push(`<rect width="${W}" height="${H}" fill="${SURFACE}"/>`);

    // сетка: промежуточная (50 км, 0,5 МГц) и основная (100 км, 1 МГц)
    const fMinor = ticks(s.f0, s.f1, 0.5), fMajor = ticks(s.f0, s.f1, 1), hMinor = ticks(s.h0, s.h1, 50), hMajor = ticks(s.h0, s.h1, 100);
    o.push(`<g stroke="${RULE_SOFT}" stroke-width="1" shape-rendering="crispEdges">`);
    for (const f of fMinor) if (!fMajor.includes(f)) o.push(`<line x1="${s.X(f).toFixed(1)}" x2="${s.X(f).toFixed(1)}" y1="${M.t}" y2="${M.t + PH}"/>`);
    for (const h of hMinor) if (!hMajor.includes(h)) o.push(`<line x1="${M.l}" x2="${M.l + PW}" y1="${s.Y(h).toFixed(1)}" y2="${s.Y(h).toFixed(1)}"/>`);
    o.push(`</g><g stroke="${RULE}" stroke-width="1" shape-rendering="crispEdges">`);
    for (const f of fMajor) o.push(`<line x1="${s.X(f).toFixed(1)}" x2="${s.X(f).toFixed(1)}" y1="${M.t}" y2="${M.t + PH}"/>`);
    for (const h of hMajor) o.push(`<line x1="${M.l}" x2="${M.l + PW}" y1="${s.Y(h).toFixed(1)}" y2="${s.Y(h).toFixed(1)}"/>`);
    o.push(`</g>`);

    // эхо
    if (p.echo) {
      const e = p.echo_extent || [s.f0, s.f1, s.h0, s.h1];
      o.push(`<image href="${p.echo}" xlink:href="${p.echo}" x="${s.X(e[0]).toFixed(2)}" y="${s.Y(e[3]).toFixed(2)}" width="${(s.X(e[1]) - s.X(e[0])).toFixed(2)}" height="${(s.Y(e[2]) - s.Y(e[3])).toFixed(2)}" preserveAspectRatio="none" style="image-rendering:pixelated" clip-path="url(#${id}-clip)"${gray ? ` filter="url(#${id}-gray)" opacity="0.72"` : ""}/>`);
    }

    o.push(`<g clip-path="url(#${id}-clip)">`);
    // области классов
    if (markup && opt.regions) for (const k of layers) {
      const rings = (p.mask || {})[k] || [];
      if (!rings.length) continue;
      o.push(`<path d="${rings.map(r => path(r, s, true)).join("")}" fill="${LAYER[k]}" fill-opacity="0.2" fill-rule="evenodd" stroke="${LAYER[k]}" stroke-width="1.25" stroke-opacity="0.9" stroke-linejoin="round"/>`);
    }
    // профиль эталона и сети (истинная высота)
    if (markup && opt.profile && opt.ref && p.ref_profile && p.ref_profile.length > 3)
      o.push(`<path d="${path(p.ref_profile, s)}" fill="none" stroke="${MUTED}" stroke-width="1.5" stroke-dasharray="6 4" stroke-linecap="round"/>`);
    if (markup && opt.profile && p.profile && p.profile.length > 3)
      for (const seg of segments(p.profile.map(q => [q[1], q[0]]), 12).map(g => g.map(q => [q[1], q[0]])))
        o.push(`<path d="${path(seg, s)}" fill="none" stroke="${SURFACE}" stroke-width="4" stroke-linejoin="round"/><path d="${path(seg, s)}" fill="none" stroke="${INK_SOFT}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`);
    // следы эталона: пунктир; X-следы «Паруса» — точками
    if (markup && opt.ref) for (const [k, pts] of Object.entries(p.ref_traces || {})) {
      const isX = /x$/.test(k);
      for (const seg of segments(pts, 0.35))
        o.push(`<path d="${path(seg, s)}" fill="none" stroke="${SURFACE}" stroke-width="3.5" stroke-linejoin="round"/><path d="${path(seg, s)}" fill="none" stroke="${INK}" stroke-width="1.5" stroke-dasharray="${isX ? "1.5 3" : "5 3"}" stroke-linecap="round" stroke-linejoin="round"/>`);
    }
    // следы сети
    if (markup && opt.traces) for (const k of layers) for (const seg of segments((p.traces || {})[k] || [], 0.35))
      o.push(`<path d="${path(seg, s)}" fill="none" stroke="${SURFACE}" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/><path d="${path(seg, s)}" fill="none" stroke="${LAYER[k]}" stroke-width="2.25" stroke-linejoin="round" stroke-linecap="round"/>`);
    o.push(`</g>`);

    // рамка и деления (внутрь, на всех сторонах)
    o.push(`<rect x="${M.l}" y="${M.t}" width="${PW}" height="${PH}" fill="none" stroke="${MUTED}" stroke-width="1" shape-rendering="crispEdges"/>`);
    o.push(`<g stroke="${MUTED}" stroke-width="1" shape-rendering="crispEdges">`);
    for (const f of fMinor) { const x = s.X(f).toFixed(1), L = fMajor.includes(f) ? 7 : 4; o.push(`<line x1="${x}" x2="${x}" y1="${M.t + PH}" y2="${M.t + PH - L}"/><line x1="${x}" x2="${x}" y1="${M.t}" y2="${M.t + L}"/>`); }
    for (const h of ticks(s.h0, s.h1, 10)) { const y = s.Y(h).toFixed(1), L = h % 100 === 0 ? 7 : h % 50 === 0 ? 4.5 : 2.5; o.push(`<line x1="${M.l}" x2="${M.l + L}" y1="${y}" y2="${y}"/><line x1="${M.l + PW}" x2="${M.l + PW - L}" y1="${y}" y2="${y}"/>`); }
    o.push(`</g><g font-size="12.5" fill="${INK_SOFT}" style="font-variant-numeric:tabular-nums">`);
    for (const f of fMajor) o.push(`<text x="${s.X(f).toFixed(1)}" y="${M.t + PH + 18}" text-anchor="middle">${f}</text>`);
    for (const h of hMajor) o.push(`<text x="${M.l - 9}" y="${(s.Y(h) + 4.2).toFixed(1)}" text-anchor="end">${h}</text>`);
    o.push(`</g><g font-size="13" fill="${MUTED}">`
      + `<text x="${M.l + PW / 2}" y="${M.t + PH + 40}" text-anchor="middle">Частота f, МГц</text>`
      + `<text transform="translate(${M.l - 46} ${M.t + PH / 2}) rotate(-90)" text-anchor="middle">Действующая высота h′, км</text></g>`);

    // подписи на рисунке: имена слоёв у следов, критические частоты сверху, высоты справа
    if (markup && opt.labels) o.push(labels(p, s, layers));
    o.push(legend(p, s, layers, markup, opt));
    o.push(`</svg>`);
    return o.join("");
  }

  function pill(x, y, text, color, anchor) {
    const w = 8 + 7.6 * text.length, h = 17;
    const x0 = anchor === "end" ? x - w : anchor === "middle" ? x - w / 2 : x;
    return `<g><rect x="${x0.toFixed(1)}" y="${(y - h / 2).toFixed(1)}" width="${w.toFixed(1)}" height="${h}" rx="3" fill="${color}" stroke="${SURFACE}" stroke-width="1.5"/>`
      + `<text x="${(x0 + w / 2).toFixed(1)}" y="${(y + 4.3).toFixed(1)}" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">${esc(text)}</text></g>`;
  }

  function labels(p, s, layers) {
    const o = [], tr = p.traces || {}, mk = p.marks || {};
    // имя слоя — плашкой цвета слоя у левого (нижнего по частоте) конца следа
    const placed = [];
    for (const k of layers) {
      const pts = tr[k]; if (!pts || !pts.length) continue;
      const a = pts.reduce((b, q) => (!b || q[0] < b[0]) ? q : b, null);
      let x = s.X(a[0]) - 6, y = s.Y(a[1]) - 13;
      for (const q of placed) if (Math.abs(q[0] - x) < 40 && Math.abs(q[1] - y) < 19) y = q[1] - 20;
      x = Math.max(M.l + 4 + 7.6 * k.length + 8, x); y = Math.max(M.t + 10, Math.min(M.t + PH - 10, y));
      placed.push([x, y]);
      o.push(pill(x, y, k, LAYER[k], "end"));
    }
    // критические частоты: маркер на верхней кромке, подпись над рисунком, направляющая до конца следа
    const fItems = [];
    for (const [key, layer, where] of FREQ_MARKS) {
      const v = mk[key]; if (v == null || v < s.f0 || v > s.f1) continue;
      if (key !== "fxI" && !tr[layer]) continue;
      const end = where === "end" ? traceEnd(tr[layer]) : null;
      fItems.push({ key, layer, v, want: s.X(v), y1: end ? s.Y(end[1]) : M.t + 26, x: s.X(v) });
    }
    const fl = spread(fItems, 74, M.l + 30, M.l + PW - 30);
    for (const it of fl) {
      const col = it.key === "fxI" ? ECHO[1] : LAYER[it.layer];
      o.push(`<line x1="${it.x.toFixed(1)}" x2="${it.x.toFixed(1)}" y1="${M.t}" y2="${it.y1.toFixed(1)}" stroke="${col}" stroke-width="1.25" stroke-dasharray="2 3" opacity="0.9"/>`);
      o.push(`<path d="M${(it.x - 5).toFixed(1)} ${M.t - 7}L${(it.x + 5).toFixed(1)} ${M.t - 7}L${it.x.toFixed(1)} ${M.t + 1}Z" fill="${it.key === "fxI" ? SURFACE : col}" stroke="${col}" stroke-width="1.5"/>`);
      if (Math.abs(it.at - it.x) > 1) o.push(`<path d="M${it.x.toFixed(1)} ${M.t - 8}L${it.at.toFixed(1)} ${M.t - 19}" stroke="${MUTED}" stroke-width="1" fill="none"/>`);
      o.push(`<text x="${it.at.toFixed(1)}" y="${M.t - 24}" text-anchor="middle" font-size="12.5" fill="${INK}" style="font-variant-numeric:tabular-nums"><tspan font-weight="700">${it.key}</tspan> ${num(it.v, 2)}</text>`);
    }
    // высоты: маркер на правой кромке, подпись справа, направляющая от нижней точки следа
    const hItems = [];
    for (const [key, layer, name] of HEIGHT_MARKS) {
      const v = mk[key]; if (v == null || v < s.h0 || v > s.h1) continue;
      if (layer && !tr[layer] && !(key === "hF" && tr.F1)) continue;
      const lay = key === "hF" && tr.F1 && (!tr.F2 || (traceLow(tr.F1) || [0, 1e9])[1] < (traceLow(tr.F2) || [0, 1e9])[1]) ? "F1" : layer;
      const low = lay ? traceLow(tr[lay]) : null;
      hItems.push({ key, name, layer: lay, v, want: s.Y(v), y: s.Y(v), x0: low ? s.X(low[0]) : null });
    }
    if (hItems.some(i => i.key === "hF") && hItems.some(i => i.key === "hF2")) {
      const a = hItems.find(i => i.key === "hF"), b = hItems.find(i => i.key === "hF2");
      if (Math.abs(a.v - b.v) < 3) hItems.splice(hItems.indexOf(b), 1);           // h′F2 = h′F: одна подпись
    }
    const hl = spread(hItems, 17, M.t + 8, M.t + PH - 8);
    const xr = M.l + PW;
    for (const it of hl) {
      const col = it.layer ? LAYER[it.layer] : INK_SOFT;
      if (it.x0 != null) o.push(`<line x1="${it.x0.toFixed(1)}" x2="${xr}" y1="${it.y.toFixed(1)}" y2="${it.y.toFixed(1)}" stroke="${col}" stroke-width="1.25" stroke-dasharray="2 3" opacity="0.9"/>`);
      o.push(`<path d="M${xr + 8} ${(it.y - 5).toFixed(1)}L${xr + 8} ${(it.y + 5).toFixed(1)}L${xr} ${it.y.toFixed(1)}Z" fill="${it.key === "hmF2" ? SURFACE : col}" stroke="${col}" stroke-width="1.5"/>`);
      if (Math.abs(it.at - it.y) > 1) o.push(`<path d="M${xr + 9} ${it.y.toFixed(1)}L${xr + 16} ${it.at.toFixed(1)}" stroke="${MUTED}" stroke-width="1" fill="none"/>`);
      o.push(`<text x="${xr + 18}" y="${(it.at + 4.3).toFixed(1)}" font-size="12.5" fill="${INK}" style="font-variant-numeric:tabular-nums"><tspan font-weight="700">${esc(it.name)}</tspan> ${num(it.v, 0)}</text>`);
    }
    return o.join("");
  }

  // легенда под рисунком: ключ (плашки слоёв, отрезок линии, квадрат эха) + подпись; перенос на вторую строку
  function legend(p, s, layers, markup, opt) {
    const items = [];
    if (markup) {
      if (layers.length) items.push({ keys: layers.map(k => ({ kind: "pill", color: LAYER[k], text: k })), label: "слои сети: области и следы" });
      if (opt.ref && p.ref_name && Object.keys(p.ref_traces || {}).length) items.push({ keys: [{ kind: "line", dash: "5 3", color: INK }], label: p.ref_name + ": следы" });
      if (opt.profile && p.profile && p.profile.length) items.push({ keys: [{ kind: "line", color: INK_SOFT }], label: "профиль сети fp(h), истинная высота" });
      if (opt.profile && opt.ref && p.ref_profile && p.ref_profile.length) items.push({ keys: [{ kind: "line", dash: "6 4", color: MUTED }], label: "профиль " + (p.ref_name || "эталона") });
      items.push({ keys: [{ kind: "box", color: "#9a9a9a" }], label: "эхо" });
    } else {
      for (const pol of (p.echo_pols || [0, 1])) items.push({ keys: [{ kind: "box", color: ECHO[pol] }], label: pol ? "эхо X-моды" : "эхо O-моды" });
      items.push({ keys: [], label: "непрозрачность — сила эха" });
    }
    const CW = 7.0, rows = [[]];
    let x = M.l;
    for (const it of items) {
      const kw = it.keys.reduce((a, k) => a + (k.kind === "pill" ? 8 + 7.6 * k.text.length + 3 : k.kind === "line" ? 25 : 15), 0);
      const w = kw + (it.keys.length ? 4 : 0) + CW * it.label.length;
      if (x + w > W - 12 && rows[rows.length - 1].length) { rows.push([]); x = M.l; }
      rows[rows.length - 1].push({ it, x, kw }); x += w + 22;
    }
    const o = [`<g font-size="12.5" fill="${INK_SOFT}">`];
    rows.forEach((row, r) => {
      const y = H - 34 + r * 21 + (rows.length === 1 ? 10 : 0);
      for (const { it, x: x0 } of row) {
        let x = x0;
        for (const k of it.keys) {
          if (k.kind === "pill") { o.push(pill(x, y - 4, k.text, k.color, "start")); x += 8 + 7.6 * k.text.length + 3; }
          else if (k.kind === "line") { o.push(`<line x1="${x}" x2="${x + 22}" y1="${y - 4}" y2="${y - 4}" stroke="${k.color}" stroke-width="2"${k.dash ? ` stroke-dasharray="${k.dash}"` : ""}/>`); x += 25; }
          else { o.push(`<rect x="${x}" y="${y - 10}" width="12" height="12" fill="${k.color}"/>`); x += 15; }
        }
        o.push(`<text x="${x + (it.keys.length ? 4 : 0)}" y="${y}">${esc(it.label)}</text>`);
      }
    });
    o.push(`</g>`);
    return o.join("");
  }

  // ── интерактив: перекрестье и подсказка (значения — первыми) ───────────────────────────────────────────
  function nearest(pts, f, tol) { let b = null, d = tol; for (const q of pts || []) { const e = Math.abs(q[0] - f); if (e <= d) { d = e; b = q; } } return b; }

  function mount(el, p, opt) {
    const st = Object.assign({ markup: true, regions: true, traces: true, ref: true, profile: true, labels: true }, opt || {});
    const uid = "ip" + (++uidSeq);
    el.classList.add("ionplot");
    el.innerHTML = "";
    const holder = document.createElement("div"); holder.className = "ionplot__svg"; el.appendChild(holder);
    const tip = document.createElement("div"); tip.className = "ionplot__tip"; tip.hidden = true; el.appendChild(tip);
    function draw() {
      holder.innerHTML = svg(p, Object.assign({}, st, { uid }));
      const sv = holder.querySelector("svg");
      sv.removeAttribute("width"); sv.removeAttribute("height");
      sv.setAttribute("tabindex", "0");
      const ns = "http://www.w3.org/2000/svg";
      const g = document.createElementNS(ns, "g"); g.setAttribute("pointer-events", "none"); g.style.display = "none";
      const vl = document.createElementNS(ns, "line"), hl = document.createElementNS(ns, "line");
      for (const l of [vl, hl]) { l.setAttribute("stroke", INK); l.setAttribute("stroke-width", "1"); l.setAttribute("opacity", "0.55"); g.appendChild(l); }
      sv.appendChild(g);
      const s = scales(p);
      let cur = null;
      function show(f, h) {
        f = Math.min(s.f1, Math.max(s.f0, f)); h = Math.min(s.h1, Math.max(s.h0, h)); cur = [f, h];
        const x = s.X(f), y = s.Y(h);
        vl.setAttribute("x1", x); vl.setAttribute("x2", x); vl.setAttribute("y1", M.t); vl.setAttribute("y2", M.t + PH);
        hl.setAttribute("x1", M.l); hl.setAttribute("x2", M.l + PW); hl.setAttribute("y1", y); hl.setAttribute("y2", y);
        g.style.display = "";
        tip.replaceChildren();
        const head = document.createElement("div"); head.className = "ionplot__tip-head";
        head.textContent = `${num(f, 2)} МГц · ${num(h, 0)} км`; tip.appendChild(head);
        const row = (color, dash, value, label) => {
          const r = document.createElement("div"); r.className = "ionplot__tip-row";
          const k = document.createElement("span"); k.className = "ionplot__key"; k.style.borderTopColor = color; if (dash) k.style.borderTopStyle = "dashed";
          const v = document.createElement("b"); v.textContent = value;
          const t = document.createElement("span"); t.textContent = label;
          r.append(k, v, t); tip.appendChild(r);
        };
        if (st.markup) {
          for (const k of LAYER_ORDER) { const q = nearest((p.traces || {})[k], f, 0.12); if (q) row(LAYER[k], false, `${num(q[1], 0)} км`, `след ${k} (сеть)`); }
          if (st.ref) for (const [k, pts] of Object.entries(p.ref_traces || {})) { const q = nearest(pts, f, 0.12); if (q) row(INK, true, `${num(q[1], 0)} км`, `след ${k} (${p.ref_name || "эталон"})`); }
          if (st.profile && p.profile) { const q = p.profile.reduce((b, r) => (!b || Math.abs(r[1] - h) < Math.abs(b[1] - h)) ? r : b, null); if (q && Math.abs(q[1] - h) < 8) row(INK_SOFT, false, `${num(q[0], 2)} МГц`, "профиль сети fp(h)"); }
        }
        tip.hidden = false;
        const box = el.getBoundingClientRect(), sr = sv.getBoundingClientRect(), k = sr.width / W;
        const px = sr.left - box.left + x * k, py = sr.top - box.top + y * k;     // рисунок может быть шире рамки (прокрутка)
        let tx = px + 14, ty = py + 14;
        if (tx + tip.offsetWidth > box.width) tx = px - tip.offsetWidth - 14;
        if (ty + tip.offsetHeight > box.height) ty = py - tip.offsetHeight - 14;
        tip.style.left = Math.max(0, tx) + "px"; tip.style.top = Math.max(0, ty) + "px";
      }
      function hide() { g.style.display = "none"; tip.hidden = true; }
      sv.addEventListener("pointermove", e => {
        const r = sv.getBoundingClientRect(), x = (e.clientX - r.left) * W / r.width, y = (e.clientY - r.top) * H / r.height;
        if (x < M.l || x > M.l + PW || y < M.t || y > M.t + PH) return hide();
        show(s.F(x), s.Hh(y));
      });
      sv.addEventListener("pointerleave", hide);
      sv.addEventListener("blur", hide);
      sv.addEventListener("keydown", e => {
        const d = { ArrowLeft: [-0.05, 0], ArrowRight: [0.05, 0], ArrowUp: [0, 5], ArrowDown: [0, -5] }[e.key];
        if (!d) return; e.preventDefault();
        const c = cur || [(s.f0 + s.f1) / 2, (s.h0 + s.h1) / 2];
        show(c[0] + d[0] * (e.shiftKey ? 10 : 1), c[1] + d[1] * (e.shiftKey ? 10 : 1));
      });
    }
    draw();
    return { set(k, v) { st[k] = v; draw(); }, get: k => st[k], svg: () => svg(p, Object.assign({}, st, { uid: uid + "x" })) };
  }

  function download(name, text, type) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = name; document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }

  function downloadPng(name, svgText, scale) {
    const img = new Image();
    const url = URL.createObjectURL(new Blob([svgText], { type: "image/svg+xml" }));
    img.onload = () => {
      const c = document.createElement("canvas"); c.width = W * (scale || 2); c.height = H * (scale || 2);
      const ctx = c.getContext("2d"); ctx.scale(scale || 2, scale || 2); ctx.drawImage(img, 0, 0, W, H);
      URL.revokeObjectURL(url);
      c.toBlob(b => { const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = name; document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000); }, "image/png");
    };
    img.src = url;
  }

  const api = { svg, mount, download, downloadPng, LAYER, ECHO, W, H };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.IonPlot = api;
})(typeof window !== "undefined" ? window : globalThis);
