/* anomaly-ui.js: shared drawing, bar and table helpers for the Session 10 anomaly pages (namespace ANO).
 * Needs ui.js and ml-anomaly.js (browser: load core, svm, ml-anomaly.js, then ui.js, then this file; tools/make-pages.js does it for the libs ['anomaly', 'anomalyui']) and the 'listings10'
 * lib for the listing scatter and the sample. It does not need cluster-ui.js: it has its own number formats. Page libs: ['anomaly', 'anomalyui'] (+ 'listings10', 'pinned10').
 * All drawing functions are called inside  plot.draw = (p) => {...}  where p is a UI.Plot; colours come from p.col, so light and dark mode need no extra code.
 *
 * THE LISTINGS ARE SYNTHETIC: made up by us, with 150 planted suspicious listings. Every page that draws them must say so (a caption such as ANO.NOTE).
 *
 * KINDS (the truth of a listing; kind index as in ML.listings().kind)
 *  ANO.KINDS = [{key, short, label, total, color index, shape}] for 0 bait price (45), 1 odometer rollback (40), 2 price typo (35), 3 km typo (30), 4 genuine (9,850).
 *  ANO.kindStyle(k) -> {color, shape}   planted kinds use the series colours of UI.cls(0..3) (blue circle, orange triangle, green square, amber diamond), genuine is a grey circle. Colour AND shape.
 *  ANO.kindCssVar(k) -> 'var(--c1)' style string for DOM elements (genuine: 'var(--muted)')
 *  ANO.kindLegend(parent, {genuine = true, kinds = [0, 1, 2, 3]}) -> element   a legend line (UI.legend) with the kinds shown on the scatter
 *  ANO.NOTE   a one-sentence caption: 'Synthetic listings, made up by us: the suspicious ones are planted, so we know the truth.'
 * LISTING SCATTER
 *  ANO.sample(m = 1500, seed = 10) -> {genuine [], planted [], all []}   the deterministic sample of rows (ML.listingSample): m genuine rows (ascending) and all 150 planted rows. The same call, the same rows.
 *  ANO.VIEWS   the two views of the listings, each {key, xlabel, ylabel, xy(L, i) -> [x, y] in plot units, jitter (x jitter in plot units, 0 = none), xticks, yticks (plot units), xfmt, yfmt, xlim, ylim}:
 *      'age-km'  x = age (years, jittered by +-0.28 so the twelve ages show as bands), y = km driven in thousand (limits 0 to 260; a point beyond is drawn on the top edge and counted in `clipped`)
 *      'ctx'     x = km per year (thousand, log scale), y = price as a share of the list price (log scale): the context features of LOF, Isolation Forest and the one-class SVM, in readable units
 *      ANO.toPlot(view, a, b) -> [x, y]   converts a point given in the units of a view's AXES LABELS (age and km thousand for 'age-km'; km per year in thousand and price share for 'ctx') into plot units.
 *  ANO.listingPlot(p, o) -> {clipped, drawn}   draws axes, the genuine sample as small grey dots and the planted listings on top as coloured markers (shape per kind).
 *      o: view ('age-km' | 'ctx' | a view object, default 'age-km'), genuine (rows, default ANO.sample().genuine), planted (rows, default ANO.sample().planted), kinds (planted kinds drawn, default [0, 1, 2, 3]),
 *         showGenuine (true), r (planted marker radius 4.6; genuine dots are 0.7 of it), alpha (genuine 0.5), ring (rows to circle in the ink colour: e.g. a detector's alerts), faded (true: planted markers pale),
 *         points ([{x, y, label?, color?, shape?, r?}] extra markers in the units of the axes labels, drawn last with a dark outline and a halo label: a test listing), xlim / ylim (override), grid (true).
 *      `drawn` = {genuine, planted} counts of markers drawn; `clipped` counts markers pinned to the top edge. When o.points is given the result also holds px = [{px, py}], the pixel position of each extra point.
 *  ANO.nearestListing(p, view, rows, px, py, maxPx = 12) -> row number of the listing in `rows` closest to the pixel (use p.px, p.py of a UI.Plot event), or -1. Jitter is included (same positions as drawn).
 * KINDS-FOUND BARS (DOM)
 *  ANO.kindBars(parent, o?) -> {el, set(counts, o2?)}   five rows (bait, rollback, price typo, km typo, genuine): label, "found of total" and a bar. counts = [bait, rollback, price typo, km typo, genuine] in the list
 *      (what ML.kindCounts(kind, ML.topK(score, k)) returns). o: title, totals ([45, 40, 35, 30]), genuineLabel ('Genuine (false alarms)'). set(counts, {listSize, note}): the bar of a planted kind is found / total,
 *      the grey bar of genuine is its share of the list (listSize defaults to the sum of counts); note = a small line under the bars (e.g. 'k = 100: 100 suspicious, 0 genuine').
 * TABLE (DOM)
 *  ANO.table(parent, o?) -> {el, set(head, rows, o2?)}   a small table (site.css table.t.compact in a scrolling wrapper). head: strings or {text, title}. rows: arrays of cells; a cell is a string, a number
 *      or {text | html, cls ('good' | 'warn' | 'bad'), title, strong}. o: caption (read by screen readers), onRow(i) (rows become clickable and focusable). set o2: highlight (row index or array: bold, tinted),
 *      selected (row index: aria-selected).
 * FORMATS
 *  ANO.n(x) -> '1,235'   ANO.f(x, d = 2) -> fixed decimals with a real minus   ANO.pct(x, d = 1) -> '37.2%'   ANO.lakh(x, d = 2) -> '4.23 lakh'   ANO.kmk(x) -> '62.4k km'   ANO.score(x, d = 3) -> 'n/a' for NaN
 */
(function () {
  'use strict';
  const ANO = (window.ANO = {}), h = UI.h;

  /* ---------- formats ---------- */
  ANO.n = (x) => (x == null || !isFinite(x) ? '–' : Math.round(x).toLocaleString('en-US'));
  ANO.f = (x, d) => (x == null || !isFinite(x) ? '–' : (+x).toFixed(d == null ? 2 : d).replace('-', '−'));
  ANO.pct = (x, d) => (x == null || !isFinite(x) ? '–' : (100 * x).toFixed(d == null ? 1 : d) + '%');
  ANO.lakh = (x, d) => (x == null || !isFinite(x) ? '–' : (+x).toFixed(d == null ? 2 : d) + ' lakh');
  ANO.kmk = (x) => (x == null || !isFinite(x) ? '–' : (+x).toFixed(x >= 100 ? 0 : 1) + 'k km');
  ANO.score = (x, d) => (x == null || Number.isNaN(x) ? 'n/a' : !isFinite(x) ? '–' : ANO.f(x, d == null ? 3 : d));
  ANO.NOTE = 'Synthetic listings, made up by us: the suspicious ones are planted, so we know the truth.';

  /* ---------- kinds ---------- */
  ANO.KINDS = [
    { key: 'bait_price', short: 'bait', label: 'Bait price', total: 45 },
    { key: 'odometer_rollback', short: 'rollback', label: 'Odometer rollback', total: 40 },
    { key: 'price_typo', short: 'price typo', label: 'Price typo', total: 35 },
    { key: 'km_typo', short: 'km typo', label: 'Km typo', total: 30 },
    { key: 'normal', short: 'genuine', label: 'Genuine', total: 9850 },
  ];
  ANO.KINDS.forEach((k, i) => { k.index = i; k.shape = i < 4 ? UI.SHAPES[i % 5] : 'circle'; });
  ANO.kindStyle = (k) => (k >= 0 && k < 4 ? UI.cls(k) : { color: UI.colors().muted, shape: 'circle' });
  ANO.kindCssVar = (k) => (k >= 0 && k < 4 ? 'var(--c' + (k + 1) + ')' : 'var(--muted)');
  ANO.kindLegend = function (parent, o) {
    o = o || {}; const kinds = o.kinds || [0, 1, 2, 3], items = kinds.map((k) => { const st = ANO.kindStyle(k); return { label: ANO.KINDS[k].label, color: st.color, shape: st.shape }; });
    if (o.genuine !== false) items.push({ label: 'Genuine (sample)', color: UI.colors().muted, shape: 'circle' });
    return UI.legend(parent || document.createElement('div'), items);
  };

  /* ---------- sample ---------- */
  ANO.sample = (m, seed) => ML.listingSample(m, seed);

  /* ---------- views of the listings ---------- */
  const niceLog = (vals) => vals.map((v) => ({ v, t: Math.log(v) }));
  const hash01 = (i) => { let a = (i * 2654435761) >>> 0; a ^= a >>> 15; a = Math.imul(a, 2246822519) >>> 0; a ^= a >>> 13; return (a >>> 0) / 4294967296; }; // deterministic jitter in [0, 1)
  const KMY = niceLog([0.3, 0.5, 1, 2, 5, 10, 20, 50, 100]), SHARE = niceLog([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]);
  const shareFmt = (v) => { const s = Math.exp(v); return s >= 1 ? String(+s.toPrecision(2)) : String(+s.toPrecision(1)); };
  ANO.VIEWS = {
    'age-km': { key: 'age-km', xlabel: 'age (years)', ylabel: 'km driven (thousand)', jitter: 0.28, xlim: [0.4, 12.6], ylim: [0, 260], xticks: [2, 4, 6, 8, 10, 12], yticks: [0, 50, 100, 150, 200, 250],
      xy: (L, i) => [L.age[i], L.km_k[i]], toPlot: (a, b) => [a, b] },
    ctx: { key: 'ctx', xlabel: 'km per year (thousand, log scale)', ylabel: 'price / list price (log scale)', jitter: 0, xlim: [Math.log(0.3), Math.log(120)], ylim: [Math.log(0.02), Math.log(12)],
      xticks: KMY.map((q) => q.t), yticks: SHARE.map((q) => q.t), xfmt: (v) => String(+Math.exp(v).toPrecision(2)), yfmt: shareFmt,
      xy: (L, i) => [L.logKmPerYear[i] - Math.log(1000), L.logPriceShare[i]], toPlot: (a, b) => [Math.log(a), Math.log(b)] },
  };
  const viewOf = (v) => (typeof v === 'string' ? ANO.VIEWS[v] : v) || ANO.VIEWS['age-km'];
  ANO.toPlot = (view, a, b) => viewOf(view).toPlot(a, b);
  /** plot position of row i in a view (jitter included) */
  function pos(view, L, i) { const q = view.xy(L, i); return view.jitter ? [q[0] + (hash01(i + 1) - 0.5) * 2 * view.jitter, q[1]] : q; }

  ANO.listingPlot = function (p, o) {
    o = o || {}; const view = viewOf(o.view), L = ML.listings(), c = p.ctx, col = p.col, smp = o.genuine && o.planted ? null : ANO.sample();
    const genuine = o.genuine || smp.genuine, planted = o.planted || smp.planted, kinds = new Set(o.kinds || [0, 1, 2, 3]), r = o.r || 4.6, rg = r * 0.7;
    p.xlim = (o.xlim || view.xlim).slice(); p.ylim = (o.ylim || view.ylim).slice(); p._layout();
    p.axes({ xlabel: view.xlabel, ylabel: view.ylabel, grid: o.grid !== false, xticks: view.xticks, yticks: view.yticks, xfmt: view.xfmt, yfmt: view.yfmt });
    const top = p.vy[1], bottom = p.vy[0]; let clipped = 0; const drawn = { genuine: 0, planted: 0 };
    const place = (i) => { const q = pos(view, L, i); let y = q[1]; if (y > top) { y = top; clipped++; } if (y < bottom) { y = bottom; } return [p.X(q[0]), p.Y(y)]; };
    c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip();
    if (o.showGenuine !== false) {
      c.globalAlpha = o.alpha == null ? 0.5 : o.alpha; c.fillStyle = col.muted; c.beginPath();
      for (const i of genuine) { const q = place(i); c.moveTo(q[0] + rg, q[1]); c.arc(q[0], q[1], rg, 0, 2 * Math.PI); drawn.genuine++; }
      c.fill(); c.globalAlpha = 1;
    }
    for (const i of planted) {
      const k = L.kind[i]; if (!kinds.has(k)) continue; const st = ANO.kindStyle(k), q = place(i); drawn.planted++;
      c.globalAlpha = o.faded ? 0.3 : 1; UI.markerPath(c, st.shape, q[0], q[1], r);
      if (st.shape === 'cross') { c.strokeStyle = st.color; c.lineWidth = 2; c.stroke(); } else { c.fillStyle = st.color; c.fill(); c.lineWidth = 1.2; c.strokeStyle = col.surface; c.stroke(); }
    }
    c.globalAlpha = 1;
    if (o.ring) for (const i of o.ring) { const q = place(i); c.beginPath(); c.arc(q[0], q[1], r + 3.5, 0, 2 * Math.PI); c.lineWidth = 1.8; c.strokeStyle = col.ink; c.stroke(); }
    c.restore();
    const px = [];
    if (o.points) for (const pt of o.points) {
      const q = view.toPlot(pt.x, pt.y), x = p.X(q[0]), y = p.Y(q[1]); px.push({ px: x, py: y });
      c.save(); c.beginPath(); c.rect(p.m.l - 4, p.m.t - 4, p.pw + 8, p.ph + 8); c.clip(); UI.markerPath(c, pt.shape || 'star', x, y, pt.r || 8); c.fillStyle = pt.color || col.ink; c.fill(); c.lineWidth = 2; c.strokeStyle = col.surface; c.stroke(); c.restore();
      if (pt.label) p.text(x, y, pt.label, { px: true, dx: (pt.r || 8) + 5, dy: -(pt.r || 8), halo: true, weight: 700, size: 12.5, color: col.ink });
    }
    return o.points ? { clipped, drawn, px } : { clipped, drawn };
  };
  ANO.nearestListing = function (p, view, rows, pxx, pyy, maxPx) {
    view = viewOf(view); const L = ML.listings(), lim = (maxPx == null ? 12 : maxPx) ** 2, top = p.vy[1]; let best = -1, bd = Infinity;
    for (const i of rows) { const q = pos(view, L, i), dx = p.X(q[0]) - pxx, dy = p.Y(Math.min(q[1], top)) - pyy, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
    return bd <= lim ? best : -1;
  };

  /* ---------- kinds-found bars ---------- */
  ANO.kindBars = function (parent, o) {
    o = o || {}; const totals = o.totals || [45, 40, 35, 30], list = h('div', { class: 'ano-bars', role: 'list', 'aria-label': o.title || 'Kinds found', style: { display: 'grid', gap: '10px', margin: '8px 6px 4px' } }), noteEl = h('p', { class: 'note', style: { margin: '6px 6px 0' } });
    const box = h('section', { class: 'card panel' }, o.title ? h('h3', { text: o.title }) : null, list, noteEl); if (parent) parent.append(box);
    let last = null;
    function render() {
      if (!last) return; const counts = last.counts, listSize = last.listSize || counts.reduce((a, b) => a + b, 0) || 1; list.textContent = '';
      for (let k = 0; k < 5; k++) {
        const st = ANO.kindStyle(k), sw = UI.legendSwatch(st.shape, st.color), planted = k < 4, frac = planted ? (totals[k] ? counts[k] / totals[k] : 0) : counts[k] / listSize;
        sw.style.width = '14px'; sw.style.height = '14px'; sw.style.flex = 'none';
        const bar = h('i', { style: { display: 'block', height: '100%', width: (100 * Math.min(1, frac)) + '%', background: st.color, borderRadius: '4px', minWidth: counts[k] ? '2px' : '0', opacity: planted ? 1 : 0.7 } });
        const text = planted ? ANO.n(counts[k]) + ' of ' + ANO.n(totals[k]) : ANO.n(counts[k]) + (counts[k] === 1 ? ' listing' : ' listings');
        list.append(h('div', { role: 'listitem', 'aria-label': ANO.KINDS[k].label + ': ' + text, style: { display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) auto', alignItems: 'center', gap: '3px 10px', fontSize: '13.5px' } },
          h('span', { style: { display: 'inline-flex', alignItems: 'center', gap: '6px', color: 'var(--ink2)', minWidth: 0 } }, sw, h('span', { text: planted ? ANO.KINDS[k].label : (o.genuineLabel || 'Genuine (false alarms)'), style: { overflowWrap: 'anywhere' } })),
          h('span', { style: { textAlign: 'right', fontVariantNumeric: 'tabular-nums', color: 'var(--ink)' }, text }),
          h('span', { style: { display: 'block', gridColumn: '1 / -1', height: '10px', background: 'var(--surface)', borderRadius: '4px', overflow: 'hidden' }, 'aria-hidden': 'true' }, bar)));
      }
      noteEl.textContent = last.note || ''; noteEl.style.display = last.note ? '' : 'none';
    }
    window.addEventListener('themechange', render);
    return { el: box, set(counts, o2) { last = { counts, listSize: o2 && o2.listSize, note: o2 && o2.note }; render(); } };
  };

  /* ---------- table ---------- */
  ANO.table = function (parent, o) {
    o = o || {}; const thead = h('thead'), tb = h('tbody'), table = h('table', { class: 't compact' }, o.caption ? h('caption', { class: 'sr-only', text: o.caption }) : null, thead, tb), wrap = h('div', { class: 'tablewrap' }, table);
    if (parent) parent.append(wrap);
    const cellEl = (tag, c, extra) => {
      const spec = c != null && typeof c === 'object' && !c.nodeType ? c : { text: c }, el = h(tag, { class: spec.cls || null, title: spec.title || null, scope: extra && extra.scope });
      if (spec.html != null) el.innerHTML = spec.html; else el.textContent = spec.text == null ? '' : String(spec.text); if (spec.strong) el.style.fontWeight = '700'; return el;
    };
    return { el: table, wrap, set(head, rows, o2) {
      o2 = o2 || {}; const hi = new Set(o2.highlight == null ? [] : Array.isArray(o2.highlight) ? o2.highlight : [o2.highlight]);
      thead.textContent = ''; thead.append(h('tr', null, head.map((t) => cellEl('th', t, { scope: 'col' })))); tb.textContent = '';
      rows.forEach((r, i) => {
        const tr = h('tr', { 'aria-selected': o2.selected === i ? 'true' : null, tabindex: o.onRow ? '0' : null, style: o.onRow ? { cursor: 'pointer' } : null }, r.map((c) => cellEl('td', c)));
        if (hi.has(i)) { tr.style.background = 'var(--surface)'; tr.style.fontWeight = '700'; } if (o2.selected === i) tr.style.outline = '2px solid var(--c1)';
        if (o.onRow) { tr.addEventListener('click', () => o.onRow(i)); tr.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); o.onRow(i); } }); }
        tb.append(tr);
      });
    } };
  };
})();
