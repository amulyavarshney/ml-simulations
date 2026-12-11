/* semisup-ui.js: shared drawing, bar, curve and table helpers for the Session 12 pages on semi-supervised learning and learning with few labels (namespace SSL).
 * Needs ui.js and ml-semisup.js (browser: load core, 'digits', ml-semisup.js, then ui.js, then this file; tools/make-pages.js does it for the libs ['semisup', 'semisupui'] and adds 'digits' itself).
 * The data libs 'toys12' and 'pinned12' are needed only by the pages that show the toys or the pinned class numbers. It has its own number formats (it does not need cluster-ui.js).
 * Drawing functions are called inside  plot.draw = (p) => {...}  where p is a UI.Plot; colours come from p.col, so light and dark mode need no extra code. EVERY class has a colour AND a shape (UI.cls(k)).
 *
 * THE MARKERS (one language on every page; SSL.statusLegend draws the key)
 *  labelled     a STAR in the class colour with a dark outline and the class shape drawn small inside it   (the points somebody labelled by hand)
 *  pseudo       the class marker (colour + shape of UI.cls(k)) with a RING around it                      (a label the model gave itself)
 *  wrong        a pseudo label (or a guess) that is wrong: the pseudo marker with a red cross over it    (only when the truth is known)
 *  unlabelled   a small grey dot; with o.guess it is a small dot in the colour of the model's current guess (no ring: nobody committed to it yet)
 *
 * NOTES (a caption on every page that shows them)
 *  SSL.NOTE_TOY      'TOY made by us: the points come from a recipe, so we know every true label.'
 *  SSL.NOTE_DIGITS   'Real data: scikit-learn's 1,797 handwritten digits (8 by 8 pixels); 1,257 are the pool, 540 the test set.'
 *  SSL.NOTE_FRESH    'Fresh run: JavaScript draws its own random numbers, so these numbers differ from the class numbers by the draw; the class numbers are in the box.'
 * FORMATS (a missing or non-finite value prints 'n/a'; SSL.score prints '∞' or '−∞' for an infinite one)   SSL.n(x) -> '1,257'   SSL.f(x, d = 2) -> real minus   SSL.pct(x, d = 1) -> '93.3%'   SSL.acc(x) -> '0.933' (3 decimals)   SSL.score(x, d = 3) -> 'n/a' for NaN
 *  SSL.digitName(k) -> '7'   SSL.classes(K, names?) -> [{index, label, color, shape}] for the class legend and the bars
 * MARKERS (canvas)
 *  SSL.mark(ctx, col, state, k, x, y, o?)   draws one marker at pixel (x, y). state 'labelled' | 'pseudo' | 'wrong' | 'unlabelled'; k = class index (or -1: grey); o: r (4.4), alpha, guess (class index for an unlabelled dot)
 *  SSL.statusLegend(parent, {pseudo = true, wrong = false, guess = false}) -> element   the key of the markers above (DOM, svg swatches)
 *  SSL.classLegend(parent, K, names?) -> element   one swatch per class (colour AND shape)
 * SCATTER OF A 2-D TOY
 *  SSL.scatter(p, X, o) -> {rows: {labelled, pseudo (every pseudo-labelled row), wrong (the subset whose label is wrong)}}   X = array of [x, y]. o: status (array: 0 unlabelled, 1 labelled, 2 pseudo), label (array: the class of status 1 and 2 points), truth (array: the true class; used for
 *      o.showTruth and for the wrong cross), guess (array: current prediction of every point, drawn on unlabelled points), showTruth (true: colour every unlabelled point by its TRUE class, small), xlim, ylim (default: the
 *      range of X with a margin), axes (true), grid (true), xlabel, ylabel, r (4.4), edges (a graph: see SSL.edges), edgeAlpha, ring (rows circled in the ink colour), halo (rows with a yellow halo), path (row numbers
 *      joined by a thick line: see SSL.path), dim (0..1: fade of the unlabelled dots, default 1).  Draws in the order: axes, edges, unlabelled, pseudo, labelled, rings.
 *  SSL.boundary(p, probFn, o) -> undefined   shades the plot by the model's probability of class 1: probFn(x, y) in data units; o: nx (72), ny (54), strength (0.32 maximum alpha), contour (true: line at 0.5)
 *  SSL.edges(p, X, g, o) -> number of lines drawn   the similarity graph under the points. g from ML.knnGraph / ML.poolKnn7 (kind 'knn'), ML.epsGraph ('eps'), ML.rbfGraph or ML.matrixGraph ('rbf', 'matrix': a line for every
 *      weight above o.threshold, default 0.05, alpha growing with the weight). o: color, alpha (0.32), w (1), max (6000 lines at most), rows (draw only the edges of these rows)
 *  SSL.path(p, X, nodes, o) -> undefined   a thick line through the rows `nodes` (entries -1 / -2 mean o.ends[0] / o.ends[1], [x, y] data points), o: color, w (3.5), dots (true: a small dot on every node)
 *  SSL.nearest(p, X, rows, px, py, maxPx = 14) -> row or -1   the point of `rows` closest to a pixel (use p.px, p.py of a UI.Plot event)
 * THE SIX-NODE GRAPH (page propagation-by-hand; layout from toys12.graph_toy.layout, unit square)
 *  SSL.nodeGraph(p, o) -> {px: [{x, y}]}   o: W (6 x 6 weights), names, layout ({name: [x, y]}, default toys12.graph_toy.layout: the page needs the 'toys12' lib then), scores (array: signed, +1 the first class), fixed (array: value of a labelled node, null for a free one), selected (node index), showValues (true),
 *      decimals (3), edgeLabels (true: write the weight of every edge that is not 1), explain (node index: draws a thick ring and the weights of its edges in the accent colour). A node with a positive score is a
 *      circle in the colour of class 0, a negative score a triangle in the colour of class 1 (UI.cls), the size of the fill grows with |score|; a labelled node has a star ring.
 * DIGITS (8 by 8 images as tiles)
 *  SSL.digitItems(rows, o) -> [{row, pixels, label, status, truth, tip}]   pool rows to tile items. o: labelled (Set or array of rows), pseudo (a label per pool row: array or Int32Array, -1 none), guess (same, for the unlabelled),
 *      truth (default: ML.digitsSplit().pool.y), names, showTruth (true: label = truth for unlabelled tiles, to draw the whole pool)
 *  SSL.digitGrid(parent, o) -> {el, set(items), select(i), canvas}   a canvas of tiles; the border says the status: labelled = thick class-colour border + star, pseudo = dashed ring + class shape, wrong = red + cross,
 *      unlabelled = thin grey. Each tile shows its class number in the corner. o: size (46 px tiles), gap (6), maxRows (6), label (aria-label), onHover(i, item, ev), onSelect(i, item). set(items) redraws; i is the index in the array.
 * BARS (DOM)
 *  SSL.classBars(parent, o?) -> {el, set(values, o2?)}   one row per class: swatch (colour + shape), name, value text and a bar. o: title, names (default the digits 0 to 9), K (10), fmt (the value text), unit.
 *      set(values, {max, fmt, of (array of totals: the text becomes 'v of total' and the bar v / total), note}); max defaults to the largest value, or 1 when `of` is not given and all values are at most 1.
 * LEARNING CURVES (canvas)
 *  SSL.curves(p, series, o) -> undefined   series [{label, x [], mean [], sd [] (optional: a band mean +- sd), k (colour and shape index, default the position), dash [] (optional), w, markers (true)}]. o: xlabel, ylabel,
 *      ylim ([0.5, 1] default: the range of the data), xlim, hlines [{y, label, dash}] (a reference line, e.g. 'all labels 0.965'), vline {x, label} (the current x), xticks, yfmt (percent by default), band (0.16 alpha).
 *  SSL.curveLegend(parent, series) -> element
 * TABLE (DOM)
 *  SSL.table(parent, o?) -> {el, wrap, set(head, rows, o2?)}   as ANO.table: head strings or {text, title}; a cell is a string, a number or {text | html, cls ('good' | 'warn' | 'bad'), title, strong}; o: caption, onRow(i); o2: highlight, selected.
 */
(function () {
  'use strict';
  const SSL = (window.SSL = {}), h = UI.h;

  /* ---------- formats and notes ---------- */
  SSL.n = (x) => (x == null || !isFinite(x) ? 'n/a' : Math.round(x).toLocaleString('en-US'));
  SSL.f = (x, d) => (x == null || !isFinite(x) ? 'n/a' : (+x).toFixed(d == null ? 2 : d).replace('-', '−'));
  SSL.pct = (x, d) => (x == null || !isFinite(x) ? 'n/a' : (100 * x).toFixed(d == null ? 1 : d) + '%');
  SSL.acc = (x) => (x == null || !isFinite(x) ? 'n/a' : (+x).toFixed(3));
  SSL.score = (x, d) => (x == null || Number.isNaN(x) ? 'n/a' : !isFinite(x) ? (x > 0 ? '∞' : '−∞') : SSL.f(x, d == null ? 3 : d));
  SSL.digitName = (k) => String(k);
  SSL.NOTE_TOY = 'TOY made by us: the points come from a recipe, so we know every true label.';
  SSL.NOTE_DIGITS = 'Real data: scikit-learn’s 1,797 handwritten digits (8 by 8 pixels); 1,257 are the pool, 540 the test set.';
  SSL.NOTE_FRESH = 'Fresh run: JavaScript draws its own random numbers, so these numbers differ from the class numbers by the draw; the class numbers are in the box.';
  SSL.classes = function (K, names) { const out = []; for (let k = 0; k < K; k++) { const st = UI.cls(k); out.push({ index: k, label: names ? names[k] : String(k), color: st.color, shape: st.shape }); } return out; };

  /* ---------- markers ---------- */
  const badColor = () => UI.colors().bad || '#c0392b';
  SSL.mark = function (ctx, col, state, k, x, y, o) {
    o = o || {}; const r = o.r || 4.4, st = k != null && k >= 0 ? UI.cls(k) : { color: col.muted, shape: 'circle' };
    ctx.save(); if (o.alpha != null) ctx.globalAlpha = o.alpha;
    if (state === 'labelled') {
      UI.markerPath(ctx, 'star', x, y, r * 1.35); ctx.fillStyle = st.color; ctx.fill(); ctx.lineWidth = 1.8; ctx.strokeStyle = col.ink; ctx.stroke();
      if (k != null && k >= 0 && st.shape !== 'cross') { UI.markerPath(ctx, st.shape, x, y + r * 0.08, r * 0.46); ctx.fillStyle = col.surface; ctx.fill(); } else if (st.shape === 'cross') { UI.markerPath(ctx, 'cross', x, y, r * 0.4); ctx.strokeStyle = col.surface; ctx.lineWidth = 1.4; ctx.stroke(); }
    } else if (state === 'pseudo' || state === 'wrong') {
      UI.markerPath(ctx, st.shape, x, y, r);
      if (st.shape === 'cross') { ctx.strokeStyle = st.color; ctx.lineWidth = 2; ctx.stroke(); } else { ctx.fillStyle = st.color; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = col.surface; ctx.stroke(); }
      ctx.beginPath(); ctx.arc(x, y, r + 3.4, 0, 2 * Math.PI); ctx.lineWidth = 1.6; ctx.strokeStyle = col.ink; ctx.stroke();
      if (state === 'wrong') { const q = r * 0.95; ctx.beginPath(); ctx.moveTo(x - q, y - q); ctx.lineTo(x + q, y + q); ctx.moveTo(x + q, y - q); ctx.lineTo(x - q, y + q); ctx.lineWidth = 2.4; ctx.strokeStyle = badColor(); ctx.stroke(); }
    } else {
      const g = o.guess != null && o.guess >= 0 ? UI.cls(o.guess).color : col.muted; ctx.beginPath(); ctx.arc(x, y, r * 0.62, 0, 2 * Math.PI); ctx.fillStyle = g; ctx.globalAlpha = (o.alpha == null ? 1 : o.alpha) * (o.guess != null && o.guess >= 0 ? 0.7 : 0.55); ctx.fill();
    }
    ctx.restore();
  };
  const svgEl = (tag, attrs) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
  function swatch(kind, color, color2) {
    const s = svgEl('svg', { viewBox: '0 0 18 14', width: '18', height: '14', 'aria-hidden': 'true' }); let a = 9, b = 7;
    const star = (r) => { let d = ''; for (let i = 0; i < 10; i++) { const t = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? r * 0.5 : r; d += (i ? 'L' : 'M') + (a + rr * Math.cos(t)).toFixed(2) + ' ' + (b + rr * Math.sin(t)).toFixed(2); } return d + 'Z'; };
    if (kind === 'star') s.append(svgEl('path', { d: star(6.4), fill: color, stroke: 'currentColor', 'stroke-width': '1.3' }));
    else if (kind === 'ring') { s.append(svgEl('circle', { cx: a, cy: b, r: 3.2, fill: color })); s.append(svgEl('circle', { cx: a, cy: b, r: 6, fill: 'none', stroke: 'currentColor', 'stroke-width': '1.4' })); }
    else if (kind === 'wrong') { s.append(svgEl('circle', { cx: a, cy: b, r: 3.2, fill: color })); s.append(svgEl('circle', { cx: a, cy: b, r: 6, fill: 'none', stroke: 'currentColor', 'stroke-width': '1.3' })); s.append(svgEl('path', { d: 'M5 3L13 11M13 3L5 11', stroke: color2 || '#c0392b', 'stroke-width': '2', fill: 'none' })); }
    else s.append(svgEl('circle', { cx: a, cy: b, r: 2.6, fill: color, opacity: '0.75' }));
    return s;
  }
  SSL.statusLegend = function (parent, o) {
    o = o || {}; const c = UI.colors(), box = h('div', { class: 'legend', style: { color: 'var(--ink2)' } });
    box.append(h('span', null, swatch('star', c.c[0]), 'labelled by hand'));
    if (o.pseudo !== false) box.append(h('span', null, swatch('ring', c.c[0]), 'pseudo-labelled (ring)'));
    if (o.wrong) box.append(h('span', null, swatch('wrong', c.c[0], c.bad), 'pseudo-label is wrong'));
    box.append(h('span', null, swatch('dot', c.muted), o.guess ? 'unlabelled (dot = current guess)' : 'unlabelled'));
    if (parent) parent.append(box); return box;
  };
  SSL.classLegend = function (parent, K, names) { const items = SSL.classes(K, names).map((c) => ({ label: c.label, color: c.color, shape: c.shape })); return UI.legend(parent || document.createElement('div'), items); };

  /* ---------- graph edges, paths ---------- */
  SSL.edges = function (p, X, g, o) {
    o = o || {}; const c = p.ctx, col = p.col, n = g.n, max = o.max || 6000, thr = o.threshold == null ? 0.05 : o.threshold, rowsOnly = o.rows ? new Set(o.rows) : null; let count = 0;
    c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip(); c.lineWidth = o.w || 1; c.strokeStyle = o.color || col.muted;
    const seg = (i, j, a) => { c.globalAlpha = a; c.beginPath(); c.moveTo(p.X(X[i][0]), p.Y(X[i][1])); c.lineTo(p.X(X[j][0]), p.Y(X[j][1])); c.stroke(); count++; };
    const a0 = o.alpha == null ? 0.32 : o.alpha;
    if (g.kind === 'knn') {
      const k = g.k, has = (j, i) => { for (let t = 0; t < k; t++) if (g.nbr[j * k + t] === i) return true; return false; };
      for (let i = 0; i < n && count < max; i++) { if (rowsOnly && !rowsOnly.has(i)) continue; for (let t = 0; t < k; t++) { const j = g.nbr[i * k + t]; if (j === i || (j < i && has(j, i) && !(rowsOnly && rowsOnly.has(j) === false))) continue; seg(i, j, a0); if (count >= max) break; } }
    } else if (g.kind === 'eps') {
      for (let i = 0; i < n && count < max; i++) { if (rowsOnly && !rowsOnly.has(i)) continue; const nb = g.adj[i]; for (let t = 0; t < nb.length; t++) { const j = nb[t]; if (j > i || (rowsOnly && !rowsOnly.has(j))) seg(i, j, a0); if (count >= max) break; } }
    } else {
      for (let i = 0; i < n && count < max; i++) { if (rowsOnly && !rowsOnly.has(i)) continue; for (let j = i + 1; j < n; j++) { const w = g.K[i * n + j]; if (w > thr) { seg(i, j, a0 * Math.min(1, 0.25 + w)); if (count >= max) break; } } }
    }
    c.restore(); return count;
  };
  SSL.path = function (p, X, nodes, o) {
    o = o || {}; const c = p.ctx, col = p.col, pts = nodes.map((v) => (Array.isArray(v) ? v : v === -1 ? o.ends && o.ends[0] : v === -2 ? o.ends && o.ends[1] : X[v])).filter(Boolean);
    if (pts.length < 2) return; c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip(); c.beginPath(); pts.forEach((q, i) => c[i ? 'lineTo' : 'moveTo'](p.X(q[0]), p.Y(q[1])));
    c.lineWidth = o.w || 3.5; c.lineJoin = 'round'; c.lineCap = 'round'; c.strokeStyle = o.color || col.ink; c.stroke();
    if (o.dots !== false) { c.fillStyle = o.color || col.ink; pts.forEach((q) => { c.beginPath(); c.arc(p.X(q[0]), p.Y(q[1]), 2.6, 0, 2 * Math.PI); c.fill(); }); }
    c.restore();
  };
  SSL.nearest = function (p, X, rows, px, py, maxPx) {
    const lim = (maxPx == null ? 14 : maxPx) ** 2; let best = -1, bd = Infinity;
    for (const i of rows) { const dx = p.X(X[i][0]) - px, dy = p.Y(X[i][1]) - py, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
    return bd <= lim ? best : -1;
  };

  /* ---------- scatter ---------- */
  function bounds(X, pad) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; for (const q of X) { if (q[0] < x0) x0 = q[0]; if (q[0] > x1) x1 = q[0]; if (q[1] < y0) y0 = q[1]; if (q[1] > y1) y1 = q[1]; }
    const dx = (x1 - x0) * pad || 1, dy = (y1 - y0) * pad || 1; return { x: [x0 - dx, x1 + dx], y: [y0 - dy, y1 + dy] };
  }
  SSL.boundary = function (p, probFn, o) {
    o = o || {}; const nx = o.nx || 72, ny = o.ny || 54, strength = o.strength == null ? 0.32 : o.strength, f = p.field(probFn, nx, ny), c0 = UI.rgb(p.col.c[0]), c1 = UI.rgb(p.col.c[1]);
    p.heat(f, (v) => { const q = Math.min(1, Math.abs(v - 0.5) * 2), cc = v < 0.5 ? c0 : c1; return [cc[0], cc[1], cc[2], Math.round(255 * strength * (0.25 + 0.75 * q))]; });
    if (o.contour !== false) p.contour(f, 0.5, { color: p.col.ink, w: 2, dash: [6, 4] });
  };
  SSL.scatter = function (p, X, o) {
    o = o || {}; const c = p.ctx, col = p.col, n = X.length, r = o.r || 4.4, st = o.status, lab = o.label, truth = o.truth, guess = o.guess, B = bounds(X, 0.08);
    p.xlim = (o.xlim || B.x).slice(); p.ylim = (o.ylim || B.y).slice(); p._layout();
    if (o.axes !== false) p.axes({ xlabel: o.xlabel, ylabel: o.ylabel, grid: o.grid !== false });
    if (o.edges) SSL.edges(p, X, o.edges, { alpha: o.edgeAlpha, rows: o.edgeRows });
    if (o.path) SSL.path(p, X, o.path, { ends: o.pathEnds });
    const rows = { labelled: [], pseudo: [], wrong: [] }, dim = o.dim == null ? 1 : o.dim;
    p.clip(() => {
      for (let i = 0; i < n; i++) { if (st && st[i]) continue; const q = X[i], k = o.showTruth && truth ? truth[i] : -1; if (o.showTruth && truth) { const s = UI.cls(k); c.globalAlpha = 0.8 * dim; UI.markerPath(c, s.shape, p.X(q[0]), p.Y(q[1]), r * 0.7); if (s.shape === 'cross') { c.strokeStyle = s.color; c.lineWidth = 1.6; c.stroke(); } else { c.fillStyle = s.color; c.fill(); } c.globalAlpha = 1; } else SSL.mark(c, col, 'unlabelled', -1, p.X(q[0]), p.Y(q[1]), { r, guess: guess ? guess[i] : null, alpha: dim }); }
      for (let i = 0; i < n; i++) { if (!st || st[i] !== 2) continue; const bad = truth && lab[i] !== truth[i]; rows[bad ? 'wrong' : 'pseudo'].push(i); if (bad) rows.pseudo.push(i); SSL.mark(c, col, bad ? 'wrong' : 'pseudo', lab[i], p.X(X[i][0]), p.Y(X[i][1]), { r }); }
      for (let i = 0; i < n; i++) { if (!st || st[i] !== 1) continue; rows.labelled.push(i); SSL.mark(c, col, 'labelled', lab[i], p.X(X[i][0]), p.Y(X[i][1]), { r: r * 1.15 }); }
      if (o.halo) for (const i of o.halo) { c.beginPath(); c.arc(p.X(X[i][0]), p.Y(X[i][1]), r + 7, 0, 2 * Math.PI); c.lineWidth = 3; c.strokeStyle = UI.alpha(col.accent, 0.85); c.stroke(); }
      if (o.ring) for (const i of o.ring) { c.beginPath(); c.arc(p.X(X[i][0]), p.Y(X[i][1]), r + 4.5, 0, 2 * Math.PI); c.lineWidth = 1.8; c.strokeStyle = col.ink; c.stroke(); }
    });
    return { rows };
  };

  /* ---------- the six-node graph ---------- */
  SSL.nodeGraph = function (p, o) {
    const c = p.ctx, col = p.col, W = o.W, n = W.length, names = o.names || ['a1', 'a2', 'a3', 'b1', 'b2', 'b3'], lay = o.layout || ML.toys12().graph_toy.layout, dec = o.decimals == null ? 3 : o.decimals, scores = o.scores || new Array(n).fill(0), fixed = o.fixed || [];
    p.xlim = [0, 1]; p.ylim = [0, 1]; p._layout(); const pos = names.map((nm) => ({ x: p.X(lay[nm][0]), y: p.Y(lay[nm][1]) })), R = Math.max(18, Math.min(30, p.pw / 15));
    c.save(); c.font = '600 12px ' + getComputedStyle(document.body).fontFamily;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const w = W[i][j]; if (!(w > 0)) continue; const hot = o.explain != null && (i === o.explain || j === o.explain);
      c.beginPath(); c.moveTo(pos[i].x, pos[i].y); c.lineTo(pos[j].x, pos[j].y); c.lineWidth = Math.max(1, 3.2 * w); c.strokeStyle = hot ? col.accent : col.muted; c.globalAlpha = hot ? 0.95 : 0.7; c.stroke(); c.globalAlpha = 1;
      if (o.edgeLabels !== false && (w !== 1 || hot)) { const mx = (pos[i].x + pos[j].x) / 2, my = (pos[i].y + pos[j].y) / 2, t = String(+w.toPrecision(3)); c.textAlign = 'center'; c.textBaseline = 'middle'; c.lineWidth = 4; c.strokeStyle = col.surface; c.strokeText(t, mx, my - 9); c.fillStyle = hot ? col.accent : col.ink2; c.fillText(t, mx, my - 9); }
    }
    for (let i = 0; i < n; i++) {
      const s = scores[i] || 0, pos0 = s >= 0, k = pos0 ? 0 : 1, sty = UI.cls(k), a = Math.min(1, Math.abs(s)), isFixed = fixed[i] != null && !Number.isNaN(fixed[i]);
      c.save(); UI.markerPath(c, sty.shape, pos[i].x, pos[i].y, R); c.fillStyle = col.surface; c.fill(); c.globalAlpha = 0.18 + 0.82 * a; c.fillStyle = sty.color; c.fill(); c.globalAlpha = 1;
      c.lineWidth = o.selected === i ? 3.2 : 1.6; c.strokeStyle = o.selected === i ? col.accent : col.ink; c.stroke(); c.restore();
      if (isFixed) { UI.markerPath(c, 'star', pos[i].x - R * 0.95, pos[i].y - R * 0.95, 7); c.fillStyle = sty.color; c.fill(); c.lineWidth = 1.4; c.strokeStyle = col.ink; c.stroke(); }
      c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillStyle = col.ink; c.font = '700 13px ' + getComputedStyle(document.body).fontFamily; c.fillText(names[i], pos[i].x, pos[i].y - (o.showValues === false ? 0 : 7));
      if (o.showValues !== false) { c.font = '600 12px ' + getComputedStyle(document.body).fontFamily; c.fillText((s < 0 ? '−' : '') + Math.abs(s).toFixed(dec), pos[i].x, pos[i].y + 9); }
      if (o.explain === i) { c.beginPath(); c.arc(pos[i].x, pos[i].y, R + 6, 0, 2 * Math.PI); c.lineWidth = 2.4; c.strokeStyle = col.accent; c.stroke(); }
    }
    c.restore(); return { px: pos, radius: R };
  };

  /* ---------- digits ---------- */
  SSL.digitItems = function (rows, o) {
    o = o || {}; const P = ML.digitsSplit().pool, truthA = o.truth || P.y, lab = o.labelled instanceof Set ? o.labelled : new Set(o.labelled || []), out = [];
    for (const row of rows) {
      const truth = truthA[row], ps = o.pseudo ? o.pseudo[row] : -1, gs = o.guess ? o.guess[row] : -1; let status = 'unlabelled', label = o.showTruth ? truth : gs >= 0 ? gs : -1;
      if (lab.has(row)) { status = 'labelled'; label = truth; } else if (ps != null && ps >= 0) { status = ps === truth ? 'pseudo' : 'wrong'; label = ps; }
      const nm = o.names ? o.names[label] : label;
      out.push({ row, pixels: ML.digitPixels(row), label, status, truth, tip: '<b>pool image ' + row + '</b><br>truth: ' + truth + (status === 'labelled' ? '<br>labelled by hand' : status === 'pseudo' ? '<br>pseudo-label ' + nm + ' (right)' : status === 'wrong' ? '<br>pseudo-label ' + nm + ' (wrong)' : label >= 0 ? '<br>current guess ' + nm : '<br>unlabelled') });
    }
    return out;
  };
  SSL.digitGrid = function (parent, o) {
    o = o || {}; const size = o.size || 46, gap = o.gap == null ? 6 : o.gap, canvas = h('canvas', { role: 'img', 'aria-label': o.label || 'Digit images', style: { display: 'block', width: '100%' } }), box = h('div', { class: 'ssl-digits', style: { margin: '6px 0' } }, canvas);
    if (parent) parent.append(box); let items = [], sel = -1, cols = 1, rowsN = 1, dpr = 1, W = 0, hover = -1; const ctx = canvas.getContext('2d');
    function layout() {
      W = Math.max(200, Math.floor(box.clientWidth || 300)); cols = Math.max(1, Math.floor((W + gap) / (size + gap))); rowsN = Math.max(1, Math.min(o.maxRows || 6, Math.ceil(items.length / cols)));
      const Hh = rowsN * (size + gap) - gap + 2; dpr = Math.min(window.devicePixelRatio || 1, 2.5); canvas.width = Math.round(W * dpr); canvas.height = Math.round(Hh * dpr); canvas.style.height = Hh + 'px';
    }
    function draw() {
      const col = UI.colors(); layout(); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, canvas.width, canvas.height); const cap = cols * rowsN; ctx.font = '700 12px ' + getComputedStyle(document.body).fontFamily;
      items.slice(0, cap).forEach((it, i) => {
        const x = (i % cols) * (size + gap) + 1, y = Math.floor(i / cols) * (size + gap) + 1, k = it.label, st = k != null && k >= 0 ? UI.cls(k) : { color: col.muted, shape: 'circle' };
        UI.drawDigit(ctx, it.pixels, x, y, size, col);
        ctx.save();
        if (it.status === 'labelled') { ctx.lineWidth = 3.4; ctx.strokeStyle = st.color; ctx.strokeRect(x - 1, y - 1, size + 2, size + 2); }
        else if (it.status === 'pseudo') { ctx.lineWidth = 2.4; ctx.setLineDash([5, 3]); ctx.strokeStyle = st.color; ctx.strokeRect(x - 1, y - 1, size + 2, size + 2); }
        else if (it.status === 'wrong') { ctx.lineWidth = 2.6; ctx.strokeStyle = col.bad; ctx.strokeRect(x - 1, y - 1, size + 2, size + 2); }
        ctx.restore();
        if (it.status !== 'unlabelled') {
          const gx = x + 8, gy = y + 8;
          if (it.status === 'labelled') { UI.markerPath(ctx, 'star', gx, gy, 6.5); ctx.fillStyle = st.color; ctx.fill(); ctx.lineWidth = 1.3; ctx.strokeStyle = col.ink; ctx.stroke(); }
          else { UI.markerPath(ctx, st.shape, gx, gy, 4.6); if (st.shape === 'cross') { ctx.strokeStyle = st.color; ctx.lineWidth = 2; ctx.stroke(); } else { ctx.fillStyle = st.color; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = col.surface; ctx.stroke(); } if (it.status === 'wrong') { ctx.beginPath(); ctx.moveTo(gx - 4, gy - 4); ctx.lineTo(gx + 4, gy + 4); ctx.moveTo(gx + 4, gy - 4); ctx.lineTo(gx - 4, gy + 4); ctx.lineWidth = 2; ctx.strokeStyle = col.bad; ctx.stroke(); } }
        }
        if (k != null && k >= 0) { const t = it.status === 'unlabelled' ? '?' + k : String(k); ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.lineWidth = 3.4; ctx.strokeStyle = col.surface; ctx.lineJoin = 'round'; ctx.strokeText(t, x + size - 3, y + size - 2); ctx.fillStyle = it.status === 'unlabelled' ? col.ink2 : st.color; ctx.fillText(t, x + size - 3, y + size - 2); }
        if (i === sel || i === hover) { ctx.lineWidth = 2.2; ctx.strokeStyle = col.accent; ctx.strokeRect(x - 2.5, y - 2.5, size + 5, size + 5); }
      });
    }
    const indexAt = (ev) => { const r = canvas.getBoundingClientRect(), x = (ev.clientX - r.left) * (W / r.width), y = (ev.clientY - r.top) * (parseFloat(canvas.style.height) / r.height), c = Math.floor(x / (size + gap)), rr = Math.floor(y / (size + gap)); if (c < 0 || c >= cols || rr < 0 || rr >= rowsN || x - c * (size + gap) > size || y - rr * (size + gap) > size) return -1; const i = rr * cols + c; return i < items.length ? i : -1; };
    canvas.addEventListener('pointermove', (ev) => { const i = indexAt(ev); if (i !== hover) { hover = i; draw(); } if (i >= 0) { if (o.onHover) o.onHover(i, items[i], ev); UI.tip.show(items[i].tip || '', ev.clientX, ev.clientY); } else UI.tip.hide(); });
    canvas.addEventListener('pointerleave', () => { hover = -1; UI.tip.hide(); draw(); });
    canvas.addEventListener('click', (ev) => { const i = indexAt(ev); if (i >= 0) { sel = i; draw(); if (o.onSelect) o.onSelect(i, items[i]); } });
    if (window.ResizeObserver) new ResizeObserver(() => { if (items.length) draw(); }).observe(box); window.addEventListener('themechange', draw);
    return { el: box, canvas, set(its) { items = its || []; canvas.setAttribute('aria-label', (o.label || 'Digit images') + ': ' + items.length + ' images'); draw(); }, select(i) { sel = i; draw(); } };
  };

  /* ---------- per-class bars ---------- */
  SSL.classBars = function (parent, o) {
    o = o || {}; const K = o.K || 10, names = o.names || Array.from({ length: K }, (_, k) => String(k)), list = h('div', { role: 'list', 'aria-label': o.title || 'Per class', style: { display: 'grid', gap: '6px', margin: '8px 6px 4px' } }), noteEl = h('p', { class: 'note', style: { margin: '6px 6px 0' } });
    const box = h('section', { class: 'card panel' }, o.title ? h('h3', { text: o.title }) : null, list, noteEl); if (parent) parent.append(box); let last = null;
    function render() {
      if (!last) return; const v = last.values, of = last.of, fmt = last.fmt || o.fmt || ((x) => SSL.n(x)), mx = last.max != null ? last.max : of ? 1 : Math.max(1e-9, ...v.filter((x) => isFinite(x)), v.every((x) => !(x > 1)) ? 1 : 0); list.textContent = '';
      for (let k = 0; k < K; k++) {
        const st = UI.cls(k), sw = UI.legendSwatch(st.shape, st.color), val = v[k], frac = of ? (of[k] ? val / of[k] : 0) : isFinite(val) ? val / mx : 0, text = of ? SSL.n(val) + ' of ' + SSL.n(of[k]) : fmt(val);
        sw.style.width = '14px'; sw.style.height = '14px'; sw.style.flex = 'none';
        const bar = h('i', { style: { display: 'block', height: '100%', width: (100 * Math.max(0, Math.min(1, frac))) + '%', background: st.color, borderRadius: '3px', minWidth: val > 0 ? '2px' : '0' } });
        list.append(h('div', { role: 'listitem', 'aria-label': names[k] + ': ' + text, style: { display: 'grid', gridTemplateColumns: '38px minmax(0, 1fr) auto', alignItems: 'center', gap: '8px', fontSize: '13px' } },
          h('span', { style: { display: 'inline-flex', alignItems: 'center', gap: '5px', color: 'var(--ink2)' } }, sw, h('span', { text: names[k] })),
          h('span', { style: { display: 'block', height: '9px', background: 'var(--surface)', borderRadius: '3px', overflow: 'hidden' }, 'aria-hidden': 'true' }, bar),
          h('span', { style: { textAlign: 'right', fontVariantNumeric: 'tabular-nums', color: 'var(--ink)', minWidth: '4.5em' }, text })));
      }
      noteEl.textContent = last.note || ''; noteEl.style.display = last.note ? '' : 'none';
    }
    window.addEventListener('themechange', render);
    return { el: box, set(values, o2) { last = { values: Array.from(values), of: o2 && o2.of, max: o2 && o2.max, fmt: o2 && o2.fmt, note: o2 && o2.note }; render(); } };
  };

  /* ---------- learning curves ---------- */
  SSL.curves = function (p, series, o) {
    o = o || {}; const c = p.ctx, col = p.col; let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const s of series) s.x.forEach((x, i) => { const m = s.mean[i], d = s.sd ? s.sd[i] : 0; if (!isFinite(m)) return; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, m - d); y1 = Math.max(y1, m + d); });
    for (const hl of o.hlines || []) { y0 = Math.min(y0, hl.y); y1 = Math.max(y1, hl.y); }
    const padY = (y1 - y0) * 0.06 || 0.05; p.xlim = (o.xlim || [x0, x1]).slice(); p.ylim = (o.ylim || [Math.max(0, y0 - padY), Math.min(1.0, y1 + padY)]).slice(); p._layout();
    p.axes({ xlabel: o.xlabel || 'labelled examples', ylabel: o.ylabel || 'test accuracy', xticks: o.xticks, yfmt: o.yfmt || ((v) => Math.round(v * 100) + '%') });
    for (const hl of o.hlines || []) { p.clip(() => p.seg(p.vx[0], hl.y, p.vx[1], hl.y, { color: col.muted, w: 1.5, dash: hl.dash || [6, 4] })); if (hl.label) p.text(p.vx[1], hl.y, hl.label, { align: 'right', dy: -9, color: col.ink2, size: 12, halo: true }); }
    if (o.vline) { p.clip(() => p.seg(o.vline.x, p.vy[0], o.vline.x, p.vy[1], { color: col.accent, w: 1.6, dash: [3, 3] })); if (o.vline.label) p.text(o.vline.x, p.vy[1], o.vline.label, { dx: 4, dy: 10, color: col.ink2, size: 12, halo: true }); }
    series.forEach((s, si) => {
      const st = UI.cls(s.k == null ? si : s.k), pts = []; s.x.forEach((x, i) => { if (isFinite(s.mean[i])) pts.push([x, s.mean[i], s.sd ? s.sd[i] : 0]); });
      if (s.sd && pts.length > 1) { p.poly(pts.map((q) => [q[0], q[1] + q[2]]).concat(pts.slice().reverse().map((q) => [q[0], q[1] - q[2]])), { fill: st.color, alpha: o.band == null ? 0.16 : o.band }); }
      p.line(pts, { color: st.color, w: s.w || 2.4, dash: s.dash });
      if (s.markers !== false) pts.forEach((q) => p.dot(q[0], q[1], { shape: st.shape, fill: st.color, r: 4 }));
    });
  };
  SSL.curveLegend = function (parent, series) { const items = series.map((s, i) => { const st = UI.cls(s.k == null ? i : s.k); return { label: s.label, color: st.color, shape: st.shape }; }); return UI.legend(parent || document.createElement('div'), items); };

  /* ---------- table ---------- */
  SSL.table = function (parent, o) {
    o = o || {}; const thead = h('thead'), tb = h('tbody'), table = h('table', { class: 't compact' }, o.caption ? h('caption', { class: 'sr-only', text: o.caption }) : null, thead, tb), wrap = h('div', { class: 'tablewrap' }, table);
    if (parent) parent.append(wrap);
    const cellEl = (tag, cell, extra) => {
      const spec = cell != null && typeof cell === 'object' && !cell.nodeType ? cell : { text: cell }, el = h(tag, { class: spec.cls || null, title: spec.title || null, scope: extra && extra.scope });
      if (spec.html != null) el.innerHTML = spec.html; else el.textContent = spec.text == null ? '' : String(spec.text); if (spec.strong) el.style.fontWeight = '700'; return el;
    };
    return { el: table, wrap, set(head, rows, o2) {
      o2 = o2 || {}; const hi = new Set(o2.highlight == null ? [] : Array.isArray(o2.highlight) ? o2.highlight : [o2.highlight]);
      thead.textContent = ''; thead.append(h('tr', null, head.map((t) => cellEl('th', t, { scope: 'col' })))); tb.textContent = '';
      rows.forEach((r, i) => {
        const tr = h('tr', { 'aria-selected': o2.selected === i ? 'true' : null, tabindex: o.onRow ? '0' : null, style: o.onRow ? { cursor: 'pointer' } : null }, r.map((cl) => cellEl('td', cl)));
        if (hi.has(i)) { tr.style.background = 'var(--surface)'; tr.style.fontWeight = '700'; } if (o2.selected === i) tr.style.outline = '2px solid var(--c1)';
        if (o.onRow) { tr.addEventListener('click', () => o.onRow(i)); tr.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); o.onRow(i); } }); }
        tb.append(tr);
      });
    } };
  };
})();
