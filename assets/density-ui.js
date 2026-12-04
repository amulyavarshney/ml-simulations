/* density-ui.js: shared drawing and formatting helpers for the Session 9 density pages (namespace DEN).
 * Needs ui.js, ml-cluster.js, ml-density.js and cluster-ui.js (it reuses CLU for colours, shapes, scatter and number formats; UI for the plot).
 * Page libs: ['cluster', 'density', 'clusterui', 'densityui'] (+ 'california', 'pinned9', 'retail' as needed; tools/make-pages.js orders them).
 * Every drawing function is called inside  plot.draw = (p) => {...}  where p is a UI.Plot. Colours come from p.col, so light and dark mode need no extra code.
 * For the same scale on both axes (maps, eps circles) create the plot with {equal: true} and give it xlim / ylim of the data (CLU.limits(X) does).
 *
 * NOISE IS NEVER A COLOUR. Label -1 is drawn as a small grey cross in every function here (CLU.cls(-1) is the same cross). A cluster is colour AND marker shape (UI.cls).
 *
 * MARKERS FOR POINT ROLES (DBSCAN)
 *  DEN.roles(p, X, labels, isCore, o?)   core points are filled markers in the cluster colour and shape, border points (in a cluster but not core) are the same
 *      marker as an empty ring, noise is the grey cross. o: r (5), ring (index of a selected point: dark ring), faded (indices drawn pale), crossR (r * 0.8).
 *  DEN.rolesLegend(parent) -> element   a legend line: filled = core, ring = border, grey cross = noise (adds it to parent).
 *  DEN.swatch(kind) -> svg element   kind 'core' | 'border' | 'noise' (a small legend swatch; theme colours through CSS variables).
 * SCATTER AND CIRCLES
 *  DEN.scatter(p, X, labels?, o?)   CLU.scatter with the noise (label < 0) drawn first, smaller, so clusters stay on top. o: r (4), noiseR (r * 0.8), alpha, faded, ring.
 *  DEN.probScatter(p, X, labels, probs, o?)   clustered points with marker size growing with membership probability (HDBSCAN probabilities_), noise as small grey crosses. o: rMin (2.5), rMax (7), ring.
 *  DEN.epsCircle(p, point, eps, o?)   circle of radius eps (data units, or km on a km map) around [x, y]; an ellipse when the plot is not equal-aspect. o: color, w (2), dash, fill (alpha, 0.08). On the California km plane the radius is plane km, a few per cent off the great-circle eps: an illustration, not a measurement.
 *  DEN.links(p, X, from, to, o?)   thin lines from row `from` to each row in the array `to` (the neighbours of a point). o: color, w (1.4), dash, alpha.
 *  DEN.coreCircles(p, X, radii, o?)   a thin circle of radius radii[i] around every point (HDBSCAN core distances). o: color, alpha (0.35), only (array of rows to draw).
 *  DEN.mst(p, X, edges, o?)   the minimum spanning tree: edges = res.mst of ML.hdbscan ([{a, b, weight}]); lines between X[a] and X[b]. o: color, w (1.6), alpha, upTo (draw only the first k edges, the k lightest), highlight (an edge index drawn thick).
 *  DEN.nearest(p, X, px, py, maxPx = 14) -> row index of the point closest to the pixel (px, py) (a UI.Plot event gives p.px, p.py), or -1 when none is within maxPx pixels. Use it for click and hover.
 * k-DISTANCE PLOT
 *  DEN.kdistance(p, sorted, o?)   the sorted k-distance curve (a decimated line, at most about 900 vertices; the shape is exact) with axes, an eps line, the knee and the share below the line.
 *      o: eps (horizontal line; null for none), knee ({index, value} from ML.kneedle: a ring and a label), ref ({value, label}: a second dashed line, e.g. the business radius),
 *      unit ('km' or ''), xlabel ('points sorted by k-distance'), ylabel ('distance to the k-th neighbour'), ymax (default: the 99.5th percentile times 1.15, so one far outlier does not flatten the curve), shade (true: tint the part of the curve below the line).
 *      Returns {epsY} (pixel row of the eps line) so a page can place a label.
 *  DEN.dragEps(plot, o) -> {stop()}   makes the eps line of DEN.kdistance draggable on an interactive UI.Plot (new UI.Plot(host, {interactive: true})), with the mouse, touch and the arrow keys.
 *      o: get() -> eps, set(v) (called while dragging, v clamped), min, max, step (arrow key step; shift = 10 times), grab (12 px).
 * EVALUATION
 *  DEN.silhouetteBars(p, s, labels, o?)   the silhouette plot: one thin horizontal bar per point, grouped by cluster (noise last, grey), sorted high to low inside a group, with a dashed line at the mean.
 *      s = per-point silhouette values (ML.silhouetteSamples(...).s), labels = labels of the same rows (with ignoreNoise: labels of the rows ML.silhouetteSamples returned in idx). o: mean (default: the mean of s),
 *      names (cluster captions), xlim ([-1, 1]), gap (3% of the height between groups).
 * MAPS (equal scale on both axes; X = rows [x, y] in km, e.g. ML.californiaKm(): a drawing plane, its km are exact only near latitude 37 N and off by a few per cent elsewhere, up to 7% in the far north)
 *  DEN.map(p, xy, labels?, o?)   scatter of the block groups: clusters in colour and shape, noise as tiny grey crosses (drawn first), 20,640 points in a few milliseconds. o: r (1.7), noiseR (1.1), alpha (0.8), weights (array: marker radius grows with sqrt(weight), e.g. households), centers (hub stars, CLU.centres), faded.
 *  DEN.mapAxes(p, o?)   degree grid for the California km plane: lines and labels every nice number of degrees of longitude and latitude. o: centre ([lonMean, latMean], default DEN.californiaCentre()), lat0 (37), grid (true), labels (true).
 *  DEN.californiaCentre() -> [lonMean, latMean] of the 20,640 block groups (the origin of ML.californiaKm()).
 *  DEN.scaleBar(p, km = 100, o?)   a scale bar in the lower left corner of the plot (label 'about N km': exact at 37 N only, so the label says 'about'). Never read distances off the map: use ML.haversineKm.
 * HDBSCAN
 *  DEN.condensedLayout(res, o?) -> {nodes, maxLambda, width}   layout of the condensed tree of an ML.hdbscan result: nodes[k] = {id, parent, x (centre), size, lambdaBirth, lambdaDeath, widths [{lambda, w}] (the bar's width,
 *      the number of points still in the cluster, after every point that left), selected, label, stability, children}. x runs over 0..n (the root is centred, children sit left and right of the parent's centre line).
 *      o.axis 'lambda' (default) | 'distance' only changes DEN.condensedTree. maxLambda = the largest finite lambda (infinite lambdas, duplicate points, are drawn there).
 *  DEN.condensedTree(p, res, o?)   the condensed tree: each cluster is a vertical bar whose width is the number of points still in it, root at the top, density (lambda = 1 / distance) growing downwards; horizontal links at splits;
 *      selected clusters in their colour with a heavier outline, the others grey; the stability printed beside each cluster. o: axis ('lambda' | 'distance'), stability (true), minLabelWidth (56 px: no text on narrow or short bars, so labels never overlap), highlight (a cluster id: dark outline).
 *      Sets the plot limits itself and draws its own axes (x: 'number of points', y: 'lambda = 1 / distance').
 * FORMATS (reuse CLU.n, CLU.f, CLU.pct, CLU.sig, CLU.signed)
 *  DEN.km(x, d = 1) -> '5.0 km'     DEN.score(x, d = 3) -> '0.341' ('n/a' for NaN)     DEN.lam(x) -> 3 significant digits, 'infinity' for Infinity
 *  DEN.share(x, d = 1) -> '9.1%'    DEN.role(isCore, label) -> 'core' | 'border' | 'noise'
 */
(function () {
  'use strict';
  const DEN = (window.DEN = {}), h = UI.h;

  /* ---------- formats ---------- */
  DEN.km = (x, d) => (x == null || !isFinite(x) ? '–' : (+x).toFixed(d == null ? 1 : d) + ' km');
  DEN.score = (x, d) => (x == null || Number.isNaN(x) ? 'n/a' : !isFinite(x) ? '–' : CLU.f(x, d == null ? 3 : d));
  DEN.lam = (x) => (x === Infinity ? 'infinity' : CLU.sig(x));
  DEN.share = (x, d) => CLU.pct(x, d == null ? 1 : d);
  DEN.role = (isCore, label) => (label < 0 ? 'noise' : isCore ? 'core' : 'border');

  /* ---------- helpers ---------- */
  function clipRect(p) { const c = p.ctx; c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip(); }
  const px = (p, v) => Math.abs(p.X(v) - p.X(0)), py = (p, v) => Math.abs(p.Y(v) - p.Y(0));
  const pct99 = (a) => { const s = a.slice().sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(0.995 * s.length))]; };

  /* ---------- scatter ---------- */
  DEN.scatter = function (p, X, labels, o) {
    o = o || {}; const r = o.r || 4, nz = [], cl = [], faded = o.faded ? new Set(o.faded) : null;
    if (!labels) { CLU.scatter(p, X, null, o); return; }
    for (let i = 0; i < X.length; i++) (labels[i] < 0 ? nz : cl).push(i);
    const sub = (idx, rr) => ({ X: idx.map((i) => X[i]), L: idx.map((i) => labels[i]), F: faded ? idx.map((i, j) => (faded.has(i) ? j : -1)).filter((j) => j >= 0) : null, ring: o.ring != null ? idx.indexOf(o.ring) : -1, r: rr });
    const a = sub(nz, o.noiseR || r * 0.8), b = sub(cl, r);
    if (a.X.length) CLU.scatter(p, a.X, a.L, { r: a.r, alpha: o.alpha, faded: a.F, ring: a.ring >= 0 ? a.ring : null });
    if (b.X.length) CLU.scatter(p, b.X, b.L, { r, alpha: o.alpha, faded: b.F, ring: b.ring >= 0 ? b.ring : null });
  };

  DEN.roles = function (p, X, labels, isCore, o) {
    o = o || {}; const c = p.ctx, col = p.col, r = o.r || 5, faded = o.faded ? new Set(o.faded) : null;
    c.save(); clipRect(p);
    for (let pass = 0; pass < 2; pass++) { // noise first, so that cluster markers lie on top
      for (let i = 0; i < X.length; i++) {
        const k = labels[i]; if ((pass === 0) !== (k < 0)) continue; const x = p.X(X[i][0]), y = p.Y(X[i][1]); c.globalAlpha = faded && faded.has(i) ? 0.2 : 1;
        if (k < 0) { UI.markerPath(c, 'cross', x, y, o.crossR || r * 0.8); c.strokeStyle = col.muted; c.lineWidth = 2; c.lineCap = 'round'; c.stroke(); continue; }
        const st = UI.cls(k);
        UI.markerPath(c, st.shape, x, y, r);
        if (isCore[i]) { c.fillStyle = st.color; c.fill(); c.lineWidth = 1; c.strokeStyle = col.surface; c.stroke(); }
        else { c.fillStyle = UI.alpha(col.surface, 0.9); c.fill(); c.lineWidth = 2.2; c.strokeStyle = st.color; c.stroke(); }
      }
    }
    c.restore(); if (o.ring != null && X[o.ring]) p.ring(X[o.ring][0], X[o.ring][1], r + 6, { color: col.ink, w: 2 });
  };
  DEN.swatch = function (kind) {
    const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); s.setAttribute('viewBox', '0 0 14 14'); s.setAttribute('aria-hidden', 'true');
    const add = (tag, a) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in a) e.setAttribute(k, a[k]); s.append(e); };
    if (kind === 'core') add('circle', { cx: 7, cy: 7, r: 4.6, fill: 'var(--c1)' });
    else if (kind === 'border') add('circle', { cx: 7, cy: 7, r: 4.2, fill: 'var(--surface)', stroke: 'var(--c1)', 'stroke-width': 2.2 });
    else add('path', { d: 'M3.4 3.4L10.6 10.6M10.6 3.4L3.4 10.6', stroke: 'var(--muted)', 'stroke-width': 2, 'stroke-linecap': 'round', fill: 'none' });
    return s;
  };
  DEN.rolesLegend = function (parent) {
    const box = h('div', { class: 'legend' }, h('span', null, DEN.swatch('core'), 'core (filled)'), h('span', null, DEN.swatch('border'), 'border (ring)'), h('span', null, DEN.swatch('noise'), 'noise (grey cross)'));
    if (parent) parent.append(box); return box;
  };
  DEN.probScatter = function (p, X, labels, probs, o) {
    o = o || {}; const c = p.ctx, col = p.col, r0 = o.rMin || 2.5, r1 = o.rMax || 7;
    c.save(); clipRect(p);
    for (let pass = 0; pass < 2; pass++) for (let i = 0; i < X.length; i++) {
      const k = labels[i]; if ((pass === 0) !== (k < 0)) continue; const x = p.X(X[i][0]), y = p.Y(X[i][1]);
      if (k < 0) { UI.markerPath(c, 'cross', x, y, 3); c.strokeStyle = col.muted; c.lineWidth = 1.8; c.lineCap = 'round'; c.stroke(); continue; }
      const st = UI.cls(k); UI.markerPath(c, st.shape, x, y, r0 + (r1 - r0) * Math.max(0, Math.min(1, probs[i]))); c.globalAlpha = 0.9; c.fillStyle = st.color; c.fill(); c.globalAlpha = 1; c.lineWidth = 1; c.strokeStyle = col.surface; c.stroke();
    }
    c.restore(); if (o.ring != null && X[o.ring]) p.ring(X[o.ring][0], X[o.ring][1], r1 + 5, { color: col.ink, w: 2 });
  };
  DEN.epsCircle = function (p, pt, eps, o) {
    o = o || {}; const c = p.ctx, color = o.color || p.col.ink; c.save(); clipRect(p); c.beginPath(); c.ellipse(p.X(pt[0]), p.Y(pt[1]), px(p, eps), py(p, eps), 0, 0, 2 * Math.PI);
    if (o.fill !== 0) { c.globalAlpha = o.fill == null ? 0.08 : o.fill; c.fillStyle = color; c.fill(); c.globalAlpha = 1; } c.lineWidth = o.w || 2; c.strokeStyle = color; if (o.dash !== null) c.setLineDash(o.dash || [6, 4]); c.stroke(); c.restore();
  };
  DEN.links = function (p, X, from, to, o) {
    o = o || {}; const c = p.ctx; c.save(); clipRect(p); c.beginPath(); for (const j of to) { if (j === from) continue; c.moveTo(p.X(X[from][0]), p.Y(X[from][1])); c.lineTo(p.X(X[j][0]), p.Y(X[j][1])); }
    c.globalAlpha = o.alpha == null ? 0.8 : o.alpha; c.strokeStyle = o.color || p.col.ink2; c.lineWidth = o.w || 1.4; if (o.dash) c.setLineDash(o.dash); c.stroke(); c.restore();
  };
  DEN.coreCircles = function (p, X, radii, o) {
    o = o || {}; const c = p.ctx, rows = o.only || X.map((_, i) => i); c.save(); clipRect(p); c.strokeStyle = o.color || p.col.ink2; c.globalAlpha = o.alpha == null ? 0.35 : o.alpha; c.lineWidth = 1; c.beginPath();
    for (const i of rows) { const x = p.X(X[i][0]), y = p.Y(X[i][1]), rx = px(p, radii[i]), ry = py(p, radii[i]); c.moveTo(x + rx, y); c.ellipse(x, y, rx, ry, 0, 0, 2 * Math.PI); }
    c.stroke(); c.restore();
  };
  DEN.mst = function (p, X, edges, o) {
    o = o || {}; const c = p.ctx, k = o.upTo == null ? edges.length : o.upTo; c.save(); clipRect(p); c.beginPath();
    for (let i = 0; i < k && i < edges.length; i++) { c.moveTo(p.X(X[edges[i].a][0]), p.Y(X[edges[i].a][1])); c.lineTo(p.X(X[edges[i].b][0]), p.Y(X[edges[i].b][1])); }
    c.globalAlpha = o.alpha == null ? 0.85 : o.alpha; c.strokeStyle = o.color || p.col.ink2; c.lineWidth = o.w || 1.6; c.lineCap = 'round'; c.stroke();
    if (o.highlight != null && edges[o.highlight]) { const e = edges[o.highlight]; c.globalAlpha = 1; c.beginPath(); c.moveTo(p.X(X[e.a][0]), p.Y(X[e.a][1])); c.lineTo(p.X(X[e.b][0]), p.Y(X[e.b][1])); c.strokeStyle = p.col.ink; c.lineWidth = 3.4; c.stroke(); }
    c.restore();
  };
  DEN.nearest = function (p, X, pxx, pyy, maxPx) {
    const lim = (maxPx == null ? 14 : maxPx) ** 2; let best = -1, bd = Infinity;
    for (let i = 0; i < X.length; i++) { const dx = p.X(X[i][0]) - pxx, dy = p.Y(X[i][1]) - pyy, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
    return bd <= lim ? best : -1;
  };

  /* ---------- k-distance ---------- */
  DEN.kdistance = function (p, sorted, o) {
    o = o || {}; const n = sorted.length, c = p.ctx, col = p.col, unit = o.unit == null ? '' : o.unit, ymax = o.ymax || pct99(sorted) * 1.15 || 1, fmt = (v) => (unit === 'km' ? +v.toPrecision(3) + '' : +v.toPrecision(3) + '');
    p.xlim = [0, n]; p.ylim = [0, ymax]; p._layout();
    p.axes({ xlabel: o.xlabel || 'points sorted by k-distance (rank)', ylabel: (o.ylabel || 'distance to the k-th neighbour') + (unit ? ' (' + unit + ')' : ''), grid: true, xfmt: (v) => CLU.n(v), yfmt: fmt });
    const step = Math.max(1, Math.floor(n / 900)), pts = []; for (let i = 0; i < n; i += step) pts.push([i, Math.min(sorted[i], ymax * 1.5)]); pts.push([n - 1, Math.min(sorted[n - 1], ymax * 1.5)]);
    const epsOn = o.eps != null && isFinite(o.eps);
    p.clip(() => {
      if (epsOn && o.shade !== false) { const below = pts.filter((q) => sorted[Math.min(n - 1, Math.round(q[0]))] <= o.eps); if (below.length > 1) { const last = below[below.length - 1][0]; c.globalAlpha = 0.14; c.fillStyle = col.c[0]; c.beginPath(); c.moveTo(p.X(0), p.Y(0)); below.forEach((q) => c.lineTo(p.X(q[0]), p.Y(q[1]))); c.lineTo(p.X(last), p.Y(0)); c.closePath(); c.fill(); c.globalAlpha = 1; } }
      p.line(pts, { color: col.c[0], w: 2.6 });
    });
    let epsY = null;
    if (o.ref) { p.seg(0, o.ref.value, n, o.ref.value, { color: col.c[3], w: 1.8, dash: [3, 4] }); p.text(n, o.ref.value, o.ref.label || '', { align: 'right', dy: -9, size: 12, weight: 600, halo: true, color: col.ink2 }); }
    if (o.knee) { p.dot(o.knee.index, o.knee.value, { r: 6, fill: col.surface, stroke: col.ink, lw: 2.2 }); p.text(o.knee.index, o.knee.value, 'knee ' + fmt(o.knee.value) + (unit ? ' ' + unit : ''), { align: 'right', dx: -10, dy: 14, size: 12, weight: 600, halo: true, color: col.ink }); }
    if (epsOn) {
      epsY = p.Y(o.eps); p.seg(0, o.eps, n, o.eps, { color: col.c[1], w: 2.4 });
      c.save(); c.fillStyle = col.c[1]; c.beginPath(); c.moveTo(p.m.l, epsY); c.lineTo(p.m.l + 11, epsY - 6); c.lineTo(p.m.l + 11, epsY + 6); c.closePath(); c.fill(); c.restore(); // a handle on the left
      p.text(n, o.eps, 'eps = ' + fmt(o.eps) + (unit ? ' ' + unit : ''), { align: 'right', dy: -10, size: 12.5, weight: 700, halo: true, color: col.c[1] });
    }
    return { epsY };
  };
  DEN.dragEps = function (plot, o) {
    const cv = plot.canvas, grab = o.grab || 12; let drag = false;
    const clamp = (v) => Math.min(o.max, Math.max(o.min, v));
    const apply = (ev) => { const r = cv.getBoundingClientRect(), y = (ev.clientY - r.top) * (plot.H / r.height); o.set(clamp(plot.iY(y))); };
    const near = (ev) => { const r = cv.getBoundingClientRect(), y = (ev.clientY - r.top) * (plot.H / r.height), x = (ev.clientX - r.left) * (plot.W / r.width); return x >= plot.m.l - 4 && Math.abs(y - plot.Y(o.get())) <= grab; };
    const down = (ev) => { if (!near(ev)) return; drag = true; try { cv.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic events have no active pointer */ } apply(ev); ev.preventDefault(); };
    const move = (ev) => { if (drag) apply(ev); else cv.style.cursor = near(ev) ? 'ns-resize' : 'default'; };
    const up = () => { drag = false; };
    const key = (ev) => {
      const s = o.step || (o.max - o.min) / 200, d = ev.key === 'ArrowUp' || ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowDown' || ev.key === 'ArrowLeft' ? -1 : 0; if (!d) return;
      o.set(clamp(o.get() + d * s * (ev.shiftKey ? 10 : 1))); ev.preventDefault();
    };
    cv.addEventListener('pointerdown', down); cv.addEventListener('pointermove', move); cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up); cv.addEventListener('keydown', key);
    if (!cv.hasAttribute('tabindex')) cv.setAttribute('tabindex', '0'); cv.style.touchAction = 'none';
    return { stop() { cv.removeEventListener('pointerdown', down); cv.removeEventListener('pointermove', move); cv.removeEventListener('pointerup', up); cv.removeEventListener('pointercancel', up); cv.removeEventListener('keydown', key); } };
  };

  /* ---------- silhouette plot ---------- */
  DEN.silhouetteBars = function (p, s, labels, o) {
    o = o || {}; const n = s.length, c = p.ctx, col = p.col, xl = o.xlim || [-1, 1], groups = new Map();
    for (let i = 0; i < n; i++) { const k = labels[i] < 0 ? -1 : labels[i]; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(s[i]); }
    const keys = Array.from(groups.keys()).sort((a, b) => (a < 0) - (b < 0) || a - b), gap = Math.max(1, Math.round(n * (o.gap == null ? 0.03 : o.gap))), total = n + gap * (keys.length - 1);
    p.xlim = xl.slice(); p.ylim = [total, 0]; p._layout();
    p.axes({ xlabel: 'silhouette coefficient', grid: true, yticks: [], xfmt: (v) => CLU.f(v, 1) });
    let y0 = 0; const mean = o.mean != null ? o.mean : s.reduce((a, b) => a + b, 0) / Math.max(1, n);
    c.save(); clipRect(p);
    keys.forEach((k) => {
      const v = groups.get(k).slice().sort((a, b) => b - a), st = CLU.cls(k), zero = p.X(0); c.fillStyle = k < 0 ? col.muted : st.color; c.globalAlpha = k < 0 ? 0.65 : 0.9; c.beginPath();
      const hh = Math.max(0.6, p.ph / total);
      v.forEach((val, i) => { const y = p.Y(y0 + i), x = p.X(Math.max(xl[0], Math.min(xl[1], val))); c.rect(Math.min(zero, x), y, Math.abs(x - zero), hh); });
      c.fill(); c.globalAlpha = 1;
      const mid = y0 + v.length / 2; p.text(xl[0], mid, (o.names && o.names[k]) || (k < 0 ? 'noise' : String(k + 1)), { dx: 6, size: 12, weight: 700, halo: true, color: col.ink }); y0 += v.length + gap;
    });
    c.restore();
    p.seg(0, 0, 0, total, { color: col.axis, w: 1 }); if (isFinite(mean)) { p.seg(mean, 0, mean, total, { color: col.ink, w: 1.8, dash: [6, 4] }); p.text(mean, 0, 'mean ' + CLU.f(mean, 3), { dx: 5, dy: 11, size: 12, weight: 700, halo: true, color: col.ink }); }
  };

  /* ---------- maps ---------- */
  let centreCache = null;
  DEN.californiaCentre = function () {
    if (!centreCache) { const c = ML.california(); let a = 0, b = 0; for (let i = 0; i < c.n; i++) { a += c.lon[i]; b += c.lat[i]; } centreCache = [a / c.n, b / c.n]; }
    return centreCache;
  };
  DEN.map = function (p, xy, labels, o) {
    o = o || {}; const c = p.ctx, col = p.col, r = o.r || 1.7, nr = o.noiseR || 1.1, w = o.weights, faded = o.faded ? new Set(o.faded) : null;
    if (!labels) labels = new Array(xy.length).fill(0);
    c.save(); clipRect(p);
    const byK = new Map(); // one path per cluster (and per size class when weighted), so 20,640 markers are a handful of fills
    for (let i = 0; i < xy.length; i++) {
      const k = labels[i] < 0 ? -1 : labels[i], bucket = w ? Math.min(5, Math.floor(Math.sqrt(w[i] / (o.wScale || 400)))) : 0, key = k + ':' + bucket + (faded && faded.has(i) ? 'f' : ''); let g = byK.get(key);
      if (!g) { g = { k, bucket, f: !!(faded && faded.has(i)), pts: [] }; byK.set(key, g); } g.pts.push(i);
    }
    const order = Array.from(byK.values()).sort((a, b) => (b.k < 0) - (a.k < 0) || a.k - b.k);
    for (const g of order) {
      const st = CLU.cls(g.k), rad = (g.k < 0 ? nr : r) * (1 + 0.35 * g.bucket); c.globalAlpha = g.f ? 0.15 : (g.k < 0 ? 0.75 : o.alpha == null ? 0.8 : o.alpha); c.beginPath();
      for (const i of g.pts) {
        const x = p.X(xy[i][0]), y = p.Y(xy[i][1]);
        if (g.k < 0) { c.moveTo(x - rad, y - rad); c.lineTo(x + rad, y + rad); c.moveTo(x + rad, y - rad); c.lineTo(x - rad, y + rad); } else { c.moveTo(x + rad, y); c.arc(x, y, rad, 0, 2 * Math.PI); }
      }
      if (g.k < 0) { c.strokeStyle = col.muted; c.lineWidth = 1; c.stroke(); } else { c.fillStyle = st.color; c.fill(); }
    }
    c.restore(); if (o.centers) CLU.centres(p, o.centers, { r: 8, labels: false });
  };
  DEN.mapAxes = function (p, o) {
    o = o || {}; const c = p.ctx, col = p.col, ctr = o.centre || DEN.californiaCentre(), kx = 111.32 * Math.cos((o.lat0 == null ? 37 : o.lat0) * Math.PI / 180), ky = 110.57;
    const lon = (x) => ctr[0] + x / kx, lat = (y) => ctr[1] + y / ky, tx = (d) => (d - ctr[0]) * kx, ty = (d) => (d - ctr[1]) * ky;
    const xs = ML.niceTicks(lon(p.vx[0]), lon(p.vx[1]), Math.max(3, Math.round(p.pw / 140))), ys = ML.niceTicks(lat(p.vy[0]), lat(p.vy[1]), Math.max(3, Math.round(p.ph / 110)));
    c.save(); clipRect(p); c.strokeStyle = col.grid; c.lineWidth = 1; c.beginPath();
    if (o.grid !== false) { xs.forEach((d) => { const x = Math.round(p.X(tx(d))) + 0.5; c.moveTo(x, p.m.t); c.lineTo(x, p.m.t + p.ph); }); ys.forEach((d) => { const y = Math.round(p.Y(ty(d))) + 0.5; c.moveTo(p.m.l, y); c.lineTo(p.m.l + p.pw, y); }); c.stroke(); }
    c.restore();
    if (o.labels !== false) {
      c.save(); c.fillStyle = col.muted; c.font = '11.5px ' + getComputedStyle(document.body).fontFamily; c.textAlign = 'center'; c.textBaseline = 'top';
      xs.forEach((d) => { const x = p.X(tx(d)); if (x > p.m.l + 8 && x < p.m.l + p.pw - 8) c.fillText(Math.abs(d) + '°' + (d < 0 ? 'W' : 'E'), x, p.m.t + p.ph + 6); });
      c.textAlign = 'right'; c.textBaseline = 'middle'; ys.forEach((d) => { const y = p.Y(ty(d)); if (y > p.m.t + 8 && y < p.m.t + p.ph - 8) c.fillText(Math.abs(d) + '°' + (d < 0 ? 'S' : 'N'), p.m.l - 6, y); });
      c.restore();
    }
    c.save(); c.strokeStyle = col.axis; c.lineWidth = 1; c.strokeRect(p.m.l + 0.5, p.m.t + 0.5, p.pw, p.ph); c.restore();
  };
  DEN.scaleBar = function (p, km, o) {
    o = o || {}; km = km || 100; const c = p.ctx, col = p.col, len = px(p, km), x0 = p.m.l + 14, y0 = p.m.t + p.ph - 16;
    c.save(); c.strokeStyle = col.ink; c.lineWidth = 3; c.lineCap = 'butt'; c.beginPath(); c.moveTo(x0, y0); c.lineTo(x0 + len, y0); c.stroke();
    c.lineWidth = 1.5; c.beginPath(); c.moveTo(x0, y0 - 5); c.lineTo(x0, y0 + 5); c.moveTo(x0 + len, y0 - 5); c.lineTo(x0 + len, y0 + 5); c.stroke(); c.restore();
    p.text(x0 + len / 2, y0 - 10, 'about ' + km + ' km', { px: true, align: 'center', size: 12, weight: 700, halo: true, color: col.ink });
  };

  /* ---------- condensed tree ---------- */
  DEN.condensedLayout = function (res) {
    const n = res.n, cl = res.clusters, nodes = cl.map((c) => ({ id: c.id, parent: c.parent, children: c.children.slice(), lambdaBirth: c.lambdaBirth, lambdaDeath: c.lambdaDeath, size: c.size, stability: c.stability, selected: c.selected, label: c.label, x: 0, widths: [] }));
    // size profile of every cluster: it starts with `size` points at its birth and loses one point for every point row
    const prof = new Map(); nodes.forEach((nd) => prof.set(nd.id, []));
    let finiteMax = 0; for (const r of res.condensed) { if (r.lambda !== Infinity && r.lambda > finiteMax) finiteMax = r.lambda; if (r.child < n) prof.get(r.parent).push(r.lambda); }
    const cap = finiteMax || 1;
    nodes.forEach((nd) => {
      const ls = prof.get(nd.id).map((v) => (v === Infinity ? cap : v)).sort((a, b) => a - b); let w = nd.size; nd.widths.push({ lambda: Math.min(nd.lambdaBirth, cap), w });
      for (const l of ls) { w -= 1; nd.widths.push({ lambda: l, w }); } // nd.widths[k].w = points still inside after the k-th point left
      if (nd.lambdaDeath === Infinity) nd.lambdaDeath = cap; if (nd.lambdaBirth === Infinity) nd.lambdaBirth = cap;
    });
    // x positions: the root is centred, children sit left and right of the parent's centre line, side by side
    nodes[0].x = n / 2;
    for (const nd of nodes) {
      if (!nd.children.length) continue; const kids = nd.children.map((id) => nodes[id - n]), tot = kids.reduce((a, k) => a + k.size, 0); let x = nd.x - tot / 2;
      for (const k of kids) { k.x = x + k.size / 2; x += k.size; }
    }
    return { nodes, maxLambda: cap, width: n };
  };
  DEN.condensedTree = function (p, res, o) {
    o = o || {}; const L = DEN.condensedLayout(res), c = p.ctx, col = p.col, n = res.n, byDist = o.axis === 'distance', top = L.maxLambda * 1.04;
    let lamMin = Infinity; for (const r of res.condensed) if (r.lambda > 0 && r.lambda < lamMin) lamMin = r.lambda; if (!isFinite(lamMin)) lamMin = L.maxLambda / 10;
    const dMax = 1.05 / lamMin, dMin = 1 / top, val = (lam) => (byDist ? Math.min(dMax, lam > 0 ? 1 / lam : dMax) : lam), vy = (lam) => p.Y(val(lam));
    p.xlim = [-n * 0.02, n * 1.02]; p.ylim = byDist ? [dMin, dMax] : [top, 0]; p._layout(); // lambda: root at the top, density grows downwards; distance: large distances at the top
    p.axes({ xlabel: 'number of points', ylabel: byDist ? 'distance (1 / lambda)' : 'lambda = 1 / distance', grid: true, xfmt: (v) => CLU.n(v), yticks: byDist ? ML.niceTicks(dMin, dMax, 5) : ML.niceTicks(0, L.maxLambda, 5), yfmt: (v) => CLU.sig(v) });
    c.save(); clipRect(p); c.lineJoin = 'miter';
    const scale = p.pw / (n * 1.04), wpx = (w) => w * scale; // pixels per point of width
    for (const nd of L.nodes) {
      const st = nd.selected ? CLU.cls(nd.label) : null, fill = st ? st.color : col.axis, ws = nd.widths, x0 = p.X(nd.x), pts = [];
      // staircase outline: the bar is as wide as the number of points still inside
      let wCur = ws[0].w; pts.push([x0 - wpx(wCur) / 2, vy(nd.lambdaBirth)]);
      for (let k = 1; k < ws.length; k++) { const yy = vy(ws[k].lambda); pts.push([x0 - wpx(wCur) / 2, yy]); wCur = ws[k].w; pts.push([x0 - wpx(wCur) / 2, yy]); }
      const yEnd = vy(nd.lambdaDeath); pts.push([x0 - wpx(wCur) / 2, yEnd]); pts.push([x0 + wpx(wCur) / 2, yEnd]);
      for (let k = ws.length - 1; k >= 1; k--) { const yy = vy(ws[k].lambda); pts.push([x0 + wpx(ws[k].w) / 2, yy]); pts.push([x0 + wpx(ws[k - 1].w) / 2, yy]); }
      pts.push([x0 + wpx(ws[0].w) / 2, vy(nd.lambdaBirth)]);
      c.beginPath(); pts.forEach((q, i) => c[i ? 'lineTo' : 'moveTo'](q[0], q[1])); c.closePath();
      c.globalAlpha = nd.selected ? 0.85 : 0.35; c.fillStyle = fill; c.fill(); c.globalAlpha = 1; c.lineWidth = nd.selected ? 2.2 : 1; c.strokeStyle = nd.selected ? col.ink : col.axis;
      if (o.highlight === nd.id) { c.lineWidth = 3; c.strokeStyle = col.ink; } c.stroke();
      if (nd.children.length) { const yb = yEnd, xs = nd.children.map((id) => p.X(L.nodes[id - n].x)); c.beginPath(); c.moveTo(Math.min(x0, ...xs), yb); c.lineTo(Math.max(x0, ...xs), yb); c.strokeStyle = col.axis; c.lineWidth = 1.4; c.stroke(); }
      if (o.stability !== false && wpx(nd.size) >= (o.minLabelWidth == null ? 56 : o.minLabelWidth) && Math.abs(yEnd - vy(nd.lambdaBirth)) >= 18) { c.save(); c.font = '600 11.5px ' + getComputedStyle(document.body).fontFamily; c.fillStyle = col.ink; c.textAlign = 'center'; c.textBaseline = 'top'; c.fillText('stab ' + CLU.sig(nd.stability), x0, vy(nd.lambdaBirth) + 4); c.restore(); }
    }
    c.restore();
    return L;
  };
})();
