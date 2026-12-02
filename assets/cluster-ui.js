/* cluster-ui.js: shared drawing and table helpers for the Session 8 clustering pages (namespace CLU).
 * Needs ui.js and ml-cluster.js (which needs ml-core.js). Does not need eval-ui.js or decide-ui.js.
 * Page libs: ['cluster', 'clusterui'] (+ 'retail' for the real customers). All drawing functions are called inside plot.draw = (p) => {...}:
 * p is a UI.Plot. They use the theme colours through p.col, so light and dark mode work without extra code.
 *
 * COLOUR AND SHAPE
 *  CLU.cls(k)                   -> {color, shape} for cluster k (UI.cls: 8 colours, 5 marker shapes, so colour is never the only cue). k < 0 is
 *                                  "noise / outlier": a grey cross.
 *  CLU.color(k), CLU.shape(k)   -> the two parts
 *  CLU.cssVar(k)                -> 'var(--c3)' style string for DOM elements (follows the theme with no redraw)
 *  CLU.legend(parent, K, names?) -> adds a legend (UI.legend) with one swatch per cluster; names default to 'Cluster 1' ...
 *  CLU.limits(X, pad = 0.08)    -> {xlim, ylim} that fit the points of an n x 2 array with a margin (use with plot.setLims or the Plot options)
 * DRAWING (2-D, X is n x 2)
 *  CLU.scatter(p, X, labels?, o?)  points coloured and shaped by hard labels (one colour when labels is omitted). Batched, so 5,852 points are fast.
 *                                  o: r (4), alpha (0.85), shapes (true), faded (array of indices drawn pale), ring (index to circle)
 *  CLU.centres(p, centers, o?)     big star markers with a dark outline. o: r (10), labels (true: write 1, 2, ... next to them), names
 *  CLU.trails(p, history, o?)      dashed path of every centre through history = [centres at step 0, at step 1, ...] (e.g. state.history)
 *  CLU.ellipse(p, mean, cov, nStd, o?)  the nStd-sigma ellipse of a 2 x 2 covariance. o: color, w (2), fill (alpha of the fill, 0 = none), dash
 *  CLU.ellipses(p, model, o?)      for every component of a GMM: 1 and 2 sigma ellipses in its colour. o: nStd ([1, 2]), fill (0.12), w
 *  CLU.softScatter(p, X, resp, o?) points coloured by the MIX of the cluster colours weighted by responsibility, drawn with the marker shape of the
 *                                  most likely cluster; a point whose largest responsibility is below o.ambiguous (0.6) gets a dark outline.
 *                                  o: r (4.5), alpha (0.92), ambiguous
 *  CLU.blend(resp) -> 'rgb(r,g,b)'  the mixed colour of one responsibility row (theme-aware: call it inside draw)
 *  CLU.contours(p, model, o?)      density contour lines of a GMM (d = 2). o: levels (4 fractions of the peak, default [0.05, 0.2, 0.5]), nx (60), ny (45), color
 *  CLU.dendrogram(p, layout, o?)   a dendrogram from ML.dendrogramLayout(tree) onto a UI.Plot: sets the plot limits and draws the y axis, the merge
 *                                  lines, an optional cut line and leaf dots. o: labels (cluster of every leaf, from ML.hcutK/hcutHeight: a link takes
 *                                  the colour of its cluster when all leaves below it share a label, the rest are grey), cut (height of the dashed cut line), leaves (dots under
 *                                  the leaves: true when n <= 80), names (leaf captions, drawn when n <= 24), ylabel ('merge height'), axes (true)
 * DOM
 *  CLU.sizeBars(parent, o?) -> {el, set(sizes, names?)}  a small horizontal bar chart of cluster sizes (swatch, name, bar, count and share).
 *                                  o: title, ordered (false: keep cluster order; true: largest first)
 *  CLU.profileTable(parent, o?) -> {el, set(profile, names?, actions?)}  one row per cluster: customers, share of customers, the median of every
 *                                  feature, share of the revenue (and an action column when actions are given). profile = ML.clusterProfile(rows, labels, K).
 *                                  o: features ([{label, fmt, idx}] with idx = column of the raw rows, default recency, orders, spend), revenue (true), sortBy (index into features, largest first, or -1)
 * NUMBER FORMATS
 *  CLU.n(x)  1234.5 -> '1,235'          CLU.f(x, d = 2)  fixed decimals          CLU.pct(x, d = 1)  0.372 -> '37.2%'
 *  CLU.money(x)  28106 -> '£28,106'     CLU.sig(x)  3 significant digits, no exponent below 1e6: 9.5 -> '9.5', 28106.25 -> '28,106'
 *  CLU.signed(x, d)  -0.5 -> '−0.5' (a real minus sign), 0.5 -> '+0.5'
 */
(function () {
  'use strict';
  const CLU = (window.CLU = {}), h = UI.h;

  /* ---------- colour and shape ---------- */
  CLU.cls = (k) => (k < 0 ? { color: UI.colors().muted, shape: 'cross' } : UI.cls(k));
  CLU.color = (k) => CLU.cls(k).color;
  CLU.shape = (k) => CLU.cls(k).shape;
  CLU.cssVar = (k) => (k < 0 ? 'var(--muted)' : 'var(--c' + ((k % 8) + 1) + ')');
  CLU.legend = function (parent, K, names) {
    return UI.legend(parent, Array.from({ length: K }, (_, k) => { const c = UI.cls(k); return { label: names && names[k] ? names[k] : 'Cluster ' + (k + 1), color: c.color, shape: c.shape }; }));
  };
  CLU.limits = function (X, pad) {
    pad = pad == null ? 0.08 : pad; let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const r of X) { if (r[0] < x0) x0 = r[0]; if (r[0] > x1) x1 = r[0]; if (r[1] < y0) y0 = r[1]; if (r[1] > y1) y1 = r[1]; }
    const dx = (x1 - x0) * pad || 1, dy = (y1 - y0) * pad || 1; return { xlim: [x0 - dx, x1 + dx], ylim: [y0 - dy, y1 + dy] };
  };

  /* ---------- number formats ---------- */
  CLU.n = (x) => (x == null || !isFinite(x) ? '–' : Math.round(x).toLocaleString('en-US'));
  CLU.f = (x, d) => (x == null || !isFinite(x) ? '–' : (+x).toFixed(d == null ? 2 : d).replace('-', '−'));
  CLU.pct = (x, d) => (x == null || !isFinite(x) ? '–' : (100 * x).toFixed(d == null ? 1 : d) + '%');
  CLU.money = (x) => (x == null || !isFinite(x) ? '–' : '£' + Math.round(x).toLocaleString('en-US'));
  CLU.sig = function (x) {
    if (x == null || !isFinite(x)) return '–'; const a = Math.abs(x);
    if (a >= 100) return Math.round(x).toLocaleString('en-US'); if (a >= 10) return (+x.toFixed(1)).toLocaleString('en-US'); if (a === 0) return '0'; return (+x.toPrecision(3)).toString();
  };
  CLU.signed = (x, d) => (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(d == null ? 1 : d);

  /* ---------- scatter ---------- */
  /** add one marker to the current path without starting a new path (so thousands can be filled in one call) */
  function addMarker(c, shape, x, y, r) {
    switch (shape) {
      case 'triangle': c.moveTo(x, y - r * 1.15); c.lineTo(x + r * 1.05, y + r * 0.8); c.lineTo(x - r * 1.05, y + r * 0.8); c.closePath(); break;
      case 'square': c.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8); break;
      case 'diamond': c.moveTo(x, y - r * 1.2); c.lineTo(x + r * 1.2, y); c.lineTo(x, y + r * 1.2); c.lineTo(x - r * 1.2, y); c.closePath(); break;
      case 'cross': c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x + r, y - r); c.lineTo(x - r, y + r); break;
      default: c.moveTo(x + r, y); c.arc(x, y, r, 0, 2 * Math.PI);
    }
  }
  function clipPlot(p) { const c = p.ctx; c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip(); }
  CLU.scatter = function (p, X, labels, o) {
    o = o || {}; const c = p.ctx, r = o.r || 4, byK = new Map(), pale = o.faded ? new Set(o.faded) : null, shapes = o.shapes !== false;
    for (let i = 0; i < X.length; i++) { const k = labels ? labels[i] : 0, key = (pale && pale.has(i) ? 'p' : 'n') + k; let g = byK.get(key); if (!g) { g = { k, pale: !!(pale && pale.has(i)), idx: [] }; byK.set(key, g); } g.idx.push(i); }
    c.save(); clipPlot(p);
    for (const g of byK.values()) {
      const st = CLU.cls(g.k), shape = shapes ? st.shape : 'circle'; c.globalAlpha = g.pale ? 0.18 : (o.alpha == null ? 0.85 : o.alpha); c.beginPath();
      for (const i of g.idx) addMarker(c, shape, p.X(X[i][0]), p.Y(X[i][1]), r);
      if (shape === 'cross') { c.strokeStyle = st.color; c.lineWidth = 2; c.lineCap = 'round'; c.stroke(); } else { c.fillStyle = st.color; c.fill(); c.lineWidth = 1; c.strokeStyle = p.col.surface; c.stroke(); }
    }
    c.restore(); if (o.ring != null && X[o.ring]) p.ring(X[o.ring][0], X[o.ring][1], r + 5, { color: p.col.ink, w: 2 });
  };
  CLU.centres = function (p, centers, o) {
    o = o || {}; const r = o.r || 10;
    centers.forEach((m, k) => {
      if (!isFinite(m[0]) || !isFinite(m[1])) return; const st = CLU.cls(k);
      p.dot(m[0], m[1], { shape: 'star', r, fill: st.color, stroke: p.col.ink, lw: 2 });
      if (o.labels !== false) p.text(m[0], m[1], (o.names && o.names[k]) || String(k + 1), { px: false, dx: r + 4, dy: -r, halo: true, weight: 700, size: 12.5, color: p.col.ink });
    });
  };
  CLU.trails = function (p, history, o) {
    o = o || {}; if (!history || history.length < 2) return; const K = history[0].length;
    p.clip(() => { for (let k = 0; k < K; k++) { const st = CLU.cls(k), pts = history.map((hh) => hh[k]).filter((q) => q && isFinite(q[0])); p.line(pts, { color: st.color, w: o.w || 1.8, dash: [4, 4], alpha: 0.9 }); pts.slice(0, -1).forEach((q) => p.dot(q[0], q[1], { fill: st.color, r: 2.6, alpha: 0.8, lw: 0 })); } });
  };

  /* ---------- ellipses and densities ---------- */
  CLU.ellipse = function (p, mean, cov, nStd, o) {
    o = o || {}; const pts = ML.ellipsePoints(mean, cov, nStd == null ? 1 : nStd, 72), color = o.color || p.col.ink;
    p.clip(() => p.poly(pts, { stroke: color, w: o.w || 2, dash: o.dash, fill: o.fill ? color : null, alpha: o.fill || 1 }));
  };
  CLU.ellipses = function (p, model, o) {
    o = o || {}; const ns = o.nStd || [1, 2];
    model.means.forEach((m, k) => { const st = CLU.cls(k); ns.forEach((s, j) => CLU.ellipse(p, m, model.covs[k], s, { color: st.color, w: o.w || (j === 0 ? 2.2 : 1.4), fill: j === 0 ? (o.fill == null ? 0.12 : o.fill) : 0, dash: j === 0 ? null : [5, 4] })); });
  };
  CLU.blend = function (resp) {
    const col = UI.colors().c, acc = [0, 0, 0]; let tot = 0;
    for (let k = 0; k < resp.length; k++) { const w = resp[k]; if (w <= 0) continue; const rgb = UI.rgb(col[k % 8]); acc[0] += w * rgb[0]; acc[1] += w * rgb[1]; acc[2] += w * rgb[2]; tot += w; }
    if (!(tot > 0)) return col[0]; return 'rgb(' + Math.round(acc[0] / tot) + ',' + Math.round(acc[1] / tot) + ',' + Math.round(acc[2] / tot) + ')';
  };
  CLU.softScatter = function (p, X, resp, o) {
    o = o || {}; const c = p.ctx, r = o.r || 4.5, amb = o.ambiguous == null ? 0.6 : o.ambiguous;
    c.save(); clipPlot(p); c.globalAlpha = o.alpha == null ? 0.92 : o.alpha;
    for (let i = 0; i < X.length; i++) {
      const q = resp[i]; let top = 0; for (let k = 1; k < q.length; k++) if (q[k] > q[top]) top = k;
      c.beginPath(); addMarker(c, UI.SHAPES[top % 5], p.X(X[i][0]), p.Y(X[i][1]), r);
      c.fillStyle = CLU.blend(q); c.fill(); c.lineWidth = q[top] < amb ? 1.8 : 0.8; c.strokeStyle = q[top] < amb ? p.col.ink : p.col.surface; c.stroke();
    }
    c.restore();
  };
  CLU.contours = function (p, model, o) {
    o = o || {}; const nx = o.nx || 60, ny = o.ny || 45, xs = [], ys = [], pts = [];
    for (let i = 0; i < nx; i++) xs.push(p.vx[0] + (i + 0.5) / nx * (p.vx[1] - p.vx[0])); for (let j = 0; j < ny; j++) ys.push(p.vy[1] - (j + 0.5) / ny * (p.vy[1] - p.vy[0]));
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) pts.push([xs[i], ys[j]]);
    const lp = ML.gmmScoreSamples(model, pts), vals = new Float32Array(nx * ny); let peak = 0; for (let k = 0; k < lp.length; k++) { vals[k] = Math.exp(lp[k]); if (vals[k] > peak) peak = vals[k]; }
    const f = { nx, ny, vals, xs, ys }; (o.levels || [0.05, 0.2, 0.5]).forEach((lv, i) => p.contour(f, lv * peak, { color: o.color || p.col.ink, w: 1.3, alpha: 0.35 + 0.2 * i }));
  };

  /* ---------- dendrogram ---------- */
  CLU.dendrogram = function (p, L, o) {
    o = o || {}; const n = L.n, labels = o.labels || null, c = p.ctx, col = p.col, top = L.maxHeight * 1.06 || 1;
    p.xlim = [-0.5, n - 0.5]; p.ylim = [0, top]; p._layout(); // set the limits without scheduling another repaint
    if (o.axes !== false) p.axes({ xticks: [], ylabel: o.ylabel || 'merge height', xlabel: o.xlabel == null ? 'customers or points, in dendrogram order' : o.xlabel, grid: true, yfmt: (v) => +v.toPrecision(3) + '' });
    // a link takes the colour of its cluster when every leaf below it has the same label; otherwise it is grey
    const sub = new Array(2 * n - 1); for (let i = 0; i < n; i++) sub[i] = labels ? labels[i] : -2;
    const groups = new Map(), grey = col.axis; L.nodes.forEach((nd) => { sub[nd.id] = labels && sub[nd.a] === sub[nd.b] ? sub[nd.a] : -2; });
    L.nodes.forEach((nd) => { const key = sub[nd.id]; let g = groups.get(key); if (!g) { g = []; groups.set(key, g); } g.push(nd); });
    c.save(); clipPlot(p); c.lineJoin = 'round'; c.lineCap = 'round';
    for (const [key, nodes] of groups) {
      c.beginPath(); c.strokeStyle = key === -2 ? grey : CLU.color(key); c.lineWidth = key === -2 ? 1.4 : 2.2;
      for (const nd of nodes) { c.moveTo(p.X(nd.xa), p.Y(nd.ya)); c.lineTo(p.X(nd.xa), p.Y(nd.y)); c.lineTo(p.X(nd.xb), p.Y(nd.y)); c.lineTo(p.X(nd.xb), p.Y(nd.yb)); }
      c.stroke();
    }
    c.restore();
    const showLeaves = o.leaves == null ? n <= 80 : o.leaves;
    if (showLeaves) L.order.forEach((leaf, x) => p.dot(x, 0, { fill: labels ? CLU.color(labels[leaf]) : col.c[0], shape: labels ? CLU.shape(labels[leaf]) : 'circle', r: n <= 40 ? 4.5 : 3, lw: 1 }));
    if (o.names && n <= 24) L.order.forEach((leaf, x) => p.text(x, 0, String(o.names[leaf]), { dy: 16, align: 'center', size: 11.5, color: col.muted }));
    if (o.cut != null) { p.seg(-0.5, o.cut, n - 0.5, o.cut, { color: col.ink, w: 1.6, dash: [6, 5] }); p.text(n - 0.5, o.cut, 'cut at ' + +(+o.cut).toPrecision(3), { align: 'right', dy: -9, size: 12, weight: 600, halo: true, color: col.ink }); }
  };

  /* ---------- DOM: size bars ---------- */
  CLU.sizeBars = function (parent, o) {
    o = o || {}; const list = h('div', { class: 'clu-bars', role: 'list', 'aria-label': o.title || 'Cluster sizes', style: { display: 'grid', gap: '10px', margin: '8px 6px 4px' } });
    const box = h('section', { class: 'card panel' }, o.title ? h('h3', { text: o.title }) : null, list); parent.append(box);
    let last = null;
    function render() {
      if (!last) return; const sizes = last.sizes, names = last.names; list.textContent = '';
      const total = sizes.reduce((a, b) => a + b, 0) || 1, mx = Math.max.apply(null, sizes) || 1, order = sizes.map((_, i) => i);
      if (o.ordered) order.sort((a, b) => sizes[b] - sizes[a]);
      order.forEach((k) => {
        const nm = names && names[k] ? names[k] : 'Cluster ' + (k + 1), st = UI.cls(k), sw = UI.legendSwatch(st.shape, st.color); sw.style.width = '14px'; sw.style.height = '14px'; sw.style.flex = 'none';
        const bar = h('i', { style: { display: 'block', height: '100%', width: (100 * sizes[k] / mx) + '%', background: st.color, borderRadius: '4px', minWidth: sizes[k] ? '2px' : '0' } });
        list.append(h('div', { role: 'listitem', style: { display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) auto', alignItems: 'center', gap: '3px 10px', fontSize: '13.5px' } },
          h('span', { style: { display: 'inline-flex', alignItems: 'center', gap: '6px', color: 'var(--ink2)', minWidth: 0 } }, sw, h('span', { text: nm, style: { overflowWrap: 'anywhere' } })),
          h('span', { style: { textAlign: 'right', fontVariantNumeric: 'tabular-nums', color: 'var(--ink)' }, text: CLU.n(sizes[k]) + ' (' + CLU.pct(sizes[k] / total, 1) + ')' }),
          h('span', { style: { display: 'block', gridColumn: '1 / -1', height: '10px', background: 'var(--surface)', borderRadius: '4px', overflow: 'hidden' }, 'aria-hidden': 'true' }, bar)));
      });
    }
    window.addEventListener('themechange', render);
    return { el: box, set(sizes, names) { last = { sizes, names }; render(); } };
  };

  /* ---------- DOM: profile table ---------- */
  const RFM = [{ label: 'Recency (days)', fmt: CLU.sig, idx: 0 }, { label: 'Orders', fmt: CLU.sig, idx: 1 }, { label: 'Spend', fmt: CLU.money, idx: 2 }];
  CLU.profileTable = function (parent, o) {
    o = o || {}; const feats = o.features || RFM, rev = o.revenue !== false, thead = h('thead'), tb = h('tbody');
    const table = h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'Profile of every cluster: size and median of each feature' }), thead, tb), wrap = h('div', { class: 'tablewrap' }, table); parent.append(wrap);
    let last = null;
    function render() {
      if (!last) return; const profile = last.profile, names = last.names, actions = last.actions, fi = (f, j) => (f.idx == null ? j : f.idx);
      const head = ['Segment', 'Customers', 'Share'].concat(feats.map((f) => 'Median ' + f.label.charAt(0).toLowerCase() + f.label.slice(1))).concat(rev ? ['Share of revenue'] : []).concat(actions ? ['Suggested action'] : []);
      thead.textContent = ''; thead.append(h('tr', null, head.map((t) => h('th', { scope: 'col', text: t })))); tb.textContent = '';
      const order = profile.map((_, i) => i); if (o.sortBy != null && o.sortBy >= 0) order.sort((a, b) => (profile[b].median[fi(feats[o.sortBy], o.sortBy)] || 0) - (profile[a].median[fi(feats[o.sortBy], o.sortBy)] || 0));
      order.forEach((k) => {
        const pf = profile[k], st = UI.cls(k), sw = UI.legendSwatch(st.shape, st.color); sw.style.width = '14px'; sw.style.height = '14px'; sw.style.flex = 'none';
        const cells = [h('td', null, h('span', { style: { display: 'inline-flex', alignItems: 'center', gap: '6px', textAlign: 'left' } }, sw, h('b', { text: names && names[k] ? names[k] : 'Cluster ' + (k + 1) }))), h('td', { text: CLU.n(pf.n) }), h('td', { text: CLU.pct(pf.share, 1) })];
        feats.forEach((f, j) => cells.push(h('td', { text: pf.n ? f.fmt(pf.median[fi(f, j)]) : '–' })));
        if (rev) cells.push(h('td', { text: CLU.pct(pf.valueShare, 1) }));
        if (actions) cells.push(h('td', { text: actions[k] || '', style: { textAlign: 'left', minWidth: '12rem' } }));
        tb.append(h('tr', null, cells));
      });
    }
    window.addEventListener('themechange', render);
    return { el: table, set(profile, names, actions) { last = { profile, names, actions }; render(); } };
  };
})();
