/* Gaussian mixtures: soft assignments. Drag the components of a 2-D mixture, see every point's responsibilities as a blended colour,
 * read one point's Bayes arithmetic, and shrink every covariance to watch the mixture turn into K-means. */
(function () {
  'use strict';

  /* ================= model code (pure; Node loads it too, see the bottom of this block) ================= */
  const PRESETS = {
    two: { name: 'Two touching blobs', n: 200, K: 2 },
    three: { name: 'Three blobs, one overlapping', n: 240, K: 3 },
    tilted: { name: 'Tilted clusters', n: 240, K: 3 },
  };
  /** the groups that generate each toy set: centre, sd across, stretch (sd along / sd across), tilt in radians, share of the points */
  const TRUE = {
    two: [{ m: [-1.15, 0], spread: 0.85, stretch: 1, ang: 0, w: 0.5 }, { m: [1.15, 0], spread: 0.85, stretch: 1, ang: 0, w: 0.5 }],
    three: [{ m: [-1.7, -0.4], spread: 0.62, stretch: 1, ang: 0, w: 0.375 }, { m: [-0.25, 0.5], spread: 0.62, stretch: 1, ang: 0, w: 0.375 }, { m: [2.4, -0.3], spread: 0.6, stretch: 1, ang: 0, w: 0.25 }],
  };
  /** where the components start: the true centres and spreads for the round sets, round guesses on the true centres for the tilted set */
  function startComps(key) {
    if (key === 'tilted') return [[-1.7, -1.3], [0.85, 1.6], [1.9, -1.55]].map((m) => ({ m: m.slice(), spread: 0.6, stretch: 1, ang: 0, w: 1 / 3 }));
    return TRUE[key].map((c) => ({ m: c.m.slice(), spread: c.spread, stretch: c.stretch, ang: c.ang, w: c.w }));
  }
  const tiltedPoint = (r, c) => { const u = c.spread * c.stretch * r.normal(), v = c.spread * r.normal(), co = Math.cos(c.ang), si = Math.sin(c.ang); return [c.m[0] + u * co - v * si, c.m[1] + u * si + v * co]; };
  function makeData(key, seed) {
    const P = PRESETS[key]; let X, y;
    if (key === 'tilted') { const d = ML.toyCorrelated(P.n, seed, { k: 3 }); X = d.X; y = d.y; }
    else {
      const r = ML.rng(seed), rows = [];
      TRUE[key].forEach((c, k) => { const m = Math.round(P.n * c.w); for (let i = 0; i < m; i++) rows.push({ p: tiltedPoint(r, c), y: k }); });
      r.shuffle(rows); X = rows.map((e) => e.p); y = rows.map((e) => e.y);
    }
    const lim = limitsOf(X), km = ML.kmeans(X, P.K, { nInit: 10, seed: 1 });
    return { key, seed, X, y, K: P.K, lim, km: { labels: km.labels, centers: km.centers, inertia: km.inertia } };
  }
  function limitsOf(X) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    X.forEach((p) => { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); });
    const px = (x1 - x0) * 0.1, py = (y1 - y0) * 0.1; return { xlim: [x0 - px, x1 + px], ylim: [y0 - py, y1 + py] };
  }
  /** spread = sd across the long axis, stretch = sd along / sd across, ang = direction of the long axis (radians) -> 2 x 2 covariance, times s */
  function covOf(c, s) {
    const a = c.spread * c.stretch, b = c.spread, co = Math.cos(c.ang), si = Math.sin(c.ang), k = s == null ? 1 : s;
    return [[k * (a * a * co * co + b * b * si * si), k * (a * a - b * b) * si * co], [k * (a * a - b * b) * si * co, k * (a * a * si * si + b * b * co * co)]];
  }
  /** a model from the page's components, every covariance multiplied by s (regCovar 0: the numbers are exactly the ones on the page) */
  function modelOf(comps, s) {
    return ML.gmmModel({ weights: comps.map((c) => c.w), means: comps.map((c) => c.m), covs: comps.map((c) => covOf(c, s)), cov: 'full', regCovar: 0 });
  }
  const top = (r) => { let b = 0; for (let k = 1; k < r.length; k++) if (r[k] > r[b]) b = k; return b; };
  function summary(e) {
    const n = e.resp.length, K = e.resp[0].length, labels = new Array(n), nk = new Array(K).fill(0); let unsure = 0, sumTop = 0;
    for (let i = 0; i < n; i++) { const r = e.resp[i], b = top(r); labels[i] = b; if (r[b] < 0.8) unsure++; sumTop += r[b]; for (let k = 0; k < K; k++) nk[k] += r[k]; }
    return { labels, nk, unsure: unsure / n, meanTop: sumTop / n, logLik: e.logLik };
  }
  function permutations(K) { if (K <= 1) return [[0]]; const out = []; (function rec(a, rest) { if (!rest.length) { out.push(a); return; } rest.forEach((v, i) => rec(a.concat(v), rest.filter((_, j) => j !== i))); })([], Array.from({ length: K }, (_, i) => i)); return out; }
  /** share of points with the same label in two labelings, after renaming the clusters of the first one in the best way */
  function agreement(a, b, K) {
    let best = 0; permutations(K).forEach((p) => { let same = 0; for (let i = 0; i < a.length; i++) if (p[a[i]] === b[i]) same++; if (same > best) best = same; }); return best / a.length;
  }
  /** nearest-centre labels for the model's own centres: the assignment step of K-means */
  const nearest = (centres, X) => ML.kmeansPredict(centres, X).labels;
  /** components from a fitted model, renamed to follow the old ones (nearest centres) so colours stay put */
  function compsFromFit(model, old) {
    const K = model.K, perms = permutations(K); let bestP = perms[0], bestD = Infinity;
    perms.forEach((p) => { let d = 0; for (let k = 0; k < K; k++) { const a = old[k].m, b = model.means[p[k]]; d += (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2; } if (d < bestD) { bestD = d; bestP = p; } });
    return bestP.map((j) => {
      const ep = ML.ellipseParams(model.covs[j], 1), a = Math.sqrt(Math.max(ep.l1, 1e-12)), b = Math.sqrt(Math.max(ep.l2, 1e-12));
      return { m: model.means[j].slice(), spread: b, stretch: Math.max(1, a / b), ang: ep.angle, w: model.weights[j] };
    });
  }
  /** move the centres to the K-means centres of the data (matched to the old components so colours stay put); shapes and weights stay */
  function withKmeansCentres(comps, D) {
    const K = comps.length; let bestP = null, bestD = Infinity;
    permutations(K).forEach((p) => { let d = 0; for (let k = 0; k < K; k++) { const a = comps[k].m, b = D.km.centers[p[k]]; d += (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2; } if (d < bestD) { bestD = d; bestP = p; } });
    return comps.map((c, k) => Object.assign({}, c, { m: D.km.centers[bestP[k]].slice() }));
  }
  /** the K-means assumptions: every component round, with the same spread and the same weight */
  function roundEqual(comps) {
    const sp = comps.reduce((a, c) => a + c.spread * Math.sqrt(c.stretch), 0) / comps.length;
    return comps.map((c) => Object.assign({}, c, { spread: sp, stretch: 1, ang: 0, w: 1 / comps.length }));
  }
  /** the s grid of the second plot (log spaced from 0.01 to 1) and what the mixture does on it */
  const S_GRID = Array.from({ length: 41 }, (_, i) => Math.pow(10, -2 + i * 0.05));
  function shrinkCurve(comps, D) {
    return S_GRID.map((s) => { const m = modelOf(comps, s), e = ML.gmmEStep(m, D.X), sm = summary(e); return { s, unsure: sm.unsure, near: agreement(sm.labels, nearest(m.means, D.X), D.K), km: agreement(sm.labels, D.km.labels, D.K) }; });
  }
  const CORE = { PRESETS, TRUE, startComps, makeData, covOf, modelOf, summary, agreement, nearest, compsFromFit, shrinkCurve, S_GRID, permutations, top, withKmeansCentres, roundEqual };
  if (typeof document === 'undefined') { module.exports = CORE; return; }

  /* ================= the page ================= */
  const { stage, side } = UI.shell('clustering/gmm-soft');
  const h = UI.h, NAMES = ['Component 1', 'Component 2', 'Component 3'];
  let D = null, comps = [], sel = 0, shrink = 1, softMode = true, showRegions = true, pick = -1, seed = 1, fitJob = null, curve = null, E = null, SM = null, dragging = -1, preset = 'two';

  const box = UI.predict(side, { title: 'Predict first', q: 'Two round blobs touch in the middle. A Gaussian mixture gives every point a probability for each blob. <b>Which points will the model be least sure about?</b>',
    options: ['Points far out on the left or right', 'Points between the two centres, where the blobs overlap', 'Points sitting right on a centre', 'None: every point belongs to one blob'], answer: 1,
    reveal: 'Press a button to see the answer.',
    onReveal() { setPreset('two'); presetSel.set('two'); box.querySelector('.reveal').innerHTML = '<b>The points between the centres.</b> A point halfway between two centres is equally likely under both, so its responsibilities are close to 0.5 and 0.5. On this sample the model is unsure (largest responsibility below 0.8) about <b>' + UI.pct(SM.unsure, 0) + '</b> of the points, and nearly all of them sit in the overlap. Click one to see the arithmetic.'; } });

  const rd = UI.panel(side, 'Readouts');
  const R = UI.read(rd, [
    { id: 'll', label: 'Total log-likelihood', title: 'Sum over the points of log of the mixture density' },
    { id: 'unsure', label: 'Unsure points (largest responsibility below 0.8)', title: 'A point is unsure when its largest responsibility is below 0.8' },
    { id: 'top', label: 'Average largest responsibility' },
    { id: 'nk', label: 'Effective counts N_k', title: 'The sum of the responsibilities of each component' },
    { id: 'w', label: 'Weights' },
    { id: 'near', label: 'Same label as nearest-centre rule', title: 'Share of points whose top component is also their nearest centre (the assignment step of K-means)' },
    { id: 'km', label: 'Same label as a K-means fit', title: 'Share of points that a K-means fit on these points gives the same group, after matching the group numbers' }]);

  const c2 = UI.panel(side, 'Components: drag the stars');
  const segHost = h('div'); c2.append(segHost); let seg = null;
  const spreadS = UI.slider(c2, { label: 'Spread (sd across the long axis)', min: 0.12, max: 2.5, step: 0.01, value: 0.8, fmt: (v) => v.toFixed(2), onInput(v) { comps[sel].spread = v; changed(); } });
  const stretchS = UI.slider(c2, { label: 'Stretch (long axis ÷ short axis)', min: 1, max: 6, step: 0.05, value: 1, fmt: (v) => v.toFixed(2), onInput(v) { comps[sel].stretch = v; changed(); } });
  const tiltS = UI.slider(c2, { label: 'Tilt of the long axis (degrees)', min: -90, max: 90, step: 1, value: 0, fmt: (v) => Math.round(v) + '°', onInput(v) { comps[sel].ang = v * Math.PI / 180; changed(); } });
  const weightS = UI.slider(c2, { label: 'Weight (share of the points)', min: 0.05, max: 0.9, step: 0.01, value: 0.5, fmt: (v) => v.toFixed(2), onInput(v) { setWeight(sel, v); changed(); } });
  UI.buttons(c2, [{ id: 'fit', label: 'Fit (EM)', primary: true, title: 'Best of 10 EM runs started from K-means', onClick() { fit(); } }, { id: 'reset', label: 'Reset components', onClick() { comps = startComps(preset); syncControls(); changed(); } }, { id: 'round', label: 'Make them round and equal', title: 'Same spread, no stretch, equal weights: the K-means assumptions', onClick() { comps = roundEqual(comps); syncControls(); changed(); } },
    { id: 'kmc', label: 'Move centres to the K-means centres', title: 'Put every star where a K-means fit on these points puts its centre', onClick() { comps = withKmeansCentres(comps, D); syncControls(); changed(); } }]);
  const pg = UI.progress(c2);
  UI.note(c2, 'Fit (EM) is the best of 10 EM runs started from K-means. Colours stay with the nearest old centre.');

  const c4 = UI.panel(side, 'Shrink the clusters');
  const shrinkS = UI.slider(c4, { label: 'Multiply every covariance by s', min: 0.01, max: 1, log: true, value: 1, fmt: (v) => 's = ' + (v >= 0.1 ? v.toFixed(2) : v.toFixed(3)), onInput(v) { shrink = v; refresh(); } });
  UI.note(c4, 'Smaller s means thinner components, so a point is far (in standard deviations) from every centre but one. Responsibilities go to 0 and 1. With <b>round, equal</b> components the winner is the nearest centre, which is K-means.', 'callout');

  const c1 = UI.panel(side, 'Data and display');
  const presetSel = UI.select(c1, { label: 'Data set', options: Object.keys(PRESETS).map((k) => ({ value: k, label: PRESETS[k].name })), value: preset, onChange(v) { setPreset(v); } });
  UI.buttons(c1, [{ label: 'New sample (same kind of data, new points)', onClick() { seed++; newData(); } }]);
  UI.seg(c1, { label: 'Show points as', options: [{ value: 'soft', label: 'Soft (blend)' }, { value: 'hard', label: 'Hard (top component)' }], value: 'soft', onChange(v) { softMode = v === 'soft'; P.plot.redraw(); } });
  UI.check(c1, { label: 'Shade the regions behind the points', value: true, onChange(v) { showRegions = v; P.plot.redraw(); } });

  /* ---- stage ---- */
  const P = UI.plotCard(stage, 'Points coloured by their responsibilities', { aspectFn: (w) => (w < 520 ? 1.0 : 1.5), margin: { l: 46, r: 12, t: 12, b: 38 }, equal: true, interactive: true, label: 'Scatter plot of points with Gaussian mixture components' },
    'Stars are the component centres: <b>drag one</b>, or click the plot and use the arrow keys (shift for bigger steps, keys 1 to 3 choose the component). Click a point to see its arithmetic below. A heavy outline means unsure.');
  const legendHost = h('div'); P.card.insertBefore(legendHost, P.cap);

  const pc = UI.panel(stage, 'One point: how its responsibilities are computed');
  pc.classList.add('gs-point');
  const pointBtns = UI.buttons(pc, [{ id: 'most', label: 'Most unsure point', onClick() { selectPoint(mostUnsure()); } }, { id: 'next', label: 'Next point', onClick() { selectPoint((pick + 1) % D.X.length); } }]);
  const pointBody = h('div'); pc.append(pointBody);

  const C = UI.plotCard(stage, 'How the mixture changes as s shrinks (your components)', { aspect: 2.3, aspectFn: (w) => (w < 520 ? 1.5 : 2.3), margin: { l: 52, r: 12, t: 12, b: 42 }, hover: true, label: 'Share of unsure points and agreement with the nearest-centre rule against s' },
    'Left is very thin components (s = 0.01), right is your components (s = 1). The vertical line marks the current s.');
  const curveLegend = h('div'); C.card.insertBefore(curveLegend, C.cap);
  const buildCurveLegend = () => { curveLegend.textContent = ''; UI.legend(curveLegend, [{ label: 'unsure points', color: UI.colors().c[1], shape: 'line' }, { label: 'same label as the nearest-centre rule', color: UI.colors().c[0], shape: 'dash' }]); };

  /* ---- style (scoped to this page) ---- */
  document.head.append(h('style', { text: '.gs-point .t td, .gs-point .t th { white-space: nowrap; } .gs-bar { display: inline-block; height: 9px; border-radius: 3px; vertical-align: middle; margin-right: 6px; min-width: 1px; } .gs-point p { margin: 8px 2px 0; font-size: 14px; }' }));

  /* ---- logic ---- */
  function setWeight(k, v) {
    const others = comps.reduce((a, c, i) => a + (i === k ? 0 : c.w), 0), rest = 1 - v;
    comps.forEach((c, i) => { if (i === k) c.w = v; else c.w = others > 0 ? c.w * rest / others : rest / (comps.length - 1); });
  }
  function buildSeg() {
    segHost.textContent = ''; seg = UI.seg(segHost, { label: 'Selected component', options: comps.map((_, k) => ({ value: k, label: String(k + 1) })), value: sel, onChange(v) { select(v); } });
    legendHost.textContent = ''; CLU.legend(legendHost, comps.length, NAMES);
  }
  function select(k) { sel = k; seg.set(k); syncControls(); P.plot.redraw(); }
  function syncControls() {
    const c = comps[sel]; spreadS.set(c.spread); stretchS.set(c.stretch); let t = c.ang * 180 / Math.PI; t = ((t + 90) % 180 + 180) % 180 - 90; tiltS.set(t); weightS.set(c.w);
  }
  function newData() { D = makeData(preset, seed); pick = -1; P.plot.setLims(D.lim.xlim, D.lim.ylim); comps = startComps(preset); sel = Math.min(sel, comps.length - 1); buildSeg(); syncControls(); changed(); selectPoint(mostUnsure()); }
  function setPreset(k) { preset = k; presetSel.set(k); sel = 0; newData(); }
  function changed() { curve = null; refresh(); }
  function refresh() {
    const m = modelOf(comps, shrink); E = ML.gmmEStep(m, D.X); SM = summary(E);
    const near = agreement(SM.labels, nearest(m.means, D.X), D.K), km = agreement(SM.labels, D.km.labels, D.K);
    R.set('ll', UI.f(E.logLik, 1) + ' (' + UI.f(E.meanLogLik, 3) + ' per point)'); R.set('unsure', UI.pct(SM.unsure, 1) + ' (' + Math.round(SM.unsure * D.X.length) + ' of ' + D.X.length + ')', SM.unsure === 0 ? 'good' : '');
    R.set('top', UI.f(SM.meanTop, 3)); R.set('nk', SM.nk.map((v) => UI.f(v, 1)).join(' / ')); R.set('w', m.weights.map((v) => UI.f(v, 2)).join(' / '));
    R.set('near', UI.pct(near, 1), near > 0.995 ? 'good' : ''); R.set('km', UI.pct(km, 1), km > 0.995 ? 'good' : '');
    if (pick >= 0) renderPoint();
    P.plot.setLabel('Points coloured by responsibility, ' + comps.length + ' components, s = ' + shrink.toFixed(2) + ', ' + UI.pct(SM.unsure, 0) + ' of points unsure, log-likelihood ' + UI.f(E.logLik, 1));
    P.plot.redraw(); C.plot.redraw();
  }
  function mostUnsure() { let b = 0, bv = 2; E.resp.forEach((r, i) => { const t = r[top(r)]; if (t < bv) { bv = t; b = i; } }); return b; }
  function selectPoint(i) { pick = i; renderPoint(); P.plot.redraw(); }
  function renderPoint() {
    const i = pick, r = E.resp[i], w = E.wdens[i], tot = w.reduce((a, b) => a + b, 0), m = modelOf(comps, shrink), x = D.X[i]; pointBody.textContent = '';
    const rows = comps.map((c, k) => {
      const st = UI.cls(k), sw = UI.legendSwatch(st.shape, st.color), wk = m.weights[k], dens = wk > 0 ? w[k] / wk : 0;
      return h('tr', null, h('td', null, h('span', { style: { display: 'inline-flex', alignItems: 'center', gap: '6px' } }, sw, 'Component ' + (k + 1))), h('td', { text: UI.f(wk, 2) }), h('td', { text: UI.sci(dens) }), h('td', { text: UI.sci(w[k]) }),
        h('td', null, h('span', { class: 'gs-bar', style: { width: Math.round(70 * r[k]) + 'px', background: st.color }, 'aria-hidden': 'true' }), UI.f(r[k], 3)));
    });
    const tb = h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'Responsibilities of the chosen point' }),
      h('thead', null, h('tr', null, ['Component', 'weight w', 'density N(x | component)', 'w × N', 'responsibility = (w × N) ÷ total'].map((t) => h('th', { scope: 'col', text: t })))), h('tbody', null, rows,
        h('tr', null, h('td', null, h('b', { text: 'Total' })), h('td', { text: UI.f(m.weights.reduce((a, b) => a + b, 0), 2) }), h('td', { text: '' }), h('td', null, h('b', { text: UI.sci(tot) })), h('td', null, h('b', { text: UI.f(r.reduce((a, b) => a + b, 0), 3) })))));
    const t = top(r), sentence = r[t] < 0.8 ? 'The model is <b>unsure</b>: its best guess, component ' + (t + 1) + ', has only ' + UI.pct(r[t], 1) + '.' : 'The model is fairly sure: component ' + (t + 1) + ' has ' + UI.pct(r[t], 1) + '.';
    pointBody.append(h('p', { html: 'Point <b>' + (i + 1) + '</b> of ' + D.X.length + ' at (' + UI.f(x[0], 2) + ', ' + UI.f(x[1], 2) + '). Each component says how likely it is to produce this point (its density), scaled by its weight. The responsibility is that share of the total: <b>Bayes\' rule</b>.' }), h('div', { class: 'tablewrap' }, tb), h('p', { html: sentence }));
  }
  function fit() {
    if (fitJob) fitJob.stop();
    const gen = ML.gmmGen(D.X, D.K, { cov: 'full', regCovar: 1e-6, nInit: 10, maxIter: 200, tol: 1e-5, seed: 7 + seed }); let frac = 0, result = null;
    fitJob = UI.animate((ms) => { const t0 = performance.now(); do { const q = gen.next(); if (q.done) { result = q.value; frac = 1; return false; } frac = q.value; } while (performance.now() - t0 < ms); return true; },
      (more) => { pg.set(more ? frac : 1); }, { budget: 12, done() { if (result) { comps = compsFromFit(result, comps); shrink = 1; shrinkS.set(1); syncControls(); changed(); } } });
    fitJob.start();
  }

  /* ---- the plot ---- */
  P.plot.draw = (p) => {
    const col = p.col; p.xlim = D.lim.xlim.slice(); p.ylim = D.lim.ylim.slice(); p._layout(); // set the limits without scheduling another repaint
    p.axes({ xlabel: 'feature 1', ylabel: 'feature 2', grid: true, xfmt: (v) => +v.toFixed(1) + '', yfmt: (v) => +v.toFixed(1) + '' });
    const model = modelOf(comps, shrink);
    if (showRegions) {
      const nx = 64, ny = Math.max(24, Math.round(64 * p.ph / p.pw)), xs = [], ys = [], pts = [];
      for (let i = 0; i < nx; i++) xs.push(p.vx[0] + (i + 0.5) / nx * (p.vx[1] - p.vx[0])); for (let j = 0; j < ny; j++) ys.push(p.vy[1] - (j + 0.5) / ny * (p.vy[1] - p.vy[0]));
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) pts.push([xs[i], ys[j]]);
      const cs = col.c.map(UI.rgb), g = ML.gmmEStep(model, pts).resp, vals = new Float32Array(nx * ny), tint = g.map((r) => { const t = top(r), a = [0, 0, 0]; r.forEach((v0, k) => { const v = softMode ? v0 : (k === t ? 1 : 0); for (let c = 0; c < 3; c++) a[c] += v * cs[k % 8][c]; }); return [Math.round(a[0]), Math.round(a[1]), Math.round(a[2])]; });
      for (let k = 0; k < vals.length; k++) vals[k] = k;
      p.heat({ nx, ny, vals, xs, ys }, (v) => { const t = tint[v]; return [t[0], t[1], t[2], 46]; });
    }
    if (softMode) CLU.softScatter(p, D.X, E.resp, { r: 4.6, ambiguous: 0.8 }); else CLU.scatter(p, D.X, SM.labels, { r: 4.4 });
    comps.forEach((c, k) => { const st = CLU.cls(k), cov = covOf(c, shrink); CLU.ellipse(p, c.m, cov, 1, { color: st.color, w: k === sel ? 3.2 : 2.2, fill: 0.1 }); CLU.ellipse(p, c.m, cov, 2, { color: st.color, w: k === sel ? 2 : 1.3, dash: [5, 4] }); });
    comps.forEach((c, k) => { const st = CLU.cls(k); if (k === sel) p.ring(c.m[0], c.m[1], 17, { color: col.ink, w: 2, dash: [3, 3] }); p.dot(c.m[0], c.m[1], { shape: 'star', r: 10, fill: st.color, stroke: col.ink, lw: 2 }); p.text(c.m[0], c.m[1], String(k + 1), { px: false, dx: 14, dy: -12, halo: true, weight: 700, size: 12.5, color: col.ink }); });
    if (pick >= 0 && D.X[pick]) p.ring(D.X[pick][0], D.X[pick][1], 9.5, { color: col.ink, w: 2.2 });
  };
  const near = (p, list, rad) => { let b = -1, bd = rad * rad; list.forEach((q, k) => { const dx = P.plot.X(q[0]) - p.px, dy = P.plot.Y(q[1]) - p.py, d = dx * dx + dy * dy; if (d < bd) { bd = d; b = k; } }); return b; };
  P.plot.on('down', (e) => {
    const k = near(e, comps.map((c) => c.m), 24);
    if (k >= 0) { select(k); dragging = k; P.plot.canvas.classList.add('grab'); return true; }
    const i = near(e, D.X, 12); if (i >= 0) selectPoint(i);
    return false;
  });
  P.plot.on('move', (e) => { if (dragging < 0) return; comps[dragging].m = [UI.clamp(e.x, D.lim.xlim[0], D.lim.xlim[1]), UI.clamp(e.y, D.lim.ylim[0], D.lim.ylim[1])]; changed(); });
  P.plot.on('up', () => { dragging = -1; P.plot.canvas.classList.remove('grab'); });
  P.plot.on('hover', (e) => { const k = near(e, comps.map((c) => c.m), 24); P.plot.canvas.style.cursor = k >= 0 ? 'grab' : 'crosshair'; const i = k < 0 ? near(e, D.X, 10) : -1; if (i >= 0) { const r = E.resp[i]; UI.tip.show('<b>point ' + (i + 1) + '</b><br>' + r.map((v, q) => 'component ' + (q + 1) + ': ' + UI.f(v, 2)).join('<br>'), e.cx, e.cy); } else UI.tip.hide(); });
  P.plot.canvas.addEventListener('keydown', (ev) => {
    const k = ev.key, step = (ev.shiftKey ? 0.5 : 0.1); let dx = 0, dy = 0;
    if (/^[1-9]$/.test(k) && +k <= comps.length) { ev.preventDefault(); select(+k - 1); return; }
    if (k === 'ArrowLeft') dx = -step; else if (k === 'ArrowRight') dx = step; else if (k === 'ArrowUp') dy = step; else if (k === 'ArrowDown') dy = -step; else return;
    ev.preventDefault(); const c = comps[sel]; c.m = [UI.clamp(c.m[0] + dx, D.lim.xlim[0], D.lim.xlim[1]), UI.clamp(c.m[1] + dy, D.lim.ylim[0], D.lim.ylim[1])]; changed();
  });

  C.plot.draw = (p) => {
    if (!curve) curve = shrinkCurve(comps, D);
    p.xlim = [-2, 0]; p.ylim = [0, 100]; p._layout(); const col = p.col, lg = Math.log10(shrink);
    p.axes({ xticks: [-2, -1.5, -1, -0.5, 0], xfmt: (v) => +Math.pow(10, v).toPrecision(2) + '', yticks: [0, 25, 50, 75, 100], yfmt: (v) => v + '%', xlabel: 's (multiplier on every covariance, log scale)', ylabel: 'share of points', grid: true });
    p.line(curve.map((c) => [Math.log10(c.s), 100 * c.near]), { color: col.c[0], w: 2.6, dash: [7, 5] });
    p.line(curve.map((c) => [Math.log10(c.s), 100 * c.unsure]), { color: col.c[1], w: 3 });
    curve.forEach((c, i) => { if (i % 4 === 0) p.dot(Math.log10(c.s), 100 * c.unsure, { fill: col.c[1], shape: 'triangle', r: 4, lw: 1 }); });
    p.seg(lg, 0, lg, 100, { color: col.ink, w: 1.4, alpha: 0.8 });
    const now = curve.reduce((b, c) => (Math.abs(Math.log10(c.s) - lg) < Math.abs(Math.log10(b.s) - lg) ? c : b), curve[0]);
    p.dot(lg, 100 * now.unsure, { fill: col.c[1], shape: 'triangle', r: 7, stroke: col.ink, lw: 2 }); p.dot(lg, 100 * now.near, { fill: col.c[0], r: 6, stroke: col.ink, lw: 2 });
    p.setLabel('Unsure share and agreement with the nearest-centre rule for s from 0.01 to 1; at the current s the unsure share is ' + Math.round(100 * now.unsure) + ' percent');
  };
  C.plot.on('hover', (e) => { if (!curve || e.x < -2 || e.x > 0) return UI.tip.hide(); const c = curve.reduce((b, q) => (Math.abs(Math.log10(q.s) - e.x) < Math.abs(Math.log10(b.s) - e.x) ? q : b), curve[0]); UI.tip.show('<b>s = ' + +c.s.toPrecision(2) + '</b><br>unsure: ' + UI.pct(c.unsure, 0) + '<br>same as nearest-centre rule: ' + UI.pct(c.near, 0) + '<br>same as a K-means fit: ' + UI.pct(c.km, 0), e.cx, e.cy); });
  window.addEventListener('themechange', () => { P.plot.redraw(); C.plot.redraw(); if (pick >= 0) renderPoint(); buildSeg(); buildCurveLegend(); });

  buildCurveLegend(); newData();
})();
