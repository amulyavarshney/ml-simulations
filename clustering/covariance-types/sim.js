/* Covariance types: fit spherical, diagonal, tied and full Gaussian mixtures to tilted toy clusters, compare the ellipses, count the free
 * parameters, and see which type the BIC (and the AIC) prefers. Also a small calculator for how the parameter count grows with d and K. */
(function () {
  'use strict';
  const { stage, side } = UI.shell('clustering/covariance-types');
  const h = UI.h;

  /* DATA-BEGIN: no UI in this block, so the same code can be run in Node to check the claims made in the lesson */
  const N = 300, D = 2, KMAX = 5, NINIT = 10, REG = 1e-6, TYPES = ['spherical', 'diag', 'tied', 'full'];
  const NAMES = { spherical: 'Spherical', diag: 'Diagonal', tied: 'Tied', full: 'Full' };
  const PRESETS = {
    three: { label: 'Three tilted ellipses, different shapes', K: 3, comps: [
      { w: 1 / 3, c: [-1.7, -1.3], s1: 1.06, s2: 0.27, a: 0.7 }, { w: 1 / 3, c: [0.85, 1.6], s1: 1.06, s2: 0.27, a: -0.7 }, { w: 1 / 3, c: [1.9, -1.55], s1: 0.77, s2: 0.42, a: 1.4 }] },
    parallel: { label: 'Two parallel tilted clusters, same shape', K: 2, comps: [
      { w: 0.5, c: [-0.61, 0.73], s1: 0.95, s2: 0.2, a: 0.7 }, { w: 0.5, c: [0.61, -0.73], s1: 0.95, s2: 0.2, a: 0.7 }] },
    round: { label: 'Three round clusters, different sizes', K: 3, comps: [
      { w: 1 / 3, c: [-2.0, -1.2], s1: 0.35, s2: 0.35, a: 0 }, { w: 1 / 3, c: [2.0, -1.0], s1: 0.6, s2: 0.6, a: 0 }, { w: 1 / 3, c: [0, 2.0], s1: 0.9, s2: 0.9, a: 0 }] },
  };
  /** covariance matrix of a tilted Gaussian: sd s1 along the direction a (radians) and s2 across it */
  function covOf(s1, s2, a) { const c = Math.cos(a), s = Math.sin(a); return [[s1 * s1 * c * c + s2 * s2 * s * s, (s1 * s1 - s2 * s2) * c * s], [(s1 * s1 - s2 * s2) * c * s, s1 * s1 * s * s + s2 * s2 * c * c]]; }
  function makeData(key, seed) {
    const r = ML.rng(seed), comps = PRESETS[key].comps, cnt = comps.map((c) => Math.floor(N * c.w)), rows = [];
    let rest = N - cnt.reduce((a, b) => a + b, 0), i = 0; while (rest > 0) { cnt[i++ % cnt.length]++; rest--; }
    comps.forEach((c, k) => {
      const co = Math.cos(c.a), si = Math.sin(c.a);
      for (let j = 0; j < cnt[k]; j++) { const u = c.s1 * r.normal(), v = c.s2 * r.normal(); rows.push({ p: [c.c[0] + u * co - v * si, c.c[1] + u * si + v * co], y: k }); }
    });
    r.shuffle(rows);
    return { X: rows.map((e) => e.p), y: rows.map((e) => e.y), truth: comps.map((c) => ({ mean: c.c.slice(), cov: covOf(c.s1, c.s2, c.a) })) };
  }
  function fitGen(X, K, type, seed) { return ML.gmmGen(X, K, { cov: type, regCovar: REG, nInit: NINIT, seed }); }
  /** the three groups of free parameters, with the arithmetic as text (d features, K components) */
  function paramParts(type, K, d) {
    const dd = d * (d + 1) / 2; let cov, covText;
    if (type === 'spherical') { cov = K; covText = K + ' × 1'; }
    else if (type === 'diag') { cov = K * d; covText = K + ' × ' + d; }
    else if (type === 'tied') { cov = dd; covText = '1 × ' + dd; }
    else { cov = K * dd; covText = K + ' × ' + dd; }
    return { cov, covText, means: K * d, meansText: K + ' × ' + d, weights: K - 1, total: cov + K * d + K - 1 };
  }
  /* DATA-END */

  /* ---------- state ---------- */
  let key = 'three', type = 'full', K = PRESETS.three.K, seed = 1, showTruth = false, data = null, fits = null, job = null, gen = 0, lastDone = -1, calcD = 3, calcK = 5;
  const fit = (t, k) => (fits && fits[t] ? fits[t][k] || null : null);
  const tstyle = (t) => UI.cls(TYPES.indexOf(t));
  const ntxt = (v) => (v < 0 ? '−' : '') + CLU.n(Math.abs(v));

  /** time-sliced job (same as EVU.job, which is not loaded on this page): the generator yields the fraction done */
  function runJob(g, o) {
    let frac = 0;
    const a = UI.animate((ms) => { const t0 = performance.now(); do { const r = g.next(); if (r.done) { frac = 1; return false; } frac = r.value; } while (performance.now() - t0 < ms); return true; },
      (more) => { if (o.progress) o.progress.set(more ? frac : 1); if (o.frame) o.frame(more, frac); }, { budget: 12, done: o.done });
    a.start(); return a;
  }
  const css = h('style', { text: '.cvt .pick{font:inherit;font-weight:700;color:var(--ink);background:none;border:0;padding:2px 4px;cursor:pointer;display:inline-flex;align-items:center;gap:6px;border-radius:6px;text-align:left}.cvt .pick:hover{background:var(--mid)}.cvt .pick:focus-visible{outline:3px solid var(--focus)}.cvt tr[aria-current="true"] td{background:var(--mid)}.cvt td small{display:block;color:var(--muted);font-size:11.5px;font-weight:500}.cvt td.best{color:var(--good);font-weight:700}.cvt .bar{display:block;height:10px;border-radius:4px;min-width:2px}.cvt .barcell{width:34%;min-width:90px}.cvt .tablewrap table{min-width:420px}' });
  document.head.append(css); stage.classList.add('cvt'); side.classList.add('cvt');

  /* ---------- predict first ---------- */
  const box = UI.predict(side, { title: 'Predict first', q: 'Three clusters, each a <b>tilted ellipse</b> with its own shape. You fit a mixture with K = 3 four times: spherical, diagonal, tied and full covariance. <b>Which type gets the lowest BIC?</b>', options: ['Spherical', 'Diagonal', 'Tied', 'Full'], answer: 3,
    reveal: 'Press a button to see the answer.',
    onReveal() { if (key !== 'three') setPreset('three'); else setK(3); setType('full'); box.querySelector('.reveal').innerHTML = revealText(); } });
  function revealText() {
    const v = verdictInfo(3), base = '<b>Full.</b> Only a full covariance can draw an ellipse that is tilted and has its own shape for every cluster. It needs more parameters (17 against 11 for tied or spherical), but the fit improves by far more than the penalty. ';
    if (!v) return base + 'The fits are still running; the table below fills in.';
    return base + 'On this sample at K = 3: ' + TYPES.map((t) => NAMES[t].toLowerCase() + ' <b>' + ntxt(fit(t, 3).bic) + '</b>').join(', ') + '. The page has set the type to Full.';
  }

  /* ---------- controls ---------- */
  const c1 = UI.panel(side, 'The data');
  const presetSel = UI.select(c1, { label: 'Data set', value: key, options: Object.keys(PRESETS).map((k) => ({ value: k, label: PRESETS[k].label })), onChange(v) { setPreset(v); } });
  UI.buttons(c1, [{ id: 'new', label: 'New sample', primary: true, title: 'Draw 300 new points from the same clusters', onClick() { seed++; newData(); } }]);
  UI.check(c1, { label: 'Show the true ellipses (black dotted)', value: false, help: 'The 1 sd ellipses of the clusters that made the data.', onChange(v) { showTruth = v; refresh(); } });
  const seedNote = UI.note(c1, '');
  const c2 = UI.panel(side, 'The model');
  const typeSeg = UI.seg(c2, { label: 'Covariance type', value: type, options: TYPES.map((t) => ({ value: t, label: NAMES[t] })), onChange(v) { type = v; refresh(); } });
  const kSlider = UI.slider(c2, { label: 'Number of components K', min: 1, max: KMAX, step: 1, value: K, fmt: (v) => String(Math.round(v)), onInput(v) { K = Math.round(v); refresh(); } });
  UI.note(c2, 'Every fit uses ' + NINIT + ' K-means starts and keeps the best one. The data have ' + N + ' points.');
  const c3 = UI.panel(side, 'This type at this K');
  const R = UI.read(c3, [{ id: 'params', label: 'Free parameters', title: 'covariance numbers + means + mixing weights' }, { id: 'sum', label: 'covariance + means + weights' }, { id: 'll', label: 'Log-likelihood' }, { id: 'bic', label: 'BIC (lower is better)' }, { id: 'aic', label: 'AIC (lower is better)' }, { id: 'best', label: 'Lowest BIC at this K' }]);
  const pg = UI.progress(c3);

  /* ---------- the picture ---------- */
  const P = UI.plotCard(stage, 'Fit', { equal: true, aspectFn: (w) => (w < 520 ? 1.12 : 1.6), margin: { l: 46, r: 12, t: 12, b: 40 }, label: 'Scatter of the points with the fitted ellipses' });
  const ptitle = P.card.querySelector('h3');
  const legendBox = h('div'); P.card.append(legendBox);
  const pnote = UI.note(P.card, '', 'callout');
  P.plot.draw = (p) => {
    const col = p.col, f = fit(type, K);
    p.axes({ xlabel: 'feature 1', ylabel: 'feature 2', zero: true });
    if (f) { CLU.scatter(p, data.X, f.labels, { r: 3.5, alpha: 0.75 }); CLU.ellipses(p, f, { nStd: [1, 2] }); CLU.centres(p, f.means, { labels: false, r: 6 }); }
    else CLU.scatter(p, data.X, null, { r: 3.5, alpha: 0.75 });
    if (showTruth) data.truth.forEach((t) => CLU.ellipse(p, t.mean, t.cov, 1, { color: col.ink, w: 2.2, dash: [2, 4] }));
    p.setLabel(NAMES[type] + ' covariance, K = ' + K + (f ? ': BIC ' + ntxt(f.bic) + ', ' + f.nParams + ' free parameters' : ': still fitting') + '. Points are coloured by their most likely component.');
  };
  const SHAPE_TEXT = {
    spherical: 'Spherical: every ellipse is a <b>circle</b>. A cluster may be bigger or smaller than another, but it cannot be stretched or tilted.',
    diag: 'Diagonal: an ellipse may be wide or tall, but it is <b>never tilted</b>. Its axes stay parallel to the feature axes.',
    tied: 'Tied: <b>all clusters share one ellipse</b>, one size, one stretch and one tilt. Only the centres differ.',
    full: 'Full: every cluster has <b>its own size, stretch and tilt</b>. This is the most flexible type.' };

  const T = UI.panel(stage, 'All four types at the chosen K');
  const thead = h('thead'), tbody = h('tbody'), tbl = h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'Free parameters, log-likelihood, BIC and AIC of the four covariance types at the chosen K' }), thead, tbody);
  thead.append(h('tr', null, ['Covariance type', 'Free parameters', 'Log-likelihood', 'BIC', 'Change in BIC', 'AIC'].map((s) => h('th', { scope: 'col', text: s }))));
  T.append(h('div', { class: 'tablewrap' }, tbl));
  const tnote = UI.note(T, '', 'callout');

  const B = UI.plotCard(stage, 'BIC against K for the four types', { aspectFn: (w) => (w < 520 ? 1.2 : 1.9), margin: { l: 66, r: 14, t: 12, b: 42 }, hover: true, label: 'BIC against the number of components for four covariance types' },
    'Each marker is one fit. The dashed vertical line is the K you chose. Click the plot (or use the arrow keys when it has focus) to move it. A type that is lower is better supported by the data after the penalty.');
  UI.legend(B.card, TYPES.map((t) => ({ label: NAMES[t], color: tstyle(t).color, shape: tstyle(t).shape })).concat([{ label: 'chosen K', color: UI.colors().axis, shape: 'dash' }]));
  B.plot.draw = (p) => {
    const col = p.col; let lo = Infinity, hi = -Infinity;
    TYPES.forEach((t) => { for (let k = 1; k <= KMAX; k++) { const m = fit(t, k); if (m) { lo = Math.min(lo, m.bic); hi = Math.max(hi, m.bic); } } });
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    const pad = (hi - lo) * 0.08 || 1; p.xlim = [0.6, KMAX + 0.4]; p.ylim = [lo - pad, hi + pad]; p._layout();
    p.axes({ xticks: [1, 2, 3, 4, 5], xlabel: 'Number of components K', ylabel: 'BIC', yfmt: (v) => ntxt(v), xfmt: (v) => String(v) });
    p.seg(K, p.vy[0], K, p.vy[1], { color: col.axis, w: 1.8, dash: [5, 5] });
    TYPES.forEach((t) => {
      const st = tstyle(t), pts = []; for (let k = 1; k <= KMAX; k++) { const m = fit(t, k); if (m) pts.push([k, m.bic]); }
      p.line(pts, { color: st.color, w: t === type ? 3.2 : 1.8, alpha: t === type ? 1 : 0.75 });
      pts.forEach((q) => p.dot(q[0], q[1], { fill: st.color, shape: st.shape, r: t === type ? 6 : 4.5, alpha: 0.95 }));
    });
    const cur = fit(type, K); if (cur) p.ring(K, cur.bic, 11, { color: col.ink, w: 2 });
    p.setLabel('BIC against K for four covariance types. At K = ' + K + ': ' + TYPES.map((t) => NAMES[t] + ' ' + (fit(t, K) ? ntxt(fit(t, K).bic) : 'not yet')).join(', '));
  };
  B.plot.on('hover', (e) => {
    const k = Math.round(e.x); if (k < 1 || k > KMAX) return UI.tip.hide();
    UI.tip.show('<b>K = ' + k + '</b><br>' + TYPES.map((t) => NAMES[t] + ': ' + (fit(t, k) ? ntxt(fit(t, k).bic) : '…')).join('<br>'), e.cx, e.cy);
  });
  B.plot.on('down', (e) => { const k = Math.round(e.x); if (k >= 1 && k <= KMAX) setK(k); else return false; });
  B.plot.canvas.tabIndex = 0; B.plot.canvas.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0; if (d) { ev.preventDefault(); setK(K + d); } });

  /* ---------- the parameter calculator ---------- */
  const Cc = UI.panel(stage, 'How many numbers must each type learn? A calculator');
  UI.note(Cc, 'Every type learns the centres (K × d numbers) and the K − 1 free mixing weights. The types differ only in how many <b>covariance</b> numbers they learn. A symmetric d × d covariance matrix has d(d + 1) / 2 free numbers.');
  const dS = UI.slider(Cc, { label: 'Number of features d', min: 2, max: 10, step: 1, value: calcD, fmt: (v) => String(Math.round(v)), onInput(v) { calcD = Math.round(v); drawCalc(); } });
  const kS = UI.slider(Cc, { label: 'Number of components K', min: 1, max: 10, step: 1, value: calcK, fmt: (v) => String(Math.round(v)), onInput(v) { calcK = Math.round(v); drawCalc(); } });
  UI.buttons(Cc, [{ label: 'The class data: d = 3, K = 5', onClick() { calcD = 3; calcK = 5; dS.set(3); kS.set(5); drawCalc(); } }, { label: 'Ten features: d = 10, K = 5', onClick() { calcD = 10; calcK = 5; dS.set(10); kS.set(5); drawCalc(); } }]);
  const chead = h('thead'), cbody = h('tbody');
  chead.append(h('tr', null, ['Type', 'Covariance numbers', 'Centres', 'Weights', 'Total', ''].map((s) => h('th', { scope: 'col', text: s }))));
  Cc.append(h('div', { class: 'tablewrap' }, h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'Free parameters of each covariance type for the chosen d and K' }), chead, cbody)));
  const cnote = UI.note(Cc, '', 'callout');
  function drawCalc() {
    const d = calcD, k = calcK, parts = TYPES.map((t) => paramParts(t, k, d)), mx = Math.max.apply(null, parts.map((q) => q.total)); cbody.textContent = '';
    TYPES.forEach((t, i) => {
      const q = parts[i], st = tstyle(t), sw = UI.legendSwatch(st.shape, st.color);
      cbody.append(h('tr', null, h('td', null, h('span', { style: { display: 'inline-flex', alignItems: 'center', gap: '6px', fontWeight: '700' } }, sw, NAMES[t])), h('td', { text: q.covText + ' = ' + q.cov }), h('td', { text: q.meansText + ' = ' + q.means }), h('td', { text: String(q.weights) }), h('td', { text: String(q.total), style: { fontWeight: '700' } }),
        h('td', { class: 'barcell' }, h('i', { class: 'bar', style: { width: (100 * q.total / mx) + '%', background: st.color }, 'aria-hidden': 'true' }))));
    });
    const lnn = Math.log(5852), full = parts[3].total, sph = parts[0].total;
    for (let i = 0; i < 4; i++) if (parts[i].total !== ML.gmmNParams(k, d, TYPES[i])) throw new Error('parameter count mismatch');
    cnote.innerHTML = 'With d = ' + d + ' and K = ' + k + ', full needs <b>' + full + '</b> numbers and spherical needs <b>' + sph + '</b> (' + (full / sph).toFixed(1) + ' times as many). BIC charges <b>ln n</b> for each one. For the <b>n = 5,852</b> customers of the next page, ln n = ' + lnn.toFixed(3) + ', so full pays <b>' + ntxt(full * lnn) + '</b> BIC points of penalty and spherical pays <b>' + ntxt(sph * lnn) + '</b>.';
  }

  /* ---------- refresh ---------- */
  function setType(t) { type = t; typeSeg.set(t); refresh(); }
  function setK(k) { K = UI.clamp(k, 1, KMAX); kSlider.set(K); refresh(); }
  function setPreset(k) { key = k; presetSel.set(k); K = PRESETS[k].K; kSlider.set(K); newData(); }
  function bestOf(k, field) {
    const ms = TYPES.map((t) => fit(t, k)); if (ms.some((m) => !m)) return null; const mn = Math.min.apply(null, ms.map((m) => m[field]));
    return { min: mn, who: TYPES.filter((t, i) => ms[i][field] < mn + 1e-6) };
  }
  function verdictInfo(k) { const b = bestOf(k, 'bic'); return b; }
  function refresh() {
    const f = fit(type, K), pp = paramParts(type, K, D);
    ptitle.textContent = NAMES[type] + ' covariance, K = ' + K + '  (true K of this data set: ' + PRESETS[key].K + ')';
    seedNote.textContent = 'Sample ' + seed + ' of ' + N + ' points. The same sample number always gives the same points.';
    R.set('params', String(pp.total)); R.set('sum', pp.cov + ' + ' + pp.means + ' + ' + pp.weights);
    const bb = bestOf(K, 'bic');
    if (f) { R.set('ll', CLU.f(f.loglik, 1)); R.set('bic', ntxt(f.bic), bb && bb.who.indexOf(type) >= 0 ? 'good' : ''); R.set('aic', ntxt(f.aic)); } else { ['ll', 'bic', 'aic'].forEach((id) => R.set(id, '…')); }
    R.set('best', bb ? bb.who.map((t) => NAMES[t]).join(' = ') : '…');
    pnote.innerHTML = SHAPE_TEXT[type];
    legendBox.textContent = ''; CLU.legend(legendBox, K);
    UI.legend(legendBox, [{ label: 'solid ellipse: 1 sd', color: UI.colors().ink2, shape: 'line' }, { label: 'dashed ellipse: 2 sd', color: UI.colors().ink2, shape: 'dash' }].concat(showTruth ? [{ label: 'true 1 sd ellipse (dotted)', color: UI.colors().ink, shape: 'dash' }] : []));
    drawTable(bb); P.plot.redraw(); B.plot.redraw();
  }
  function drawTable(bb) {
    tbody.textContent = ''; const ba = bestOf(K, 'aic');
    TYPES.forEach((t) => {
      const m = fit(t, K), pp = paramParts(t, K, D), st = tstyle(t), sw = UI.legendSwatch(st.shape, st.color);
      const pick = h('button', { class: 'pick', type: 'button', 'aria-label': 'Show the ' + NAMES[t].toLowerCase() + ' fit on the plot', onclick() { setType(t); } }, sw, NAMES[t]);
      const isB = m && bb && bb.who.indexOf(t) >= 0, isA = m && ba && ba.who.indexOf(t) >= 0;
      tbody.append(h('tr', { 'aria-current': t === type ? 'true' : 'false' }, h('td', null, pick),
        h('td', null, String(pp.total), h('small', { text: pp.cov + ' + ' + pp.means + ' + ' + pp.weights })),
        h('td', { text: m ? CLU.f(m.loglik, 1) : '…' }), h('td', { class: isB ? 'best' : '', text: m ? ntxt(m.bic) + (isB ? ' ✓' : '') : '…' }),
        h('td', { text: m && bb ? (m.bic - bb.min < 0.5 ? '0' : '+' + ntxt(m.bic - bb.min)) : '…' }), h('td', { class: isA ? 'best' : '', text: m ? ntxt(m.aic) + (isA ? ' ✓' : '') : '…' })));
    });
    if (!bb) { tnote.innerHTML = 'Fitting the four types…'; return; }
    const names = bb.who.map((t) => NAMES[t].toLowerCase()), second = TYPES.filter((t) => bb.who.indexOf(t) < 0).map((t) => ({ t, v: fit(t, K).bic })).sort((a, b) => a.v - b.v)[0];
    const aw = ba.who.map((t) => NAMES[t].toLowerCase()), same = aw.join() === names.join();
    tnote.innerHTML = 'At K = ' + K + ' the lowest BIC is <b>' + names.join(' and ') + '</b> (' + ntxt(bb.min) + ')' + (bb.who.length > 1 ? '; at K = 1 tied and full are the same model, so their scores are equal' : '') + (second ? '. The next best, ' + NAMES[second.t].toLowerCase() + ', is ' + ntxt(second.v - bb.min) + ' higher' : '') + '. The lowest AIC is ' + (same ? 'the same type.' : '<b>' + aw.join(' and ') + '</b>: AIC charges only 2 per parameter, so it can prefer a bigger model than BIC does.');
  }

  /* ---------- fitting (time-sliced) ---------- */
  function* fitAll(my, X, sd, f) {
    const order = [[type, K]]; TYPES.forEach((t) => order.push([t, K])); for (let k = 1; k <= KMAX; k++) TYPES.forEach((t) => order.push([t, k]));
    const seen = {}, list = order.filter((o) => { const id = o[0] + o[1]; if (seen[id]) return false; seen[id] = 1; return true; });
    for (let i = 0; i < list.length; i++) {
      const [t, k] = list[i]; let r;
      try { const g = fitGen(X, k, t, sd); while (!(r = g.next()).done) { if (my !== gen) return; yield (i + r.value) / list.length; } f[t][k] = r.value; } catch (e) { f[t][k] = null; }
      yield (i + 1) / list.length;
    }
  }
  function newData() {
    if (job) job.stop(); const my = ++gen; data = makeData(key, seed); fits = {}; TYPES.forEach((t) => { fits[t] = {}; });
    const lim = CLU.limits(data.X.concat(data.truth.map((t) => t.mean)), 0.12); P.plot.xlim = lim.xlim; P.plot.ylim = lim.ylim; pg.set(0); lastDone = -1; refresh();
    job = runJob(fitAll(my, data.X, seed, fits), { progress: pg, frame() { let n = 0; TYPES.forEach((t) => { for (let k = 1; k <= KMAX; k++) if (fits[t][k]) n++; }); if (n !== lastDone) { lastDone = n; refresh(); } }, done() { refresh(); } });
  }
  window.addEventListener('themechange', refresh);
  drawCalc(); newData();
})();
