/* One-class SVM boundary: a blob of points plus 8 distant ones, the rbf kernel, the two knobs nu and gamma.
 * The page draws the decision function f(x) = sum of alpha_i K(x_i, x) minus rho, its zero contour (the boundary), the support vectors and the points with f < 0,
 * and checks the nu property: share of points with f < 0  <=  nu  <=  share of support vectors. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const FAR = [[5.0, 0.5], [3.6, 4.2], [-0.5, 5.4], [-4.0, 3.5], [-5.2, -0.8], [-3.4, -4.6], [0.8, -5.3], [4.3, -3.9]]; // the 8 distant points we add
  const SIZES = [100, 200, 400, 1000], TOL = 1e-4, MAXMS = 600;
  const SWEEP_NU = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3];
  const makeToy = (nBlob, seed) => { const r = ML.rng(seed), X = []; for (let i = 0; i < nBlob; i++) X.push([r.normal(), r.normal()]); for (const q of FAR) X.push(q.slice()); return X; };
  /** unit = 1 or 10 (feature 2 measured in units that many times larger); standardise = StandardScaler (population sd) on both columns */
  function prepare(X, unit, standardise) {
    let Z = X.map((q) => [q[0], q[1] * unit]);
    if (standardise) { const m = ML.colMeans(Z), s = ML.colStd(Z, m); Z = Z.map((q) => [(q[0] - m[0]) / s[0], (q[1] - m[1]) / s[1]]); }
    return Z;
  }
  const gammaOf = (Z, g) => (g === 'scale' ? ML.gammaScale(Z) : +g);
  const fit = (Z, nu, g) => ML.ocsvm(Z, { nu, gamma: g, maxMs: MAXMS, flagTol: TOL });
  /** what every point is: outside (f < 0, flagged), on the boundary (f = 0 within TOL: a free support vector) or inside; counts that the nu property talks about */
  function summarise(m, nBlob) {
    const n = m.n, role = new Array(n); let out = 0, edge = 0, farOut = 0, blobOut = 0, sumAlpha = 0, atBound = 0;
    for (let i = 0; i < n; i++) {
      const f = m.decisionTrain[i]; role[i] = f < -TOL ? 'out' : f <= TOL ? 'edge' : 'in';
      if (role[i] === 'out') { out++; if (i >= nBlob) farOut++; else blobOut++; } else if (role[i] === 'edge') edge++;
      sumAlpha += m.alpha[i]; if (m.alpha[i] >= 1 - 1e-8) atBound++;
    }
    const outShare = out / n, svShare = m.nSV / n, nu = m.nu;
    return { n, role, out, edge, inside: n - out - edge, farOut, blobOut, nSV: m.nSV, atBound, free: m.nSV - atBound, sumAlpha, outShare, svShare, nu, nuN: nu * n,
      holds: outShare <= nu + 1e-9 && nu <= svShare + 1e-9, nearly: outShare <= nu + 3 / n + 1e-9 && nu <= svShare + 1e-9, converged: m.converged, gamma: m.gamma, rho: m.rho, ms: m.ms };
  }
  /** flagged and support-vector share for a list of nu at one gamma: the data of the sandwich chart */
  function sweep(Z, g, nus, nBlob) { return (nus || SWEEP_NU).map((nu) => { const s = summarise(fit(Z, nu, g), nBlob); return { nu, out: s.outShare, sv: s.svShare, holds: s.holds }; }); }
  const API = { FAR, SIZES, TOL, MAXMS, SWEEP_NU, makeToy, prepare, gammaOf, fit, summarise, sweep };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('anomaly/ocsvm-boundary');
  const h = UI.h, n0 = (v) => ANO.n(v), pc = (v, d) => ANO.pct(v, d == null ? 1 : d), f3 = (v) => ANO.f(v, 3), f2 = (v) => ANO.f(v, 2);
  let nBlob = 1000, seed = 1, nu = 0.05, gamma = 'scale', gammaNum = 0.5, unit = 1, standardise = true, sel = -1;
  let X = null, Z = null, M = null, S = null, FLD = null, heavyOk = false;
  const cache = new Map();

  document.head.append(h('style', { text: '.oc-story{margin:8px 6px 0;min-height:4.4em}.oc-why{font-size:14.5px;color:var(--ink2);margin:4px 6px 6px}.oc-why b{color:var(--ink)}.oc-why p{margin:6px 0}.oc-check{font:700 14px var(--mono);margin:6px 0;color:var(--ink);overflow-wrap:anywhere}.oc-check.good{color:var(--good)}.oc-check.bad{color:var(--bad)}.oc-side .ctl .check{justify-content:flex-start}.oc-warn{border-left:4px solid var(--warn);background:var(--surface);padding:8px 12px;border-radius:0 8px 8px 0;font-size:14px;color:var(--ink2);margin:8px 6px 0}' }));
  side.classList.add('oc-side');

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'A one-class SVM is fitted to a blob of about 1,000 points plus 8 distant ones. You set <b>nu = 0.2</b>. About what share of the points will end up <b>outside the boundary</b> (flagged)?',
    options: ['About 2%', 'About 20%', 'About 50%'], answer: 1, reveal: '',
    onReveal() {
      nu = 0.2; nuS.set(0.2); changed(true);
      box.querySelector('.reveal').innerHTML = '<b>About 20%.</b> nu is an upper bound on the share of flagged points and a lower bound on the share of support vectors. With the ' + n0(S.n) + ' points on the page you see <b>' + pc(S.outShare) + '</b> flagged (' + n0(S.out) + ' points) and <b>' + pc(S.svShare) + '</b> support vectors: ' + pc(S.outShare) + ' ≤ 0.200 ≤ ' + pc(S.svShare) + '. The page set nu to 0.2 for you.';
    },
  });

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'The two knobs');
  const nuS = UI.slider(c1, { label: 'nu (upper bound on the flagged share)', min: 0.01, max: 0.3, step: 0.005, value: nu, fmt: (v) => v.toFixed(3), help: 'Move it from 0.02 to 0.2 and watch the flagged share.', onInput(v) { nu = +v.toFixed(3); schedule(); } });
  const gammaCk = UI.check(c1, { label: 'gamma = "scale" (scikit-learn default)', value: true, onChange(v) { gamma = v ? 'scale' : gammaNum; syncGamma(); schedule(); } });
  const gammaS = UI.slider(c1, { label: 'gamma (how far one point reaches)', min: 0.05, max: 5, log: true, step: 0.01, value: 0.5, fmt: (v) => (gamma === 'scale' ? 'scale = ' + f3(gammaUsed()) : f3(v)), help: 'Large gamma: the boundary wraps each point. Move the slider to switch "scale" off.', onInput(v) { gammaNum = +v.toFixed(3); gamma = gammaNum; gammaCk.set(false); syncGamma(); schedule(); } });
  const c2 = UI.panel(side, 'The data');
  const sizeSeg = UI.seg(c2, { label: 'Points in the blob', value: String(nBlob), options: SIZES.map((v) => ({ value: String(v), label: n0(v) })), help: 'Plus the 8 distant points. With few points the nu bounds are loose.', onChange(v) { nBlob = +v; newData(); } });
  const unitSeg = UI.seg(c2, { label: 'Unit of feature 2', value: '1', options: [{ value: '1', label: 'same as feature 1' }, { value: '10', label: '10 times larger' }], help: 'As if feature 1 were lakh and feature 2 were thousands of km.', onChange(v) { unit = +v; newData(true); } });
  const stdCk = UI.check(c2, { label: 'Scale both features first (StandardScaler)', value: standardise, help: 'The kernel works on distances. A column in big units decides the distance.', onChange(v) { standardise = v; newData(true); } });
  UI.buttons(c2, [{ id: 'new', label: 'New random points', onClick() { seed++; newData(); } }]);
  const c3 = UI.panel(side, 'At these settings');
  const RD = UI.read(c3, [{ id: 'n', label: 'Points' }, { id: 'gamma', label: 'gamma used' }, { id: 'out', label: 'Outside the boundary (flagged, f < 0)', title: 'Points with f(x) < 0' }, { id: 'sv', label: 'Support vectors (alpha > 0)' }, { id: 'edge', label: 'Exactly on the boundary (f = 0)', title: 'Free support vectors: 0 < alpha < 1' }, { id: 'far', label: 'Distant points flagged' }, { id: 'blob', label: 'Blob points flagged' }, { id: 'check', label: 'flagged share ≤ nu ≤ SV share', title: 'The flagged share is at most about nu (a few points above is possible); the support-vector share is at least nu' }]);
  const c4 = UI.panel(side, 'Selected point');
  const selNote = UI.note(c4, 'Click a point on the plot to read its decision value f(x).', 'callout'); selNote.setAttribute('aria-live', 'polite');

  /* ----- stage ----- */
  const plot = UI.plotCard(stage, 'The boundary, the support vectors and the flagged points',
    { hover: true, aspectFn: (w) => (w < 520 ? 1.05 : 1.45), margin: { l: 44, r: 12, t: 12, b: 40 }, label: 'Scatter plot of the points with the one-class SVM boundary' },
    'Blue tint = inside the boundary (f > 0, darker = more normal). Orange tint = outside (f < 0). The black line is the boundary, f = 0. The eight distant points are ours; everything else is one blob. Click a point to read its f(x).');
  const story = h('p', { class: 'note callout oc-story', 'aria-live': 'polite' }); plot.cap.before(story);
  const legendBox = h('div'); plot.cap.before(legendBox);
  const warn = h('div', { class: 'oc-warn', style: { display: 'none' } }); plot.card.append(warn);

  const sweepCard = UI.plotCard(stage, 'Flagged share and support-vector share against nu', { xlim: [0, 0.31], ylim: [0, 0.35], aspectFn: (w) => (w < 520 ? 1.35 : 2.2), margin: { l: 48, r: 14, t: 14, b: 42 }, label: 'Flagged share and support vector share against nu' },
    'Dashed line: the share equal to nu. Orange: share of points flagged (f < 0): always on or below the dashed line. Blue: share of support vectors: always on or above it. The gap is large when nu × n is small. The dot marks your nu.');
  const sweepPg = UI.progress(sweepCard.card);
  const sweepBtn = UI.buttons(sweepCard.card, [{ id: 'run', label: 'Draw this chart anyway', onClick() { heavyOk = true; startSweep(); } }]).run; sweepBtn.parentNode.style.display = 'none';
  const why = h('section', { class: 'card panel' }, h('h3', { text: 'Why the two bounds hold' })); stage.append(why);
  const whyBody = h('div', { class: 'oc-why', 'aria-live': 'polite' }); why.append(whyBody);
  const agree = h('section', { class: 'card panel' }, h('h3', { text: 'How close is this to scikit-learn?' })); stage.append(agree);
  const agreeBody = h('div', { class: 'oc-why' }); agree.append(agreeBody);

  /* ----- data and fitting ----- */
  function gammaUsed() { return M ? M.gamma : gammaNum; }
  function newData(keepSel) {
    X = makeToy(nBlob, seed); Z = prepare(X, unit, standardise); cache.clear(); if (!keepSel) sel = -1; heavyOk = false;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; for (const q of Z) { x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]); }
    const px = (x1 - x0) * 0.08, py = (y1 - y0) * 0.08; plot.plot.xlim = [x0 - px, x1 + px]; plot.plot.ylim = [y0 - py, y1 + py];
    fitNow();
  }
  function fitNow() {
    const key = [nBlob, seed, unit, standardise, nu, gamma].join('|'); let hit = cache.get(key);
    if (!hit) { const m = fit(Z, nu, gamma), s = summarise(m, nBlob); hit = { m, s }; cache.set(key, hit); if (cache.size > 60) cache.delete(cache.keys().next().value); }
    M = hit.m; S = hit.s; FLD = null; syncGamma(); render(); startSweep();
  }
  const schedule = UI.debounce(() => fitNow(), 70);
  function changed() { fitNow(); }
  function syncGamma() { const g = gamma === 'scale' ? (Z ? ML.gammaScale(Z) : gammaNum) : gammaNum; gammaS.set(Math.min(5, Math.max(0.05, g))); if (gamma === 'scale') gammaCk.set(true); }

  /* ----- sweep over nu (time-sliced) ----- */
  let sweepRes = null, sweepKey = '', sweepJob = null, sweepGen = 0;
  function heavy() { return (gamma === 'scale' ? 0 : +gamma) > 2 && nBlob >= 400; }
  function startSweep() {
    const key = [nBlob, seed, unit, standardise, gamma].join('|'); if (key === sweepKey && sweepRes && sweepRes.done) { sweepCard.plot.redraw(); return; }
    if (sweepJob) sweepJob.stop(); sweepGen++; const my = sweepGen; sweepRes = { pts: [], done: false, skipped: false }; sweepKey = key;
    sweepBtn.parentNode.style.display = 'none';
    if (heavy() && !heavyOk) { sweepRes.skipped = true; sweepBtn.parentNode.style.display = ''; sweepPg.set(0); sweepCard.plot.redraw(); return; }
    let k = 0; const Zs = Z, g = gamma, nb = nBlob;
    sweepJob = UI.animate((budget) => { const t0 = performance.now(); while (k < SWEEP_NU.length && performance.now() - t0 < budget) { if (my !== sweepGen) return false; const s = summarise(fit(Zs, SWEEP_NU[k], g), nb); sweepRes.pts.push({ nu: SWEEP_NU[k], out: s.outShare, sv: s.svShare }); k++; } sweepPg.set(k / SWEEP_NU.length); return k < SWEEP_NU.length && my === sweepGen; }, () => sweepCard.plot.redraw(), { budget: 8, done() { if (my === sweepGen) { sweepRes.done = true; sweepPg.set(1); sweepCard.plot.redraw(); } } });
    sweepJob.start();
  }

  /* ----- readouts ----- */
  const gtxt = () => (gamma === 'scale' ? f3(M.gamma) + ' (scale)' : f3(M.gamma));
  function render() {
    const s = S, n = s.n; RD.set('n', n0(n)); RD.set('gamma', gtxt());
    RD.set('out', n0(s.out) + ' (' + pc(s.outShare) + ')'); RD.set('sv', n0(s.nSV) + ' (' + pc(s.svShare) + ')'); RD.set('edge', n0(s.edge) + ' (' + pc(s.edge / n) + ')');
    RD.set('far', s.farOut + ' of 8', s.farOut === 8 ? 'good' : s.farOut === 0 ? 'bad' : 'warn'); RD.set('blob', n0(s.blobOut) + ' of ' + n0(nBlob) + ' (' + pc(s.blobOut / nBlob) + ')');
    RD.set('check', s.holds ? pc(s.outShare, 2) + ' ≤ ' + f3(s.nu) + ' ≤ ' + pc(s.svShare, 2) + ': holds' : s.nearly ? pc(s.outShare, 2) + ' is a few points above nu, ' + f3(s.nu) + ' ≤ ' + pc(s.svShare, 2) : 'does not hold', s.holds ? 'good' : s.nearly ? 'warn' : 'bad');
    story.innerHTML = '<b>nu = ' + f3(nu) + ', gamma = ' + gtxt() + '.</b> ' + n0(s.out) + ' of ' + n0(n) + ' points (<b>' + pc(s.outShare) + '</b>) lie outside the boundary and are flagged: ' + s.farOut + ' of the 8 distant points and ' + n0(s.blobOut) + ' blob points. ' + n0(s.nSV) + ' points (<b>' + pc(s.svShare) + '</b>) are support vectors. So ' + pc(s.outShare, 2) + ' ≤ nu = ' + f3(s.nu) + ' ≤ ' + pc(s.svShare, 2) + (s.holds ? ': the nu property holds.' : s.nearly ? ': the flagged share is a few points above nu, which can happen (see the box at the bottom); the support-vector share is still at least nu.' : '.') +
      (s.out === 0 && s.farOut === 0 && s.nuN >= 1 ? ' <b>Nothing is flagged:</b> nu × n = ' + s.nuN.toFixed(1) + ' is too small for any point to need the full weight 1, so the support vectors all sit exactly on the boundary. Raise nu or the number of points.' : '');
    warn.style.display = M.converged ? 'none' : ''; warn.textContent = M.converged ? '' : 'This setting is extreme: the solver stopped after ' + MAXMS + ' ms before it had fully converged, so the numbers are approximate.';
    whyBody.innerHTML = '<p>The one-class SVM finds a weight <b>α<sub>i</sub></b> for every point, with 0 ≤ α<sub>i</sub> ≤ 1 and the weights adding up to <b>nu × n = ' + f3(s.nu) + ' × ' + n0(n) + ' = ' + s.nuN.toFixed(1) + '</b> (here they add up to ' + s.sumAlpha.toFixed(1) + '). A point with α<sub>i</sub> = 1 is outside the boundary; a point with α<sub>i</sub> > 0 is a support vector.</p><p><b>Upper bound.</b> Each outside point uses the full weight 1, and the total is only ' + s.nuN.toFixed(1) + ', so at most nu × n points can have α = 1 and be outside. Here ' + n0(s.out) + ' points are outside. The bound is exact for those points. A point exactly on the boundary can come out as f = −1e-9 in floating point, so scikit-learn’s <code>predict</code> can flag a few points more than nu × n (on the 10,000 synthetic listings at nu = 0.02 it flags 201, which is 2.01%).</p><p><b>Lower bound.</b> Each point carries at most weight 1, so at least nu × n points must carry some weight. Here ' + n0(s.nSV) + ' do.</p><p><b>Why the gap can be large.</b> A support vector with 0 < α < 1 sits exactly on the boundary, with f = 0, so it is not flagged. About ' + n0(s.edge) + ' points sit on the boundary here. When nu × n is small, the total weight can be spread over many such points and nobody needs α = 1.</p>';
    legend(); selectInfo(); plot.plot.setLabel('Scatter plot of ' + n0(n) + ' points: ' + n0(s.out) + ' flagged outside the one-class SVM boundary, ' + n0(s.nSV) + ' support vectors, nu ' + f3(nu) + ', gamma ' + gtxt());
    plot.plot.redraw(); sweepCard.plot.redraw();
  }
  function legend() {
    legendBox.textContent = ''; const col = UI.colors();
    const l = UI.legend(legendBox, [{ label: 'inside (f > 0)', color: col.muted, shape: 'circle' }, { label: 'flagged: outside (f < 0)', color: col.c[1], shape: 'triangle' }]);
    const ringSvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); ringSvg.setAttribute('viewBox', '0 0 14 14'); ringSvg.setAttribute('aria-hidden', 'true'); ringSvg.innerHTML = '<circle cx="7" cy="7" r="5.2" fill="none" stroke="var(--ink)" stroke-width="1.6"/>';
    l.append(h('span', null, ringSvg, 'ring = support vector'));
  }
  function selectInfo() {
    if (sel < 0 || !M) { selNote.textContent = 'Click a point on the plot to read its decision value f(x).'; return; }
    const f = M.decisionTrain[sel], a = M.alpha[sel], far = sel >= nBlob, role = S.role[sel];
    selNote.innerHTML = '<b>' + (far ? 'Distant point ' + (sel - nBlob + 1) + ' of 8' : 'Blob point ' + (sel + 1)) + '</b> at (' + f2(Z[sel][0]) + ', ' + f2(Z[sel][1]) + '). f(x) = <b>' + ANO.f(f, 4) + '</b>: ' + (role === 'out' ? '<b>outside</b> the boundary, so it is flagged. α = ' + f2(a) + (a >= 1 - 1e-8 ? ' (the full weight 1)' : '') + '.' : role === 'edge' ? '<b>exactly on</b> the boundary (a free support vector, α = ' + f2(a) + ') and not flagged.' : '<b>inside</b> the boundary' + (a > 0 ? '; it is a support vector with α = ' + f2(a) + '.' : ', and α = 0, so it has no say in the boundary.'));
  }

  /* ----- drawing ----- */
  plot.plot.draw = (p) => {
    if (!Z || !M) return; p.opts.equal = unit === 1 || standardise; p._layout(); const c = p.ctx, col = p.col, n = Z.length;
    p.axes({ xlabel: 'feature 1' + (standardise ? ' (scaled)' : ''), ylabel: 'feature 2' + (standardise ? ' (scaled)' : unit === 10 ? ' (10 times larger units)' : ''), grid: true });
    const nx = 110, ny = Math.max(40, Math.round(110 * p.ph / p.pw)); FLD = p.field((x, y) => M.decision([x, y]), nx, ny);
    let vmax = 1e-9; for (let i = 0; i < n; i++) vmax = Math.max(vmax, M.decisionTrain[i]); const bl = UI.rgb(col.c[0]), or = UI.rgb(col.c[1]);
    p.heat(FLD, (v) => (v < -TOL ? [or[0], or[1], or[2], 70] : [bl[0], bl[1], bl[2], Math.round(20 + 90 * Math.min(1, Math.max(0, v) / vmax))]));
    p.contour(FLD, 0, { color: col.ink, w: 2.6 });
    const r = nBlob <= 200 ? 3.8 : nBlob <= 400 ? 3.2 : 2.5;
    c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip();
    for (let pass = 0; pass < 2; pass++) for (let i = 0; i < n; i++) {
      const out = S.role[i] === 'out'; if ((pass === 0) === out) continue; const x = p.X(Z[i][0]), y = p.Y(Z[i][1]);
      if (out) { UI.markerPath(c, 'triangle', x, y, r + 1.6); c.fillStyle = col.c[1]; c.fill(); c.lineWidth = 1; c.strokeStyle = col.surface; c.stroke(); }
      else { c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI); c.fillStyle = col.muted; c.globalAlpha = 0.85; c.fill(); c.globalAlpha = 1; }
    }
    c.lineWidth = 1.3; c.strokeStyle = col.ink; c.globalAlpha = 0.9;
    for (const i of M.svIdx) { c.beginPath(); c.arc(p.X(Z[i][0]), p.Y(Z[i][1]), (S.role[i] === 'out' ? r + 1.6 : r) + 2.6, 0, 2 * Math.PI); c.stroke(); }
    c.globalAlpha = 1; c.restore();
    if (sel >= 0) p.ring(Z[sel][0], Z[sel][1], r + 8, { color: col.ink, w: 2.4 });
  };
  plot.plot.on('down', (e) => {
    let best = -1, bd = 16 * 16; for (let i = 0; i < Z.length; i++) { const dx = plot.plot.X(Z[i][0]) - e.px, dy = plot.plot.Y(Z[i][1]) - e.py, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
    if (best >= 0) { sel = best; selectInfo(); plot.plot.redraw(); } return false;
  });
  sweepCard.plot.draw = (p) => {
    const col = p.col, r = sweepRes; let top = 0.35; if (r) for (const q of r.pts) top = Math.max(top, q.sv); if (S) top = Math.max(top, S.svShare); top = Math.min(1, Math.ceil((top + 0.02) * 20) / 20);
    p.xlim = [0, 0.31]; p.ylim = [0, top]; p._layout(); p.axes({ xlabel: 'nu', ylabel: 'share of the points', grid: true, xfmt: (v) => v.toFixed(2), yfmt: (v) => pc(v, 0) });
    p.clip(() => p.seg(0, 0, 0.31, 0.31, { color: col.ink, w: 1.8, dash: [6, 5] }));
    if (!r || !r.pts.length) { p.text(p.W / 2, p.H / 2, r && r.skipped ? 'Skipped: this setting is slow to fit' : 'Fitting 14 values of nu', { px: true, align: 'center', size: 13.5, weight: 600, color: col.muted }); return; }
    p.clip(() => { p.line(r.pts.map((q) => [q.nu, q.sv]), { color: col.c[0], w: 3 }); p.line(r.pts.map((q) => [q.nu, q.out]), { color: col.c[1], w: 3 }); });
    r.pts.forEach((q) => { p.dot(q.nu, q.sv, { r: 3.4, fill: col.c[0], stroke: col.surface, lw: 1 }); p.dot(q.nu, q.out, { r: 3.4, fill: col.c[1], stroke: col.surface, lw: 1, shape: 'triangle' }); });
    p.text(0.012, 0.29, 'dashed line: share = nu', { size: 12, weight: 600, halo: true, color: col.ink2, dx: 0 });
    if (S) { p.dot(nu, S.outShare, { r: 6.5, fill: col.surface, stroke: col.c[1], lw: 2.6, shape: 'triangle' }); p.dot(nu, S.svShare, { r: 6.5, fill: col.surface, stroke: col.c[0], lw: 2.6 }); p.seg(nu, 0, nu, top, { color: col.muted, w: 1.2, dash: [3, 4] }); }
  };
  window.addEventListener('themechange', () => { legend(); plot.plot.redraw(); sweepCard.plot.redraw(); });

  /* ----- scikit-learn agreement (numbers measured when the page was written, see the lesson) ----- */
  agreeBody.innerHTML = '<p>The fit is the same algorithm as scikit-learn\u2019s <code>OneClassSVM</code> (libsvm). In eight settings of this page (nu from 0.02 to 0.2, gamma from 0.0086 to 5, 200 and 1,000 blob points, scaled and unscaled) the decision values f(x) agree with scikit-learn 1.9.1 run with a tight tolerance (<code>tol=1e-8</code>) to <b>1.6e-4 or better</b>, and the support vectors are the same points. scikit-learn\u2019s own default tolerance is 1e-3, so a default scikit-learn fit is itself about that far from the exact optimum.</p><p><b>One difference to know.</b> A free support vector has f = 0 exactly, and in floating point it comes out as about \u22121e-9 or +1e-9. scikit-learn\u2019s <code>predict</code> calls every f < 0 an outlier, so it can flag some of them. On the default 1,008 points at nu = 0.02, <code>predict</code> flags 26 points (2.6%, more than nu) with <code>tol=1e-8</code> and 37 with the default tolerance. This page flags only f < \u22120.0001 (11 points) and counts the points with |f| \u2264 0.0001 as <i>on the boundary</i>. It is the same model with a different rule for the tie.</p>';

  newData();
})();
