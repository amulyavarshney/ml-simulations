/* Local density: why one distance threshold fails. Two clouds in the plane, a dense one and a sparse one (a fixed, jittered hexagonal layout: a toy, not data), and one test point you drag.
 * The k-distance circle, the distance to the k-th neighbour (a global-looking number) next to the LOF, and what a distance rule would flag. LOF of the test point is ML.lofQuery: the clouds stay
 * fixed and the test point is scored against them (scikit-learn: LocalOutlierFactor(novelty=True), score_samples negated). */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const PRE = { c1: [-7.5, 0], R1: 1.6, s1: 0.4, c2: [4.5, 0], R2: 6.4, s2: 2.0, jit: 0.3, gap: 1.5, seed: 19, k: 5, kMax: 25 };
  const LIM = { x: [-12.6, 15.8], y: [-7, 7.6] };
  /** a hexagonal lattice of spacing s inside a disc of radius R, every point jittered by up to jit * s (reads the rng in a fixed order) */
  function lattice(c, R, s, jit, rng) {
    const pts = [], dy = s * Math.sqrt(3) / 2;
    for (let j = -Math.ceil(R / dy) - 1; j <= Math.ceil(R / dy) + 1; j++) for (let i = -Math.ceil(R / s) - 2; i <= Math.ceil(R / s) + 2; i++) {
      let x = i * s + (j & 1 ? s / 2 : 0), y = j * dy; x += (rng() - 0.5) * 2 * jit * s; y += (rng() - 0.5) * 2 * jit * s;
      if (Math.hypot(x, y) <= R) pts.push([c[0] + x, c[1] + y]);
    }
    return pts;
  }
  /** the two clouds for a seed: X rows, y = 0 for the dense cloud and 1 for the sparse one */
  function makeClouds(seed) {
    const r = ML.rng(seed), A = lattice(PRE.c1, PRE.R1, PRE.s1, PRE.jit, r), B = lattice(PRE.c2, PRE.R2, PRE.s2, PRE.jit, r);
    return { X: A.concat(B), y: A.map(() => 0).concat(B.map(() => 1)), n1: A.length, n2: B.length, seed };
  }
  /** distance from p to the nearest point of cloud g */
  function gapTo(D, g, p) { let m = Infinity; for (let i = 0; i < D.X.length; i++) if (D.y[i] === g) { const d = Math.hypot(D.X[i][0] - p[0], D.X[i][1] - p[1]); if (d < m) m = d; } return m; }
  /** the spot whose gap to the nearest point of cloud g is `gap`: straight left of the dense cloud's centre (g 0) or straight right of the sparse one's (g 1) */
  function placeAt(D, g, gap) {
    gap = gap == null ? PRE.gap : gap; let cx = 0, cy = 0, c = 0; D.X.forEach((p, i) => { if (D.y[i] === g) { cx += p[0]; cy += p[1]; c++; } }); cx /= c; cy /= c;
    const dir = g === 0 ? -1 : 1; let lo = 0, hi = 30; for (let it = 0; it < 60; it++) { const mid = (lo + hi) / 2; if (gapTo(D, g, [cx + dir * mid, cy]) > gap) hi = mid; else lo = mid; }
    return [cx + dir * (lo + hi) / 2, cy];
  }
  const median = (a) => { const s = a.slice().sort((p, q) => p - q), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
  /** everything the page shows for a test point t = [x, y] at k */
  function analyse(D, res, t) {
    const q = ML.lofQuery(res, t), nb = q.neighbours, dense = nb.filter((j) => D.y[j] === 0).length, kdOth = nb.map((j) => res.kDistance[j]);
    const kdAll = res.kDistance, lofAll = res.lof, cnt = (arr, v, g) => arr.filter((a, i) => D.y[i] === g && a > v).length;
    return { q, nDense: dense, nSparse: nb.length - dense, gapDense: gapTo(D, 0, t), gapSparse: gapTo(D, 1, t), kd: q.kDistance, lof: q.lof, meanNbKd: kdOth.reduce((a, b) => a + b, 0) / kdOth.length,
      kdAbove: [cnt(kdAll, q.kDistance, 0), cnt(kdAll, q.kDistance, 1)], lofAbove: [cnt(lofAll, q.lof, 0), cnt(lofAll, q.lof, 1)], kdAll, lofAll };
  }
  /** the preset test points over seeds 1 to nSeeds at k: {lofD, lofS, kdD, kdS} per seed */
  function layoutCheck(k, nSeeds) {
    const rows = [];
    for (let seed = 1; seed <= (nSeeds || 20); seed++) { const D = makeClouds(seed), res = ML.lof(D.X, k), qd = ML.lofQuery(res, placeAt(D, 0)), qs = ML.lofQuery(res, placeAt(D, 1)); rows.push({ seed, lofD: qd.lof, lofS: qs.lof, kdD: qd.kDistance, kdS: qs.kDistance }); }
    return rows;
  }
  const spread = (rows, f) => { const v = rows.map(f).sort((a, b) => a - b); return { min: v[0], med: median(v), max: v[v.length - 1] }; };
  const API = { PRE, LIM, lattice, makeClouds, gapTo, placeAt, analyse, layoutCheck, spread, median };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('anomaly/lof-density');
  const h = UI.h, f2 = (v) => ANO.f(v, 2), ordn = (n) => n + (n % 100 >= 11 && n % 100 <= 13 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] || 'th');
  let k = PRE.k, seed = PRE.seed, D = makeClouds(seed), res = ML.lof(D.X, k), T = placeAt(D, 0), A = analyse(D, res, T), showCircles = true, drag = false, checkK = -1, checkRows = null;

  document.head.append(h('style', { text: '.lofd-bar{margin:2px 6px 8px}.lofd-say{margin:8px 6px 0}.lofd-say b{color:var(--ink)}.lofd-tab p{margin:8px 6px 0}.lofd-keep{margin:8px 6px 0}' }));

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'The test point starts <b>1.5 away from the nearest point of the dense cloud</b>, and its LOF is about 3. Now it moves to <b>1.5 from the nearest point of the sparse cloud</b>: the same gap. What happens to the LOF?',
    options: ['About 3 again', 'Close to 1', 'More than 3'], answer: 1, reveal: '',
    onReveal() { putAt(1); box.querySelector('.reveal').innerHTML = '<b>Close to 1.</b> For this layout and k = ' + k + ' the LOF falls from ' + f2(first.dense.lof) + ' to <b>' + f2(first.sparse.lof) + '</b>, although the gap is the same, 1.50. Spacing inside the sparse cloud is about 5 times larger, so a gap of 1.5 is less than one ordinary step there. The distance to the k-th neighbour went <i>up</i>, from ' + f2(first.dense.kDistance) + ' to ' + f2(first.sparse.kDistance) + ': a distance threshold would call the sparse-side point the stranger one. The page now shows the sparse side.'; },
  });

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'Settings');
  const kS = UI.slider(c1, { label: 'k (how many neighbours)', min: 2, max: PRE.kMax, step: 1, value: k, fmt: (v) => String(Math.round(v)), help: 'The clouds have about 58 and 36 points, so k stays below 26.', onInput(v) { k = Math.round(v); refit(); } });
  const xS = UI.slider(c1, { label: 'Test point: left to right', min: LIM.x[0], max: LIM.x[1], step: 0.05, value: 0, fmt: (v) => f2(v), help: 'The same as dragging it on the plot. Click anywhere in the plot to put it there, or use the arrow keys when the plot has focus.', onInput(v) { setT(v, T[1]); } });
  const yS = UI.slider(c1, { label: 'Test point: down to up', min: LIM.y[0], max: LIM.y[1], step: 0.05, value: 0, fmt: (v) => f2(v), onInput(v) { setT(T[0], v); } });
  const circ = UI.check(c1, { label: 'Show the neighbours\' own k-distance circles', value: showCircles, help: 'Thin circles: how far each neighbour has to look for its own k-th neighbour.', onChange(v) { showCircles = v; plot.plot.redraw(); } });
  UI.buttons(c1, [{ id: 'new', label: 'New random clouds', title: 'Same recipe, another jitter (seed + 1)', onClick() { seed++; newClouds(); } }, { id: 'back', label: 'Back to the preset', onClick() { seed = PRE.seed; k = PRE.k; kS.set(k); D = makeClouds(seed); res = ML.lof(D.X, k); T = placeAt(D, 0); refit(); } }]);
  const c2 = UI.panel(side, 'The test point');
  const RD = UI.read(c2, [{ id: 'gd', label: 'Gap to the nearest dense point' }, { id: 'gs', label: 'Gap to the nearest sparse point' }, { id: 'nb', label: 'Neighbours it found' }, { id: 'kd', label: 'Distance to the k-th neighbour' }, { id: 'nk', label: 'Its neighbours\' own k-distance (average)' }, { id: 'lof', label: 'LOF' }]);
  const presetNote = UI.note(c2, '');

  /* ----- stage: the plane with the two buttons above it ----- */
  const plot = UI.plotCard(stage, 'Two clouds and one test point', { xlim: LIM.x, ylim: LIM.y, equal: true, aspectFn: (w) => (w < 520 ? 1.3 : 1.95), margin: { l: 38, r: 12, t: 10, b: 32 }, interactive: true, label: 'Two clouds of points and a test point' },
    'Drag the star (or click anywhere) to move the test point. The shaded circle reaches the k-th nearest neighbour: its radius is the distance to the k-th neighbour. Both axes use the same scale, so circles are round. On a phone, use the two position sliders.');
  plot.plot.canvas.style.touchAction = 'pan-y';
  const sb = UI.buttons(plot.card, [{ id: 'dense', label: 'Put the point 1.5 from the dense cloud', primary: true, onClick() { putAt(0); } }, { id: 'sparse', label: 'Put the point 1.5 from the sparse cloud', onClick() { putAt(1); } }]);
  const bar = sb.dense.parentNode; bar.classList.add('lofd-bar'); plot.host.before(bar);
  const legendBox = h('div'); plot.cap.before(legendBox);
  const say = h('p', { class: 'note callout lofd-say', 'aria-live': 'polite' }); plot.cap.before(say);

  /* ----- stage: every point scored two ways ----- */
  const row = h('div', { class: 'row' }); stage.append(row);
  const kdCard = UI.plotCard(row, 'Distance to the k-th neighbour, every point', { xlim: [0, 1], ylim: [0, 3.9], margin: { l: 14, r: 14, t: 10, b: 40 }, aspectFn: (w) => (w < 520 ? 1.2 : 1.35), label: 'Distance to the k-th neighbour of every point' },
    'One dot per point of the clouds. The star and dashed line are the test point. A distance threshold is a vertical line: everything to its right is flagged.');
  const lofCard = UI.plotCard(row, 'LOF, every point', { xlim: [0, 1], ylim: [0, 3.9], margin: { l: 14, r: 14, t: 10, b: 40 }, aspectFn: (w) => (w < 520 ? 1.2 : 1.35), label: 'LOF of every point' },
    'The same points, scored by LOF. The ordinary points of both clouds sit close to 1, whatever the density of their cloud.');

  /* ----- stage: would one threshold work? ----- */
  const thCard = UI.panel(stage, 'Would one threshold on the score work?'); const thNote = UI.note(thCard, '');
  const thTable = ANO.table(thCard, { caption: 'How many ordinary points score higher than the test point' }); const thSay = UI.note(thCard, ''); thSay.style.marginTop = '8px';
  const ckCard = UI.panel(stage, 'Is it typical? 20 random layouts'); const ckNote = UI.note(ckCard, '');
  const ckTable = ANO.table(ckCard, { caption: 'The two preset test points over seeds 1 to 20' }); const ckSay = UI.note(ckCard, ''); ckSay.style.marginTop = '8px';

  /* ----- state ----- */
  let first = null; // the two preset test points of the current layout, at the current k (for the reveal text)
  function newClouds() { D = makeClouds(seed); refit(); }
  function refit() { res = ML.lof(D.X, k); first = { dense: ML.lofQuery(res, placeAt(D, 0)), sparse: ML.lofQuery(res, placeAt(D, 1)) }; A = analyse(D, res, T); renderAll(); }
  function setT(x, y) { T = [Math.max(LIM.x[0], Math.min(LIM.x[1], x)), Math.max(LIM.y[0], Math.min(LIM.y[1], y))]; A = analyse(D, res, T); renderAll(); }
  function putAt(g) { T = placeAt(D, g); A = analyse(D, res, T); renderAll(); }

  /* ----- what is on screen now ----- */
  function renderAll() {
    xS.set(T[0]); yS.set(T[1]); const a = A, n1 = D.n1, n2 = D.n2;
    RD.set('gd', f2(a.gapDense)); RD.set('gs', f2(a.gapSparse)); RD.set('nb', a.nDense + ' dense, ' + a.nSparse + ' sparse'); RD.set('kd', f2(a.kd)); RD.set('nk', f2(a.meanNbKd)); RD.set('lof', f2(a.lof));
    presetNote.innerHTML = seed === PRE.seed ? 'These numbers are for <b>this preset</b>: a fixed layout of ' + n1 + ' dense and ' + n2 + ' sparse points (seed ' + seed + '). Another layout changes them; see the last card.' : 'Layout with seed ' + seed + ' (' + n1 + ' dense and ' + n2 + ' sparse points). The preset (seed ' + PRE.seed + ') is the layout the class slide quotes: press <i>Back to the preset</i>.';
    const near = a.gapDense <= a.gapSparse ? 'dense' : 'sparse', gapNear = Math.min(a.gapDense, a.gapSparse), ratio = a.kd / a.meanNbKd;
    say.innerHTML = 'The point is <b>' + f2(gapNear) + '</b> from the nearest point of the ' + near + ' cloud. Its distance to the ' + ordn(k) + ' neighbour is <b>' + f2(a.kd) + '</b>; on average its ' + k + ' neighbours find their own ' + ordn(k) + ' neighbour <b>' + f2(a.meanNbKd) + '</b> away. LOF compares the two, with reachability distances so one odd neighbour cannot dominate: <b>LOF = ' + f2(a.lof) + '</b>' + (a.lof > 1.5 ? ': much sparser than the points around it.' : a.lof > 1.15 ? ': a little sparser than its neighbours.' : ': about as dense as its neighbours.');
    renderThreshold(); renderCheck(); renderLegend(); kdCard.card.querySelector('h3').textContent = 'Distance to the ' + ordn(k) + ' neighbour, every point'; plot.plot.setLabel('Two clouds, ' + n1 + ' dense and ' + n2 + ' sparse points, and a test point at ' + f2(T[0]) + ', ' + f2(T[1]) + ' with LOF ' + f2(a.lof) + ' at k = ' + k); plot.plot.redraw(); kdCard.plot.redraw(); lofCard.plot.redraw();
  }
  function renderThreshold() {
    const a = A, n1 = D.n1, n2 = D.n2, kdTot = a.kdAbove[0] + a.kdAbove[1], lofTot = a.lofAbove[0] + a.lofAbove[1];
    thNote.innerHTML = 'Imagine a rule "flag every point whose score is higher than the test point\'s". Of the <b>' + (n1 + n2) + ' ordinary points</b> of the clouds, how many would it flag as well? (Each cloud point is scored against the other cloud points, k = ' + k + '.)';
    thTable.set(['Score', 'Test point', 'Dense cloud points above it', 'Sparse cloud points above it'], [
      ['Distance to the ' + ordn(k) + ' neighbour', f2(a.kd), { text: a.kdAbove[0] + ' of ' + n1, cls: a.kdAbove[0] ? 'bad' : 'good' }, { text: a.kdAbove[1] + ' of ' + n2, cls: a.kdAbove[1] ? 'bad' : 'good' }],
      [{ text: 'LOF', strong: true }, { text: f2(a.lof), strong: true }, { text: a.lofAbove[0] + ' of ' + n1, cls: a.lofAbove[0] ? 'bad' : 'good' }, { text: a.lofAbove[1] + ' of ' + n2, cls: a.lofAbove[1] ? 'bad' : 'good' }]]);
    thSay.innerHTML = 'A distance threshold at the test point\'s own distance flags <b>' + kdTot + '</b> ordinary points as well; a LOF threshold at its own LOF flags <b>' + lofTot + '</b>.' + (kdTot > lofTot ? ' A distance measures how far a point is from others; the sparse cloud is far from itself everywhere, so a single distance cannot tell "far for a dense cloud" from "normal for a sparse one".' : '');
  }
  function renderCheck() {
    if (checkK !== k) { checkRows = layoutCheck(k, 20); checkK = k; }
    const sp = (f) => spread(checkRows, f), L = [['LOF, point 1.5 from the dense cloud', sp((r) => r.lofD)], ['LOF, point 1.5 from the sparse cloud', sp((r) => r.lofS)], ['Distance to the ' + ordn(k) + ' neighbour, dense side', sp((r) => r.kdD)], ['Distance to the ' + ordn(k) + ' neighbour, sparse side', sp((r) => r.kdS)]];
    ckNote.innerHTML = 'The same recipe with seeds 1 to 20 (a new jitter each time), the test point placed 1.5 from the nearest point of each cloud (left of the dense cloud, right of the sparse one), at your k = ' + k + '.';
    ckTable.set(['Over 20 layouts', 'Lowest', 'Median', 'Highest'], L.map((r) => [r[0], f2(r[1].min), f2(r[1].med), f2(r[1].max)]));
    const lo = checkRows.filter((r) => r.lofS < r.lofD).length;
    ckSay.innerHTML = 'The sparse-side point has the lower LOF in <b>' + lo + ' of 20</b> layouts and the higher distance to the ' + ordn(k) + ' neighbour in <b>' + checkRows.filter((r) => r.kdS > r.kdD).length + ' of 20</b>. The pattern does not depend on the seed; the exact values do.';
  }
  let legendSig = '';
  function renderLegend() {
    const sig = UI.themeMode() + (document.documentElement.getAttribute('data-theme') || '') + D.n1 + '_' + D.n2; if (sig === legendSig && legendBox.firstChild) return; legendSig = sig; legendBox.textContent = '';
    const col = UI.colors(); UI.legend(legendBox, [{ label: 'Dense cloud (' + D.n1 + ' points)', color: UI.cls(0).color, shape: 'circle' }, { label: 'Sparse cloud (' + D.n2 + ' points)', color: UI.cls(1).color, shape: 'triangle' }, { label: 'Test point', color: col.ink, shape: 'diamond' }]);
  }
  window.addEventListener('themechange', () => { legendSig = ''; if (D) renderLegend(); });

  /* ----- drawing ----- */
  const circle = (p, c, rad, o) => { const ctx = p.ctx, ppu = p.pw / (p.vx[1] - p.vx[0]); ctx.save(); ctx.beginPath(); ctx.rect(p.m.l, p.m.t, p.pw, p.ph); ctx.clip(); ctx.beginPath(); ctx.arc(p.X(c[0]), p.Y(c[1]), rad * ppu, 0, 2 * Math.PI); if (o.fill) { ctx.fillStyle = o.fill; ctx.fill(); } ctx.lineWidth = o.w || 1.5; ctx.strokeStyle = o.color; if (o.dash) ctx.setLineDash(o.dash); ctx.stroke(); ctx.restore(); };
  plot.plot.draw = (p) => {
    if (!D || !A) return; const col = p.col, c0 = UI.cls(0).color, c1 = UI.cls(1).color, ppu = p.pw / (p.vx[1] - p.vx[0]), r = Math.max(1.8, Math.min(3.8, PRE.s1 * ppu * 0.3));
    p.axes({ grid: true, xticks: [-10, -5, 0, 5, 10], yticks: [-5, 0, 5], xlabel: 'feature 1', ylabel: 'feature 2' });
    const nb = A.q.neighbours, ink = col.ink;
    if (showCircles) for (const j of nb) circle(p, D.X[j], res.kDistance[j], { color: UI.alpha(ink, 0.45), w: 1.1 });
    circle(p, T, A.kd, { color: ink, fill: UI.alpha(ink, 0.07), w: 2.2 });
    for (const j of nb) p.seg(T[0], T[1], D.X[j][0], D.X[j][1], { color: ink, w: 1.2, alpha: 0.7 });
    for (let i = 0; i < D.X.length; i++) p.dot(D.X[i][0], D.X[i][1], { r, shape: D.y[i] === 0 ? 'circle' : 'triangle', fill: D.y[i] === 0 ? c0 : c1, stroke: col.surface, lw: 0.8 });
    p.clip(() => { for (const j of nb) { const px = p.X(D.X[j][0]), py = p.Y(D.X[j][1]); p.ctx.beginPath(); p.ctx.arc(px, py, r + 3, 0, 2 * Math.PI); p.ctx.lineWidth = 1.6; p.ctx.strokeStyle = ink; p.ctx.stroke(); } });
    p.text(PRE.c1[0], PRE.c1[1] - PRE.R1 - 1.7, 'dense cloud', { align: 'center', size: 12.5, weight: 700, halo: true, color: col.ink2 }); p.text(PRE.c2[0], PRE.R2 + 0.75, 'sparse cloud', { align: 'center', size: 12.5, weight: 700, halo: true, color: col.ink2 });
    p.dot(T[0], T[1], { shape: 'star', r: 11, fill: ink, stroke: col.surface, lw: 2 });
  };
  /* strips: one dot per cloud point on a value axis, the test point as a star and a dashed line */
  const hash01 = (i) => { let a = (i * 2654435761) >>> 0; a ^= a >>> 15; a = Math.imul(a, 2246822519) >>> 0; a ^= a >>> 13; return (a >>> 0) / 4294967296; };
  const nice = (v) => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : f2(v));
  function strip(card, get) {
    card.plot.draw = (p) => {
      if (!D || !A) return; const g = get(), values = g.values, test = g.test, col = p.col, c0 = UI.cls(0).color, c1 = UI.cls(1).color, vmax = Math.max(test, ...values) * 1.08;
      p.xlim = [0, vmax]; p.ylim = [0, 3.9]; p._layout(); p.axes({ grid: true, xlabel: g.xlabel, yticks: [], xfmt: nice });
      p.clip(() => { p.seg(test, 0, test, 3.9, { color: col.ink, w: 2, dash: [6, 4] }); });
      for (let i = 0; i < values.length; i++) { const row = D.y[i] === 0 ? 2.7 : 1.5; p.dot(values[i], row + (hash01(i + 7) - 0.5) * 0.7, { r: 3.4, shape: D.y[i] === 0 ? 'circle' : 'triangle', fill: D.y[i] === 0 ? c0 : c1, stroke: col.surface, lw: 0.8, alpha: 0.9 }); }
      p.text(p.m.l + 6, p.Y(3.58), 'dense cloud', { px: true, size: 12, weight: 700, color: c0, halo: true }); p.text(p.m.l + 6, p.Y(2.2), 'sparse cloud', { px: true, size: 12, weight: 700, color: c1, halo: true }); p.text(p.m.l + 6, p.Y(0.5), 'test point', { px: true, size: 12, weight: 700, color: col.ink, halo: true });
      p.dot(test, 0.5, { shape: 'star', r: 9, fill: col.ink, stroke: col.surface, lw: 2 });
      const right = test > vmax * 0.6; p.text(p.X(test), p.Y(0.5), nice(test), { px: true, dx: right ? -14 : 14, align: right ? 'right' : 'left', size: 12.5, weight: 800, halo: true, color: col.ink });
    };
  }
  strip(kdCard, () => ({ values: A.kdAll, test: A.kd, xlabel: 'distance to the ' + ordn(k) + ' neighbour' })); strip(lofCard, () => ({ values: A.lofAll, test: A.lof, xlabel: 'LOF' }));
  /* ----- pointer and keys ----- */
  const at = (e) => { setT(e.x, e.y); };
  plot.plot.on('down', (e) => { drag = true; at(e); return true; }).on('move', (e) => { if (drag) at(e); }).on('up', () => { drag = false; });
  plot.plot.canvas.addEventListener('keydown', (ev) => {
    const d = ev.key === 'ArrowRight' ? [1, 0] : ev.key === 'ArrowLeft' ? [-1, 0] : ev.key === 'ArrowUp' ? [0, 1] : ev.key === 'ArrowDown' ? [0, -1] : null; if (!d) return;
    const s = ev.shiftKey ? 1 : 0.1; setT(T[0] + d[0] * s, T[1] + d[1] * s); ev.preventDefault();
  });

  renderAll();
})();
