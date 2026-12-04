/* Choosing eps with the k-distance plot: the sorted k-distance curve, the Kneedle knee, a draggable eps line, and the DBSCAN result at that eps. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const SETS = {
    twelve: { label: '12 points A to L (k = 3)', k: 3, kMax: 12, unit: '', metric: 'euclidean', epsMin: 0.3, epsMax: 5, epsStep: 0.05, round: 0.01, ymax: 5.2, make: () => { const d = ML.dbscanDemo(); return { X: d.X, names: d.names, y: null }; } },
    blobs: { label: 'Toy: three blobs + 10% noise (300 points)', k: 5, kMax: 30, unit: '', metric: 'euclidean', epsMin: 0.02, epsMax: 1.5, epsStep: 0.01, round: 0.005, make: (seed) => ML.toyBlobsNoise(300, seed, { k: 3, noiseShare: 0.1 }) },
    moons: { label: 'Toy: two moons + 10% noise (300 points)', k: 5, kMax: 30, unit: '', metric: 'euclidean', epsMin: 0.02, epsMax: 1.2, epsStep: 0.01, round: 0.005, make: (seed) => ML.toyNoisyMoons(300, seed, { noiseShare: 0.1 }) },
    california: { label: 'California block groups (20,640; k = 10, km)', k: 10, kMax: 30, unit: 'km', metric: 'haversine', epsMin: 0.5, epsMax: 20, epsStep: 0.1, round: 0.05, ymax: 24, businessKm: 5, make: () => ({ X: ML.californiaLatLon(), y: null }) },
  };
  const PLACES = { la: { name: 'Los Angeles', ll: [34.05, -118.24] }, sd: { name: 'San Diego', ll: [32.72, -117.16] }, sf: { name: 'San Francisco', ll: [37.77, -122.42] }, sac: { name: 'Sacramento', ll: [38.58, -121.49] } };
  const NUDGE = 1e-7; // eps = knee * (1 + NUDGE): the knee point has k-distance exactly equal to the knee, and a distance tie must not be lost to rounding
  const rawKnee = (v) => v * (1 + NUDGE);

  /** the k-distance curve of a data set for one k: sorted values, the Kneedle knee and the row order */
  function curveFor(data, metric, k) {
    const kdRow = ML.kDistancePoints(data.X, k, { metric }), order = kdRow.map((v, i) => i).sort((a, b) => kdRow[a] - kdRow[b] || a - b), sorted = order.map((i) => kdRow[i]);
    return { kdRow, order, sorted, knee: ML.kneedle(sorted), k };
  }
  /** DBSCAN at eps with min_samples = k, and the numbers that go with it */
  function evalAt(data, metric, curve, eps) {
    const n = data.X.length, k = curve.k, res = ML.dbscan(data.X, { eps, minSamples: k, metric }), share = ML.shareBelow(curve.sorted, eps);
    const top = ML.topClusters(res.labels, 1)[0] || null;
    return { eps, share, coreFromCurve: Math.round(share * n), res, top, n };
  }
  /** the nearest block group to each reference place (rows of ML.californiaLatLon) */
  function placeRows(ll) {
    const out = {};
    for (const key in PLACES) { let b = -1, bd = Infinity; const p = PLACES[key].ll; for (let i = 0; i < ll.length; i++) { const d = ML.haversineKm(p[0], p[1], ll[i][0], ll[i][1]); if (d < bd) { bd = d; b = i; } } out[key] = b; }
    return out;
  }
  const pairText = (labels, rows, a, b) => { const la = labels[rows[a]], lb = labels[rows[b]]; return la >= 0 && la === lb; };
  const API = { SETS, PLACES, NUDGE, rawKnee, curveFor, evalAt, placeRows, pairText };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('clustering-density/k-distance');
  const h = UI.h;
  let key = 'twelve', seed = 1, k = 3, eps = 3.5, showKnee = false, onlyLargest = false;
  let data = null, curve = null, rows = null, cur = null, cmp = {}, timer = 0, lastRun = 0, token = 0, ll = null, xy = null, lims = null;
  const S = () => SETS[key], geo = () => S().metric === 'haversine', unit = () => S().unit;
  const fmtE = (v) => (geo() ? (+v).toFixed(2) : (+v).toFixed(3)), withU = (v) => fmtE(v) + (unit() ? ' ' + unit() : '');
  const n0 = () => data.X.length;

  document.head.append(h('style', { text: '.kd-knob{position:absolute;width:30px;height:30px;margin:0;padding:0;border-radius:50%;border:2px solid var(--c2);background:var(--card);cursor:ns-resize;touch-action:none;box-shadow:0 1px 4px rgba(0,0,0,.25)}.kd-knob:focus-visible{outline:3px solid var(--focus);outline-offset:2px}.kd-knob::after{content:"";position:absolute;left:7px;right:7px;top:12px;height:2px;border-radius:1px;background:var(--c2);box-shadow:0 5px 0 var(--c2)}.kd-cmp td.l,.kd-cmp th.l{text-align:left}.kd-cmp tr.you td{background:var(--surface);font-weight:700}.kd-hint{margin:6px 6px 0}' }));

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'The curve shows, for every point, the distance to its <b>k-th nearest point</b>, sorted from small to large. Where on this curve would you put <b>eps</b> for DBSCAN?',
    options: ['On the flat left part, where most points are', 'Where the curve starts to rise steeply (the knee)', 'At the top, above the largest value'], answer: 1, reveal: '',
    onReveal() { key = 'twelve'; k = 3; showKnee = true; kneeCk.set(true); dsSel.set(key); build(); eps = 2.0; syncControls(); update(true); box.querySelector('.reveal').innerHTML = revealText(); },
  });
  function revealText() {
    const c = curveFor(SETS.twelve.make(), 'euclidean', 3), v = c.sorted.map((x) => +x.toFixed(3));
    return '<b>Around the knee.</b> Below the knee most points have a close neighbourhood: they would be core. Above it the k-distances jump: those points are far from everyone, and a large eps would swallow them. On the 12 points with k = 3 the sorted k-distances are ' + v.join(', ') + '. The jump from 2.0 to 2.236 says eps lies between them: 2.0 gives the two groups, 2.3 chains them through K. The knee rule returns 2.236, the first value after the jump, which belongs to a noise point, so take a value just below it. The page now shows the curve with the knee and eps = 2.0. <b>The knee is a guide, not the answer:</b> try the California data to see the business radius disagree with it.';
  }

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'Data and k');
  const dsSel = UI.select(c1, { label: 'Data', value: key, options: Object.keys(SETS).map((x) => ({ value: x, label: SETS[x].label })), onChange(v) { key = v; k = S().k; showKnee = false; kneeCk.set(false); onlyLargest = false; lgCk.set(false); build(); eps = defaultEps(); syncControls(); update(true); } });
  const kS = UI.slider(c1, { label: 'k = min_samples (the point counts itself)', min: 2, max: 12, step: 1, value: k, fmt: (v) => String(Math.round(v)), onInput(v) { k = Math.round(v); onK(); } });
  const newBtn = UI.buttons(c1, [{ id: 'new', label: 'New toy points', title: 'Same kind of data, new random points', onClick() { seed++; build(); eps = Math.min(eps, S().epsMax); syncControls(); update(true); } }]).new;
  const kneeCk = UI.check(c1, { label: 'Show the knee (Kneedle)', value: false, onChange(v) { showKnee = v; gate(); refresh(); if (cur) renderTable(); }, help: 'Tick it after you have made your prediction. It also switches on the two buttons below.' });
  const lgCk = UI.check(c1, { label: 'Colour only the largest cluster', value: false, onChange(v) { onlyLargest = v; plotRes.plot.redraw(); }, help: 'The other clusters turn pale, so you see how far the largest one reaches.' });
  const btns = UI.buttons(c1, [{ id: 'knee', label: 'Set eps to the knee', onClick() { setEps(rawKnee(curve.knee.value), true); } }, { id: 'extra', label: '', onClick() { const e = extra(); if (e) setEps(e.eps, true); } }]);
  const extra = () => (key === 'twelve' ? (curve && justBelow() != null ? { eps: justBelow(), label: 'Set eps to ' + (Math.abs(justBelow() * 10 - Math.round(justBelow() * 10)) < 1e-9 ? justBelow().toFixed(1) : String(+justBelow().toFixed(3))) + ' (just below the knee)' } : null) : key === 'california' ? { eps: SETS.california.businessKm, label: 'Set eps to 5 km (the business radius)' } : null);

  const c2 = UI.panel(side, 'Readouts');
  const RD = UI.read(c2, [{ id: 'n', label: 'Points' }, { id: 'knee', label: 'Knee (Kneedle)', title: 'The point of the sorted curve that lies farthest below the straight line from its first to its last point' }, { id: 'eps', label: 'eps (the orange line)' }, { id: 'core', label: 'Points with k-distance ≤ eps', title: 'These are exactly the core points' },
    { id: 'dcore', label: 'Core points in DBSCAN' }, { id: 'border', label: 'Border points' }, { id: 'noise', label: 'Noise points' }, { id: 'clusters', label: 'Clusters' }, { id: 'largest', label: 'Largest cluster' }, { id: 'span', label: 'Largest cluster spans' }, { id: 'ari', label: 'ARI against the generator (noise scored apart)' }, { id: 'p1', label: 'Los Angeles and San Diego in one cluster?' }, { id: 'p2', label: 'San Francisco and Sacramento in one cluster?' }]);
  const status = UI.note(c2, '');

  /* ----- stage ----- */
  const kp = UI.plotCard(stage, 'The sorted k-distance curve', { hover: true, aspectFn: (w) => (w < 520 ? 1.15 : 1.9), margin: { l: 62, r: 14, t: 14, b: 44 }, label: 'Sorted k-distance curve with a draggable eps line' },
    'Every point has one k-distance: the distance to its k-th nearest point (itself counts as the first). The curve sorts them from small to large. <b>Drag the orange line</b> up and down (with a finger, use the round handle at its left end), or focus the plot or the handle and press the arrow keys (Shift = 10 times larger steps). Points below the line are exactly the points with at least k points within eps: the <b>core</b> points.');
  const kneeNote = UI.note(kp.card, '', 'callout'); kneeNote.classList.add('kd-hint');
  const knob = h('button', { class: 'kd-knob', type: 'button', role: 'slider', 'aria-orientation': 'vertical', 'aria-label': 'eps line: drag, or press the arrow keys' }); kp.host.append(knob);
  const resCard = UI.plotCard(stage, 'DBSCAN at the eps of the line', { equal: true, hover: true, aspectFn: (w) => (w < 520 ? 1.05 : 1.7), margin: { l: 40, r: 12, t: 12, b: 38 }, label: 'Scatter plot of the DBSCAN result at the chosen eps' }, '');
  const plotRes = resCard, legendBox = h('div'); resCard.card.append(legendBox);
  const resNote = UI.note(resCard.card, '', 'callout'); resNote.classList.add('kd-hint');
  const tcard = h('section', { class: 'card panel' }, h('h3', { text: 'The same data at three values of eps' })); stage.append(tcard);
  const thead = h('thead'), tbody = h('tbody'); tcard.append(h('div', { class: 'tablewrap' }, h('table', { class: 't compact kd-cmp' }, h('caption', { class: 'sr-only', text: 'DBSCAN at the eps of your line, at the knee and at a reference value' }), thead, tbody)));
  const tnote = UI.note(tcard, '');

  /* ----- state ----- */
  const defaultEps = () => (key === 'twelve' ? 3.5 : key === 'california' ? 3 : key === 'blobs' ? 0.3 : 0.15);
  function build() {
    data = S().make(seed); ll = null; xy = null; rows = null; cur = null;
    if (geo()) { ll = data.X; xy = ML.californiaKm(); rows = placeRows(ll); }
    lims = CLU.limits(geo() ? xy : data.X, geo() ? 0.03 : 0.12); resCard.plot.xlim = lims.xlim.slice(); resCard.plot.ylim = lims.ylim.slice();
    computeCurve();
  }
  function computeCurve() { curve = curveFor(data, S().metric, k); cmp = {}; cur = null; }
  function onK() { computeCurve(); syncControls(); update(true); }
  function syncControls() {
    const st = S(); kS.setRange(2, Math.min(st.kMax, n0())); kS.set(k); dsSel.set(key); newBtn.style.display = key === 'twelve' || geo() ? 'none' : '';
    lgCk.el.style.display = geo() ? '' : 'none'; const e = extra(); btns.extra.style.display = e ? '' : 'none'; if (e) btns.extra.textContent = e.label; gate();
    const dl = c2.querySelector('dl.read'), ids = ['n', 'knee', 'eps', 'core', 'dcore', 'border', 'noise', 'clusters', 'largest', 'span', 'ari', 'p1', 'p2'], vis = { span: geo(), p1: geo(), p2: geo(), ari: !!data.y };
    ids.forEach((id, i) => { const on = vis[id] == null ? true : vis[id]; dl.children[2 * i].style.display = on ? '' : 'none'; dl.children[2 * i + 1].style.display = on ? '' : 'none'; });
  }
  /** the knee buttons stay off until the knee is shown, so they cannot give the prediction away */
  function gate() { btns.knee.disabled = !showKnee; btns.extra.disabled = key === 'twelve' && !showKnee; }
  function setEps(v, snap) { const st = S(); v = Math.min(st.epsMax, Math.max(st.epsMin, snap ? v : Math.round(v / st.round) * st.round)); eps = v; update(false); }

  /* ----- computing the result at the line ----- */
  function ymax() { const st = S(); if (st.ymax) return st.ymax; const s = curve.sorted; return s[Math.min(s.length - 1, Math.floor(0.995 * s.length))] * 1.15 || 1; }
  /** the line and the share under it move at once; DBSCAN runs at once for small sets and after a short pause for the 20,640 block groups */
  function update(first) {
    refresh(); clearTimeout(timer);
    if (!geo()) { runDbscan(); return; }
    timer = setTimeout(runDbscan, first || performance.now() - lastRun > 400 ? 0 : 80);
  }
  function runDbscan() {
    cur = evalAt(data, S().metric, curve, eps); cur.extent = geo() && cur.top ? ML.clusterExtentKm(ll, cur.res.labels, cur.top.cluster) : null; lastRun = performance.now();
    refresh(); needCompare();
  }
  /* the rows of the comparison table: your line, the knee, a reference value (the knee and the reference are cached per data set and k) */
  const justBelow = () => { let b = null; for (const v of curve.sorted) if (v < curve.knee.value * (1 - 1e-9)) b = v; return b; }; // the largest k-distance under the knee (2.0 for the 12 points with k = 3)
  const refValue = () => (key === 'twelve' ? justBelow() : key === 'california' ? SETS.california.businessKm : null);
  function needCompare() {
    const wanted = [['knee', rawKnee(curve.knee.value)]]; if (refValue() != null) wanted.push(['ref', refValue()]);
    const my = ++token; let i = 0;
    const next = () => { if (my !== token) return; if (i >= wanted.length) { renderTable(); return; } const [name, e] = wanted[i++]; if (!cmp[name]) { const r = evalAt(data, S().metric, curve, e); if (geo() && r.top) r.extent = ML.clusterExtentKm(ll, r.res.labels, r.top.cluster); cmp[name] = r; } setTimeout(next, 0); };
    renderTable(); setTimeout(next, 0);
  }
  function row(name, r, you) {
    const cells = [h('td', { class: 'l', text: name }), h('td', { text: withU(r.eps) }), h('td', { text: CLU.pct(r.share, 1) }), h('td', { text: String(r.res.nClusters) }), h('td', { text: CLU.pct(r.res.noiseShare, 1) }), h('td', { text: r.top ? CLU.n(r.top.size) : '–' })];
    if (geo()) cells.push(h('td', { text: r.extent ? Math.round(r.extent.northSouthKm) + ' × ' + Math.round(r.extent.eastWestKm) + ' km' : '–' }));
    return h('tr', { class: you ? 'you' : '' }, cells);
  }
  function renderTable() {
    thead.textContent = ''; tbody.textContent = '';
    thead.append(h('tr', null, ['Setting', 'eps', 'Core share', 'Clusters', 'Noise', 'Largest cluster'].concat(geo() ? ['Spans (N–S × E–W)'] : []).map((t, i) => h('th', { scope: 'col', class: i === 0 ? 'l' : '', text: t }))));
    if (cur) tbody.append(row('Your line', cur, true)); const names = { knee: 'The knee', ref: key === 'california' ? 'Business radius (5 km)' : 'Just below the knee' };
    ['knee', 'ref'].forEach((nm) => { if (cmp[nm] && (showKnee || (nm === 'ref' && key === 'california'))) tbody.append(row(names[nm], cmp[nm], false)); });
    tnote.innerHTML = !showKnee ? 'Tick <i>Show the knee</i> to add the knee to this table.' : key === 'california' ? 'The business radius is 5 km, because a hub serves about 5 km. The knee is <b>' + withU(curve.knee.value) + '</b>. The knee answers "where does the data change character?", the business radius answers "what do we want?". Compare the largest cluster in the two rows, and see which cities the readouts say are joined.' : key === 'twelve' ? 'With 12 points the knee is only a rough guide. For k = 3 it is the k-distance of K (2.236), a noise point: take a value just below it.' : 'The knee comes from the data alone. Whether it is the right eps depends on what a cluster should mean for you.';
  }

  /* ----- screen ----- */
  function refresh() {
    const n = n0(), st = S(), kn = curve.knee, share = ML.shareBelow(curve.sorted, eps), nCore = Math.round(share * n);
    RD.set('n', CLU.n(n) + (geo() ? ' (haversine, km)' : '')); RD.set('eps', withU(eps));
    RD.set('knee', showKnee ? withU(kn.value) + ', rank quantile ' + kn.rankQuantile.toFixed(3) : 'hidden: predict first');
    RD.set('core', CLU.n(nCore) + ' (' + CLU.pct(share, 1) + ')');
    const c = cur && cur.eps === eps ? cur : null, wait = '…';
    RD.set('dcore', c ? CLU.n(c.res.nCore) + (c.res.nCore === nCore ? ' (same)' : ' (differs: see the note)') : wait, c && c.res.nCore !== nCore ? 'bad' : '');
    RD.set('border', c ? CLU.n(c.res.nBorder) : wait); RD.set('noise', c ? CLU.n(c.res.nNoise) + ' (' + CLU.pct(c.res.noiseShare, 1) + ')' : wait); RD.set('clusters', c ? String(c.res.nClusters) : wait);
    RD.set('largest', c ? (c.top ? CLU.n(c.top.size) + ' points' : 'none') : wait);
    RD.set('span', !geo() ? '–' : c ? (c.extent ? Math.round(c.extent.northSouthKm) + ' km north-south, ' + Math.round(c.extent.eastWestKm) + ' km east-west (longest pair ' + Math.round(c.extent.longestKm) + ' km)' : '–') : wait);
    RD.set('ari', !data.y ? '–' : c ? DEN.score(ML.ariNoiseApart(c.res.labels, data.y), 3) : wait);
    const pr = (a, b) => { if (!geo()) return '–'; if (!c) return wait; const d = Math.round(ML.haversineKm(ll[rows[a]][0], ll[rows[a]][1], ll[rows[b]][0], ll[rows[b]][1])); return (pairText(c.res.labels, rows, a, b) ? 'yes' : 'no') + ' (' + d + ' km apart)'; };
    RD.set('p1', pr('la', 'sd'), c && rows && pairText(c.res.labels, rows, 'la', 'sd') ? 'warn' : ''); RD.set('p2', pr('sf', 'sac'), c && rows && pairText(c.res.labels, rows, 'sf', 'sac') ? 'warn' : '');
    status.innerHTML = c && c.res.nCore !== nCore ? 'The two counts differ because a k-distance equals eps to the last digit.' : 'A point is core exactly when its k-distance is at most eps, so the number of points under the line equals the number of core points.';
    kneeNote.innerHTML = showKnee ? '<b>Knee:</b> the Kneedle rule scales the curve to a square and picks the point farthest below the straight line from the first point to the last: ' + withU(kn.value) + ' at rank quantile ' + kn.rankQuantile.toFixed(3) + (key === 'california' ? ' (94% of block groups have a 10th neighbour closer than that). It is <b>a guide, not the answer</b>: the business radius is 5 km.' : key === 'twelve' ? ' (the 9th of 12 values: the first one after the jump from 2.0 to 2.236). It is <b>a guide, not the answer</b>.' : '. It is <b>a guide, not the answer</b>.') : '<b>Before you look at the knee:</b> where would you put the line? Then tick <i>Show the knee</i>.';
    legendDraw(c); resText(c);
    kp.plot.setLabel('Sorted ' + k + '-distance curve of ' + n + ' points. The eps line is at ' + withU(eps) + ': ' + CLU.pct(share, 1) + ' of the points are below it' + (showKnee ? '. Knee at ' + withU(kn.value) : ''));
    kp.plot.redraw(); resCard.plot.redraw();
    knob.setAttribute('aria-valuemin', String(st.epsMin)); knob.setAttribute('aria-valuemax', String(st.epsMax)); knob.setAttribute('aria-valuenow', String(+eps.toFixed(4))); knob.setAttribute('aria-valuetext', withU(eps));
  }
  function resText(c) {
    if (!c) { resNote.textContent = 'Computing DBSCAN at this eps…'; return; }
    const r = c.res; let t = 'At eps = <b>' + withU(eps) + '</b> and min_samples = ' + k + ': <b>' + r.nClusters + '</b> cluster' + (r.nClusters === 1 ? '' : 's') + ', <b>' + CLU.pct(r.noiseShare, 1) + '</b> noise.';
    if (geo() && c.top && c.extent) t += ' The largest cluster has ' + CLU.n(c.top.size) + ' block groups and spans ' + Math.round(c.extent.northSouthKm) + ' km north-south and ' + Math.round(c.extent.eastWestKm) + ' km east-west.';
    resNote.innerHTML = t;
  }
  let legendSig = '';
  function legendDraw(c) {
    const K = c ? Math.min(c.res.nClusters, 8) : 0, sig = key + K + UI.themeMode(); if (sig === legendSig) return; legendSig = sig; legendBox.textContent = '';
    if (geo()) { legendBox.append(h('p', { class: 'note', style: { margin: '6px 6px 0' }, text: 'Each colour and marker shape is one cluster (colours repeat when there are more than 8). Grey crosses are noise. The black diamonds mark Los Angeles, San Diego, San Francisco and Sacramento.' })); return; }
    DEN.rolesLegend(legendBox); if (K) CLU.legend(legendBox, K, Array.from({ length: K }, (_, i) => 'Cluster ' + i));
  }
  window.addEventListener('themechange', () => { legendSig = ''; refresh(); });

  /* ----- drawing ----- */
  let epsY = null;
  kp.plot.draw = (p) => {
    if (!curve) return; const st = S(), r = DEN.kdistance(p, curve.sorted, { eps, knee: showKnee ? curve.knee : null, ref: key === 'california' ? { value: st.businessKm, label: 'business radius 5 km' } : null, unit: unit(), ymax: ymax(), xlabel: 'points sorted by ' + k + '-distance (rank)', ylabel: 'distance to the ' + k + '-th nearest point' });
    epsY = r.epsY;
    if (key === 'twelve') curve.order.forEach((row0, i) => { const v = curve.sorted[i], below = v <= eps; p.dot(i, v, { r: 4.5, fill: below ? p.col.c[0] : p.col.surface, stroke: p.col.c[0], lw: 2 }); p.text(i, v, data.names[row0], { dy: -13, align: 'center', size: 12.5, weight: 700, halo: true, color: p.col.ink }); });
    if (epsY != null) { knob.style.left = (p.m.l + 4) + 'px'; knob.style.top = Math.round(epsY - 15) + 'px'; knob.style.display = ''; } else knob.style.display = 'none';
  };
  resCard.plot.draw = (p) => {
    if (!data || !cur) { p.axes({ grid: true }); return; } const c = cur, labels = c.res.labels, col = p.col;
    if (geo()) {
      p._layout(); DEN.mapAxes(p, { grid: true });
      let faded = null; if (onlyLargest && c.top) { faded = []; for (let i = 0; i < labels.length; i++) if (labels[i] !== c.top.cluster) faded.push(i); }
      DEN.map(p, xy, labels, { r: 1.5, noiseR: 1, faded }); DEN.scaleBar(p, 100);
      for (const kk in PLACES) { const q = ML.toKm([PLACES[kk].ll[0]], [PLACES[kk].ll[1]], { centre: DEN.californiaCentre() })[0]; p.dot(q[0], q[1], { r: 4.5, fill: col.ink, stroke: col.surface, lw: 1.5, shape: 'diamond' }); p.text(q[0], q[1], PLACES[kk].name, { dx: 8, dy: -9, size: 12, weight: 700, halo: true, color: col.ink }); }
    } else {
      p.axes({ grid: true, xlabel: 'feature 1', ylabel: 'feature 2' }); const X = data.X, named = !!data.names;
      DEN.roles(p, X, labels, c.res.isCore, { r: named ? 6.5 : 3.6 }); if (named) X.forEach((q, i) => p.text(q[0], q[1], data.names[i], { dx: 10, dy: -9, size: 13, weight: 700, halo: true, color: col.ink }));
    }
  };

  /* ----- the eps line: mouse and keys through DEN.dragEps, a round handle for fingers ----- */
  const cfgProxy = { get min() { return S().epsMin; }, get max() { return S().epsMax; }, get step() { return S().epsStep; }, grab: 14, get: () => eps, set: (v) => setEps(v, false) };
  DEN.dragEps(kp.plot, cfgProxy); kp.plot.canvas.style.touchAction = 'pan-y'; // the page can still be scrolled with a finger on the plot; the round handle takes the finger
  kp.plot.canvas.addEventListener('pointerdown', () => kp.plot.canvas.focus({ preventScroll: true })); // DEN.dragEps cancels the event, which would stop the plot from taking the focus for the arrow keys
  let dragging = false;
  const fromY = (ev) => { const r = kp.plot.canvas.getBoundingClientRect(); return kp.plot.iY((ev.clientY - r.top) * (kp.plot.H / r.height)); };
  knob.addEventListener('pointerdown', (ev) => { knob.focus({ preventScroll: true }); dragging = true; try { knob.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ } setEps(fromY(ev), false); ev.preventDefault(); });
  knob.addEventListener('pointermove', (ev) => { if (dragging) setEps(fromY(ev), false); });
  const stopDrag = () => { dragging = false; }; knob.addEventListener('pointerup', stopDrag); knob.addEventListener('pointercancel', stopDrag);
  knob.addEventListener('keydown', (ev) => {
    const st = S(), big = ev.shiftKey ? 10 : 1, step = cfgProxy.step * big; let d = 0;
    if (ev.key === 'ArrowUp' || ev.key === 'ArrowRight') d = 1; else if (ev.key === 'ArrowDown' || ev.key === 'ArrowLeft') d = -1; else if (ev.key === 'PageUp') d = 10; else if (ev.key === 'PageDown') d = -10; else if (ev.key === 'Home') { setEps(st.epsMin, true); ev.preventDefault(); return; } else if (ev.key === 'End') { setEps(st.epsMax, true); ev.preventDefault(); return; } else return;
    setEps(eps + d * step, false); ev.preventDefault();
  });

  build(); eps = defaultEps(); syncControls(); update(true);
})();
