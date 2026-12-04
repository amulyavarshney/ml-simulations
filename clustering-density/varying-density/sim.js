/* One eps versus varying density: three groups of very different density plus uniform noise (or two moons), DBSCAN with a draggable eps and min_samples
 * next to HDBSCAN and K-means, all scored with the adjusted Rand index against the true groups (noise points scored apart). */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const NSEEDS = 20, KM_STARTS = 10, GRID_STEP = 0.01;
  const PRESETS = {
    density: { label: 'Three densities plus noise', groups: ['tight group', 'medium group', 'sparse group'], short: ['tight', 'medium', 'sparse'], K: 3, n: 450, noise: 0.07, epsMax: 1.5, eps: 0.2, mcs: 10, radius: [0.2, 0.5, 3.0],
      make: (n, seed, noise) => ML.toyVaryingDensity(n, seed, { noiseShare: noise }) },
    moons: { label: 'Two moons plus noise (one density)', groups: ['upper moon', 'lower moon'], short: ['upper', 'lower'], K: 2, n: 300, noise: 0.1, epsMax: 1.0, eps: 0.3, mcs: 10, radius: null,
      make: (n, seed, noise) => ML.toyNoisyMoons(n, seed, { noiseShare: noise }) },
  };
  const ari = (lab, y) => ML.ariNoiseApart(lab, y);
  function makeData(preset, n, noise, seed) { const P = PRESETS[preset], d = P.make(n, seed, noise); return { X: d.X, y: d.y, preset, n: d.X.length, K: P.K }; }
  function fitDbscan(X, eps, ms) { return ML.dbscan(X, { eps, minSamples: ms }); }
  function fitHdbscan(X, mcs, ms, sel) { return ML.hdbscan(X, { minClusterSize: mcs, minSamples: ms, selection: sel }); }
  function fitKmeans(X, K, seed) { const r = ML.kmeans(X, K, { nInit: KM_STARTS, seed: 7 + seed }); return { labels: r.labels, centers: r.centers }; }
  const epsGrid = (max) => { const g = []; for (let e = GRID_STEP * 2; e <= max + 1e-9; e += GRID_STEP) g.push(+e.toFixed(2)); return g; };
  /** ARI and noise share of DBSCAN over an eps grid (first maximum is the best) */
  function curve(X, y, ms, grid) {
    const a = [], ns = [], nc = []; let best = { ari: -Infinity, eps: NaN, i: -1 };
    grid.forEach((e, i) => { const r = fitDbscan(X, e, ms), v = ari(r.labels, y); a.push(v); ns.push(r.noiseShare); nc.push(r.nClusters); if (v > best.ari) best = { ari: v, eps: e, i, clusters: r.nClusters, noise: r.noiseShare }; });
    return { grid, ari: a, noise: ns, clusters: nc, best };
  }
  /** per true group: where did its points go? top = the cluster with most of them */
  function contingency(y, lab) {
    const G = Math.max(...y) + 1, C = Math.max(-1, ...lab) + 1, tab = Array.from({ length: G + 1 }, () => new Array(C + 1).fill(0)); // row G = generator noise, column C = labelled noise
    for (let i = 0; i < y.length; i++) tab[y[i] < 0 ? G : y[i]][lab[i] < 0 ? C : lab[i]]++;
    const csize = new Array(C).fill(0), gsize = tab.map((r) => r.reduce((a, b) => a + b, 0)); for (let g = 0; g <= G; g++) for (let c = 0; c < C; c++) csize[c] += tab[g][c];
    const groups = [];
    for (let g = 0; g < G; g++) {
      let top = -1, tv = 0; for (let c = 0; c < C; c++) if (tab[g][c] > tv) { tv = tab[g][c]; top = c; }
      const share = gsize[g] ? tv / gsize[g] : 0, noise = gsize[g] ? tab[g][C] / gsize[g] : 0, purity = top >= 0 && csize[top] ? tab[g][top] / csize[top] : 0, also = [];
      if (top >= 0) for (let h2 = 0; h2 < G; h2++) if (h2 !== g && tab[h2][top] >= 0.5 * gsize[h2]) also.push(h2);
      groups.push({ g, top, share, noise, purity, also, n: gsize[g] });
    }
    return { tab, G, C, groups, csize, gsize, found: groups.filter((r) => r.share >= 0.75 && r.also.length === 0 && r.purity >= 0.75).length };
  }
  /** which colour each found cluster gets, so that a cluster that matches a true group wears that group's colour (noise stays -1) */
  function matchColours(y, lab) {
    const G = Math.max(...y) + 1, C = Math.max(-1, ...lab) + 1, tab = Array.from({ length: C }, () => new Array(G).fill(0)), pairs = [];
    for (let i = 0; i < y.length; i++) if (lab[i] >= 0 && y[i] >= 0) tab[lab[i]][y[i]]++;
    for (let c = 0; c < C; c++) for (let g = 0; g < G; g++) pairs.push([tab[c][g], c, g]);
    pairs.sort((p, q) => q[0] - p[0] || p[1] - q[1]);
    const colour = new Array(C).fill(-1), used = new Set(); pairs.forEach(([v, c, g]) => { if (v > 0 && colour[c] < 0 && !used.has(g)) { colour[c] = g; used.add(g); } });
    let nx = G; for (let c = 0; c < C; c++) if (colour[c] < 0) colour[c] = nx++; return colour;
  }
  const recolour = (lab, colour) => lab.map((l) => (l < 0 ? -1 : colour[l]));
  const quantile = (a, q) => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : NaN; };
  /** what each true group asks of eps: the distance to the ms-th point (itself the first) of its members */
  function groupAsks(X, y, ms, eps) {
    const kd = ML.kDistancePoints(X, ms), G = Math.max(...y) + 1, rows = [];
    for (let g = -1; g < G; g++) { const v = []; for (let i = 0; i < y.length; i++) if (y[i] === g) v.push(kd[i]); rows.push({ g, n: v.length, median: quantile(v, 0.5), p90: quantile(v, 0.9), core: v.length ? v.filter((d) => d <= eps).length / v.length : NaN }); }
    return rows;
  }
  /** the smallest distance between a point of group a and a point of group b */
  function gap(X, y, a, b) {
    let best = Infinity; for (let i = 0; i < X.length; i++) if (y[i] === a) for (let j = 0; j < X.length; j++) if (y[j] === b) { const d = Math.hypot(X[i][0] - X[j][0], X[i][1] - X[j][1]); if (d < best) best = d; } return best;
  }
  /** one pass for the 20-seed check (used by the page and by Node) */
  function onePass(preset, n, noise, seed, ms, eps, mcs, hms, sel, grid) {
    const d = makeData(preset, n, noise, seed), c = curve(d.X, d.y, ms, grid), db = ari(fitDbscan(d.X, eps, ms).labels, d.y), hd = fitHdbscan(d.X, mcs, hms, sel), km = ari(fitKmeans(d.X, d.K, seed).labels, d.y);
    return { best: c.best, db, hd: ari(hd.labels, d.y), hdClusters: hd.nClusters, hdNoise: hd.noiseShare, km };
  }
  const API = { NSEEDS, PRESETS, makeData, fitDbscan, fitHdbscan, fitKmeans, curve, epsGrid, contingency, matchColours, recolour, groupAsks, gap, onePass, ari, quantile };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('clustering-density/varying-density');
  const h = UI.h, fa = (v, d) => CLU.f(v, d == null ? 2 : d), pc = (v) => CLU.pct(v, v > 0 && v < 0.1 ? 1 : 0);
  let preset = 'density', zoom = 'all', n = 450, noise = 0.07, seed = 1, eps = 0.2, ms = 5, mcs = 10, hms = 10, sameMs = true, sel = 'eom', picked = -1, revealed = false;
  let D = null, DB = null, HD = null, KM = null, CV = null, CVkey = '', checkJob = null, checkGen = 0, msJob = null, msGen = 0;
  const P0 = () => PRESETS[preset];

  document.head.append(h('style', { text: '.vd-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin: 2px 6px 8px; } .vd-head h3 { margin: 0 !important; font-size: 15px; } .vd-ari { font: 700 13.5px var(--mono); font-variant-numeric: tabular-nums; padding: 2px 9px; border-radius: 999px; border: 1px solid var(--line); background: var(--surface); white-space: nowrap; } .vd-ari.good { color: var(--good); border-color: var(--good); } .vd-ari.warn { color: var(--warn); border-color: var(--warn); } .vd-ari.bad { color: var(--bad); border-color: var(--bad); } .vd-verdict { margin: 8px 6px 0; font-size: 14px; color: var(--ink2); min-height: 3.1em; } .vd-verdict b { color: var(--ink); } .vd-side .ctl label.check { justify-content: flex-start; } .vd-lesson p { margin: 6px 0; font-size: 14.5px; color: var(--ink2); } .vd-lesson p b { color: var(--ink); } .vd-sw { display: inline-block; width: 12px; height: 12px; border-radius: 50%; vertical-align: -1px; margin-right: 6px; } .vd-nw table.t td, .vd-nw table.t th { white-space: nowrap; }' }));
  side.classList.add('vd-side');

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first', q: 'The points below come from <b>three groups</b>: one tight, one medium, one sparse, plus a few uniform noise points. Can <b>one eps</b> make DBSCAN find all three groups?',
    options: ['Yes, with the right eps', 'No: a small eps loses the sparse group, a large eps merges the two dense ones', 'No: DBSCAN never finds more than two clusters'], answer: 1, reveal: 'Press a button to see the answer.',
    onReveal() { revealed = true; if (preset !== 'density') { preset = 'density'; presetSel.set('density'); resetPreset(); } else { eps = CV.best.eps; epsS.set(eps); } compute(); showReveal(); },
  });
  function showReveal() {
    if (!revealed) return; if (preset !== 'density') { box.querySelector('.reveal').innerHTML = 'The answer was given for the three-density data. Switch <i>Data set</i> back to it to read it again.'; return; }
    const b = CV.best;
    box.querySelector('.reveal').innerHTML = '<b>No.</b> For these ' + D.n + ' points the best eps on the grid is <b>' + fa(b.eps) + '</b> (min_samples ' + ms + '): ARI <b>' + fa(b.ari) + '</b> with <b>' + b.clusters + '</b> clusters. It keeps the sparse group but merges the tight and the medium group, which lie only <b>' + fa(gap(D.X, D.y, 0, 1)) + '</b> apart. A smaller eps separates those two but leaves most of the sparse group as noise. HDBSCAN, below, gets ARI <b>' + fa(ari(HD.labels, D.y)) + '</b> with ' + HD.nClusters + ' clusters. The page set eps to ' + fa(b.eps) + '.';
  }

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'The data');
  const presetSel = UI.select(c1, { label: 'Data set', value: preset, options: Object.keys(PRESETS).map((k) => ({ value: k, label: PRESETS[k].label })), onChange(v) { preset = v; resetPreset(); } });
  const nS = UI.slider(c1, { label: 'Number of points', min: 200, max: 600, step: 50, value: n, fmt: (v) => String(Math.round(v)), help: 'HDBSCAN runs live on up to 600 points.', onInput(v) { n = Math.round(v); newData(); } });
  const noiseS = UI.slider(c1, { label: 'Uniform noise share', min: 0, max: 0.2, step: 0.01, value: noise, fmt: (v) => Math.round(v * 100) + '%', onInput(v) { noise = Math.round(v * 100) / 100; newData(); } });
  const zoomSeg = UI.seg(c1, { label: 'Look at', value: zoom, options: [{ value: 'all', label: 'All points' }, { value: 'dense', label: 'Zoom: the two dense groups' }], onChange(v) { zoom = v; setLimits(); paint(); }, help: 'The tight and the medium group are small next to the sparse one: zoom in to see whether a method keeps them apart.' });
  const dataBtn = UI.buttons(c1, [{ id: 'new', label: 'New random points', onClick() { seed++; newData(); } }]);
  const seedNote = UI.note(c1, '');
  const c2 = UI.panel(side, 'DBSCAN');
  const epsS = UI.slider(c2, { label: 'eps', min: 0.02, max: 1.5, step: 0.01, value: eps, fmt: (v) => fa(v), help: 'Drag this slider, or drag along the curve in the plot "ARI against eps".', onInput(v) { eps = +v.toFixed(2); compute(true); } });
  const msS = UI.slider(c2, { label: 'min_samples', min: 2, max: 20, step: 1, value: ms, fmt: (v) => String(Math.round(v)), onInput(v) { ms = Math.round(v); compute(); } });
  const c3 = UI.panel(side, 'HDBSCAN');
  const mcsS = UI.slider(c3, { label: 'min_cluster_size', min: 3, max: 60, step: 1, value: mcs, fmt: (v) => String(Math.round(v)), onInput(v) { mcs = Math.round(v); if (sameMs) { hms = mcs; hmsS.set(Math.min(40, hms)); } compute(); } });
  const sameChk = UI.check(c3, { label: 'min_samples = min_cluster_size', value: sameMs, help: 'scikit-learn does this when min_samples is None.', onChange(v) { sameMs = v; if (v) { hms = mcs; hmsS.set(Math.min(40, hms)); } hmsS.el.style.display = v ? 'none' : ''; compute(); } });
  const hmsS = UI.slider(c3, { label: 'HDBSCAN min_samples', min: 1, max: 40, step: 1, value: hms, fmt: (v) => String(Math.round(v)), onInput(v) { hms = Math.round(v); compute(); } });
  const selSeg = UI.seg(c3, { label: 'Cluster selection', value: sel, options: [{ value: 'eom', label: 'eom' }, { value: 'leaf', label: 'leaf' }], onChange(v) { sel = v; compute(); } });
  hmsS.el.style.display = 'none';
  const c4 = UI.panel(side, 'At these settings');
  const Rd = UI.read(c4, [{ id: 'dbc', label: 'DBSCAN clusters' }, { id: 'dbn', label: 'DBSCAN noise' }, { id: 'dba', label: 'DBSCAN ARI' }, { id: 'dbb', label: 'Best DBSCAN ARI' }, { id: 'hdc', label: 'HDBSCAN clusters' }, { id: 'hdn', label: 'HDBSCAN noise' }, { id: 'hda', label: 'HDBSCAN ARI' }, { id: 'kma', label: 'K-means ARI' }, { id: 'gap', label: 'Tight to medium gap' }]);
  UI.note(c4, 'ARI = adjusted Rand index against the true groups: 1.00 is the same partition, about 0 no better than chance. <b>Noise is scored apart:</b> every noise point, in the truth and in the clustering, is a group of its own, so calling a whole group "noise" is not rewarded.');
  const c5 = UI.panel(side, 'Look at one point');
  const pickNote = UI.note(c5, 'Click a point in the DBSCAN panel, or pick one:'), pickBox = h('div'); c5.append(pickBox);
  function buildPick() {
    pickBox.textContent = ''; const names = P0().short.map((t) => 'a ' + t + ' point').concat(['a noise point']);
    UI.buttons(pickBox, names.map((label, i) => ({ id: 'pk' + i, label, onClick() { pickFrom(i < names.length - 1 ? i : -1); } })));
  }

  /* ----- panels ----- */
  const row = h('div', { class: 'row' }); stage.append(row);
  function card(title) {
    const ari2 = h('span', { class: 'vd-ari' }), ttl = h('h3', { text: title }), host = h('div'), verdict = h('div', { class: 'vd-verdict' });
    const el = h('section', { class: 'card plotcard' }, h('div', { class: 'vd-head' }, ttl, ari2), host, verdict); row.append(el);
    const plot = new UI.Plot(host, { equal: true, interactive: true, aspectFn: (w) => (w < 520 ? 1.05 : 1.12), margin: { l: 36, r: 10, t: 10, b: 38 }, label: title }); plot.canvas.style.touchAction = 'pan-y';
    return { el, ari: ari2, ttl, plot, verdict };
  }
  const C = { truth: card('True groups'), db: card('DBSCAN'), hd: card('HDBSCAN'), km: card('K-means') };
  const legendBox = h('div'); stage.append(legendBox);

  const curveCard = UI.plotCard(stage, 'ARI against eps: no single eps reaches the best score', { xlim: [0, 1.5], ylim: [0, 1], aspectFn: (w) => (w < 520 ? 1.5 : 2.6), margin: { l: 44, r: 14, t: 14, b: 40 }, interactive: true, label: 'Adjusted Rand index of DBSCAN against eps' },
    'Solid: ARI of DBSCAN at every eps (current min_samples). Dashed grey: share of points DBSCAN calls noise. Dashed orange line: HDBSCAN at its current settings. Dotted line: K-means with the true K. The vertical line is your eps: click or drag along the curve, or use the arrow keys when the plot has focus.');
  curveCard.plot.canvas.style.touchAction = 'pan-y';
  const asksCard = EVU.card(stage, 'What each group asks of eps'); const asksWrap = h('div', { class: 'vd-nw' }); asksCard.append(asksWrap); const asksNote = UI.note(asksCard, '');
  const whereCard = EVU.card(stage, 'Where did each true group go?'); const whereWrap = h('div'); whereCard.append(whereWrap);
  const msCard = UI.plotCard(stage, 'Noise share against min_samples', { xlim: [0, 20], ylim: [0, 1], aspectFn: (w) => (w < 520 ? 1.5 : 2.6), margin: { l: 44, r: 14, t: 14, b: 40 }, label: 'Noise share against min_samples for DBSCAN and HDBSCAN' },
    'Solid: DBSCAN at your eps. Dashed: HDBSCAN at your min_cluster_size and selection. Raising min_samples makes a point need more neighbours, so more points become noise. The small dots mark the settings on the sliders.');
  const msPg = UI.progress(msCard.card);
  const chkCard = EVU.card(stage, 'Is it typical? ' + NSEEDS + ' random data sets'); const chkPg = UI.progress(chkCard);
  UI.buttons(chkCard, [{ id: 'run', label: 'Run seeds 1 to ' + NSEEDS + ' at these settings', onClick() { startCheck(); } }]);
  const chkOut = h('div', { class: 'vd-nw' }); chkCard.append(chkOut);
  const lesson = h('section', { class: 'card panel vd-lesson' }); stage.append(lesson);

  /* ----- data and computing ----- */
  function resetPreset() { const P = P0(); n = P.n; noise = P.noise; eps = P.eps; mcs = P.mcs; ms = 5; hms = mcs; sameMs = true; sel = 'eom'; selSeg.set('eom'); picked = -1; nS.set(n); noiseS.set(noise); epsS.setRange(0.02, P.epsMax); epsS.set(eps); msS.set(ms); mcsS.set(mcs); sameChk.set(true); hmsS.el.style.display = 'none'; newData(true); }
  function newData(keepEps) {
    checkGen++; if (checkJob) checkJob.stop(); chkOut.textContent = '';
    D = makeData(preset, n, noise, seed); KM = fitKmeans(D.X, D.K, seed); CVkey = ''; picked = -1; const P = P0();
    if (preset !== 'density') zoom = 'all'; zoomSeg.set(zoom); zoomSeg.el.style.display = preset === 'density' ? '' : 'none'; setLimits(); curveCard.plot.xlim = [0, P.epsMax];
    seedNote.innerHTML = 'Seed ' + seed + ': ' + D.n + ' points, ' + D.y.filter((v) => v < 0).length + ' of them uniform noise.'; buildPick();
    compute();
  }
  function setLimits() {
    const lim = zoom === 'dense' && preset === 'density' ? { xlim: [-3.8, -1.6], ylim: [1.9, 3.5] } : CLU.limits(D.X, 0.08); Object.values(C).forEach((c) => { c.plot.xlim = lim.xlim.slice(); c.plot.ylim = lim.ylim.slice(); });
  }
  const rad = () => (zoom === 'dense' && preset === 'density' ? 5.2 : 3.6);
  function ensureCurve() { const key = [preset, n, noise, seed, ms].join('|'); if (key !== CVkey) { CV = curve(D.X, D.y, ms, epsGrid(P0().epsMax)); CVkey = key; } }
  function compute(epsOnly) {
    if (!D) return; const P = P0(); ensureCurve();
    DB = fitDbscan(D.X, eps, ms); const hmsEff = Math.min(sameMs ? mcs : hms, D.n); HD = fitHdbscan(D.X, mcs, hmsEff, sel);
    DB.ari = ari(DB.labels, D.y); DB.ari1 = ML.ari(DB.labels, D.y); HD.ari = ari(HD.labels, D.y); KM.ari = ari(KM.labels, D.y);
    DB.cont = contingency(D.y, DB.labels); HD.cont = contingency(D.y, HD.labels); KM.cont = contingency(D.y, KM.labels);
    DB.colour = matchColours(D.y, DB.labels); HD.colour = matchColours(D.y, HD.labels); KM.colour = matchColours(D.y, KM.labels);
    paint(); updateMs();
  }
  const cls = (v) => (v >= 0.9 ? 'good' : v >= 0.6 ? 'warn' : 'bad');
  function verdictText(r, cont, names, isKm) {
    const parts = [], G = cont.G;
    cont.groups.forEach((q) => { const nm = names[q.g]; if (q.also.length) parts.push(nm + ' and ' + q.also.map((a) => names[a]).join(', ') + ' share one cluster'); else if (q.noise >= 0.25) parts.push(Math.round(100 * q.noise) + '% of the ' + nm + ' is called noise'); else if (q.share < 0.75) parts.push('the ' + nm + ' is split between clusters'); });
    // a merge is reported once: "A and B share one cluster" and "B and A share one cluster" are the same
    const seen = new Set(), clean = [];
    parts.forEach((t) => { const m = /^(.*) and (.*) share one cluster$/.exec(t); const key = m ? [m[1], m[2]].sort().join('|') : t; if (!seen.has(key)) { seen.add(key); clean.push(t); } });
    return 'Finds <b>' + cont.found + ' of ' + G + '</b> groups cleanly' + (clean.length ? ': ' + clean.join('; ') : '') + '.';
  }
  function paintCard(c, title, r, names) {
    c.ttl.textContent = title; c.ari.textContent = 'ARI ' + fa(r.ari); c.ari.className = 'vd-ari ' + cls(r.ari);
    c.verdict.innerHTML = verdictText(r, r.cont, names); c.plot.redraw();
  }
  function paint() {
    const P = P0(), names = P.groups.map((s) => s.replace(' group', ''));
    paintCard(C.db, 'DBSCAN: eps ' + fa(eps) + ', min_samples ' + ms, DB, names); paintCard(C.hd, 'HDBSCAN: min_cluster_size ' + mcs + ', min_samples ' + (sameMs ? mcs : hms) + ', ' + sel, HD, names); paintCard(C.km, 'K-means, K = ' + D.K, KM, names);
    C.truth.ttl.textContent = 'True groups'; C.truth.ari.textContent = ''; C.truth.ari.style.display = 'none'; C.truth.verdict.innerHTML = 'The groups as they were made; grey crosses are the ' + D.y.filter((v) => v < 0).length + ' uniform noise points. The other panels are scored against this.' + (preset === 'density' && zoom === 'all' ? ' The tight and the medium group are the two small clumps at the top left: choose <i>Look at: Zoom</i>.' : ''); C.truth.plot.redraw();
    C.db.verdict.innerHTML += ' <span style="color:var(--muted)">Clusters ' + DB.nClusters + ', noise ' + pc(DB.noiseShare) + '.</span>'; C.hd.verdict.innerHTML += ' <span style="color:var(--muted)">Clusters ' + HD.nClusters + ', noise ' + pc(HD.noiseShare) + '. Marker size = membership probability.</span>';
    C.km.verdict.innerHTML += ' <span style="color:var(--muted)">K-means has no noise label, so every noise point is forced into a cluster.</span>';
    Rd.set('dbc', String(DB.nClusters)); Rd.set('dbn', pc(DB.noiseShare)); Rd.set('dba', fa(DB.ari) + ' (noise as one: ' + fa(DB.ari1) + ')', cls(DB.ari)); Rd.set('dbb', fa(CV.best.ari) + ' at eps ' + fa(CV.best.eps), cls(CV.best.ari));
    Rd.set('hdc', String(HD.nClusters)); Rd.set('hdn', pc(HD.noiseShare)); Rd.set('hda', fa(HD.ari), cls(HD.ari)); Rd.set('kma', fa(KM.ari), cls(KM.ari));
    Rd.set('gap', preset === 'density' ? fa(gap(D.X, D.y, 0, 1)) : '–');
    paintAsks(); paintWhere(); paintLegend(); paintLesson(); paintPick(); curveCard.plot.redraw(); showReveal();
    C.truth.plot.setLabel('True groups'); C.db.plot.setLabel('DBSCAN with eps ' + fa(eps) + ' and min_samples ' + ms + ', ARI ' + fa(DB.ari) + ', ' + DB.nClusters + ' clusters'); C.hd.plot.setLabel('HDBSCAN, ARI ' + fa(HD.ari) + ', ' + HD.nClusters + ' clusters'); C.km.plot.setLabel('K-means, ARI ' + fa(KM.ari));
  }
  function paintLegend() {
    legendBox.textContent = ''; const P = P0(), col = UI.colors(), items = P.groups.map((nm, g) => ({ label: nm + (preset === 'density' ? '' : ''), color: col.c[g], shape: UI.SHAPES[g % 5] })); items.push({ label: 'noise', color: col.muted, shape: 'cross' });
    const lg = UI.legend(legendBox, items); lg.insertAdjacentHTML('beforeend', '<span style="color:var(--muted)">Found clusters wear the colour of the true group they overlap most.</span>');
  }
  function paintAsks() {
    asksWrap.textContent = ''; const P = P0(), raw = groupAsks(D.X, D.y, ms, eps), rows = raw.slice(1).concat(raw[0]);
    const out = rows.map((r, idx) => { const g = r.g, name = g < 0 ? 'uniform noise' : P.groups[g], dens = P.radius && g >= 0 ? r.n / (Math.PI * P.radius[g] * P.radius[g]) : null; return [{ html: g < 0 ? '<span class="vd-sw" style="background:var(--muted)"></span>' + name : '<span class="vd-sw" style="background:' + CLU.cssVar(g) + '"></span>' + name }, CLU.n(r.n), dens != null ? CLU.sig(dens) : '–', fa(r.median, 3), fa(r.p90, 3), { text: pc(r.core), cls: g >= 0 ? (r.core >= 0.9 ? 'good' : r.core < 0.5 ? 'bad' : 'warn') : (r.core >= 0.5 ? 'bad' : '') }]; });
    EVU.table(asksWrap, ['Group', 'Points', 'Points per unit area', 'Median distance to the k-th point (k = ' + ms + ')', '90th percentile', 'Core points at your eps'], out, { cls: 'compact', caption: 'What each true group asks of eps' });
    if (preset === 'density') { const t = rows[0], sp = rows[2], dt = P.radius ? (t.n / (Math.PI * P.radius[0] ** 2)) : NaN, ds = sp.n / (Math.PI * P.radius[2] ** 2); asksNote.innerHTML = '<b>Reading the table.</b> A point is core when its k-th nearest point (itself the first) is within eps, so "the distance to the k-th point" is the eps a group asks for. The tight group is happy at eps ' + fa(t.p90, 2) + '; the sparse group needs about ' + fa(sp.p90, 2) + ', ' + fa(sp.p90 / t.p90, 0) + ' times more. But the tight and the medium group are only <b>' + fa(gap(D.X, D.y, 0, 1)) + '</b> apart, so above that eps they become one cluster. In 2-D the distance falls like 1 / √density: the density ratio ' + fa(dt / ds, 0) + ' predicts a ratio of √' + fa(dt / ds, 0) + ' = ' + fa(Math.sqrt(dt / ds), 1) + ' between the medians, and the table shows ' + fa(sp.median / t.median, 1) + '.'; }
    else asksNote.innerHTML = '<b>Reading the table.</b> Both moons have the same density, so one eps (about ' + fa(rows[0].p90, 2) + ' or a little more) suits both. The noise points ask for much more: they are isolated, so they stay noise until eps is large.';
  }
  function paintWhere() {
    whereWrap.textContent = ''; const P = P0(), cell = (r, cont) => { const q = cont.groups[r]; return { html: q.top < 0 ? 'all noise' : Math.round(100 * q.share) + '% in cluster ' + (q.top + 1) + (q.also.length ? ' <b>(also holds the ' + q.also.map((a) => P.short[a]).join(', ') + ')</b>' : '') + (q.noise >= 0.05 ? '; ' + Math.round(100 * q.noise) + '% noise' : '') }; };
    const rows = P.groups.map((nm, g) => [{ html: '<span class="vd-sw" style="background:' + CLU.cssVar(g) + '"></span>' + nm + ' (' + CLU.n(DB.cont.gsize[g]) + ')' }, cell(g, DB.cont), cell(g, HD.cont), cell(g, KM.cont)]);
    const nz = DB.cont.G; rows.push([{ html: '<span class="vd-sw" style="background:var(--muted)"></span>uniform noise (' + DB.cont.gsize[nz] + ')' }, Math.round(100 * DB.cont.tab[nz][DB.cont.C] / Math.max(1, DB.cont.gsize[nz])) + '% called noise', Math.round(100 * HD.cont.tab[nz][HD.cont.C] / Math.max(1, HD.cont.gsize[nz])) + '% called noise', '0% (K-means has no noise)']);
    EVU.table(whereWrap, ['True group (points)', 'DBSCAN', 'HDBSCAN', 'K-means'], rows, { cls: 'compact', caption: 'Where the points of each true group went' });
    whereWrap.append(h('p', { class: 'note', style: { marginTop: '8px' }, html: 'A group is found cleanly when at least 75% of it sits in one cluster, that cluster is at least 75% that group, and no other group shares it. Some uniform noise points fall inside a group, where nothing can tell them apart, so even a method that knows the groups cannot reach an ARI of 1.00 (about 0.95 here).' }));
  }
  function paintPick() {
    if (picked < 0 || !D || !DB) { pickNote.textContent = 'Click a point in the DBSCAN panel, or pick one:'; return; }
    const i = picked, g = D.y[i], nm = g < 0 ? 'a noise point' : 'a point of the ' + P0().groups[g], cnt = DB.neighbourCounts[i], role = DB.isCore[i] ? 'core' : DB.labels[i] < 0 ? 'noise' : 'border';
    pickNote.innerHTML = '<b>' + nm.charAt(0).toUpperCase() + nm.slice(1) + '.</b> DBSCAN: <b>' + cnt + '</b> points lie within eps ' + fa(eps) + ' (itself included); ' + ms + ' are needed, so it is <b>' + role + '</b>. HDBSCAN: its core distance is <b>' + fa(HD.coreDistances[i], 3) + '</b> (the distance to its ' + HD.minSamples + 'th point)' + (HD.labels[i] < 0 ? ' and it is noise.' : ', membership probability ' + fa(HD.probabilities[i]) + '.');
  }
  function pickFrom(g) {
    const idx = []; for (let i = 0; i < D.n; i++) if (D.y[i] === g) idx.push(i); if (!idx.length) return;
    let mx = 0, my = 0; idx.forEach((i) => { mx += D.X[i][0]; my += D.X[i][1]; }); mx /= idx.length; my /= idx.length;
    let best = idx[0], bd = Infinity; idx.forEach((i) => { const d = (D.X[i][0] - mx) ** 2 + (D.X[i][1] - my) ** 2; if (d < bd) { bd = d; best = i; } }); picked = best; paint();
  }
  function paintLesson() {
    if (preset === 'density') lesson.innerHTML = '<h3>Why one eps cannot serve a dense and a sparse group</h3><p>A point is core when its <b>k-th nearest point</b> (itself the first) is within eps. In 1-D, with density ρ points per unit length, the expected distance to the k-th other point on either side is about <b>(k − 1) / (2ρ)</b>: ten times the density, a tenth of the distance. In 2-D it falls like 1/√ρ. So the eps that suits the tight group is far too small for the sparse group, and the eps that suits the sparse group is larger than the gap between the two dense groups.</p><p><b>What HDBSCAN does instead.</b> It does not pick one eps. It builds the whole hierarchy of clusters for every eps at once, measures how long each cluster lasts as the density threshold rises (its stability), and keeps the clusters that last longest. A tight cluster and a sparse cluster each live at their own density, so both can be kept.</p>';
    else lesson.innerHTML = '<h3>When one eps is enough</h3><p>Both moons have the same density, so one eps (and a min_samples) describes both, and DBSCAN follows the curves that K-means cuts across. The same eps would fail on the three-density data. Switch the data set to see the difference.</p>';
  }

  /* ----- drawing ----- */
  function colours(r) { return recolour(r.labels, r.colour); }
  C.truth.plot.draw = (p) => { if (!D) return; p.axes({ grid: true, xlabel: 'feature 1', ylabel: 'feature 2' }); DEN.scatter(p, D.X, D.y, { r: rad(), ring: picked >= 0 ? picked : null }); };
  C.db.plot.draw = (p) => {
    if (!D || !DB) return; p.axes({ grid: true, xlabel: 'feature 1', ylabel: 'feature 2' }); DEN.scatter(p, D.X, colours(DB), { r: rad() });
    if (picked >= 0) { DEN.epsCircle(p, D.X[picked], eps, { color: p.col.ink, w: 2 }); p.ring(D.X[picked][0], D.X[picked][1], 8, { color: p.col.ink, w: 2.2 }); }
  };
  C.hd.plot.draw = (p) => { if (!D || !HD) return; p.axes({ grid: true, xlabel: 'feature 1', ylabel: 'feature 2' }); DEN.probScatter(p, D.X, colours(HD), HD.probabilities, { rMin: zoom === 'dense' ? 3.5 : 2.4, rMax: zoom === 'dense' ? 8 : 5.6, ring: picked >= 0 ? picked : null }); };
  C.km.plot.draw = (p) => { if (!D || !KM) return; p.axes({ grid: true, xlabel: 'feature 1', ylabel: 'feature 2' }); DEN.scatter(p, D.X, recolour(KM.labels, KM.colour), { r: rad(), ring: picked >= 0 ? picked : null }); KM.centers.forEach((c, k) => p.dot(c[0], c[1], { shape: 'star', r: 9, fill: CLU.cls(KM.colour[k]).color, stroke: p.col.ink, lw: 2 })); };
  C.db.plot.on('down', (e) => { const i = DEN.nearest(C.db.plot, D.X, e.px, e.py, 16); if (i >= 0) { picked = i; paint(); } return false; });
  curveCard.plot.draw = (p) => {
    if (!CV || !HD) return; const col = p.col, P = P0(); p.xlim = [0, P.epsMax]; p.ylim = [0, 1.02]; p._layout();
    p.axes({ grid: true, xlabel: 'eps', ylabel: 'ARI (solid) and noise share (dashed)', xfmt: (v) => fa(v, 2), yfmt: (v) => fa(v, 1) });
    p.clip(() => {
      p.line(CV.grid.map((e, i) => [e, CV.noise[i]]), { color: col.muted, w: 2, dash: [6, 5] });
      p.line(CV.grid.map((e, i) => [e, Math.max(0, CV.ari[i])]), { color: col.c[0], w: 3 });
      p.seg(0, HD.ari, P.epsMax, HD.ari, { color: col.c[1], w: 2.2, dash: [8, 5] }); p.seg(0, KM.ari, P.epsMax, KM.ari, { color: col.c[3], w: 2.2, dash: [2, 4] });
    });
    p.text(P.epsMax, HD.ari, 'HDBSCAN ' + fa(HD.ari), { align: 'right', dy: -10, size: 12, weight: 700, halo: true, color: col.c[1] }); p.text(P.epsMax, KM.ari, 'K-means ' + fa(KM.ari), { align: 'right', dy: 12, size: 12, weight: 700, halo: true, color: col.ink2 });
    p.dot(CV.best.eps, CV.best.ari, { r: 6, fill: col.surface, stroke: col.ink, lw: 2.2 }); const rightSide = CV.best.eps > 0.45 * P.epsMax; p.text(CV.best.eps, CV.best.ari, 'best DBSCAN ' + fa(CV.best.ari) + ' at eps ' + fa(CV.best.eps), { dx: rightSide ? -10 : 10, align: rightSide ? 'right' : 'left', dy: -12, size: 12, weight: 700, halo: true, color: col.ink });
    p.seg(eps, 0, eps, 1.02, { color: col.c[1], w: 2.2 }); p.dot(eps, Math.max(0, DB.ari), { r: 5.5, fill: col.c[1], stroke: col.surface, lw: 2 }); p.text(eps, 0, 'eps ' + fa(eps), { dx: 6, dy: -12, size: 12, weight: 700, halo: true, color: col.c[1] });
  };
  const setEpsFrom = (e) => { const P = P0(), v = Math.max(0.02, Math.min(P.epsMax, Math.round(e.x / GRID_STEP) * GRID_STEP)); eps = +v.toFixed(2); epsS.set(eps); compute(true); };
  curveCard.plot.on('down', (e) => { setEpsFrom(e); return true; }).on('move', (e) => setEpsFrom(e));
  curveCard.plot.canvas.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' || ev.key === 'ArrowUp' ? 1 : ev.key === 'ArrowLeft' || ev.key === 'ArrowDown' ? -1 : 0; if (!d) return; const P = P0(); eps = +Math.max(0.02, Math.min(P.epsMax, eps + d * GRID_STEP * (ev.shiftKey ? 10 : 1))).toFixed(2); epsS.set(eps); compute(true); ev.preventDefault(); });
  msCard.plot.draw = (p) => {
    p.xlim = [0, 21]; p.ylim = [0, 1.02]; p._layout(); const col = p.col; p.axes({ grid: true, xlabel: 'min_samples', ylabel: 'share called noise', xticks: [2, 4, 6, 8, 10, 12, 14, 16, 18, 20], yfmt: (v) => fa(v, 1) });
    if (!msDb) return;
    p.clip(() => { p.line(msDb.x.map((x, i) => [x, msDb.v[i]]), { color: col.c[0], w: 3 }); if (msHd) p.line(msHd.x.map((x, i) => [x, msHd.v[i]]), { color: col.c[1], w: 3, dash: [8, 5] }); });
    msDb.x.forEach((x, i) => { if (x === ms) p.dot(x, msDb.v[i], { r: 5.5, fill: col.c[0], stroke: col.surface, lw: 2 }); });
    p.text(20, msDb.v[msDb.v.length - 1], 'DBSCAN, eps ' + fa(eps), { align: 'right', dy: -11, size: 12, weight: 700, halo: true, color: col.c[0] });
    if (msHd) { const hm = sameMs ? mcs : hms; msHd.x.forEach((x, i) => { if (x === hm) p.dot(x, msHd.v[i], { r: 5.5, fill: col.c[1], stroke: col.surface, lw: 2, shape: 'square' }); }); p.text(20, msHd.v[msHd.v.length - 1], 'HDBSCAN, min_cluster_size ' + mcs, { align: 'right', dy: -11, size: 12, weight: 700, halo: true, color: col.c[1] }); }
    else p.text(p.W / 2, p.H / 2, 'fitting HDBSCAN for 20 values…', { px: true, align: 'center', size: 13, halo: true });
  };
  window.addEventListener('themechange', () => { paintLegend(); paintAsks(); paintWhere(); });

  /* ----- noise share against min_samples: DBSCAN at once, HDBSCAN in a time-sliced job ----- */
  let msDb = null, msHd = null, msHdKey = '';
  const startHd = UI.debounce(() => {
    const my = ++msGen; if (msJob) msJob.stop(); const X = D.X, m0 = mcs, s0 = sel, key = msHdKey, out = { x: [], v: [] };
    const gen = function* () { for (let k = 1; k <= 20; k++) { if (my !== msGen) return; out.x.push(k); out.v.push(fitHdbscan(X, m0, Math.min(k, X.length), s0).noiseShare); yield k / 20; } };
    msJob = EVU.job(gen(), { progress: msPg, done() { if (my !== msGen || key !== msHdKey) return; msHd = out; msCard.plot.redraw(); } });
  }, 200);
  function updateMs() {
    const x = [], v = []; for (let k = 2; k <= 20; k++) { x.push(k); v.push(fitDbscan(D.X, eps, k).noiseShare); } msDb = { x, v };
    const key = [preset, n, noise, seed, mcs, sel].join('|'); if (key !== msHdKey) { msHdKey = key; msHd = null; msGen++; if (msJob) msJob.stop(); startHd(); }
    msCard.plot.redraw();
  }

  /* ----- 20-seed check ----- */
  function startCheck() {
    const my = ++checkGen; if (checkJob) checkJob.stop(); chkOut.textContent = ''; const rows = [], P = P0(), pr = preset, nn = n, nz = noise, e0 = eps, m0 = ms, c0 = mcs, h0 = Math.min(sameMs ? mcs : hms, n), s0 = sel, grid = epsGrid(P.epsMax);
    const gen = function* () { for (let s = 1; s <= NSEEDS; s++) { if (my !== checkGen) return; yield (s - 0.5) / NSEEDS; rows.push(onePass(pr, nn, nz, s, m0, e0, c0, h0, s0, grid)); yield s / NSEEDS; } };
    checkJob = EVU.job(gen(), { progress: chkPg, done() { if (my !== checkGen) return; showCheck(rows, pr, e0, m0, c0, h0, s0); } });
  }
  function showCheck(rows, pr, e0, m0, c0, h0, s0) {
    const col = (f) => rows.map(f), mm = (a) => { const s = a.slice().sort((x, y) => x - y); return [s[0], s[(s.length - 1) >> 1], s[s.length - 1]]; }, f = (a) => mm(a).map((v) => fa(v));
    const ge = (a, t) => a.filter((v) => v >= t).length + ' of ' + a.length;
    EVU.table(chkOut, ['Method', 'Lowest', 'Median', 'Highest', 'ARI 0.9 or more'], [
      ['DBSCAN at eps ' + fa(e0) + ', min_samples ' + m0].concat(f(col((r) => r.db))).concat([ge(col((r) => r.db), 0.9)]),
      ['DBSCAN at its best eps for each data set'].concat(f(col((r) => r.best.ari))).concat([ge(col((r) => r.best.ari), 0.9)]),
      ['HDBSCAN, min_cluster_size ' + c0 + ', ' + s0].concat(f(col((r) => r.hd))).concat([ge(col((r) => r.hd), 0.9)]),
      ['K-means, K = ' + PRESETS[pr].K].concat(f(col((r) => r.km))).concat([ge(col((r) => r.km), 0.9)])], { cls: 'compact', caption: 'ARI over seeds 1 to ' + NSEEDS });
    const be = mm(col((r) => r.best.eps)), hc = col((r) => r.hdClusters);
    chkOut.append(h('p', { class: 'note', style: { marginTop: '8px' }, html: 'The best eps differs from data set to data set: ' + fa(be[0]) + ' to ' + fa(be[2]) + ' (median ' + fa(be[1]) + '). HDBSCAN found the true number of groups (' + PRESETS[pr].K + ') in ' + hc.filter((v) => v === PRESETS[pr].K).length + ' of ' + NSEEDS + ' data sets. ' + NSEEDS + ' data sets with ' + n + ' points and ' + Math.round(noise * 100) + '% noise, one fit each; K-means uses ' + KM_STARTS + ' starts.' }));
  }

  /* ----- start ----- */
  newData();
})();
