/* Delivery hotspots on the California map: DBSCAN with eps in kilometres (exact haversine) on the 20,640 block groups, the K-means hubs of the class run
 * (or a fresh fit), the HDBSCAN class maps (scikit-learn, min_cluster_size 30, 100, 300), and what each one answers. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const CLASS_EPS = [1, 2, 3, 4, 5, 7, 10], MS_CLASS = 10, PINNED_K = [5, 10, 20], HUB_KM = 25, FAR_KM = 50, SERVE_KM = 5;
  const G = { LL: null, XY: null, HH: null, n: 0 };
  function geo() {
    if (!G.LL) { G.LL = ML.californiaLatLon(); G.XY = ML.californiaKm(); G.HH = ML.california().households; G.n = G.LL.length; }
    return G;
  }
  function runDbscan(eps, ms) { return ML.dbscan(geo().LL, { eps, minSamples: ms, metric: 'haversine' }); }
  /** clusters, noise and the five largest of any labelling */
  function summary(labels) {
    const top = ML.topClusters(labels, 5); let nn = 0, nc = 0;
    for (let i = 0; i < labels.length; i++) { if (labels[i] < 0) nn++; else if (labels[i] + 1 > nc) nc = labels[i] + 1; }
    return { nClusters: nc, nNoise: nn, noiseShare: nn / labels.length, top, sizes: top.map((t) => t.size) };
  }
  /** the labels as they are coloured: the five largest clusters get colours 0..4, every other cluster the same colour (6), noise -1; or every cluster its own number */
  function displayLabels(labels, top, every) {
    const rank = new Map(top.map((t, i) => [t.cluster, i])), out = new Array(labels.length);
    for (let i = 0; i < labels.length; i++) { const l = labels[i]; out[i] = l < 0 ? -1 : every ? l : rank.has(l) ? rank.get(l) : 6; }
    return out;
  }
  /** the member of a cluster closest to the middle of its points (a good place for a number on the map) */
  function labelSpot(XY, labels, c) {
    let mx = 0, my = 0, m = 0; for (let i = 0; i < labels.length; i++) if (labels[i] === c) { mx += XY[i][0]; my += XY[i][1]; m++; }
    if (!m) return -1; mx /= m; my /= m; let best = -1, bd = Infinity;
    for (let i = 0; i < labels.length; i++) if (labels[i] === c) { const d = (XY[i][0] - mx) ** 2 + (XY[i][1] - my) ** 2; if (d < bd) { bd = d; best = i; } }
    return best;
  }
  let ctr = null;
  function centreLonLat() { if (!ctr) { const c = ML.california(); let a = 0, b = 0; for (let i = 0; i < c.n; i++) { a += c.lon[i]; b += c.lat[i]; } ctr = [a / c.n, b / c.n]; } return ctr; }
  /** K-means hubs of the class run for K = 5, 10, 20 (scikit-learn, 10 starts, seed 0, on the flat km map) */
  function classHubs(K) { const centers = ML.pinnedHubs(K); return { K, source: 'class', centers, labels: ML.kmeansPredict(centers, geo().XY).labels }; }
  /** hub statistics with exact great-circle distances (the hub is the spherical centroid of its block groups), and the same on the flat fitting map */
  function hubStats(fit) {
    const g = geo(), s = ML.hubSharesGeo(g.LL, fit.labels, { weights: g.HH, thresholds: [HUB_KM, FAR_KM] }), p = ML.hubShares(g.XY, fit.centers, { labels: fit.labels, weights: g.HH, thresholds: [HUB_KM, FAR_KM] });
    const hubKm = ML.toKm(s.hubs.map((q) => q[0]), s.hubs.map((q) => q[1]), { centre: centreLonLat() });
    return { dist: s.dist, hubs: s.hubs, hubKm, over25: s.share[0], over50: s.share[1], over25w: s.shareWeighted[0], over50w: s.shareWeighted[1], plane25: p.share[0], plane50: p.share[1], plane25w: p.shareWeighted[0] };
  }
  /** the 2 x 2 table: within or beyond 25 km of the hub, in a cluster or noise */
  function crossTab(dist, labels) {
    const t = { nearIn: 0, nearNoise: 0, farIn: 0, farNoise: 0 };
    for (let i = 0; i < labels.length; i++) { const far = dist[i] > HUB_KM, noise = labels[i] < 0; if (far) { if (noise) t.farNoise++; else t.farIn++; } else if (noise) t.nearNoise++; else t.nearIn++; }
    return t;
  }
  /** one decimal, ties to even (6.25 becomes 6.2, as Python prints it, so the page agrees with the slides) */
  function pct1(x) {
    if (x == null || !isFinite(x)) return '–'; const t = x * 1000, f = Math.floor(t + 1e-9), r = Math.abs(t - f - 0.5) < 1e-9 ? (f % 2 === 0 ? f : f + 1) : Math.round(t); return (r / 10).toFixed(1) + '%';
  }
  const API = { CLASS_EPS, MS_CLASS, PINNED_K, HUB_KM, FAR_KM, geo, runDbscan, summary, displayLabels, labelSpot, classHubs, hubStats, crossTab, centreLonLat, pct1 };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('clustering-density/geo-hotspots');
  const h = UI.h, g = geo(), N = g.n, XY = g.XY, LL = g.LL, HH = g.HH, CAL = ML.california();
  const HD_NAMES = { 30: 'geo_hdbscan_mcs30_eom', 100: 'geo_hdbscan_mcs100_eom', 300: 'geo_hdbscan_mcs300_eom' };
  let eps = 5, ms = 10, view = 'dbscan', mcs = 100, K = 10, hubSource = 'class', kSeed = 0, zoom = 'state', showHubs = false, showRings = false, outline = true, every = false, picked = -1;
  let DB = null, KM = null, KMstats = null, kmJob = null, kmGen = 0, kmBusy = false, classRows = null, extGen = 0, extTimer = 0, SS = null;
  const hdCache = {}, extCache = new Map();

  const nf = (v) => CLU.n(v), km0 = (v) => (v != null && isFinite(v) ? nf(v) + ' km' : '…');
  const hdLabels = (m) => hdCache[m] || (hdCache[m] = ML.pinnedLabels(HD_NAMES[m]));
  const classLabels = () => (view === 'hdbscan' ? hdLabels(mcs) : DB.labels);
  const VIEWS = {
    state: { name: 'The whole state', box: null },
    la: { name: 'Los Angeles basin and Inland Empire', box: [33.2, 35.0, -119.2, -116.4] },
    bay: { name: 'San Francisco Bay Area', box: [36.6, 38.8, -123.2, -121.0] },
    sd: { name: 'San Diego', box: [32.5, 33.6, -117.6, -116.3] },
    sac: { name: 'Sacramento and the northern Central Valley', box: [38.0, 39.8, -122.4, -120.0] },
  };
  const ALLBOX = (function () {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of XY) { if (p[0] < x0) x0 = p[0]; if (p[0] > x1) x1 = p[0]; if (p[1] < y0) y0 = p[1]; if (p[1] > y1) y1 = p[1]; }
    const px = (x1 - x0) * 0.03, py = (y1 - y0) * 0.03; return { xlim: [x0 - px, x1 + px], ylim: [y0 - py, y1 + py] };
  })();
  function viewBox() {
    const v = VIEWS[zoom]; if (!v.box) return ALLBOX;
    const c = ML.toKm([v.box[0], v.box[1]], [v.box[2], v.box[3]], { centre: centreLonLat() }); return { xlim: [c[0][0], c[1][0]], ylim: [c[0][1], c[1][1]] };
  }
  function starSwatch(color) {
    const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); s.setAttribute('viewBox', '0 0 14 14'); s.setAttribute('aria-hidden', 'true');
    let d = ''; for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, r = i % 2 ? 2.8 : 6.2; d += (i ? 'L' : 'M') + (7 + r * Math.cos(a)).toFixed(2) + ' ' + (7 + r * Math.sin(a)).toFixed(2); }
    const p = document.createElementNS('http://www.w3.org/2000/svg', 'path'); p.setAttribute('d', d + 'Z'); p.setAttribute('fill', color); p.setAttribute('stroke', 'var(--ink)'); p.setAttribute('stroke-width', '1'); s.append(p); return s;
  }

  document.head.append(h('style', { text: '.geo-sw { display: inline-block; width: 12px; height: 12px; border-radius: 50%; vertical-align: -1px; margin-right: 6px; border: 1px solid var(--surface); } .geo-cap { margin: 8px 6px 0; } .geo-row button.btn { padding: 4px 9px; font-size: 13px; } .geo-row tr.on td { background: var(--mid); font-weight: 700; } .geo-warn { color: var(--warn); font-weight: 700; } .geo-lesson b { color: var(--ink); } .geo-leg { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 13px; color: var(--ink2); margin: 8px 6px 0; } .geo-leg span { display: inline-flex; align-items: center; gap: 6px; } .geo-leg svg { width: 14px; height: 14px; flex: none; } .geo-side .ctl label.check { justify-content: flex-start; } .geo-nw table.t td, .geo-nw table.t th { white-space: nowrap; }' }));
  stage.classList.add('geo-stage'); side.classList.add('geo-side');

  /* ----- predict ----- */
  const preFit = classHubs(10), preStats = hubStats(preFit);
  const box = UI.predict(side, {
    title: 'Predict first', q: 'A start-up puts <b>10 K-means hubs</b> on the 20,640 California block groups. What share of block groups lie <b>within 25 km</b> of their own hub?',
    options: ['About 20%', 'About 45%', 'About 70%', 'About 95%'], answer: 1, reveal: 'Press a button to see the answer.',
    onReveal() {
      hubSource = 'class'; K = 10; kS.set(10); srcSeg.set('class'); setView('kmeans');
      box.querySelector('.reveal').innerHTML = '<b>About 45%.</b> With the class hubs, <b>' + pct1(1 - preStats.plane25) + '</b> are within 25 km measured on the flat map the K-means was fitted on, and <b>' + pct1(1 - preStats.over25) + '</b> with great-circle distances (this page uses these). So <b>' + pct1(preStats.over25) + '</b> are farther than 25 km from a hub. Ten centres cannot cover a state where the Los Angeles basin alone is over 100 km wide, and K-means has no noise: every empty-desert block group is still given a hub, far away.';
    },
  });

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'What the map shows');
  const viewSeg = UI.seg(c1, { label: 'Colour the block groups by', value: view, options: [{ value: 'dbscan', label: 'DBSCAN' }, { value: 'hdbscan', label: 'HDBSCAN (class)' }, { value: 'kmeans', label: 'K-means hubs' }], onChange(v) { setView(v); } });
  const mcsSeg = UI.seg(c1, { label: 'HDBSCAN min_cluster_size (min_samples the same)', value: String(mcs), options: [{ value: '30', label: '30' }, { value: '100', label: '100' }, { value: '300', label: '300' }], onChange(v) { mcs = +v; recompute(); }, help: 'scikit-learn labels of the class run, selection "eom", haversine. Fitting 20,640 points takes about 10 s, so they are not refitted in your browser.' });
  const c2 = UI.panel(side, 'DBSCAN (exact haversine, in km)');
  const epsS = UI.slider(c2, { label: 'eps (km)', min: 1, max: 20, step: 0.5, value: eps, fmt: (v) => (+v).toFixed(1) + ' km', help: 'The radius of a neighbourhood. A delivery hub serves about ' + SERVE_KM + ' km.', onInput(v) { eps = v; dbChanged(); } });
  const msS = UI.slider(c2, { label: 'min_samples', min: 3, max: 30, step: 1, value: ms, fmt: (v) => String(Math.round(v)), help: 'Block groups needed inside eps; the block group itself counts.', onInput(v) { ms = Math.round(v); dbChanged(); } });
  UI.buttons(c2, [{ id: 'biz', label: 'Business radius: 5 km', onClick() { setDb(5, 10); } }, { id: 'knee', label: 'The knee: 10 km', onClick() { setDb(10, 10); } }]);
  const c5 = UI.panel(side, 'At these settings');
  const Rd = UI.read(c5, [{ id: 'run', label: 'Clustering shown' }, { id: 'nc', label: 'Clusters' }, { id: 'noise', label: 'Noise (in no cluster)' }, { id: 'big', label: 'Largest cluster' }, { id: 'ns', label: 'Its extent north to south' }, { id: 'ew', label: 'Its extent east to west' }, { id: 'lg', label: 'Longest distance inside it' }, { id: 'match', label: 'Equals the class table?' }]);
  const c3 = UI.panel(side, 'K-means hubs');
  const kS = UI.slider(c3, { label: 'Hubs K', min: 5, max: 30, step: 1, value: K, fmt: (v) => String(Math.round(v)), onInput(v) { K = Math.round(v); kSoon(); } });
  const srcSeg = UI.seg(c3, { label: 'Hubs from', value: hubSource, options: [{ value: 'class', label: 'Class run' }, { value: 'fresh', label: 'Fresh fit' }], onChange(v) { hubSource = v; startKm(); }, help: 'The class run exists for K = 5, 10 and 20. A fresh fit is K-means with 10 starts in your browser.' });
  UI.buttons(c3, [{ id: 'another', label: 'Another random start', onClick() { kSeed += 10; hubSource = 'fresh'; srcSeg.set('fresh'); startKm(); } }]);
  const pgK = UI.progress(c3);
  const Rk = UI.read(c3, [{ id: 'hubs', label: 'Hubs' }, { id: 'in25', label: 'Within 25 km of a hub' }, { id: 'o25', label: 'More than 25 km from a hub' }, { id: 'o50', label: 'More than 50 km from a hub' }, { id: 'pl', label: 'Flat fitting map: more than 25 km' }]);
  const kNote = UI.note(c3, '');
  const c4 = UI.panel(side, 'Map options');
  UI.select(c4, { label: 'Look at', value: zoom, options: Object.keys(VIEWS).map((k) => ({ value: k, label: VIEWS[k].name })), onChange(v) { zoom = v; M.plot.redraw(); } });
  UI.check(c4, { label: 'Show the hubs on the map', value: showHubs, onChange(v) { showHubs = v; buildLegend(); M.plot.redraw(); } });
  UI.check(c4, { label: 'Draw a 25 km circle around each hub', value: showRings, help: 'A circle on the flat map: about 25 km, a few per cent off the great-circle distance.', onChange(v) { showRings = v; M.plot.redraw(); } });
  UI.check(c4, { label: 'Outline the largest cluster', value: outline, onChange(v) { outline = v; M.plot.redraw(); } });
  UI.check(c4, { label: 'Give every cluster its own colour', value: every, help: 'Colours repeat after 8, so neighbours can look alike. Off: the five largest in colour, all other clusters in one colour.', onChange(v) { every = v; paint(); } });

  /* ----- stage ----- */
  const M = UI.plotCard(stage, 'California block groups', { equal: true, interactive: true, aspectFn: (w) => (w < 560 ? 0.88 : 1.04), margin: { l: 46, r: 8, t: 8, b: 30 }, label: 'Map of the 20,640 California block groups' });
  M.plot.canvas.style.touchAction = 'pan-y'; // the map is tall: a finger must still scroll the page
  const mapTitle = M.card.querySelector('h3'), legendBox = h('div'), callout = h('p', { class: 'note callout geo-cap' }), inspect = h('p', { class: 'note geo-cap', text: 'Click or tap a block group to inspect it.' });
  M.card.append(legendBox, callout, inspect);
  const lessonRow = h('div', { class: 'row' }); stage.append(lessonRow);
  const topCard = EVU.card(lessonRow, 'The five largest clusters (numbers match the map)'), topWrap = h('div', { class: 'geo-nw' }); topCard.append(topWrap);
  const xCard = EVU.card(lessonRow, 'Hubs and DBSCAN answer different questions'), xWrap = h('div'); xCard.append(xWrap);
  const clsCard = EVU.card(stage, 'The class table: DBSCAN with min_samples ' + MS_CLASS + ' (click an eps to see it on the map)'); clsCard.classList.add('geo-row');
  const clsWrap = h('div', { class: 'geo-nw' }); clsCard.append(clsWrap); const pgC = UI.progress(clsCard);
  UI.note(clsCard, 'Computed in your browser with exact haversine distances: every row equals the scikit-learn run of the class. "Longest" is the largest great-circle distance between two block groups of the largest cluster.');
  stage.append(h('section', { class: 'card panel geo-lesson' }, h('h3', { text: 'Why hubs and DBSCAN disagree' }), h('p', { class: 'note', html: 'K-means answers <b>where do I put K centres?</b> It minimises squared distance, gives every block group to a hub and has no noise. DBSCAN answers <b>where is it dense?</b> It needs no K, calls thin places noise, and can follow a chain of dense neighbourhoods for 200 km. A delivery start-up needs both: DBSCAN to find the dense areas worth serving, hubs placed inside them, and a radius that comes from the business (about ' + SERVE_KM + ' km), not from the data.' })));

  /* ----- state changes ----- */
  function setView(v) {
    view = v; viewSeg.set(v); mcsSeg.el.style.display = v === 'hdbscan' ? '' : 'none'; recompute();
  }
  function dbChanged() { if (view === 'hdbscan') { view = 'dbscan'; viewSeg.set('dbscan'); mcsSeg.el.style.display = 'none'; } schedule(); }
  function setDb(e, m) { eps = e; ms = m; epsS.set(e); msS.set(m); view = 'dbscan'; viewSeg.set('dbscan'); mcsSeg.el.style.display = 'none'; recompute(); }
  const schedule = UI.throttle(() => recompute()), kSoon = UI.debounce(() => startKm(), 140);
  function recompute() {
    if (!DB || DB.eps !== eps || DB.ms !== ms) { const res = runDbscan(eps, ms); DB = Object.assign(res, { eps, ms }); }
    SS = summary(classLabels()); paint(); scheduleExt();
  }
  const curKey = () => (view === 'hdbscan' ? 'hd' + mcs : 'db' + eps + ':' + ms);
  function extFor(labels, c) {
    const k = curKey() + ':' + c; let e = extCache.get(k); if (!e) { e = ML.clusterExtentKm(LL, labels, c); extCache.set(k, e); if (extCache.size > 80) extCache.delete(extCache.keys().next().value); } return e;
  }
  const extNow = () => SS.top.map((t) => extCache.get(curKey() + ':' + t.cluster) || null);
  function scheduleExt() {
    const my = ++extGen; clearTimeout(extTimer); if (!SS.top.length || extNow().every((e) => e)) return;
    extTimer = setTimeout(() => { if (my !== extGen) return; const labels = classLabels(); SS.top.forEach((t) => extFor(labels, t.cluster)); renderExt(); }, 150);
  }
  function effSource() { return hubSource === 'class' && PINNED_K.includes(K) ? 'class' : 'fresh'; }
  function startKm() {
    const my = ++kmGen; if (kmJob) kmJob.stop(); kmJob = null;
    if (effSource() === 'class') { KM = classHubs(K); KMstats = hubStats(KM); kmBusy = false; pgK.set(0); paint(); return; }
    kmBusy = true; let best = null; const base = kSeed;
    const gen = function* () { for (let s = 0; s < 10; s++) { const r = ML.kmeans(XY, K, { nInit: 1, seed: base + s + 1 }); if (!best || r.inertia < best.inertia) best = r; yield (s + 1) / 10; } };
    kmJob = EVU.job(gen(), { progress: pgK, done() { if (my !== kmGen) return; KM = { K, source: 'fresh', start: base / 10 + 1, centers: best.centers, labels: best.labels, inertia: best.inertia }; KMstats = hubStats(KM); kmBusy = false; paint(); } });
    paintHubs();
  }

  /* ----- painting ----- */
  function paint() {
    if (!DB) return;
    mapTitle.textContent = 'California block groups: ' + (view === 'kmeans' ? 'nearest of ' + K + ' K-means hubs' : view === 'hdbscan' ? 'HDBSCAN, min_cluster_size ' + mcs + ' (class run)' : 'DBSCAN, eps ' + (+eps).toFixed(1) + ' km, min_samples ' + ms);
    Rd.set('run', view === 'hdbscan' ? 'HDBSCAN ' + mcs + ' (class)' : 'DBSCAN ' + (+eps).toFixed(1) + ' km, ' + ms); Rd.set('nc', nf(SS.nClusters));
    Rd.set('noise', nf(SS.nNoise) + ' (' + pct1(SS.noiseShare) + ')', SS.noiseShare > 0.25 ? 'warn' : '');
    const big = SS.top[0]; Rd.set('big', big ? nf(big.size) + ' (' + pct1(big.size / N) + ' of all)' : '–');
    const m = matchClass(); Rd.set('match', m == null ? '–' : m ? 'yes' : 'no', m ? 'good' : m === false ? 'bad' : '');
    renderExt(); paintHubs(); buildLegend(); paintCross(); paintClassTable();
    M.plot.setLabel('Map of the 20,640 California block groups. ' + (view === 'kmeans' ? K + ' K-means hubs' : view === 'hdbscan' ? 'HDBSCAN class run, min_cluster_size ' + mcs : 'DBSCAN, eps ' + eps + ' km, min_samples ' + ms) + ': ' + SS.nClusters + ' clusters, ' + pct1(SS.noiseShare) + ' noise, five largest ' + SS.sizes.join(', ') + '.');
    M.plot.redraw(); paintInspect();
  }
  function renderExt() {
    const ext = extNow(), e = ext[0];
    Rd.set('ns', e ? km0(e.northSouthKm) : '…'); Rd.set('ew', e ? km0(e.eastWestKm) : '…'); Rd.set('lg', e ? km0(e.longestKm) : '…', e && e.longestKm > 100 ? 'warn' : '');
    paintTop(ext); callout.innerHTML = story(e);
  }
  function story(e) {
    if (!SS.top.length) return '<b>No clusters.</b> Every block group is noise at these settings: eps is too small, or min_samples too large, for the density of this data.';
    const b = SS.top[0], who = view === 'hdbscan' ? 'HDBSCAN (class run)' : 'DBSCAN';
    let t = '<b>' + who + ':</b> ' + SS.nClusters + ' clusters and ' + pct1(SS.noiseShare) + ' noise. The largest cluster holds <b>' + nf(b.size) + '</b> block groups, ' + pct1(b.size / Math.max(1, N - SS.nNoise)) + ' of those that are in a cluster.';
    if (e) t += ' It spans <b>' + km0(e.northSouthKm) + '</b> north to south and <b>' + km0(e.eastWestKm) + '</b> east to west (longest distance ' + km0(e.longestKm) + '). ' + (e.longestKm > 100 ? '<span class="geo-warn">That is chaining:</span> dense neighbourhoods link one after the other into a cluster far wider than the ' + SERVE_KM + ' km a hub serves.' : 'A hub serves about ' + SERVE_KM + ' km, so a cluster this wide still needs more than one hub.');
    else t += ' Measuring its extent…';
    return t;
  }
  function matchClass() {
    if (view === 'hdbscan' || ms !== MS_CLASS || !CLASS_EPS.includes(eps)) return null; if (!classRows) return null;
    const r = classRows.find((x) => x.eps === eps); return !!r && r.nClusters === SS.nClusters && r.nNoise === SS.nNoise && r.sizes.join() === SS.sizes.join();
  }
  function paintHubs() {
    if (!KM || !KMstats) { Rk.set('hubs', kmBusy ? 'fitting…' : '–'); ['in25', 'o25', 'o50', 'pl'].forEach((id) => Rk.set(id, '–')); kNote.innerHTML = kmBusy ? 'Fitting ' + K + ' hubs: 10 starts of K-means on the flat map…' : ''; return; }
    const s = KMstats, fresh = KM.source === 'fresh';
    Rk.set('hubs', kmBusy ? 'fitting a new set…' : fresh ? KM.K + ', fresh fit' + (PINNED_K.includes(KM.K) ? '' : ' (no class run)') : KM.K + ', class run');
    Rk.set('in25', pct1(1 - s.over25)); Rk.set('o25', pct1(s.over25) + ' (households ' + pct1(s.over25w) + ')', 'warn'); Rk.set('o50', pct1(s.over50) + ' (households ' + pct1(s.over50w) + ')', 'warn'); Rk.set('pl', pct1(s.plane25) + ' (50 km: ' + pct1(s.plane50) + ')');
    let t = 'Distances are great-circle: the hub is the spherical centre of its block groups. Brackets weight each block group by its households.';
    if (fresh && KM.K === 10) { const cs = hubStats(classHubs(10)); t += ' <b>Fresh fit:</b> K-means finds a local optimum, so another start can differ. Over 20 tries at K = 10, a fresh fit left 52% to 64% beyond 25 km (the class run: ' + pct1(cs.over25) + '), and 15 of the 20 reached a lower K-means inertia than the class run. Which optimum you see is luck.'; }
    else if (fresh) t += ' <b>Fresh fit:</b> K-means finds a local optimum, so another start can give other hubs and other shares.';
    else t += ' The class run: ' + pct1(s.plane25) + ' beyond 25 km on the flat fitting map is the number in the slides, ' + pct1(s.over25) + ' with great-circle distances.';
    kNote.innerHTML = t;
  }
  function buildLegend() {
    legendBox.textContent = ''; const col = UI.colors(), box2 = h('div', { class: 'geo-leg' }), add = (sw, text) => box2.append(h('span', null, sw, text));
    if (view === 'kmeans') { add(UI.legendSwatch('circle', col.c[0]), 'block group, coloured by its nearest hub'); add(starSwatch(col.c[0]), 'hub'); add(UI.legendSwatch('circle', col.muted), 'pale: more than 25 km from its hub'); }
    else {
      const nTop = Math.min(5, SS.top.length);
      if (every) add(UI.legendSwatch('circle', col.c[0]), 'cluster (colours repeat after 8)');
      else { for (let i = 0; i < nTop; i++) add(UI.legendSwatch('circle', col.c[i]), i === 0 ? '1 = largest' : String(i + 1)); if (SS.nClusters > nTop) add(UI.legendSwatch('circle', col.c[6]), 'other clusters (' + (SS.nClusters - nTop) + ')'); }
      add(UI.legendSwatch('cross', col.muted), 'noise'); if (showHubs) add(starSwatch(col.ink), 'K-means hub');
    }
    legendBox.append(box2);
  }
  function paintTop(ext) {
    ext = ext || extNow(); topWrap.textContent = '';
    if (!SS.top.length) { topWrap.append(h('p', { class: 'note', text: 'There are no clusters at these settings.' })); return; }
    const rows = SS.top.map((t, i) => { const e = ext[i]; return [{ html: '<span class="geo-sw" style="background:' + CLU.cssVar(every ? t.cluster : i) + '"></span><b>' + (i + 1) + '</b>' }, nf(t.size), pct1(t.size / N), e ? km0(e.northSouthKm) : '…', e ? km0(e.eastWestKm) : '…', e ? km0(e.longestKm) : '…']; });
    EVU.table(topWrap, ['Cluster', 'Block groups', 'Share of all', 'North-south', 'East-west', 'Longest'], rows, { cls: 'compact', caption: 'The five largest clusters' });
    topWrap.append(h('p', { class: 'note', style: { marginTop: '8px' }, html: (every ? 'With every cluster in its own colour the numbers 1 to 5 are written on the map only for the five largest in the colour-by-size view. ' : 'The number is also written on the map, so the table does not depend on colour. ') + 'North-south and east-west are great-circle widths; "Longest" is the largest distance between two of the cluster\'s block groups.' }));
  }
  function paintCross() {
    xWrap.textContent = '';
    if (!KM || !KMstats) { xWrap.append(h('p', { class: 'note', text: kmBusy ? 'Fitting the hubs…' : 'Fit the hubs to see this table.' })); return; }
    const labels = classLabels(), t = crossTab(KMstats.dist, labels), who = view === 'hdbscan' ? 'HDBSCAN ' + mcs : 'DBSCAN ' + (+eps).toFixed(1) + ' km', cell = (v) => nf(v) + ' (' + pct1(v / N) + ')';
    EVU.table(xWrap, ['Block groups', 'In a cluster', 'Noise', 'All'], [['Within 25 km of a hub', cell(t.nearIn), cell(t.nearNoise), cell(t.nearIn + t.nearNoise)], ['More than 25 km from a hub', cell(t.farIn), cell(t.farNoise), cell(t.farIn + t.farNoise)], ['All', cell(t.nearIn + t.farIn), cell(t.nearNoise + t.farNoise), nf(N)]], { cls: 'compact', caption: 'Distance to the hub against noise' });
    xWrap.append(h('p', { class: 'note', style: { marginTop: '8px' }, html: 'Rows: the ' + KM.K + ' hubs. Columns: ' + who + '. <b>' + pct1(t.farIn / Math.max(1, t.farIn + t.farNoise)) + '</b> of the block groups far from a hub are in a cluster, not noise: they sit in dense clusters wider than ' + HUB_KM + ' km. Being far from a hub and being noise are different things.' }));
  }
  function paintClassTable() {
    clsWrap.textContent = '';
    if (!classRows) { clsWrap.append(h('p', { class: 'note', text: 'Computing the seven runs…' })); return; }
    const rows = classRows.map((r) => [{ html: '<button class="btn" type="button" data-eps="' + r.eps + '" aria-label="Show eps ' + r.eps + ' km on the map">' + r.eps + ' km</button>' }, nf(r.nClusters), pct1(r.noiseShare) + ' (' + nf(r.nNoise) + ')', r.sizes.map(nf).join(', '), km0(r.ext ? r.ext.longestKm : NaN)]);
    const t = EVU.table(clsWrap, ['eps', 'Clusters', 'Noise', 'Five largest clusters', 'Longest in the largest'], rows, { cls: 'compact', caption: 'DBSCAN on the California block groups, min_samples 10' });
    t.el.querySelectorAll('tbody tr').forEach((tr, i) => { if (ms === MS_CLASS && view !== 'hdbscan' && classRows[i].eps === eps) tr.className = 'on'; });
    t.el.querySelectorAll('button[data-eps]').forEach((b) => b.addEventListener('click', () => { setDb(+b.dataset.eps, MS_CLASS); window.scrollTo({ top: M.card.getBoundingClientRect().top + window.scrollY - 70, behavior: UI.reduced ? 'auto' : 'smooth' }); }));
  }
  function paintInspect() {
    if (picked < 0) { inspect.textContent = 'Click or tap a block group to inspect it.'; return; }
    const i = picked, info = 'Block group ' + nf(i + 1) + ' (' + CAL.lat[i].toFixed(2) + '° N, ' + Math.abs(CAL.lon[i]).toFixed(2) + '° W, ' + nf(HH[i]) + ' households). ';
    let t;
    if (view === 'kmeans') t = KM && KMstats ? 'Nearest hub: ' + (KM.labels[i] + 1) + ', ' + KMstats.dist[i].toFixed(1) + ' km away (great circle): ' + (KMstats.dist[i] > HUB_KM ? 'more than' : 'within') + ' 25 km.' : 'The hubs are being fitted.';
    else if (view === 'hdbscan') { const l = hdLabels(mcs)[i]; t = l < 0 ? 'HDBSCAN (class run): noise.' : 'HDBSCAN (class run): cluster of ' + nf(SS.nClusters) + ' clusters in all, ' + nf(ML.pinnedLabels(HD_NAMES[mcs]).filter((v) => v === l).length) + ' block groups.'; }
    else { const l = DB.labels[i], role = DB.isCore[i] ? 'core' : l < 0 ? 'noise' : 'border'; t = 'DBSCAN: ' + role + ' point' + (l >= 0 ? ' of a cluster with ' + nf(DB.sizes[l]) + ' block groups' : '') + '. ' + nf(DB.neighbourCounts[i]) + ' block groups lie within ' + (+eps).toFixed(1) + ' km (itself included); ' + ms + ' are needed for a core point.'; }
    inspect.textContent = info + t;
  }

  /* ----- drawing ----- */
  M.plot.draw = (p) => {
    if (!DB || !SS) return; const col = p.col, v = viewBox(); p.xlim = v.xlim; p.ylim = v.ylim; p._layout();
    const zf = Math.sqrt((ALLBOX.xlim[1] - ALLBOX.xlim[0]) / Math.max(1, p.vx[1] - p.vx[0])), r = Math.min(4.6, 1.7 * zf), labels = classLabels();
    DEN.mapAxes(p);
    if (view === 'kmeans') {
      if (KM && KMstats) { if (!KMstats.near) { const nx = [], nl = []; for (let i = 0; i < N; i++) if (KMstats.dist[i] <= HUB_KM) { nx.push(XY[i]); nl.push(KM.labels[i]); } KMstats.near = { xy: nx, lab: nl }; } DEN.map(p, XY, KM.labels, { r, alpha: 0.3 }); DEN.map(p, KMstats.near.xy, KMstats.near.lab, { r, alpha: 0.95 }); }
    } else DEN.map(p, XY, displayLabels(labels, SS.top, every), { r, noiseR: Math.max(1.1, r * 0.7), alpha: 0.85 });
    if (view !== 'kmeans' && outline && SS.top.length) { const bb = ML.clusterExtent(XY, labels, SS.top[0].cluster); p.clip(() => p.rect(bb.x0, bb.y0, bb.x1, bb.y1, { stroke: col.ink, w: 2, dash: [8, 5] })); }
    if (view !== 'kmeans' && !every) SS.top.forEach((t, i) => { const s = labelSpot(XY, labels, t.cluster); if (s >= 0) p.text(XY[s][0], XY[s][1], String(i + 1), { size: 15, weight: 800, align: 'center', halo: true, color: col.ink }); });
    if ((showHubs || view === 'kmeans') && KM && KMstats) {
      const hk = KMstats.hubKm;
      if (showRings) hk.forEach((c) => { if (isFinite(c[0])) DEN.epsCircle(p, c, HUB_KM, { color: col.ink, w: 1.4, fill: 0 }); });
      hk.forEach((c, k) => { if (!isFinite(c[0])) return; p.dot(c[0], c[1], { shape: 'star', r: view === 'kmeans' ? 9.5 : 8.5, fill: view === 'kmeans' ? CLU.cls(k).color : col.ink, stroke: view === 'kmeans' ? col.ink : col.surface, lw: 2 }); if (view === 'kmeans' && hk.length <= 12) p.text(c[0], c[1], String(k + 1), { dx: 11, dy: -11, size: 12.5, weight: 800, halo: true, color: col.ink }); });
    }
    if (picked >= 0) p.ring(XY[picked][0], XY[picked][1], 9, { color: col.ink, w: 2.4 });
    const wkm = p.vx[1] - p.vx[0], pick = [10, 20, 25, 50, 100, 200].reduce((a, b) => (Math.abs(b - wkm / 5) < Math.abs(a - wkm / 5) ? b : a)); DEN.scaleBar(p, pick);
  };
  M.plot.on('down', (e) => { const i = DEN.nearest(M.plot, XY, e.px, e.py, 14); if (i >= 0) { picked = i; paintInspect(); M.plot.redraw(); } return false; });
  window.addEventListener('themechange', () => { buildLegend(); paintTop(); });

  /* ----- the class table of the seven runs (a time-sliced job) ----- */
  function startClassTable() {
    const rows = [];
    const gen = function* () {
      for (let i = 0; i < CLASS_EPS.length; i++) {
        const e = CLASS_EPS[i], res = runDbscan(e, MS_CLASS), S = summary(res.labels); yield (i + 0.4) / CLASS_EPS.length;
        const ext = S.top.length ? ML.clusterExtentKm(LL, res.labels, S.top[0].cluster) : null;
        rows.push({ eps: e, nClusters: S.nClusters, noiseShare: S.noiseShare, nNoise: S.nNoise, sizes: S.sizes, ext }); yield (i + 1) / CLASS_EPS.length;
      }
    };
    EVU.job(gen(), { progress: pgC, done() { classRows = rows; paintClassTable(); const m = matchClass(); Rd.set('match', m == null ? '–' : m ? 'yes' : 'no', m ? 'good' : m === false ? 'bad' : ''); } });
  }

  /* ----- start ----- */
  mcsSeg.el.style.display = 'none'; KM = preFit; KMstats = preStats; recompute(); startClassTable();
})();
