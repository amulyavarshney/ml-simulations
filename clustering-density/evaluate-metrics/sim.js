/* Silhouette, Davies-Bouldin and Calinski-Harabasz: what they reward. Toy data sets clustered by K-means, DBSCAN or HDBSCAN (or the true groups),
 * the per-point silhouette plot, the three scores with and without the noise points, the arithmetic of one silhouette, of Davies-Bouldin and of
 * Calinski-Harabasz, and the adjusted Rand index against the truth (noise scored apart). Everything is computed live in the browser. */
(function () {
  'use strict';
  const { stage, side } = UI.shell('clustering-density/evaluate-metrics');
  const h = UI.h;

  /* ---------- data sets and defaults ---------- */
  const DATA = [{ value: 'blobs', label: 'Round blobs (3 groups)' }, { value: 'unequal', label: 'Unequal blobs (3 groups)' }, { value: 'moons', label: 'Two moons' }, { value: 'rings', label: 'Two rings' }, { value: 'blobsNoise', label: 'Blobs plus noise' }];
  const DEF = { blobs: { K: 3, eps: 0.6, dms: 5, mcs: 15, hms: 10 }, unequal: { K: 3, eps: 0.4, dms: 8, mcs: 20, hms: 10 }, moons: { K: 2, eps: 0.4, dms: 5, mcs: 15, hms: 10 }, rings: { K: 2, eps: 0.5, dms: 5, mcs: 15, hms: 10 }, blobsNoise: { K: 3, eps: 0.5, dms: 5, mcs: 15, hms: 10 } };
  const TRUEK = { blobs: 3, unequal: 3, moons: 2, rings: 2, blobsNoise: 3 };
  const METHODS = [{ value: 'kmeans', label: 'K-means' }, { value: 'dbscan', label: 'DBSCAN' }, { value: 'hdbscan', label: 'HDBSCAN' }, { value: 'truth', label: 'True groups' }];
  const MNAME = { kmeans: 'K-means', dbscan: 'DBSCAN', hdbscan: 'HDBSCAN', truth: 'the true groups' };
  let ds = 'blobs', n = 300, seed = 1, noiseShare = 0.1, method = 'kmeans', K = 3, eps = 0.6, dms = 5, mcs = 15, hms = 10, mode = 'all', dropQ = 0, sel = 0;
  let D = null, base = null, labels = null, T = null, SC = null, STR = null, SIL = null, centers = null;

  function makeData() {
    if (ds === 'blobs') return ML.toyBlobs(n, seed); if (ds === 'unequal') return ML.toyUnequal(n, seed); if (ds === 'moons') return ML.toyMoons(n, seed); if (ds === 'rings') return ML.toyRings(n, seed);
    return ML.toyBlobsNoise(n, seed, { noiseShare });
  }
  const distinct = (lab, skipNoise) => { const s = new Set(); for (const v of lab) if (!(skipNoise && v < 0)) s.add(v < 0 ? -1 : v); return s.size; };
  const safe = (fn) => { try { const v = fn(); return v; } catch (e) { return NaN; } };
  /** the three scores with the noise as one extra group ("all points") and with the noise left out ("non-noise") */
  function scoreSet(X, lab) {
    const k1 = distinct(lab, false), k2 = distinct(lab, true), nn = lab.filter((v) => v < 0).length;
    return { k: distinct(lab, true), noise: nn / lab.length, nNoise: nn,
      sil: k1 >= 2 ? safe(() => ML.silhouette(X, lab)) : NaN, silNN: k2 >= 2 ? safe(() => ML.silhouette(X, lab, { ignoreNoise: true })) : NaN,
      db: k1 >= 2 ? ML.daviesBouldin(X, lab) : NaN, dbNN: k2 >= 2 ? ML.daviesBouldin(X, lab, { ignoreNoise: true }) : NaN, ch: k1 >= 2 ? ML.calinskiHarabasz(X, lab) : NaN, chNN: k2 >= 2 ? ML.calinskiHarabasz(X, lab, { ignoreNoise: true }) : NaN };
  }
  function fitMethod() {
    centers = null;
    if (method === 'truth') return D.y.slice();
    if (method === 'kmeans') { const r = ML.kmeans(D.X, K, { nInit: 5, seed: 1 }); centers = r.centers; return r.labels; }
    if (method === 'dbscan') return ML.dbscan(D.X, { eps, minSamples: dms }).labels;
    return ML.hdbscan(D.X, { minClusterSize: mcs, minSamples: Math.min(hms, D.X.length) }).labels;
  }
  /** call the lowest-silhouette share of the non-noise points noise (the same partition, only throwing points away) */
  function dropWorst(lab, q) {
    if (!(q > 0) || distinct(lab, true) < 2) return lab; const ss = ML.silhouetteSamples(D.X, lab, { ignoreNoise: true }), order = ss.idx.map((i, j) => [i, ss.s[j]]).sort((a, b) => a[1] - b[1] || a[0] - b[0]);
    const out = lab.slice(), k = Math.round(q * order.length); for (let t = 0; t < k; t++) out[order[t][0]] = -1; return out;
  }
  function compute() {
    D = makeData(); base = fitMethod(); labels = dropWorst(base, dropQ); T = D.y; SC = scoreSet(D.X, labels); STR = scoreSet(D.X, T);
    if (sel >= D.X.length) sel = 0;
    const dropNoise = mode === 'drop', ss = distinct(labels, dropNoise) >= 2 ? safe(() => ML.silhouetteSamples(D.X, labels, { ignoreNoise: dropNoise })) : null;
    SIL = ss && ss.s ? ss : null;
  }

  /* ---------- the arithmetic behind the scores (own code, equal to the library; shown on the page) ---------- */
  const dxy = (i, j) => Math.hypot(D.X[i][0] - D.X[j][0], D.X[i][1] - D.X[j][1]);
  function groupsOf(lab, dropNoise) { const g = new Map(); lab.forEach((v, i) => { const k = v < 0 ? -1 : v; if (k < 0 && dropNoise) return; if (!g.has(k)) g.set(k, []); g.get(k).push(i); }); return g; }
  function silPoint(i, lab, dropNoise) {
    const g = groupsOf(lab, dropNoise), k = lab[i] < 0 ? -1 : lab[i]; if (!g.has(k)) return null; const own = g.get(k); let a = 0; for (const j of own) if (j !== i) a += dxy(i, j);
    a = own.length > 1 ? a / (own.length - 1) : 0; let b = Infinity, bk = null;
    for (const [kk, mem] of g) { if (kk === k) continue; let s = 0; for (const j of mem) s += dxy(i, j); s /= mem.length; if (s < b) { b = s; bk = kk; } }
    return { k, own: own.length, a, b, bk, s: own.length < 2 || !isFinite(b) ? 0 : (b - a) / Math.max(a, b) };
  }
  function dbParts(lab, dropNoise) {
    const g = groupsOf(lab, dropNoise), keys = Array.from(g.keys()).sort((a, b) => (a < 0) - (b < 0) || a - b), cs = {}, S = {};
    keys.forEach((k) => { const mem = g.get(k), c = [0, 0]; mem.forEach((i) => { c[0] += D.X[i][0] / mem.length; c[1] += D.X[i][1] / mem.length; }); cs[k] = c; S[k] = mem.reduce((s, i) => s + Math.hypot(D.X[i][0] - c[0], D.X[i][1] - c[1]), 0) / mem.length; });
    const rows = keys.map((k) => { let best = null; keys.forEach((j) => { if (j === k) return; const M = Math.hypot(cs[k][0] - cs[j][0], cs[k][1] - cs[j][1]), R = M === 0 ? Infinity : (S[k] + S[j]) / M; if (!best || R > best.R) best = { j, M, R }; }); return { k, n: g.get(k).length, S: S[k], best }; });
    return { rows, db: rows.length ? rows.reduce((s, r) => s + (r.best ? r.best.R : 0), 0) / rows.length : NaN };
  }
  function chParts(lab, dropNoise) {
    const g = groupsOf(lab, dropNoise), keys = Array.from(g.keys()), N = keys.reduce((s, k) => s + g.get(k).length, 0), m = [0, 0]; keys.forEach((k) => g.get(k).forEach((i) => { m[0] += D.X[i][0] / N; m[1] += D.X[i][1] / N; }));
    let B = 0, W = 0; keys.forEach((k) => { const mem = g.get(k), c = [0, 0]; mem.forEach((i) => { c[0] += D.X[i][0] / mem.length; c[1] += D.X[i][1] / mem.length; }); B += mem.length * ((c[0] - m[0]) ** 2 + (c[1] - m[1]) ** 2); mem.forEach((i) => { W += (D.X[i][0] - c[0]) ** 2 + (D.X[i][1] - c[1]) ** 2; }); });
    const k = keys.length; return { k, N, B, W, ch: W === 0 ? 1 : (B / (k - 1)) / (W / (N - k)) };
  }

  /* ---------- styles ---------- */
  document.head.append(h('style', { text: '.evm .scroll{overflow-x:auto;max-width:100%}.evm table.t td.win,.evm table.t th.win{font-weight:700}.evm table.t td.best{color:var(--good);font-weight:700}.evm table.t td.worse{color:var(--muted)}' +
    '.evm .arith{font-family:var(--mono);font-size:13px;background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin:6px 0;overflow-x:auto;color:var(--ink)}.evm .calc p{margin:6px 0;font-size:14px;color:var(--ink2)}.evm .calc p b{color:var(--ink)}' +
    '.evm .sw{display:inline-flex;vertical-align:middle;margin-right:5px}.evm .sw svg{width:14px;height:14px}.evm .eq{font-family:var(--mono);background:var(--mid);padding:1px 6px;border-radius:6px;color:var(--ink)}.evm .verdict{border-left:4px solid var(--c2)}' }));
  stage.classList.add('evm'); side.classList.add('evm');

  /* ---------- predict first ---------- */
  const box = UI.predict(side, { title: 'Predict first', q: 'Two interleaved half circles (two moons). One clustering is <b>correct</b> (each moon is one cluster). The other is <b>K-means with K = 2</b>, which cuts across both moons. <b>Which one has the higher silhouette score?</b>',
    options: ['The correct clustering', 'The K-means clustering', 'They score the same', 'It depends on the random draw'], answer: 1, reveal: 'Press a button to see the answer.',
    onReveal() { ds = 'moons'; n = 300; seed = 1; method = 'kmeans'; applyDefaults(); syncControls(); mode = 'all'; modeSeg.set('all'); dropQ = 0; dropS.set(0); sel = 0; recompute(); box.querySelector('.reveal').innerHTML = revealText(); } });
  function revealText() {
    const R = { km: [], tr: [], dbk: [], dbt: [], chk: [], cht: [], ari: [], win: 0 };
    for (let s = 1; s <= 20; s++) { const d = ML.toyMoons(300, s), km = ML.kmeans(d.X, 2, { nInit: 5, seed: s }), a = ML.silhouette(d.X, km.labels), t = ML.silhouette(d.X, d.y); R.km.push(a); R.tr.push(t); R.dbk.push(ML.daviesBouldin(d.X, km.labels)); R.dbt.push(ML.daviesBouldin(d.X, d.y)); R.chk.push(ML.calinskiHarabasz(d.X, km.labels)); R.cht.push(ML.calinskiHarabasz(d.X, d.y)); R.ari.push(ML.ari(km.labels, d.y)); if (a > t) R.win++; }
    const rg = (a, d) => Math.min.apply(null, a).toFixed(d) + ' to ' + Math.max.apply(null, a).toFixed(d);
    return '<b>The K-means clustering scores higher, even though it is wrong.</b> Over 20 random draws of 300 points, K-means with K = 2 has a silhouette of ' + rg(R.km, 2) + ' and the correct clustering ' + rg(R.tr, 2) + '. K-means is higher in ' + R.win + ' of 20 draws. Davies-Bouldin (lower is better) and Calinski-Harabasz (higher is better) prefer K-means as well: ' + rg(R.dbk, 2) + ' against ' + rg(R.dbt, 2) + ', and ' + rg(R.chk, 0) + ' against ' + rg(R.cht, 0) + '. Yet K-means agrees with the true moons only a little (adjusted Rand index ' + rg(R.ari, 2) + '). These scores measure how <b>compact and round</b> the clusters are around a centre, not whether they follow the shape of the data. The page now shows the first draw: read the table.';
  }

  /* ---------- controls ---------- */
  const c1 = UI.panel(side, 'Data');
  const dsSel = UI.select(c1, { label: 'Data set', options: DATA, value: ds, onChange(v) { ds = v; applyDefaults(); syncControls(); recompute(); } });
  const nS = UI.slider(c1, { label: 'Number of points', min: 100, max: 600, step: 50, value: n, fmt: (v) => String(Math.round(v)), help: 'Up to 600 points: the silhouette plot stays readable.', onInput: UI.debounce((v) => { n = Math.round(v); recompute(); }, 80) });
  const nzS = UI.slider(c1, { label: 'Share of noise points', min: 0, max: 0.3, step: 0.01, value: noiseShare, fmt: (v) => Math.round(v * 100) + '%', help: 'Points scattered uniformly, with no group (true label −1).', onInput: UI.debounce((v) => { noiseShare = v; recompute(); }, 80) });
  UI.buttons(c1, [{ id: 'new', label: 'New data', title: 'Draw the same kind of data again with another seed', onClick() { seed++; recompute(); } }]);
  const c2 = UI.panel(side, 'Clustering to score');
  const mSeg = UI.seg(c2, { label: 'Method', value: method, options: METHODS, onChange(v) { method = v; syncControls(); recompute(); } });
  const kS = UI.slider(c2, { label: 'K-means: K', min: 2, max: 8, step: 1, value: K, fmt: (v) => String(Math.round(v)), onInput(v) { K = Math.round(v); recompute(); } });
  const eS = UI.slider(c2, { label: 'DBSCAN: eps', min: 0.05, max: 1.5, step: 0.01, value: eps, fmt: (v) => v.toFixed(2), help: 'Neighbourhood radius, in the units of the axes.', onInput(v) { eps = v; recompute(); } });
  const dmS = UI.slider(c2, { label: 'DBSCAN: min_samples', min: 2, max: 20, step: 1, value: dms, fmt: (v) => String(Math.round(v)), onInput(v) { dms = Math.round(v); recompute(); } });
  const mcS = UI.slider(c2, { label: 'HDBSCAN: min_cluster_size', min: 5, max: 60, step: 1, value: mcs, fmt: (v) => String(Math.round(v)), onInput(v) { mcs = Math.round(v); recompute(); } });
  const hmS = UI.slider(c2, { label: 'HDBSCAN: min_samples', min: 1, max: 30, step: 1, value: hms, fmt: (v) => String(Math.round(v)), onInput(v) { hms = Math.round(v); recompute(); } });
  const c3 = UI.panel(side, 'Noise points');
  const modeSeg = UI.seg(c3, { label: 'In the silhouette plot and the arithmetic', value: mode, options: [{ value: 'all', label: 'Noise is one more group' }, { value: 'drop', label: 'Leave noise out' }], help: 'scikit-learn treats label −1 as one more cluster. The table always shows both ways.', onChange(v) { mode = v; recompute(); } });
  const dropS = UI.slider(c3, { label: 'Call the worst points noise', min: 0, max: 0.6, step: 0.01, value: dropQ, fmt: (v) => Math.round(v * 100) + '% of the points', help: 'Keeps the same clustering and only throws away the points with the lowest silhouette. Watch the "non-noise" scores rise.', onInput: UI.debounce((v) => { dropQ = v; recompute(); }, 60) });
  const c4 = UI.panel(side, 'Readouts');
  const RD = UI.read(c4, [{ id: 'k', label: 'Clusters found (noise not counted)' }, { id: 'noise', label: 'Noise share' }, { id: 'ari', label: 'ARI against the true groups', title: 'Adjusted Rand index; every noise point (in either labelling) is scored as a group of its own' }, { id: 'pt', label: 'Selected point' }]);
  const rdNote = UI.note(c4, '');
  function applyDefaults() { const d = DEF[ds]; K = d.K; eps = d.eps; dms = d.dms; mcs = d.mcs; hms = d.hms; }
  function syncControls() {
    dsSel.set(ds); mSeg.set(method); nS.set(n); nzS.set(noiseShare); kS.set(K); eS.set(eps); dmS.set(dms); mcS.set(mcs); hmS.set(hms);
    nzS.el.style.display = ds === 'blobsNoise' ? '' : 'none'; kS.el.style.display = method === 'kmeans' ? '' : 'none'; eS.el.style.display = dmS.el.style.display = method === 'dbscan' ? '' : 'none'; mcS.el.style.display = hmS.el.style.display = method === 'hdbscan' ? '' : 'none';
  }

  /* ---------- pictures ---------- */
  const row = h('div', { class: 'row' }); stage.append(row);
  const P1 = UI.plotCard(row, 'This clustering', { equal: true, hover: true, xlim: [-5, 5], ylim: [-5, 5], aspect: 1.05, margin: { l: 36, r: 10, t: 10, b: 32 }, label: 'Scatter of the points coloured by the clustering being scored' }, '');
  const P2 = UI.plotCard(row, 'The true groups', { equal: true, hover: true, xlim: [-5, 5], ylim: [-5, 5], aspect: 1.05, margin: { l: 36, r: 10, t: 10, b: 32 }, label: 'Scatter of the points coloured by the true groups' }, '');
  [P1.plot, P2.plot].forEach((pl) => { pl.canvas.tabIndex = 0; pl.canvas.style.cursor = 'pointer'; });
  const cap1 = h('div', { class: 'cap' }), cap2 = h('div', { class: 'cap' }); P1.card.append(cap1); P2.card.append(cap2);
  const title1 = P1.card.querySelector('h3');
  function drawScatter(lab, withCentres) {
    return (p) => {
      const lim = CLU.limits(D.X, 0.1); p.xlim = lim.xlim; p.ylim = lim.ylim; p._layout(); p.axes({ grid: true, xlabel: 'feature 1', ylabel: 'feature 2' });
      DEN.scatter(p, D.X, lab, { r: D.X.length > 400 ? 3 : 4 }); if (withCentres && centers && dropQ === 0) CLU.centres(p, centers, { labels: false, r: 9 });
      p.ring(D.X[sel][0], D.X[sel][1], 9, { color: p.col.ink, w: 2 });
    };
  }
  P1.plot.draw = (p) => drawScatter(labels, method === 'kmeans')(p); P2.plot.draw = (p) => drawScatter(T, false)(p);
  const pick = (pl) => (e) => { const i = DEN.nearest(pl, D.X, e.px, e.py, 16); if (i >= 0) { sel = i; render(); } return false; };
  P1.plot.on('down', pick(P1.plot)); P2.plot.on('down', pick(P2.plot));
  [P1.plot, P2.plot].forEach((pl) => pl.canvas.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0; if (!d) return; sel = (sel + d + D.X.length) % D.X.length; ev.preventDefault(); render(); }));

  const SP = UI.plotCard(stage, 'The silhouette plot: one bar for every point', { xlim: [-1, 1], ylim: [1, 0], aspectFn: (w) => (w < 520 ? 0.95 : (D && D.X.length > 400 ? 1.55 : 1.9)), margin: { l: 14, r: 12, t: 12, b: 38 }, label: 'Silhouette plot' },
    'Every thin bar is one point. Points are grouped by cluster, best first inside a group. A bar to the right means the point is much closer to its own cluster than to any other (silhouette near 1). Near 0: on the border between two clusters. To the left: the point is closer to another cluster than to its own. The dashed line is the mean, which is the silhouette score. The ring marks the selected point.');
  SP.plot.draw = (p) => {
    if (!SIL) { p.xlim = [-1, 1]; p.ylim = [1, 0]; p._layout(); p.axes({ xlabel: 'silhouette coefficient', yticks: [], xfmt: (v) => CLU.f(v, 1) }); p.text(0, 0.5, 'A silhouette needs at least two groups. Change the clustering.', { align: 'center', size: 13.5 }); return; }
    const used = SIL.idx.map((i) => labels[i]); DEN.silhouetteBars(p, SIL.s, used, { mean: SIL.mean });
    const nU = SIL.s.length, keys = Array.from(new Set(used.map((v) => (v < 0 ? -1 : v)))).sort((a, b) => (a < 0) - (b < 0) || a - b), gap = Math.max(1, Math.round(nU * 0.03));
    let y0 = 0; for (const k of keys) { const mem = SIL.idx.map((i, j) => [i, SIL.s[j]]).filter(([i]) => (labels[i] < 0 ? -1 : labels[i]) === k).sort((a, b) => b[1] - a[1]); const at = mem.findIndex(([i]) => i === sel); if (at >= 0) { p.ring(Math.max(-1, Math.min(1, mem[at][1])), y0 + at + 0.5, 8, { color: p.col.ink, w: 2 }); } y0 += mem.length + gap; }
  };

  /* ---------- the score table ---------- */
  const TB = UI.panel(stage, 'The three scores, with and without the noise points'); const tbBody = h('div'); TB.append(tbBody);
  const VD = h('p', { class: 'note callout verdict' }); stage.append(VD);
  const CALC = UI.panel(stage, 'Where the numbers come from'); const calc = h('div', { class: 'row calc' }); CALC.append(calc);

  const ariTxt = (a) => (Math.abs(a) < 0.005 ? '0.00' : a.toFixed(2));
  const fmtS = (v) => (Number.isNaN(v) ? 'n/a' : DEN.score(v, 3)), fmtC = (v) => (Number.isNaN(v) ? 'n/a' : v >= 100 ? CLU.n(v) : CLU.sig(v));
  function drawTable() {
    const isTruth = method === 'truth', rows = [{ name: 'Silhouette', hint: 'higher is better', a: SC.sil, b: SC.silNN, ta: STR.sil, tb: STR.silNN, hi: true, f: fmtS }, { name: 'Davies-Bouldin', hint: 'LOWER is better', a: SC.db, b: SC.dbNN, ta: STR.db, tb: STR.dbNN, hi: false, f: fmtS }, { name: 'Calinski-Harabasz', hint: 'higher is better', a: SC.ch, b: SC.chNN, ta: STR.ch, tb: STR.chNN, hi: true, f: fmtC }];
    const hasNoise = SC.nNoise > 0 || STR.nNoise > 0, head = ['Score', 'This clustering: all points', 'This clustering: non-noise points', 'True groups: all points', 'True groups: non-noise points', 'All points: which is better?'];
    const tb = h('tbody');
    rows.forEach((r) => {
      const win = Number.isNaN(r.a) || Number.isNaN(r.ta) ? '–' : isTruth ? 'same' : (r.hi ? r.a > r.ta : r.a < r.ta) ? 'this clustering' : (r.hi ? r.a < r.ta : r.a > r.ta) ? 'the true groups' : 'equal';
      const fl = (v, win2) => h('td', { class: win2 ? 'best' : '', text: r.f(v) });
      tb.append(h('tr', null, h('td', null, h('b', { text: r.name }), h('br'), h('small', { text: r.hint, style: { color: 'var(--muted)', fontWeight: '500' } })), fl(r.a, win === 'this clustering'), h('td', { text: r.f(r.b) }), fl(r.ta, win === 'the true groups'), h('td', { text: r.f(r.tb) }), h('td', { text: win, style: { fontWeight: '700' } })));
    });
    tb.append(h('tr', null, h('td', { text: 'Noise share' }), h('td', { text: CLU.pct(SC.noise, 1) }), h('td', { text: '(these points left out)' }), h('td', { text: CLU.pct(STR.noise, 1) }), h('td', { text: '(these points left out)' }), h('td', { text: '' })));
    tb.append(h('tr', null, h('td', { text: 'Clusters (noise not counted)' }), h('td', { text: String(SC.k) }), h('td', { text: String(SC.k) }), h('td', { text: String(STR.k) }), h('td', { text: String(STR.k) }), h('td', { text: '' })));
    tbBody.textContent = ''; tbBody.append(h('div', { class: 'scroll' }, h('table', { class: 't compact', style: { minWidth: '560px' } }, h('caption', { class: 'sr-only', text: 'Silhouette, Davies-Bouldin and Calinski-Harabasz of the clustering and of the true groups, with the noise points as one group and with the noise points left out' }), h('thead', null, h('tr', null, head.map((t) => h('th', { scope: 'col', text: t })))), tb)));
    tbBody.append(h('p', { class: 'note', html: 'Green marks the better value among the two "all points" columns. <b>All points</b> follows scikit-learn: the noise (label −1) is one more group. <b>Non-noise</b> removes those points first, so the score only looks at the points that were clustered' + (hasNoise ? '.' : ' (there is no noise here, so the two columns are equal).') + ' The true groups of the generator include its own noise points (label −1) when the data set has them.' }));
  }
  function verdict() {
    if (method === 'truth') return 'You are scoring the <b>true groups</b> themselves, so the two column pairs match. Choose K-means, DBSCAN or HDBSCAN to compare a clustering with them.';
    const ari = ML.ariNoiseApart(labels, T), eps9 = 1e-9, cmp = [[SC.sil, STR.sil, true], [SC.db, STR.db, false], [SC.ch, STR.ch, true]].filter((c) => !Number.isNaN(c[0]) && !Number.isNaN(c[1]));
    const wins = cmp.filter((c) => (c[2] ? c[0] > c[1] + eps9 : c[0] < c[1] - eps9)).length, losses = cmp.filter((c) => (c[2] ? c[0] < c[1] - eps9 : c[0] > c[1] + eps9)).length, parts = [];
    parts.push('Against the true groups this clustering wins <b>' + wins + ' of 3</b> scores (silhouette ' + fmtS(SC.sil) + ' against ' + fmtS(STR.sil) + ') and its adjusted Rand index is <b>' + ariTxt(ari) + '</b> (1 = the same partition, about 0 = chance).');
    if (wins + losses === 0 && ari > 0.99) parts.push('It is the same partition as the true groups, so every score is the same.');
    else if (wins >= 2 && ari < 0.6) parts.push('<b>The scores prefer a clustering that does not match the truth.</b> Silhouette, Davies-Bouldin and Calinski-Harabasz measure how compact and well separated the clusters are around their centres. They do not know about shape.');
    else if (losses >= 2 && ari > 0.85) parts.push('This clustering matches the truth, but the scores do not reward it: they favour compact round clusters, and this clustering is not one (or it throws points away, see the noise).');
    else if (wins > 0 && losses > 0) parts.push('<b>The three scores disagree with each other.</b> They answer different questions (compactness around a centre, a variance ratio, a ratio of spread to separation), so one number never decides.');
    else if (ari > 0.85) parts.push('Here the clustering and the scores agree: the groups are well separated and fairly round, which is what the scores are built for.');
    if (STR.nNoise > 0 && SC.nNoise === 0) parts.push('The true groups include the generator\'s noise points as one more group, spread over the whole picture, and that drags their "all points" scores down. This clustering has no noise group (it puts every noise point into some cluster), so for a fair look also read the true groups\' "non-noise" columns.');
    if (SC.nNoise > 0 && !Number.isNaN(SC.silNN)) parts.push('<b>Noise matters:</b> ' + CLU.pct(SC.noise, 0) + ' of the points are noise. The silhouette is ' + fmtS(SC.sil) + ' with them as one group and ' + fmtS(SC.silNN) + ' without them. Leaving points out always looks better, so quote the noise share next to any score.');
    if ((isFinite(SC.db) && SC.db > 20) || (isFinite(STR.db) && STR.db > 20)) parts.push('A Davies-Bouldin above 20 means the cluster centres almost coincide (for example two rings around one centre): the score divides by the distance between centres, so it explodes.');
    return parts.join(' ');
  }
  function drawCalc() {
    calc.textContent = ''; const drop = mode === 'drop', modeTxt = drop ? 'noise left out' : 'noise as one group';
    // silhouette of the selected point
    const sp = silPoint(sel, labels, drop), c = h('div'); c.append(h('h4', { text: 'Silhouette of the selected point', style: { fontSize: '14px', margin: '0 0 4px' } }));
    if (!sp) c.append(h('p', { html: 'The selected point (#' + sel + ') is <b>noise</b> and the noise is left out, so it has no silhouette. Click another point.' }));
    else if (sp.bk == null) c.append(h('p', { text: 'There is only one group, so there is no "other cluster" to compare with.' }));
    else { const nm = (k) => (k < 0 ? 'the noise group' : 'cluster ' + (k + 1)); c.append(h('p', { html: 'Point #' + sel + ' is in <b>' + nm(sp.k) + '</b> (' + sp.own + ' points). <b>a</b> = mean distance to the other ' + (sp.own - 1) + ' points of its own group. <b>b</b> = the smallest mean distance to another group (' + nm(sp.bk) + ').' }), h('div', { class: 'arith', html: 'a = ' + sp.a.toFixed(3) + '<br>b = ' + sp.b.toFixed(3) + '<br>s = (b − a) / max(a, b) = (' + sp.b.toFixed(3) + ' − ' + sp.a.toFixed(3) + ') / ' + Math.max(sp.a, sp.b).toFixed(3) + ' = <b>' + sp.s.toFixed(3) + '</b>' }), h('p', { text: sp.s > 0.5 ? 'Close to 1: clearly in its own cluster.' : sp.s > 0 ? 'Positive but small: near the border between two clusters.' : 'Zero or negative: it is as close to (or closer to) another group than to its own.' })); }
    calc.append(c);
    // Davies-Bouldin
    const d = distinct(labels, drop) >= 2 ? dbParts(labels, drop) : null, c2 = h('div'); c2.append(h('h4', { text: 'Davies-Bouldin (' + modeTxt + ')', style: { fontSize: '14px', margin: '0 0 4px' } }));
    if (!d) c2.append(h('p', { text: 'Needs at least two groups.' })); else {
      const nm = (k) => (k < 0 ? 'noise' : String(k + 1)), tb = h('tbody'); d.rows.forEach((r) => tb.append(h('tr', null, h('td', { text: nm(r.k) }), h('td', { text: String(r.n) }), h('td', { text: r.S.toFixed(3) }), h('td', { text: r.best ? nm(r.best.j) : '–' }), h('td', { text: r.best ? r.best.M.toFixed(3) : '–' }), h('td', { text: r.best ? (isFinite(r.best.R) ? r.best.R.toFixed(3) : '∞') : '–' }))));
      c2.append(h('p', { html: 'Spread <b>S</b> = mean distance of the points to their centre. For each cluster, the worst partner has the largest <span class="eq">R = (S<sub>i</sub> + S<sub>j</sub>) / (distance between centres)</span>. <b>DB is the mean of these R values: lower is better.</b>' }), h('div', { class: 'scroll' }, h('table', { class: 't compact', style: { minWidth: '330px' } }, h('thead', null, h('tr', null, ['Cluster', 'Points', 'S', 'Worst partner', 'Centre distance', 'R'].map((t) => h('th', { scope: 'col', text: t })))), tb)), h('div', { class: 'arith', html: 'DB = ' + (d.rows.length <= 6 ? '(' + d.rows.map((r) => (r.best && isFinite(r.best.R) ? r.best.R.toFixed(3) : '∞')).join(' + ') + ') / ' + d.rows.length + ' = ' : 'mean of ' + d.rows.length + ' values = ') + '<b>' + (isFinite(d.db) ? d.db.toFixed(3) : '∞') + '</b>' }));
    }
    calc.append(c2);
    // Calinski-Harabasz
    const q = distinct(labels, drop) >= 2 ? chParts(labels, drop) : null, c3 = h('div'); c3.append(h('h4', { text: 'Calinski-Harabasz (' + modeTxt + ')', style: { fontSize: '14px', margin: '0 0 4px' } }));
    if (!q) c3.append(h('p', { text: 'Needs at least two groups.' })); else c3.append(h('p', { html: '<b>B</b> = how far the cluster centres are from the overall centre, weighted by cluster size. <b>W</b> = how far the points are from their own centre. <b>CH is a variance ratio: higher is better.</b>' }), h('div', { class: 'arith', html: 'k = ' + q.k + ' groups, n = ' + q.N + ' points<br>B = ' + CLU.sig(q.B) + '<br>W = ' + CLU.sig(q.W) + '<br>CH = (B / (k − 1)) / (W / (n − k)) = (' + CLU.sig(q.B) + ' / ' + (q.k - 1) + ') / (' + CLU.sig(q.W) + ' / ' + (q.N - q.k) + ') = <b>' + fmtC(q.ch) + '</b>' }), h('p', { text: 'CH has no fixed scale: it depends on n, k and the units of the axes. Compare it between clusterings of the same data, and with the same k, or look for its peak as k changes.' }));
    calc.append(c3);
  }

  /* ---------- render ---------- */
  function render() {
    if (!SC) return; const mn = MNAME[method];
    title1.textContent = method === 'truth' ? 'The true groups (scored)' : 'This clustering: ' + (method === 'kmeans' ? 'K-means, K = ' + K : method === 'dbscan' ? 'DBSCAN, eps = ' + eps.toFixed(2) + ', min_samples = ' + dms : 'HDBSCAN, min_cluster_size = ' + mcs + ', min_samples = ' + Math.min(hms, D.X.length)) + (dropQ > 0 ? ', worst ' + Math.round(dropQ * 100) + '% called noise' : '');
    cap1.textContent = 'Colour and marker show the cluster; grey crosses are noise.' + (method === 'kmeans' && dropQ === 0 ? ' Stars are the K-means centres.' : '') + ' Click a point to select it (or focus the picture and press ← →).';
    cap2.textContent = 'The groups the generator drew' + (STR.nNoise ? ', with ' + STR.nNoise + ' noise points (label −1)' : '') + '. The scores of this picture are in the right-hand half of the table.';
    P1.plot.setLabel('Scatter of ' + D.X.length + ' points: ' + SC.k + ' clusters and ' + CLU.pct(SC.noise, 0) + ' noise from ' + mn); P2.plot.setLabel('Scatter of the true groups: ' + STR.k + ' groups');
    SP.plot.setLabel('Silhouette plot of ' + (SIL ? SIL.s.length : 0) + ' points, mean ' + (SIL ? SIL.mean.toFixed(3) : 'not defined'));
    const ari = ML.ariNoiseApart(labels, T), sp = silPoint(sel, labels, mode === 'drop');
    RD.set('k', String(SC.k)); RD.set('noise', CLU.pct(SC.noise, 1) + (SC.nNoise ? ' (' + SC.nNoise + (SC.nNoise === 1 ? ' point)' : ' points)') : ''), SC.noise > 0.2 ? 'warn' : ''); RD.set('ari', ariTxt(ari), ari > 0.9 ? 'good' : ari < 0.5 ? 'bad' : '');
    RD.set('pt', '#' + sel + (sp ? ', s = ' + sp.s.toFixed(3) : ', noise'));
    rdNote.innerHTML = 'ARI is scored with <b>noise apart</b> (ML.ariNoiseApart): every noise point, in the clustering or in the truth, counts as a group of its own, so calling a true group "noise" is not rewarded.' + (ds === 'blobsNoise' ? ' This data set has true noise points (10% by default).' : ' This data set has no true noise, so the ARI equals the usual adjusted Rand index unless the method itself produces noise.');
    drawTable(); VD.innerHTML = verdict(); drawCalc();
    P1.plot.redraw(); P2.plot.redraw(); SP.plot.redraw();
  }
  function recompute() { compute(); render(); }
  window.addEventListener('themechange', () => render());
  applyDefaults(); syncControls(); recompute();
})();
