/* Stability across seeds and samples: refit the same data many times (other random starts, or other random 80% subsamples), compare every pair of fits
 * with the adjusted Rand index, and read the mean. K-means, a Gaussian mixture, Ward and HDBSCAN on the 5,852 customers (or a sample of 1,500) and on three toy sets.
 * Beside the live numbers it prints the class run (scikit-learn, all 5,852 customers) and warns when a stability is high only because almost everything is noise. */
(function () {
  'use strict';
  const { stage, side } = UI.shell('clustering-density/cluster-stability');
  const h = UI.h;

  /* DATA-BEGIN: no UI in this block, so the same code can be run in Node to check every number on the page */
  const FRAC = 0.8, SAMPLE_N = 1500, SAMPLE_SEED = 11, TOY_SEED = 4, KSWEEP = [2, 3, 4, 5, 6, 7, 8], SWEEP_B = 10, SWEEP_STARTS = 3;
  /** the class run: scikit-learn 1.9.1 on all 5,852 customers (log1p, standardised recency, orders, spend), 20 random 80% subsamples (10 for the K sweep), noise as a label of its own */
  const CLASS_K = { 2: 0.976, 3: 0.959, 4: 0.950, 5: 0.942, 6: 0.847, 7: 0.818, 8: 0.782 };
  const CLASS_ROWS = [
    { key: 'km5', label: 'K-means, K = 5', mode: 'samples', mean: 0.920, min: 0.770, max: 0.992, noise: 0, clusters: '5', how: '20 subsamples, 3 starts', match: (c) => c.method === 'kmeans' && c.K === 5 },
    { key: 'gmm5', label: 'GMM (full), K = 5', mode: 'samples', mean: 0.900, min: 0.805, max: 0.978, noise: 0, clusters: '5', how: '20 subsamples, 3 starts', match: (c) => c.method === 'gmm' && c.K === 5 },
    { key: 'ward5', label: 'Ward, K = 5', mode: 'samples', mean: 0.506, min: 0.355, max: 0.744, noise: 0, clusters: '5', how: '20 subsamples', match: (c) => c.method === 'ward' && c.K === 5 },
    { key: 'hdb100', label: 'HDBSCAN, min_cluster_size 100', mode: 'samples', mean: 0.952, min: 0.935, max: 0.967, noise: 0.341, clusters: '2', how: '20 subsamples', match: (c) => c.method === 'hdbscan' && c.mcs === 100 },
    { key: 'hdb300', label: 'HDBSCAN, min_cluster_size 300', mode: 'samples', mean: 1.000, min: 1.000, max: 1.000, noise: 1, clusters: '0', how: '20 subsamples', match: (c) => c.method === 'hdbscan' && c.mcs === 300 },
    { key: 'km5r', label: 'K-means, K = 5', mode: 'runs', mean: 0.900, min: 0.745, max: 1.000, noise: 0, clusters: '5', how: '10 seeds, 1 start', match: (c) => c.method === 'kmeans' && c.K === 5 },
    { key: 'gmm5r', label: 'GMM (full), K = 5', mode: 'runs', mean: 0.935, min: 0.852, max: 1.000, noise: 0, clusters: '5', how: '10 seeds, 1 start', match: (c) => c.method === 'gmm' && c.K === 5 },
  ];
  const classRow = (cfg) => (cfg.mode === 'samples' && cfg.frac !== FRAC ? null : CLASS_ROWS.find((r) => r.mode === cfg.mode && r.match(cfg)) || null);
  const DATA = {
    cust1500: { label: 'Customers: a random sample of 1,500', cust: true, K: 5, mcs: 30 },
    custall: { label: 'Customers: all 5,852 (the class data)', cust: true, K: 5, mcs: 100 },
    toy3: { label: 'Toy: three round groups plus 10% noise', cust: false, truth: true, K: 3, mcs: 15 },
    toymoons: { label: 'Toy: two moons', cust: false, truth: true, K: 2, mcs: 8 },
    toyblob: { label: 'Toy: one round blob (no groups at all)', cust: false, truth: false, K: 3, mcs: 15 },
  };
  const METHODS = { kmeans: 'K-means', gmm: 'Gaussian mixture', ward: 'Ward', hdbscan: 'HDBSCAN' };
  const isRandom = (m) => m === 'kmeans' || m === 'gmm';
  let custCache = null;
  /** the rows of one data set for a "draw" number (draw 0 is the default; another draw is another sample or other toy points) */
  function dataFor(id, draw) {
    draw = draw || 0; const Z = ML.retailLogStd().Z;
    if (!custCache) custCache = { P: Z.map((r) => [r[1], r[2]]) };
    if (id === 'custall') return { id, X: Z, P: custCache.P, y: null, n: Z.length, idx: null };
    if (id === 'cust1500') {
      const r = ML.rng(SAMPLE_SEED + draw), p = Z.map((_, i) => i); r.shuffle(p); const idx = p.slice(0, SAMPLE_N).sort((a, b) => a - b);
      return { id, X: idx.map((i) => Z[i]), P: idx.map((i) => custCache.P[i]), y: null, n: SAMPLE_N, idx };
    }
    const sd = TOY_SEED + draw; let d;
    if (id === 'toy3') d = ML.toyBlobsNoise(300, sd, { k: 3 });
    else if (id === 'toymoons') d = ML.toyMoons(300, sd);
    else { const b = ML.toyBlobs(300, sd, { k: 1, sd: 1.0 }); d = { X: b.X.map((p) => [p[0] - 2.6, p[1]]), y: null }; }
    return { id, X: d.X, P: d.X, y: DATA[id].truth ? d.y : null, n: d.X.length, idx: null };
  }
  /** Ward linkage (Euclidean) by the nearest-neighbour chain: merge cost (na nb / (na + nb)) |ca - cb|^2 from centroids and sizes, no distance matrix. O(n^2); 1,200 rows take 10 ms, 4,681 rows 0.15 s.
   *  Same partition as scikit-learn's AgglomerativeClustering(linkage='ward') and as ML.hclust(X, 'ward') cut at K (ML.hclust stops at 400 rows). Labels 0..K-1 in order of first appearance. */
  function wardLabels(X, K) {
    const n = X.length, d = X[0].length; if (K >= n) return Array.from({ length: n }, (_, i) => i);
    const cen = new Float64Array(2 * n * d), size = new Float64Array(2 * n), rep = new Int32Array(2 * n), pos = new Int32Array(2 * n).fill(-1), act = [];
    for (let i = 0; i < n; i++) { for (let j = 0; j < d; j++) cen[i * d + j] = X[i][j]; size[i] = 1; rep[i] = i; act.push(i); pos[i] = i; }
    const cost = (a, b) => { let s = 0; for (let j = 0; j < d; j++) { const t = cen[a * d + j] - cen[b * d + j]; s += t * t; } return s * size[a] * size[b] / (size[a] + size[b]); };
    const remove = (c) => { const i = pos[c], last = act[act.length - 1]; act[i] = last; pos[last] = i; act.pop(); pos[c] = -1; };
    const merges = [], chain = []; let next = n;
    while (merges.length < n - 1) {
      if (!chain.length) chain.push(act[0]);
      for (;;) {
        const a = chain[chain.length - 1], prev = chain.length > 1 ? chain[chain.length - 2] : -1; let best = -1, bc = Infinity;
        if (prev >= 0) { bc = cost(a, prev); best = prev; }
        for (let t = 0; t < act.length; t++) { const b = act[t]; if (b === a) continue; const c = cost(a, b); if (c < bc) { bc = c; best = b; } }
        if (best === prev) { // the two are each other's nearest neighbour: merge them
          chain.pop(); chain.pop(); const id = next++; size[id] = size[a] + size[prev];
          for (let j = 0; j < d; j++) cen[id * d + j] = (cen[a * d + j] * size[a] + cen[prev * d + j] * size[prev]) / size[id];
          merges.push({ ra: rep[a], rb: rep[prev], cost: bc }); rep[id] = rep[a]; remove(a); remove(prev); act.push(id); pos[id] = act.length - 1; break;
        }
        chain.push(best);
      }
    }
    const order = merges.map((_, i) => i).sort((p, q) => merges[p].cost - merges[q].cost || p - q), par = new Int32Array(n).map((_, i) => i);
    const find = (x) => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
    for (let t = 0; t < n - K; t++) { const m = merges[order[t]], a = find(m.ra), b = find(m.rb); if (a !== b) par[a] = b; }
    const map = new Map(), lab = new Array(n); let k = 0;
    for (let i = 0; i < n; i++) { const r = find(i); if (!map.has(r)) map.set(r, k++); lab[i] = map.get(r); }
    return lab;
  }
  /** the fit of one method as fitFn(rows, i): i is the seed (runs) or the number of the subsample (samples); seed i + 1 because ML.rng(0) is the same stream as ML.rng(1) */
  function makeFit(c) {
    if (c.method === 'kmeans') return (rows, i) => ML.kmeans(rows, c.K, { nInit: c.starts, seed: i + 1 }).labels;
    if (c.method === 'gmm') return (rows, i) => ML.gmmGen(rows, c.K, { cov: 'full', regCovar: 1e-2, nInit: c.starts, seed: i + 1 });
    if (c.method === 'ward') return (rows) => wardLabels(rows, c.K);
    return (rows) => ML.hdbscanGen(rows, { minClusterSize: c.mcs, maxN: 6000 });
  }
  const share = (l) => { let k = 0; for (let i = 0; i < l.length; i++) if (l[i] < 0) k++; return k / l.length; };
  /** the stability experiment as a generator (yields the fraction done, returns {mean, min, max, scores, matrix, labels, noiseShare, subs?, B, m}) */
  function* runGen(c, data) {
    const fit = makeFit(c);
    if (c.mode === 'samples') return yield* ML.subsampleStabilityGen(data.X, fit, { B: c.B, frac: c.frac || FRAC, seed: c.draw + 1 });
    if (isRandom(c.method)) return yield* ML.seedStabilityGen(data.X, fit, { B: c.B, seed0: 20 * c.draw });
    // HDBSCAN and Ward have no random start: refitting the same rows gives the same labels, so one fit stands for all B and every pair scores 1
    const f = fit(data.X, 0); let lab;
    if (f && typeof f.next === 'function') { let s; while (!(s = f.next()).done) yield 0.95 * Math.min(1, s.value); lab = s.value; } else lab = f;
    lab = Array.from(lab.labels || lab); const B = c.B, labs = Array.from({ length: B }, () => lab.slice()), matrix = Array.from({ length: B }, () => new Array(B).fill(1)), scores = [];
    for (let i = 0; i < B; i++) for (let j = i + 1; j < B; j++) scores.push(1);
    return { mean: 1, min: 1, max: 1, scores, matrix, labels: labs, noiseShare: share(lab), B, frac: 1, m: data.n, deterministic: true };
  }
  /** what the page shows about a result */
  function summarise(res, c, data) {
    const lab = res.labels, B = lab.length;
    const perFit = lab.map((l) => { let nz = 0; const k = new Set(); for (let i = 0; i < l.length; i++) { if (l[i] < 0) nz++; else k.add(l[i]); } return { k: k.size, noise: nz / l.length }; });
    let truth = null; if (data.y) { let t = 0; for (let b = 0; b < B; b++) t += ML.ariNoiseApart(lab[b], res.subs ? res.subs[b].map((i) => data.y[i]) : data.y); truth = t / B; }
    return { mean: res.mean, min: res.min, max: res.max, noise: res.noiseShare, cMin: Math.min.apply(null, perFit.map((f) => f.k)), cMax: Math.max.apply(null, perFit.map((f) => f.k)), empty: perFit.filter((f) => f.k === 0).length, perFit, truth, B, m: res.m, n: data.n, pairs: res.scores.length, deterministic: !!res.deterministic };
  }
  /** the two label lists of fits i and j on the rows both contain (all rows for seeds), and the pair counts behind their ARI */
  function pairInfo(res, i, j) {
    let a, b, rows;
    if (res.subs) { a = []; b = []; rows = []; const si = res.subs[i], sj = res.subs[j]; let p = 0, q = 0; while (p < si.length && q < sj.length) { if (si[p] === sj[q]) { rows.push(si[p]); a.push(res.labels[i][p]); b.push(res.labels[j][q]); p++; q++; } else if (si[p] < sj[q]) p++; else q++; } }
    else { a = res.labels[i]; b = res.labels[j]; rows = a.map((_, k) => k); }
    return Object.assign({ rows, a, b }, pairCounts(a, b));
  }
  /** pairs of rows together / apart in two labelings (a label, noise included, is a group): the numbers the adjusted Rand index is made of */
  function pairCounts(a, b) {
    const n = a.length, ca = new Map(), cb = new Map(), cab = new Map(), c2 = (x) => x * (x - 1) / 2;
    for (let i = 0; i < n; i++) { ca.set(a[i], (ca.get(a[i]) || 0) + 1); cb.set(b[i], (cb.get(b[i]) || 0) + 1); const k = a[i] + '|' + b[i]; cab.set(k, (cab.get(k) || 0) + 1); }
    let both = 0, A = 0, B = 0; cab.forEach((v) => { both += c2(v); }); ca.forEach((v) => { A += c2(v); }); cb.forEach((v) => { B += c2(v); });
    const T = c2(n), expected = A * B / T, top = (A + B) / 2, ari = top === expected ? 1 : (both - expected) / (top - expected), agree = T - A - B + 2 * both;
    return { n, T, both, A, B, aOnly: A - both, bOnly: B - both, neither: T - A - B + both, agree, rand: agree / T, expected, ari, kA: ca.size, kB: cb.size };
  }
  /** the reading of a result: a level (bad, warn, ok), a headline and the sentences under it */
  function verdictOf(s, c) {
    const out = [], stab = s.mean >= 0.9 ? 'stable' : s.mean >= 0.75 ? 'shaky' : 'unstable', pc = (v) => (100 * v).toFixed(v >= 0.995 || v === 0 ? 0 : 1) + '%', trivial = s.noise >= 0.9 || s.empty >= 0.5 * s.B;
    let level = stab === 'stable' ? 'ok' : stab === 'shaky' ? 'warn' : 'bad', head = 'Mean ARI ' + s.mean.toFixed(3) + ': ' + stab + '.';
    if (s.deterministic) { level = 'warn'; head = 'Mean ARI 1.000 by construction: ' + METHODS[c.method] + ' has no random start.'; out.push('<b>' + METHODS[c.method] + ' has no random start</b>, so fitting the same rows again always gives the same labels and every pair scores exactly 1. Across runs tells you nothing here: choose <i>across samples</i> to see how much it depends on which customers you have.'); }
    if (trivial) {
      level = 'bad'; head = 'Mean ARI ' + s.mean.toFixed(3) + ', but ' + (s.empty ? 'no cluster was found in ' + s.empty + ' of ' + s.B + ' fits' : pc(s.noise) + ' of the rows are noise') + ': a trivial stability.';
      out.push('<b>Do not trust this number. An empty answer agrees with itself.</b> ' + (s.empty ? 'No cluster was found in ' + s.empty + ' of ' + s.B + ' fits. ' : '') + 'In the fits you compared, ' + pc(s.noise) + ' of the rows are noise (' + (s.cMax === 0 ? 'no clusters at all' : 'at most ' + s.cMax + ' cluster' + (s.cMax === 1 ? '' : 's') + ' per fit') + '). When two fits both say "everything is noise", they agree on every pair, so the ARI is 1.000 whether or not the customers have groups. Lower min_cluster_size, keep more rows, or use more data.');
    } else if (s.empty > 0) {
      level = level === 'ok' ? 'warn' : level; out.push('<b>' + s.empty + ' of ' + s.B + ' fits found no cluster at all.</b> A fit that finds nothing disagrees with every fit that finds something, so the mean is dragged down, and the clusters of the other fits depend on the sample.');
    } else if (s.noise >= 0.5) {
      level = level === 'ok' ? 'warn' : level;
      out.push('<b>More than half the rows are noise (' + pc(s.noise) + ').</b> The clusters that remain may be stable, but they describe a minority of the rows. Report the noise share next to the stability.');
    } else if (s.noise > 0) out.push('Noise share ' + pc(s.noise) + ' (mean over the fits). Noise counts as a label of its own when two fits are compared.');
    if (!trivial && c.method === 'hdbscan' && s.cMax <= 1) out.push('HDBSCAN found at most one cluster in every fit, so there is little to compare.');
    if (stab === 'unstable' && !trivial) out.push('<b>Unstable.</b> Another sample (or another start) gives different clusters, so a segment name written today may not mean the same customers tomorrow.');
    if (stab === 'shaky' && !trivial) out.push('<b>Shaky.</b> Most customers keep their group, but a share of them moves. Look at which pairs of fits disagree in the heat map.');
    if (stab === 'stable' && s.noise < 0.5 && !s.deterministic && !s.empty) out.push('<b>Stable</b> is necessary, not sufficient: it says nothing about whether the clusters are useful, or correct.');
    return { level, head, out, stab, trivial };
  }
  /* DATA-END */

  /* ---------- state ---------- */
  const cfg = { data: 'cust1500', method: 'kmeans', K: 5, mcs: 30, mode: 'samples', B: 20, starts: 3, draw: 0, frac: 0.8 };
  let data = dataFor(cfg.data, 0), res = null, sum = null, job = null, sweepJob = null, repJob = null, my = 0, timer = 0, running = false, sel = [0, 1], lastCfg = null, err = '', repeats = null, runMs = null;
  const last = {}, sweeps = {}; // last[classRow.key][custall|cust1500] = what this page computed; sweeps[data id + draw][K] = {mean, min}
  const ck = (id) => id + '|' + cfg.draw;
  const css = h('style', { text: '.cst .alert{border-left:4px solid var(--bad);background:var(--surface);padding:9px 13px;border-radius:0 8px 8px 0;margin:8px 0 0}.cst .alert.warn{border-left-color:var(--warn)}.cst .alert.ok{border-left-color:var(--good)}.cst .alert b.hd{display:block;font-size:15px;color:var(--ink);margin-bottom:3px}.cst .alert p{margin:6px 0 0}.cst .alert.bad b.hd{color:var(--bad)}.cst .alert.warn b.hd{color:var(--warn)}.cst .alert.ok b.hd{color:var(--good)}.cst .ramp{display:flex;gap:0;margin:8px 6px 0;font-size:12px;color:var(--ink2);align-items:center}.cst .ramp i{display:block;width:34px;height:12px;border:1px solid var(--line);margin-right:-1px}.cst .ramp span{margin:0 8px}.cst table.t td small{display:block;color:var(--muted);font-size:11.5px;font-weight:500}.cst table.t tr.cur td{background:var(--mid)}.cst .pairtab{width:auto;min-width:320px}.cst .pairtab td,.cst .pairtab th{text-align:right;white-space:nowrap}.cst .pairtab th:first-child{text-align:left}.cst details{margin:10px 6px 0;font-size:14px}.cst summary{cursor:pointer;font-weight:600}.cst .sc2{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin-top:8px}.cst .sc2 h4{font-size:14px;margin:0 0 4px}.cst .fx{display:grid;grid-template-columns:minmax(0,1fr);gap:4px}.cst code{font-size:12.5px}' });
  document.head.append(css); stage.classList.add('cst'); side.classList.add('cst');

  /* ---------- side column: predict, controls, readouts ---------- */
  const box = UI.predict(side, { title: 'Predict first', q: 'On the 5,852 customers, HDBSCAN with min_cluster_size 300 scores a stability of <b>1.000</b>, higher than K-means (0.920) or a Gaussian mixture (0.900). <b>Is it the best clustering of the five?</b>',
    options: ['Yes: a perfect stability means the clusters are real and trustworthy', 'No: it can be perfectly stable and still say nothing, for example when almost every customer is noise', 'No: any stability above 0.95 means the model is overfitted', 'Yes: HDBSCAN is always more stable than K-means'], answer: 1, reveal: 'Press a button to see the answer.',
    onReveal() { cfg.data = 'cust1500'; cfg.method = 'hdbscan'; cfg.mcs = 300; cfg.mode = 'samples'; cfg.B = 20; syncControls(); box.querySelector('.reveal').innerHTML = '<b>No. Stability only says that every fit gives the same answer, and an empty answer agrees with itself.</b> In the class run, on every one of the 20 random 80% subsamples of the 5,852 customers (4,681 customers each), HDBSCAN with min_cluster_size 300 found <b>no cluster at all</b>: 100% noise in 20 of 20 fits, so every pair of fits agrees and the stability is 1.000. On all 5,852 customers it finds 2 clusters (479 and 869 customers) and 77.0% noise, and on 90% and 95% subsamples most fits find the two clusters again (a fit can still be empty, so it depends on the subsample size and on the draw): the empty answer at 80% is an edge effect of min_cluster_size 300 on 4,681 rows. The page now runs min_cluster_size 300 on a 1,500 sample: read the noise share, the clusters per fit and the red warning.'; run(); } });
  const c1 = UI.panel(side, 'What to test');
  const dataSel = UI.select(c1, { label: 'Data', value: cfg.data, options: Object.keys(DATA).map((k) => ({ value: k, label: DATA[k].label })), onChange(v) { cfg.data = v; cfg.draw = 0; cfg.K = DATA[v].K; cfg.mcs = DATA[v].mcs; syncControls(); run(); } });
  const methSeg = UI.seg(c1, { label: 'Method', value: cfg.method, options: Object.keys(METHODS).map((k) => ({ value: k, label: METHODS[k] })), onChange(v) { cfg.method = v; syncControls(); run(true); } });
  const kS = UI.slider(c1, { label: 'Number of clusters K', min: 2, max: 8, step: 1, value: cfg.K, fmt: (v) => String(Math.round(v)), onInput(v) { cfg.K = Math.round(v); run(true); } });
  const mS = UI.slider(c1, { label: 'min_cluster_size', min: 10, max: 300, step: 1, value: cfg.mcs, fmt: (v) => String(Math.round(v)), help: 'HDBSCAN: the smallest group it may call a cluster. Counted in rows, not in per cent.', onInput(v) { cfg.mcs = DATA[cfg.data].cust ? Math.max(10, Math.round(v / 10) * 10) : Math.round(v); mS.set(cfg.mcs); run(true); } });
  const modeSeg = UI.seg(c1, { label: 'Compare fits across', value: cfg.mode, options: [{ value: 'samples', label: 'Samples (80%)' }, { value: 'runs', label: 'Runs (seeds)' }], onChange(v) { cfg.mode = v; syncControls(); run(); } });
  const bS = UI.slider(c1, { label: 'Fits to compare (B)', min: 4, max: 20, step: 1, value: cfg.B, fmt: (v) => Math.round(v) + ' fits, ' + (Math.round(v) * (Math.round(v) - 1) / 2) + ' pairs', onInput(v) { cfg.B = Math.round(v); run(true); } });
  const fracSeg = UI.seg(c1, { label: 'Rows kept in each subsample', value: String(cfg.frac), options: [{ value: '0.8', label: '80%' }, { value: '0.9', label: '90%' }, { value: '0.95', label: '95%' }], help: 'The class run keeps 80%.', onChange(v) { cfg.frac = +v; run(); } });
  const stSeg = UI.seg(c1, { label: 'Starts per fit (n_init)', value: String(cfg.starts), options: [{ value: '1', label: '1' }, { value: '3', label: '3' }, { value: '10', label: '10' }], onChange(v) { cfg.starts = +v; run(); } });
  const bt = UI.buttons(c1, [{ id: 'again', label: 'Run again', primary: true, onClick() { run(); } }, { id: 'draw', label: 'New random draw', title: 'Another random sample of customers, other subsamples and other seeds', onClick() { cfg.draw++; run(); } },
    { id: 'rep', label: 'Repeat 5 times', title: 'Run the same setting on 5 other random draws and show the spread', onClick() { repeat(); } }, { id: 'stop', label: 'Stop', onClick() { stopAll(); } }]);
  const pg = UI.progress(c1), status = UI.note(c1, '');
  const c2 = UI.panel(side, 'What the page found');
  const R = UI.read(c2, [{ id: 'cfg', label: 'Setting' }, { id: 'fits', label: 'Fits' }, { id: 'rows', label: 'Rows per fit' }, { id: 'mean', label: 'Mean ARI (stability)', title: 'Average of the adjusted Rand index over every pair of fits' }, { id: 'min', label: 'Lowest pair' }, { id: 'max', label: 'Highest pair' },
    { id: 'noise', label: 'Noise share', title: 'Mean over the fits' }, { id: 'cl', label: 'Clusters per fit' }, { id: 'truth', label: 'ARI vs true groups', title: 'Toy data only: how close the fits are to the groups the data were made from (noise scored apart)' }, { id: 'class', label: 'Class run', title: 'Mean ARI of the class run for the same setting (lowest to highest pair)' }, { id: 'rep', label: '5 other draws', title: 'Mean ARI over 5 other random draws of the same setting (lowest to highest)' }, { id: 'time', label: 'Time' }]);

  function syncControls() {
    dataSel.set(cfg.data); methSeg.set(cfg.method); kS.set(cfg.K); modeSeg.set(cfg.mode); bS.set(cfg.B); stSeg.set(String(cfg.starts)); fracSeg.set(String(cfg.frac)); fracSeg.el.style.display = cfg.mode === 'samples' ? '' : 'none';
    const cust = DATA[cfg.data].cust; if (cust) mS.setRange(10, 300); else mS.setRange(4, 40); mS.set(Math.max(cust ? 10 : 4, Math.min(cust ? 300 : 40, cfg.mcs))); cfg.mcs = Math.round(mS.get());
    kS.el.style.display = cfg.method === 'hdbscan' ? 'none' : ''; mS.el.style.display = cfg.method === 'hdbscan' ? '' : 'none'; stSeg.el.style.display = isRandom(cfg.method) ? '' : 'none';
    bt.draw.textContent = cfg.data === 'custall' ? 'New subsamples' : 'New random draw';
  }

  /* ---------- plots and cards ---------- */
  const verdictCard = EVU.card(stage, 'How to read this result'); const vBox = h('div', { role: 'status', 'aria-live': 'polite' }); verdictCard.append(vBox);
  const row = h('div', { class: 'row' }); stage.append(row);
  const H = UI.plotCard(row, 'How well do the fits agree? ARI of every pair', { aspectFn: (w) => (w < 480 ? 1.3 : 1.55), margin: { l: 52, r: 14, t: 14, b: 44 }, label: 'Histogram of the adjusted Rand index of every pair of fits' }, 'One count per pair of fits. 1.0 means the two fits give the same groups; about 0 means no better than chance. The solid line is the mean (the stability), the dashed line is the class run.');
  const M = UI.plotCard(row, 'Which fits agree? Click a square', { aspectFn: () => 1, margin: { l: 38, r: 12, t: 12, b: 36 }, interactive: true, label: 'Heat map of the adjusted Rand index of every pair of fits' });
  const ramp = h('div', { class: 'ramp', 'aria-hidden': 'true' }); M.card.append(ramp);
  M.cap = h('div', { class: 'cap', html: 'Row i, column j: the ARI of fit i against fit j. Dark means they agree. Arrow keys move the selected pair. One pale row would be one odd fit.' }); M.card.append(M.cap);
  function drawRamp() { ramp.textContent = ''; ramp.append(h('span', { text: '0 or less' })); [0, 0.25, 0.5, 0.75, 1].forEach((t) => ramp.append(h('i', { style: { background: EVU.ramp(t) } }))); ramp.append(h('span', { text: '1' })); }

  H.plot.draw = (p) => {
    const col = p.col, lo = -0.2, hi = 1, w = 0.05, vals = res ? res.scores : [], counts = EVU.bin(vals, lo, hi, w), mx = Math.max(1, Math.max.apply(null, counts));
    p.xlim = [lo, hi]; p.ylim = [0, mx * 1.2]; p._layout();
    p.axes({ xlabel: 'ARI of a pair of fits', ylabel: 'number of pairs', xticks: [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1], xfmt: (v) => CLU.f(v, 1), yticks: ML.niceTicks(0, mx * 1.1, 4).filter((v) => Number.isInteger(v)), yfmt: (v) => CLU.n(v) });
    if (!res) { p.text((lo + hi) / 2, mx * 0.6, running ? 'computing…' : 'no result yet', { align: 'center', size: 14 }); return; }
    counts.forEach((k, i) => { if (k) p.rect(lo + i * w + w * 0.06, 0, lo + (i + 1) * w - w * 0.06, k, { fill: col.c[0], alpha: 0.85, stroke: col.surface, w: 1 }); });
    const cr = lastCfg && classRow(lastCfg); let ly = 0.97;
    if (cr) { p.seg(cr.mean, 0, cr.mean, mx * 1.2, { color: col.c[3], w: 2, dash: [6, 5] }); p.text(cr.mean, mx * 1.2 * ly, 'class ' + CLU.f(cr.mean, 3), { align: cr.mean > 0.8 ? 'right' : 'left', dx: cr.mean > 0.8 ? -6 : 6, size: 12, weight: 700, color: col.c[3], halo: true }); ly = 0.88; }
    p.seg(sum.mean, 0, sum.mean, mx * 1.2, { color: col.ink, w: 2.4 }); p.text(sum.mean, mx * 1.2 * (cr ? 0.78 : 0.97), 'mean ' + CLU.f(sum.mean, 3), { align: sum.mean > 0.8 ? 'right' : 'left', dx: sum.mean > 0.8 ? -6 : 6, size: 12.5, weight: 700, color: col.ink, halo: true });
    p.setLabel('Histogram of ' + sum.pairs + ' pair scores. Mean ' + CLU.f(sum.mean, 3) + ', lowest ' + CLU.f(sum.min, 3) + ', highest ' + CLU.f(sum.max, 3));
  };
  M.plot.draw = (p) => {
    const col = p.col, c = p.ctx, B = res ? res.B : cfg.B; p.xlim = [0, B]; p.ylim = [B, 0]; p._layout();
    const ticks = B <= 10 ? Array.from({ length: B }, (_, i) => i + 0.5) : [0.5, Math.round(B / 4) - 0.5, Math.round(B / 2) - 0.5, Math.round(3 * B / 4) - 0.5, B - 0.5];
    c.save(); c.fillStyle = col.muted; c.font = '11.5px ' + getComputedStyle(document.body).fontFamily; c.textAlign = 'center'; c.textBaseline = 'top'; ticks.forEach((v) => c.fillText(String(Math.round(v + 0.5)), p.X(v), p.m.t + p.ph + 5));
    c.textAlign = 'right'; c.textBaseline = 'middle'; ticks.forEach((v) => c.fillText(String(Math.round(v + 0.5)), p.m.l - 6, p.Y(v))); c.fillStyle = col.ink2; c.font = '600 12.5px ' + getComputedStyle(document.body).fontFamily; c.textAlign = 'center'; c.textBaseline = 'bottom'; c.fillText('fit number', p.m.l + p.pw / 2, p.H - 3); c.restore();
    if (!res) { p.text(B / 2, B / 2, running ? 'computing…' : 'no result yet', { align: 'center', size: 14 }); return; }
    const cell = p.pw / B;
    for (let i = 0; i < B; i++) for (let j = 0; j < B; j++) {
      const v = res.matrix[i][j], x = p.X(j), y = p.Y(i); c.fillStyle = i === j ? UI.alpha(col.axis, 0.25) : EVU.ramp(Math.max(0, Math.min(1, v))); c.fillRect(x, y, cell + 0.6, cell + 0.6);
      if (cell >= 30 && i !== j) { c.fillStyle = v > 0.55 ? '#ffffff' : col.ink; c.font = '600 ' + Math.min(12, cell / 3.2) + 'px ' + getComputedStyle(document.body).fontFamily; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(v.toFixed(2).replace('0.', '.').replace('1.00', '1'), x + cell / 2, y + cell / 2); }
    }
    c.save(); c.lineWidth = 2.4; c.strokeStyle = col.c[1]; [[sel[0], sel[1]], [sel[1], sel[0]]].forEach(([i, j]) => c.strokeRect(p.X(j) + 1, p.Y(i) + 1, cell - 2, cell - 2)); c.restore();
    p.setLabel('Heat map of the ARI of ' + B + ' fits against each other. Selected: fit ' + (sel[0] + 1) + ' against fit ' + (sel[1] + 1) + ', ARI ' + CLU.f(res.matrix[sel[0]][sel[1]], 3));
  };
  M.plot.on('down', (e) => { if (!res) return false; const j = Math.floor(e.x), i = Math.floor(e.y), B = res.B; if (i < 0 || j < 0 || i >= B || j >= B) return false; setSel(i === j ? (i + 1) % B : i, i === j ? i : j); return false; });
  M.plot.on('hover', (e) => { if (!res) return; const j = Math.floor(e.x), i = Math.floor(e.y), B = res.B; if (i < 0 || j < 0 || i >= B || j >= B) return UI.tip.hide(); UI.tip.show('<b>Fit ' + (i + 1) + ' against fit ' + (j + 1) + '</b><br>ARI ' + CLU.f(res.matrix[i][j], 3), e.cx, e.cy); });
  M.plot.canvas.tabIndex = 0; M.plot.canvas.style.touchAction = 'pan-y'; // a tap selects a pair, a drag still scrolls the page
  M.plot.canvas.addEventListener('keydown', (ev) => { if (!res) return; const d = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[ev.key]; if (!d) return; ev.preventDefault(); const B = res.B; let i = UI.clamp(sel[0] + d[0], 0, B - 1), j = UI.clamp(sel[1] + d[1], 0, B - 1); if (i === j) { if (d[0]) i = UI.clamp(i + d[0], 0, B - 1); else j = UI.clamp(j + d[1], 0, B - 1); } if (i !== j) setSel(i, j); });

  const FP = UI.plotCard(stage, 'Each fit on its own: how many clusters, how much noise', { aspectFn: (w) => (w < 480 ? 1.6 : 3.3), margin: { l: 52, r: 12, t: 22, b: 44 }, label: 'Noise share and number of clusters of every fit' }, 'One bar per fit. The bar is the share of that fit\'s rows labelled noise; the number above it is how many clusters the fit found (noise is not a cluster). A red 0 means the fit found nothing at all.');
  FP.plot.draw = (p) => {
    const col = p.col, B = res ? res.B : cfg.B; p.xlim = [0, B]; p.ylim = [0, 1.2]; p._layout();
    const every = B <= 10 ? 1 : 5, ticks = []; for (let i = 0; i < B; i++) if (i === 0 || (i + 1) % every === 0) ticks.push(i + 0.5);
    p.axes({ xticks: ticks, xfmt: (v) => String(Math.round(v + 0.5)), yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: (v) => Math.round(100 * v) + '%', xlabel: 'fit number', ylabel: 'noise share' });
    if (!sum) { p.text(B / 2, 0.6, running ? 'computing…' : 'no result yet', { align: 'center', size: 14 }); return; }
    sum.perFit.forEach((f, i) => { if (f.noise > 0) p.rect(i + 0.12, 0, i + 0.88, f.noise, { fill: col.muted, alpha: 0.75, stroke: col.surface, w: 1 }); p.text(i + 0.5, f.noise, String(f.k), { align: 'center', dy: -10, size: B > 12 ? 11.5 : 13, weight: 700, color: f.k === 0 ? col.bad : col.ink, halo: true }); });
    p.setLabel('Clusters found and noise share in each of ' + sum.B + ' fits: ' + sum.perFit.map((f, i) => 'fit ' + (i + 1) + ': ' + f.k + ' clusters, ' + CLU.pct(f.noise, 0) + ' noise').join('; '));
  };

  /* ---------- one pair, in words ---------- */
  const pc = EVU.card(stage, 'Two fits, side by side: what ARI counts');
  const pctl = h('div', { class: 'ctlrow' }); pc.append(pctl);
  const aS = UI.slider(pctl, { label: 'Fit A', min: 1, max: 20, step: 1, value: 1, fmt: (v) => String(Math.round(v)), onInput(v) { setSel(Math.round(v) - 1, sel[1]); } });
  const bS2 = UI.slider(pctl, { label: 'Fit B', min: 1, max: 20, step: 1, value: 2, fmt: (v) => String(Math.round(v)), onInput(v) { setSel(sel[0], Math.round(v) - 1); } });
  const pHead = h('p', { class: 'note' }); pc.append(pHead);
  const sc2 = h('div', { class: 'sc2' }); pc.append(sc2);
  const SA = UI.plotCard(sc2, 'Fit A', { aspectFn: (w) => (w < 360 ? 1.1 : 1.25), margin: { l: 58, r: 8, t: 8, b: 38 }, label: 'Scatter of the shared rows coloured by fit A' });
  const SB = UI.plotCard(sc2, 'Fit B', { aspectFn: (w) => (w < 360 ? 1.1 : 1.25), margin: { l: 58, r: 8, t: 8, b: 38 }, label: 'Scatter of the shared rows coloured by fit B' });
  const pTab = h('div', { class: 'tablewrap' }); pc.append(pTab); const pSay = UI.note(pc, '', 'callout'); pc.append(h('details', null, h('summary', { text: 'ARI in words, and the formula' }), h('p', { class: 'note', html: 'Take any <b>two customers</b>. In fit A they are in the same cluster or in different clusters, and the same for fit B. The fits <b>agree</b> about this pair when both say "together" or both say "apart". The <b>Rand index</b> is the share of pairs on which they agree. It is too generous, because two unrelated clusterings still agree on many pairs by luck, so the <b>adjusted</b> Rand index subtracts what luck gives: <span class="eq">ARI = (together in both − expected) ÷ (average of the two "together" counts − expected)</span>, with <span class="eq">expected = (together in A × together in B) ÷ all pairs</span>. 1 means the same groups, about 0 means luck, below 0 is worse than luck. Cluster numbers and colours do not matter: only who is with whom.' })));
  const ptable = h('table', { class: 't compact pairtab' }); pTab.append(ptable);
  const AXC = ML.retailLogStd();
  const tickSet = { orders: [1, 2, 5, 10, 20, 50, 100, 300], spend: [10, 100, 1000, 10000, 100000] };
  const zOf = (v, j) => (Math.log1p(v) - AXC.mean[j]) / AXC.sd[j];
  function drawPts(p, P, lab, rr) {
    const c = p.ctx, col = p.col, groups = new Map(); for (let i = 0; i < P.length; i++) { const k = lab[i] < 0 ? -1 : lab[i]; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(i); }
    c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip();
    Array.from(groups.keys()).sort((a, b) => (b < 0) - (a < 0) || a - b).forEach((k) => {
      const st = CLU.cls(k), r = k < 0 ? rr * 0.8 : rr; c.beginPath(); c.globalAlpha = k < 0 ? 0.8 : 0.72;
      groups.get(k).forEach((i) => { const x = p.X(P[i][0]), y = p.Y(P[i][1]); switch (st.shape) {
        case 'triangle': c.moveTo(x, y - r * 1.15); c.lineTo(x + r * 1.05, y + r * 0.8); c.lineTo(x - r * 1.05, y + r * 0.8); c.closePath(); break;
        case 'square': c.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8); break;
        case 'diamond': c.moveTo(x, y - r * 1.2); c.lineTo(x + r * 1.2, y); c.lineTo(x, y + r * 1.2); c.lineTo(x - r * 1.2, y); c.closePath(); break;
        case 'cross': c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x + r, y - r); c.lineTo(x - r, y + r); break;
        default: c.moveTo(x + r, y); c.arc(x, y, r, 0, 2 * Math.PI); } });
      if (st.shape === 'cross') { c.strokeStyle = k < 0 ? col.muted : st.color; c.lineWidth = 1.6; c.lineCap = 'round'; c.stroke(); } else { c.fillStyle = st.color; c.fill(); }
    });
    c.restore();
  }
  let pair = null;
  function scatterDraw(which) {
    return (p) => {
      const d = data, P = pair ? pair.rows.map((i) => d.P[i]) : [], lab = pair ? pair[which] : [];
      if (d.id.indexOf('cust') === 0) { p.xlim = [-1.4, 5.7]; p.ylim = [-4.3, 5.1]; p._layout(); const mk = (arr, j) => arr.map((v) => zOf(v, j)); const xt = mk(tickSet.orders, 1), yt = mk(tickSet.spend, 2); p.axes({ xticks: xt, yticks: yt, xfmt: (v) => String(tickSet.orders[xt.findIndex((q) => Math.abs(q - v) < 1e-9)] || ''), yfmt: (v) => { const t = tickSet.spend[yt.findIndex((q) => Math.abs(q - v) < 1e-9)]; return t == null ? '' : t >= 1000 ? '£' + (t / 1000) + 'k' : '£' + t; }, xlabel: 'orders (log scale)', ylabel: 'spend (log scale)' }); }
      else { p.xlim = [-5, 5]; p.ylim = [-4, 4.6]; p._layout(); p.axes({ xlabel: 'x', ylabel: 'y', xfmt: (v) => String(v), yfmt: (v) => String(v) }); }
      if (!pair) { p.text((p.vx[0] + p.vx[1]) / 2, (p.vy[0] + p.vy[1]) / 2, 'no result yet', { align: 'center', size: 14 }); return; }
      drawPts(p, P, lab, d.n > 2000 ? 2.1 : d.cust ? 2.6 : 3.4);
    };
  }
  SA.plot.draw = scatterDraw('a'); SB.plot.draw = scatterDraw('b');
  const f0 = (v) => CLU.n(v);
  function renderPair() {
    if (!res) { pair = null; pHead.textContent = 'Run an experiment first.'; ptable.textContent = ''; pSay.textContent = ''; SA.plot.redraw(); SB.plot.redraw(); return; }
    const B = res.B; aS.setRange(1, B); bS2.setRange(1, B); aS.set(sel[0] + 1); bS2.set(sel[1] + 1); pair = pairInfo(res, sel[0], sel[1]);
    const nm = (k, nz) => k + ' cluster' + (k === 1 ? '' : 's');
    SA.card.querySelector('h3').textContent = 'Fit ' + (sel[0] + 1) + ': ' + nm(pair.kA); SB.card.querySelector('h3').textContent = 'Fit ' + (sel[1] + 1) + ': ' + nm(pair.kB);
    pHead.innerHTML = 'The same <b>' + f0(pair.n) + ' rows</b> ' + (res.subs ? '(the rows that both subsamples contain) ' : '') + 'coloured by fit ' + (sel[0] + 1) + ' and by fit ' + (sel[1] + 1) + '. Colours and numbers are arbitrary: look at who sits with whom. Grey crosses are noise. Click a square in the heat map, or move the two sliders, to compare other fits.';
    ptable.textContent = ''; const t = (x, y) => h('td', { text: x }), th = (x) => h('th', { scope: 'col', text: x });
    ptable.append(h('thead', null, h('tr', null, th('Pairs of rows'), th('together in fit ' + (sel[1] + 1)), th('apart in fit ' + (sel[1] + 1)))), h('tbody', null,
      h('tr', null, h('th', { scope: 'row', text: 'together in fit ' + (sel[0] + 1) }), t(f0(pair.both)), t(f0(pair.aOnly))), h('tr', null, h('th', { scope: 'row', text: 'apart in fit ' + (sel[0] + 1) }), t(f0(pair.bOnly)), t(f0(pair.neither)))));
    pSay.innerHTML = 'There are <b>' + f0(pair.T) + '</b> pairs of rows. The fits agree on <b>' + f0(pair.agree) + '</b> of them (' + CLU.pct(pair.rand, 1) + ', the Rand index). Two unrelated clusterings with these cluster sizes would put <b>' + f0(pair.expected) + '</b> pairs together in both by luck. <span class="eq">ARI = (' + f0(pair.both) + ' − ' + f0(pair.expected) + ') ÷ ((' + f0(pair.A) + ' + ' + f0(pair.B) + ') ÷ 2 − ' + f0(pair.expected) + ') = ' + CLU.f(pair.ari, 3) + '</span>' + (Math.abs(pair.ari - res.matrix[sel[0]][sel[1]]) < 1e-9 ? ', the number in the heat map.' : '.');
    SA.plot.redraw(); SB.plot.redraw();
  }
  function setSel(i, j) { sel = [i, j]; M.plot.redraw(); renderPair(); }

  /* ---------- stability against K ---------- */
  const SW = UI.plotCard(stage, 'Stability against K (K-means, 10 random 80% subsamples, 3 starts)', { aspectFn: (w) => (w < 480 ? 1.25 : 2.1), margin: { l: 52, r: 14, t: 14, b: 44 }, hover: true, label: 'K-means stability against K' }, 'Mean ARI of 10 fits on random 80% subsamples, for K = 2 to 8, on the data selected above. The dashed line is the class run on all 5,852 customers (scikit-learn): stability falls as K grows, and K = 5 is the largest K above 0.9.');
  UI.legend(SW.card, [{ label: 'this page (fresh fits)', color: 'var(--c1)', shape: 'circle' }, { label: 'class run, all 5,852 customers', color: 'var(--c4)', shape: 'diamond' }]);
  const swPg = UI.progress(SW.card), swBox = SW.card.lastElementChild, swNote = UI.note(SW.card, '', 'callout');
  SW.plot.draw = (p) => {
    const col = p.col, sw = sweeps[ck(cfg.data)] || {}, vs = KSWEEP.filter((k) => sw[k]).map((k) => sw[k].mean), cust = DATA[cfg.data].cust;
    const lo = Math.max(0, Math.floor((Math.min.apply(null, vs.concat(cust ? [0.78] : [1])) - 0.05) * 10) / 10);
    p.xlim = [1.6, 8.4]; p.ylim = [Math.min(lo, 0.7), 1.03]; p._layout();
    p.axes({ xticks: KSWEEP, xlabel: 'Number of clusters K', ylabel: 'mean ARI (stability)', xfmt: (v) => String(v), yfmt: (v) => CLU.f(v, 2) }); p.seg(1.6, 0.9, 8.4, 0.9, { color: col.good, w: 1.2, dash: [2, 5] }); p.text(8.35, 0.9, '0.9', { align: 'right', dy: -8, size: 11.5, color: col.good, weight: 700, halo: true });
    if (cust) { p.line(KSWEEP.map((k) => [k, CLASS_K[k]]), { color: col.c[3], w: 2, dash: [6, 5] }); KSWEEP.forEach((k) => p.dot(k, CLASS_K[k], { fill: col.surface, stroke: col.c[3], lw: 2, r: 4.5, shape: 'diamond' })); }
    const pts = KSWEEP.filter((k) => sw[k]).map((k) => [k, sw[k].mean]); p.line(pts, { color: col.c[0], w: 2.8 }); pts.forEach((q) => p.dot(q[0], q[1], { fill: col.c[0], r: 5.5, shape: 'circle' }));
    if (cfg.method === 'kmeans' && sw[cfg.K]) p.ring(cfg.K, sw[cfg.K].mean, 11, { color: col.ink, w: 2 });
    p.setLabel('K-means stability against K: ' + KSWEEP.filter((k) => sw[k]).map((k) => 'K ' + k + ' ' + CLU.f(sw[k].mean, 3)).join(', '));
  };
  SW.plot.on('hover', (e) => { const k = Math.round(e.x), sw = sweeps[ck(cfg.data)] || {}; if (k < 2 || k > 8) return UI.tip.hide(); UI.tip.show('<b>K = ' + k + '</b><br>this page ' + (sw[k] ? CLU.f(sw[k].mean, 3) + ' (lowest pair ' + CLU.f(sw[k].min, 3) + ')' : '…') + (DATA[cfg.data].cust ? '<br>class run ' + CLU.f(CLASS_K[k], 3) : ''), e.cx, e.cy); });
  function renderSweepNote() {
    const sw = sweeps[ck(cfg.data)] || {}, done = KSWEEP.every((k) => sw[k]), cust = DATA[cfg.data].cust;
    if (!done) { swNote.innerHTML = 'The K sweep runs after the main experiment (about ' + (cfg.data === 'custall' ? '2 s' : '0.5 s') + ').'; return; }
    const best = KSWEEP.filter((k) => sw[k].mean >= 0.9), big = best.length ? Math.max.apply(null, best) : null;
    swNote.innerHTML = cust ? 'On this data the largest K with a stability of 0.9 or more is <b>' + (big == null ? 'none' : 'K = ' + big) + '</b> (class run: K = 5). ' + (cfg.data === 'cust1500' ? 'A sample of 1,500 gives lower and noisier stability than all 5,852 customers, because every cluster has fewer rows.' : 'Fresh fits differ from the class run by a few hundredths.') : 'The true number of groups is ' + (cfg.data === 'toy3' ? '3' : cfg.data === 'toymoons' ? '2' : 'none (one blob)') + '. ' + (cfg.data === 'toyblob' ? 'There is nothing to find, so stability falls whenever K is not tiny. Compare with the three round groups.' : cfg.data === 'toy3' ? 'Stability peaks at the right K and falls when K cuts a real group in two.' : 'K-means is quite stable at K = 2 and still wrong: look at the ARI against the true groups.');
  }

  /* ---------- class run table ---------- */
  const tc = EVU.card(stage, 'The class run, beside what this page computes');
  const tbody = h('tbody'), thead = h('thead'); thead.append(h('tr', null, ['Setting', 'Class run: mean (lowest to highest)', 'Noise in the fits', 'This page, 1,500 sample', 'This page, all 5,852'].map((s) => h('th', { scope: 'col', text: s }))));
  tc.append(h('div', { class: 'tablewrap' }, h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'Stability of the class run next to the stability computed on this page' }), thead, tbody)));
  UI.note(tc, 'The class run is one scikit-learn run on all 5,852 customers (scikit-learn 1.9.1, random 80% subsamples of 4,681 customers, 3 starts for K-means and the mixture). Fresh fits on this page use other random starts and, on the sample, 1,500 customers instead of 5,852: they agree to within a few hundredths for all customers, and less well for a sample. A cell stays empty until you run that setting here. On all 5,852 customers HDBSCAN takes about 0.5 s a fit.', 'callout');
  function renderTable() {
    tbody.textContent = ''; const cur = lastCfg && classRow(lastCfg);
    CLASS_ROWS.forEach((r) => {
      const cell = (kind) => { const v = last[r.key] && last[r.key][kind]; return h('td', null, v ? [CLU.f(v.mean, 3) + ' (' + CLU.f(v.min, 2) + ')', h('small', { text: (v.noise > 0 ? 'noise ' + CLU.pct(v.noise, 0) + ', ' : '') + v.B + ' fits' + (v.starts ? ', ' + v.starts + ' start' + (v.starts > 1 ? 's' : '') : '') })] : '–'); };
      tbody.append(h('tr', { class: r === cur ? 'cur' : '' }, h('td', { style: { textAlign: 'left' } }, [r.label, h('small', { text: (r.mode === 'samples' ? 'across samples: ' : 'across runs: ') + r.how })]), h('td', null, [CLU.f(r.mean, 3) + ' (' + CLU.f(r.min, 3) + ' to ' + CLU.f(r.max, 3) + ')']), h('td', { text: r.noise === 0 ? '0%' : r.noise === 1 ? '100%, no clusters' : CLU.pct(r.noise, 1) + ', ' + r.clusters + ' clusters' }), cell('cust1500'), cell('custall')));
    });
  }

  /* ---------- running ---------- */
  const T0 = () => performance.now();
  const estimate = () => { if (cfg.data !== 'custall' || cfg.method !== 'hdbscan') return ''; return cfg.mode === 'samples' ? 'HDBSCAN on 4,681 customers takes about 0.5 s a fit: this run takes about ' + Math.round(0.5 * cfg.B) + ' s.' : 'One HDBSCAN fit on all customers takes about 0.8 s.'; };
  function snapshot(over) { return Object.assign({}, cfg, over || {}); }
  function setRunning(on) { running = on; bt.again.disabled = on; bt.draw.disabled = on; bt.rep.disabled = on; bt.stop.disabled = !on; }
  function stopAll() { my++; [job, sweepJob, repJob].forEach((j) => { if (j) j.stop(); }); job = sweepJob = repJob = null; setRunning(false); status.textContent = 'Stopped.'; swPg.set(0); }
  function run(debounced) {
    clearTimeout(timer); if (debounced) { timer = setTimeout(() => run(), 220); return; }
    [job, sweepJob, repJob].forEach((j) => { if (j) j.stop(); }); const id = ++my, c = snapshot(); data = dataFor(c.data, c.draw); res = null; sum = null; err = ''; repeats = null; pair = null; runMs = null; sel = [0, 1];
    setRunning(true); pg.set(0); swPg.set(0); status.textContent = estimate(); renderAll(); const t0 = T0();
    function* g() {
      try {
        const gen = runGen(c, data); let r; while (!(r = gen.next()).done) { if (id !== my) return; yield r.value; }
        if (id !== my) return; res = r.value; sum = summarise(res, c, data); lastCfg = c; runMs = T0() - t0; remember(c, sum); renderAll();
      } catch (e) { if (id !== my) return; err = e.message; res = null; sum = null; renderAll(); }
    }
    job = EVU.job(g(), { progress: pg, done() { if (id !== my) return; job = null; setRunning(false); status.textContent = err ? '' : (runMs / 1000 < 0.05 ? 'Done.' : 'Done in ' + (runMs / 1000).toFixed(1) + ' s.'); startSweep(id); } });
  }
  function remember(c, s) {
    const kind = c.data === 'custall' ? 'custall' : c.data === 'cust1500' ? 'cust1500' : null; if (!kind) return;
    CLASS_ROWS.forEach((r) => { if (classRow(c) === r) { last[r.key] = last[r.key] || {}; last[r.key][kind] = { mean: s.mean, min: s.min, noise: s.noise, B: s.B, starts: isRandom(c.method) ? c.starts : 0 }; } });
  }
  function startSweep(id) {
    const key = ck(cfg.data), sw = sweeps[key] = sweeps[key] || {}; if (KSWEEP.every((k) => sw[k])) { swBox.style.display = 'none'; renderSweepNote(); SW.plot.redraw(); return; }
    const c = snapshot(), d = dataFor(c.data, c.draw);
    function* g() {
      for (let t = 0; t < KSWEEP.length; t++) {
        const K = KSWEEP[t]; if (sw[K]) continue; const gen = ML.subsampleStabilityGen(d.X, (rows, i) => ML.kmeans(rows, K, { nInit: SWEEP_STARTS, seed: i + 1 }).labels, { B: SWEEP_B, frac: FRAC, seed: c.draw + 1 }); let r;
        while (!(r = gen.next()).done) { if (id !== my) return; yield (t + r.value) / KSWEEP.length; }
        sw[K] = { mean: r.value.mean, min: r.value.min }; SW.plot.redraw(); renderSweepNote();
      }
    }
    swBox.style.display = ''; swPg.set(0); renderSweepNote(); sweepJob = EVU.job(g(), { progress: swPg, done() { if (id === my) { sweepJob = null; swBox.style.display = 'none'; renderSweepNote(); SW.plot.redraw(); } } });
  }
  function repeat() {
    if (running) return; [job, sweepJob].forEach((j) => { if (j) j.stop(); }); const id = ++my, c = snapshot(); setRunning(true); pg.set(0); repeats = null; status.textContent = 'Repeating on 5 other random draws…'; renderReadouts();
    function* g() {
      const means = [], noise = []; try {
        for (let t = 1; t <= 5; t++) {
          const cc = Object.assign({}, c, { draw: c.draw + t }), d = dataFor(cc.data, cc.draw), gen = runGen(cc, d); let r;
          while (!(r = gen.next()).done) { if (id !== my) return; yield (t - 1 + r.value) / 5; }
          means.push(r.value.mean); noise.push(r.value.noiseShare);
        }
        repeats = { means, noise, lo: Math.min.apply(null, means), hi: Math.max.apply(null, means), avg: means.reduce((a, b) => a + b, 0) / 5 }; err = '';
      } catch (e) { err = e.message; }
      renderAll();
    }
    repJob = EVU.job(g(), { progress: pg, done() { if (id !== my) return; repJob = null; setRunning(false); status.textContent = err ? '' : 'Repeated on 5 other random draws.'; startSweep(id); } });
  }

  /* ---------- rendering ---------- */
  const f3 = (v) => CLU.f(v, 3);
  function renderReadouts() {
    const c = lastCfg || cfg, d = data, cr = lastCfg && classRow(lastCfg);
    R.set('cfg', res ? (METHODS[c.method] + (c.method === 'hdbscan' ? ', mcs ' + c.mcs : ', K = ' + c.K)) : '…');
    if (!res) { ['fits', 'rows', 'mean', 'min', 'max', 'noise', 'cl', 'truth', 'class', 'time'].forEach((id) => R.set(id, running ? '…' : '–')); R.set('rep', repeats ? f3(repeats.avg) + ' (' + f3(repeats.lo) + ' to ' + f3(repeats.hi) + ')' : '–'); return; }
    R.set('fits', sum.B + ' fits, ' + sum.pairs + ' pairs'); R.set('rows', c.mode === 'samples' ? CLU.n(sum.m) + ' of ' + CLU.n(sum.n) + ' (' + Math.round(100 * c.frac) + '%)' : CLU.n(sum.n) + ' (all rows)');
    const v = verdictOf(sum, c); R.set('mean', f3(sum.mean), v.level === 'ok' ? 'good' : v.level === 'warn' ? 'warn' : 'bad'); R.set('min', f3(sum.min)); R.set('max', f3(sum.max));
    R.set('noise', CLU.pct(sum.noise, 1), sum.noise >= 0.9 ? 'bad' : sum.noise >= 0.5 ? 'warn' : ''); R.set('cl', (sum.cMin === sum.cMax ? String(sum.cMin) : sum.cMin + ' to ' + sum.cMax) + (sum.empty ? ' (' + sum.empty + ' fits: none)' : ''), sum.empty ? 'bad' : '');
    R.set('truth', sum.truth == null ? (DATA[c.data].truth === false ? 'no groups to find' : '–') : f3(sum.truth)); R.set('class', cr ? f3(cr.mean) + ' (' + f3(cr.min) + ' to ' + f3(cr.max) + ')' : '–');
    R.set('rep', repeats ? f3(repeats.avg) + ' (' + f3(repeats.lo) + ' to ' + f3(repeats.hi) + ')' : 'press Repeat 5 times'); R.set('time', runMs < 1000 ? Math.round(runMs) + ' ms' : (runMs / 1000).toFixed(1) + ' s');
  }
  function renderVerdict() {
    vBox.textContent = '';
    if (err) { vBox.append(h('div', { class: 'alert bad' }, h('b', { class: 'hd', text: 'This fit failed.' }), h('p', { text: err + ' Try fewer clusters, another sample, or more starts.' }))); return; }
    if (!res) { vBox.append(h('p', { class: 'note', text: running ? 'Fitting… the plots fill in when the fits are done.' : 'Choose a setting.' })); return; }
    const c = lastCfg, v = verdictOf(sum, c), cr = classRow(c), parts = [];
    parts.push(h('div', { class: 'alert ' + v.level }, h('b', { class: 'hd', text: METHODS[c.method] + (c.method === 'hdbscan' ? ' (min_cluster_size ' + c.mcs + ')' : ', K = ' + c.K) + ' on ' + DATA[c.data].label.replace(/^Customers: /, '').replace(/^Toy: /, '') + ': ' + v.head }), v.out.map((t) => h('p', { html: t }))));
    if (cr) parts.push(h('p', { class: 'note', html: 'Class run, same setting: <b>' + f3(cr.mean) + '</b> (lowest pair ' + f3(cr.min) + ', highest ' + f3(cr.max) + '). ' + (c.data === 'cust1500' ? 'Your fresh fits on a 1,500 sample give <b>' + f3(sum.mean) + '</b>' : c.data === 'custall' ? 'Your fresh fits on all 5,852 customers give <b>' + f3(sum.mean) + '</b>' : '') + (cr.key === 'hdb300' ? ': in the class run too, HDBSCAN found no cluster in 20 of 20 subsamples, so its 1.000 is the stability of an empty answer.' : '. Press <i>Repeat 5 times</i> to see how much the number moves from draw to draw.') }));
    if (c.method === 'hdbscan' && c.data === 'cust1500') parts.push(h('p', { class: 'note', html: '<b>Sample caveat.</b> min_cluster_size counts rows. ' + c.mcs + ' rows are <b>' + CLU.pct(c.mcs / sum.m, 1) + '</b> of the ' + CLU.n(sum.m) + ' rows in each fit here, but only ' + CLU.pct(c.mcs / 4681, 1) + ' of the 4,681 rows of an 80% subsample of all customers. On a small sample the same min_cluster_size is a much bigger demand, so HDBSCAN can throw everything away and show a meaningless stability of 1.000.' }));
    if (c.method === 'hdbscan' && c.mode === 'samples' && sum.empty > 0 && c.frac < 0.9 && c.data === 'custall') parts.push(h('p', { class: 'note', html: '<b>Edge effect.</b> The same min_cluster_size is a smaller share of the rows when you keep more of them. Set <i>Rows kept in each subsample</i> to 90%: min_cluster_size 300 then finds two clusters (about 80% noise) in most subsamples. A subsample can still come out empty, so the stability drops below 1.000 and depends on the draw (try New subsamples).' }));
    if (c.mode === 'runs' && isRandom(c.method) && c.starts === 1) parts.push(h('p', { class: 'note', html: 'One start per fit is what the class seed-to-seed run used. Set <i>Starts per fit</i> to 10: the best of ten starts is almost always the same optimum, and the stability rises.' }));
    if (repeats) parts.push(h('p', { class: 'note', html: '<b>5 other random draws</b> of the same setting gave mean ARI ' + repeats.means.map(f3).join(', ') + ' (range ' + f3(repeats.lo) + ' to ' + f3(repeats.hi) + '). The stability you read from one run is itself a noisy estimate.' }));
    vBox.append(...parts);
  }
  function renderAll() { renderReadouts(); renderVerdict(); renderTable(); H.plot.redraw(); M.plot.redraw(); FP.plot.redraw(); SW.plot.redraw(); renderPair(); renderSweepNote(); }
  window.addEventListener('themechange', () => { drawRamp(); });

  syncControls(); drawRamp(); setRunning(false); run();
})();
