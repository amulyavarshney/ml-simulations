/* Where K-means fails: six datasets, K-means next to a Gaussian mixture and hierarchical clustering, each scored with the adjusted Rand index. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const N = 300, NINIT_GMM = 50, NINIT_KM = 10, STRAY = 6, PURE = 0.75, NSEEDS = 20;
  const DATASETS = {
    blobs: { label: 'Round blobs of equal size', K: 3, noun: 'blob', make: (seed) => ML.toyBlobs(N, seed, { k: 3, sd: 0.65 }) },
    unequal: { label: 'Unequal sizes and spreads', K: 3, noun: 'group', make: (seed) => ML.toyUnequal(N, seed) },
    stretched: { label: 'Long, thin, tilted groups', K: 3, noun: 'strip', make: (seed) => ML.toyStretched(N, seed) },
    moons: { label: 'Two moons', K: 2, noun: 'moon', make: (seed) => ML.toyMoons(N, seed) },
    outliers: { label: 'Blobs with far outliers', K: 3, noun: 'blob', make: (seed, o) => ML.toyOutliers(N, seed, { nOut: o.nOut }) },
    units: { label: 'One feature in huge units', K: 4, noun: 'blob', make: (seed) => ML.toyBlobs(N, seed, { k: 4, sd: 0.65 }) },
  };
  /** the points as the methods see them: z = (x - mu) * a for every column. Only "units" changes them: x times the scale, then optionally standardised. */
  function prepare(name, X, o) {
    if (name !== 'units') return { Xs: X, a: [1, 1], mu: [0, 0] };
    const sc = o.scale, raw = X.map((p) => [p[0] * sc, p[1]]);
    if (!o.std) return { Xs: raw, a: [sc, 1], mu: [0, 0] };
    const s = ML.standardise(raw); return { Xs: s.Z, a: [sc / s.sd[0], 1 / s.sd[1]], mu: [s.mean[0] / sc, s.mean[1]] };
  }
  const back = (pr, z) => [z[0] / pr.a[0] + pr.mu[0], z[1] / pr.a[1] + pr.mu[1]];
  const backCov = (pr, S) => [[S[0][0] / (pr.a[0] * pr.a[0]), S[0][1] / (pr.a[0] * pr.a[1])], [S[1][0] / (pr.a[0] * pr.a[1]), S[1][1] / (pr.a[1] * pr.a[1])]];
  function makeData(name, seed, o) { const d = DATASETS[name].make(seed, o), pr = prepare(name, d.X, o); return { X: d.X, y: d.y, pr, Xs: pr.Xs, K0: DATASETS[name].K, noun: DATASETS[name].noun }; }
  const kmSeed = (seed) => 7 + seed;
  function fitKmeans(Xs, K, seed) { const r = ML.kmeans(Xs, K, { nInit: NINIT_KM, seed: kmSeed(seed) }); return { labels: r.labels, centers: r.centers, inertia: r.inertia }; }
  function fitHier(tree, K) { return { labels: ML.hcutK(tree, K) }; }
  /** the mixture as a generator (yields the fraction done, returns the fit, or {error} when every start collapsed) */
  function* fitGmm(Xs, K, seed) {
    try {
      const g = ML.gmmGen(Xs, K, { cov: 'full', nInit: NINIT_GMM, seed: kmSeed(seed) }); let r;
      while (!(r = g.next()).done) yield r.value;
      return { labels: r.value.labels, model: r.value };
    } catch (e) { return { error: e.message }; }
  }
  /** score and describe a labelling against the true groups. y < 0 marks outliers: they are not scored. */
  function analyse(y, lab, K) {
    const reg = []; for (let i = 0; i < y.length; i++) if (y[i] >= 0) reg.push(i);
    const yy = reg.map((i) => y[i]), ll = reg.map((i) => lab[i]); let G = 0; yy.forEach((v) => { if (v + 1 > G) G = v + 1; });
    const ari = ML.ari(yy, ll), sizes = ML.clusterSizes(lab, K), tab = Array.from({ length: K }, () => new Array(G).fill(0)), gsize = new Array(G).fill(0);
    reg.forEach((i) => { tab[lab[i]][y[i]]++; gsize[y[i]]++; });
    let stray = 0, strayPts = 0, mixed = 0, broken = 0;
    for (let c = 0; c < K; c++) {
      if (sizes[c] > 0 && sizes[c] <= STRAY) { stray++; strayPts += sizes[c]; continue; }
      const tot = tab[c].reduce((a, b) => a + b, 0); if (tot > 0 && Math.max.apply(null, tab[c]) / tot < PURE) mixed++;
    }
    for (let g = 0; g < G; g++) { let m = 0; for (let c = 0; c < K; c++) if (tab[c][g] > m) m = tab[c][g]; if (gsize[g] > 0 && m / gsize[g] < PURE) broken++; }
    // points that sit in a cluster whose majority belongs to a different true group
    let wrong = 0; for (let c = 0; c < K; c++) { let b = 0; for (let g = 1; g < G; g++) if (tab[c][g] > tab[c][b]) b = g; for (let g = 0; g < G; g++) if (g !== b) wrong += tab[c][g]; }
    return { ari, K, G, sizes, tab, stray, strayPts, mixed, broken, wrong, nReg: reg.length };
  }
  const fmtAri = (v) => (Math.abs(v) < 0.005 ? '0.00' : v.toFixed(2).replace('-', '−'));
  /** one sentence about a labelling, made only from the numbers in `an` */
  function verdict(an, noun) {
    const word = an.ari >= 0.9 ? 'Works' : an.ari >= 0.6 ? 'Partly right' : 'Fails', pl = (k, s, p) => k + ' ' + (k === 1 ? s : p), parts = [];
    if (an.stray) parts.push(pl(an.stray, 'cluster holds', 'clusters hold') + ' only ' + pl(an.strayPts, 'stray point', 'stray points'));
    if (an.broken) parts.push(an.broken + ' of ' + an.G + ' true ' + noun + 's ' + (an.broken === 1 ? 'is' : 'are') + ' split between clusters');
    if (an.mixed) parts.push(an.mixed + ' of ' + an.K + ' clusters ' + (an.mixed === 1 ? 'mixes' : 'mix') + ' different true ' + noun + 's');
    if (!parts.length && an.ari < 0.9 && an.wrong) parts.push(an.wrong + ' of ' + an.nReg + ' points sit in a cluster that mostly holds a different true ' + noun);
    return { word, text: 'ARI ' + fmtAri(an.ari) + (parts.length ? ': ' + parts.join('; ') : '') + '.' };
  }
  /** which colour each found cluster gets, so that a cluster that matches a true group wears that group's colour */
  function matchColours(y, lab, K) {
    let G = 0; y.forEach((v) => { if (v + 1 > G) G = v + 1; });
    const tab = Array.from({ length: K }, () => new Array(G).fill(0)), pairs = [];
    y.forEach((v, i) => { if (v >= 0) tab[lab[i]][v]++; });
    for (let c = 0; c < K; c++) for (let g = 0; g < G; g++) pairs.push([tab[c][g], c, g]);
    pairs.sort((p, q) => q[0] - p[0] || p[1] - q[1]);
    const colour = new Array(K).fill(-1), used = new Set();
    pairs.forEach(([v, c, g]) => { if (v > 0 && colour[c] < 0 && !used.has(g)) { colour[c] = g; used.add(g); } });
    let nx = 0; for (let c = 0; c < K; c++) if (colour[c] < 0) { while (used.has(nx)) nx++; colour[c] = nx; used.add(nx); }
    return colour;
  }
  /** share of the K-means inertia that comes from the outliers, and how far they pull the centres (mean distance to the centres fitted without them) */
  function outlierEffect(d, km, K, seed) {
    let tot = 0, out = 0, nOut = 0; d.Xs.forEach((p, i) => { const c = km.centers[km.labels[i]], q = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2; tot += q; if (d.y[i] < 0) { out += q; nOut++; } });
    if (!nOut) return { nOut: 0, share: 0, shift: 0 };
    const reg = d.Xs.filter((p, i) => d.y[i] >= 0), clean = fitKmeans(reg, K, seed); let shift = 0;
    clean.centers.forEach((c) => { let b = Infinity; km.centers.forEach((m) => { const q = Math.hypot(c[0] - m[0], c[1] - m[1]); if (q < b) b = q; }); shift += b; });
    return { nOut, share: out / tot, shift: shift / K };
  }
  /** one full pass on one data set: used by the page (default seed) and by the 20-seed check. Returns the three ARIs (gmm: NaN if it could not be fitted). */
  function allAri(name, seed, o, K, link) {
    const d = makeData(name, seed, o), km = fitKmeans(d.Xs, K, seed), tree = ML.hclust(d.Xs, link), hi = fitHier(tree, K); let gm = NaN;
    const g = fitGmm(d.Xs, K, seed); let r; while (!(r = g.next()).done); if (!r.value.error) gm = analyse(d.y, r.value.labels, K).ari;
    return { km: analyse(d.y, km.labels, K).ari, gmm: gm, hier: analyse(d.y, hi.labels, K).ari };
  }
  const API = { N, NINIT_GMM, NINIT_KM, NSEEDS, DATASETS, prepare, makeData, fitKmeans, fitHier, fitGmm, analyse, verdict, matchColours, outlierEffect, allAri, fmtAri };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('clustering/kmeans-fails');
  const h = UI.h;
  let name = 'blobs', seed = 1, K = 3, scale = 100, nOut = 6, std = false, link = 'single';
  let D = null, tree = null, treeKey = '', R = {}, gmmJob = null, gmmGen = 0, checkJob = null, checkGen = 0, revealed = false;

  const style = h('style', { text: '.kf-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin: 2px 6px 8px; } .kf-head h3 { margin: 0 !important; } .kf-ari { font: 700 13.5px var(--mono); font-variant-numeric: tabular-nums; padding: 2px 9px; border-radius: 999px; border: 1px solid var(--line); background: var(--surface); white-space: nowrap; } .kf-ari.good { color: var(--good); border-color: var(--good); } .kf-ari.warn { color: var(--warn); border-color: var(--warn); } .kf-ari.bad { color: var(--bad); border-color: var(--bad); } .kf-verdict { margin: 8px 6px 0; font-size: 14px; color: var(--ink2); min-height: 3.1em; } .kf-verdict b { color: var(--ink); } .kf-lesson { padding: 14px 18px 16px; } .kf-lesson h3 { font-size: 15px; margin-bottom: 6px; } .kf-lesson p { margin: 6px 0; font-size: 14.5px; color: var(--ink2); } .kf-lesson p b { color: var(--ink); }' });
  document.head.append(style);

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first', q: 'K-means is run on the <b>two moons</b> (two curved groups that wrap around each other) with K = 2. What will its two clusters look like?',
    options: ['One cluster per moon', 'A straight cut: each cluster takes half of each moon', 'One cluster takes almost everything'], answer: 1,
    reveal: 'Press a button to see the answer.',
    onReveal() { revealed = true; setData('moons'); box.querySelector('.reveal').innerHTML = revealText(); },
  });
  function revealText() {
    const a = R.km && name === 'moons' ? R.km.an : null;
    return '<b>A straight cut.</b> K-means gives every point to its nearest centre, so the border between two clusters is always a straight line. A moon is curved, so a straight line cannot follow it. ' + (a ? 'The page now shows it: K-means gets ARI <b>' + fmtAri(a.ari) + '</b> (1.00 is perfect, 0 is no better than chance). Single linkage, on the right, follows the curve.' : '');
  }

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'Data');
  const dsSel = UI.select(c1, { label: 'Data set', value: name, options: Object.keys(DATASETS).map((k) => ({ value: k, label: DATASETS[k].label })), onChange(v) { setData(v); } });
  const seedS = UI.slider(c1, { label: 'Data seed (which random points)', min: 1, max: 30, step: 1, value: seed, fmt: (v) => String(Math.round(v)), onInput(v) { seed = Math.round(v); compute(); } });
  const scaleS = UI.slider(c1, { label: 'Multiply feature x by', min: 1, max: 1000, step: 0.01, log: true, value: scale, fmt: (v) => (v < 10 ? (+v.toFixed(1)).toString() : String(Math.round(v))), help: 'Same blobs, but x is measured in bigger units. The plots still show the original x.', onInput(v) { scale = v < 10 ? Math.round(v * 10) / 10 : Math.round(v); compute(); } });
  const stdC = UI.check(c1, { label: 'Standardise x and y first', value: std, help: 'Rescale both features to mean 0 and standard deviation 1 before clustering.', onChange(v) { std = v; compute(); } });
  const outS = UI.slider(c1, { label: 'Number of outliers', min: 0, max: 8, step: 1, value: nOut, fmt: (v) => String(Math.round(v)), help: 'Far-away points added to the three blobs. They are not scored.', onInput(v) { nOut = Math.round(v); compute(); } });
  const c2 = UI.panel(side, 'Methods');
  const kS = UI.slider(c2, { label: 'Number of clusters K', min: 2, max: 8, step: 1, value: K, fmt: (v) => String(Math.round(v)), onInput(v) { K = Math.round(v); compute(); } });
  const linkSeg = UI.seg(c2, { label: 'Hierarchical clustering uses', value: link, options: [{ value: 'single', label: 'Single linkage' }, { value: 'ward', label: 'Ward' }], onChange(v) { link = v; compute(); }, help: 'Single: join the two clusters whose nearest points are closest. Ward: join the pair that raises the within-cluster spread least.' });
  const c3 = UI.panel(side, 'At these settings');
  const Rd = UI.read(c3, [{ id: 'groups', label: 'True groups, and the K you chose' }, { id: 'ak', label: 'K-means: ARI' }, { id: 'ag', label: 'GMM: ARI' }, { id: 'ah', label: 'Hierarchical: ARI' }, { id: 'spread', label: 'Spread of x and y the methods see' }, { id: 'out', label: 'Outliers: share of the K-means inertia' }, { id: 'shift', label: 'Outliers: pull on the K-means centres' }]);
  UI.note(c3, 'ARI = adjusted Rand index against the true groups: 1.00 means the same partition, about 0 means no better than chance. Cluster numbers do not matter. Colours are matched to the true groups where they overlap.');
  const c4 = UI.panel(side, 'Is it typical? ' + NSEEDS + ' seeds');
  const pg = UI.progress(c4);
  UI.buttons(c4, [{ id: 'check', label: 'Run seeds 1 to ' + NSEEDS + ' at these settings', onClick() { startCheck(); } }]);
  const checkOut = h('div'); c4.append(checkOut);
  UI.note(c4, 'The mixture is fitted with ' + NINIT_GMM + ' starts and K-means with ' + NINIT_KM + '. Other seeds give other points, so the ARIs below are the spread you can expect.');

  /* ----- plot cards ----- */
  const row = h('div', { class: 'row' }); stage.append(row);
  function card(title) {
    const ari = h('span', { class: 'kf-ari', text: '' }), ttl = h('h3', { text: title }), host = h('div'), verdictEl = h('div', { class: 'kf-verdict' });
    const el = h('section', { class: 'card plotcard' }, h('div', { class: 'kf-head' }, ttl, ari), host, verdictEl); row.append(el);
    const plot = new UI.Plot(host, { equal: true, aspectFn: (w) => (w < 520 ? 1.05 : 1.12), margin: { l: 36, r: 10, t: 10, b: 30 }, label: title });
    return { el, ari, ttl, plot, verdictEl };
  }
  const C = { truth: card('True groups'), km: card('K-means'), gm: card('Gaussian mixture, full covariance'), hi: card('Hierarchical') };
  const lessonCard = h('section', { class: 'card kf-lesson' }); stage.append(lessonCard);
  const TEACH = {
    blobs: 'Every method works here. This is the case K-means is built for: round groups, similar size and spread, far apart. Single linkage is the fragile one: it cuts one lonely point off instead of a whole blob on about half of the seeds (at K = 3 it reaches ARI 0.9 or more on 11 of seeds 1 to 20).',
    unequal: 'K-means gives every cluster the same kind of round territory, so it cuts the wide group to feed the small ones. <b>Hidden assumption: equal size and spread.</b> The mixture gives each group its own spread and weight. Single linkage chains the wide group to the small ones and then cuts off stray points.',
    stretched: 'K-means measures straight distance to a centre, so it prefers round pieces and cuts across the long strips. <b>Hidden assumption: round clusters.</b> A full-covariance mixture can use one tilted ellipse per strip, but it needs many starts, because EM also gets stuck. Single linkage follows each strip because a strip is a chain of close points. Ward behaves like K-means.',
    moons: 'No ellipse fits a moon, so K-means and the mixture cut straight through both. <b>Hidden assumption: each cluster is a compact blob.</b> Single linkage joins nearest neighbours and follows the curve. The same trick makes it fragile with outliers (see that data set).',
    outliers: 'With the right K, K-means still finds the blobs, but a few far points hold a big share of the inertia (squared distance gives them a large vote) and pull the centres. <b>Hidden assumption: no points far from every group.</b> Single linkage breaks completely: the loneliest points are the last to join, so K = 3 gives 2 stray points and one big cluster.',
    units: 'K-means adds up squared differences of all features, so a feature in huge units is the only one that counts. <b>Hidden assumption: all features are on comparable scales.</b> At a large multiplier K-means slices the data by x alone. Ward and single linkage use the same distance and fail too. The mixture’s likelihood does not depend on units, but its start comes from K-means, so it fails here too. Tick <b>Standardise x and y first</b> and every method recovers.',
  };

  /* ----- computing ----- */
  const opts = () => ({ nOut, scale, std });
  function setData(v) {
    name = v; K = DATASETS[v].K; kS.set(K); dsSel.set(v); compute();
  }
  function compute() {
    scaleS.el.style.display = name === 'units' ? '' : 'none'; stdC.el.style.display = name === 'units' ? '' : 'none'; outS.el.style.display = name === 'outliers' ? '' : 'none';
    D = makeData(name, seed, opts());
    const lim = CLU.limits(D.X, 0.07); Object.values(C).forEach((c) => { c.plot.xlim = lim.xlim.slice(); c.plot.ylim = lim.ylim.slice(); });
    const key = [name, seed, nOut, scale, std, link].join('|'); if (key !== treeKey) { tree = ML.hclust(D.Xs, link); treeKey = key; }
    const km = fitKmeans(D.Xs, K, seed), hi = fitHier(tree, K);
    R.km = describe(km, 'K-means'); R.km.centers = km.centers; R.hi = describe(hi, link === 'single' ? 'Hierarchical, single linkage' : 'Hierarchical, Ward');
    R.out = D.y.some((v) => v < 0) ? outlierEffect(D, km, K, seed) : null;
    R.gm = null; startGmm();
    R.truth = { colour: null }; paintAll();
  }
  function describe(fit, title) { const an = analyse(D.y, fit.labels, K), colour = matchColours(D.y, fit.labels, K), v = verdict(an, D.noun); return { fit, an, colour, v, title }; }
  function startGmm() {
    const my = ++gmmGen; if (gmmJob) gmmJob.stop(); R.gm = null; let result = null;
    const job = function* () { const g = fitGmm(D.Xs, K, seed); let r; while (!(r = g.next()).done) yield r.value; result = r.value; };
    gmmJob = EVU.job(job(), { frame() { }, done() { if (my !== gmmGen) return; if (result.error) R.gm = { error: result.error }; else { R.gm = describe(result, 'Gaussian mixture'); R.gm.model = result.model; } paintAll(); if (revealed) box.querySelector('.reveal').innerHTML = revealText(); } });
  }
  function cls(an) { return an.ari >= 0.9 ? 'good' : an.ari >= 0.6 ? 'warn' : 'bad'; }
  function paintCard(c, r, title, pending) {
    if (r && r.an) { c.ari.textContent = 'ARI ' + fmtAri(r.an.ari); c.ari.className = 'kf-ari ' + cls(r.an); c.verdictEl.innerHTML = '<b>' + r.v.word + '.</b> ' + r.v.text; }
    else if (r && r.error) { c.ari.textContent = 'ARI –'; c.ari.className = 'kf-ari'; c.verdictEl.innerHTML = '<b>Could not be fitted.</b> A component collapsed onto a few points. Try another K or another seed.'; }
    else { c.ari.textContent = pending ? 'fitting…' : ''; c.ari.className = 'kf-ari'; c.verdictEl.textContent = ''; }
    c.ari.style.display = c.ari.textContent ? '' : 'none'; c.ttl.textContent = title; c.plot.redraw();
  }
  function paintAll() {
    const reg = D.y.filter((v) => v >= 0).length, G = DATASETS[name].K;
    Rd.set('groups', G + ' true, K = ' + K, K === G ? '' : 'warn');
    [['ak', R.km], ['ag', R.gm], ['ah', R.hi]].forEach(([id, r]) => { if (r && r.an) Rd.set(id, fmtAri(r.an.ari), cls(r.an)); else Rd.set(id, r && r.error ? 'could not fit' : '…', r && r.error ? 'bad' : ''); });
    const sx = Math.sqrt(ML.variance(D.Xs.map((p) => p[0]))), sy = Math.sqrt(ML.variance(D.Xs.map((p) => p[1])));
    Rd.set('spread', (sx >= 100 ? Math.round(sx).toLocaleString('en-US') : sx.toFixed(2)) + ' and ' + sy.toFixed(2), sx / sy > 10 || sy / sx > 10 ? 'warn' : '');
    Rd.set('out', R.out ? (R.out.nOut ? CLU.pct(R.out.share, 1) + ' from ' + R.out.nOut + ' of ' + D.X.length + ' points' : 'no outliers') : '–'); Rd.set('shift', R.out && R.out.nOut ? CLU.f(R.out.shift, 2) + ' (the blobs have sd 0.65)' : '–');
    paintCard(C.truth, null, 'True groups'); C.truth.verdictEl.innerHTML = name === 'outliers' && nOut ? 'The ' + D.noun + 's as they were made. Grey crosses are the ' + nOut + ' outliers: they are not scored.' : 'The ' + D.noun + 's as they were made. The other three panels are scored against these.';
    paintCard(C.km, R.km, 'K-means (K = ' + K + ')'); paintCard(C.gm, R.gm, 'Gaussian mixture, full covariance', !R.gm); paintCard(C.hi, R.hi, link === 'single' ? 'Hierarchical, single linkage' : 'Hierarchical, Ward');
    lessonCard.innerHTML = '<h3>What to look for in this data set</h3><p>' + TEACH[name] + '</p><p><b>Is it always like this?</b> Press the button under <i>Is it typical?</i> to run seeds 1 to ' + NSEEDS + ' at the current settings.</p>';
    Object.entries(C).forEach(([k, c]) => c.plot.setLabel((c.ttl.textContent) + (c.ari.textContent ? ', ' + c.ari.textContent : '') + '. ' + c.verdictEl.textContent));
  }

  /* ----- drawing ----- */
  function base(p, labels, colour) {
    p.axes({ grid: true, xlabel: name === 'units' ? 'x (original units)' : 'x', ylabel: 'y' });
    const lab = labels.map((l) => (l < 0 ? -1 : colour ? colour[l] : l)); CLU.scatter(p, D.X, lab, { r: 3.6 });
  }
  C.truth.plot.draw = (p) => { base(p, D.y, null); };
  C.km.plot.draw = (p) => {
    if (!R.km) return; base(p, R.km.fit.labels, R.km.colour);
    R.km.fit.centers.forEach((c, k) => { const m = back(D.pr, c); p.dot(m[0], m[1], { shape: 'star', r: 9, fill: CLU.cls(R.km.colour[k]).color, stroke: p.col.ink, lw: 2 }); });
  };
  C.hi.plot.draw = (p) => { if (!R.hi) return; base(p, R.hi.fit.labels, R.hi.colour); };
  C.gm.plot.draw = (p) => {
    const col = p.col;
    if (!R.gm) { p.axes({ grid: true, xlabel: 'x', ylabel: 'y' }); D.X.forEach((q) => p.dot(q[0], q[1], { fill: col.muted, r: 3.4, alpha: 0.6, lw: 0 })); p.text(p.W / 2, p.H / 2, 'fitting…', { px: true, align: 'center', size: 14, color: col.ink2, halo: true }); return; }
    if (R.gm.error) { p.axes({ grid: true, xlabel: 'x', ylabel: 'y' }); D.X.forEach((q) => p.dot(q[0], q[1], { fill: col.muted, r: 3.4, alpha: 0.6, lw: 0 })); return; }
    base(p, R.gm.fit.labels, R.gm.colour);
    R.gm.model.means.forEach((m, k) => {
      const mu = back(D.pr, m), S = backCov(D.pr, R.gm.model.covs[k]), color = CLU.cls(R.gm.colour[k]).color;
      if (!(S[0][0] > 0) || !(S[1][1] > 0)) return; CLU.ellipse(p, mu, S, 1, { color, w: 2.2, fill: 0.1 }); CLU.ellipse(p, mu, S, 2, { color, w: 1.3, dash: [5, 4] });
      p.dot(mu[0], mu[1], { shape: 'star', r: 8, fill: color, stroke: col.ink, lw: 1.8 });
    });
  };
  window.addEventListener('themechange', () => { paintAll(); });

  /* ----- the 20-seed check ----- */
  function startCheck() {
    const my = ++checkGen; if (checkJob) checkJob.stop(); checkOut.textContent = ''; const rows = { km: [], gmm: [], hier: [] }, o = opts(), nm = name, k0 = K, lk = link;
    const gen = function* () {
      for (let s = 1; s <= NSEEDS; s++) {
        if (my !== checkGen) return; const d = makeData(nm, s, o), a = {};
        a.km = analyse(d.y, fitKmeans(d.Xs, k0, s).labels, k0).ari; yield (s - 0.7) / NSEEDS;
        a.hier = analyse(d.y, ML.hcutK(ML.hclust(d.Xs, lk), k0), k0).ari; yield (s - 0.5) / NSEEDS;
        const g = fitGmm(d.Xs, k0, s); let r; while (!(r = g.next()).done) yield (s - 0.5 + 0.5 * r.value) / NSEEDS;
        a.gmm = r.value.error ? NaN : analyse(d.y, r.value.labels, k0).ari;
        rows.km.push(a.km); rows.gmm.push(a.gmm); rows.hier.push(a.hier); yield s / NSEEDS;
      }
    };
    checkJob = EVU.job(gen(), { progress: pg, done() { if (my !== checkGen) return; showCheck(rows, nm); } });
  }
  function showCheck(rows, nm) {
    const med = (a) => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[(s.length - 1) >> 1] : NaN; }, good = (a) => a.filter((v) => v >= 0.9).length;
    const mk = (label, a) => { const f = a.filter((v) => isFinite(v)); return [label, f.length ? fmtAri(Math.min.apply(null, f)) : '–', f.length ? fmtAri(med(f)) : '–', f.length ? fmtAri(Math.max.apply(null, f)) : '–', good(a) + ' of ' + a.length]; };
    checkOut.textContent = ''; EVU.table(checkOut, ['Method', 'Lowest', 'Median', 'Highest', 'ARI 0.9 or more'], [mk('K-means', rows.km), mk('Mixture', rows.gmm), mk(link === 'single' ? 'Single linkage' : 'Ward', rows.hier)], { cls: 'compact', caption: 'ARI over seeds 1 to ' + NSEEDS });
    checkOut.append(h('p', { class: 'note', style: { marginTop: '8px' }, html: 'For <b>' + DATASETS[nm].label + '</b>, K = ' + K + (nm === 'units' ? ', x multiplied by ' + scale + (std ? ', standardised' : '') : '') + (nm === 'outliers' ? ', ' + nOut + ' outliers' : '') + '. Seeds 1 to ' + NSEEDS + ', one fit each.' }));
  }

  setData('blobs');
})();
