/* Choosing a clustering method: a transparent score table (traits of your data and question against five methods) and a playground that runs all five
 * methods on seven toy shapes, scored with the adjusted Rand index, so the advice can be checked against evidence. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers; the lesson quotes them) ---------- */
  const N = 300, NSEEDS = 20, NINIT = 10, TIE = 0.05;
  const METHODS = [
    { id: 'kmeans', name: 'K-means', short: 'K-means' }, { id: 'gmm', name: 'Gaussian mixture (GMM)', short: 'GMM' }, { id: 'ward', name: 'Hierarchical (Ward)', short: 'Ward' },
    { id: 'dbscan', name: 'DBSCAN', short: 'DBSCAN' }, { id: 'hdbscan', name: 'HDBSCAN', short: 'HDBSCAN' }];
  const MID = METHODS.map((m) => m.id), MNAME = {}, MSHORT = {}; METHODS.forEach((m) => { MNAME[m.id] = m.name; MSHORT[m.id] = m.short; });
  const SHAPES = {
    round: { label: 'Round blobs', K: 3, noun: 'blob', make: (s) => ML.toyBlobs(N, s, { k: 3, sd: 0.65 }), traits: { shape: 'round' }, hint: 'Three round groups of 100 points, far apart. K-means is built for this.' },
    stretched: { label: 'Stretched strips', K: 3, noun: 'strip', make: (s) => ML.toyStretched(N, s), traits: { shape: 'oval' }, hint: 'Three long, thin, tilted strips of 100 points side by side, with gaps between them.' },
    unequal: { label: 'Unequal size and spread', K: 3, noun: 'group', make: (s) => ML.toyUnequal(N, s), traits: { shape: 'oval' }, hint: 'One wide group (180 points) and two small tight ones (75 and 45 points) next to it. The groups touch.' },
    moons: { label: 'Two moons', K: 2, noun: 'moon', make: (s) => ML.toyMoons(N, s), traits: { shape: 'curved' }, hint: 'Two interleaved half circles of 150 points. No noise.' },
    moonsNoise: { label: 'Two moons with noise', K: 2, noun: 'moon', make: (s) => ML.toyNoisyMoons(N, s), traits: { shape: 'curved', noise: true }, hint: 'Two interleaved half circles (135 points each) plus 30 noise points spread evenly over the picture.' },
    varying: { label: 'Varying density', K: 3, noun: 'group', make: (s) => ML.toyVaryingDensity(N, s), traits: { shape: 'oval', density: true, noise: true }, hint: 'Three groups of very different density (a tight one, a medium one and a wide sparse one: 56, 78 and 145 points) plus 21 noise points.' },
    blobsNoise: { label: 'Round blobs with noise', K: 3, noun: 'blob', make: (s) => ML.toyBlobsNoise(N, s), traits: { shape: 'round', noise: true }, hint: 'Three round groups of 90 points plus 30 noise points spread evenly over the picture.' },
  };
  const SHAPE_IDS = Object.keys(SHAPES);

  /* ----- the guide: rows = traits, columns = methods (order of METHODS); each cell [score, reason] ----- */
  const TRAITS = [
    { id: 'round', label: 'Clusters are round and similar in size', short: 'round groups', cells: [
      [2, 'built for round groups of similar size'], [1, 'fits round groups, but estimates more than it needs'], [1, 'same squared-distance idea as K-means'],
      [0, 'works only if gaps separate the groups'], [0, 'works only if gaps separate the groups']] },
    { id: 'oval', label: 'Clusters are ovals: stretched, tilted or of different size', short: 'ovals', cells: [
      [-1, 'cuts long groups across and gives every cluster the same room'], [2, 'one tilted oval, with its own size and weight, for each cluster'], [-1, 'also builds round pieces'],
      [0, 'does not mind the shape, but needs gaps between the groups'], [0, 'does not mind the shape, but needs gaps between the groups']] },
    { id: 'curved', label: 'Clusters are curved or of any shape (moons, rings, chains)', short: 'curved shapes', cells: [
      [-2, 'straight borders between centres cut a curve in pieces'], [-1, 'ovals cannot bend around a curve'], [-2, 'builds round pieces (single linkage follows curves, but chains through noise)'],
      [2, 'a cluster is any connected dense region'], [2, 'a cluster is any connected dense region']] },
    { id: 'noise', label: 'There is noise or outliers you want left out', short: 'noise', cells: [
      [-1, 'every point must join a cluster, and outliers pull the centres'], [-1, 'every point must join a component'], [-1, 'every point must join a cluster'],
      [2, 'points in no dense region get the label −1'], [2, 'points in no stable dense region get the label −1']] },
    { id: 'density', label: 'Density differs between clusters (dense next to sparse)', short: 'varying density', cells: [
      [-1, 'gives every cluster the same kind of room'], [0, 'each component has its own spread, but sparse points drag it'], [-1, 'gives every cluster the same kind of room'],
      [-2, 'one eps cannot suit a dense and a sparse cluster'], [2, 'looks at every density level and keeps the stable clusters']] },
    { id: 'known', label: 'K is known (for example, the business wants exactly 4 groups)', short: 'K is known', cells: [
      [1, 'takes K as an input'], [1, 'takes K as an input'], [1, 'you cut the tree at K clusters'],
      [-1, 'finds its own number of clusters: you cannot ask for K'], [-1, 'finds its own number of clusters: you cannot ask for K']] },
    { id: 'unknown', label: 'K is not known', short: 'K unknown', cells: [
      [-1, 'K must be guessed (elbow, silhouette)'], [0, 'BIC compares different K (Session 8)'], [0, 'the dendrogram shows where the big jumps are'],
      [1, 'finds the number of clusters itself (you set eps)'], [1, 'finds the number of clusters itself (you set min_cluster_size)']] },
    { id: 'soft', label: 'You need soft membership (a probability for each cluster)', short: 'soft membership', cells: [
      [-1, 'hard labels only'], [2, 'a probability for every cluster, adding to 1'], [-1, 'hard labels only'],
      [-1, 'hard labels only (a cluster or noise)'], [1, 'a strength of membership, but not a probability for each cluster']] },
    { id: 'large', label: 'n is large (100,000 points or more)', short: 'large n', cells: [
      [2, 'time grows in step with n (about n × K per pass)'], [1, 'time grows with n, but each pass is heavier'], [-2, 'needs a table of all pairs: memory grows with n²'],
      [1, 'with a spatial index about n log n, if eps keeps each neighbourhood small'], [-1, 'about n² in the library, far slower than K-means']] },
    { id: 'explain', label: 'You must explain the clusters to a team', short: 'explaining', cells: [
      [2, 'a cluster is a centre: "the typical customer"'], [0, 'means and covariances are harder to explain'], [1, 'the dendrogram shows how groups merge'],
      [0, 'a rule (a radius and a count), but no centre'], [-1, 'a condensed tree and stability are harder to explain']] },
  ];
  const TRAIT = {}; TRAITS.forEach((t) => { TRAIT[t.id] = t; });
  const NO_SEL = { shape: 'none', k: 'none', noise: false, density: false, soft: false, large: false, explain: false };
  /** which rows of the table a selection switches on. sel = {shape: 'none'|'round'|'oval'|'curved', k: 'none'|'known'|'unknown', noise, density, soft, large, explain} */
  function activeRows(sel) {
    const a = []; if (sel.shape && sel.shape !== 'none') a.push(sel.shape); if (sel.k && sel.k !== 'none') a.push(sel.k);
    ['noise', 'density', 'soft', 'large', 'explain'].forEach((k) => { if (sel[k]) a.push(k); }); return a;
  }
  /** the ranked list: a method's total is the plain sum of the rows that are on; ties keep the column order and share a rank */
  function rank(sel) {
    const act = activeRows(sel), res = METHODS.map((m, j) => {
      const parts = act.map((id) => ({ id, s: TRAIT[id].cells[j][0], why: TRAIT[id].cells[j][1], short: TRAIT[id].short }));
      return { id: m.id, name: m.name, col: j, total: parts.reduce((a, p) => a + p.s, 0), parts, n: act.length };
    });
    res.sort((a, b) => b.total - a.total || a.col - b.col);
    let r = 0; res.forEach((m, i) => { if (i === 0 || m.total !== res[i - 1].total) r = i + 1; m.rank = r; m.tied = res.some((o) => o !== m && o.total === m.total); });
    return res;
  }
  const signed = (v) => (v > 0 ? '+' + v : v < 0 ? '−' + Math.abs(v) : '0');
  /** the reason for a method: its best two and its worst two selected rows, each with the stated reason */
  function reason(m) {
    if (!m.n) return 'Nothing is selected yet, so there is no reason to give.';
    const pros = m.parts.filter((p) => p.s > 0).sort((a, b) => b.s - a.s).slice(0, 2), cons = m.parts.filter((p) => p.s < 0).sort((a, b) => a.s - b.s).slice(0, 2), out = [];
    const say = (a) => a.map((p) => p.short + ' (' + signed(p.s) + '): ' + p.why).join('; ') + '.';
    if (pros.length) out.push('<b>For:</b> ' + say(pros));
    if (cons.length) out.push('<b>Against:</b> ' + say(cons));
    if (!out.length) out.push('Every row you selected scores 0 here: it neither helps nor hurts.');
    return out.join(' ');
  }
  const SCENARIOS = {
    custom: { label: 'Your own choice', sel: null },
    poll: { label: 'Two crescents, a few faulty readings, K = 2 known (Poll 6)', sel: { shape: 'curved', k: 'known', noise: true } },
    A: { label: 'A: GPS pings, dense centre, sparse suburbs, stray pings', sel: { shape: 'curved', k: 'unknown', noise: true, density: true } },
    B: { label: 'B: round groups, exactly 4 segments, a centre for each', sel: { shape: 'round', k: 'known', explain: true } },
    C: { label: 'C: the probability of belonging to each segment', sel: { soft: true } },
  };

  /* ----- the five fits with the playground's defaults ----- */
  const kmSeed = (seed) => 7 + seed;
  function fitKmeans(X, K, seed) { const r = ML.kmeans(X, K, { nInit: NINIT, seed: kmSeed(seed) }); return { labels: r.labels, centers: r.centers }; }
  function fitGmm(X, K, seed) {
    try { const m = ML.gmm(X, K, { cov: 'full', nInit: NINIT, seed: kmSeed(seed) }); return { labels: m.labels, model: m }; } catch (e) { return { error: e.message }; }
  }
  function fitWard(X, K) { return { labels: ML.hcutK(ML.hclust(X, 'ward'), K) }; }
  /** DBSCAN with min_samples and eps = the Kneedle knee of the k-distance curve for k = min_samples */
  function fitDbscan(X, minSamples) {
    const kd = ML.kDistance(X, minSamples), knee = ML.kneedle(kd), r = ML.dbscan(X, { eps: knee.value, minSamples });
    return { labels: r.labels, eps: knee.value, minSamples, knee, kd };
  }
  /** HDBSCAN with min_samples = min_cluster_size (scikit-learn's default when min_samples is None) */
  function fitHdbscan(X, mcs) { const r = ML.hdbscan(X, { minClusterSize: mcs }); return { labels: r.labels, probabilities: r.probabilities, minClusterSize: mcs }; }
  const defaults = (shape) => ({ K: SHAPES[shape].K, minSamples: 5, mcs: 5 });
  function makeData(shape, seed) { const d = SHAPES[shape].make(seed); return { X: d.X, y: d.y, shape, seed }; }
  /** score a labelling against the generator's groups. Every point called noise (label < 0), by the method or by the generator, is a group of its own (ML.ariNoiseApart).
   *  ariGroups leaves the generator's noise points out and scores only the points of the real groups. */
  function score(y, labels) {
    const ari = ML.ariNoiseApart(labels, y), idx = []; for (let i = 0; i < y.length; i++) if (y[i] >= 0) idx.push(i);
    const ariGroups = ML.ariNoiseApart(idx.map((i) => labels[i]), idx.map((i) => y[i])), ids = new Set(); let noise = 0; labels.forEach((l) => { if (l < 0) noise++; else ids.add(l); });
    return { ari, ariGroups, nClusters: ids.size, noiseShare: noise / labels.length };
  }
  /** all five methods on one data set d = makeData(...). S = {K, minSamples, mcs} */
  function runAll(d, S) {
    const R = { kmeans: fitKmeans(d.X, S.K, d.seed), gmm: fitGmm(d.X, S.K, d.seed), ward: fitWard(d.X, S.K), dbscan: fitDbscan(d.X, S.minSamples), hdbscan: fitHdbscan(d.X, S.mcs) };
    MID.forEach((id) => { R[id].score = R[id].error ? null : score(d.y, R[id].labels); });
    return R;
  }
  const finite = (a) => a.filter((v) => isFinite(v));
  const mean = (a) => { const f = finite(a); return f.length ? f.reduce((x, y) => x + y, 0) / f.length : NaN; };
  const median = (a) => { const f = finite(a).sort((x, y) => x - y); return f.length ? (f.length % 2 ? f[(f.length - 1) / 2] : (f[f.length / 2 - 1] + f[f.length / 2]) / 2) : NaN; };
  const emptyEv = () => { const o = { ari: {}, ariGroups: {}, nClusters: {}, noiseShare: {} }; Object.keys(o).forEach((k) => MID.forEach((id) => { o[k][id] = []; })); return o; };
  /** a generator: runs seeds one at a time into `ev` (see emptyEv), yielding the fraction done after each seed. A mixture that cannot be fitted counts as NaN. */
  function* evidenceGen(shape, S, seeds, ev) {
    for (let i = 0; i < seeds.length; i++) {
      const R = runAll(makeData(shape, seeds[i]), S);
      MID.forEach((id) => { const s = R[id].score; ev.ari[id].push(s ? s.ari : NaN); ev.ariGroups[id].push(s ? s.ariGroups : NaN); ev.nClusters[id].push(s ? s.nClusters : NaN); ev.noiseShare[id].push(s ? s.noiseShare : NaN); });
      yield (i + 1) / seeds.length;
    }
    return ev;
  }
  function evidenceOne(shape, S, seeds) { const ev = emptyEv(), g = evidenceGen(shape, S, seeds, ev); while (!g.next().done); return ev; }
  /** means, best method(s) and the number of seeds with ARI of 0.9 or more, for one shape's evidence */
  function summarise(ev) {
    const means = {}, good = {}; MID.forEach((id) => { means[id] = mean(ev.ari[id]); good[id] = finite(ev.ari[id]).filter((v) => v >= 0.9).length; });
    const best = Math.max.apply(null, MID.map((id) => means[id]));
    return { means, best, bestIds: MID.filter((id) => best - means[id] < 1e-12), good, n: ev.ari.kmeans.length };
  }
  /** pairs of methods: the guide orders a pair when its totals differ; the evidence orders it when the mean ARIs differ by TIE or more */
  function pairCheck(totals, means) {
    const o = { same: 0, reversed: [], undecided: 0 };
    for (let i = 0; i < MID.length; i++) for (let j = i + 1; j < MID.length; j++) {
      const a = MID[i], b = MID[j], gs = Math.sign(totals[a] - totals[b]), d = means[a] - means[b], es = Math.abs(d) >= TIE ? Math.sign(d) : 0;
      if (!gs || !es) o.undecided++; else if (gs === es) o.same++; else o.reversed.push({ guideAbove: gs > 0 ? a : b, guideBelow: gs > 0 ? b : a, aMean: means[gs > 0 ? a : b], bMean: means[gs > 0 ? b : a] });
    }
    return o;
  }
  /** the guide told the traits of a shape (K left out: the evidence gives the true K to K-means, GMM and Ward) against that shape's evidence */
  function compare(shape, sm) {
    const r = rank(SHAPES[shape].traits), top = r.filter((m) => m.rank === 1).map((m) => m.id), totals = {}; r.forEach((m) => { totals[m.id] = m.total; });
    const topBest = Math.max.apply(null, top.map((id) => sm.means[id])), topWorst = Math.min.apply(null, top.map((id) => sm.means[id])), gap = sm.best - topBest;
    const verdict = gap < 1e-12 ? 'agree' : gap <= TIE ? 'close' : 'disagree';
    return { ranking: r, top, totals, topBest, topWorst, gap, verdict, pairs: pairCheck(totals, sm.means) };
  }
  const fmtAri = (v) => (v == null || !isFinite(v) ? '–' : Math.abs(v) < 0.005 ? '0.00' : v.toFixed(2).replace('-', '−'));
  const API = { N, NSEEDS, NINIT, TIE, METHODS, MID, MNAME, MSHORT, SHAPES, SHAPE_IDS, TRAITS, TRAIT, NO_SEL, SCENARIOS, activeRows, rank, reason, signed, fitKmeans, fitGmm, fitWard, fitDbscan, fitHdbscan, defaults, makeData, score, runAll,
    emptyEv, evidenceGen, evidenceOne, summarise, pairCheck, compare, mean, median, finite, fmtAri };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('clustering-density/choose-method');
  const h = UI.h;
  let shape = 'moonsNoise', seed = 1, S = defaults(shape), sel = Object.assign({}, NO_SEL, SHAPES.moonsNoise.traits), D = null, R = null, ranking = rank(sel), revealed = false, showAll = false;
  const EV = {}; let allJob = null, runJob = null, runGen = 0;
  const pct = (v, d) => (100 * v).toFixed(d == null ? 0 : d) + '%';
  const list = (ids) => (ids.length < 2 ? ids.map((id) => MSHORT[id]).join('') : ids.slice(0, -1).map((id) => MSHORT[id]).join(', ') + ' and ' + MSHORT[ids[ids.length - 1]]);

  stage.classList.add('cm'); side.classList.add('cm');
  document.head.append(h('style', { text: [
    '.cm .cm-sec { margin: 8px 4px 0; } .cm .cm-sec h2 { font-size: 18px; margin-bottom: 4px; } .cm .cm-sec p { margin: 4px 0 0; }',
    '.cm .cm-rank { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 12px; }',
    '.cm .cm-rank li { display: grid; grid-template-columns: 30px minmax(0, 1fr); gap: 10px; align-items: start; }',
    '.cm .cm-rk { width: 28px; height: 28px; border-radius: 50%; border: 2px solid var(--axis); display: flex; align-items: center; justify-content: center; font: 700 13px var(--mono); color: var(--ink2); }',
    '.cm .cm-rank li.first .cm-rk { border-color: var(--good); color: var(--good); }',
    '.cm .cm-hd { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; } .cm .cm-hd b { font-size: 16px; } .cm .cm-tot { font: 700 14px var(--mono); font-variant-numeric: tabular-nums; }',
    '.cm .cm-tot.pos { color: var(--good); } .cm .cm-tot.neg { color: var(--bad); }',
    '.cm .cm-track { position: relative; height: 8px; border-radius: 4px; background: var(--grid); margin: 5px 0 6px; } .cm .cm-track::after { content: ""; position: absolute; left: 50%; top: -2px; bottom: -2px; width: 2px; background: var(--axis); }',
    '.cm .cm-fill { position: absolute; top: 0; bottom: 0; border-radius: 4px; background: var(--good); } .cm .cm-fill.neg { background: var(--bad); }',
    '.cm .cm-why { margin: 0; font-size: 13.5px; color: var(--ink2); } .cm .cm-why b { color: var(--ink); }',
    '.cm .cm-table th, .cm .cm-table td { vertical-align: top; } .cm .cm-table td.cm-s { text-align: center; font: 700 14px var(--mono); min-width: 40px; }',
    '.cm .cm-table tr.cm-off > td, .cm .cm-table tr.cm-off > th { opacity: .7; } .cm .cm-table tr.cm-on td:first-child { box-shadow: inset 4px 0 0 var(--c1); font-weight: 600; }',
    '.cm .cm-s2 { background: color-mix(in srgb, var(--good) 26%, var(--card)); } .cm .cm-s1 { background: color-mix(in srgb, var(--good) 13%, var(--card)); }',
    '.cm .cm-s-1 { background: color-mix(in srgb, var(--bad) 13%, var(--card)); } .cm .cm-s-2 { background: color-mix(in srgb, var(--bad) 26%, var(--card)); }',
    '.cm .cm-table tfoot td, .cm .cm-table tfoot th { border-top: 2px solid var(--axis); font-weight: 700; } .cm .cm-table td.cm-best { color: var(--good); }',
    '.cm .cm-table tr.cm-reasons td { padding: 2px 8px 10px; background: var(--surface); border-bottom: 1px solid var(--line); } .cm .cm-table tr.cm-reasons ul { margin: 4px 0 0; padding-left: 18px; font-size: 13px; color: var(--ink2); text-align: left; } .cm .cm-table tr.cm-reasons li { margin: 2px 0; }',
    '.cm .cm-table tr.cm-reasons b { color: var(--ink); }',
    '.cm .cm-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin: 2px 6px 8px; } .cm .cm-head h3 { margin: 0 !important; font-size: 15px; }',
    '.cm .cm-ari { font: 700 13.5px var(--mono); font-variant-numeric: tabular-nums; padding: 2px 9px; border-radius: 999px; border: 1px solid var(--line); background: var(--surface); white-space: nowrap; }',
    '.cm .cm-ari.good { color: var(--good); border-color: var(--good); } .cm .cm-ari.warn { color: var(--warn); border-color: var(--warn); } .cm .cm-ari.bad { color: var(--bad); border-color: var(--bad); }',
    '.cm .cm-sub { margin: -4px 6px 6px; font-size: 12.5px; color: var(--muted); } .cm .cm-verdict { margin: 8px 6px 0; font-size: 13.5px; color: var(--ink2); min-height: 3.6em; } .cm .cm-verdict b { color: var(--ink); }',
    '.cm .plotcard.best { border-color: var(--good); box-shadow: 0 0 0 2px color-mix(in srgb, var(--good) 45%, transparent); }',
    '.cm .cm-steps { margin: 6px 0 0; padding-left: 20px; } .cm .cm-steps li { margin: 5px 0; color: var(--ink2); font-size: 14.5px; } .cm .cm-steps li b { color: var(--ink); }',
    '.cm .cm-list { margin: 6px 0 0; padding-left: 20px; } .cm .cm-list li { margin: 6px 0; color: var(--ink2); font-size: 14.5px; } .cm .cm-list li b { color: var(--ink); }',
    '.cm .ctl label.check { justify-content: flex-start; align-items: flex-start; gap: 8px; font-weight: 500; } .cm .ctl label.check input { margin-top: 3px; flex: none; }',
  ].join('\n') }));

  /* ---------- the guide: controls and ranked list ---------- */
  const top = h('div', { class: 'row' }); stage.append(top);
  const ctl = UI.panel(top, 'What do you know about your data and your question?');
  const scenSel = UI.select(ctl, { label: 'Start from a case', value: 'custom', options: Object.keys(SCENARIOS).map((k) => ({ value: k, label: SCENARIOS[k].label })), onChange(v) { if (SCENARIOS[v].sel) setSel(SCENARIOS[v].sel); } });
  const shapeSeg = UI.seg(ctl, { label: 'What do the clusters look like?', value: sel.shape, options: [{ value: 'none', label: 'Not sure' }, { value: 'round', label: 'Round' }, { value: 'oval', label: 'Ovals' }, { value: 'curved', label: 'Curved' }], onChange(v) { sel.shape = v; edited(); }, help: '<b>Round</b>: round groups of similar size. <b>Ovals</b>: stretched, tilted, or groups of different size and spread. <b>Curved</b>: moons, rings, chains, any shape.' });
  const kSeg = UI.seg(ctl, { label: 'Do you know K, the number of clusters?', value: sel.k, options: [{ value: 'none', label: 'Not sure' }, { value: 'known', label: 'K is known' }, { value: 'unknown', label: 'K is not known' }], onChange(v) { sel.k = v; edited(); } });
  const chk = {};
  [['noise', 'There is noise or outliers to leave out'], ['density', 'Density differs between clusters'], ['soft', 'You need soft membership (a probability per cluster)'], ['large', 'n is large (100,000 points or more)'], ['explain', 'You must explain the clusters to a team']].forEach(([id, label]) => {
    chk[id] = UI.check(ctl, { label, value: sel[id], onChange(v) { sel[id] = v; edited(); } });
  });
  UI.note(ctl, 'Tick only what you know. Rows you leave out add nothing to any method.');

  const rankCard = UI.panel(top, 'Ranked methods for your answers');
  const rankList = h('ol', { class: 'cm-rank', 'aria-live': 'polite' }), rankNote = h('p', { class: 'note', style: { marginTop: '10px' } });
  rankCard.append(rankList, rankNote);

  /* ---------- the score table ---------- */
  const tab = UI.panel(stage, 'The score table behind the ranking');
  UI.note(tab, 'Each row is something you may know about your data or need from the result. Each number says how well a method copes with it: <b>+2</b> built for it, <b>+1</b> copes well, <b>0</b> neutral, <b>−1</b> struggles, <b>−2</b> fails by design. A method\'s total is the plain sum of the rows you selected. There are no other weights and nothing hidden. The scores are a judgement from Sessions 8 and 9, not a fitted formula.');
  const theadRow = h('tr', null, h('th', { scope: 'col', text: 'What you know' }), METHODS.map((m) => h('th', { scope: 'col', text: m.short, title: m.name })));
  const tbody = h('tbody'), tfootRow = h('tr', null, h('th', { scope: 'row', text: 'Total for your selection' }));
  const rowEls = {}; TRAITS.forEach((t) => {
    const main = h('tr', null, h('th', { scope: 'row', text: t.label, style: { textAlign: 'left', fontWeight: 'inherit' } }), t.cells.map((c) => h('td', { class: 'cm-s cm-s' + c[0], text: signed(c[0]), title: MNAME[MID[t.cells.indexOf(c)]] + ': ' + c[1] })));
    const why = h('tr', { class: 'cm-reasons' }, h('td', { colspan: 6 }, h('b', { text: 'Why these scores' }), h('ul', null, t.cells.map((c, j) => h('li', { html: '<b>' + METHODS[j].short + ' ' + signed(c[0]) + ':</b> ' + c[1] })))));
    rowEls[t.id] = { main, why }; tbody.append(main, why);
  });
  const totCells = METHODS.map(() => h('td', { class: 'cm-s', text: '0' })); totCells.forEach((c) => tfootRow.append(c));
  const table = h('table', { class: 't compact cm-table' }, h('caption', { class: 'sr-only', text: 'Scores of five clustering methods for ten things you may know about your data' }), h('thead', null, theadRow), tbody, h('tfoot', null, tfootRow));
  tab.append(h('div', { class: 'tablewrap' }, table));
  const allBtn = UI.buttons(tab, [{ id: 'all', label: 'Show the reason for every row', onClick() { showAll = !showAll; allBtn.all.textContent = showAll ? 'Show reasons for the selected rows only' : 'Show the reason for every row'; paintTable(); } }]);
  UI.note(tab, 'The ranking sorts the totals, highest first. When two methods have the same total, they share a rank and keep the order of the columns. Where the table says a method "needs gaps", it means that the groups must be separated by sparse space.');

  function paintTable() {
    const act = new Set(activeRows(sel)), tot = ranking.slice().sort((a, b) => a.col - b.col), mx = Math.max.apply(null, tot.map((m) => m.total));
    TRAITS.forEach((t) => { const on = act.has(t.id), e = rowEls[t.id]; e.main.className = on ? 'cm-on' : 'cm-off'; e.why.style.display = on || showAll ? '' : 'none'; e.why.className = 'cm-reasons' + (on ? '' : ' cm-off'); });
    tot.forEach((m, j) => { totCells[j].textContent = signed(m.total); totCells[j].className = 'cm-s' + (act.size && m.total === mx ? ' cm-best' : ''); });
  }
  function paintRank() {
    rankList.textContent = ''; const mx = Math.max(2, Math.max.apply(null, ranking.map((m) => Math.abs(m.total)))), anyOn = ranking[0].n > 0;
    ranking.forEach((m) => {
      const w = 50 * Math.abs(m.total) / mx, fill = h('i', { class: 'cm-fill' + (m.total < 0 ? ' neg' : ''), style: { width: w + '%', left: m.total < 0 ? (50 - w) + '%' : '50%' } });
      rankList.append(h('li', { class: anyOn && m.rank === 1 ? 'first' : '' }, h('div', { class: 'cm-rk', text: anyOn ? (m.tied ? m.rank + '=' : String(m.rank)) : '–', 'aria-label': 'Rank ' + m.rank }),
        h('div', null, h('div', { class: 'cm-hd' }, h('b', { text: m.name }), h('span', { class: 'cm-tot ' + (m.total > 0 ? 'pos' : m.total < 0 ? 'neg' : ''), text: 'score ' + signed(m.total) })),
          h('div', { class: 'cm-track', role: 'img', 'aria-label': 'Score ' + signed(m.total) }, fill), h('p', { class: 'cm-why', html: reason(m) }))));
    });
    const top1 = ranking.filter((m) => m.rank === 1).map((m) => m.id);
    rankNote.innerHTML = anyOn ? (top1.length > 1 ? '<b>' + list(top1) + '</b> share the top score: the answers you gave do not separate them. Add what you know about density, K or what you must deliver.' : '<b>' + MNAME[top1[0]] + '</b> has the highest score. Read it as a first guess, then check it on your data.') : 'Nothing is selected, so every score is 0. Tick what you know on the left, or start from a case.';
  }
  function edited() { scenSel.set('custom'); refreshGuide(); }
  function setSel(o) {
    sel = Object.assign({}, NO_SEL, o); shapeSeg.set(sel.shape); kSeg.set(sel.k); Object.keys(chk).forEach((k) => chk[k].set(sel[k])); refreshGuide();
  }
  function refreshGuide() { ranking = rank(sel); paintRank(); paintTable(); if (D) paintCards(); }

  /* ---------- the playground ---------- */
  const sec = h('div', { class: 'cm-sec' }, h('h2', { text: 'Check the advice on evidence: five methods, one data set' }),
    h('p', { class: 'note', html: 'The data are toy shapes with known groups, so every result can be scored. <b>Defaults, not tuned:</b> K-means, GMM and Ward get the true K. DBSCAN gets <code>min_samples</code> 5 and an <code>eps</code> read from the knee of its k-distance curve. HDBSCAN gets <code>min_cluster_size</code> 5, scikit-learn\'s default. The number in the corner of each plot is the adjusted Rand index (ARI): 1.00 is the true grouping, about 0 is chance. Every point called noise, by a method or by the generator, counts as a group of its own, so a method that cannot say "noise" loses points on noisy data.' }));
  stage.append(sec);
  const grid = h('div', { class: 'row' }); stage.append(grid);
  function card(title) {
    const ari = h('span', { class: 'cm-ari' }), ttl = h('h3', { text: title }), sub = h('div', { class: 'cm-sub' }), host = h('div'), verdictEl = h('div', { class: 'cm-verdict' });
    const el = h('section', { class: 'card plotcard' }, h('div', { class: 'cm-head' }, ttl, ari), sub, host, verdictEl); grid.append(el);
    const plot = new UI.Plot(host, { equal: true, aspectFn: (w) => (w < 520 ? 1.05 : 1.12), margin: { l: 38, r: 10, t: 10, b: 38 }, label: title });
    return { el, ari, ttl, sub, plot, verdictEl };
  }
  const C = { truth: card('True groups') }; METHODS.forEach((m) => { C[m.id] = card(m.name); });

  /* ----- side: predict, settings, readouts, seeds ----- */
  const box = UI.predict(side, {
    title: 'Predict first', q: 'The data are <b>two moons with noise</b>: two curved groups and 30 noise points among 300. You know K = 2. <b>Which method is best?</b>',
    options: ['K-means, K = 2', 'Gaussian mixture, K = 2', 'Ward hierarchical, K = 2', 'A density method: DBSCAN or HDBSCAN'], answer: 3,
    reveal: 'Press a button to see the answer.',
    onReveal() { revealed = true; setShape('moonsNoise'); setSel(SHAPES.moonsNoise.traits); fillReveal(); },
  });
  function fillReveal() {
    const ev = EV.moonsNoise; let line = '';
    if (ev) line = ' Over seeds 1 to ' + NSEEDS + ' (mean ARI): ' + MID.map((id) => MSHORT[id] + ' ' + fmtAri(ev.sm.means[id])).join(', ') + '.';
    const a = R && shape === 'moonsNoise' ? MID.map((id) => MSHORT[id] + ' ' + (R[id].score ? fmtAri(R[id].score.ari) : '–')).join(', ') : '';
    box.querySelector('.reveal').innerHTML = '<b>A density method.</b> Moons are curved and there is noise. Only DBSCAN and HDBSCAN follow a curve and label noise. The page now shows this data set' + (a ? ' (seed ' + seed + ', ARI: ' + a + ')' : '') + ' and has told the guide: curved shapes and noise.' + line +
      ' Knowing K = 2 does not rescue K-means: its border between two centres is a straight line. Tick "K is known" in the guide and watch that the ranking hardly changes.';
  }

  const pp = UI.panel(side, 'Playground');
  const shapeSel = UI.select(pp, { label: 'Data set', value: shape, options: SHAPE_IDS.map((k) => ({ value: k, label: SHAPES[k].label })), onChange(v) { setShape(v); } });
  const hint = UI.note(pp, ''); hint.style.marginTop = '-6px';
  const seedS = UI.slider(pp, { label: 'Data seed (which random points)', min: 1, max: 30, step: 1, value: seed, fmt: (v) => String(Math.round(v)), onInput(v) { seed = Math.round(v); compute(); } });
  const kS = UI.slider(pp, { label: 'K given to K-means, GMM and Ward', min: 2, max: 8, step: 1, value: S.K, fmt: (v) => String(Math.round(v)), help: 'Starts at the true number of groups. Move it away to see what a wrong K costs.', onInput(v) { S.K = Math.round(v); compute(); } });
  const msS = UI.slider(pp, { label: 'DBSCAN min_samples', min: 2, max: 10, step: 1, value: S.minSamples, fmt: (v) => String(Math.round(v)), help: 'The page reads eps from the knee of the k-distance curve for k = min_samples.', onInput(v) { S.minSamples = Math.round(v); compute(); } });
  const mcsS = UI.slider(pp, { label: 'HDBSCAN min_cluster_size', min: 2, max: 40, step: 1, value: S.mcs, fmt: (v) => String(Math.round(v)), help: 'min_samples is set equal to it, as scikit-learn does by default.', onInput(v) { S.mcs = Math.round(v); compute(); } });
  UI.buttons(pp, [{ id: 'reset', label: 'Reset the three settings', onClick() { Object.assign(S, defaults(shape)); kS.set(S.K); msS.set(S.minSamples); mcsS.set(S.mcs); compute(); } },
    { id: 'tell', label: 'Tell the guide about this data set', title: 'Ticks the guide rows that describe the shape you chose (not K)', onClick() { setSel(SHAPES[shape].traits); } }]);

  const rp = UI.panel(side, 'At these settings');
  const Rd = UI.read(rp, [{ id: 'best', label: 'Best ARI here' }, { id: 'equal', label: 'Within 0.02 of it' }, { id: 'guide', label: 'Guide\'s first choice' }, { id: 'guideari', label: 'Its ARI here' }, { id: 'eps', label: 'DBSCAN eps (knee)' }, { id: 'noise', label: 'Noise points' }]);
  UI.note(rp, 'A card with a green outline scores within 0.02 of the best ARI on this data set. One seed is one draw: press the button below for 20.');
  const sp = UI.panel(side, 'Is it typical? ' + NSEEDS + ' seeds');
  const pg = UI.progress(sp), pgBar = sp.querySelector('.progress'), runOut = h('div'); pgBar.style.display = 'none';
  UI.buttons(sp, [{ id: 'run', label: 'Run seeds 1 to ' + NSEEDS + ' on this data set', onClick() { startRun(); } }]); sp.append(runOut);
  UI.note(sp, 'Uses the three settings above. The table at the bottom of the page uses the defaults on all seven data sets.');

  /* ----- computing and painting the playground ----- */
  function setShape(v) {
    shape = v; shapeSel.set(v); S.K = SHAPES[v].K; kS.set(S.K); hint.innerHTML = SHAPES[v].hint; runGen++; if (runJob) runJob.stop(); if (typeof pgBar !== 'undefined') pgBar.style.display = 'none'; runOut.textContent = ''; compute();
  }
  function compute() {
    D = makeData(shape, seed); R = runAll(D, S);
    const lim = CLU.limits(D.X, 0.07); Object.values(C).forEach((c) => { c.plot.xlim = lim.xlim.slice(); c.plot.ylim = lim.ylim.slice(); });
    paintCards(); if (revealed && shape === 'moonsNoise') fillReveal();
  }
  /** which colour each found cluster gets, so that a cluster that matches a true group wears that group's colour (noise stays grey) */
  function matchColours(y, lab) {
    let G = 0, K = 0; y.forEach((v) => { if (v + 1 > G) G = v + 1; }); lab.forEach((v) => { if (v + 1 > K) K = v + 1; });
    const tabl = Array.from({ length: K }, () => new Array(G).fill(0)), pairs = [];
    y.forEach((v, i) => { if (v >= 0 && lab[i] >= 0) tabl[lab[i]][v]++; });
    for (let c = 0; c < K; c++) for (let g = 0; g < G; g++) pairs.push([tabl[c][g], c, g]);
    pairs.sort((p, q) => q[0] - p[0] || p[1] - q[1]);
    const colour = new Array(K).fill(-1), used = new Set();
    pairs.forEach(([v, c, g]) => { if (v > 0 && colour[c] < 0 && !used.has(g)) { colour[c] = g; used.add(g); } });
    let nx = 0; for (let c = 0; c < K; c++) if (colour[c] < 0) { while (used.has(nx)) nx++; colour[c] = nx; used.add(nx); }
    return colour;
  }
  const chipClass = (v) => (v >= 0.9 ? 'good' : v >= 0.6 ? 'warn' : 'bad');
  function params(id) {
    return id === 'kmeans' ? 'K = ' + S.K : id === 'gmm' ? 'K = ' + S.K + ', full covariance' : id === 'ward' ? 'K = ' + S.K : id === 'dbscan' ? 'eps ' + R.dbscan.eps.toFixed(2) + ', min_samples ' + S.minSamples : 'min_cluster_size ' + S.mcs;
  }
  function describe(id) {
    const r = R[id]; if (r.error) return '<b>Could not be fitted.</b> A component collapsed onto a few points. Try another seed.';
    const sc = r.score, k = sc.nClusters, G = SHAPES[shape].K, nz = D.y.filter((v) => v < 0).length, soft = id === 'dbscan' || id === 'hdbscan';
    let s = '<b>' + k + ' cluster' + (k === 1 ? '' : 's') + '</b> (the data has ' + G + ')' + (soft ? ', <b>' + pct(sc.noiseShare) + '</b> called noise.' : '.');
    if (nz) s += ' ' + (soft ? '' : 'No noise label: the ' + nz + ' noise points sit inside clusters. ') + 'ARI on the real groups only: <b>' + fmtAri(sc.ariGroups) + '</b>.';
    else if (soft && sc.noiseShare > 0) s += ' The data has no noise, so every point called noise is a mistake.';
    return s;
  }
  function paintCards() {
    const guideTot = {}; ranking.forEach((m) => { guideTot[m.id] = m.total; });
    const aris = MID.map((id) => (R[id].score ? R[id].score.ari : -Infinity)), mx = Math.max.apply(null, aris), nz = D.y.filter((v) => v < 0).length, G = SHAPES[shape].K;
    // truth
    C.truth.ari.style.display = 'none'; C.truth.ttl.textContent = 'True groups'; C.truth.sub.textContent = G + ' groups' + (nz ? ' and ' + nz + ' noise points' : '');
    C.truth.verdictEl.innerHTML = 'The groups as the generator made them. ' + (nz ? 'Grey crosses are the ' + nz + ' noise points. ' : '') + 'The five other cards are scored against this.';
    C.truth.plot.draw = (p) => { p.axes({ grid: true, xlabel: 'x', ylabel: 'y' }); DEN.scatter(p, D.X, D.y, { r: 3.4 }); }; C.truth.plot.redraw();
    C.truth.el.classList.remove('best');
    MID.forEach((id, j) => {
      const c = C[id], r = R[id], ok = !!r.score;
      c.ttl.textContent = MNAME[id]; c.sub.innerHTML = params(id) + ' · guide score ' + signed(guideTot[id]);
      c.ari.textContent = ok ? 'ARI ' + fmtAri(r.score.ari) : 'ARI –'; c.ari.className = 'cm-ari ' + (ok ? chipClass(r.score.ari) : '');
      c.verdictEl.innerHTML = describe(id); c.el.classList.toggle('best', ok && r.score.ari >= mx - 0.02);
      const colour = r.error ? null : matchColours(D.y, r.labels), lab = r.error ? null : r.labels.map((l) => (l < 0 ? -1 : colour[l]));
      c.plot.draw = (p) => {
        p.axes({ grid: true, xlabel: 'x', ylabel: 'y' }); const col = p.col;
        if (r.error) { D.X.forEach((q) => p.dot(q[0], q[1], { fill: col.muted, r: 3.2, alpha: 0.6, lw: 0 })); return; }
        if (id === 'hdbscan') DEN.probScatter(p, D.X, lab, r.probabilities, { rMin: 2.4, rMax: 5.2 }); else DEN.scatter(p, D.X, lab, { r: 3.4 });
        if (id === 'kmeans') r.centers.forEach((m, k) => p.dot(m[0], m[1], { shape: 'star', r: 9, fill: CLU.cls(colour[k]).color, stroke: col.ink, lw: 2 }));
        if (id === 'gmm') r.model.means.forEach((m, k) => { const st = CLU.cls(colour[k]).color, S2 = r.model.covs[k]; if (S2[0][0] > 0 && S2[1][1] > 0) { CLU.ellipse(p, m, S2, 1, { color: st, w: 2.2, fill: 0.1 }); p.dot(m[0], m[1], { shape: 'star', r: 8, fill: st, stroke: col.ink, lw: 1.8 }); } });
        if (id === 'dbscan') { const x0 = p.vx[0] + r.eps * 1.25, y0 = p.vy[0] + r.eps * 1.25; DEN.epsCircle(p, [x0, y0], r.eps, { color: col.ink2, w: 1.6, dash: null, fill: 0.1 }); p.text(x0 + r.eps * 1.3, y0, 'eps', { size: 12, color: col.ink2, halo: true }); }
      };
      c.plot.setLabel(MNAME[id] + ', ' + params(id) + '. ' + (ok ? 'ARI ' + fmtAri(r.score.ari) + '. ' : '') + c.verdictEl.textContent); c.plot.redraw();
    });
    C.truth.plot.setLabel('True groups. ' + C.truth.sub.textContent);
    // readouts
    const best = MID.filter((id, j) => aris[j] >= mx - 0.02), bestTop = MID.filter((id, j) => aris[j] === mx), top1 = ranking.filter((m) => m.rank === 1 && ranking[0].n > 0).map((m) => m.id);
    const near = best.filter((x) => !bestTop.includes(x));
    Rd.set('best', list(bestTop) + ' ' + fmtAri(mx)); Rd.set('equal', near.length ? list(near) : 'none');
    if (top1.length) {
      const ta = Math.max.apply(null, top1.map((id) => (R[id].score ? R[id].score.ari : -Infinity)));
      Rd.set('guide', top1.map((id) => MSHORT[id]).join(', ') + (top1.length > 1 ? ' (tied)' : '')); Rd.set('guideari', fmtAri(ta) + (ta >= mx - 0.02 ? ', about the best' : ', the best is ' + fmtAri(mx)), ta >= mx - 0.02 ? 'good' : ta >= mx - 0.1 ? 'warn' : 'bad');
    } else { Rd.set('guide', 'nothing ticked'); Rd.set('guideari', '–'); }
    Rd.set('eps', R.dbscan.eps.toFixed(2)); Rd.set('noise', nz ? nz + ' of ' + D.X.length + ' (' + pct(nz / D.X.length) + ')' : 'none');
  }

  /* ----- the 20-seed run at the current settings ----- */
  function startRun() {
    const my = ++runGen; if (runJob) runJob.stop(); runOut.textContent = ''; pgBar.style.display = ''; const ev = emptyEv(), sh = shape, S0 = Object.assign({}, S), seeds = Array.from({ length: NSEEDS }, (_, i) => i + 1);
    runJob = EVU.job(evidenceGen(sh, S0, seeds, ev), { progress: pg, done() {
      if (my !== runGen) return; pgBar.style.display = 'none'; const sm = summarise(ev), rows = MID.map((id) => { const f = finite(ev.ari[id]); return [{ text: MSHORT[id], cls: sm.bestIds.includes(id) ? 'good' : '' }, fmtAri(mean(ev.ari[id])), f.length ? fmtAri(Math.min.apply(null, f)) : '–', sm.good[id] + ' of ' + NSEEDS]; });
      EVU.table(runOut, ['Method', 'Mean ARI', 'Lowest', 'ARI 0.9 or more'], rows, { cls: 'compact', caption: 'ARI over seeds 1 to ' + NSEEDS });
      runOut.append(h('p', { class: 'note', style: { marginTop: '8px' }, html: SHAPES[sh].label + ', K = ' + S0.K + ', min_samples ' + S0.minSamples + ', min_cluster_size ' + S0.mcs + '. Best mean: <b>' + list(sm.bestIds) + '</b>.' }));
    } });
  }

  /* ---------- guide versus evidence over seven shapes (defaults) ---------- */
  const evCard = UI.panel(stage, 'Guide versus evidence: seven data sets, ' + NSEEDS + ' seeds each, defaults');
  UI.note(evCard, 'For every data set the guide is told the traits of that shape (the "Tell the guide" button does the same). K is left out, because the evidence hands the true K to K-means, GMM and Ward. The table shows the <b>mean ARI over seeds 1 to ' + NSEEDS + '</b>; bold green is the best mean. A gap smaller than ' + TIE.toFixed(2) + ' counts as a tie. On a phone, swipe the table sideways to see its last two columns.');
  const evPg = UI.progress(evCard), evOut = h('div'), evSum = h('div'); evCard.append(evOut, evSum);
  function paintEvidence() {
    evOut.textContent = ''; const rows = [], tot = { agree: 0, close: 0, disagree: 0, same: 0, undecided: 0 }, rev = [];
    SHAPE_IDS.forEach((sh) => {
      const e = EV[sh]; if (!e) { rows.push([{ text: SHAPES[sh].label }, '…', '…', '…', '…', '…', '…', '…']); return; }
      const sm = e.sm, cmp = e.cmp; tot[cmp.verdict]++; tot.same += cmp.pairs.same; tot.undecided += cmp.pairs.undecided; cmp.pairs.reversed.forEach((r) => rev.push({ sh, r }));
      let v = cmp.verdict === 'agree' ? 'Agree' : cmp.verdict === 'close' ? 'Close: ' + list(sm.bestIds) + ' is ' + cmp.gap.toFixed(2) + ' ahead' : 'Disagree: ' + list(sm.bestIds) + ' is ' + cmp.gap.toFixed(2) + ' ahead';
      if (cmp.verdict === 'agree' && cmp.top.length > 1 && cmp.topBest - cmp.topWorst > 0.1) v += ', but ' + list(cmp.top.filter((id) => sm.means[id] < cmp.topBest - 0.1)) + ' is ' + (cmp.topBest - cmp.topWorst).toFixed(2) + ' behind';
      rows.push([{ text: SHAPES[sh].label }].concat(MID.map((id) => ({ text: fmtAri(sm.means[id]), cls: sm.bestIds.includes(id) ? 'good' : '' })), [{ text: list(cmp.top) + (cmp.top.length > 1 ? ' (tied)' : '') }, { text: v, cls: cmp.verdict === 'agree' ? 'good' : cmp.verdict === 'close' ? 'warn' : 'bad' }]));
    });
    EVU.table(evOut, ['Data set'].concat(METHODS.map((m) => m.short), ['Guide\'s first choice', 'Guide against evidence']), rows, { cls: 'compact', caption: 'Mean ARI of five methods on seven data sets, with the guide\'s first choice' });
    evSum.textContent = ''; if (SHAPE_IDS.some((sh) => !EV[sh])) return;
    const li = [];
    li.push('<b>First choice.</b> The best method is in the guide\'s top group on <b>' + tot.agree + ' of 7</b> data sets, within ' + TIE.toFixed(2) + ' of it on <b>' + tot.close + '</b>, and further away on <b>' + tot.disagree + '</b>.');
    li.push('<b>Order of the rest.</b> Of the ' + (tot.same + rev.length) + ' pairs of methods that both the guide and the evidence separate, <b>' + tot.same + '</b> are ordered the same way and <b>' + rev.length + '</b> the opposite way' + (rev.length ? ': ' + rev.map((x) => 'on <i>' + SHAPES[x.sh].label.toLowerCase() + '</i> the guide puts ' + MSHORT[x.r.guideAbove] + ' above ' + MSHORT[x.r.guideBelow] + ' (' + fmtAri(x.r.aMean) + ' against ' + fmtAri(x.r.bMean) + ')').join('; ') : '') + '. Another ' + tot.undecided + ' pairs are tied in the guide or in the evidence.');
    const mo = EV.moons.sm, st = EV.stretched.sm, un = EV.unequal.sm;
    li.push('<b>Where it needs care.</b> On <i>two moons</i> the guide ranks DBSCAN and HDBSCAN together, yet DBSCAN scores ' + fmtAri(mo.means.dbscan) + ' and HDBSCAN ' + fmtAri(mo.means.hdbscan) + ': the eps came from the knee of the k-distance curve, which is a guide, not the answer. On <i>stretched strips</i> HDBSCAN (' + fmtAri(st.means.hdbscan) + ') edges out the mixture (' + fmtAri(st.means.gmm) + '; ARI of 0.9 or more on ' + st.good.gmm + ' of ' + NSEEDS + ' seeds, against ' + st.good.hdbscan + ' for HDBSCAN): the strips do not touch, which suits a density method. On <i>unequal size and spread</i> the groups touch and the mixture wins by far (' + fmtAri(un.means.gmm) + ' against ' + fmtAri(un.means.hdbscan) + ' for HDBSCAN).');
    const bn = EV.blobsNoise.ev, gb = (id) => fmtAri(mean(bn.ariGroups[id]));
    li.push('<b>What noise costs.</b> On <i>round blobs with noise</i>, K-means, GMM and Ward score ' + fmtAri(EV.blobsNoise.sm.means.kmeans) + ', but on the points of the real groups only they score ' + gb('kmeans') + ', ' + gb('gmm') + ' and ' + gb('ward') + ': they find the blobs and lose only because they must put the 30 noise points into clusters. If you do not need the noise left out, the noise row should not count against them.');
    evSum.append(h('ul', { class: 'cm-list', html: li.map((s) => '<li>' + s + '</li>').join('') }));
  }
  function startAll() {
    const order = [shape].concat(SHAPE_IDS.filter((s) => s !== shape)), seeds = Array.from({ length: NSEEDS }, (_, i) => i + 1);
    const gen = function* () {
      for (let i = 0; i < order.length; i++) {
        const sh = order[i], ev = emptyEv(), g = evidenceGen(sh, defaults(sh), seeds, ev); let r; while (!(r = g.next()).done) yield (i + r.value) / order.length;
        const sm = summarise(ev); EV[sh] = { ev, sm, cmp: compare(sh, sm) }; paintEvidence(); if (revealed && sh === 'moonsNoise') fillReveal();
      }
    };
    const bar = evCard.querySelector('.progress'); allJob = EVU.job(gen(), { progress: evPg, done() { bar.style.display = 'none'; } });
  }

  /* ---------- how far to trust it, and the next step ---------- */
  const trust = UI.panel(stage, 'How far to trust this');
  trust.append(h('ul', { class: 'cm-list', html: [
    '<b>The guide is a first guess.</b> The scores are my judgement from Sessions 8 and 9. Use them to choose which two or three methods to try, not to skip trying.',
    '<b>The playground checks only some rows.</b> Shape, noise and density can be tested on toy data. Soft membership, size of n and explaining to a team describe what a method outputs and what it costs, so no toy data set can test them.',
    '<b>Defaults are not tuned.</b> Move <i>HDBSCAN min_cluster_size</i> or <i>DBSCAN min_samples</i> and the winner can change. A tuned method on its own best settings would score higher than the numbers here.',
    '<b>ARI needs labels you will not have.</b> The toy data come with true groups. Your data will not, so you will compare silhouette, Davies-Bouldin, stability and the noise share, and you will read a profile.',
    '<b>Seven toy shapes are not your data.</b> On the 5,852 real customers of Session 8 there are no clean gaps in density: there are two dense cores and a continuum. No table can choose for you there.'].map((s) => '<li>' + s + '</li>').join('') }));
  const next = UI.panel(stage, 'From the guide to Assignment 2 task 1');
  const L = (slug, text) => '<a href="' + UI.root + slug + '/">' + text + '</a>';
  next.append(h('p', { class: 'note', html: 'Task 1 (due in Session 14) segments the customers with <b>K-means, GMM and HDBSCAN</b>. The guide narrows the field. The recipe below decides with evidence:' }),
    h('ol', { class: 'cm-steps', html: [
      '<b>Prepare</b> the features as in Session 8: log1p, then standardise recency, frequency and monetary (' + L('clustering/features-decide', 'features page') + ').',
      '<b>Fit</b> K-means for several K, a GMM with full covariance, and HDBSCAN for several <code>min_cluster_size</code> values.',
      '<b>Score</b> each fit with the silhouette (all points and non-noise points) and Davies-Bouldin, and print the <b>noise share</b> beside every score (' + L('clustering-density/evaluate-metrics', 'scores page') + ').',
      '<b>Check stability</b>: 20 subsamples of 80%, the mean ARI between fits (' + L('clustering-density/cluster-stability', 'stability page') + ').',
      '<b>Profile</b> the segments you keep: size, median recency, frequency and monetary in original units, share of revenue (' + L('clustering/profile-segments', 'profiles page') + ').',
      '<b>Decide and write</b>: one table with all the scores and three sentences: which method, why, and what the segments are for (' + L('clustering-density/customer-scorecard', 'scorecard page') + ').'].map((s) => '<li>' + s + '</li>').join('') }));

  /* ---------- go ---------- */
  setShape(shape); refreshGuide(); startAll();
  window.addEventListener('themechange', () => { paintCards(); });
})();
