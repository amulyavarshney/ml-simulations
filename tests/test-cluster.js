// node tests/test-cluster.js : checks ml-cluster.js (K-means, hierarchical clustering, Gaussian mixtures, metrics, PCA helper, toy and real data)
// against scikit-learn and SciPy (tests/reference_cluster.json, made by tests/make_reference_cluster.py), and by property.
global.self = global; require('../assets/data/retail.js'); const ML = require('../assets/ml-cluster.js'); const ref = require('./reference_cluster.json');
let fails = 0, passes = 0; const ok = (name, cond, extra) => { console.log((cond ? 'PASS ' : 'FAIL ') + name + (extra ? '  ' + extra : '')); if (cond) passes++; else fails++; };
const flat = (a) => (Array.isArray(a) || ArrayBuffer.isView(a) ? Array.from(a).flatMap(flat) : [a]);
const maxAbs = (a, b) => { const x = flat(a), y = flat(b); if (x.length !== y.length) return Infinity; let m = 0; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i])); return m; };
const maxRel = (a, b, floor) => { const x = flat(a), y = flat(b); if (x.length !== y.length) return Infinity; let m = 0; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i]) / Math.max(Math.abs(y[i]), floor == null ? 1e-2 : floor)); return m; };
const sci = (v) => v.toExponential(1);
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const time = (f) => { const t0 = process.hrtime.bigint(); const r = f(); return { r, ms: Number(process.hrtime.bigint() - t0) / 1e6 }; };
const perm1 = (labels) => { const m = new Map(); return labels.map((l) => { if (!m.has(l)) m.set(l, m.size); return m.get(l); }); }; // renumber by first appearance

/* ---------------- K-means against scikit-learn (Lloyd, fixed starting centres) ---------------- */
for (const c of ref.kmeans) {
  const r = ML.kmeans(c.X, c.k, { init: c.init, tol: c.tol });
  ok('K-means ' + c.name + ': labels equal KMeans', same(r.labels, c.labels), 'n = ' + c.X.length + ', k = ' + c.k);
  ok('K-means ' + c.name + ': centres, inertia and number of iterations equal KMeans', maxRel(r.centers, c.centers) < 1e-10 && maxRel([r.inertia], [c.inertia]) < 1e-10 && r.iters === c.n_iter,
    'centres ' + sci(maxAbs(r.centers, c.centers)) + ', inertia ' + sci(Math.abs(r.inertia - c.inertia)) + ', iterations ' + r.iters + ' vs ' + c.n_iter);
}
{
  // step API: assign and update are separate calls; the history never shows the inertia going up
  let worst = 0, steps = 0, allSame = true;
  for (const c of ref.kmeans) {
    const s = ML.kmeansInit(c.X, c.k, c.init); let prev = Infinity;
    for (let it = 0; it < 60 && !s.converged; it++) {
      ML.kmeansAssign(s); if (s.inertia > prev + 1e-9 * prev) worst = Math.max(worst, s.inertia - prev); prev = s.inertia; steps++;
      if (s.converged) break;
      ML.kmeansUpdate(s); if (s.inertia > prev + 1e-9 * prev) worst = Math.max(worst, s.inertia - prev); prev = s.inertia; steps++;
    }
    const full = ML.kmeans(c.X, c.k, { init: c.init, tol: 0 }); allSame = allSame && same(s.labels, full.labels) && maxAbs(s.centers, full.centers) < 1e-9;
    const h = s.history.filter((e) => e.phase !== 'init').map((e) => e.inertia); for (let i = 1; i < h.length; i++) if (h[i] > h[i - 1] * (1 + 1e-12)) worst = Math.max(worst, h[i] - h[i - 1]);
  }
  ok('K-means step API: inertia never increases (assign or update), over ' + steps + ' half-steps', worst === 0, 'worst rise ' + sci(worst));
  ok('K-means step API: stepping to convergence gives the same labels and centres as ML.kmeans', allSame);
  const s = ML.kmeansInit(ref.kmeans[0].X, 3, ref.kmeans[0].init); ML.kmeansAssign(s); const afterAssign = s.centers.map((c) => c.slice()); ML.kmeansUpdate(s);
  ok('K-means step API: assign leaves the centres where they were, update moves them', maxAbs(afterAssign, ref.kmeans[0].init) < 1e-12 && maxAbs(s.centers, afterAssign) > 1e-3 && s.iter === 1 && s.history.length === 3);
}
{
  const X = ref.kmeans[0].X, a = ML.kmeans(X, 3, { nInit: 6, seed: 5, keepRuns: true }), b = ML.kmeans(X, 3, { nInit: 6, seed: 5 });
  ok('K-means is deterministic for a seed, and nInit keeps the lowest inertia', same(a.labels, b.labels) && a.inertia === Math.min(...a.inertias) && a.runs.length === 6 && a.inertias.length === 6);
  const seeds = ML.kmeansPlusPlus(X, 4, 3), inData = seeds.every((c) => X.some((x) => x[0] === c[0] && x[1] === c[1])); ok('K-means++ seeds are distinct data points', inData && new Set(seeds.map(String)).size === 4);
  const far = ML.kmeans(X, 3, { init: [[-2, -1], [2, -1.5], [500, 500]] });
  ok('K-means: an empty cluster keeps its old centre (no NaN) and has size 0', far.centers[2][0] === 500 && far.centers.every((c) => c.every(isFinite)) && ML.clusterSizes(far.labels, 3)[2] === 0 && far.converged);
  let threw = false; try { ML.kmeans(X.slice(0, 5), 6); } catch (e) { threw = true; } ok('K-means: k above n is an error', threw);
}

/* ---------------- hierarchical clustering against SciPy ---------------- */
for (const c of ref.hclust) for (const m of Object.keys(c.linkages)) {
  const Z = c.linkages[m].Z, t = ML.hclust(c.X, m);
  ok('hclust ' + m + ' (' + c.name + '): merge pairs and sizes equal scipy linkage', t.merges.every((e, i) => e.a === Z[i][0] && e.b === Z[i][1] && e.size === Z[i][3]));
  ok('hclust ' + m + ' (' + c.name + '): merge heights equal scipy linkage' + (m === 'ward' ? ' (Ward heights as SciPy reports them)' : ''), maxRel(t.merges.map((e) => e.height), Z.map((r) => r[2]), 1e-3) < 1e-10, 'max rel diff ' + sci(maxRel(t.merges.map((e) => e.height), Z.map((r) => r[2]), 1e-3)));
  const cutOk = Object.keys(c.linkages[m].maxclust).every((k) => ML.ari(ML.hcutK(t, +k), c.linkages[m].maxclust[k]) === 1 && new Set(ML.hcutK(t, +k)).size === +k);
  const hOk = c.linkages[m].distance.every((d) => ML.ari(ML.hcutHeight(t, d.t), d.labels) === 1);
  ok('hclust ' + m + ' (' + c.name + '): cut into k clusters and cut at a height equal fcluster (maxclust, distance)', cutOk && hOk);
  if (m === 'ward') ok('hclust ward: sse is half the squared height and the sum of all sse equals the total sum of squares', t.merges.every((e) => Math.abs(e.sse - e.height * e.height / 2) < 1e-12) && Math.abs(t.merges.reduce((s, e) => s + e.sse, 0) - ML.inertia(c.X, c.X.map(() => 0))) < 1e-8 * ML.inertia(c.X, c.X.map(() => 0)));
}
{
  const X6 = [[1], [2], [3], [6], [9], [11]];
  for (const m of Object.keys(ref.hclust_six)) { const t = ML.hclust(X6, m), Z = ref.hclust_six[m]; ok('hclust ' + m + ' on the six customers (ties): heights and sizes equal scipy', maxAbs(t.merges.map((e) => e.height), Z.map((r) => r[2])) < 1e-12 && same(t.merges.map((e) => e.size), Z.map((r) => r[3])), 'heights ' + t.merges.map((e) => +e.height.toFixed(3)).join(', ')); }
  const t = ML.hclust(ref.hclust[0].X, 'average'), ord = ML.hLeafOrder(t), lay = ML.dendrogramLayout(t);
  ok('dendrogram: the leaf order is a permutation, leaves sit at 0..n-1, every node is above its children, parents are at the midpoint of their children',
    [...ord].sort((a, b) => a - b).every((v, i) => v === i) && lay.nodes.every((nd) => nd.y >= nd.ya && nd.y >= nd.yb && Math.abs(nd.x - (nd.xa + nd.xb) / 2) < 1e-12) && lay.leafX.every((x, leaf) => ord[x] === leaf) && lay.nodes.length === t.n - 1 && lay.maxHeight === t.merges[t.n - 2].height);
  ok('dendrogram: heights never decrease along the merge list for all four linkages', ['single', 'complete', 'average', 'ward'].every((m) => { const h = ML.hclust(ref.hclust[1].X, m).merges.map((e) => e.height); return h.every((v, i) => i === 0 || v >= h[i - 1]); }));
  const r2 = ML.hcutRange(t, 3), lab = ML.hcutHeight(t, (r2.lo + r2.hi) / 2); ok('hcutRange: a height inside [lo, hi) gives exactly k clusters, and the labels follow the dendrogram order', new Set(lab).size === 3 && ML.hcutRange(t, 1).hi === Infinity && same(perm1(ord.map((leaf) => lab[leaf])), ord.map((leaf) => lab[leaf])));
  let threw = false; try { ML.hclust(Array.from({ length: 401 }, (_, i) => [i, 0]), 'ward'); } catch (e) { threw = /capped at 400/.test(e.message); } ok('hclust refuses more than 400 rows with a clear message', threw);
  const tm = time(() => ML.hclust(ML.toyBlobs(300, 3).X, 'ward')); ok('hclust on 300 points takes under 0.2 s', tm.ms < 200, tm.ms.toFixed(1) + ' ms');
}

/* ---------------- Gaussian mixtures against scikit-learn ---------------- */
{
  let n = 0, worst = { w: 0, m: 0, c: 0, ll: 0, ic: 0, p: 0 }, itOk = true, convOk = true, npOk = true;
  for (const ds of ref.gmm) for (const c of ds.cases) {
    const r = ML.gmm(ds.X, ds.K, { cov: c.cov, regCovar: c.reg, maxIter: c.max_iter, tol: c.tol, init: { means: ds.means, covs: c.covs_init, weights: ds.weights } }); n++;
    worst.w = Math.max(worst.w, maxRel(r.weights, c.weights)); worst.m = Math.max(worst.m, maxRel(r.means, c.means)); worst.c = Math.max(worst.c, maxRel(r.covRaw, c.covariances, 1e-3));
    worst.ll = Math.max(worst.ll, maxRel([r.loglik], [c.loglik])); worst.ic = Math.max(worst.ic, maxRel([r.bic, r.aic], [c.bic, c.aic])); worst.p = Math.max(worst.p, maxRel(r.resp, c.proba, 1e-3));
    itOk = itOk && r.nIter === c.n_iter; convOk = convOk && r.converged === c.converged; npOk = npOk && r.nParams === c.n_params && ML.gmmNParams(ds.K, ds.d, c.cov) === c.n_params;
    if (r.covs.length !== ds.K || r.covs.some((M) => M.length !== ds.d || M.some((row) => row.length !== ds.d))) fails++;
  }
  ok('GMM from fixed starts, ' + n + ' fits (spherical, diag, tied, full; 1-D, 2-D, 3-D; 1, 5 and many EM steps; reg_covar 1e-6 and 5e-2): weights equal GaussianMixture', worst.w < 1e-8, 'max rel diff ' + sci(worst.w));
  ok('GMM from fixed starts: means equal GaussianMixture', worst.m < 1e-8, 'max rel diff ' + sci(worst.m));
  ok('GMM from fixed starts: covariances in scikit-learn\'s native shape (covRaw) equal covariances_', worst.c < 1e-8, 'max rel diff ' + sci(worst.c));
  ok('GMM from fixed starts: total log-likelihood equals score(X) * n, BIC and AIC equal bic(X) and aic(X) to 1e-8 relative', worst.ll < 1e-8 && worst.ic < 1e-8, 'log-likelihood ' + sci(worst.ll) + ', bic/aic ' + sci(worst.ic));
  ok('GMM from fixed starts: responsibilities equal predict_proba', worst.p < 1e-8, 'max rel diff ' + sci(worst.p));
  ok('GMM from fixed starts: number of EM iterations and the converged flag equal n_iter_ and converged_', itOk && convOk);
  ok('GMM: parameter counts equal _n_parameters(); covs are always K full d x d matrices', npOk);
}
{
  const f = ref.findings.n_params_d3; let all = true; for (const ct of Object.keys(f)) for (const K of Object.keys(f[ct])) all = all && ML.gmmNParams(+K, 3, ct) === f[ct][K];
  ok('gmmNParams equals findings.json n_params_d3 for 4 covariance types and K = 1..6 (spherical K=5: 24, diag: 34, tied: 25, full: 49)', all && ML.gmmNParams(5, 3, 'spherical') === 24 && ML.gmmNParams(5, 3, 'diag') === 34 && ML.gmmNParams(5, 3, 'tied') === 25 && ML.gmmNParams(5, 3, 'full') === 49);
  ok('BIC and AIC formulas: p ln(n) - 2 logL and 2p - 2 logL', Math.abs(ML.bic(-100, 5, 200) - (5 * Math.log(200) + 200)) < 1e-12 && ML.aic(-100, 5) === 210);
  let worst = 0; for (const g of ref.gauss) { const lp = g.x.map((x) => ML.gaussLogPdf(g.d === 1 ? x[0] : x, g.d === 1 ? g.mean[0] : g.mean, g.d === 1 ? g.cov[0][0] : g.cov)); worst = Math.max(worst, maxAbs(lp, g.logpdf)); }
  ok('gaussLogPdf equals scipy.stats.multivariate_normal.logpdf (d = 1, 2, 3)', worst < 1e-12, 'max abs diff ' + sci(worst));
  const d1 = ML.gaussLogPdf([0.3, -0.2], [0, 0], 2), d2 = ML.gaussLogPdf([0.3, -0.2], [0, 0], [[2, 0], [0, 2]]), d3 = ML.gaussLogPdf([0.3, -0.2], [0, 0], [2, 2]); ok('gaussLogPdf: a number, a list of variances and a matrix give the same answer', Math.abs(d1 - d2) < 1e-14 && Math.abs(d1 - d3) < 1e-14);
  const L = ML.cholesky([[4, 2], [2, 3]]); ok('cholesky returns the lower factor, and null for a matrix that is not positive definite', Math.abs(L[0][0] - 2) < 1e-14 && Math.abs(L[1][0] - 1) < 1e-14 && Math.abs(L[1][1] - Math.sqrt(2)) < 1e-14 && ML.cholesky([[1, 2], [2, 1]]) === null);
  ok('logSumExp is stable for huge negative numbers', Math.abs(ML.logSumExp([-1000, -1000]) - (-1000 + Math.log(2))) < 1e-12 && ML.logSumExp([-Infinity, -Infinity]) === -Infinity);
}
{
  const m = ref.gmm[0]; const model = ML.gmmModel({ weights: m.weights, means: m.means, covs: m.cases[0].covs_init, cov: 'spherical' });
  const e = ML.gmmEStep(model, m.X), mod2 = ML.gmmMStep(m.X, e.resp, 'spherical', 1e-6), one = ML.gmm(m.X, m.K, { cov: 'spherical', maxIter: 1, tol: 0, init: { means: m.means, covs: m.cases[0].covs_init, weights: m.weights } });
  ok('step API: gmmEStep then gmmMStep is one EM iteration of ML.gmm (same weights, means, covariances; logLik is that of the model before the step)', maxAbs(mod2.means, one.means) < 1e-12 && maxAbs(mod2.covs, one.covs) < 1e-12 && maxAbs(mod2.weights, one.weights) < 1e-12 && Math.abs(e.logLik - one.history[0]) < 1e-9);
  ok('step API: gmmEStep rows are probabilities, wdens rows add up to the mixture density, gmmPredictProba and gmmPredict agree', e.resp.every((r) => Math.abs(r.reduce((a, b) => a + b, 0) - 1) < 1e-12) && e.wdens.every((r, i) => Math.abs(Math.log(r.reduce((a, b) => a + b, 0)) - Math.log(Math.exp(ML.gmmLogLik(model, [m.X[i]])))) < 1e-9) && maxAbs(ML.gmmPredictProba(model, m.X), e.resp) === 0 && same(ML.gmmPredict(model, m.X), e.resp.map((r) => r.indexOf(Math.max(...r)))));
  ok('gmmDensity at a point equals exp of its log-likelihood; gmmBic and gmmAic re-score with the model\'s covariance type', Math.abs(ML.gmmDensity(model, m.X[3]) - Math.exp(ML.gmmLogLik(model, [m.X[3]]))) < 1e-15 && Math.abs(ML.gmmBic(model, m.X) - ML.bic(ML.gmmLogLik(model, m.X), ML.gmmNParams(3, 2, 'spherical'), m.X.length)) < 1e-9 && Math.abs(ML.gmmAic(model, m.X) - ML.aic(ML.gmmLogLik(model, m.X), ML.gmmNParams(3, 2, 'spherical'))) < 1e-9);
}

/* ---------------- the six-customer EM example (hand_em.json) ---------------- */
{
  const H = ref.six.hand, X = H.x.map((v) => [v]); let model = ML.gmmModel({ weights: H.init.pi, means: H.init.mu.map((v) => [v]), covs: H.init.sd.map((s) => [[s * s]]), cov: 'spherical', regCovar: 0 });
  let worst = { dens: 0, r: 0, Nk: 0, mu: 0, sd: 0, pi: 0, ll: 0 };
  H.steps.forEach((st) => {
    const e = ML.gmmEStep(model, X); worst.dens = Math.max(worst.dens, maxRel(e.wdens, st.dens, 1e-12)); worst.r = Math.max(worst.r, maxAbs(e.resp, st.r)); worst.ll = Math.max(worst.ll, Math.abs(e.logLik - st.loglik));
    model = ML.gmmMStep(X, e.resp, 'spherical', 0);
    worst.Nk = Math.max(worst.Nk, maxRel(model.nk, st.Nk)); worst.mu = Math.max(worst.mu, maxRel(model.means, st.mu)); worst.sd = Math.max(worst.sd, maxRel(model.covs.map((M) => Math.sqrt(M[0][0])), st.sd)); worst.pi = Math.max(worst.pi, maxRel(model.weights, st.pi));
  });
  ok('six customers, 8 EM steps by gmmEStep and gmmMStep: weighted densities (E-step table) equal hand_em.json', worst.dens < 1e-9, 'max rel diff ' + sci(worst.dens));
  ok('six customers: responsibilities equal hand_em.json (customer at 6: ' + ML.gmmEStep(ML.gmmModel({ weights: H.init.pi, means: H.init.mu.map((v) => [v]), covs: H.init.sd.map((s) => [[s * s]]), cov: 'spherical' }), X).resp[3][0].toFixed(4) + ')', worst.r < 1e-12 && Math.abs(H.steps[0].r[3][0] - 0.1824) < 5e-5, 'max diff ' + sci(worst.r));
  ok('six customers: N_k, means, standard deviations and weights after every step equal hand_em.json (step 1: mu 2.2251 and 8.7099, sd 1.2449 and 2.1682, pi 0.5207 and 0.4793)', Math.max(worst.Nk, worst.mu, worst.sd, worst.pi) < 1e-9 && Math.abs(H.steps[0].mu[0] - 2.2251) < 5e-5 && Math.abs(H.steps[0].sd[1] - 2.1682) < 5e-5, 'max rel diff ' + sci(Math.max(worst.Nk, worst.mu, worst.sd, worst.pi)));
  ok('six customers: log-likelihood by iteration equals hand_em.json (-15.5653, -14.6320, -14.2532, -14.1999, ...), and never decreases', worst.ll < 1e-9 && H.steps.every((s, i) => i === 0 || s.loglik >= H.steps[i - 1].loglik), 'max diff ' + sci(worst.ll));
  for (const it of ['1', '8']) {
    const r = ML.gmm(X, 2, { cov: 'spherical', maxIter: +it, tol: 0, init: { means: [[2], [8]], covs: [[[4]], [[4]]], weights: [0.5, 0.5] } }), s = ref.six.sklearn[it];
    ok('six customers: ML.gmm with ' + it + ' iteration' + (it === '1' ? '' : 's') + ' equals GaussianMixture(max_iter=' + it + ') with the default reg_covar', maxRel(r.means, s.means.map((v) => [v])) < 1e-9 && maxRel(r.covRaw, s.var) < 1e-9 && maxRel(r.weights, s.weights) < 1e-9);
  }
  const six = ML.toySix(); ok('toySix gives the six customers and the by-hand starting point', same(six.x, [1, 2, 3, 6, 9, 11]) && six.X.length === 6 && six.init.means[0][0] === 2 && six.init.means[1][0] === 8 && same(six.init.sd, [2, 2]));
  const r1 = ML.gmm(six.X, 2, { cov: 'spherical', regCovar: 0, maxIter: 300, tol: 1e-12, init: six.init }); ok('six customers run to convergence: the fixed point is mu = 1.99 and 8.61, sigma = 0.815 and 2.125 (the 8-step values to 3 digits)', Math.abs(r1.means[0][0] - 1.9920) < 2e-3 && Math.abs(r1.means[1][0] - 8.6095) < 2e-3 && Math.abs(Math.sqrt(r1.covs[0][0][0]) - 0.8152) < 1e-3);
}

/* ---------------- EM and K-means properties ---------------- */
{
  let worstExact = 0, worstReg = 0, runs = 0;
  const sets = [['blobs', ML.toyBlobs(240, 4).X], ['correlated', ML.toyCorrelated(240, 5).X], ['unequal', ML.toyUnequal(240, 6).X], ['six', ML.toySix().X]];
  for (const [nm, X] of sets) for (const cov of ['spherical', 'diag', 'tied', 'full']) for (const K of [2, 3]) {
    for (const [reg, tolr] of [[0, 1e-9], [1e-6, 1e-6]]) {
      let r; try { r = ML.gmm(X, K, { cov, regCovar: reg, maxIter: 80, tol: 1e-12, seed: 3 }); } catch (e) { continue; } runs++;
      const h = r.history.concat(r.loglik); let w = 0; for (let i = 1; i < h.length; i++) w = Math.max(w, h[i - 1] - h[i]);
      if (reg === 0) worstExact = Math.max(worstExact, w); else worstReg = Math.max(worstReg, w);
    }
  }
  ok('EM: the log-likelihood never decreases on ' + runs + ' runs with regCovar = 0 (to 1e-9)', worstExact < 1e-9, 'worst fall ' + sci(worstExact));
  ok('EM: with regCovar = 1e-6 the log-likelihood does not fall either on these ' + runs + ' runs (to 1e-9); in theory a regCovar > 0 can make it fall a hair, and on the real customers with 1e-2 it does by up to about 0.05 of 17,000', worstReg < 1e-9, 'worst fall ' + sci(worstReg));
  const r = ML.gmm(ML.toyBlobs(200, 9).X, 3, { nInit: 4, seed: 2 }); ok('GMM: restarts are reported and the best one wins; iterations and flags present', r.inits.length === 4 && Math.abs(r.loglik - Math.max(...r.inits.map((i) => i.loglik))) < 1e-9 && r.nIter >= 1 && r.history.length === r.nIter);
  const a = ML.gmm(ML.toyBlobs(200, 9).X, 3, { nInit: 4, seed: 2 }); ok('GMM is deterministic for a seed', same(a.labels, r.labels) && a.loglik === r.loglik);
  const g = ML.gmmGen(ML.toyBlobs(200, 9).X, 3, { seed: 2 }); let steps = 0, last = 0, res; while (!(res = g.next()).done) { steps++; last = res.value; } ok('gmmGen yields progress in (0, 1] once per EM iteration and returns the same model as gmm', steps > 0 && last <= 1 && res.value.nIter === steps && res.value.loglik === ML.gmm(ML.toyBlobs(200, 9).X, 3, { seed: 2 }).loglik);
  let threw = false; try { ML.gmmEStep(ML.gmmModel({ weights: [1], means: [[0, 0]], covs: [[[1, 1], [1, 1]]] }), [[0, 0]]); } catch (e) { threw = /singular/.test(e.message); } ok('GMM: a singular covariance is a clear error (not NaN)', threw);
  const rm = ML.gmm(ML.toyBlobs(150, 3).X, 3, { init: 'random', seed: 3, cov: 'diag' }); ok('GMM init "random" works', isFinite(rm.loglik) && rm.labels.length === 150);
  const o = ML.gmm(ML.toyBlobs(150, 3).X, 3, { seed: 1 }), c = o.covs[0]; ok('GMM result shapes: weights add to 1, means K x d, covs K x d x d, labels = argmax resp, resp rows add to 1', Math.abs(o.weights.reduce((a2, b) => a2 + b, 0) - 1) < 1e-12 && o.means.length === 3 && o.means[0].length === 2 && c.length === 2 && c[0].length === 2 && o.labels.every((l, i) => o.resp[i][l] === Math.max(...o.resp[i])) && o.resp.every((rw) => Math.abs(rw.reduce((a2, b) => a2 + b, 0) - 1) < 1e-12));
}

/* ---------------- metrics ---------------- */
{
  let ws = 0, wm = 0; for (const c of ref.silhouette) { const r = ML.silhouetteSamples(c.X, c.labels); ws = Math.max(ws, maxAbs(r.s, c.samples)); wm = Math.max(wm, Math.abs(ML.silhouette(c.X, c.labels) - c.score)); }
  ok('silhouette equals silhouette_samples and silhouette_score on 3 sets (one has a one-point cluster, scored 0)', ws < 1e-12 && wm < 1e-12, 'max abs diff ' + sci(Math.max(ws, wm)));
  const X = ref.silhouette[0].X, lab = ref.silhouette[0].labels, sub = ML.silhouetteSamples(X, lab, { sample: 60, seed: 4 }), idx = sub.idx;
  ok('silhouette with a sample: 60 distinct rows, deterministic, and equal to the exact silhouette of those rows', idx.length === 60 && new Set(idx).size === 60 && Math.abs(sub.mean - ML.silhouette(idx.map((i) => X[i]), idx.map((i) => lab[i]))) < 1e-12 && ML.silhouette(X, lab, { sample: 60, seed: 4 }) === sub.mean);
  ok('silhouette of a single cluster is NaN, not a number that looks fine', Number.isNaN(ML.silhouette(X, X.map(() => 0))));
  let wa = 0; for (const c of ref.ari) wa = Math.max(wa, Math.abs(ML.ari(c.a, c.b) - c.ari)); ok('ARI equals adjusted_rand_score on ' + ref.ari.length + ' pairs (random, permuted, trivial, nested, all singletons)', wa < 1e-12, 'max abs diff ' + sci(wa));
  ok('ARI ignores label names (strings, other numbers)', ML.ari(['a', 'b', 'b', 'c'], [5, 9, 9, 1]) === 1);
  const Xi = [[0, 0], [2, 0], [0, 2], [10, 10]], li = [0, 0, 0, 1]; ok('inertia: with the cluster means (48/9) and with given centres', Math.abs(ML.inertia(Xi, li) - 48 / 9) < 1e-12 && Math.abs(ML.inertia(Xi, li, [[2 / 3, 2 / 3], [10, 10]]) - 48 / 9) < 1e-12 && Math.abs(ML.inertia(Xi, li, [[0, 0], [10, 10]]) - 8) < 1e-12);
  const rows = [[1, 10], [2, 20], [3, 30], [100, 1000]], pf = ML.clusterProfile(rows, [0, 0, 0, 1], 3, { valueCol: 1 });
  ok('clusterProfile: sizes, shares, medians, means and the share of the value column; an empty cluster is reported', pf[0].n === 3 && pf[0].median[1] === 20 && pf[0].mean[0] === 2 && Math.abs(pf[1].valueShare - 1000 / 1060) < 1e-12 && Math.abs(pf[0].share - 0.75) < 1e-12 && pf[2].n === 0 && Number.isNaN(pf[2].median[0]));
  ok('median, skewness and corrMatrix', ML.median([3, 1, 2]) === 2 && ML.median([4, 1, 2, 3]) === 2.5 && Math.abs(ML.skewness([1, 2, 3, 10]) - 1.763632614803888) < 1e-12 && Math.abs(ML.corrMatrix([[1, 2], [2, 4.1], [3, 5.9], [4, 8.2]])[0][1] - 0.9989922980237592) < 1e-12 && ML.corrMatrix([[1, 5], [2, 3], [3, 9]])[1][1] === 1);
}
{
  const t1 = ML.toyBlobs(300, 5), z = ML.logStd([[0, 10], [1, 20], [3, 40]]), s = ML.standardise([[1, 5], [3, 5], [5, 5]]);
  ok('standardise: mean 0, population sd 1, a constant column stays 0 with sd 1; logStd is log1p then standardise and apply() scores a new row', Math.abs(s.Z[0][0] + Math.sqrt(1.5)) < 1e-12 && s.sd[1] === 1 && s.Z.every((r) => r[1] === 0) && Math.abs(z.mean[0] - (0 + Math.log(2) + Math.log(4)) / 3) < 1e-12 && maxAbs(z.apply([1, 20]), z.Z[1]) < 1e-12 && ML.logStd([[1], [2]], { log: false }).mean[0] === 1.5);
  let threw = false; try { ML.logStd([[-2]]); } catch (e) { threw = true; } ok('logStd refuses negative values (log1p would give NaN)', threw);
}

/* ---------------- PCA helper ---------------- */
for (const c of ref.pca) {
  const p = ML.pcaScores(c.X, 5, { scale: c.scale }), w = ML.pcaScores(c.X, 3, { scale: c.scale, whiten: true });
  ok('PCA (' + (c.scale ? 'standardised' : 'raw') + ' columns): explained variance ratios and eigenvalues equal PCA', maxAbs(p.ratio, c.ratio) < 1e-12 && maxRel(p.values, c.values) < 1e-10);
  const signs = c.components.map((r, i) => (r.reduce((a, v, j) => a + v * p.loadings[i][j], 0) < 0 ? -1 : 1));
  ok('PCA (' + (c.scale ? 'standardised' : 'raw') + '): loadings, scores and whitened scores equal PCA up to the sign of each component', maxAbs(p.loadings.map((r, i) => r.map((v) => v * signs[i])), c.components) < 1e-9 && maxAbs(p.scores.map((r) => r.map((v, i) => v * signs[i])), c.scores) < 1e-9 && maxAbs(w.scores.map((r) => r.map((v, i) => v * signs[i])), c.white_scores.map((r) => r.slice(0, 3))) < 1e-9);
  const sd = [0, 1, 2].map((j) => Math.sqrt(w.scores.reduce((a, r) => a + r[j] * r[j], 0) / (w.scores.length - 1))); ok('PCA whitening: every kept score has variance 1', sd.every((v) => Math.abs(v - 1) < 1e-9));
}

/* ---------------- toy data ---------------- */
{
  const gens = { toyBlobs: ML.toyBlobs, toyUnequal: ML.toyUnequal, toyStretched: ML.toyStretched, toyMoons: ML.toyMoons, toyOutliers: ML.toyOutliers, toyCorrelated: ML.toyCorrelated };
  for (const name of Object.keys(gens)) {
    const a = gens[name](300, 7), b = gens[name](300, 7), c = gens[name](300, 8), box = Math.max(...a.X.flat().map(Math.abs));
    ok(name + ': 300 two-dimensional points, labels, same seed same data, other seed other data, inside about [-5.2, 5.2]', a.X.length === 300 && a.y.length === 300 && a.X.every((p) => p.length === 2 && p.every(isFinite)) && same(a.X.flat(), b.X.flat()) && !same(a.X.flat(), c.X.flat()) && box < 5.2, 'largest coordinate ' + box.toFixed(2));
  }
  const bl = ML.toyBlobs(300, 5), counts = [0, 1, 2].map((k) => bl.y.filter((v) => v === k).length); ok('toyBlobs: three equal groups; k and sd options work', same(counts, [100, 100, 100]) && ML.toyBlobs(100, 1, { k: 5 }).y.filter((v) => v === 4).length === 20);
  const un = ML.toyUnequal(300, 5); ok('toyUnequal: groups of 180, 75 and 45 points', same([0, 1, 2].map((k) => un.y.filter((v) => v === k).length), [180, 75, 45]));
  const out = ML.toyOutliers(300, 5, { nOut: 6 }); ok('toyOutliers: 6 far points labelled -1, and none when nOut is 0', out.y.filter((v) => v === -1).length === 6 && ML.toyOutliers(300, 5, { nOut: 0 }).y.every((v) => v >= 0) && out.X.filter((p, i) => out.y[i] === -1).every((p) => Math.hypot(p[0], p[1]) > 4.2));
  // the failures the pages are built to show (typical, averaged over several seeds)
  const avg = (f) => { let s = 0; for (let sd = 1; sd <= 6; sd++) s += f(sd); return s / 6; };
  const km = (X, k, sd) => ML.kmeans(X, k, { nInit: 5, seed: sd }), gm = (X, k, sd, cov) => ML.gmm(X, k, { cov: cov || 'full', nInit: 10, seed: sd, regCovar: 1e-4 });
  const round = avg((sd) => { const d = ML.toyBlobs(300, sd); return ML.ari(km(d.X, 3, sd).labels, d.y); });
  const moonsK = avg((sd) => { const d = ML.toyMoons(300, sd); return ML.ari(km(d.X, 2, sd).labels, d.y); }), moonsS = avg((sd) => { const d = ML.toyMoons(300, sd); return ML.ari(ML.hcutK(ML.hclust(d.X, 'single'), 2), d.y); });
  const strK = avg((sd) => { const d = ML.toyStretched(300, sd); return ML.ari(km(d.X, 3, sd).labels, d.y); }), strG = avg((sd) => { const d = ML.toyStretched(300, sd); return ML.ari(gm(d.X, 3, sd).labels, d.y); });
  const unK = avg((sd) => { const d = ML.toyUnequal(300, sd); return ML.ari(km(d.X, 3, sd).labels, d.y); }), unG = avg((sd) => { const d = ML.toyUnequal(300, sd); return ML.ari(gm(d.X, 3, sd).labels, d.y); });
  console.log('   mean ARI against the truth over 6 seeds: blobs K-means ' + round.toFixed(2) + '; moons K-means ' + moonsK.toFixed(2) + ', single linkage ' + moonsS.toFixed(2) + '; stretched K-means ' + strK.toFixed(2) + ', GMM ' + strG.toFixed(2) + '; unequal K-means ' + unK.toFixed(2) + ', GMM ' + unG.toFixed(2));
  ok('toy data tell their stories: K-means is right on round blobs, wrong on moons (single linkage right), wrong on stretched groups and unequal groups (a GMM with 10 restarts is right)', round > 0.95 && moonsK < 0.5 && moonsS > 0.95 && strK < 0.75 && strG > 0.9 && strG - strK > 0.25 && unK < 0.5 && unG > 0.9);
  const cs = ML.toyCorrelated(600, 3), shared = ML.toyCorrelated(600, 3, { shared: true }), bics = (d) => ['spherical', 'diag', 'tied', 'full'].map((ct) => ML.gmm(d.X, 3, { cov: ct, nInit: 3, seed: 1 }).bic);
  const b1 = bics(cs), b2 = bics(shared); console.log('   BIC (spherical, diag, tied, full): different groups ' + b1.map((v) => v.toFixed(0)).join(', ') + '; shared covariance ' + b2.map((v) => v.toFixed(0)).join(', '));
  ok('toyCorrelated: full wins by BIC when the groups have different shapes; tied beats diag and spherical (and is within reach of full) when they share one', b1.indexOf(Math.min(...b1)) === 3 && b2[2] < b2[1] && b2[2] < b2[0] && b2[2] <= b2[3] + 10);
}
{
  const cov = [[2.0, 0.9], [0.9, 1.0]], P = ML.ellipsePoints([1, -2], cov, 2.5, 50), e = ML.ellipseParams(cov, 1), inv = (() => { const d = cov[0][0] * cov[1][1] - cov[0][1] * cov[1][0]; return [[cov[1][1] / d, -cov[0][1] / d], [-cov[1][0] / d, cov[0][0] / d]]; })();
  const maha = P.map((p) => { const x = p[0] - 1, y = p[1] + 2; return Math.sqrt(x * (inv[0][0] * x + inv[0][1] * y) + y * (inv[1][0] * x + inv[1][1] * y)); });
  ok('ellipsePoints: every point is exactly 2.5 standard deviations from the mean, and the polygon closes; ellipseParams eigenvalues sum to the trace', maha.every((m) => Math.abs(m - 2.5) < 1e-12) && P.length === 51 && Math.abs(P[0][0] - P[50][0]) < 1e-12 && Math.abs(e.l1 + e.l2 - 3) < 1e-12 && Math.abs(e.rx * e.rx - e.l1) < 1e-12 && Math.abs(e.l1 * e.l2 - (2 * 1 - 0.81)) < 1e-12);
}

/* ---------------- the real customers ---------------- */
{
  const R = ML.retail(), real = ref.real, fi = ref.findings;
  const cols = ML.RETAIL_COLS; let sums = true; cols.forEach((c, j) => { let s = 0; for (const r of R.X6) s += r[j]; if (Math.abs(s - real.col_sums[c]) > 1e-6 * Math.max(1, Math.abs(real.col_sums[c]))) sums = false; });
  ok('retail data: 5,852 customers, six columns in the order recency, frequency, monetary, items, aov, tenure, with the column sums and id sum of the table', R.n === 5852 && R.X6.length === 5852 && R.X6[0].length === 6 && R.ids.length === 5852 && sums && R.ids.reduce((a, b) => a + b, 0) === real.id_sum && same(R.cols, ['recency', 'frequency', 'monetary', 'items', 'aov', 'tenure']) && R.ids[0] === 12346 && R.X6[0][0] === 325);
  const rfm = R.X6.map((r) => r.slice(0, 3)), sk = [0, 1, 2].map((j) => ML.skewness(rfm.map((r) => r[j]))), skl = [0, 1, 2].map((j) => ML.skewness(rfm.map((r) => Math.log1p(r[j]))));
  ok('skewness of recency, frequency, monetary equals pandas .skew() (to 1e-10) and findings.json (0.89, 12.04, 25.58 raw)', maxRel(sk, cols.slice(0, 3).map((c) => real.skew_raw[c])) < 1e-10 && sk.every((v, i) => Math.abs(v - Object.values(fi.skew_raw)[i]) < 0.005), sk.map((v) => v.toFixed(2)).join(', '));
  ok('skewness after log1p equals pandas (to 1e-10) and findings.json (-0.55, 1.00, 0.27)', maxRel(skl, cols.slice(0, 3).map((c) => real.skew_log[c])) < 1e-10 && skl.every((v, i) => Math.abs(v - Object.values(fi.skew_log)[i]) < 0.005), skl.map((v) => v.toFixed(2)).join(', '));
  const s3 = ML.retailLogStd(), C = ML.corrMatrix(s3.Z);
  ok('log1p then standardise: mean, sd and rows equal NumPy; correlations equal np.corrcoef and findings.json (F-M 0.85, R-F -0.56, R-M -0.50)', maxRel(s3.mean, real.mean) < 1e-12 && maxRel(s3.sd, real.sd) < 1e-12 && maxAbs(s3.Z.slice(0, 3), real.Z_first) < 1e-12 && maxAbs(s3.Z.slice(-2), real.Z_last) < 1e-12 && maxAbs(C, real.corr_log) < 1e-12 && Math.abs(C[1][2] - fi.corr_log.frequency.monetary) < 0.005 && Math.abs(C[0][1] - fi.corr_log.recency.frequency) < 0.005 && Math.abs(C[0][2] - fi.corr_log.recency.monetary) < 0.005,
    'F-M ' + C[1][2].toFixed(3) + ', R-F ' + C[0][1].toFixed(3) + ', R-M ' + C[0][2].toFixed(3));
  ok('27.6% of customers bought once', Math.abs(R.X6.filter((r) => r[1] === 1).length / R.n - real.share_one_order) < 1e-15 && Math.abs(real.share_one_order - 0.2765) < 5e-4);
  const sub = ML.retailLogStd(['items', 5]); ok('retailLogStd takes names or numbers, and returns the raw columns for profiling', sub.Z[0].length === 2 && sub.cols[0] === 'items' && sub.cols[1] === 'tenure' && sub.raw[0][0] === R.X6[0][3] && ML.retailLogStd('all').Z[0].length === 6);

  // BIC of scikit-learn's own K = 5 fit, scored by the JS likelihood on 5,852 real rows
  const g = real.gmm5, model = { weights: g.weights, means: g.means, covs: g.covariances, cov: 'full' }, Z = s3.Z, ll = ML.gmmLogLik(model, Z), bic = ML.gmmBic(model, Z), aic = ML.gmmAic(model, Z);
  ok('K = 5 full GMM (scikit-learn fit, reg_covar 1e-2) re-scored in JS on the 5,852 customers: log-likelihood, BIC and AIC equal scikit-learn to 1e-8 relative', maxRel([ll, bic, aic], [g.loglik, g.bic, g.aic]) < 1e-8, 'BIC ' + bic.toFixed(2) + ', logL ' + ll.toFixed(2));
  ok('... and the BIC is findings.json\'s 34,270 and the mean log-likelihood is -2.8917', Math.round(bic) === fi.gmm5_bic && Math.abs(ll / R.n - fi.gmm5_loglik_per_row) < 5e-5 && ML.gmmNParams(5, 3, 'full') === 49);
  const lab = ML.gmmPredict(model, Z), sizes = ML.clusterSizes(lab, 5), P = ML.gmmPredictProba(model, Z); ok('... predictions have scikit-learn\'s cluster sizes (2160, 1173, 1186, 118, 1215 in its numbering)', same(sizes, g.sizes) && maxAbs(P.slice(0, 5), g.proba_first) < 1e-9, sizes.join(' / '));
  const mx = P.map((r) => Math.max(...r)), share = (f) => mx.filter(f).length / mx.length;
  ok('soft assignments: 30.8% of customers have a largest responsibility below 0.8, 10.7% below 0.6, 27.3% above 0.95 (findings.json)', Math.abs(share((v) => v < 0.8) - fi.soft['share_maxresp_lt_0.8']) < 5e-4 && Math.abs(share((v) => v < 0.6) - fi.soft['share_maxresp_lt_0.6']) < 5e-4 && Math.abs(share((v) => v > 0.95) - fi.soft['share_maxresp_gt_0.95']) < 5e-4, [0.8, 0.6].map((t) => share((v) => v < t).toFixed(3)).join(', ') + ', ' + share((v) => v > 0.95).toFixed(3));
  const prof = ML.clusterProfile(R.X6, lab, 5), names = ML.nameSegments(prof.map((p) => p.median)), byName = {}; prof.forEach((p, k) => { byName[names[k]] = p; });
  ok('the segment table of findings.json comes out of clusterProfile and nameSegments: five different names; customers, shares, revenue shares and medians', fi.gmm5_profile.every((f) => { const p = byName[f.segment]; return p && p.n === f.n && Math.abs(p.share - f.share) < 5e-4 && Math.abs(p.valueShare - f.revenue_share) < 5e-4 && p.median[0] === f.median_recency && p.median[1] === f.median_frequency && Math.abs(p.median[2] - f.median_monetary) < 1e-6 && Math.abs(p.mean[2] - f.mean_monetary) < 0.5; }) && new Set(names).size === 5 && same([...names].sort(), [...ML.SEGMENT_NAMES].sort()) && Object.keys(ML.SEGMENT_ACTIONS).length === 5);
  ok('nameSegments applies the rule of s8_lib.name_segments (Champions above 10,000; recency > 300 with frequency <= 1.5 lost one-timers; ...), accepts rows or objects, and numbers repeats when unique is set',
    same(ML.nameSegments([[10, 30, 20000], [400, 1, 100], [400, 3, 100], [50, 2, 100], [50, 9, 100], { recency: 400, frequency: 2, monetary: 5 }]), ['Champions', 'Lost one-timers', 'Slipping repeaters', 'Recent newcomers', 'Loyal regulars', 'Slipping repeaters']) && same(ML.nameSegments([[50, 9, 1], [60, 8, 1], [70, 7, 1]], { unique: true }), ['Loyal regulars', 'Loyal regulars 2', 'Loyal regulars 3']));

  // the collapse trap: scikit-learn's own K = 8 fit with the default reg_covar, re-scored by the JS
  const c8 = real.gmm8_collapsed, m8 = { weights: c8.weights, means: c8.means, covs: c8.covariances, cov: 'full' }, r8 = real.gmm8_regularised, mr = { weights: r8.weights, means: r8.means, covs: r8.covariances, cov: 'full' };
  const b8 = ML.gmmBic(m8, Z), br = ML.gmmBic(mr, Z);
  ok('collapse (K = 8, scikit-learn default reg_covar 1e-6): the JS re-scores the BIC as scikit-learn does, 4,383 (findings: bic_default_reg_full K=8)', maxRel([b8], [c8.bic]) < 1e-8 && Math.round(b8) === fi.bic_default_reg_full['8'], 'JS ' + b8.toFixed(1));
  ok('... that BIC is far below the regularised fit\'s (reg_covar 1e-2: 34,098), because one component sits on the spike of customers with frequency exactly 1 (variance 1e-6 in that direction)', maxRel([br], [r8.bic]) < 1e-8 && Math.round(br) === fi.bic.full['8'] && b8 < br - 20000 && Math.abs(c8.min_eig - 1e-6) < 1e-9 && r8.min_eig > 5e-3,
    'regularised ' + br.toFixed(0) + ', collapsed ' + b8.toFixed(0) + ', smallest eigenvalue ' + c8.min_eig.toExponential(2) + ' vs ' + r8.min_eig.toExponential(2));
  const eigMin = (M) => ML.eigSym(M).values[2];
  ok('... the smallest covariance eigenvalue of scikit-learn\'s collapsed fit is 1e-6 (the reg_covar floor) in the JS as well, and its smallest weight is 0.0263 (findings.json collapse_k8_default)', Math.abs(Math.min(...m8.covs.map(eigMin)) - 1e-6) < 1e-9 && Math.abs(Math.min(...m8.covs.map(eigMin)) - c8.min_eig) < 1e-12 && Math.abs(Math.min(...c8.weights) - fi.collapse_k8_default.min_weight) < 5e-5 && Math.min(...mr.covs.map(eigMin)) > 5e-3);
  // JS fits show the same trap
  const jsCol = ML.gmm(Z, 8, { regCovar: 1e-6, nInit: 3, seed: 1, maxIter: 100 }), jsReg = ML.gmm(Z, 8, { regCovar: 1e-2, nInit: 3, seed: 1, maxIter: 100 }), vc = Math.min(...jsCol.covs.map(eigMin)), vr = Math.min(...jsReg.covs.map(eigMin));
  console.log('   JS K = 8 full: reg_covar 1e-6 -> BIC ' + jsCol.bic.toFixed(0) + ', smallest eigenvalue ' + vc.toExponential(2) + ', smallest weight ' + Math.min(...jsCol.weights).toFixed(4) + '; reg_covar 1e-2 -> BIC ' + jsReg.bic.toFixed(0) + ', smallest eigenvalue ' + vr.toExponential(2));
  ok('ML.gmm reproduces the trap: K = 8, reg_covar 1e-6 collapses a component (smallest eigenvalue about 1e-6, BIC far below the regularised fit); reg_covar 1e-2 keeps every variance above 1e-2 and lands within 0.5% of findings.json\'s 34,098', vc < 2e-6 && jsCol.bic < jsReg.bic - 10000 && vr >= 0.0099 && Math.abs(jsReg.bic - fi.bic.full['8']) < 0.005 * fi.bic.full['8'], 'collapsed ' + jsCol.bic.toFixed(0) + ', regularised ' + jsReg.bic.toFixed(0));

  // PCA of the six features
  const s6 = ML.retailLogStd('all'), p6 = ML.pcaScores(s6.Z, 6), rp = real.pca6;
  ok('PCA of the six logged and standardised features: explained variance ratios equal scikit-learn to 1e-12 and findings.json pca6 to 1e-3 (0.546, 0.211, 0.155, 0.058, 0.031, 0.001)', maxAbs(p6.ratio, rp.ratio) < 1e-12 && maxAbs(p6.ratio, fi.pca6.explained) < 1e-3 && maxAbs(p6.cum, fi.pca6.cum) < 1e-3, p6.ratio.map((v) => v.toFixed(3)).join(' '));
  const sg = rp.components.map((r, i) => (r.reduce((a, v, j) => a + v * p6.loadings[i][j], 0) < 0 ? -1 : 1));
  ok('PCA of the six features: loadings equal scikit-learn up to sign (and the sign convention agrees: largest loading positive), PC1 = recency -0.33, frequency 0.49, monetary 0.54, items 0.47', maxAbs(p6.loadings.map((r, i) => r.map((v) => v * sg[i])), rp.components) < 1e-9 && sg.every((s) => s === 1) && [-0.33, 0.49, 0.54, 0.47].every((v, i) => Math.abs(p6.loadings[0][i] - v) < 0.005) && Math.abs(p6.loadings[1][5] - 0.8) < 0.005 && Math.abs(p6.loadings[2][4] - 0.82) < 0.005);
  const w3 = ML.pcaScores(s6.Z, 3, { whiten: true }); ok('PCA(3, whiten=True) scores of the first customers equal scikit-learn', maxAbs(w3.scores.slice(0, 3), rp.white3_first) < 1e-9 && maxAbs(p6.scores.slice(0, 3), rp.scores_first) < 1e-9);

  // K-means K sweep: different local minima of almost equal inertia
  let worstK = 0; const sweep = [1, 2, 3, 4, 5, 6, 7, 8].map((K) => ML.kmeans(Z, K, { nInit: 10, seed: 0 })); sweep.forEach((r, i) => { worstK = Math.max(worstK, Math.abs(r.inertia - fi.kmeans_inertia_logstd[i + 1]) / fi.kmeans_inertia_logstd[i + 1]); });
  ok('K-means K = 1..8 on the log-standardised features: inertia within 0.3% of findings.json (17,556 8,573 6,356 4,945 4,126 3,577 3,201 2,907; nearly equal local minima differ a little between libraries)', worstK < 0.003, 'worst ' + (100 * worstK).toFixed(2) + '%, ' + sweep.map((r) => Math.round(r.inertia)).join(' '));
  const sil2 = ML.silhouette(Z, sweep[1].labels), sil4 = ML.silhouette(Z, sweep[3].labels); ok('K-means silhouette on the log-standardised features: K = 2 is 0.438 and K = 4 is 0.365 (findings.json)', Math.abs(sil2 - 0.438) < 0.0015 && Math.abs(sil4 - 0.365) < 0.0015, sil2.toFixed(3) + ', ' + sil4.toFixed(3));
  const rawK = ML.kmeans(rfm, 4, { nInit: 10, seed: 0 }); ok('the trap: K-means K = 4 on the raw R, F, M gives clusters of 5,794 / 47 / 9 / 2 customers and a silhouette of 0.941 (findings.json)', same([...ML.clusterSizes(rawK.labels, 4)].sort((a, b) => b - a), [5794, 47, 9, 2]) && Math.abs(ML.silhouette(rfm, rawK.labels) - fi.kmeans4_raw.silhouette) < 0.0015, ML.clusterSizes(rawK.labels, 4).join(' / ') + ', silhouette ' + ML.silhouette(rfm, rawK.labels).toFixed(3));
}

/* ---------------- pinned solutions of the slides (scikit-learn fits stored in retail.js) ---------------- */
{
  const R = ML.retail(), pin = ML.retailPinned, real = ref.real, fi = ref.findings, Z = ML.retailLogStd().Z, rfm = R.X6.map((r) => r.slice(0, 3)), Zstd = ML.logStd(rfm, { log: false }).Z;
  const check = (X, k, key, sizes, sil) => {
    const r = ML.kmeansPredict(pin(key), X), ref0 = real.pinned[key];
    ok('pinned ' + key + ': assigning the rows to the stored scikit-learn centres gives its sizes (' + sizes.join(' / ') + '), inertia and silhouette', same(r.counts, sizes) && same(r.counts, ref0.sizes) && maxRel([r.inertia], [ref0.inertia], 1) < 1e-9 && (sil == null || Math.abs(ML.silhouette(X, r.labels) - sil) < 0.0006) && same(r.labels.slice(0, 40), ref0.labels_head), 'inertia ' + r.inertia.toFixed(3) + (sil == null ? '' : ', silhouette ' + ML.silhouette(X, r.labels).toFixed(3)));
    return r;
  };
  check(rfm, 4, 'kmeans4_raw', fi.kmeans4_raw.sizes, fi.kmeans4_raw.silhouette); check(Zstd, 4, 'kmeans4_std', fi.kmeans4_standardised.sizes, fi.kmeans4_standardised.silhouette); check(Z, 4, 'kmeans4_log', fi.kmeans4_log_standardised.sizes, fi.kmeans4_log_standardised.silhouette);
  const k5 = check(Z, 5, 'kmeans5_log', fi.kmeans5_sizes, fi.silhouette_kmeans5);
  const gm = ML.gmmModel(pin('gmm5')), lab = ML.gmmPredict(gm, Z), sil = ML.silhouette(Z, lab);
  ok('pinned gmm5: ML.gmmModel(retailPinned("gmm5")) is scikit-learn\'s fit: BIC 34,270, sizes 2160 / 1173 / 1186 / 118 / 1215, silhouette 0.266, ARI with the pinned K-means 0.434 (findings.json)',
    Math.round(ML.gmmBic(gm, Z)) === fi.gmm5_bic && same(ML.clusterSizes(lab, 5), real.gmm5.sizes) && Math.abs(sil - fi.silhouette_gmm5) < 0.0006 && Math.abs(ML.ari(k5.labels, lab) - fi.ari_kmeans5_gmm5) < 0.0006 && gm.cov === 'full' && gm.regCovar === 1e-2, 'BIC ' + ML.gmmBic(gm, Z).toFixed(2) + ', silhouette ' + sil.toFixed(3) + ', ARI ' + ML.ari(k5.labels, lab).toFixed(3));
  {
    const P = ML.gmmPredictProba(gm, Z), mx = P.map((r) => Math.max(...r)), order = mx.map((v, i) => i).sort((a, b) => mx[a] - mx[b]).slice(0, 3), prof = ML.clusterProfile(R.X6, lab, 5), nm = ML.nameSegments(prof.map((q) => q.median));
    const top = (i) => P[i].map((v, k) => [nm[k], v]).sort((a, b) => b[1] - a[1]).slice(0, 3);
    ok('the three most ambiguous customers are ids 14847, 14400 and 17553 with the three-way splits of findings.json (about 0.35 / 0.34 / 0.31)', same(order.map((i) => R.ids[i]), fi.most_ambiguous.map((c) => c.customer_id)) && order.every((i, j) => top(i).every((t, q) => t[0] === fi.most_ambiguous[j].top_segments[q][0] && Math.abs(t[1] - fi.most_ambiguous[j].top_segments[q][1]) < 0.0051)),
      order.map((i) => R.ids[i] + ': ' + top(i).map((t) => t[1].toFixed(2)).join('/')).join(', '));
  }
  ok('pinned gmm5 equals the freshly fitted scikit-learn model in the reference file (the data file and the test agree)', maxRel(pin('gmm5').weights, real.gmm5.weights) < 1e-6 && maxRel(pin('gmm5').means, real.gmm5.means, 1e-2) < 1e-6 && maxRel(pin('gmm5').covs, real.gmm5.covariances, 1e-2) < 1e-6);
  const s6 = ML.retailLogStd('all').Z, p3 = ML.pcaScores(s6, 3).scores, p3w = ML.pcaScores(s6, 3, { whiten: true }).scores;
  const k6 = ML.kmeansPredict(pin('kmeans5_six'), s6), k6p = ML.kmeansPredict(pin('kmeans5_pc3'), p3), k6w = ML.kmeansPredict(pin('kmeans5_pc3_whitened'), p3w);
  ok('pinned PCA fits: ARI of six features against 3 components is 0.946, plain against whitened 3 components 0.409, whitened sizes 800 / 922 / 673 / 1745 / 1712 (findings.json)', Math.abs(ML.ari(k6.labels, k6p.labels) - fi.pca_then_kmeans.ari_6feat_vs_3pc) < 0.0006 && Math.abs(ML.ari(k6p.labels, k6w.labels) - fi.pca_then_kmeans.ari_plain3pc_vs_whitened3pc) < 0.0006 && same(k6w.counts, fi.pca_then_kmeans.sizes_whitened), ML.ari(k6.labels, k6p.labels).toFixed(3) + ', ' + ML.ari(k6p.labels, k6w.labels).toFixed(3));
  let threw = false; try { pin('nope'); } catch (e) { threw = true; } ok('retailPinned refuses an unknown name', threw);
}

/* ---------------- speed (the pages run on laptops and phones) ---------------- */
{
  const Z = ML.retailLogStd().Z;
  const g = time(() => ML.gmm(Z, 5, { cov: 'full', regCovar: 1e-2, nInit: 3, seed: 1 })); ok('ML.gmm full covariance, K = 5, n = 5,852, d = 3, nInit 3 takes under 1.5 s', g.ms < 1500, g.ms.toFixed(0) + ' ms, ' + g.r.nIter + ' iterations, BIC ' + g.r.bic.toFixed(0));
  const k = time(() => ML.kmeans(Z, 5, { nInit: 10, seed: 0 })); ok('ML.kmeans K = 5, n = 5,852, nInit 10 takes under 0.3 s', k.ms < 300, k.ms.toFixed(0) + ' ms');
  const s = time(() => ML.silhouette(Z, k.r.labels, { sample: 1500 })); ok('silhouette on a 1,500-row sample takes under 0.3 s', s.ms < 300, s.ms.toFixed(0) + ' ms');
  const sf = time(() => ML.silhouette(Z, k.r.labels)); console.log('   (exact silhouette on all 5,852 rows: ' + sf.ms.toFixed(0) + ' ms)');
  const h = time(() => ML.hclust(ML.toyBlobs(300, 1).X, 'average')); ok('hclust on 300 points takes under 0.2 s', h.ms < 200, h.ms.toFixed(1) + ' ms');
}

console.log('\n' + passes + ' passed, ' + fails + ' failed');
process.exit(fails ? 1 : 0);
