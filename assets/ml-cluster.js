/* ml-cluster.js: clustering for Session 8. K-means with a step API, agglomerative hierarchical clustering with a dendrogram layout,
 * Gaussian mixture models fitted by EM with a step API, cluster metrics, feature preparation, small PCA helper, seeded toy data sets
 * and the real customer table (UCI Online Retail II). Checked against scikit-learn and SciPy in tests/test-cluster.js.
 *
 * DEPENDENCIES. Needs ml-core.js only (browser: load it first; Node: this file requires it). It does not need ml-svm, ml-eval or ml-decide,
 * so a clustering page can declare libs: ['cluster'] (add 'retail' for the customer data and 'clusterui' for the drawing helpers).
 * In the browser it extends window.ML; in Node, require('./ml-cluster.js') returns the same ML object (core + cluster).
 *
 * GOTCHAS (read these before writing a page)
 *  1. Cluster numbers are arbitrary: a second fit may call the same group 3 instead of 1. Compare with ML.ari. Colours follow the numbers, so they
 *     can swap between two fits; re-fit with the same seed to keep them still.
 *  2. K-means and EM find LOCAL optima. Different seeds give different answers of almost equal quality (K-means inertia on the real customers
 *     differs in the fourth digit, cluster sizes by tens of customers; GMM BIC by a few points, sometimes by hundreds). Use nInit >= 3 for K-means
 *     and GMM on real data, and say "about" in text. The class numbers (findings.json) are single scikit-learn runs: ML.retailPinned reproduces them.
 *  3. A GMM started from K-means can stay stuck when K-means cuts across long thin groups: use nInit >= 10 on the stretched toy data.
 *     init: 'random' (scikit-learn's random responsibilities) starts all components alike and is usually worse.
 *  4. regCovar: scikit-learn's default 1e-6 lets a component collapse onto identical points (the real customers have 27.6% with frequency exactly 1,
 *     so a component with variance 1e-6 in that direction scores a huge likelihood). Use 1e-2 on the real data (as the class does) and look at the
 *     smallest eigenvalue and weight of every component. regCovar = 0 on such data gives a BIC of about -57,000 (a positive log-likelihood), not an error.
 *  5. PCA signs are arbitrary. Whitening (pcaScores whiten: true) gives every kept component the same weight in K-means: do not whiten blindly.
 *  6. kmeansInit returns a state that must be passed back as is (it keeps typed arrays in hidden properties): do not clone or spread it.
 *  7. hclust is O(n^2) in memory and capped at 400 rows; silhouette is O(n^2) in time (5,852 rows take about 70 ms, use opts.sample for live sliders).
 *  8. On the real customers the full-covariance BIC has its elbow at K = 5 only inside K = 1..8 (34,270 at K = 5, 34,098 at K = 8); it drops
 *     again at K = 9 (about 33,300 in scikit-learn, 32,946 in this library with 10 starts) because extra components settle on the spike of
 *     customers with frequency exactly 1. Keep K <= 8 on the page, as the class does, or explain it.
 *  9. All timings are for laptops; a 5,852-row GMM takes about 20 to 50 ms per start, so a sweep of 32 fits with 3 starts takes about 2 s:
 *     run sweeps through ML.gmmGen and a time-sliced job, not in one blocking call.
 *
 * CONVENTIONS
 *  - X is an array of rows (arrays or Float64Arrays), n rows by d columns. One-dimensional data are n x 1 arrays: [[1],[2],[3]]
 *    (a plain list of numbers is also accepted and read as one column).
 *  - Everything returned is a plain Array (labels, centres, resp, ...), so .map, JSON.stringify and spread behave as expected.
 *  - Randomness: pass opts.rng (from ML.rng(seed)) or opts.seed (a number; default 1). The same seed always gives the same result.
 *  - Cluster numbers are arbitrary names. Two runs can find the same clusters under different numbers: compare with ML.ari, not with ===.
 *
 * ---------------------------------------------------------------- K-MEANS
 *  ML.kmeans(X, k, opts?) -> {labels, centers, inertia, iters, converged, inertias, best, runs?}
 *      opts: init 'plusplus' (default) | 'random' (k distinct data points) | an array of k centres (then nInit is 1),
 *            nInit (default 1; the run with the lowest inertia wins), maxIter (300), tol (1e-4, relative to the mean variance of X,
 *            scikit-learn's rule), rng or seed, keepRuns (true: also return runs = [{labels, centers, inertia, iters}] for every start).
 *      Stops when no label changes or the squared centre movement is <= tol * mean(var(X)); then labels, centres and inertia agree.
 *      inertias = inertia of every start; best = index of the winning start. Ties go to the lower cluster number.
 *      EMPTY CLUSTER: if no point is assigned to a cluster, its centre stays where it was (scikit-learn instead moves it to the
 *      point farthest from its centre); the cluster then has size 0 in labels. This is rare with K-means++ starts.
 *      K-means++ is the classic version (one D^2-weighted draw per new centre; scikit-learn draws 2 + ln k candidates and keeps the best).
 *  ML.kmeansPlusPlus(X, k, rng|seed) -> k seed centres (rows)
 *  ML.kmeansPredict(centers, X) -> {labels, inertia, counts}: nearest-centre labels for fixed centres, no update (KMeans.predict).
 *  STEP API (assignment and update are separate calls so a page can show both halves of the loop):
 *  ML.kmeansInit(X, k, init?, rng?) -> state  init as in kmeans (default 'plusplus'); rng is an ML.rng function or a seed number.
 *      state = {X, k, n, d, centers, labels (all -1 before the first assign), inertia (NaN before the first assign), iter, changed,
 *               shift, counts, empty (cluster numbers with no points), converged, phase 'init'|'assign'|'update', history}
 *  ML.kmeansAssign(state) -> state   every point joins its nearest centre. Sets labels, counts, changed (labels that moved; n at
 *      the first call), inertia (squared distances to the current centres) and converged = (changed === 0 after the first call).
 *  ML.kmeansUpdate(state) -> state   every centre moves to the mean of its points (empty cluster: stays). Sets centers, shift (sum of
 *      squared centre movements), iter (+1) and inertia (recomputed, so it is never higher than after the assign). Runs assign first
 *      if no assign was done yet.
 *  ML.kmeansStep(state) -> state     assign then update; does nothing once converged.
 *  state.history = [{phase, iter, centers, labels|null, inertia, changed?, shift?}], one entry per call, copies (safe to keep).
 *  Inertia (as printed by scikit-learn) never increases along the history: assign lowers it, update lowers it again.
 *
 * ---------------------------------------------------------------- HIERARCHICAL (agglomerative, Euclidean)
 *  ML.hclust(X, linkage) -> tree   linkage 'single' | 'complete' | 'average' | 'ward'. n at most 400 (ML.HCLUST_MAX; it holds an n x n
 *      distance matrix and throws a clear error above that: subsample first). Nearest-neighbour-chain algorithm, O(n^2).
 *      tree = {n, linkage, merges, maxHeight, order}. merges is SciPy's linkage matrix as objects, in increasing height:
 *      merges[i] = {a, b, height, size}: clusters a < b are joined into the new cluster number n + i; numbers below n are the original
 *      rows; size = number of rows in the new cluster. Same ids, order and heights as scipy.cluster.hierarchy.linkage when no two
 *      heights tie (with ties the merge order may differ from SciPy, the set of heights does not).
 *      HEIGHTS: single = smallest distance between the two clusters, complete = largest, average = mean of all pairwise distances
 *      (UPGMA). Ward heights are SciPy's: sqrt(2 * n_a * n_b / (n_a + n_b)) * |centroid_a - centroid_b|, which for two single points
 *      is their distance. Ward merges also carry sse = height^2 / 2, the increase in the within-cluster sum of squares (K-means
 *      inertia) caused by the merge. Heights never decrease along the list for these four linkages.
 *  ML.hcutK(tree, k) -> labels   cut into k clusters (apply the first n - k merges), 1 <= k <= n.
 *  ML.hcutHeight(tree, h) -> labels   apply every merge with height <= h (SciPy fcluster 'distance').
 *      Labels are 0..k-1 numbered by the left-to-right order of the leaves in the dendrogram (ML.hLeafOrder).
 *  ML.hcutRange(tree, k) -> {lo, hi}   any cut height in [lo, hi) gives k clusters (hi is Infinity for k = 1).
 *  ML.hLeafOrder(tree) -> array of the n row numbers, left to right (children drawn in the order a, b).
 *  ML.dendrogramLayout(tree) -> {n, order, leafX (x of every row), nodes, maxHeight}; nodes[i] is merge i:
 *      {id: n + i, a, b, x, y (= height), xa, xb, ya, yb (position of both children: leaf y = 0), size, height}.
 *      Draw each node as three segments: (xa, ya)-(xa, y), (xa, y)-(xb, y), (xb, y)-(xb, yb). Leaves sit at x = 0 .. n-1.
 *
 * ---------------------------------------------------------------- GAUSSIAN MIXTURES (EM)
 *  Model object (what gmm, gmmInit, gmmMStep, gmmModel return; every function below also accepts a bare {weights, means, covs}):
 *      {K, d, cov, regCovar, weights [K], means [K][d], covs [K][d][d] (ALWAYS full matrices, even for spherical, diag, tied),
 *       covRaw (scikit-learn's native shape: spherical [K], diag [K][d], tied [d][d], full [K][d][d]), nk [K] (effective counts), nParams}
 *  ML.gmm(X, K, opts?) -> model + {loglik (total), meanLoglik, bic, aic, nIter, converged, resp [n][K], labels (argmax resp),
 *      history (total log-likelihood at the start of each EM iteration), inits [{loglik, nIter, converged}] one per restart}
 *      opts: cov 'spherical' | 'diag' | 'tied' | 'full' (default 'full'), regCovar (1e-6, scikit-learn's reg_covar, added to the diagonal
 *      of every covariance in every M-step), nInit (1), maxIter (100), tol (1e-3, on the change of the MEAN log-likelihood between
 *      iterations, as scikit-learn), init 'kmeans' (default; one K-means run, one-hot responsibilities) | 'random' (random
 *      responsibilities) | {means [K][d], covs?, weights?} (start there; covs: K entries, each a d x d matrix, a variance number or a
 *      length-d array of variances, or one entry shared by all; default = covariance of the whole data; weights default 1/K), rng or seed.
 *      Same loop as scikit-learn: E-step, M-step, stop when |change in mean log-likelihood| < tol. The restart with the highest final
 *      log-likelihood wins. d = 1 works. A restart whose covariance turns singular is dropped; if all fail, it throws.
 *      NOTE: with regCovar > 0 the variance is nudged away from the exact maximiser, so the likelihood can fall by a hair near
 *      convergence (on the real customers with regCovar 1e-2: by up to about 0.05 out of -17,000; on the toy sets with 1e-6: not at all).
 *      With regCovar = 0 it never falls (up to rounding): use 0 on the six-customer example, where the by-hand numbers have no regularisation.
 *  ML.gmmGen(X, K, opts?)  the same fit as a generator: yields the fraction done (0..1) once per EM iteration, returns the model.
 *      Use it to keep a page responsive:  const g = ML.gmmGen(...); let r; while (!(r = g.next()).done) {...} model = r.value;
 *  ML.gmmInit(X, K, opts?) -> model   the starting model only (opts as gmm: cov, regCovar, init, rng).
 *  ML.gmmModel({weights, means, covs, cov?, regCovar?}) -> model   check and complete a hand-made model (covs as in init above).
 *  STEP API: ML.gmmEStep(model, X) -> {resp [n][K], logLik (total), meanLogLik, wdens [n][K]}  wdens[i][k] = weights[k] * N(x_i | k).
 *            ML.gmmMStep(X, resp, cov, regCovar) -> model   one M-step from responsibilities (cov defaults to 'full', regCovar to 1e-6).
 *      One EM iteration = e = ML.gmmEStep(m, X); m = ML.gmmMStep(X, e.resp, m.cov, m.regCovar). e.logLik is the log-likelihood of m
 *      (the model BEFORE the M-step), as in the by-hand table.
 *  ML.gmmScoreSamples(model, X) -> log mixture density at every row of X (score_samples); exp of it gives the density for contour plots.
 *  ML.gmmPredictProba(model, X) -> resp [n][K];  ML.gmmPredict(model, X) -> labels;  ML.gmmLogLik(model, X) -> total log-likelihood;
 *  ML.gmmDensity(model, x) -> mixture density at one point x;  ML.gaussLogPdf(x, mean, cov) -> log N(x | mean, cov)
 *      (cov: a d x d matrix, or a number = variance of every coordinate, or a length-d array of variances; scalars allowed for d = 1);
 *  ML.gmmNParams(K, d, cov) -> free parameters including the K - 1 mixing weights (scikit-learn's count);
 *  ML.gmmBic(model, X), ML.gmmAic(model, X) -> BIC = p ln(n) - 2 logL, AIC = 2p - 2 logL, p = gmmNParams, logL fresh from X;
 *  ML.bic(logL, p, n), ML.aic(logL, p), ML.logSumExp(array), ML.cholesky(A) -> lower-triangular L (rows) or null if A is not
 *  positive definite.
 *  ML.ellipseParams(cov2, nStd) -> {rx, ry, angle, l1, l2}: the nStd-sigma ellipse of a 2 x 2 covariance (semi-axes, angle of the
 *      major axis in radians, eigenvalues). ML.ellipsePoints(mean, cov2, nStd, nPts = 64) -> closed list of [x, y] on that ellipse.
 *
 * ---------------------------------------------------------------- METRICS AND PROFILES
 *  ML.silhouette(X, labels, opts?) -> mean silhouette (exact, Euclidean, same as sklearn.metrics.silhouette_score; a one-point cluster
 *      scores 0). opts.sample = m uses m rows chosen with opts.seed (default 1), like sample_size in scikit-learn.
 *      NOISE (label -1, from DBSCAN or HDBSCAN): by default it is just another label, so the noise points form ONE extra cluster (what scikit-learn does
 *      and what Session 9 calls "all points"). opts.ignoreNoise = true leaves every row with a negative label out first ("non-noise"; the sample, if any, is drawn from the rest).
 *  ML.silhouetteSamples(X, labels, opts?) -> {s [one per used row], idx [row numbers used], mean}
 *  ML.ari(a, b) -> adjusted Rand index of two labelings (1 = same partition, about 0 = chance; label numbers do not matter)
 *  ML.inertia(X, labels, centers?) -> sum of squared distances to the cluster centres (the means of each cluster if centers is omitted)
 *  ML.clusterSizes(labels, K?) -> counts per cluster number
 *  ML.clusterProfile(rows, labels, K, opts?) -> [{k, n, share, median [p], mean [p], sum [p], valueShare}] for raw rows n x p;
 *      valueShare = share of column opts.valueCol (default 2, monetary) that the cluster holds. Empty cluster: n = 0 and NaN medians.
 *  ML.median(array), ML.skewness(array) (adjusted Fisher-Pearson G1, the number pandas .skew() prints), ML.corrMatrix(rows)
 *
 * ---------------------------------------------------------------- PREPARING FEATURES
 *  ML.standardise(rows) -> {Z, mean, sd, apply(row)}   subtract the mean, divide by the population sd (a constant column keeps sd 1).
 *  ML.logStd(rows, opts?) -> {Z, mean, sd, apply(row)}  log1p of every value, then standardise; opts.log === false skips the log
 *      (standardise only). Values must be >= 0 when log is on. mean and sd are those of the logged values, so apply(newRow) scores a new row.
 *  ML.pcaScores(X, k, opts?) -> {scores [n][k], ratio (all components), cum, values (eigenvalues), loadings [k][d] (rows are
 *      components), mean, k, whiten, apply(row)}   opts: scale (standardise columns first), whiten (divide every score by sqrt of its
 *      eigenvalue so all components have variance 1, like PCA(whiten=True)). SIGNS ARE ARBITRARY: this code makes the largest loading
 *      of each component positive (scikit-learn does the same, but another library or version may flip it): never test a sign.
 *
 * ---------------------------------------------------------------- DATA
 *  Toy 2-D sets, points roughly in [-4, 4] (a few tail points reach 4.7: limits of +-5 are safe, or use CLU.limits); seed is a number or an ML.rng function; rows are shuffled; each returns {X, y}:
 *  ML.toyBlobs(n = 300, seed, {k = 3, sd = 0.65})   round, equal, well separated groups
 *  ML.toyUnequal(n = 300, seed)                     groups of very different size and spread (K-means cuts the wide one)
 *  ML.toyStretched(n = 300, seed)                   three long, thin, tilted parallel groups (K-means cuts across them)
 *  ML.toyMoons(n = 300, seed, {noise = 0.07})       two interleaved half circles (y = which moon)
 *  ML.toyOutliers(n = 300, seed, {nOut = 6})        three blobs plus nOut far points (their y is -1)
 *  ML.toyCorrelated(n = 300, seed, {k = 3, shared = false})  tilted elongated groups; shared = true gives all of them one covariance
 *  ML.toySix() -> {X: [[1],[2],[3],[6],[9],[11]], x, init: {means: [[2],[8]], sd: [2, 2], weights: [0.5, 0.5]}}  the by-hand EM example
 *  Real data (needs assets/data/retail.js, library 'retail'):
 *  ML.retail() -> {n, cols, X6 (raw n x 6 rows: recency, frequency, monetary, items, aov, tenure), ids, snapshot}. Cached: do not modify.
 *  ML.retailLogStd(cols?) -> {Z, mean, sd, cols, raw, apply}  logStd of any subset of columns (names or numbers; default
 *      ['recency','frequency','monetary']; also 'rfm' or 'all'); raw = the unlogged rows of those columns for profiling.
 *  ML.retailPinned(name) -> the scikit-learn solution quoted in class (a copy): 'kmeans4_raw', 'kmeans4_std', 'kmeans4_log', 'kmeans5_log',
 *      'kmeans5_six', 'kmeans5_pc3', 'kmeans5_pc3_whitened' are centres (labels = ML.kmeansPredict(centres, rows).labels, the slide numbers
 *      exactly: sizes, silhouette, ARI); 'gmm5' is {cov: 'full', regCovar: 0.01, weights, means, covs}: ML.gmmModel(...) is scikit-learn's
 *      5-component model (BIC 34,270, sizes 2160 / 1173 / 1186 / 118 / 1215). Fresh fits from other starts land on other, equally good local
 *      optima (see GOTCHAS), so use these when a page must show the class numbers.
 *  ML.RETAIL_COLS, ML.SEGMENT_NAMES (the five names), ML.SEGMENT_ACTIONS (name -> suggested action),
 *  ML.nameSegments(medianRows, {unique}) -> names; each row is [recency, frequency, monetary, ...] or {recency, frequency, monetary} of
 *      per-cluster MEDIANS; rule as name_segments in s8_lib.py. unique: true numbers repeated names ("Loyal regulars 2").
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) { const core = require('./ml-core.js'); module.exports = Object.assign(core, factory(core)); }
  else root.ML = Object.assign(root.ML || {}, factory(root.ML));
})(typeof self !== 'undefined' ? self : this, function (ML) {
  'use strict';
  if (!ML || !ML.rng) throw new Error('ml-cluster.js needs ml-core.js to be loaded first');
  const out = {};
  const EPS = 2.220446049250313e-16, LOG2PI = Math.log(2 * Math.PI);

  /* ================= small helpers ================= */
  /** rows -> {A (flat Float64Array n*d), n, d} */
  function flatten(X) {
    const n = X.length; if (!n) throw new Error('empty data');
    const col = typeof X[0] === 'number', d = col ? 1 : X[0].length, A = new Float64Array(n * d);
    for (let i = 0; i < n; i++) {
      if (col) { A[i] = X[i]; continue; }
      const r = X[i]; if (r.length !== d) throw new Error('rows must all have the same length');
      for (let j = 0; j < d; j++) A[i * d + j] = r[j];
    }
    return { A, n, d };
  }
  const rowsOf = (A, n, d) => { const R = new Array(n); for (let i = 0; i < n; i++) { const r = new Array(d); for (let j = 0; j < d; j++) r[j] = A[i * d + j]; R[i] = r; } return R; };
  const rngOf = (o) => (o && typeof o.rng === 'function' ? o.rng : ML.rng(o && o.seed != null ? o.seed : 1));
  const rngArg = (r) => (typeof r === 'function' ? r : ML.rng(r == null ? 1 : r));
  const plain = (a) => Array.from(a);
  const sum = (a) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; };
  /** mean of the per-column population variances (scikit-learn's scale for the K-means tolerance) */
  function meanVar(F) {
    const { A, n, d } = F; let tot = 0;
    for (let j = 0; j < d; j++) { let m = 0; for (let i = 0; i < n; i++) m += A[i * d + j]; m /= n; let v = 0; for (let i = 0; i < n; i++) { const t = A[i * d + j] - m; v += t * t; } tot += v / n; }
    return tot / d;
  }
  out.logSumExp = function (a) {
    let m = -Infinity; for (let i = 0; i < a.length; i++) if (a[i] > m) m = a[i];
    if (m === -Infinity) return -Infinity; let s = 0; for (let i = 0; i < a.length; i++) s += Math.exp(a[i] - m); return m + Math.log(s);
  };

  /* ================= K-means ================= */
  /** assign every point to its nearest centre (ties: lowest number). labels is updated in place. Returns {inertia, changed}. */
  function assignFlat(A, n, d, C, k, labels) {
    let inertia = 0, changed = 0;
    for (let i = 0; i < n; i++) {
      const o = i * d; let best = 0, bd = Infinity;
      for (let c = 0; c < k; c++) { const q = c * d; let s = 0; for (let j = 0; j < d; j++) { const t = A[o + j] - C[q + j]; s += t * t; } if (s < bd) { bd = s; best = c; } }
      if (labels[i] !== best) { changed++; labels[i] = best; }
      inertia += bd;
    }
    return { inertia, changed };
  }
  /** move every centre to the mean of its points; an empty cluster keeps its old centre. Fills Cn, counts; returns the squared shift. */
  function updateFlat(A, n, d, labels, C, k, Cn, counts) {
    Cn.fill(0); counts.fill(0);
    for (let i = 0; i < n; i++) { const c = labels[i]; counts[c]++; const o = i * d, q = c * d; for (let j = 0; j < d; j++) Cn[q + j] += A[o + j]; }
    let shift = 0;
    for (let c = 0; c < k; c++) {
      const q = c * d;
      if (counts[c] === 0) for (let j = 0; j < d; j++) Cn[q + j] = C[q + j]; else for (let j = 0; j < d; j++) Cn[q + j] /= counts[c];
      for (let j = 0; j < d; j++) { const t = Cn[q + j] - C[q + j]; shift += t * t; }
    }
    return shift;
  }
  function inertiaFlat(A, n, d, C, labels) {
    let s = 0; for (let i = 0; i < n; i++) { const q = labels[i] * d, o = i * d; for (let j = 0; j < d; j++) { const t = A[o + j] - C[q + j]; s += t * t; } } return s;
  }
  function seedPlusPlus(F, k, rng) {
    const { A, n, d } = F, C = new Float64Array(k * d), D2 = new Float64Array(n).fill(Infinity);
    let pick = Math.min(n - 1, Math.floor(rng() * n));
    for (let c = 0; c < k; c++) {
      for (let j = 0; j < d; j++) C[c * d + j] = A[pick * d + j];
      if (c === k - 1) break;
      let tot = 0;
      for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < d; j++) { const t = A[i * d + j] - C[c * d + j]; s += t * t; } if (s < D2[i]) D2[i] = s; tot += D2[i]; }
      if (!(tot > 0)) { pick = Math.min(n - 1, Math.floor(rng() * n)); continue; } // every point already sits on a centre
      let r = rng() * tot, i = 0; for (; i < n - 1; i++) { r -= D2[i]; if (r < 0) break; }
      while (i > 0 && D2[i] === 0) i--; // never pick a point that is already a centre because of rounding at the end of the scan
      pick = i;
    }
    return C;
  }
  function seedRandom(F, k, rng) {
    const { A, n, d } = F, idx = Array.from({ length: n }, (_, i) => i), C = new Float64Array(k * d);
    for (let c = 0; c < k; c++) { const j = c + Math.min(n - c - 1, Math.floor(rng() * (n - c))); const t = idx[c]; idx[c] = idx[j]; idx[j] = t; for (let q = 0; q < d; q++) C[c * d + q] = A[idx[c] * d + q]; }
    return C;
  }
  function seedFrom(F, k, init, rng) {
    if (Array.isArray(init) || (init && init.length && typeof init[0] !== 'string')) {
      if (init.length !== k) throw new Error('init: need ' + k + ' centres, got ' + init.length);
      const C = new Float64Array(k * F.d); for (let c = 0; c < k; c++) { if (init[c].length !== F.d) throw new Error('init: centre ' + c + ' has the wrong length'); for (let j = 0; j < F.d; j++) C[c * F.d + j] = init[c][j]; } return C;
    }
    if (init === 'random') return seedRandom(F, k, rng);
    if (init == null || init === 'plusplus' || init === 'k-means++' || init === 'kmeans++') return seedPlusPlus(F, k, rng);
    throw new Error('init must be "plusplus", "random" or an array of centres');
  }
  const isCenters = (init) => Array.isArray(init) && init.length > 0 && typeof init[0] !== 'string';
  function checkK(k, n) { if (!(k >= 1 && k <= n && Math.floor(k) === k)) throw new Error('k must be a whole number between 1 and n (' + n + ')'); }

  /** one Lloyd run on flat data, with scikit-learn's stopping rule. Returns {C, labels, inertia, iters, converged, trace}. */
  function lloyd(F, k, C0, maxIter, tolAbs, trace) {
    const { A, n, d } = F; let C = Float64Array.from(C0), Cn = new Float64Array(k * d); const labels = new Int32Array(n).fill(-1), counts = new Int32Array(k), tr = trace ? [] : null;
    let iters = 0, strict = false, converged = false;
    for (let it = 0; it < maxIter; it++) {
      const a = assignFlat(A, n, d, C, k, labels); iters = it + 1; if (tr) tr.push(a.inertia);
      const shift = updateFlat(A, n, d, labels, C, k, Cn, counts);
      const t = C; C = Cn; Cn = t;
      if (a.changed === 0) { strict = true; converged = true; break; }
      if (shift <= tolAbs) { converged = true; break; }
    }
    if (!strict) assignFlat(A, n, d, C, k, labels); // make labels consistent with the final centres
    return { C, labels, inertia: inertiaFlat(A, n, d, C, labels), iters, converged, trace: tr };
  }
  function kmeansFlat(F, k, o) {
    checkK(k, F.n);
    const init = o.init == null ? 'plusplus' : o.init, explicit = isCenters(init), nInit = explicit ? 1 : Math.max(1, Math.floor(o.nInit || 1));
    const maxIter = o.maxIter || 300, tolAbs = (o.tol == null ? 1e-4 : o.tol) * meanVar(F), rng = rngOf(o);
    let best = null, bestIdx = 0; const inertias = [], runs = [];
    for (let r = 0; r < nInit; r++) {
      const run = lloyd(F, k, seedFrom(F, k, init, rng), maxIter, tolAbs, o.trace); inertias.push(run.inertia);
      if (o.keepRuns) runs.push({ labels: plain(run.labels), centers: rowsOf(run.C, k, F.d), inertia: run.inertia, iters: run.iters });
      if (!best || run.inertia < best.inertia * (1 - 1e-6)) { best = run; bestIdx = r; }
    }
    return { best, bestIdx, inertias, runs };
  }
  out.kmeans = function (X, k, o) {
    o = o || {}; const F = flatten(X), r = kmeansFlat(F, k, o), b = r.best;
    const res = { labels: plain(b.labels), centers: rowsOf(b.C, k, F.d), inertia: b.inertia, iters: b.iters, converged: b.converged, inertias: r.inertias, best: r.bestIdx };
    if (o.trace) res.trace = b.trace; if (o.keepRuns) res.runs = r.runs; return res;
  };
  out.kmeansPlusPlus = function (X, k, rng) { const F = flatten(X); checkK(k, F.n); return rowsOf(seedPlusPlus(F, k, rngArg(rng)), k, F.d); };

  /** nearest-centre labels of X for fixed centres (no update): scikit-learn's KMeans.predict. Returns {labels, inertia, counts}. */
  out.kmeansPredict = function (centers, X) {
    const F = flatten(X), k = centers.length, C = new Float64Array(k * F.d); centers.forEach((c, i) => { if (c.length !== F.d) throw new Error('centres and rows differ in length'); C.set(c, i * F.d); });
    const lab = new Int32Array(F.n).fill(-1), r = assignFlat(F.A, F.n, F.d, C, k, lab), counts = new Array(k).fill(0); for (let i = 0; i < F.n; i++) counts[lab[i]]++;
    return { labels: plain(lab), inertia: r.inertia, counts };
  };

  /* ----- step API ----- */
  const snap = (s, phase, extra) => { const e = Object.assign({ phase, iter: s.iter, centers: s.centers.map((c) => c.slice()), labels: s.phase === 'init' && phase === 'init' ? null : s.labels.slice(), inertia: s.inertia }, extra || {}); s.history.push(e); };
  out.kmeansInit = function (X, k, init, rng) {
    const F = flatten(X); checkK(k, F.n); const C = seedFrom(F, k, init, rngArg(rng));
    const s = { X, k, n: F.n, d: F.d, centers: rowsOf(C, k, F.d), labels: new Array(F.n).fill(-1), inertia: NaN, iter: 0, changed: F.n, shift: NaN, counts: new Array(k).fill(0), empty: [], converged: false, phase: 'init', history: [] };
    Object.defineProperties(s, { _F: { value: F }, _lab: { value: new Int32Array(F.n).fill(-1) } }); // hidden: flat data and typed labels
    snap(s, 'init'); return s;
  };
  const flatCenters = (s) => { const C = new Float64Array(s.k * s.d); for (let c = 0; c < s.k; c++) for (let j = 0; j < s.d; j++) C[c * s.d + j] = s.centers[c][j]; return C; };
  out.kmeansAssign = function (s) {
    const F = s._F, C = flatCenters(s), r = assignFlat(F.A, F.n, F.d, C, s.k, s._lab);
    s.labels = plain(s._lab); s.inertia = r.inertia; s.changed = r.changed; s.phase = 'assign';
    const cnt = new Array(s.k).fill(0); for (let i = 0; i < F.n; i++) cnt[s._lab[i]]++; s.counts = cnt; s.empty = cnt.map((c, i) => (c === 0 ? i : -1)).filter((i) => i >= 0);
    s.converged = r.changed === 0; snap(s, 'assign', { changed: r.changed }); return s;
  };
  out.kmeansUpdate = function (s) {
    if (s.phase === 'init') out.kmeansAssign(s);
    const F = s._F, C = flatCenters(s), Cn = new Float64Array(s.k * s.d), counts = new Int32Array(s.k), shift = updateFlat(F.A, F.n, F.d, s._lab, C, s.k, Cn, counts);
    s.centers = rowsOf(Cn, s.k, s.d); s.shift = shift; s.iter++; s.phase = 'update'; s.inertia = inertiaFlat(F.A, F.n, F.d, Cn, s._lab);
    s.counts = plain(counts); s.empty = s.counts.map((c, i) => (c === 0 ? i : -1)).filter((i) => i >= 0);
    snap(s, 'update', { shift }); return s;
  };
  out.kmeansStep = function (s) { if (s.converged) return s; out.kmeansAssign(s); if (!s.converged) out.kmeansUpdate(s); return s; };

  /* ================= hierarchical clustering ================= */
  out.HCLUST_MAX = 400;
  const LINKS = ['single', 'complete', 'average', 'ward'];
  out.hclust = function (X, linkage) {
    const F = flatten(X), n = F.n, d = F.d, A = F.A;
    if (LINKS.indexOf(linkage) < 0) throw new Error('linkage must be one of ' + LINKS.join(', '));
    if (n < 2) throw new Error('hclust needs at least 2 rows');
    if (n > out.HCLUST_MAX) throw new Error('hclust keeps an n x n distance matrix and is capped at ' + out.HCLUST_MAX + ' rows (got ' + n + '): take a random subsample first');
    const ward = linkage === 'ward', D = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { let s = 0; for (let q = 0; q < d; q++) { const t = A[i * d + q] - A[j * d + q]; s += t * t; } const v = ward ? s : Math.sqrt(s); D[i * n + j] = v; D[j * n + i] = v; }
    const size = new Int32Array(n).fill(1), chain = [], raw = []; // raw: merges between slot numbers, in the order the chain finds them
    for (let step = 0; step < n - 1; step++) {
      if (chain.length === 0) { for (let i = 0; i < n; i++) if (size[i] > 0) { chain.push(i); break; } }
      let x, y, cur;
      for (;;) {
        x = chain[chain.length - 1];
        if (chain.length > 1) { y = chain[chain.length - 2]; cur = D[x * n + y]; } else { y = -1; cur = Infinity; }
        for (let i = 0; i < n; i++) { if (size[i] === 0 || i === x) continue; const v = D[x * n + i]; if (v < cur) { cur = v; y = i; } }
        if (chain.length > 1 && y === chain[chain.length - 2]) break;
        chain.push(y);
      }
      x = chain[chain.length - 2]; y = chain[chain.length - 1]; chain.length -= 2;
      if (x > y) { const t = x; x = y; y = t; }
      const nx = size[x], ny = size[y]; raw.push({ x, y, d: cur, size: nx + ny });
      size[x] = 0; size[y] = nx + ny; // the merged cluster lives in slot y
      for (let i = 0; i < n; i++) {
        const ni = size[i]; if (ni === 0 || i === y) continue;
        const dx = D[i * n + x], dy = D[i * n + y]; let v;
        if (linkage === 'single') v = dx < dy ? dx : dy;
        else if (linkage === 'complete') v = dx > dy ? dx : dy;
        else if (linkage === 'average') v = (nx * dx + ny * dy) / (nx + ny);
        else v = ((ni + nx) * dx + (ni + ny) * dy - ni * cur) / (ni + nx + ny);
        D[i * n + y] = v; D[y * n + i] = v;
      }
    }
    // sort by height (stable) and give every merge its cluster number with a union-find, as SciPy's label()
    const ord = raw.map((m, i) => i).sort((p, q) => raw[p].d - raw[q].d || p - q), parent = new Int32Array(n), cid = new Int32Array(n), merges = [];
    for (let i = 0; i < n; i++) { parent[i] = i; cid[i] = i; }
    const find = (v) => { while (parent[v] !== v) { parent[v] = parent[parent[v]]; v = parent[v]; } return v; };
    ord.forEach((ri, i) => {
      const m = raw[ri], rx = find(m.x), ry = find(m.y); let a = cid[rx], b = cid[ry]; if (a > b) { const t = a; a = b; b = t; }
      const height = ward ? Math.sqrt(m.d) : m.d, e = { a, b, height, size: m.size }; if (ward) e.sse = m.d / 2; merges.push(e);
      parent[ry] = rx; cid[rx] = n + i;
    });
    const tree = { n, linkage, merges, maxHeight: merges[merges.length - 1].height };
    tree.order = out.hLeafOrder(tree); return tree;
  };
  out.hLeafOrder = function (tree) {
    const n = tree.n, order = [], stack = [2 * n - 2];
    while (stack.length) { const id = stack.pop(); if (id < n) order.push(id); else { const m = tree.merges[id - n]; stack.push(m.b, m.a); } }
    return order;
  };
  function cutMerges(tree, m) {
    const n = tree.n, parent = new Int32Array(2 * n - 1); for (let i = 0; i < parent.length; i++) parent[i] = i;
    const find = (v) => { while (parent[v] !== v) { parent[v] = parent[parent[v]]; v = parent[v]; } return v; };
    for (let i = 0; i < m; i++) { const mg = tree.merges[i]; parent[find(mg.a)] = n + i; parent[find(mg.b)] = n + i; }
    const lab = new Array(n), seen = new Map();
    (tree.order || out.hLeafOrder(tree)).forEach((leaf) => { const r = find(leaf); if (!seen.has(r)) seen.set(r, seen.size); lab[leaf] = seen.get(r); });
    return lab;
  }
  out.hcutK = function (tree, k) { if (!(k >= 1 && k <= tree.n)) throw new Error('k must be between 1 and ' + tree.n); return cutMerges(tree, tree.n - Math.floor(k)); };
  out.hcutHeight = function (tree, h) { let m = 0; while (m < tree.merges.length && tree.merges[m].height <= h) m++; return cutMerges(tree, m); };
  out.hcutRange = function (tree, k) {
    const n = tree.n, M = tree.merges; if (!(k >= 1 && k <= n)) throw new Error('k must be between 1 and ' + n);
    return { lo: k === n ? 0 : M[n - k - 1].height, hi: k === 1 ? Infinity : M[n - k].height };
  };
  out.dendrogramLayout = function (tree) {
    const n = tree.n, order = tree.order || out.hLeafOrder(tree), leafX = new Array(n), nodeX = new Array(2 * n - 1), nodeY = new Array(2 * n - 1).fill(0), nodes = [];
    order.forEach((leaf, i) => { leafX[leaf] = i; nodeX[leaf] = i; });
    tree.merges.forEach((m, i) => {
      const id = n + i, x = (nodeX[m.a] + nodeX[m.b]) / 2; nodeX[id] = x; nodeY[id] = m.height;
      nodes.push({ id, a: m.a, b: m.b, x, y: m.height, height: m.height, size: m.size, xa: nodeX[m.a], xb: nodeX[m.b], ya: nodeY[m.a], yb: nodeY[m.b] });
    });
    return { n, order, leafX, nodes, maxHeight: tree.maxHeight };
  };

  /* ================= linear algebra for mixtures ================= */
  /** Cholesky factor L (lower triangular, rows) of a symmetric positive definite matrix, or null. */
  out.cholesky = function (A) {
    const d = A.length, S = new Float64Array(d * d), L = new Float64Array(d * d);
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) S[i * d + j] = A[i][j];
    if (!cholFlat(S, d, L)) return null; return rowsOf(L, d, d);
  };
  function cholFlat(S, d, L) {
    L.fill(0);
    for (let i = 0; i < d; i++) for (let j = 0; j <= i; j++) {
      let s = S[i * d + j]; for (let k = 0; k < j; k++) s -= L[i * d + k] * L[j * d + k];
      if (i === j) { if (!(s > 0)) return false; L[i * d + i] = Math.sqrt(s); } else L[i * d + j] = s / L[j * d + j];
    }
    return true;
  }
  /** covariance spec -> flat d*d matrix. number: variance of every coordinate; length-d array: variances; d x d nested array: the matrix. */
  function covToFlat(c, d) {
    const S = new Float64Array(d * d);
    if (typeof c === 'number') { for (let i = 0; i < d; i++) S[i * d + i] = c; }
    else if (typeof c[0] === 'number') { if (c.length !== d) throw new Error('a variance list needs ' + d + ' entries'); for (let i = 0; i < d; i++) S[i * d + i] = c[i]; }
    else { if (c.length !== d) throw new Error('a covariance matrix needs ' + d + ' rows'); for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) S[i * d + j] = c[i][j]; }
    return S;
  }
  out.gaussLogPdf = function (x, mean, cov) {
    const xs = typeof x === 'number' ? [x] : x, ms = typeof mean === 'number' ? [mean] : mean, d = xs.length, S = covToFlat(cov, d), L = new Float64Array(d * d);
    if (!cholFlat(S, d, L)) throw new Error('gaussLogPdf: the covariance is not positive definite');
    let q = 0, ld = 0; const y = new Float64Array(d);
    for (let a = 0; a < d; a++) { let s = xs[a] - ms[a]; for (let b = 0; b < a; b++) s -= L[a * d + b] * y[b]; s /= L[a * d + a]; y[a] = s; q += s * s; ld += Math.log(L[a * d + a]); }
    return -0.5 * (d * LOG2PI + q) - ld;
  };
  /** 2 x 2 covariance -> ellipse of nStd standard deviations */
  out.ellipseParams = function (cov, nStd) {
    const a = cov[0][0], b = cov[0][1], c = cov[1][1], mid = (a + c) / 2, r = Math.sqrt(Math.max(0, (a - c) * (a - c) / 4 + b * b)), l1 = mid + r, l2 = Math.max(0, mid - r), k = nStd == null ? 1 : nStd;
    return { rx: k * Math.sqrt(l1), ry: k * Math.sqrt(l2), angle: 0.5 * Math.atan2(2 * b, a - c), l1, l2 };
  };
  out.ellipsePoints = function (mean, cov, nStd, nPts) {
    const e = out.ellipseParams(cov, nStd), m = nPts || 64, ca = Math.cos(e.angle), sa = Math.sin(e.angle), P = [];
    for (let i = 0; i <= m; i++) { const t = 2 * Math.PI * i / m, u = e.rx * Math.cos(t), v = e.ry * Math.sin(t); P.push([mean[0] + u * ca - v * sa, mean[1] + u * sa + v * ca]); }
    return P;
  };

  /* ================= Gaussian mixtures ================= */
  const COVS = ['spherical', 'diag', 'tied', 'full'];
  out.gmmNParams = function (K, d, cov) {
    cov = cov || 'full'; if (COVS.indexOf(cov) < 0) throw new Error('cov must be one of ' + COVS.join(', '));
    const c = cov === 'full' ? K * d * (d + 1) / 2 : cov === 'diag' ? K * d : cov === 'tied' ? d * (d + 1) / 2 : K;
    return c + K * d + K - 1;
  };
  out.bic = (logL, p, n) => p * Math.log(n) - 2 * logL;
  out.aic = (logL, p) => 2 * p - 2 * logL;

  /** public model from flat parts. S: K*d*d full matrices. */
  function buildModel(K, d, cov, reg, w, mu, S, nk) {
    const weights = plain(w), means = rowsOf(mu, K, d), covs = [];
    for (let k = 0; k < K; k++) { const M = []; for (let i = 0; i < d; i++) { const r = new Array(d); for (let j = 0; j < d; j++) r[j] = S[(k * d + i) * d + j]; M.push(r); } covs.push(M); }
    let covRaw;
    if (cov === 'full') covRaw = covs.map((M) => M.map((r) => r.slice()));
    else if (cov === 'tied') covRaw = covs[0].map((r) => r.slice());
    else if (cov === 'diag') covRaw = covs.map((M) => M.map((r, i) => r[i]));
    else covRaw = covs.map((M) => { let s = 0; for (let i = 0; i < d; i++) s += M[i][i]; return s / d; });
    return { K, d, cov, regCovar: reg, weights, means, covs, covRaw, nk: nk ? plain(nk) : null, nParams: out.gmmNParams(K, d, cov) };
  }
  /** numbers needed by the E-step: mean, Cholesky factor, and log(weight) - d/2 log(2 pi) - log|L| for every component */
  function prepareFlat(K, d, w, mu, S) {
    const mean = [], L = [], c = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      const Lk = new Float64Array(d * d);
      if (!cholFlat(S.subarray(k * d * d, (k + 1) * d * d), d, Lk)) throw new Error('component ' + k + ' has a singular covariance (it collapsed onto a few identical points): raise regCovar');
      let ld = 0; for (let i = 0; i < d; i++) ld += Math.log(Lk[i * d + i]);
      mean.push(mu.subarray(k * d, (k + 1) * d)); L.push(Lk); c[k] = Math.log(w[k]) - 0.5 * d * LOG2PI - ld;
    }
    return { K, d, mean, L, c };
  }
  function prepare(model) {
    const K = model.weights.length, d = typeof model.means[0] === 'number' ? 1 : model.means[0].length, mu = new Float64Array(K * d), S = new Float64Array(K * d * d);
    for (let k = 0; k < K; k++) { const m = typeof model.means[k] === 'number' ? [model.means[k]] : model.means[k]; for (let j = 0; j < d; j++) mu[k * d + j] = m[j]; S.set(covToFlat(model.covs[k], d), k * d * d); }
    return prepareFlat(K, d, model.weights, mu, S);
  }
  /** E-step on flat data. Fills resp (n*K) and optionally wdens (n*K); returns the total log-likelihood. */
  function eStepFlat(P, A, n, resp, wdens, lseOut) {
    const { K, d, mean, L, c } = P, y = new Float64Array(d), lw = new Float64Array(K); let total = 0;
    for (let i = 0; i < n; i++) {
      const o = i * d; let m = -Infinity;
      for (let k = 0; k < K; k++) {
        const Lk = L[k], mu = mean[k]; let q = 0;
        for (let a = 0; a < d; a++) { let s = A[o + a] - mu[a]; for (let b = 0; b < a; b++) s -= Lk[a * d + b] * y[b]; s /= Lk[a * d + a]; y[a] = s; q += s * s; }
        const v = c[k] - 0.5 * q; lw[k] = v; if (v > m) m = v;
      }
      let s = 0; for (let k = 0; k < K; k++) s += Math.exp(lw[k] - m);
      const lse = m + Math.log(s); total += lse; if (lseOut) lseOut[i] = lse;
      if (resp) for (let k = 0; k < K; k++) resp[i * K + k] = Math.exp(lw[k] - lse);
      if (wdens) for (let k = 0; k < K; k++) wdens[i * K + k] = Math.exp(lw[k]);
    }
    return total;
  }
  /** M-step on flat data (scikit-learn's _estimate_gaussian_parameters). Returns flat parts. */
  function mStepFlat(A, n, d, K, resp, cov, reg) {
    const nk = new Float64Array(K), mu = new Float64Array(K * d), S = new Float64Array(K * d * d), w = new Float64Array(K), diff = new Float64Array(d);
    for (let i = 0; i < n; i++) for (let k = 0; k < K; k++) { const r = resp[i * K + k]; nk[k] += r; for (let j = 0; j < d; j++) mu[k * d + j] += r * A[i * d + j]; }
    for (let k = 0; k < K; k++) { nk[k] += 10 * EPS; for (let j = 0; j < d; j++) mu[k * d + j] /= nk[k]; }
    const total = sum(nk); for (let k = 0; k < K; k++) w[k] = nk[k] / total;
    if (cov === 'full' || cov === 'tied') {
      for (let i = 0; i < n; i++) for (let k = 0; k < K; k++) {
        const r = resp[i * K + k]; for (let j = 0; j < d; j++) diff[j] = A[i * d + j] - mu[k * d + j];
        const base = (cov === 'full' ? k : 0) * d * d;
        for (let a = 0; a < d; a++) { const ra = r * diff[a]; for (let b = 0; b <= a; b++) S[base + a * d + b] += ra * diff[b]; }
      }
      if (cov === 'full') for (let k = 0; k < K; k++) for (let a = 0; a < d; a++) for (let b = 0; b <= a; b++) { const v = S[(k * d + a) * d + b] / nk[k]; S[(k * d + a) * d + b] = v; S[(k * d + b) * d + a] = v; }
      else { for (let a = 0; a < d; a++) for (let b = 0; b <= a; b++) { const v = S[a * d + b] / total; S[a * d + b] = v; S[b * d + a] = v; } for (let k = 1; k < K; k++) S.copyWithin(k * d * d, 0, d * d); }
      for (let k = 0; k < K; k++) for (let a = 0; a < d; a++) S[(k * d + a) * d + a] += reg;
    } else {
      const V = new Float64Array(K * d);
      for (let i = 0; i < n; i++) for (let k = 0; k < K; k++) { const r = resp[i * K + k]; for (let j = 0; j < d; j++) { const t = A[i * d + j] - mu[k * d + j]; V[k * d + j] += r * t * t; } }
      for (let k = 0; k < K; k++) {
        if (cov === 'diag') for (let j = 0; j < d; j++) S[(k * d + j) * d + j] = V[k * d + j] / nk[k] + reg;
        else { let m = 0; for (let j = 0; j < d; j++) m += V[k * d + j] / nk[k]; m = m / d + reg; for (let j = 0; j < d; j++) S[(k * d + j) * d + j] = m; }
      }
    }
    return { w, mu, S, nk };
  }
  const checkCov = (cov) => { if (COVS.indexOf(cov) < 0) throw new Error('cov must be one of ' + COVS.join(', ')); return cov; };
  const covOf = (o) => checkCov((o && o.cov) || 'full');
  const regOf = (o) => (o && o.regCovar != null ? o.regCovar : 1e-6);
  /** the covariance of the whole data (flat d*d), used as the default starting covariance of every component */
  function dataCov(F) {
    const { A, n, d } = F, m = new Float64Array(d), S = new Float64Array(d * d);
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) m[j] += A[i * d + j]; for (let j = 0; j < d; j++) m[j] /= n;
    for (let i = 0; i < n; i++) for (let a = 0; a < d; a++) for (let b = 0; b <= a; b++) S[a * d + b] += (A[i * d + a] - m[a]) * (A[i * d + b] - m[b]);
    for (let a = 0; a < d; a++) for (let b = 0; b <= a; b++) { const v = S[a * d + b] / n; S[a * d + b] = v; S[b * d + a] = v; }
    return S;
  }
  /** user-given starting parameters -> flat parts {w, mu, S} */
  function givenParts(K, d, g, F) {
    if (!g.means || g.means.length !== K) throw new Error('init.means needs ' + K + ' rows');
    const mu = new Float64Array(K * d), w = new Float64Array(K), S = new Float64Array(K * d * d);
    for (let k = 0; k < K; k++) { const m = typeof g.means[k] === 'number' ? [g.means[k]] : g.means[k]; if (m.length !== d) throw new Error('init.means rows need ' + d + ' entries'); for (let j = 0; j < d; j++) mu[k * d + j] = m[j]; }
    const ws = g.weights || new Array(K).fill(1 / K); if (ws.length !== K) throw new Error('init.weights needs ' + K + ' entries'); let sw = 0; for (let k = 0; k < K; k++) sw += ws[k]; for (let k = 0; k < K; k++) w[k] = ws[k] / sw;
    let list;
    if (g.covs == null) { if (!F) throw new Error('covs is required'); const dc = dataCov(F); list = new Array(K).fill(dc); }
    else {
      // a list of K matrices, K variances (d = 1 only), or ONE entry (matrix, variance number, or length-d list of variances) shared by all
      const c = g.covs, listOfMatrices = Array.isArray(c) && Array.isArray(c[0]) && Array.isArray(c[0][0]), listOfNumbers = Array.isArray(c) && typeof c[0] === 'number' && d === 1 && c.length === K;
      if (listOfMatrices || listOfNumbers) { list = c.map((e) => covToFlat(e, d)); if (list.length !== K) throw new Error('init.covs needs ' + K + ' entries'); }
      else { const one = covToFlat(c, d); list = new Array(K).fill(one); }
    }
    for (let k = 0; k < K; k++) S.set(list[k], k * d * d);
    return { w, mu, S, nk: null };
  }
  /** starting parameters (flat) by 'kmeans', 'random' or given values */
  function initParts(F, K, cov, reg, init, rng) {
    const { A, n, d } = F;
    if (init && typeof init === 'object' && !Array.isArray(init) && init.means) return givenParts(K, d, init, F);
    const resp = new Float64Array(n * K);
    if (init == null || init === 'kmeans') { const km = kmeansFlat(F, K, { init: 'plusplus', nInit: 1, rng }); const lab = km.best.labels; for (let i = 0; i < n; i++) resp[i * K + lab[i]] = 1; }
    else if (init === 'random') { for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k < K; k++) { const v = rng(); resp[i * K + k] = v; s += v; } for (let k = 0; k < K; k++) resp[i * K + k] /= s; } }
    else throw new Error('init must be "kmeans", "random" or {means, covs, weights}');
    return mStepFlat(A, n, d, K, resp, cov, reg);
  }
  const respRows = (resp, n, K) => { const R = new Array(n); for (let i = 0; i < n; i++) { const r = new Array(K); for (let k = 0; k < K; k++) r[k] = resp[i * K + k]; R[i] = r; } return R; };
  const respFlat = (rows, n, K) => { const r = new Float64Array(n * K); for (let i = 0; i < n; i++) { if (rows[i].length !== K) throw new Error('resp rows need ' + K + ' entries'); for (let k = 0; k < K; k++) r[i * K + k] = rows[i][k]; } return r; };
  const argmaxRows = (resp, n, K) => { const lab = new Array(n); for (let i = 0; i < n; i++) { let b = 0; for (let k = 1; k < K; k++) if (resp[i * K + k] > resp[i * K + b]) b = k; lab[i] = b; } return lab; };

  out.gmmGen = function* (X, K, o) {
    o = o || {}; const F = flatten(X), { A, n, d } = F, cov = covOf(o), reg = regOf(o), maxIter = Math.max(1, o.maxIter || 100), tol = o.tol == null ? 1e-3 : o.tol, rng = rngOf(o);
    checkK(K, n); const given = o.init && typeof o.init === 'object' && !Array.isArray(o.init) && o.init.means, nInit = given ? 1 : Math.max(1, Math.floor(o.nInit || 1));
    const resp = new Float64Array(n * K); let best = null; const inits = [];
    for (let r = 0; r < nInit; r++) {
      let M, hist = [], nIter = 0, converged = false, failed = false, prev = -Infinity;
      try {
        M = initParts(F, K, cov, reg, o.init, rng);
        for (let it = 1; it <= maxIter; it++) {
          const P = prepareFlat(K, d, M.w, M.mu, M.S), ll = eStepFlat(P, A, n, resp, null), mean = ll / n; hist.push(ll);
          M = mStepFlat(A, n, d, K, resp, cov, reg); nIter = it;
          const change = mean - prev; prev = mean;
          yield (r + it / maxIter) / nInit;
          if (Math.abs(change) < tol) { converged = true; break; }
        }
      } catch (e) { if (!/singular|positive definite/.test(e.message)) throw e; failed = true; }
      if (failed) { inits.push({ loglik: -Infinity, nIter, converged: false, failed: true }); continue; }
      const model = buildModel(K, d, cov, reg, M.w, M.mu, M.S, M.nk);
      let ll; try { ll = eStepFlat(prepare(model), A, n, resp, null); } catch (e) { if (!/singular|positive definite/.test(e.message)) throw e; inits.push({ loglik: -Infinity, nIter, converged: false, failed: true }); continue; }
      inits.push({ loglik: ll, nIter, converged });
      if (!best || ll > best.loglik) best = { model, loglik: ll, nIter, converged, hist, resp: Float64Array.from(resp) };
    }
    if (!best) throw new Error('every restart ended with a singular covariance: raise regCovar or use fewer components');
    const m = best.model, p = m.nParams;
    return Object.assign(m, { loglik: best.loglik, meanLoglik: best.loglik / n, bic: out.bic(best.loglik, p, n), aic: out.aic(best.loglik, p), nIter: best.nIter, converged: best.converged,
      resp: respRows(best.resp, n, K), labels: argmaxRows(best.resp, n, K), history: best.hist, inits });
  };
  out.gmm = function (X, K, o) { const g = out.gmmGen(X, K, o); let r; while (!(r = g.next()).done); return r.value; };
  out.gmmInit = function (X, K, o) {
    o = o || {}; const F = flatten(X), cov = covOf(o), reg = regOf(o); checkK(K, F.n); const M = initParts(F, K, cov, reg, o.init, rngOf(o));
    return buildModel(K, F.d, cov, reg, M.w, M.mu, M.S, M.nk);
  };
  out.gmmModel = function (spec) {
    const K = spec.weights.length, d = (typeof spec.means[0] === 'number' ? 1 : spec.means[0].length), cov = covOf(spec), M = givenParts(K, d, spec, null);
    return buildModel(K, d, cov, regOf(spec), M.w, M.mu, M.S, null);
  };
  out.gmmEStep = function (model, X) {
    const F = flatten(X), K = model.weights.length, resp = new Float64Array(F.n * K), wd = new Float64Array(F.n * K), ll = eStepFlat(prepare(model), F.A, F.n, resp, wd);
    return { resp: respRows(resp, F.n, K), logLik: ll, meanLogLik: ll / F.n, wdens: respRows(wd, F.n, K) };
  };
  out.gmmMStep = function (X, resp, cov, regCovar) {
    const F = flatten(X), K = resp[0].length, c = checkCov(cov || 'full'), reg = regCovar == null ? 1e-6 : regCovar, M = mStepFlat(F.A, F.n, F.d, K, respFlat(resp, F.n, K), c, reg);
    return buildModel(K, F.d, c, reg, M.w, M.mu, M.S, M.nk);
  };
  out.gmmPredictProba = function (model, X) { return out.gmmEStep(model, X).resp; };
  out.gmmPredict = function (model, X) { const e = out.gmmEStep(model, X); return e.resp.map((r) => { let b = 0; for (let k = 1; k < r.length; k++) if (r[k] > r[b]) b = k; return b; }); };
  out.gmmLogLik = function (model, X) { const F = flatten(X); return eStepFlat(prepare(model), F.A, F.n, null, null); };
  /** log density of the mixture at every row of X (scikit-learn's score_samples) */
  out.gmmScoreSamples = function (model, X) { const F = flatten(X), lse = new Float64Array(F.n); eStepFlat(prepare(model), F.A, F.n, null, null, lse); return plain(lse); };
  out.gmmDensity = function (model, x) {
    const xs = typeof x === 'number' ? [x] : x; return Math.exp(eStepFlat(prepare(model), Float64Array.from(xs), 1, null, null));
  };
  out.gmmBic = function (model, X) { const F = flatten(X); return out.bic(out.gmmLogLik(model, X), out.gmmNParams(model.weights.length, F.d, model.cov || 'full'), F.n); };
  out.gmmAic = function (model, X) { const F = flatten(X); return out.aic(out.gmmLogLik(model, X), out.gmmNParams(model.weights.length, F.d, model.cov || 'full')); };

  /* ================= metrics ================= */
  /** labels (any integers or strings) -> dense 0..K-1 codes */
  function densify(labels) { const map = new Map(), code = new Int32Array(labels.length); for (let i = 0; i < labels.length; i++) { let c = map.get(labels[i]); if (c === undefined) { c = map.size; map.set(labels[i], c); } code[i] = c; } return { code, K: map.size }; }
  out.silhouetteSamples = function (X, labels, o) {
    o = o || {}; const F = flatten(X), { A, n, d } = F; if (labels.length !== n) throw new Error('labels and rows differ in length');
    let idx = null; const m = o.sample;
    // ignoreNoise: rows labelled -1 (or any negative label) are left out first, as if they were not in the table (a sample is then drawn from the rest)
    const pool = o.ignoreNoise ? Array.from({ length: n }, (_, i) => i).filter((i) => labels[i] >= 0) : null, np = pool ? pool.length : n;
    if (m && m < np) { const all = pool ? pool.slice() : Array.from({ length: n }, (_, i) => i), r = ML.rng(o.seed == null ? 1 : o.seed); for (let i = 0; i < m; i++) { const j = i + Math.min(np - i - 1, Math.floor(r() * (np - i))); const t = all[i]; all[i] = all[j]; all[j] = t; } idx = all.slice(0, m).sort((a, b) => a - b); }
    else if (pool) idx = pool;
    const use = idx || Array.from({ length: n }, (_, i) => i), N = use.length, B = new Float64Array(N * d), lab = new Array(N);
    for (let i = 0; i < N; i++) { for (let j = 0; j < d; j++) B[i * d + j] = A[use[i] * d + j]; lab[i] = labels[use[i]]; }
    const { code, K } = densify(lab), cnt = new Int32Array(K); for (let i = 0; i < N; i++) cnt[code[i]]++;
    const s = new Array(N).fill(0); if (K < 2) return { s, idx: use, mean: NaN };
    const sums = new Float64Array(N * K);
    for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) { let q = 0; for (let t = 0; t < d; t++) { const v = B[i * d + t] - B[j * d + t]; q += v * v; } const dist = Math.sqrt(q); sums[i * K + code[j]] += dist; sums[j * K + code[i]] += dist; }
    let tot = 0;
    for (let i = 0; i < N; i++) {
      const ci = code[i]; if (cnt[ci] < 2) { s[i] = 0; continue; }
      const a = sums[i * K + ci] / (cnt[ci] - 1); let b = Infinity;
      for (let c = 0; c < K; c++) if (c !== ci) { const v = sums[i * K + c] / cnt[c]; if (v < b) b = v; }
      const mx = Math.max(a, b); s[i] = mx > 0 ? (b - a) / mx : 0; tot += s[i];
    }
    return { s, idx: use, mean: tot / N };
  };
  out.silhouette = function (X, labels, o) { return out.silhouetteSamples(X, labels, o).mean; };
  out.ari = function (a, b) {
    const n = a.length; if (b.length !== n) throw new Error('labelings differ in length');
    const A = densify(a), B = densify(b), tab = new Float64Array(A.K * B.K), ra = new Float64Array(A.K), rb = new Float64Array(B.K);
    for (let i = 0; i < n; i++) { tab[A.code[i] * B.K + B.code[i]]++; ra[A.code[i]]++; rb[B.code[i]]++; }
    // the pair-counting form scikit-learn uses (pair_confusion_matrix): tp, fp, fn, tn count ordered pairs of rows
    let ss = 0, rowDot = 0, colDot = 0; for (let i = 0; i < A.K; i++) for (let j = 0; j < B.K; j++) { const v = tab[i * B.K + j]; ss += v * v; rowDot += v * rb[j]; colDot += v * ra[i]; }
    const tp = ss - n, fp = rowDot - ss, fn = colDot - ss, tn = n * n - fp - fn - ss;
    if (fn === 0 && fp === 0) return 1; // identical partitions (also two trivial ones)
    return 2 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn));
  };
  out.clusterSizes = function (labels, K) { let m = K || 0; if (!K) for (let i = 0; i < labels.length; i++) if (labels[i] + 1 > m) m = labels[i] + 1; const c = new Array(m).fill(0); for (let i = 0; i < labels.length; i++) if (labels[i] >= 0) c[labels[i]]++; return c; };
  out.inertia = function (X, labels, centers) {
    const F = flatten(X), { A, n, d } = F; let C;
    if (centers) { C = new Float64Array(centers.length * d); centers.forEach((c, k) => C.set(c, k * d)); }
    else { const K = Math.max(...labels) + 1, cnt = new Float64Array(K); C = new Float64Array(K * d); for (let i = 0; i < n; i++) { cnt[labels[i]]++; for (let j = 0; j < d; j++) C[labels[i] * d + j] += A[i * d + j]; } for (let k = 0; k < K; k++) if (cnt[k]) for (let j = 0; j < d; j++) C[k * d + j] /= cnt[k]; }
    return inertiaFlat(A, n, d, C, labels);
  };
  out.median = function (a) { const s = Array.from(a).sort((x, y) => x - y), n = s.length; if (!n) return NaN; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  /** adjusted Fisher-Pearson skewness G1 (pandas .skew()) */
  out.skewness = function (a) {
    const n = a.length; if (n < 3) return NaN; let m = 0; for (let i = 0; i < n; i++) m += a[i]; m /= n; let m2 = 0, m3 = 0;
    for (let i = 0; i < n; i++) { const t = a[i] - m; m2 += t * t; m3 += t * t * t; } m2 /= n; m3 /= n; if (!(m2 > 0)) return NaN;
    return Math.sqrt(n * (n - 1)) / (n - 2) * m3 / Math.pow(m2, 1.5);
  };
  out.corrMatrix = function (rows) {
    const F = flatten(rows), { A, n, d } = F, m = new Float64Array(d), C = new Float64Array(d * d);
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) m[j] += A[i * d + j]; for (let j = 0; j < d; j++) m[j] /= n;
    for (let i = 0; i < n; i++) for (let a = 0; a < d; a++) for (let b = a; b < d; b++) C[a * d + b] += (A[i * d + a] - m[a]) * (A[i * d + b] - m[b]);
    const R = []; for (let a = 0; a < d; a++) { R.push(new Array(d)); for (let b = 0; b < d; b++) { const lo = Math.min(a, b), hi = Math.max(a, b); R[a][b] = C[lo * d + hi] / Math.sqrt(C[a * d + a] * C[b * d + b]); } }
    return R;
  };
  out.clusterProfile = function (rows, labels, K, o) {
    o = o || {}; const vc = o.valueCol == null ? 2 : o.valueCol, n = rows.length, p = rows[0].length, groups = Array.from({ length: K }, () => []);
    for (let i = 0; i < n; i++) if (labels[i] >= 0) groups[labels[i]].push(i);
    let totalValue = 0; for (let i = 0; i < n; i++) totalValue += rows[i][vc];
    return groups.map((g, k) => {
      const median = [], mean = [], sm = [];
      for (let j = 0; j < p; j++) { const v = g.map((i) => rows[i][j]); const s = sum(v); sm.push(s); mean.push(g.length ? s / g.length : NaN); median.push(g.length ? out.median(v) : NaN); }
      return { k, n: g.length, share: g.length / n, median, mean, sum: sm, valueShare: totalValue > 0 ? sm[vc] / totalValue : NaN };
    });
  };

  /* ================= preparing features ================= */
  function standardiseRows(R) {
    const F = flatten(R), { A, n, d } = F, mean = new Array(d).fill(0), sd = new Array(d).fill(0);
    for (let j = 0; j < d; j++) { let m = 0; for (let i = 0; i < n; i++) m += A[i * d + j]; m /= n; let v = 0; for (let i = 0; i < n; i++) { const t = A[i * d + j] - m; v += t * t; } mean[j] = m; sd[j] = Math.sqrt(v / n); if (!(sd[j] > 1e-12)) sd[j] = 1; }
    const Z = new Array(n); for (let i = 0; i < n; i++) { const r = new Array(d); for (let j = 0; j < d; j++) r[j] = (A[i * d + j] - mean[j]) / sd[j]; Z[i] = r; }
    return { Z, mean, sd };
  }
  out.standardise = function (rows) { const r = standardiseRows(rows); r.apply = (x) => x.map((v, j) => (v - r.mean[j]) / r.sd[j]); return r; };
  out.logStd = function (rows, o) {
    const useLog = !o || o.log !== false, F = flatten(rows), { A, n, d } = F, L = new Array(n);
    for (let i = 0; i < n; i++) { const r = new Array(d); for (let j = 0; j < d; j++) { const v = A[i * d + j]; if (useLog && v < 0) throw new Error('logStd: log1p needs values >= 0 (row ' + i + ')'); r[j] = useLog ? Math.log1p(v) : v; } L[i] = r; }
    const s = standardiseRows(L); s.apply = (x) => x.map((v, j) => ((useLog ? Math.log1p(v) : v) - s.mean[j]) / s.sd[j]); return s;
  };
  out.pcaScores = function (X, k, o) {
    o = o || {}; const m = ML.pca(X, { scale: !!o.scale }), kk = Math.max(1, Math.min(k || m.d, m.d)), floor = 1e-12 * m.values[0];
    const scale = (z) => { const r = Array.from(z); if (o.whiten) for (let a = 0; a < kk; a++) if (m.values[a] > floor) r[a] /= Math.sqrt(m.values[a]); return r; };
    return { scores: X.map((x) => scale(m.project(x, kk))), ratio: plain(m.ratio), cum: plain(m.cum), values: plain(m.values), loadings: m.components.slice(0, kk).map(plain), mean: plain(m.mean), k: kk, whiten: !!o.whiten, apply: (x) => scale(m.project(x, kk)) };
  };

  /* ================= toy data ================= */
  const rngSeed = (s) => (typeof s === 'function' ? s : ML.rng(s == null ? 1 : s));
  /** point from a tilted Gaussian: centre (cx, cy), sd s1 along the direction `ang` (radians) and s2 across it */
  function tilted(r, cx, cy, s1, s2, ang) { const u = s1 * r.normal(), v = s2 * r.normal(), c = Math.cos(ang), s = Math.sin(ang); return [cx + u * c - v * s, cy + u * s + v * c]; }
  /** assemble groups [{n, make()}] into shuffled {X, y} */
  function assemble(groups, r) {
    const rows = []; groups.forEach((g, k) => { for (let i = 0; i < g.n; i++) rows.push({ p: g.make(), y: g.y == null ? k : g.y }); });
    r.shuffle(rows); return { X: rows.map((e) => e.p), y: rows.map((e) => e.y) };
  }
  function counts(n, w) { const c = w.map((v) => Math.floor(n * v)); let rest = n - sum(c), i = 0; while (rest > 0) { c[i++ % c.length]++; rest--; } return c; }
  const BLOB_CENTRES = { 2: [[-2.2, 0], [2.2, 0]], 3: [[-2.1, -1.5], [2.1, -1.5], [0, 2.2]], 4: [[-2.3, -2.3], [2.3, -2.3], [-2.3, 2.3], [2.3, 2.3]] };
  out.toyBlobs = function (n, seed, o) {
    n = n || 300; o = o || {}; const r = rngSeed(seed), k = o.k || 3, sd = o.sd == null ? 0.65 : o.sd;
    const C = BLOB_CENTRES[k] || Array.from({ length: k }, (_, i) => [2.6 * Math.cos(2 * Math.PI * i / k), 2.6 * Math.sin(2 * Math.PI * i / k)]), cn = counts(n, new Array(k).fill(1 / k));
    return assemble(C.map((c, i) => ({ n: cn[i], make: () => [c[0] + sd * r.normal(), c[1] + sd * r.normal()] })), r);
  };
  out.toyUnequal = function (n, seed) {
    n = n || 300; const r = rngSeed(seed), cn = counts(n, [0.6, 0.25, 0.15]);
    return assemble([{ n: cn[0], make: () => tilted(r, -1.12, 0, 0.99, 0.99, 0) }, { n: cn[1], make: () => tilted(r, 1.75, 0, 0.31, 0.31, 0) }, { n: cn[2], make: () => tilted(r, 1.44, 1.44, 0.153, 0.153, 0) }], r);
  };
  out.toyStretched = function (n, seed) {
    n = n || 300; const r = rngSeed(seed), cn = counts(n, [1 / 3, 1 / 3, 1 / 3]), ang = -0.6, gap = 1.7; // three parallel strips, each long along `ang`, offset across it
    return assemble([-1, 0, 1].map((t, i) => ({ n: cn[i], make: () => tilted(r, -t * gap * Math.sin(ang), t * gap * Math.cos(ang), 1.13, 0.113, ang) })), r);
  };
  out.toyMoons = function (n, seed, o) {
    n = n || 300; o = o || {}; const r = rngSeed(seed), m = ML.data.moons(n, o.noise == null ? 0.07 : o.noise, r), X = m.X.map((p) => [1.9 * (p[0] - 0.5), 1.9 * (p[1] - 0.25)]), rows = X.map((p, i) => ({ p, y: m.y[i] }));
    r.shuffle(rows); return { X: rows.map((e) => e.p), y: rows.map((e) => e.y) };
  };
  const FAR = [[3.8, 3.9], [-3.9, 3.6], [3.9, -3.8], [-3.7, -3.9], [0.3, 4.3], [4.4, 0.2], [-4.4, -0.4], [0.4, -4.3]];
  out.toyOutliers = function (n, seed, o) {
    n = n || 300; o = o || {}; const r = rngSeed(seed), nOut = Math.max(0, Math.min(FAR.length, o.nOut == null ? 6 : o.nOut)), b = out.toyBlobs(n - nOut, r, { k: 3, sd: 0.65 }), X = b.X.slice(), y = b.y.slice();
    for (let i = 0; i < nOut; i++) { X.push([FAR[i][0] + 0.15 * r.normal(), FAR[i][1] + 0.15 * r.normal()]); y.push(-1); }
    const rows = X.map((p, i) => ({ p, y: y[i] })); r.shuffle(rows); return { X: rows.map((e) => e.p), y: rows.map((e) => e.y) };
  };
  out.toyCorrelated = function (n, seed, o) {
    n = n || 300; o = o || {}; const r = rngSeed(seed), k = Math.max(2, Math.min(3, o.k || 3)), shared = !!o.shared, cn = counts(n, new Array(k).fill(1 / k));
    // each row: centre x, centre y, sd along the long axis, sd across it, angle of the long axis (radians)
    const spec = shared ? [[-1.8, -1.55, 0.98, 0.26, 0.75], [0.1, 0.25, 0.98, 0.26, 0.75], [1.9, 1.6, 0.98, 0.26, 0.75]].slice(0, k) : [[-1.7, -1.3, 1.06, 0.27, 0.7], [0.85, 1.6, 1.06, 0.27, -0.7], [1.9, -1.55, 0.77, 0.42, 1.4]].slice(0, k);
    return assemble(spec.map((s, i) => ({ n: cn[i], make: () => tilted(r, s[0], s[1], s[2], s[3], s[4]) })), r);
  };
  out.toySix = function () { return { X: [[1], [2], [3], [6], [9], [11]], x: [1, 2, 3, 6, 9, 11], init: { means: [[2], [8]], sd: [2, 2], weights: [0.5, 0.5] } }; };

  /* ================= the customers ================= */
  out.RETAIL_COLS = ['recency', 'frequency', 'monetary', 'items', 'aov', 'tenure'];
  let retailCache = null;
  out.retail = function () {
    if (retailCache) return retailCache;
    const g = typeof self !== 'undefined' ? self : globalThis; let R = g.RETAIL;
    if (!R && typeof module === 'object' && typeof require === 'function') R = require('./data/retail.js');
    if (!R) throw new Error('ML.retail(): assets/data/retail.js is not loaded (add "retail" to the page libs)');
    const X6 = new Array(R.n); for (let i = 0; i < R.n; i++) X6[i] = [R.recency[i], R.frequency[i], R.monetary[i], R.items[i], R.aov[i], R.tenure[i]];
    return (retailCache = { n: R.n, cols: out.RETAIL_COLS.slice(), X6, ids: R.ids, snapshot: R.snapshot });
  };
  /** the scikit-learn solutions quoted in class: 'kmeans4_raw', 'kmeans4_std', 'kmeans4_log', 'kmeans5_log', 'kmeans5_six', 'kmeans5_pc3',
   *  'kmeans5_pc3_whitened' (centres: pass as init to ML.kmeans) and 'gmm5' ({cov, regCovar, weights, means, covs}: ML.gmmModel(...) is the model) */
  out.retailPinned = function (name) {
    out.retail(); const g = typeof self !== 'undefined' ? self : globalThis, P = (g.RETAIL || {}).pinned;
    if (!P || !P[name] || name === 'note') throw new Error('retailPinned: unknown name "' + name + '"');
    return JSON.parse(JSON.stringify(P[name]));
  };
  out.retailLogStd = function (cols) {
    const R = out.retail(); let c = cols == null || cols === 'rfm' ? [0, 1, 2] : cols === 'all' ? [0, 1, 2, 3, 4, 5] : cols;
    const idx = c.map((v) => (typeof v === 'number' ? v : out.RETAIL_COLS.indexOf(v))); if (idx.some((i) => i < 0 || i > 5)) throw new Error('retailLogStd: unknown column');
    const raw = R.X6.map((r) => idx.map((i) => r[i])), s = out.logStd(raw); s.cols = idx.map((i) => out.RETAIL_COLS[i]); s.raw = raw; return s;
  };
  out.SEGMENT_NAMES = ['Champions', 'Loyal regulars', 'Slipping repeaters', 'Recent newcomers', 'Lost one-timers'];
  out.SEGMENT_ACTIONS = {
    'Champions': 'Personal account manager, early access, never lose them.',
    'Loyal regulars': 'Protect and grow: cross-sell, loyalty perks.',
    'Slipping repeaters': 'Win-back offer before they are lost.',
    'Recent newcomers': 'Nudge a second order in the next 30 days.',
    'Lost one-timers': 'Low-cost reactivation only, otherwise leave.',
  };
  out.nameSegments = function (rows, o) {
    const names = rows.map((r) => {
      const rec = Array.isArray(r) ? r[0] : r.recency, fr = Array.isArray(r) ? r[1] : r.frequency, mon = Array.isArray(r) ? r[2] : r.monetary;
      if (mon > 10000) return 'Champions'; if (rec > 300 && fr <= 1.5) return 'Lost one-timers'; if (rec > 300) return 'Slipping repeaters'; if (fr <= 2.5) return 'Recent newcomers'; return 'Loyal regulars';
    });
    if (o && o.unique) { const seen = {}; return names.map((nm) => { seen[nm] = (seen[nm] || 0) + 1; return seen[nm] > 1 ? nm + ' ' + seen[nm] : nm; }); }
    return names;
  };
  return out;
});
