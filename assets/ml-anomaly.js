/* ml-anomaly.js: anomaly detection for Session 10. Statistical baselines (z-score, robust z with the median and MAD, IQR fences), Local Outlier Factor with every
 * intermediate quantity a page can show, Isolation Forest (seeded, with a step API for one isolating path and an exact expected path length for 1-D toys), a one-class SVM
 * wrapper, the alert-budget metrics (precision and recall at k, average precision, ROC AUC), and the 10,000 SYNTHETIC used-car listings with the class scores.
 * Checked against scikit-learn 1.9.1 in tests/test-anomaly.js (reference values in tests/reference_anomaly.json, made by tests/make-anomaly-reference.py).
 *
 * THE DATA IS SYNTHETIC. The listings are made up by s10_lib.py in the spirit of the used-car example of ML I, and the 150 suspicious listings are PLANTED by us, so we know the
 * truth. They are not real and not Cars24 data. Any page that shows them must say so, and must not suggest that the ranking of the detectors holds on other data.
 *
 * DEPENDENCIES. Needs ml-core.js (random numbers) and ml-svm.js (the SMO solver behind ML.ocsvm). Browser: load core, svm, this file, then ui.js and anomaly-ui.js; tools/make-pages.js
 * adds 'svm' for 'anomaly' and 'anomaly' for 'anomalyui'. Page libs: ['anomaly', 'anomalyui'] plus 'listings10' (the table: assets/data/listings10.js) and 'pinned10' (the class scores
 * and class numbers: assets/data/pinned10.js) when the page uses the listings. A page that only uses toy data needs no data file. In Node: global.self = global;
 * require('./ml-anomaly.js') returns the same ML object (core + svm + anomaly); the data files are required on demand.
 *
 * GOTCHAS (read these before writing a page)
 *  1. Every score here is HIGHER = MORE ANOMALOUS, as in the class code (s_lof, s_if, s_oc). scikit-learn returns the negative: negative_outlier_factor_, score_samples, decision_function.
 *     ML.lof gives the LOF itself (about 1 = as dense as the neighbours, much more than 1 = outlier); ML.iforest gives 2^(-E[h]/c(psi)) (0.5 = ordinary, towards 1 = isolated);
 *     ML.ocsvm gives the decision function f(x) (f < 0 = outlier: SMALLER is more anomalous) and decisionTrain; use -f as the score.
 *  2. Rows, labels and class numbers. Row i of the listings is listing i + 1. Kind index (ML.listings().kind): 0 bait_price (45), 1 odometer_rollback (40), 2 price_typo (35), 3 km_typo (30),
 *     4 genuine (9,850). This is the order of the "kinds found" lists of the spine, so ML.kindCounts(kind, topIdx) returns [bait, rollback, price typo, km typo, genuine] directly.
 *     The truth `kind` is never an input of a detector. A page may use it to colour points and to count what a top-k list found.
 *  3. CLASS NUMBERS COME FROM THE PINNED SCORES (scikit-learn 1.9.1, seed 0; ML.pinnedScores, ML.class10). A page that fits live (LOF, Isolation Forest, one-class SVM) says "fresh fit" and may
 *     differ a little. The live pages never fit the 10,000 listings: they use the pinned scores, the by-hand toys, or a deterministic sample (ML.listingSample).
 *  4. Ties. ML.topK sorts by score DESCENDING and breaks ties by the lower row number, exactly numpy's argsort(-score, kind='stable'). The pinned arrays are stored so that this rule
 *     reproduces the class numbers exactly (4 decimals; the Isolation Forest scores have 5, see tests/make_anomaly_data.py). Do NOT use Array.sort on scores without that tie rule.
 *     ML.topK of ml-eval.js is a different function (feature selection, k largest in ascending order, ties prefer later columns). If a page loads both 'eval' and 'anomaly', ML.topK is
 *     the one of the file loaded last (make-pages loads this one later); ML.alertTopK is the same function under a name that is never overwritten, use it when in doubt.
 *  5. LOF is the textbook definition (ML.lof default, {ties: 'include'}): N_k(p) holds EVERY point whose distance to p is at most the k-distance (so it can have more than k members),
 *     reach-dist_k(p, o) = max(k-distance(o), d(p, o)), lrd(p) = 1 / (mean reach-dist over N_k(p) + 1e-10), LOF(p) = mean over o in N_k(p) of lrd(o) / lrd(p). The 1e-10 is scikit-learn's guard
 *     against duplicate points (distance 0); it changes nothing at the 6th decimal. scikit-learn keeps exactly k neighbours, so the two agree to rounding error (1e-15) when no two distances
 *     tie at the k-th place: the eight-point toy, continuous data, a random 300-listing sample. {ties: 'index'} is scikit-learn's convention (exactly k neighbours, ties by row number).
 *     THE LISTINGS HAVE 22 DUPLICATE FEATURE ROWS, so on all 10,000 listings the textbook default differs from the class run (k = 75: 176 rows, up to 0.0066; k = 20: 339 rows, up to 0.013)
 *     and ML.lofScores(ML.listingContext().X, k, {ties: 'index'}) equals the class scores (ML.pinnedScores('lof75' | 'lof20')) to the 4th decimal. Use {ties: 'index'} whenever a page
 *     must match the class numbers on the listings; use the default for the by-hand toys. (The 12 points of Session 9 differ from the textbook by up to 0.24 for the same reason.)
 *  6. ML.lof and ML.lofScores are brute force, O(n^2) time and about n * k memory: 24 ms for 1,500 rows (k = 20), 0.1 s for 3,000 (k = 75), 0.9 s for all 10,000 listings (k = 75). Prefer the
 *     pinned scores for the full table. lofQuery (one new point) is O(n).
 *  7. THE JS ISOLATION FOREST CANNOT REPRODUCE scikit-learn's random numbers. The algorithm is the same (random non-constant feature, cut uniform between the node's minimum and maximum,
 *     depth limit ceil(log2(psi)), the c(size) adjustment at the leaf, 2^(-E[h]/c(psi))) but a fresh forest is another random draw. Say "fresh forest" and quote ranges, or quote the class
 *     scores (ML.pinnedScores('iforest_seed0')). Against scikit-learn's mean over 20 seeds on 600 listings a fresh forest has rank correlation 0.987 and mean absolute score difference 0.004
 *     (one scikit-learn seed differs from the mean by 0.006). On all 10,000 listings a fresh forest (seed 0) gets precision@100 0.40 (scikit-learn: 0.38 to 0.50 over seeds, 0.48 for seed 0).
 *     For a 1-D toy ML.iforestExpected1D gives the exact expectation over all random trees: the number a forest of many trees converges to.
 *  7b. TOY NUMBERS. The 1-D toy 1, 2, 3, 4, 5, 6, 7, 20 with NO depth limit has the exact expected path lengths 3.134, 4.006, 4.348, 4.479, 4.450, 4.212, 3.450 and 1.368 (c(8) = 3.296), scores 0.517,
 *     0.431, 0.401, 0.390, 0.392, 0.412, 0.484 and 0.750. The class slide quotes a 20,000-tree run (3.13, 4.01, 4.34, 4.48, 4.46, 4.20, 3.46, 1.37; scores 0.518, 0.430, 0.401, 0.390, 0.391, 0.413, 0.483,
 *     0.750): the same to the Monte Carlo error, only the third decimal differs. 20 gives 1.37 and 0.750 either way. With scikit-learn's depth limit ceil(log2(8)) = 3 (maxDepth 'auto') the exact
 *     values are 3.112, 3.869, 4.118, 4.221, 4.190, 4.033, 3.420 and 1.368. A forest of 200 trees (no depth limit, 200 draws) lands in 1.29 to 1.45 for the point 20 (score 0.737 to 0.762), 4.35 to 4.61
 *     for the point 4 (0.379 to 0.401) and 2.96 to 3.27 for the point 1 (0.502 to 0.537), 95% of the time.
 *  8. The one-class SVM is libsvm's SMO (shared with ml-svm.js: ML.oneClass), nu formulation. Decision values equal scikit-learn's (tol 1e-8) to below 1e-5 at the default tol 1e-5 here
 *     (5.9e-7 on a 2-D toy, 7e-6 on 400 listings); scikit-learn's own default tol is 1e-3, so a default scikit-learn fit is itself off the exact optimum by up to about 1e-3. The Gram matrix is n x n:
 *     400 rows take 10 ms, 1,500 rows 25 ms, 3,000 rows 90 ms (72 MB); the 10,000 listings do not fit: use ML.pinnedScores('ocsvm_nu0.02').
 *     The nu property: (points with f < 0) / n <= nu <= (support vectors) / n. The second inequality always holds. The first is a BOUND, not an equality: with gamma 'scale' on 400 listings at
 *     nu = 0.02 no point has f < 0 and 30 are support vectors; on all 10,000 it is nearly tight (2.01% flagged at nu = 2%, 2.13% support vectors). In a numerical fit a free support vector can sit at
 *     f = -1e-8 (scikit-learn counts it as an outlier too), so ML.ocsvm flags only f < -flagTol (default 1e-4) and nuHolds allows one point of slack.
 *  9. MASKING AND THE BOUNDS. The class code uses the POPULATION sd (numpy .std()). With it the largest |z| of n points is sqrt(n - 1) (n = 10: 3.000), not the (n - 1) / sqrt(n) (2.846) of the spine,
 *     which belongs to the SAMPLE sd (ddof 1): ML.zBound(n, 0) and ML.zBound(n) give the two. A line at 2.846 under z-scores computed with the population sd would be crossed. The masking toy with
 *     ONE high price (41, n = 9) still has z = 2.828 < 3. The IQR rule breaks down when more than 25% of the values are high: with the three prices 41, 40, 39 among 11, Q3 jumps into the outliers, the
 *     upper fence is 48.05 and nothing is flagged, while robust z still gives 117 to 124 (its breakdown point is 50%).
 * 10. Timings are for a laptop (Apple silicon, Node 22; tests/test-anomaly.js prints them): Isolation Forest build and score of 10,000 rows 0.15 s; rankOrder of 10,000 scores 10 ms; hitsCurve to k = 500
 *     3 ms; averagePrecision and rocAuc of 10,000 scores 5 ms (cache the ranking for sliders).
 *
 * CONVENTIONS as in ml-density.js: X is an array of rows (a plain array of numbers is a one-column table), everything returned is a plain Array unless noted, randomness from opts.seed
 * (number) or opts.rng (a function from ML.rng).
 *
 * ---------------------------------------------------------------- STATISTICAL BASELINES (higher |score| = more anomalous; the units of the class: max over columns)
 *  ML.MAD_SIGMA = 1.4826                       the consistency constant: for normal data MAD = 0.6745 sigma
 *  ML.zScores(x, {ddof = 0}) -> z      (x - mean) / sd, POPULATION sd by default (numpy .std(), s10_lib.z_scores); sd = 0 gives 0 for every value
 *  ML.robustZ(x) -> rz                 (x - median) / (1.4826 MAD), MAD = median(|x - median|). MAD = 0 (more than half the values equal): 0 for the median itself, +-Infinity for any other value
 *  ML.iqrFenceDistance(x, c = 1.5) -> d    how far outside the Tukey fences [Q1 - c IQR, Q3 + c IQR] a value is, in IQRs (0 inside). Quartiles are numpy's linear percentiles. IQR = 0: 0 inside, Infinity outside
 *  ML.zBound(n, ddof = 1) -> the largest |z| any value can reach in n points. ddof 1: (n - 1) / sqrt(n) (n = 5: 1.789, 10: 2.846, 20: 4.249, 100: 9.900), exact when z uses the SAMPLE sd.
 *      ddof 0: sqrt(n - 1) (n = 5: 2.000, 10: 3.000, 20: 4.359, 100: 9.950), exact when z uses the POPULATION sd, which ML.zScores and the class code use (so for the z of the class code the
 *      line to draw on a masking page is ML.zBound(n, 0), not the (n - 1) / sqrt(n) of the spine, which belongs to the sample sd). With 10 points no value can exceed z = 3 either way.
 *  ML.univariate(x, {c = 1.5}) -> {n, mean, sd, median, mad, q1, q3, iqr, lowerFence, upperFence, c, z [], robustZ [], iqrDist [], zBound, maxAbsZ, nZ3, nRobust35, nIqr}
 *      everything of the by-hand masking toy in one call. nZ3 = count of |z| > 3, nRobust35 = count of |robust z| > 3.5, nIqr = count outside the fences.
 *      Masking toy ML.MASKING_TOY = [4.0, 4.2, 4.1, 3.9, 4.3, 4.1, 4.0, 4.2, 41.0, 40.0]: mean 11.38, sd 14.562, z of 41 = 2.034 and of 40 = 1.965 (both below 3, missed),
 *      median 4.15, MAD 0.15, robust z 165.7 and 161.2, Q1 4.025, Q3 4.275, IQR 0.25, upper fence 4.65.
 *  ML.baselineScore(columns, kind = 'z', {c}) -> score []   columns = array of equal-length arrays; kind 'z' (max |z|), 'robust' (max |robust z|) or 'iqr' (max fence distance).
 *      ML.baselineScore([price, km_k, age], 'z') is s_z, 'robust' is s_rz, 'iqr' is s_iqr of the class code (the same numbers as ML.pinnedScores('z_max' | 'robust_z_max' | 'iqr')).
 *  ML.rankPct(x) -> ranks / n in (0, 1], ties share the average rank (pandas rank(pct = True)); ML.rankAverage([score, score, ...]) -> mean of the rank percentiles (the "rank average" detector)
 *
 * ---------------------------------------------------------------- LOCAL OUTLIER FACTOR
 *  ML.LOF_TOY = {names: ['A'..'H'], x: [4, 5, 6, 7, 12, 20, 25, 30]}   the by-hand points. k = 2: k-distance A 2, B 1, C 1, D 2, E 6, F 8, G 5, H 10; N_2 A {B,C} B {A,C} C {B,D} D {B,C} E {C,D} F {E,G}
 *      G {F,H} H {F,G}; lrd A to D 0.6667, E 0.1818, F 0.1538, G 0.1111, H 0.1333; LOF A to D 1.000, E 3.667, F 0.952, G 1.292, H 0.994. k = 3: LOF A 0.917, B 1.095, C 1.095, D 0.917, E 2.357, F 1.356, G 1.443, H 1.443.
 *  ML.lof(X, k, {ties = 'include' | 'index', eps = 1e-10}) -> res
 *      res = {n, k, ties, eps, kDistance [n], neighbours [n][] (row numbers, nearest first, equal distances by row number; length k or more with ties 'include'),
 *             neighbourDist [n][] (aligned), sumReach [n], lrd [n], lof [n]}
 *      kDistance[i] = distance to the k-th nearest OTHER point. Euclidean. Needs 1 <= k <= n - 1.
 *  ML.lofScores(X, k, opts?) -> lof []   the same as ML.lof(...).lof
 *  ML.lofExplain(res, i) -> {i, k, kDistance, nNeighbours, tied (more than k neighbours), neighbours [{j, dist, kDistOther, reach, lrdOther, ratio}], sumReach, meanReach, lrd, meanLrdOther, lof}
 *      the arithmetic of one point: reach = max(kDistOther, dist); ratio = lrdOther / lrd; lof = mean of the ratios. Everything a "click a point" panel shows.
 *  ML.lofQuery(res, x) -> {kDistance, neighbours, neighbourDist, reach [], lrd, lof, nNeighbours}   the LOF of a NEW point x (an array [x1, ...]) against the fitted rows of res, which stay fixed
 *      (scikit-learn's novelty=True, score_samples negated). Use it for a draggable test point: O(n) per call. Not the same as adding the point to the data and refitting.
 *
 * ---------------------------------------------------------------- ISOLATION FOREST
 *  ML.cFn(n) -> c(n) = 0 for n <= 1, 1 for n = 2, else 2 (ln(n - 1) + 0.5772156649) - 2 (n - 1) / n   (scikit-learn's _average_path_length; c(3) 1.207, c(8) 3.296, c(10) 3.749, c(256) 10.245)
 *  ML.iforestScore(meanPath, psi) -> 2^(-meanPath / c(psi))   (0.5 when meanPath = c(psi), towards 1 for short paths; psi = the subsample size; 0.5 when c(psi) = 0)
 *  ML.iforest(X, {nTrees = 100, maxSamples = 256, seed = 0 (or rng), maxDepth = 'auto' | number | Infinity}) -> forest
 *      Each tree draws psi = min(maxSamples, n) rows without replacement and splits at random: a random feature among those that are not constant in the node, a cut uniform between the node's
 *      minimum and maximum, until the node has one row, or all its rows are identical, or the depth reaches maxDepth ('auto' = ceil(log2(psi)), scikit-learn's).
 *      forest = {nTrees, psi, maxDepth, c (= c(psi)), trees, pathLength(x) -> E[h(x)] (mean over trees of depth + c(rows in the leaf)), treePathLengths(x) -> [one per tree],
 *                score(x) -> 2^(-E[h]/c), scores(X) -> [], pathLengths(X) -> []}
 *      A tree = {feature [], threshold [], left [], right [], size []} flat arrays over nodes (node 0 is the root; feature -1 is a leaf; x goes left when x[feature] <= threshold; size = rows in the node).
 *  ML.iforestIsolate(X, target, {seed | rng, maxDepth = Infinity, rows}) -> {target, rows, bounds {lo [], hi []}, steps [], cuts, leafSize, leafRows, c, pathLength}
 *      The step API: the sequence of random cuts that isolates ONE row (index `target` of X; rows = the rows of the sample, default all, must contain target). Only the nodes on its path are drawn.
 *      steps[s] = {depth (0 for the first cut), feature, lo, hi (minimum and maximum of the node's rows on that feature: the cut is uniform between them), cut, side ('low' if the target is on
 *      the side x <= cut, else 'high'), before (rows in the node), after (rows left), removed (rows cut away), region {lo [], hi []} (the box of the node after the cut, starting from `bounds`)}.
 *      cuts = steps.length. pathLength = cuts + c(leafSize) (leafSize is 1 unless identical rows or maxDepth stop the cutting early, then c(leafSize) is added, as in scikit-learn).
 *  ML.iforestExpected1D(values, {maxDepth = Infinity}) -> E[h] []   EXACT expected path length (cuts + c(leaf size)) of every value of a 1-D list under random cuts, as a sum over every possible
 *      first cut (no random numbers). Equal values are never separated. toy 1, 2, 3, 4, 5, 6, 7, 20: 3.13, 4.01, 4.34, 4.48, 4.46, 4.20, 3.46 and 1.37 (exact 1.3684) for 20; scores with c(8) = 3.296: 0.518, 0.430, 0.401, 0.390,
 *      0.391, 0.413, 0.483 and 0.750. Cost O(m^3) for m distinct values: fine up to about 60 values.
 *
 * ---------------------------------------------------------------- ONE-CLASS SVM
 *  ML.ocsvm(X, {nu = 0.1, gamma = 'scale' | number, tol = 1e-5, flagTol = 1e-4, maxMs}) -> model
 *      The nu formulation with the rbf kernel exp(-gamma |x - x'|^2) (Scholkopf et al. 2001, libsvm). gamma 'scale' = 1 / (n_features * variance of all entries of X), scikit-learn's default.
 *      model = {n, nu, gamma, rho, converged, iter, ms, alpha [n], svIdx [], nSV, atBound (count of alpha = 1: the outliers' multipliers), decisionTrain [n] (f at every row),
 *               flagged [] (rows with f < -flagTol), nFlagged, outlierShare (nFlagged / n), svShare (nSV / n), nuHolds (outlierShare <= nu + 1/n and nu <= svShare),
 *               decision(x) -> f(x) = sum alpha_i K(x_i, x) - rho, decisionMany(points) -> [], predict(x) -> +1 inlier | -1 outlier (f < 0), kernel(a, b)}
 *      f < 0 is an outlier. Same fit as ML.oneClass(X, {gamma, nu, tol}); this wrapper adds gamma 'scale', the shares and the nu check.
 *
 * ---------------------------------------------------------------- ALERT-BUDGET METRICS (y = 1 for suspicious, 0 for genuine; higher score = more anomalous)
 *  ML.rankOrder(score) -> every row number, highest score first, ties by the lower row number, NaN last
 *  ML.topK(score, k) -> the first k of ML.rankOrder (numpy: np.argsort(-score, kind='stable')[:k]); ML.alertTopK is the same function (gotcha 4)
 *  ML.precisionAtK(y, score, k) -> share of the top k that are suspicious     ML.recallAtK(y, score, k) -> suspicious found in the top k / all suspicious (NaN with no positive)
 *  ML.averagePrecision(y, score) -> sklearn.metrics.average_precision_score (the step-wise sum of (R_n - R_(n-1)) P_n over the distinct scores)
 *  ML.rocAuc(y, score) -> sklearn.metrics.roc_auc_score (Mann-Whitney, ties count half); NaN when y has one class
 *  ML.hitsCurve(y, score, kMax) -> {order, hits [kMax + 1] (hits[k] = suspicious in the top k), precision [kMax + 1] (hits[k] / k, index 0 is NaN), recall [kMax + 1]}   for sliders
 *  ML.kindCounts(kind, rows, nKinds = 5) -> counts per kind index of the listed rows ([bait, rollback, price typo, km typo, genuine] for the listings)
 *  ML.quotaSelect(primary, secondary, a, b) -> row numbers: the top a of `primary`, then the best b of `secondary` that are not already chosen (the "reserve part of the budget" rule of the
 *      class code, quota()). primary and secondary are score arrays over the same rows (for this month: arrays of 5,000).
 *
 * ---------------------------------------------------------------- THE LISTINGS AND THE CLASS SCORES (needs the 'listings10' and 'pinned10' libs)
 *  ML.listings() -> {n (10000), id [1..n], segment [], segmentNames, age [], km [], km_k [], price [] (lakh), new_price [] (lakh), kind [], kindNames, suspicious [] (0/1), nSuspicious (150),
 *                    logKmPerYear [] = ln(km / age), logPriceShare [] = ln(price / new_price)}       Cached: do not modify. Segment 0 Hatchback ... 4 Luxury; new_price 6.5, 10.5, 11.5, 19, 38.
 *  ML.listingContext() -> {X [n][3], mean [3], sd [3], columns ['age', 'log_kmpy', 'log_ratio']}   the CONTEXT features of LOF, Isolation Forest and the one-class SVM, standardised with the
 *      population mean and sd of all 10,000 listings (mean 5.0581, 9.3257, -0.9245; sd 2.7547, 0.4233, 0.5404). Cached.
 *  ML.listingRawLogs() -> {X [n][4]}   the 4-column "raw logs" matrix of the "features decide" comparison: age, ln km_k, ln price, ln new_price, each standardised (s10_lib.X_std). Cached.
 *  ML.listingSample(m = 1500, seed = 10) -> {genuine [] (m genuine rows, ascending, a deterministic draw without replacement), planted [] (all 150 suspicious rows), all []}   for live scatter plots
 *  ML.sampleRows(pool, m, seed) -> m rows drawn without replacement from pool (an array of row numbers, or a number n for 0..n-1), ascending; the same call gives the same rows.
 *  ML.pinnedScores(name) -> a COPY of the class score array. Names (ML.PINNED10_NAMES): z_max, robust_z_max, iqr, z_max_log, robust_z_max_log, lof20, lof75, iforest_seed0, ocsvm_nu0.02,
 *      residual_robust_z, lof75_raw, iforest_raw_seed0, ocsvm_raw (10,000 each) and rf_now_half, rf_scores_as_features_now_half (5,000 each: element j is listing 5,001 + j = row ML.NOW_FIRST_ROW + j).
 *      ocsvm_* are -decision_function (higher = more anomalous). See assets/data/pinned10.js for what each one is.
 *  ML.class10() -> the class numbers of findings10.json (scorecards with kinds found, LOF k and one-class SVM sweeps, Isolation Forest seeds, precision and recall at k, the recall-from-a-sample
 *      example, the supervised experiment, the by-hand toys). Cached: do not modify.
 *  ML.KIND_NAMES = ['bait_price', 'odometer_rollback', 'price_typo', 'km_typo', 'normal'], ML.KIND_LABELS = ['Bait price', 'Odometer rollback', 'Price typo', 'Km typo', 'Genuine'], ML.NOW_FIRST_ROW = 5000
 *
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) { const base = require('./ml-svm.js'); module.exports = Object.assign(base, factory(base)); }
  else root.ML = Object.assign(root.ML || {}, factory(root.ML));
})(typeof self !== 'undefined' ? self : this, function (ML) {
  'use strict';
  if (!ML || !ML.rng) throw new Error('ml-anomaly.js needs ml-core.js (and ml-svm.js for ML.ocsvm) to be loaded first');
  const out = {};
  const EULER = 0.5772156649015329;
  const plain = (a) => Array.from(a);
  const globalObj = () => (typeof self !== 'undefined' ? self : globalThis);
  out.MAD_SIGMA = 1.4826;
  out.KIND_NAMES = ['bait_price', 'odometer_rollback', 'price_typo', 'km_typo', 'normal'];
  out.KIND_LABELS = ['Bait price', 'Odometer rollback', 'Price typo', 'Km typo', 'Genuine'];
  out.NOW_FIRST_ROW = 5000;
  out.MASKING_TOY = [4.0, 4.2, 4.1, 3.9, 4.3, 4.1, 4.0, 4.2, 41.0, 40.0];
  out.LOF_TOY = { names: ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'], x: [4, 5, 6, 7, 12, 20, 25, 30] };

  /* ================= input handling ================= */
  /** rows -> {A (flat Float64Array n*d), n, d}; every value must be finite. A plain array of numbers is one column. */
  function table(X, who) {
    if (!X || !X.length) throw new Error(who + ': empty data');
    const n = X.length, col = typeof X[0] === 'number', d = col ? 1 : X[0].length, A = new Float64Array(n * d);
    if (!d) throw new Error(who + ': rows have no columns');
    for (let i = 0; i < n; i++) {
      if (col) { const v = X[i]; if (!isFinite(v)) throw new Error(who + ': row ' + i + ' is not a finite number'); A[i] = v; continue; }
      const r = X[i]; if (!r || r.length !== d) throw new Error(who + ': all rows must have the same length (row ' + i + ')');
      for (let j = 0; j < d; j++) { const v = r[j]; if (!isFinite(v)) throw new Error(who + ': row ' + i + ' has a value that is not finite'); A[i * d + j] = v; }
    }
    return { A, n, d };
  }
  const rngOf = (o, dflt) => (o && typeof o.rng === 'function' ? o.rng : ML.rng(o && o.seed != null ? o.seed : dflt));

  /** Hoare's quickselect: rearranges the Float64Array a so that a[k] is the k-th smallest (0-based); returns it. */
  function nthElement(a, k) {
    let lo = 0, hi = a.length - 1;
    while (lo < hi) {
      const pivot = a[(lo + hi) >> 1]; let i = lo, j = hi;
      while (i <= j) { while (a[i] < pivot) i++; while (a[j] > pivot) j--; if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } }
      if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
    }
    return a[k];
  }

  /* ================= statistical baselines ================= */
  const sorted = (x) => Float64Array.from(x).sort();
  /** numpy's linear percentile of an ascending Float64Array, q in [0, 1] */
  function quantileSorted(s, q) { const p = (s.length - 1) * q, lo = Math.floor(p), hi = Math.ceil(p); return s[lo] + (s[hi] - s[lo]) * (p - lo); }
  function medianOf(x) { return quantileSorted(sorted(x), 0.5); }
  function madOf(x, med) { return medianOf(Array.from(x, (v) => Math.abs(v - med))); }
  function meanSd(x, ddof) {
    const n = x.length; let m = 0; for (let i = 0; i < n; i++) m += x[i]; m /= n;
    let s = 0; for (let i = 0; i < n; i++) s += (x[i] - m) * (x[i] - m); return { mean: m, sd: Math.sqrt(s / Math.max(1, n - (ddof || 0))) };
  }
  out.zScores = function (x, o) { const { mean, sd } = meanSd(x, o && o.ddof); return Array.from(x, (v) => (sd > 0 ? (v - mean) / sd : 0)); };
  out.robustZ = function (x) {
    const med = medianOf(x), mad = madOf(x, med), s = out.MAD_SIGMA * mad;
    return Array.from(x, (v) => (s > 0 ? (v - med) / s : v === med ? 0 : v > med ? Infinity : -Infinity));
  };
  function fences(x, c) { const s = sorted(x), q1 = quantileSorted(s, 0.25), q3 = quantileSorted(s, 0.75), iqr = q3 - q1; return { q1, q3, iqr, lo: q1 - c * iqr, hi: q3 + c * iqr }; }
  out.iqrFenceDistance = function (x, c) {
    c = c == null ? 1.5 : c; const f = fences(x, c);
    return Array.from(x, (v) => { const d = Math.max(f.lo - v, v - f.hi, 0); return f.iqr > 0 ? d / f.iqr : d > 0 ? Infinity : 0; });
  };
  /** the largest |z| any value can reach in n points. ddof 1 (default, the classic bound quoted in class): (n - 1) / sqrt(n), exact when z uses the SAMPLE sd. ddof 0: sqrt(n - 1), exact when z uses the
   *  POPULATION sd (ML.zScores, numpy .std(), the class code): n = 5: 2.000, 10: 3.000, 20: 4.359, 100: 9.950. Either way, with 10 points no value can exceed z = 3. */
  out.zBound = (n, ddof) => (ddof === 0 ? Math.sqrt(n - 1) : (n - 1) / Math.sqrt(n));
  out.univariate = function (x, o) {
    const c = o && o.c != null ? o.c : 1.5, a = Array.from(x), n = a.length, ms = meanSd(a, 0), med = medianOf(a), mad = madOf(a, med), f = fences(a, c);
    const z = out.zScores(a), rz = out.robustZ(a), dist = out.iqrFenceDistance(a, c);
    let maxAbsZ = 0, nZ3 = 0, nR = 0, nI = 0; for (let i = 0; i < n; i++) { const az = Math.abs(z[i]); if (az > maxAbsZ) maxAbsZ = az; if (az > 3) nZ3++; if (Math.abs(rz[i]) > 3.5) nR++; if (dist[i] > 0) nI++; }
    return { n, mean: ms.mean, sd: ms.sd, median: med, mad, q1: f.q1, q3: f.q3, iqr: f.iqr, lowerFence: f.lo, upperFence: f.hi, c, z, robustZ: rz, iqrDist: dist, zBound: out.zBound(n), maxAbsZ, nZ3, nRobust35: nR, nIqr: nI };
  };
  out.baselineScore = function (columns, kind, o) {
    kind = kind || 'z'; const f = kind === 'z' ? (x) => out.zScores(x).map(Math.abs) : kind === 'robust' ? (x) => out.robustZ(x).map(Math.abs) : kind === 'iqr' ? (x) => out.iqrFenceDistance(x, o && o.c) : null;
    if (!f) throw new Error('baselineScore: kind must be "z", "robust" or "iqr"'); if (!columns || !columns.length) throw new Error('baselineScore: no columns');
    const n = columns[0].length, best = new Array(n).fill(-Infinity);
    for (const col of columns) { if (col.length !== n) throw new Error('baselineScore: columns differ in length'); const s = f(col); for (let i = 0; i < n; i++) if (s[i] > best[i]) best[i] = s[i]; }
    return best;
  };
  /** ranks 1..n, ties share the average rank (scipy rankdata 'average') */
  function avgRanks(x) {
    const n = x.length, order = Array.from({ length: n }, (_, i) => i).sort((a, b) => (x[a] < x[b] ? -1 : x[a] > x[b] ? 1 : 0)), rank = new Array(n);
    for (let i = 0; i < n;) { let j = i; while (j + 1 < n && x[order[j + 1]] === x[order[i]]) j++; const r = (i + j) / 2 + 1; for (let k = i; k <= j; k++) rank[order[k]] = r; i = j + 1; }
    return rank;
  }
  out.rankPct = function (x) { const n = x.length; return avgRanks(x).map((r) => r / n); };
  out.rankAverage = function (scores) {
    const R = scores.map(out.rankPct), n = scores[0].length; return Array.from({ length: n }, (_, i) => R.reduce((s, r) => s + r[i], 0) / R.length);
  };

  /* ================= Local Outlier Factor ================= */
  /** squared distances from row i of table T to every row (self = Infinity) into d2 */
  function sqDists(T, A, i, d2) {
    const n = T.n, d = T.d, bi = i * d;
    for (let j = 0; j < n; j++) { let s = 0; const bj = j * d; for (let t = 0; t < d; t++) { const u = A[bi + t] - A[bj + t]; s += u * u; } d2[j] = s; }
    d2[i] = Infinity;
  }
  /** neighbours of a point whose squared distances to the training rows are d2: [rows], [distances], k-distance (tie rule 'include' or 'index') */
  function neighboursFrom(d2, tmp, k, ties) {
    tmp.set(d2); const kth2 = nthElement(tmp, k - 1), lim = kth2 * (1 + 1e-12) + 1e-300, cand = [];
    for (let j = 0; j < d2.length; j++) if (d2[j] <= lim) cand.push(j);
    cand.sort((a, b) => d2[a] - d2[b] || a - b);
    const rows = ties === 'index' ? cand.slice(0, k) : cand;
    return { rows, dist: rows.map((j) => Math.sqrt(d2[j])), kd: Math.sqrt(d2[rows[k - 1]]) };
  }
  out.lof = function (X, k, o) {
    o = o || {}; const T = table(X, 'lof'), n = T.n; k = Math.floor(k);
    if (!(k >= 1 && k <= n - 1)) throw new Error('lof: k must be between 1 and n - 1 (n = ' + n + ')');
    const ties = o.ties === 'index' ? 'index' : 'include', eps = o.eps == null ? 1e-10 : o.eps;
    const kd = new Array(n), nb = new Array(n), nd = new Array(n), d2 = new Float64Array(n), tmp = new Float64Array(n);
    for (let i = 0; i < n; i++) { sqDists(T, T.A, i, d2); const r = neighboursFrom(d2, tmp, k, ties); kd[i] = r.kd; nb[i] = r.rows; nd[i] = r.dist; }
    const sumReach = new Array(n), lrd = new Array(n), lof = new Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0; const rows = nb[i], dist = nd[i]; for (let t = 0; t < rows.length; t++) s += Math.max(kd[rows[t]], dist[t]);
      sumReach[i] = s; lrd[i] = 1 / (s / rows.length + eps);
    }
    for (let i = 0; i < n; i++) { let s = 0; for (const j of nb[i]) s += lrd[j]; lof[i] = s / nb[i].length / lrd[i]; }
    return { n, k, ties, eps, kDistance: kd, neighbours: nb, neighbourDist: nd, sumReach, lrd, lof, _T: T };
  };
  out.lofScores = (X, k, o) => out.lof(X, k, o).lof;
  out.lofExplain = function (res, i) {
    if (!(i >= 0 && i < res.n)) throw new Error('lofExplain: no such row');
    const rows = res.neighbours[i], dist = res.neighbourDist[i];
    const nbs = rows.map((j, t) => ({ j, dist: dist[t], kDistOther: res.kDistance[j], reach: Math.max(res.kDistance[j], dist[t]), lrdOther: res.lrd[j], ratio: res.lrd[j] / res.lrd[i] }));
    let sl = 0; for (const j of rows) sl += res.lrd[j];
    return { i, k: res.k, kDistance: res.kDistance[i], nNeighbours: rows.length, tied: rows.length > res.k, neighbours: nbs, sumReach: res.sumReach[i], meanReach: res.sumReach[i] / rows.length, lrd: res.lrd[i], meanLrdOther: sl / rows.length, lof: res.lof[i] };
  };
  out.lofQuery = function (res, x) {
    const T = res._T; if (!T) throw new Error('lofQuery: needs a result of ML.lof'); const d = T.d, xs = typeof x === 'number' ? [x] : x;
    if (xs.length !== d) throw new Error('lofQuery: the point has ' + xs.length + ' coordinates, the fitted rows have ' + d);
    const d2 = new Float64Array(T.n); for (let j = 0; j < T.n; j++) { let s = 0; for (let t = 0; t < d; t++) { const u = xs[t] - T.A[j * d + t]; s += u * u; } d2[j] = s; }
    const r = neighboursFrom(d2, new Float64Array(T.n), res.k, res.ties), reach = r.rows.map((j, t) => Math.max(res.kDistance[j], r.dist[t]));
    let sr = 0; for (const v of reach) sr += v; const lrd = 1 / (sr / reach.length + res.eps); let sl = 0; for (const j of r.rows) sl += res.lrd[j];
    return { kDistance: r.kd, neighbours: r.rows, neighbourDist: r.dist, reach, lrd, lof: sl / r.rows.length / lrd, nNeighbours: r.rows.length };
  };

  /* ================= Isolation Forest ================= */
  const cFn = out.cFn = function (n) { return n <= 1 ? 0 : n === 2 ? 1 : 2 * (Math.log(n - 1) + EULER) - 2 * (n - 1) / n; };
  out.iforestScore = function (meanPath, psi) { const c = cFn(psi); return c > 0 ? Math.pow(2, -meanPath / c) : 0.5; };
  const autoDepth = (psi) => Math.ceil(Math.log2(Math.max(psi, 2)));
  /** minimum and maximum of every column over the given rows */
  function ranges(A, d, rows) {
    const lo = new Float64Array(d).fill(Infinity), hi = new Float64Array(d).fill(-Infinity);
    for (let q = 0; q < rows.length; q++) { const b = rows[q] * d; for (let t = 0; t < d; t++) { const v = A[b + t]; if (v < lo[t]) lo[t] = v; if (v > hi[t]) hi[t] = v; } }
    return { lo, hi };
  }
  /** one random split of the rows: {f, cut, L, R} or null when every column is constant. Same rule as scikit-learn's ExtraTreeRegressor(max_features = 1, splitter = 'random'). */
  function randomSplit(A, d, rows, rng, rg) {
    const cand = []; for (let t = 0; t < d; t++) if (rg.hi[t] > rg.lo[t]) cand.push(t);
    if (!cand.length) return null;
    const f = cand[Math.floor(rng() * cand.length)]; let cut = rg.lo[f] + rng() * (rg.hi[f] - rg.lo[f]); if (!(cut < rg.hi[f])) cut = rg.lo[f];
    const L = [], R = []; for (let q = 0; q < rows.length; q++) (A[rows[q] * d + f] <= cut ? L : R).push(rows[q]);
    return { f, cut, L, R };
  }
  function buildTree(A, d, rows, rng, maxDepth) {
    const feature = [], threshold = [], left = [], right = [], size = [];
    (function node(rs, depth) {
      const id = feature.length; feature.push(-1); threshold.push(0); left.push(-1); right.push(-1); size.push(rs.length);
      if (rs.length <= 1 || depth >= maxDepth) return id;
      const sp = randomSplit(A, d, rs, rng, ranges(A, d, rs)); if (!sp) return id;
      feature[id] = sp.f; threshold[id] = sp.cut; left[id] = node(sp.L, depth + 1); right[id] = node(sp.R, depth + 1); return id;
    })(rows, 0);
    return { feature: Int32Array.from(feature), threshold: Float64Array.from(threshold), left: Int32Array.from(left), right: Int32Array.from(right), size: Int32Array.from(size) };
  }
  function pathInTree(tr, x) { let id = 0, depth = 0; while (tr.feature[id] >= 0) { id = x[tr.feature[id]] <= tr.threshold[id] ? tr.left[id] : tr.right[id]; depth++; } return depth + cFn(tr.size[id]); }
  out.iforest = function (X, o) {
    o = o || {}; const T = table(X, 'iforest'), n = T.n, d = T.d, nTrees = o.nTrees == null ? 100 : Math.floor(o.nTrees), psi = Math.min(o.maxSamples == null ? 256 : Math.floor(o.maxSamples), n), rng = rngOf(o, 0);
    if (!(nTrees >= 1)) throw new Error('iforest: nTrees must be at least 1'); if (!(psi >= 1)) throw new Error('iforest: maxSamples must be at least 1');
    const maxDepth = o.maxDepth == null || o.maxDepth === 'auto' ? autoDepth(psi) : o.maxDepth, all = Array.from({ length: n }, (_, i) => i), trees = [];
    for (let t = 0; t < nTrees; t++) {
      for (let i = 0; i < psi; i++) { const j = i + Math.min(n - i - 1, Math.floor(rng() * (n - i))); const tmp = all[i]; all[i] = all[j]; all[j] = tmp; } // partial Fisher-Yates: psi distinct rows
      trees.push(buildTree(T.A, d, all.slice(0, psi), rng, maxDepth));
    }
    const c = cFn(psi), pathLength = (x) => { let s = 0; for (const tr of trees) s += pathInTree(tr, x); return s / trees.length; };
    const rowsOf = (P) => (typeof P[0] === 'number' ? P.map((v) => [v]) : P);
    const f = { nTrees, psi, maxDepth, c, trees, pathLength: (x) => pathLength(typeof x === 'number' ? [x] : x), treePathLengths: (x) => { const xs = typeof x === 'number' ? [x] : x; return trees.map((tr) => pathInTree(tr, xs)); },
      score: (x) => out.iforestScore(pathLength(typeof x === 'number' ? [x] : x), psi), scores: (P) => rowsOf(P).map((x) => out.iforestScore(pathLength(x), psi)), pathLengths: (P) => rowsOf(P).map(pathLength) };
    return f;
  };
  out.iforestIsolate = function (X, target, o) {
    o = o || {}; const T = table(X, 'iforestIsolate'), n = T.n, d = T.d, rng = rngOf(o, 0), maxDepth = o.maxDepth == null ? Infinity : o.maxDepth;
    let rows = o.rows ? Array.from(o.rows) : Array.from({ length: n }, (_, i) => i); if (!rows.includes(target)) throw new Error('iforestIsolate: the target row must be one of the rows');
    const sample = rows.slice();
    const rg0 = ranges(T.A, d, rows), bounds = { lo: Array.from(rg0.lo), hi: Array.from(rg0.hi) }, region = { lo: bounds.lo.slice(), hi: bounds.hi.slice() }, steps = [], tb = target * d;
    for (let depth = 0; rows.length > 1 && depth < maxDepth; depth++) {
      const rg = ranges(T.A, d, rows), sp = randomSplit(T.A, d, rows, rng, rg); if (!sp) break;
      const low = T.A[tb + sp.f] <= sp.cut, keep = low ? sp.L : sp.R, removed = low ? sp.R : sp.L;
      if (low) region.hi[sp.f] = sp.cut; else region.lo[sp.f] = sp.cut;
      steps.push({ depth, feature: sp.f, lo: rg.lo[sp.f], hi: rg.hi[sp.f], cut: sp.cut, side: low ? 'low' : 'high', before: rows.length, after: keep.length, removed, region: { lo: region.lo.slice(), hi: region.hi.slice() } });
      rows = keep;
    }
    return { target, rows: sample, bounds, steps, cuts: steps.length, leafSize: rows.length, leafRows: rows, c: cFn(rows.length), pathLength: steps.length + cFn(rows.length) };
  };
  out.iforestExpected1D = function (values, o) {
    const maxDepth = o && o.maxDepth != null ? o.maxDepth : Infinity, v = Array.from(values), n = v.length; if (!n) throw new Error('iforestExpected1D: no values');
    const keys = Array.from(new Set(v)).sort((a, b) => a - b), m = keys.length, count = keys.map((k) => v.filter((x) => x === k).length), pre = [0]; for (let g = 0; g < m; g++) pre.push(pre[g] + count[g]);
    const memo = new Map();
    function E(a, b, t, depth) { // rows of groups a..b (target group t), `depth` cuts made so far
      const size = pre[b + 1] - pre[a]; if (a === b || size <= 1 || depth >= maxDepth) return cFn(size);
      const key = ((a * m + b) * m + t) * (isFinite(maxDepth) ? maxDepth + 1 : 1) + (isFinite(maxDepth) ? depth : 0), hit = memo.get(key); if (hit !== undefined) return hit;
      const W = keys[b] - keys[a]; let s = 0;
      for (let g = a; g < b; g++) { const p = (keys[g + 1] - keys[g]) / W; s += p * (t <= g ? E(a, g, t, depth + 1) : E(g + 1, b, t, depth + 1)); }
      const r = 1 + s; memo.set(key, r); return r;
    }
    return v.map((x) => E(0, m - 1, keys.indexOf(x), 0));
  };

  /* ================= one-class SVM ================= */
  out.ocsvm = function (X, o) {
    if (!ML.oneClass) throw new Error('ML.ocsvm needs ml-svm.js (add "svm" to the page libs; make-pages does this for "anomaly")');
    o = o || {}; const n = X.length, nu = o.nu == null ? 0.1 : +o.nu; if (!(nu > 0 && nu <= 1)) throw new Error('ocsvm: nu must be in (0, 1]'); if (!n) throw new Error('ocsvm: empty data');
    const gamma = o.gamma == null || o.gamma === 'scale' ? ML.gammaScale(X) : +o.gamma; if (!(gamma > 0)) throw new Error('ocsvm: gamma must be positive');
    const tol = o.tol == null ? 1e-5 : o.tol, flagTol = o.flagTol == null ? 1e-4 : o.flagTol, t0 = Date.now();
    const m = ML.oneClass(X, { gamma, nu, tol, maxMs: o.maxMs });
    const dec = X.map((x) => m.decision(x)), flagged = []; for (let i = 0; i < n; i++) if (dec[i] < -flagTol) flagged.push(i);
    let atBound = 0; for (let i = 0; i < n; i++) if (m.alpha[i] >= 1 - 1e-8) atBound++;
    const outlierShare = flagged.length / n, svShare = m.nSV / n;
    return { n, nu, gamma, rho: m.rho, converged: m.converged, iter: m.iter, ms: Date.now() - t0, alpha: m.alpha, svIdx: m.svIdx.slice(), nSV: m.nSV, atBound, decisionTrain: dec, flagged, nFlagged: flagged.length,
      outlierShare, svShare, nuHolds: outlierShare <= nu + 1 / n + 1e-9 && nu <= svShare + 1e-9, decision: (x) => m.decision(x), decisionMany: (P) => P.map((x) => m.decision(x)), predict: (x) => (m.decision(x) < 0 ? -1 : 1), kernel: m.kfn };
  };

  /* ================= alert-budget metrics ================= */
  out.rankOrder = function (score) {
    const n = score.length, key = (i) => (score[i] !== score[i] ? -Infinity : score[i]);
    return Array.from({ length: n }, (_, i) => i).sort((a, b) => { const ka = key(a), kb = key(b); return ka === kb ? a - b : kb > ka ? 1 : -1; });
  };
  out.topK = out.alertTopK = function (score, k) { return out.rankOrder(score).slice(0, Math.max(0, Math.min(k, score.length))); };
  out.precisionAtK = function (y, score, k) { if (!(k >= 1)) return NaN; const t = out.topK(score, k); let h = 0; for (const i of t) h += y[i] > 0 ? 1 : 0; return h / t.length; };
  out.recallAtK = function (y, score, k) {
    let P = 0; for (let i = 0; i < y.length; i++) P += y[i] > 0 ? 1 : 0; if (!P) return NaN; let h = 0; for (const i of out.topK(score, k)) h += y[i] > 0 ? 1 : 0; return h / P;
  };
  out.averagePrecision = function (y, score) {
    const order = out.rankOrder(score), n = order.length; let P = 0; for (let i = 0; i < n; i++) P += y[i] > 0 ? 1 : 0; if (!P) return NaN;
    let tp = 0, prevRecall = 0, ap = 0;
    for (let i = 0; i < n;) { let j = i; while (j + 1 < n && score[order[j + 1]] === score[order[i]]) j++; for (let t = i; t <= j; t++) tp += y[order[t]] > 0 ? 1 : 0; const recall = tp / P; ap += (recall - prevRecall) * (tp / (j + 1)); prevRecall = recall; i = j + 1; }
    return ap;
  };
  out.rocAuc = function (y, score) {
    const n = score.length, rank = avgRanks(score); let n1 = 0, s = 0; for (let i = 0; i < n; i++) if (y[i] > 0) { n1++; s += rank[i]; }
    const n0 = n - n1; return n1 && n0 ? (s - n1 * (n1 + 1) / 2) / (n1 * n0) : NaN;
  };
  out.hitsCurve = function (y, score, kMax) {
    const order = out.rankOrder(score), K = Math.min(kMax == null ? order.length : kMax, order.length); let P = 0; for (let i = 0; i < y.length; i++) P += y[i] > 0 ? 1 : 0;
    const hits = new Array(K + 1).fill(0), precision = new Array(K + 1).fill(NaN), recall = new Array(K + 1).fill(NaN); recall[0] = P ? 0 : NaN;
    for (let k = 1; k <= K; k++) { hits[k] = hits[k - 1] + (y[order[k - 1]] > 0 ? 1 : 0); precision[k] = hits[k] / k; recall[k] = P ? hits[k] / P : NaN; }
    return { order, hits, precision, recall };
  };
  out.kindCounts = function (kind, rows, nKinds) { const c = new Array(nKinds || 5).fill(0); for (const i of rows) c[kind[i]]++; return c; };
  out.quotaSelect = function (primary, secondary, a, b) {
    const first = out.topK(primary, a), taken = new Set(first), rest = []; for (const i of out.rankOrder(secondary)) { if (rest.length >= b) break; if (!taken.has(i)) rest.push(i); } return first.concat(rest);
  };

  /* ================= sampling ================= */
  out.sampleRows = function (pool, m, seed) {
    const all = typeof pool === 'number' ? Array.from({ length: pool }, (_, i) => i) : Array.from(pool), n = all.length, r = ML.rng(seed == null ? 10 : seed); m = Math.min(m, n);
    for (let i = 0; i < m; i++) { const j = i + Math.min(n - i - 1, Math.floor(r() * (n - i))); const t = all[i]; all[i] = all[j]; all[j] = t; }
    return all.slice(0, m).sort((a, b) => a - b);
  };

  /* ================= the listings and the class scores ================= */
  let listCache = null, ctxCache = null, rawCache = null, sampleCache = {}, class10Cache = null;
  out.listings = function () {
    if (listCache) return listCache;
    const g = globalObj(); let L = g.LISTINGS10; if (!L && typeof module === 'object' && typeof require === 'function') L = require('./data/listings10.js');
    if (!L) throw new Error('ML.listings(): assets/data/listings10.js is not loaded (add "listings10" to the page libs)');
    const n = L.n, id = new Array(n), km = new Array(n), kmk = new Array(n), price = new Array(n), np = new Array(n), susp = new Array(n), lk = new Array(n), lp = new Array(n), kind = plain(L.kind), age = plain(L.age);
    for (let i = 0; i < n; i++) {
      id[i] = i + 1; km[i] = L.kmH[i] * 100; kmk[i] = L.kmH[i] / 10; price[i] = L.priceH[i] / 100; np[i] = L.newPrice[L.segment[i]]; susp[i] = kind[i] < 4 ? 1 : 0;
      lk[i] = Math.log(km[i] / age[i]); lp[i] = Math.log(price[i] / np[i]);
    }
    return (listCache = { n, id, segment: plain(L.segment), segmentNames: L.segmentNames.slice(), age, km, km_k: kmk, price, new_price: np, kind, kindNames: L.kindNames.slice(), suspicious: susp, nSuspicious: susp.reduce((a, b) => a + b, 0), logKmPerYear: lk, logPriceShare: lp });
  };
  function standardise(cols) {
    const n = cols[0].length, mean = [], sd = []; for (const c of cols) { const ms = meanSd(c, 0); mean.push(ms.mean); sd.push(ms.sd); }
    return { X: Array.from({ length: n }, (_, i) => cols.map((c, j) => (c[i] - mean[j]) / sd[j])), mean, sd };
  }
  out.listingContext = function () {
    if (ctxCache) return ctxCache; const L = out.listings(); const r = standardise([L.age, L.logKmPerYear, L.logPriceShare]);
    return (ctxCache = { X: r.X, mean: r.mean, sd: r.sd, columns: ['age', 'log_kmpy', 'log_ratio'] });
  };
  out.listingRawLogs = function () {
    if (rawCache) return rawCache; const L = out.listings(); const r = standardise([L.age, L.km_k.map(Math.log), L.price.map(Math.log), L.new_price.map(Math.log)]);
    return (rawCache = { X: r.X, mean: r.mean, sd: r.sd, columns: ['age', 'log_km_k', 'log_price', 'log_new_price'] });
  };
  out.listingSample = function (m, seed) {
    m = m == null ? 1500 : m; seed = seed == null ? 10 : seed; const key = m + ':' + seed; if (sampleCache[key]) return sampleCache[key];
    const L = out.listings(), gen = [], pl = []; for (let i = 0; i < L.n; i++) (L.kind[i] === 4 ? gen : pl).push(i);
    const genuine = out.sampleRows(gen, m, seed); return (sampleCache[key] = { genuine, planted: pl, all: genuine.concat(pl).sort((a, b) => a - b) });
  };
  function pinnedData() {
    const g = globalObj(); let P = g.PINNED10; if (!P && typeof module === 'object' && typeof require === 'function') P = require('./data/pinned10.js');
    if (!P) throw new Error('ML.pinnedScores(): assets/data/pinned10.js is not loaded (add "pinned10" to the page libs)'); return P;
  }
  out.PINNED10_NAMES = ['z_max', 'robust_z_max', 'iqr', 'z_max_log', 'robust_z_max_log', 'lof20', 'lof75', 'iforest_seed0', 'ocsvm_nu0.02', 'residual_robust_z', 'lof75_raw', 'iforest_raw_seed0', 'ocsvm_raw', 'rf_now_half', 'rf_scores_as_features_now_half'];
  out.pinnedScores = function (name) {
    const P = pinnedData(), a = P.scores[name]; if (!a) throw new Error('pinnedScores: unknown name "' + name + '" (see ML.PINNED10_NAMES)'); return Array.from(a);
  };
  out.class10 = function () { return class10Cache || (class10Cache = pinnedData().findings); };
  return out;
});
