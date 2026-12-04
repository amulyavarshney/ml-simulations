/* ml-density.js: density-based clustering and cluster evaluation for Session 9. DBSCAN (with a step-by-step event list for animation), the
 * k-distance curve and the Kneedle knee, HDBSCAN (scikit-learn's algorithm, with the internals a teaching page can draw), Davies-Bouldin and
 * Calinski-Harabasz scores, stability helpers, seeded toy data, the California block groups and the scikit-learn labels quoted in class.
 * Checked against scikit-learn 1.9.1 and SciPy in tests/test-density.js (reference values in tests/reference_density.json).
 *
 * DEPENDENCIES. Needs ml-core.js and ml-cluster.js (browser: load them first; Node: this file requires ml-cluster.js). Extends window.ML.
 * Page libs, in this order (tools/make-pages.js sorts them): ['cluster', 'density'] + 'california' (block groups) + 'pinned9' (class labels) +
 * 'retail' (customers) + 'densityui' (drawing helpers; tools/make-pages.js adds 'cluster' for 'density' and 'density' + 'clusterui' for 'densityui', and loads densityui last). A page that only uses toy data needs ['cluster', 'density'].
 * In Node: global.self = global; require('./ml-density.js') returns the same ML object (core + cluster + density). The data files are required on demand.
 *
 * GOTCHAS (read these before writing a page)
 *  1. Cluster numbers are arbitrary and so is the colour: compare labelings with ML.ari, never with ===. Noise is the label -1 everywhere (never
 *     a cluster colour: draw it as a small grey cross, DEN/CLU do this for you). K-means, GMM and Ward labels never contain -1.
 *  2. min_samples counts the point itself (scikit-learn): a point is core when at least minSamples points (itself included) lie within eps,
 *     INCLUSIVE (distance <= eps). The k-distance of a point (distance to its k-th nearest point, itself the first) is <= eps exactly when it is
 *     core for minSamples = k, so  share of core points = share of k-distances <= eps  (ML.kDistance).
 *  3. HAVERSINE data are rows [latitude, longitude] in DEGREES (not radians, not [lon, lat]); eps and every distance that comes back are in KM
 *     (Earth radius 6371.0088 km). Internally everything is in radians like scikit-learn, so results equal scikit-learn's with eps = eps_km / 6371.0088.
 *     The grid index never uses the km plane of ML.toKm: it has its own local projection, padded (cells 1% above eps, longitudes scaled by the smallest cos(latitude) of the data) so that it can only
 *     over-include, and the EXACT haversine test decides every neighbour (tests: all 20,640 block groups at eps 2, 3, 5 and 10 km equal scikit-learn's labels, counts and core flags). Antimeridian-crossing or polar data fall back to a slow single-cell search (correct, but O(n^2)).
 *  4. ML.hdbscan is O(n^2) in time and capped at n = 4,000 rows (ML.HDBSCAN_MAX; throws a clear error above; pass {maxN} to lift it knowingly: n = 5,852
 *     customers take about 0.8 s). Use ML.hdbscanGen with a time-sliced job (EVU.job) from a page, and the pinned sample (ML.pinnedLabels('geo_sample3000_indices')) for the map.
 *  5. HDBSCAN is scikit-learn's algorithm digit for digit (labels with the SAME cluster numbers, probabilities to 1e-9, core distances, single-linkage tree, condensed tree and stabilities: tested on 68 fits) with ONE
 *     difference that is scikit-learn's own weakness: the minimum spanning tree edges are sorted stably here (equal weights keep the order Prim's algorithm found them), while scikit-learn uses an UNSTABLE np.argsort.
 *     Equal weights are common (a point whose core distance is larger than its distance to two clusters joins both at the same weight), so the plain estimator can differ from this library, and from itself on another
 *     numpy version or CPU, in a bridging point: on continuous data 'eom' differed in at most 1 point of 235 to 420 (6 of 3,000), 'leaf' with min_cluster_size 5 to 15 in up to 58 points, and on a lattice where every
 *     distance ties the plain estimator is arbitrary. The class labels (pinned9.js) for the 5,852 customers equal this library's exactly; the pinned HDBSCAN labels of the 20,640 block groups cannot be recomputed here (n cap).
 *  6. Scores computed on non-noise points only (ignoreNoise: true) reward throwing points away: report the noise share next to any score. The
 *     default everywhere is scikit-learn's: label -1 is just another cluster (noise as one cluster), no points are dropped.
 *  7. Fresh K-means and GMM fits land on other local optima than the class run (tests/test-density.js shows the spread); use ML.pinnedLabels for the class numbers.
 *  8. All timings are for a laptop (Apple silicon, Node 22; the tests print the real ones): DBSCAN on all 20,640 California points about 35 ms at eps 5 km and 170 ms at eps 20 km, the k-distance curve 40 ms,
 *     HDBSCAN on 600 points 10 ms, on the 3,000-point sample 0.2 s, on all 5,852 customers 0.8 s (needs maxN), an exact silhouette of 5,852 customers 65 ms, K-means with 10 starts on the 20,640 block groups 0.1 to 0.2 s.
 *
 * CONVENTIONS as in ml-cluster.js: X is an array of rows; everything returned is a plain Array; randomness from opts.seed (number) or opts.rng.
 *
 * ---------------------------------------------------------------- DBSCAN
 *  ML.dbscan(X, {eps, minSamples = 5, metric = 'euclidean', weights?}) -> {labels, isCore, neighbourCounts, nClusters, noiseShare, sizes, nCore, nBorder, nNoise}
 *      X: rows [x, y] (any d for euclidean) or [lat, lon] in degrees (metric 'haversine', eps in km).
 *      labels: cluster number 0.. or -1 (noise). isCore: array of 0/1. neighbourCounts: points within eps INCLUDING the point itself (with weights: the
 *      sum of the weights of those points, scikit-learn's sample_weight; a point is core when that sum >= minSamples). sizes[c] = size of cluster c.
 *      Exactly scikit-learn's DBSCAN: clusters are numbered in the order of their first core point (by row number); a border point (non-core, within eps of a
 *      core point) joins the first cluster that reaches it, so it goes to the LOWEST-numbered cluster among the core points it touches; a border point cannot pass
 *      a cluster on. Euclidean: distance^2 <= eps^2. Haversine: the reduced distance sin^2(d/2) <= sin^2(eps/2R), as scikit-learn's ball tree.
 *      Uses a grid index (cell = eps): 20,640 haversine points at eps 5 km take about 35 ms, at eps 20 km about 170 ms.
 *  ML.dbscanTrace(X, {eps, minSamples, metric}) -> {events, labels, isCore, neighbourCounts, neighbours, nClusters, noiseShare}   for animation, n <= 1,500
 *      The textbook algorithm, point by point in row order; labels etc. are the same as ML.dbscan (tested). neighbours[i] = rows within eps of row i (self
 *      included, ascending). events, in order (every event has a `type` and the row number `point`):
 *        {type:'visit', point, neighbours, count, core}      the algorithm takes the next unvisited point (or the next one in a cluster's queue) and counts its neighbours
 *        {type:'noise', point}                                a seed point that is not core: marked noise for now (a cluster may claim it later)
 *        {type:'start', point, cluster, count}                a seed point that is core starts a new cluster
 *        {type:'add', point, cluster, role:'core'|'border', from, count}   point joins the cluster; from = the core point whose neighbourhood reached it
 *        {type:'promote', point, cluster, from}               a point first marked noise is reached by a core point: it becomes a border point
 *        {type:'skip', point, cluster, from}                  reached from a core point of ANOTHER cluster but it already belongs to `cluster` (first come, first served)
 *        {type:'endCluster', cluster, size}                   the queue is empty: the cluster is complete
 *  ML.dbscanDemo() -> {X (12 rows), names ['A'..'L'], n, runs [{eps, minSamples, note}] (the six runs of the Session 9 spine, in order)}
 *
 * ---------------------------------------------------------------- k-DISTANCE AND THE KNEE
 *  ML.kDistance(X, k, {metric = 'euclidean'}) -> the distance of every point to its k-th nearest point (the point itself is the first), SORTED ascending.
 *      Equals NearestNeighbors(n_neighbors = k).kneighbors(X)[0][:, -1] sorted. Haversine: km. 20,640 points take about 40 ms.
 *  ML.kDistancePoints(X, k, {metric}) -> the same values in row order (not sorted): row i is core for eps = value iff kd[i] <= eps.
 *  ML.shareBelow(sortedValues, v) -> share of the values <= v (binary search). For a k-distance curve this is the share of points that are core at eps = v (gotcha 2).
 *  ML.kneedle(sortedValues) -> {index, value, rankQuantile = index / n}   the index where a convex increasing curve, scaled to [0, 1] on both axes, is farthest
 *      below the straight line from its first to its last point (argmax of x - y, first maximum); `knee` of s9_lib.py. California, k = 10: index 19,448, 10.05 km, 0.942.
 *
 * ---------------------------------------------------------------- HDBSCAN
 *  ML.hdbscan(X, {minClusterSize = 5, minSamples = minClusterSize, selection = 'eom' | 'leaf', metric = 'euclidean' | 'haversine', allowSingleCluster = false, maxN})
 *      -> result (below). sklearn.cluster.HDBSCAN(min_cluster_size, min_samples, cluster_selection_method, allow_single_cluster) of scikit-learn 1.9.1 with its
 *      other options at their defaults (alpha 1, cluster_selection_epsilon 0, max_cluster_size None): passing clusterSelectionEpsilon or maxClusterSize throws.
 *      The conventions, exactly: core distance of a point = distance to its minSamples-th nearest point, the point itself counted as the first (so minSamples = 1
 *      gives 0); mutual reachability distance(a, b) = max(core(a), core(b), d(a, b)); the minimum spanning tree of that complete graph (Prim's algorithm from
 *      point 0, distances computed on the fly, O(n^2)); its edges sorted by weight give the single-linkage tree (lambda = 1 / distance); the condensed tree keeps a
 *      split only when BOTH children have at least minClusterSize points, otherwise the small side's points fall out of the parent at that lambda; the stability of a
 *      condensed cluster = sum over its points of (lambda where the point leaves - lambda where the cluster was born); 'eom' (excess of mass) walks from the leaves up and
 *      keeps a cluster when its stability is at least the sum of its children's, 'leaf' keeps every leaf of the condensed tree; the root is never a cluster unless
 *      allowSingleCluster; probability of a clustered point = min(lambda_point, lambda_max of its cluster) / lambda_max (1 when lambda_max is 0 or lambda_point is infinite),
 *      noise has probability 0. n is capped at ML.HDBSCAN_MAX = 4000 (O(n^2) time: n = 600 takes about 10 ms, n = 3,000 about 0.2 s, n = 5,852 about 0.8 s with {maxN: 6000}).
 *      result = {
 *        n, minClusterSize, minSamples, selection, metric, unit ('km' for haversine, else 'data units'),
 *        labels [n] (-1 noise), probabilities [n], nClusters, noiseShare, sizes [per cluster number],
 *        coreDistances [n],
 *        mst [n-1] of {a, b, weight}   the MST edges SORTED by weight (the merge order); a = the endpoint already in the tree when Prim's algorithm took the edge
 *        linkage [n-1] of {a, b, height, size}   scikit-learn's single-linkage tree in SciPy style: merge i joins clusters a and b (numbers < n are points, n + i is merge i) at
 *            height = weight of mst[i]; a is the cluster of mst[i].a. a < b is NOT guaranteed (unlike ML.hclust).
 *        tree {n, linkage:'mutual-reachability single', merges (= linkage), maxHeight, order}   the same as an ML.hclust tree, so ML.dendrogramLayout(res.tree),
 *            ML.hcutHeight(res.tree, h) and CLU.dendrogram work on it (hcutHeight cuts at a mutual-reachability distance: every merge with height <= h is applied)
 *        condensed [] of {parent, child, lambda, childSize}  scikit-learn's condensed tree (rows in its order). Cluster ids start at n (the root is n); child < n is a
 *            point leaving the parent at that lambda (childSize 1), child >= n is a cluster born at that lambda (childSize = its size at birth). lambda is 1/distance
 *            (km^-1 for haversine) and can be Infinity (distance 0, duplicate points).
 *        clusters [] of {id, parent (-1 for the root), children [ids], lambdaBirth (0 for the root), lambdaDeath (largest lambda among its rows), size, stability,
 *            subtreeStability, selected, label (-1 if not selected)}  one per condensed cluster, in id order (id = n + index). stability = scikit-learn's value from
 *            the condensed tree (what the page shows as "stability of this cluster"); subtreeStability = what EOM compares it with: the larger of its own
 *            stability and the sum of its children's subtreeStability (equal to stability for leaves; for 'leaf' selection equal to stability everywhere).
 *        stabilities [] (the stability of every condensed cluster, index = id - n), selected [] (ids of the chosen clusters, ascending: cluster number k is selected[k])
 *      }
 *  ML.hdbscanGen(X, opts) -> generator: yields the fraction done (0..1) about every 3 ms of work and returns the result: let r; while (!(r = g.next()).done) {...}
 *  ML.hdbscanCut(result, cut, minClusterSize?) -> labels   scikit-learn's HDBSCAN.dbscan_clustering(cut_distance, min_cluster_size): apply every merge with
 *      height < cut (strictly), clusters smaller than minClusterSize (default result.minClusterSize) become -1. cut in the units of the result (km).
 *      This is DBSCAN* on the mutual reachability graph at eps = cut: used by the 'cut the hierarchy' picture.
 *  ML.HDBSCAN_MAX = 4000
 *
 * ---------------------------------------------------------------- SCORES
 *  ML.daviesBouldin(X, labels, {ignoreNoise = false}) -> score (lower is better, >= 0)   sklearn.metrics.davies_bouldin_score. Euclidean. For each cluster, the
 *      worst ratio (s_i + s_j) / d_ij over the other clusters (s = mean distance of the points to their centroid, d = distance between centroids); the mean over clusters.
 *      Returns 0 when all scatters or all centroid distances are 0. NaN with fewer than 2 clusters.
 *  ML.calinskiHarabasz(X, labels, {ignoreNoise = false}) -> score (higher is better)   sklearn.metrics.calinski_harabasz_score = between-cluster dispersion / within-cluster
 *      dispersion * (n - k) / (k - 1); 1 when the within dispersion is 0. NaN with fewer than 2 clusters.
 *  Noise (label < 0): with ignoreNoise false (default, scikit-learn's behaviour) the noise points form ONE extra cluster, like any label; with ignoreNoise true they are
 *  removed first, and k, n are those of the remaining points. ML.silhouette and ML.silhouetteSamples (ml-cluster.js) take the same {ignoreNoise} option
 *  (silhouetteSamples then returns idx = the rows used). Both noise treatments are what Session 9 calls "all points" and "non-noise".
 *
 * ---------------------------------------------------------------- STABILITY
 *  ML.subsampleStability(X, fitFn, {B = 20, frac = 0.8, seed = 0}) -> {mean, min, max, scores (every pair), matrix [B][B] (diagonal 1), labels [B] (labels of each fit on its
 *      subsample), subs [B] (sorted row numbers of each subsample), noiseShare (mean over fits of the share of -1 labels), B, frac, m}
 *      The protocol of subsample_stability in s9_lib.py: B random subsamples of floor(frac * n) rows without replacement, fit on each, and for every pair of fits the ARI on the rows
 *      BOTH subsamples contain (noise, label -1, counts as a label of its own). fitFn(rows, i) -> labels (or {labels}) gets the subsample rows and its number i (use i as the seed).
 *      fitFn may also return a GENERATOR (ML.hdbscanGen(rows, opts), ML.gmmGen(rows, K, opts)): the generator forms below then pass its progress on, so one slow fit (HDBSCAN on 4,700 customers takes 0.4 s) does not block the page.
 *  ML.seedStability(X, fitFn, {B = 10, seed0 = 0}) -> same shape (no subs, frac = 1): the same data fitted B times with seeds seed0 + i, ARI over all rows. fitFn(X, seed) -> labels.
 *  ML.subsampleStabilityGen(X, fitFn, opts), ML.seedStabilityGen(X, fitFn, opts) -> generators for time-sliced jobs: yield the fraction done, return the result.
 *      They yield after every fit and every few pairs (and inside a fit that is a generator), so an EVU.job with a 12 ms budget stays responsive; a plain fitFn that takes 0.1 s blocks for that long.
 *
 * ---------------------------------------------------------------- SMALL HELPERS FOR MAPS AND HUBS
 *  ML.ariNoiseApart(pred, truth) -> ARI where every noise point (label < 0, in either labeling) is a group of its own. Use it to score DBSCAN and HDBSCAN against a truth with noise
 *      (toyVaryingDensity, toyNoisyMoons, toyBlobsNoise): ML.ari counts the label -1 as ONE group, which is too kind (a clustering that calls a whole group noise keeps its pairs together).
 *  ML.topClusters(labels, m = 5) -> [{cluster, size}] the m largest clusters, largest first (noise excluded)
 *  THE KM PLANE IS FOR DRAWING AND FOR FITTING K-MEANS ONLY. ML.toKm / ML.californiaKm use ONE reference latitude (37), so distances in the plane are about 2% too short near 33 N (up to 5% for some pairs)
 *  and up to 7% too long near 42 N. Any extent or distance a page SHOWS in km must come from the great-circle functions below (clusterExtentKm, hubSharesGeo, haversineKm), never from plane coordinates.
 *  ML.clusterExtentKm(latlon, labels, cluster) -> {n, latMin, latMax, lonMin, lonMax, meanLat, northSouthKm, eastWestKm, longestKm, longestPair [row, row]}   exact great-circle extents of one cluster
 *      (latlon = ML.californiaLatLon()): northSouthKm = latitude range x 111.195, eastWestKm = longitude range measured along the cluster's mean latitude, longestKm = the largest distance between two of its block
 *      groups. Class numbers (DBSCAN, min_samples 10): the largest cluster at eps 5 km has 8,530 block groups, 121.2 km north-south, 213.9 km east-west, longest 215 km; at eps 10 km 10,451, 227.9 km, 252.2 km, longest 306 km.
 *  ML.clusterExtent(xy, labels, cluster) -> {n, x0, x1, y0, y1, width, height}  bounding box of one cluster's points in the PLANE (xy = ML.californiaKm()): for drawing a box, not for a readout in km
 *  ML.hubShares(xy, centers, {labels?, weights?, thresholds = [25, 50]}) -> {dist (per point, distance to its hub IN THE PLANE), share [], shareWeighted []}   share[t] = fraction of points MORE than thresholds[t]
 *      from their hub (labels from ML.kmeans on the same xy; omitted: the nearest centre). weights (e.g. households) give shareWeighted. These are the "fitting plane" numbers of the class run (K = 10: 54.3%).
 *  ML.hubSharesGeo(latlon, labels, {weights?, thresholds = [25, 50]}) -> {dist, hubs [[lat, lon]], share [], shareWeighted []|null}   the same with exact great-circle distances to each hub, where the hub is the spherical centroid
 *      of its cluster (normalised mean of the unit vectors). labels = the K-means labels (ML.kmeansPredict(ML.pinnedHubs(K), xy).labels). Say "about 54%": K = 10 gives 54.3% in the plane and 54.9% great-circle (24.1% / 24.4% beyond
 *      50 km); K = 5 75.9% / 44.5% in the plane, 76.7% / 44.5% great-circle; K = 20 35.1% / 8.3% and 35.7% / 8.4%.
 *
 * ---------------------------------------------------------------- TOY DATA (2-D, seeded, rows roughly in [-4.7, 4.7]; each returns {X, y}; y = -1 for the generator's noise)
 *  ML.toyVaryingDensity(n = 450, seed, {noiseShare}) three groups of very different density (tight 0, medium 1, wide 2) plus uniform noise (-1); n counts everything
 *  ML.toyRings(n = 300, seed, {noise = 0.07})  two concentric rings (radius 3.0 labelled 0 and 1.2 labelled 1)
 *  ML.toyNoisyMoons(n = 300, seed, {noise = 0.07, noiseShare = 0.1})  two moons (as ML.toyMoons) plus uniform noise (-1)
 *  ML.toyBlobsNoise(n = 300, seed, {k = 3, sd = 0.55, noiseShare = 0.1})  round blobs (as ML.toyBlobs) plus uniform noise (-1)
 *  ML.toyMoons, ML.toyBlobs, ML.toyUnequal, ML.toyStretched ... come from ml-cluster.js.
 *
 * ---------------------------------------------------------------- GEOGRAPHY (needs the 'california' lib; 'pinned9' for the labels)
 *  ML.california() -> {n, lon [], lat [] (degrees), households [], population []}  the 20,640 California block groups of the 1990 census (Pace and Barry 1997, as in
 *      scikit-learn's fetch_california_housing), in the row order of the scikit-learn table. Cached: do not modify.
 *  ML.californiaLatLon() -> rows [lat, lon] in degrees: the input of ML.dbscan / ML.hdbscan / ML.kDistance with metric 'haversine'. Cached: do not modify.
 *  ML.californiaKm() -> rows [x, y] in km, ML.toKm of the block groups (the map and K-means plane; NOT for distances shown to students, see below). Cached: do not modify.
 *  ML.toKm(lat, lon, {lat0 = 37, centre = [lonMean, latMean]}) -> rows [x, y] in km: x = (lon - centre lon) * 111.32 * cos(lat0), y = (lat - centre lat) * 110.57,
 *      the equirectangular projection of s9_lib.to_km, ONE reference latitude for the whole state: distances in it are a few per cent off (about 2% too short near 33 N, up to 7% too long near 42 N): fine for
 *      drawing a map and for fitting K-means hubs, never for a number shown in km. lat, lon: arrays of degrees. The centre is the mean of the data given.
 *  ML.haversineKm(lat1, lon1, lat2, lon2) -> great-circle distance in km (degrees in), the formula of scikit-learn's haversine metric with R = 6371.0088 km
 *  ML.EARTH_RADIUS_KM = 6371.0088
 *  ML.pinnedLabels(name) -> labels (a copy) of the scikit-learn class run. Names (ML.PINNED_NAMES): geo_dbscan_eps2_ms10, geo_dbscan_eps3_ms10, geo_dbscan_eps5_ms10, geo_dbscan_eps10_ms10
 *      (DBSCAN on the 20,640 block groups, haversine, min_samples 10), geo_hdbscan_mcs30_eom, geo_hdbscan_mcs100_eom, geo_hdbscan_mcs300_eom (HDBSCAN, haversine, min_samples = mcs),
 *      geo_sample3000_indices (3,000 row numbers, ascending: a fixed sample of the block groups; not labels), retail_K-means_K5, retail_GMM_K5, retail_Ward_K5,
 *      retail_HDBSCAN_min_cluster_size100, retail_HDBSCAN_min_cluster_size300 (the 5,852 customers, log1p + standardised recency, frequency, monetary = ML.retailLogStd().Z).
 *  ML.pinnedHubs(K) -> K centres [x, y] in km (K = 5, 10 or 20): the K-means hubs of the class run (KMeans(K, n_init = 10, random_state = 0) on ML.californiaKm()). With ML.hubShares(xy, centres)
 *      they give the class numbers exactly: more than 25 km from the nearest hub / more than 50 km: K = 5 75.9% / 44.5%, K = 10 54.3% / 24.1%, K = 20 35.1% / 8.3% (households-weighted over 25 km: 76.6%, 54.6%, 35.5%).
 *      A FRESH ML.kmeans(xy, K, {nInit: 10}) lands elsewhere: K = 5 usually on the same hubs (75.9% / 44.5%), K = 10 on a BETTER optimum (inertia up to 3% lower than scikit-learn's class run: 55% to 61% beyond 25 km),
 *      K = 20 on a slightly worse one (33% to 36%): label such a fit as "your run" and quote the pinned hubs for the class numbers.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) { const base = require('./ml-cluster.js'); module.exports = Object.assign(base, factory(base)); }
  else root.ML = Object.assign(root.ML || {}, factory(root.ML));
})(typeof self !== 'undefined' ? self : this, function (ML) {
  'use strict';
  if (!ML || !ML.rng || !ML.kmeans || !ML.ari) throw new Error('ml-density.js needs ml-core.js and ml-cluster.js to be loaded first');
  const out = {};
  const R_EARTH = 6371.0088, DEG = Math.PI / 180;
  out.EARTH_RADIUS_KM = R_EARTH;
  out.HDBSCAN_MAX = 4000;
  const plain = (a) => Array.from(a);
  const globalObj = () => (typeof self !== 'undefined' ? self : globalThis);

  /* ================= input handling ================= */
  /** rows -> {A (flat Float64Array n*d), n, d}; every value must be finite */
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
  function metricOf(o, who) {
    const m = (o && o.metric) || 'euclidean'; if (m !== 'euclidean' && m !== 'haversine') throw new Error(who + ': metric must be "euclidean" or "haversine"'); return m;
  }
  const rngOf = (o) => (o && typeof o.rng === 'function' ? o.rng : ML.rng(o && o.seed != null ? o.seed : 1));
  const rngSeed = (s) => (typeof s === 'function' ? s : ML.rng(s == null ? 1 : s));

  /* ================= spatial index (grid) shared by DBSCAN and the k-distance ================= */
  /** Counting sort of the points into square cells of side `cell` (px, py = the two grid coordinates). Cell id = cy * nx + cx; the cells of one grid row are
   *  contiguous, so the 3 x 3 neighbourhood of a point is three contiguous ranges of the sorted order. */
  function buildGrid(px, py, n, cell) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < n; i++) { const x = px[i], y = py[i]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    let c = cell, nx = 1, ny = 1;
    if (isFinite(c) && c > 0) {
      for (;;) {
        nx = Math.floor((x1 - x0) / c) + 1; ny = Math.floor((y1 - y0) / c) + 1;
        if (nx * ny <= 4e6) break; c *= 2; // a tiny eps on a huge extent: coarser cells (still correct, just slower)
      }
    } else { c = Infinity; nx = 1; ny = 1; }
    const cellOf = new Int32Array(n), start = new Int32Array(nx * ny + 1);
    for (let i = 0; i < n; i++) {
      let cx = c === Infinity ? 0 : Math.floor((px[i] - x0) / c), cy = c === Infinity ? 0 : Math.floor((py[i] - y0) / c);
      if (cx >= nx) cx = nx - 1; if (cy >= ny) cy = ny - 1; const id = cy * nx + cx; cellOf[i] = id; start[id + 1]++;
    }
    for (let i = 0; i < nx * ny; i++) start[i + 1] += start[i];
    const fill = start.slice(0, nx * ny), order = new Int32Array(n);
    for (let i = 0; i < n; i++) order[fill[cellOf[i]]++] = i;
    return { nx, ny, cell: c, start, order, cellOf };
  }

  /** Build the search structure for table T. metric 'euclidean' (any d; the grid uses the first two columns, which can only underestimate distances) or
   *  'haversine' (rows [lat, lon] in degrees). cell: the cell size in the units of the search (data units, or km for haversine). */
  function makeIndex(T, metric, cell) {
    const { A, n, d } = T, geo = metric === 'haversine';
    const px = new Float64Array(n), py = new Float64Array(n);
    let wide = false, cmin = 1, phiArr = null, lamArr = null, cphiArr = null;
    if (geo) {
      if (d !== 2) throw new Error('haversine needs rows [latitude, longitude]');
      phiArr = new Float64Array(n); lamArr = new Float64Array(n); cphiArr = new Float64Array(n);
      let lo = Infinity, hi = -Infinity, lat0 = 0;
      for (let i = 0; i < n; i++) {
        const lat = A[2 * i], lon = A[2 * i + 1]; phiArr[i] = lat * DEG; lamArr[i] = lon * DEG; cphiArr[i] = Math.cos(phiArr[i]);
        if (cphiArr[i] < cmin) cmin = cphiArr[i]; if (lon < lo) lo = lon; if (lon > hi) hi = lon; lat0 += lat;
      }
      lat0 /= n; wide = (hi - lo) * DEG > 0.4 || cmin < 0.17; // wide spans and polar data: one cell (brute force), always correct
      for (let i = 0; i < n; i++) { px[i] = (A[2 * i + 1] - lo) * DEG * R_EARTH * Math.max(cmin, 1e-3); py[i] = (A[2 * i] - lat0) * DEG * R_EARTH; }
    } else for (let i = 0; i < n; i++) { px[i] = A[i * d]; py[i] = d > 1 ? A[i * d + 1] : 0; }
    const G = buildGrid(px, py, n, wide ? Infinity : cell);
    const S = { n, d, geo, metric, nx: G.nx, ny: G.ny, cell: G.cell, start: G.start, order: G.order, rank: new Int32Array(n), cellId: new Int32Array(n), sx: new Float64Array(n), sy: new Float64Array(n), cmin, wide };
    for (let p = 0; p < n; p++) { const i = G.order[p]; S.rank[i] = p; S.cellId[p] = G.cellOf[i]; S.sx[p] = px[i]; S.sy[p] = py[i]; }
    if (geo) {
      S.phi = new Float64Array(n); S.lam = new Float64Array(n); S.cphi = new Float64Array(n);
      for (let p = 0; p < n; p++) { const i = G.order[p]; S.phi[p] = phiArr[i]; S.lam[p] = lamArr[i]; S.cphi[p] = cphiArr[i]; }
    } else { S.A = new Float64Array(n * d); for (let p = 0; p < n; p++) { const i = G.order[p]; for (let j = 0; j < d; j++) S.A[p * d + j] = A[i * d + j]; } }
    return S;
  }
  /** reduced distance (squared distance, or the haversine rdist sin^2(d/2)) between two points in sorted order */
  function rdist(S, p, q) {
    if (S.geo) { const s0 = Math.sin(0.5 * (S.phi[p] - S.phi[q])), s1 = Math.sin(0.5 * (S.lam[p] - S.lam[q])); return s0 * s0 + S.cphi[p] * S.cphi[q] * s1 * s1; }
    const d = S.d, A = S.A; let s = 0; for (let j = 0; j < d; j++) { const t = A[p * d + j] - A[q * d + j]; s += t * t; } return s;
  }
  const rdistToDist = (S, r) => (S.geo ? 2 * Math.asin(Math.sqrt(r)) * R_EARTH : Math.sqrt(r));
  /** prepare the thresholds of a radius search: eps in data units (km for haversine) */
  function setRadius(S, eps) {
    if (S.geo) {
      const e = eps / R_EARTH, s = Math.sin(0.5 * e); S.T = s * s;
      const amax = e * 1.1 / Math.max(S.cmin, 1e-3), mrel = 1e-9 + 0.1 * Math.pow(amax, 4);
      if (amax < 0.05) { S.lo = S.T * (1 - mrel); S.hi = S.T * (1 + mrel); } else { S.lo = -Infinity; S.hi = Infinity; } // large radii: always the exact test
    } else S.T = eps * eps;
    return S;
  }
  /** count (and, if buf is given, list) the points within the radius of sorted point p; returns the count. */
  function radiusScan(S, p, buf) {
    const { nx, ny, start, sx, sy, T } = S, id = S.cellId[p], cx = id % nx, cy = (id - cx) / nx, x = sx[p], y = sy[p];
    const ya = cy > 0 ? cy - 1 : 0, yb = cy < ny - 1 ? cy + 1 : ny - 1, xa = cx > 0 ? cx - 1 : 0, xb = cx < nx - 1 ? cx + 1 : nx - 1;
    let c = 0;
    if (S.geo) {
      const { phi, lam, cphi, lo, hi } = S, ph = phi[p], la = lam[p], cp = cphi[p];
      for (let yy = ya; yy <= yb; yy++) {
        const a = start[yy * nx + xa], b = start[yy * nx + xb + 1];
        for (let q = a; q < b; q++) {
          const a2 = 0.5 * (phi[q] - ph), b2 = 0.5 * (lam[q] - la), sa = a2 * a2, sb = b2 * b2, ap = sa * (1 - sa / 3) + cp * cphi[q] * sb * (1 - sb / 3);
          if (ap < lo) { /* surely inside */ } else if (ap > hi) continue; else { const s0 = Math.sin(a2), s1 = Math.sin(b2); if (!(s0 * s0 + cp * cphi[q] * s1 * s1 <= T)) continue; }
          if (buf) buf[c] = q; c++;
        }
      }
      return c;
    }
    const d = S.d, A = S.A;
    for (let yy = ya; yy <= yb; yy++) {
      const a = start[yy * nx + xa], b = start[yy * nx + xb + 1];
      for (let q = a; q < b; q++) {
        const dx = sx[q] - x, dy = sy[q] - y; let s = dx * dx + dy * dy; if (s > T) continue; // the first two columns alone can only be smaller than the full distance
        if (d > 2) { s = 0; for (let j = 0; j < d; j++) { const t = A[q * d + j] - A[p * d + j]; s += t * t; } if (s > T) continue; }
        if (buf) buf[c] = q; c++;
      }
    }
    return c;
  }

  /* ================= DBSCAN ================= */
  function dbscanParams(o, who) {
    o = o || {}; const eps = o.eps == null ? 0.5 : o.eps, ms = o.minSamples == null ? 5 : o.minSamples, metric = metricOf(o, who);
    if (!(eps > 0) || !isFinite(eps)) throw new Error(who + ': eps must be a positive number'); if (!(ms >= 1)) throw new Error(who + ': minSamples must be at least 1');
    return { eps, ms, metric };
  }
  out.dbscan = function (X, o) {
    const { eps, ms, metric } = dbscanParams(o, 'dbscan'), T = table(X, 'dbscan'), n = T.n, W = o && o.weights ? o.weights : null;
    if (W && W.length !== n) throw new Error('dbscan: weights and rows differ in length');
    const S = setRadius(makeIndex(T, metric, metric === 'haversine' ? eps * 1.01 : eps * (1 + 1e-9)), eps), buf = new Int32Array(n), cnt = new Float64Array(n), core = new Uint8Array(n);
    for (let p = 0; p < n; p++) {
      if (W) { const c = radiusScan(S, p, buf); let s = 0; for (let t = 0; t < c; t++) s += W[S.order[buf[t]]]; cnt[p] = s; } else cnt[p] = radiusScan(S, p, null);
      core[p] = cnt[p] >= ms ? 1 : 0;
    }
    const lab = new Int32Array(n).fill(-1), stack = new Int32Array(n); let nc = 0;
    for (let i = 0; i < n; i++) { // clusters in the order of their first core point (row number)
      const p0 = S.rank[i]; if (lab[p0] !== -1 || !core[p0]) continue;
      lab[p0] = nc; let sp = 0; stack[sp++] = p0;
      while (sp) {
        const p = stack[--sp], c = radiusScan(S, p, buf);
        for (let t = 0; t < c; t++) { const q = buf[t]; if (lab[q] === -1) { lab[q] = nc; if (core[q]) stack[sp++] = q; } }
      }
      nc++;
    }
    const labels = new Array(n), isCore = new Array(n), neighbourCounts = new Array(n), sizes = new Array(nc).fill(0); let nCore = 0, nNoise = 0;
    for (let i = 0; i < n; i++) {
      const p = S.rank[i]; labels[i] = lab[p]; isCore[i] = core[p]; neighbourCounts[i] = cnt[p]; if (core[p]) nCore++; if (lab[p] < 0) nNoise++; else sizes[lab[p]]++;
    }
    return { labels, isCore, neighbourCounts, nClusters: nc, noiseShare: nNoise / n, sizes, nCore, nBorder: n - nNoise - nCore, nNoise };
  };

  out.dbscanTrace = function (X, o) {
    const { eps, ms, metric } = dbscanParams(o, 'dbscanTrace'), T = table(X, 'dbscanTrace'), n = T.n;
    if (o && o.weights) throw new Error('dbscanTrace: weights are not supported');
    if (n > 1500) throw new Error('dbscanTrace is for teaching sets of up to 1,500 points (got ' + n + '): use ML.dbscan');
    const S = setRadius(makeIndex(T, metric, metric === 'haversine' ? eps * 1.01 : eps * (1 + 1e-9)), eps), buf = new Int32Array(n);
    const nbr = new Array(n); // neighbour lists in row numbers, ascending, self included
    for (let i = 0; i < n; i++) { const c = radiusScan(S, S.rank[i], buf), L = new Array(c); for (let t = 0; t < c; t++) L[t] = S.order[buf[t]]; L.sort((a, b) => a - b); nbr[i] = L; }
    const events = [], label = new Array(n).fill(-1), visited = new Uint8Array(n), core = new Array(n).fill(0), stamp = new Int32Array(n).fill(-1), from = new Int32Array(n).fill(-1), size = [];
    let nc = 0;
    const visit = (i) => { visited[i] = 1; core[i] = nbr[i].length >= ms ? 1 : 0; events.push({ type: 'visit', point: i, neighbours: nbr[i].slice(), count: nbr[i].length, core: !!core[i] }); };
    for (let i = 0; i < n; i++) {
      if (visited[i]) continue; visit(i);
      if (!core[i]) { events.push({ type: 'noise', point: i }); continue; }
      const cl = nc++; label[i] = cl; size[cl] = 1; events.push({ type: 'start', point: i, cluster: cl, count: nbr[i].length });
      const queue = []; stamp[i] = cl;
      const enqueue = (p) => { for (const q of nbr[p]) if (stamp[q] !== cl) { stamp[q] = cl; from[q] = p; queue.push(q); } };
      enqueue(i);
      for (let qi = 0; qi < queue.length; qi++) {
        const q = queue[qi], f = from[q];
        if (!visited[q]) {
          visit(q); label[q] = cl; size[cl]++;
          events.push({ type: 'add', point: q, cluster: cl, role: core[q] ? 'core' : 'border', from: f, count: nbr[q].length }); if (core[q]) enqueue(q);
        } else if (label[q] === -1) { label[q] = cl; size[cl]++; events.push({ type: 'promote', point: q, cluster: cl, from: f }); }
        else if (label[q] !== cl) events.push({ type: 'skip', point: q, cluster: label[q], from: f });
      }
      events.push({ type: 'endCluster', cluster: cl, size: size[cl] });
    }
    let nn = 0; for (let i = 0; i < n; i++) if (label[i] < 0) nn++;
    return { events, labels: label, isCore: core, neighbourCounts: nbr.map((l) => l.length), neighbours: nbr, nClusters: nc, noiseShare: nn / n };
  };

  out.dbscanDemo = function () {
    const X = [[1, 1], [2, 1], [1, 2], [2, 2], [3, 2], [6, 1], [7, 1], [8, 1], [4, 5], [9, 5], [5, 3], [1, 6]];
    return { X, names: 'ABCDEFGHIJKL'.split(''), n: 12, runs: [
      { eps: 1.1, minSamples: 3, note: 'core A B C D G; border E F H; noise I J K L; clusters {A B C D E} and {F G H}' },
      { eps: 1.5, minSamples: 3, note: 'E becomes core (the diagonal 1.41 is within 1.5); border F H' },
      { eps: 2.0, minSamples: 3, note: 'A to H all core, no border points' },
      { eps: 2.3, minSamples: 3, note: 'chaining: K becomes core and joins the two groups into ONE cluster; I is a border point' },
      { eps: 1.1, minSamples: 4, note: 'only D is core; B C E are border; A is noise although it touches B and C' },
      { eps: 1.1, minSamples: 2, note: 'every point with a neighbour is core; no border points' }] };
  };

  /* ================= k-distance and the knee ================= */
  /** distance of every point to its k-th nearest point (itself the first), in row order */
  out.kDistancePoints = function (X, k, o) {
    const metric = metricOf(o, 'kDistance'), T = table(X, 'kDistance'), n = T.n;
    if (!(k >= 1) || Math.floor(k) !== k) throw new Error('kDistance: k must be a whole number of at least 1'); if (k > n) throw new Error('kDistance: k (' + k + ') is larger than the number of points (' + n + ')');
    // cell size: the median k-distance of a small sample (brute force), but never below a quarter of the typical spacing
    const probe = makeIndex(T, metric, Infinity), m = Math.min(n, 60), tmp = new Float64Array(n), meds = [];
    for (let s = 0; s < m; s++) { const p = Math.floor(s * n / m); for (let q = 0; q < n; q++) tmp[q] = rdist(probe, p, q); meds.push(rdistToDist(probe, selectKth(tmp, n, k - 1))); }
    meds.sort((a, b) => a - b); let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let p = 0; p < n; p++) { if (probe.sx[p] < x0) x0 = probe.sx[p]; if (probe.sx[p] > x1) x1 = probe.sx[p]; if (probe.sy[p] < y0) y0 = probe.sy[p]; if (probe.sy[p] > y1) y1 = probe.sy[p]; }
    const spacing = Math.sqrt(Math.max((x1 - x0) * (y1 - y0), 1e-300) / n), cell = Math.max(meds[m >> 1], 0.25 * spacing, 1e-300);
    const S = n <= 200 ? probe : makeIndex(T, metric, cell), res = new Array(n), best = new Float64Array(k), geo = S.geo, nx = S.nx, ny = S.ny, start = S.start, stopFactor = geo ? 0.99 / (2 * R_EARTH) : 1;
    let cnt = 0, pp = 0;
    const addRange = (a, b) => { // keep the k smallest reduced distances seen so far, ascending, in best
      for (let q = a; q < b; q++) {
        const r = rdist(S, pp, q); if (cnt === k && r >= best[k - 1]) continue;
        let j = cnt < k ? cnt++ : k - 1; while (j > 0 && best[j - 1] > r) { best[j] = best[j - 1]; j--; } best[j] = r;
      }
    };
    for (let p = 0; p < n; p++) {
      cnt = 0; pp = p; const id = S.cellId[p], cx = id % nx, cy = (id - cx) / nx;
      for (let r = 0; ; r++) { // rings of cells around the point's own cell
        const ya = cy - r, yb = cy + r, xa = Math.max(0, cx - r), xb = Math.min(nx - 1, cx + r);
        if (r === 0) addRange(start[id], start[id + 1]);
        else {
          if (ya >= 0) addRange(start[ya * nx + xa], start[ya * nx + xb + 1]);
          if (yb < ny) addRange(start[yb * nx + xa], start[yb * nx + xb + 1]);
          for (let yy = Math.max(ya + 1, 0); yy <= Math.min(yb - 1, ny - 1); yy++) { if (cx - r >= 0) addRange(start[yy * nx + cx - r], start[yy * nx + cx - r + 1]); if (cx + r < nx) addRange(start[yy * nx + cx + r], start[yy * nx + cx + r + 1]); }
        }
        if (cnt === k) { // every point not looked at yet is more than r cells away from p in the projection, so at least r * cell away
          const reach = r * S.cell; if (!(reach < Infinity)) break;
          const bound = geo ? Math.pow(Math.sin(reach * stopFactor), 2) : reach * reach; if (best[k - 1] <= bound) break;
        }
        if (r > nx && r > ny) break;
      }
      res[S.order[p]] = rdistToDist(S, best[k - 1]);
    }
    return res;
  };
  out.kDistance = function (X, k, o) { return out.kDistancePoints(X, k, o).sort((a, b) => a - b); };
  /** share of the values in an ascending array that are <= v (binary search): with a k-distance curve, the share of points that are core for eps = v */
  out.shareBelow = function (sorted, v) {
    let lo = 0, hi = sorted.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (sorted[mid] <= v) lo = mid + 1; else hi = mid; } return sorted.length ? lo / sorted.length : NaN;
  };
  out.kneedle = function (v) {
    const n = v.length; if (!n) throw new Error('kneedle: empty curve'); if (n === 1) return { index: 0, value: v[0], rankQuantile: 0 };
    const v0 = v[0], span = v[n - 1] - v0; if (span === 0) return { index: 0, value: v0, rankQuantile: 0 }; // a flat curve has no knee
    let best = 0, bv = -Infinity;
    for (let i = 0; i < n; i++) { const x = i / (n - 1), y = (v[i] - v0) / span, g = x - y; if (g > bv) { bv = g; best = i; } }
    return { index: best, value: v[best], rankQuantile: best / n };
  };
  /** k-th smallest (0-based k) of a[0..n-1]; reorders a */
  function selectKth(a, n, k) {
    let lo = 0, hi = n - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1, x = a[lo], y = a[mid], z = a[hi], pivot = x < y ? (y < z ? y : (x < z ? z : x)) : (x < z ? x : (y < z ? z : y));
      let i = lo, j = hi;
      while (i <= j) { while (a[i] < pivot) i++; while (a[j] > pivot) j--; if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } }
      if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
    }
    return a[k];
  }

  /* ================= HDBSCAN ================= */
  /** distance function pair (i, j) in original order, in the internal unit (radians for haversine); and the reduced distance for the core pass */
  function metricKit(T, metric) {
    const { A, n, d } = T;
    if (metric === 'haversine') {
      if (d !== 2) throw new Error('haversine needs rows [latitude, longitude]');
      const phi = new Float64Array(n), lam = new Float64Array(n), cphi = new Float64Array(n);
      for (let i = 0; i < n; i++) { phi[i] = A[2 * i] * DEG; lam[i] = A[2 * i + 1] * DEG; cphi[i] = Math.cos(phi[i]); }
      return {
        reduced(i, j) { const s0 = Math.sin(0.5 * (phi[i] - phi[j])), s1 = Math.sin(0.5 * (lam[i] - lam[j])); return s0 * s0 + cphi[i] * cphi[j] * s1 * s1; },
        fromReduced: (r) => 2 * Math.asin(Math.sqrt(r)), scale: R_EARTH,
      };
    }
    return {
      reduced(i, j) { let s = 0; const a = i * d, b = j * d; for (let t = 0; t < d; t++) { const u = A[a + t] - A[b + t]; s += u * u; } return s; },
      fromReduced: Math.sqrt, scale: 1,
    };
  }

  function* hdbscanCore(X, o) {
    o = o || {};
    if (o.clusterSelectionEpsilon != null || o.maxClusterSize != null || o.alpha != null) throw new Error('hdbscan: clusterSelectionEpsilon, maxClusterSize and alpha are not supported (scikit-learn defaults are used)');
    const T = table(X, 'hdbscan'), n = T.n, metric = metricOf(o, 'hdbscan'), mcs = o.minClusterSize == null ? 5 : o.minClusterSize, ms = o.minSamples == null ? mcs : o.minSamples, sel = o.selection || 'eom', single = !!o.allowSingleCluster;
    const cap = o.maxN == null ? out.HDBSCAN_MAX : o.maxN;
    if (n > cap) throw new Error('hdbscan is O(n^2) and capped at ' + cap + ' rows (got ' + n + '): take a random subsample first (for the California block groups use ML.pinnedLabels("geo_sample3000_indices")), or pass {maxN} if you accept the wait');
    if (n < 2) throw new Error('hdbscan needs at least 2 rows');
    if (!(mcs >= 2) || Math.floor(mcs) !== mcs) throw new Error('hdbscan: minClusterSize must be a whole number of at least 2');
    if (!(ms >= 1) || Math.floor(ms) !== ms) throw new Error('hdbscan: minSamples must be a whole number of at least 1');
    if (ms > n) throw new Error('hdbscan: minSamples (' + ms + ') must be at most the number of rows (' + n + ')');
    if (sel !== 'eom' && sel !== 'leaf') throw new Error('hdbscan: selection must be "eom" or "leaf"');
    const kit = metricKit(T, metric), red = kit.reduced, fromRed = kit.fromReduced, scale = kit.scale;
    // ---- core distances: the ms-th smallest distance of every row, the point itself the first (distance 0)
    const core = new Float64Array(n), row = new Float64Array(n), STEP = metric === 'haversine' ? 80000 : 300000; let work = 0;
    const total = 1.5 * n * n;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) row[j] = j === i ? 0 : red(i, j);
      core[i] = fromRed(selectKth(row, n, ms - 1)); work += n; if (work >= STEP) { work = 0; yield Math.min(0.999, (i + 1) * n / total); }
    }
    // ---- Prim's algorithm on the mutual reachability graph (scikit-learn's mst_from_data_matrix, tie rules included)
    const inTree = new Uint8Array(n), minReach = new Float64Array(n).fill(Infinity), src = new Int32Array(n).fill(1), eA = new Int32Array(n - 1), eB = new Int32Array(n - 1), eW = new Float64Array(n - 1);
    let cur = 0, done = n * n;
    for (let i = 0; i < n - 1; i++) {
      inTree[cur] = 1; const cc = core[cur]; let newReach = Number.MAX_VALUE, srcNode = 0, newNode = 0;
      for (let j = 0; j < n; j++) {
        if (inTree[j]) continue;
        const nmr = minReach[j], pd = fromRed(red(cur, j)); let mrd = cc > core[j] ? cc : core[j]; if (pd > mrd) mrd = pd;
        if (mrd < nmr) { minReach[j] = mrd; src[j] = cur; if (mrd < newReach) { newReach = mrd; srcNode = cur; newNode = j; } }
        else if (nmr < newReach) { newReach = nmr; srcNode = src[j]; newNode = j; }
      }
      eA[i] = srcNode; eB[i] = newNode; eW[i] = newReach; cur = newNode; work += n - i; if (work >= STEP) { work = 0; yield Math.min(0.999, (done + i * n - i * i / 2) / total); }
    }
    // ---- single-linkage tree from the sorted edges (stable: equal weights keep Prim's order)
    const ord = new Array(n - 1); for (let i = 0; i < n - 1; i++) ord[i] = i; ord.sort((p, q) => eW[p] - eW[q] || p - q);
    const par = new Int32Array(2 * n - 1).fill(-1), sz = new Int32Array(2 * n - 1), lft = new Int32Array(n - 1), rgt = new Int32Array(n - 1), hgt = new Float64Array(n - 1), csz = new Int32Array(n - 1);
    for (let i = 0; i < n; i++) sz[i] = 1;
    const find = (x) => { let r = x; while (par[r] !== -1) r = par[r]; while (par[x] !== r && par[x] !== -1) { const nx = par[x]; par[x] = r; x = nx; } return r; };
    let next = n;
    for (let i = 0; i < n - 1; i++) {
      const e = ord[i], a = find(eA[e]), b = find(eB[e]); lft[i] = a; rgt[i] = b; hgt[i] = eW[e]; csz[i] = sz[a] + sz[b]; par[a] = next; par[b] = next; sz[next] = sz[a] + sz[b]; next++;
    }
    return finishHdbscan(n, metric, mcs, ms, sel, single, scale, core, ord, eA, eB, eW, lft, rgt, hgt, csz);
  }

  /** everything after the single-linkage tree: condensed tree, stability, selection, labels, probabilities. Distances are in the internal unit (radians) until the end. */
  function finishHdbscan(n, metric, mcs, ms, sel, single, scale, core, ord, eA, eB, eW, lft, rgt, hgt, csz) {
    const root = 2 * (n - 1);
    // ---- condensed tree (scikit-learn's _condense_tree: nodes in breadth-first order, relabelling as it goes)
    const bfs = (start) => { const q = [start]; for (let h = 0; h < q.length; h++) { const v = q[h]; if (v >= n) { q.push(lft[v - n], rgt[v - n]); } } return q; };
    const nodeList = bfs(root), relabel = new Int32Array(root + 1), ignore = new Uint8Array(root + 1), P = [], C = [], L = [], Z = []; let nextLabel = n + 1; relabel[root] = n;
    const sizeOf = (v) => (v >= n ? csz[v - n] : 1);
    const dropAll = (v, parent, lam) => { for (const s of bfs(v)) { if (s < n) { P.push(parent); C.push(s); L.push(lam); Z.push(1); } ignore[s] = 1; } };
    for (const node of nodeList) {
      if (ignore[node] || node < n) continue;
      const left = lft[node - n], right = rgt[node - n], dist = hgt[node - n], lam = dist > 0 ? 1 / dist : Infinity, lc = sizeOf(left), rc = sizeOf(right);
      if (lc >= mcs && rc >= mcs) {
        relabel[left] = nextLabel++; P.push(relabel[node]); C.push(relabel[left]); L.push(lam); Z.push(lc);
        relabel[right] = nextLabel++; P.push(relabel[node]); C.push(relabel[right]); L.push(lam); Z.push(rc);
      } else if (lc < mcs && rc < mcs) { dropAll(left, relabel[node], lam); dropAll(right, relabel[node], lam); }
      else if (lc < mcs) { relabel[right] = relabel[node]; dropAll(left, relabel[node], lam); }
      else { relabel[left] = relabel[node]; dropAll(right, relabel[node], lam); }
    }
    const rows = P.length, nCl = nextLabel - n;
    // ---- stability (scikit-learn's _compute_stability)
    const births = new Float64Array(nextLabel).fill(NaN), stab = new Float64Array(nCl);
    for (let r = 0; r < rows; r++) births[C[r]] = L[r];
    births[n] = 0;
    for (let r = 0; r < rows; r++) stab[P[r] - n] += (L[r] - births[P[r]]) * Z[r];
    // ---- cluster tree: children of every condensed cluster
    const kids = Array.from({ length: nCl }, () => []), parentOf = new Int32Array(nCl).fill(-1), lamMax = new Float64Array(nCl);
    for (let r = 0; r < rows; r++) { if (Z[r] > 1) { kids[P[r] - n].push(C[r]); parentOf[C[r] - n] = P[r]; } if (L[r] > lamMax[P[r] - n]) lamMax[P[r] - n] = L[r]; }
    const stability = Array.from(stab), isCl = new Uint8Array(nCl), subtree = Array.from(stab);
    const firstNode = single ? 0 : 1; // the root is a candidate only with allowSingleCluster
    for (let c = firstNode; c < nCl; c++) isCl[c] = 1;
    const descendants = (c) => { const q = kids[c].slice(); for (let h = 0; h < q.length; h++) for (const k of kids[q[h] - n]) q.push(k); return q; };
    if (sel === 'eom') {
      for (let c = nCl - 1; c >= firstNode; c--) { // children have larger ids than their parents, so they are decided first
        let s = 0; for (const k of kids[c]) s += subtree[k - n]; // the children's (possibly raised) stability: scikit-learn updates its dict in place
        if (s > subtree[c]) { isCl[c] = 0; subtree[c] = s; } // the children together are more stable: this cluster is not selected
        else for (const k of descendants(c)) isCl[k - n] = 0; // this cluster is at least as stable: keep it and drop everything below it
      }
      if (!single && nCl > 1) { let s = 0; for (const k of kids[0]) s += subtree[k - n]; if (s > subtree[0]) subtree[0] = s; } // only for display: the root is never a cluster
    } else {
      const leaves = []; const walk = (c) => { if (!kids[c].length) leaves.push(c); else for (const k of kids[c]) walk(k - n); };
      if (nCl > 1) walk(0); isCl.fill(0); for (const c of leaves) isCl[c] = 1;
    }
    const selected = []; for (let c = 0; c < nCl; c++) if (isCl[c]) selected.push(n + c);
    const labelOfCl = new Int32Array(nCl).fill(-1); selected.forEach((id, k) => { labelOfCl[id - n] = k; });
    // ---- labels and probabilities (scikit-learn's _do_labelling and get_probabilities)
    const labels = new Array(n).fill(-1), prob = new Array(n).fill(0), top = new Int32Array(nCl);
    for (let c = 0; c < nCl; c++) top[c] = isCl[c] ? c : (parentOf[c] >= 0 ? top[parentOf[c] - n] : -1); // the selected cluster that contains cluster c (c itself, or an ancestor), or -1
    const lamPoint = new Float64Array(n).fill(NaN), fromCl = new Int32Array(n).fill(-1);
    for (let r = 0; r < rows; r++) if (C[r] < n) { lamPoint[C[r]] = L[r]; fromCl[C[r]] = P[r] - n; }
    for (let i = 0; i < n; i++) { const t = top[fromCl[i]]; if (t >= 0) labels[i] = labelOfCl[t]; } // a point is in the selected cluster it fell out of (or out of one of its sub-clusters)
    if (single && selected.length === 1 && selected[0] === n) { // the only cluster is the root: a point belongs to it when it left late enough (scikit-learn's rule)
      const thr = lamMax[0]; for (let i = 0; i < n; i++) labels[i] = lamPoint[i] >= thr ? 0 : -1;
    }
    for (let i = 0; i < n; i++) {
      if (labels[i] < 0) continue; const mx = lamMax[selected[labels[i]] - n];
      prob[i] = (mx === 0 || lamPoint[i] === Infinity) ? 1 : Math.min(lamPoint[i], mx) / mx;
    }
    // ---- results in the user's unit
    const dk = (v) => v * scale, lk = (v) => v / scale;
    const linkage = new Array(n - 1), mst = new Array(n - 1);
    for (let i = 0; i < n - 1; i++) { linkage[i] = { a: lft[i], b: rgt[i], height: dk(hgt[i]), size: csz[i] }; mst[i] = { a: eA[ord[i]], b: eB[ord[i]], weight: dk(hgt[i]) }; }
    const condensed = new Array(rows); for (let r = 0; r < rows; r++) condensed[r] = { parent: P[r], child: C[r], lambda: lk(L[r]), childSize: Z[r] };
    const birthOf = new Float64Array(nCl), sizeAt = new Int32Array(nCl); sizeAt[0] = n; for (let r = 0; r < rows; r++) if (Z[r] > 1) { birthOf[C[r] - n] = L[r]; sizeAt[C[r] - n] = Z[r]; }
    const clusters = []; for (let c = 0; c < nCl; c++) clusters.push({ id: n + c, parent: parentOf[c], children: kids[c].slice(), lambdaBirth: lk(birthOf[c]), lambdaDeath: lk(lamMax[c]), size: sizeAt[c], stability: lk(stab[c]), subtreeStability: lk(subtree[c]), selected: !!isCl[c], label: labelOfCl[c] });
    const sizes = new Array(selected.length).fill(0); let nn = 0; for (let i = 0; i < n; i++) { if (labels[i] < 0) nn++; else sizes[labels[i]]++; }
    const maxH = linkage[n - 2].height, tree = { n, linkage: 'mutual-reachability single', merges: linkage, maxHeight: maxH, order: null }; tree.order = ML.hLeafOrder(tree);
    return { n, minClusterSize: mcs, minSamples: ms, selection: sel, metric, unit: metric === 'haversine' ? 'km' : 'data units', labels, probabilities: prob, nClusters: selected.length, noiseShare: nn / n, sizes,
      coreDistances: plain(core).map(dk), mst, linkage, tree, condensed, clusters, stabilities: clusters.map((c) => c.stability), selected };
  }
  out.hdbscanGen = hdbscanCore;
  out.hdbscan = function (X, o) { const g = hdbscanCore(X, o); let r; while (!(r = g.next()).done); return r.value; };

  /** scikit-learn's HDBSCAN.dbscan_clustering: cut the single-linkage tree at `cut` (merges with height < cut) and call clusters below minClusterSize noise */
  out.hdbscanCut = function (res, cut, minClusterSize) {
    const n = res.n, mcs = minClusterSize == null ? res.minClusterSize : minClusterSize, M = res.linkage, data = new Int32Array(2 * n - 1), rank = new Int32Array(2 * n - 1);
    for (let i = 0; i < data.length; i++) data[i] = i;
    const find = (x) => { let r = x; while (data[r] !== r) r = data[r]; while (data[x] !== r) { const nx = data[x]; data[x] = r; x = nx; } return r; };
    const union = (x, y) => { const xr = find(x), yr = find(y); if (rank[xr] < rank[yr]) data[xr] = yr; else if (rank[xr] > rank[yr]) data[yr] = xr; else { data[yr] = xr; rank[xr]++; } };
    for (let i = 0; i < n - 1; i++) if (M[i].height < cut) { union(M[i].a, n + i); union(M[i].b, n + i); }
    const rep = new Int32Array(n), cnt = new Map(); for (let i = 0; i < n; i++) { rep[i] = find(i); cnt.set(rep[i], (cnt.get(rep[i]) || 0) + 1); }
    const ids = Array.from(cnt.keys()).sort((a, b) => a - b), map = new Map(); let k = 0; for (const id of ids) map.set(id, cnt.get(id) < mcs ? -1 : k++);
    return Array.from(rep, (r) => map.get(r));
  };

  /* ================= scores ================= */
  /** rows kept and dense cluster codes; noise (label < 0) is dropped when ignoreNoise, else it is one extra cluster */
  function groups(labels, n, ignoreNoise) {
    const code = new Int32Array(n).fill(-1), map = new Map(), keep = []; let hasNoise = false;
    for (let i = 0; i < n; i++) { const l = labels[i]; if (l < 0 && ignoreNoise) continue; const key = l < 0 ? -1 : l; let c = map.get(key); if (c === undefined) { c = map.size; map.set(key, c); } code[i] = c; keep.push(i); if (l < 0) hasNoise = true; }
    return { code, keep, K: map.size, hasNoise };
  }
  function centroids(T, G) {
    const { A, d } = T, K = G.K, C = new Float64Array(K * d), cnt = new Float64Array(K);
    for (const i of G.keep) { const c = G.code[i]; cnt[c]++; for (let j = 0; j < d; j++) C[c * d + j] += A[i * d + j]; }
    for (let c = 0; c < K; c++) for (let j = 0; j < d; j++) C[c * d + j] /= cnt[c];
    return { C, cnt };
  }
  out.daviesBouldin = function (X, labels, o) {
    const T = table(X, 'daviesBouldin'), { A, d, n } = T; if (labels.length !== n) throw new Error('daviesBouldin: labels and rows differ in length');
    const G = groups(labels, n, o && o.ignoreNoise), K = G.K; if (K < 2) return NaN;
    const { C, cnt } = centroids(T, G), intra = new Float64Array(K);
    for (const i of G.keep) { const c = G.code[i]; let s = 0; for (let j = 0; j < d; j++) { const t = A[i * d + j] - C[c * d + j]; s += t * t; } intra[c] += Math.sqrt(s); }
    for (let c = 0; c < K; c++) intra[c] /= cnt[c];
    const cd = new Float64Array(K * K); let allZeroC = true, allZeroI = true;
    for (let c = 0; c < K; c++) { if (!(Math.abs(intra[c]) <= 1e-8)) allZeroI = false; for (let e = 0; e < K; e++) { let s = 0; for (let j = 0; j < d; j++) { const t = C[c * d + j] - C[e * d + j]; s += t * t; } cd[c * K + e] = Math.sqrt(s); if (!(cd[c * K + e] <= 1e-8)) allZeroC = false; } } // np.allclose(x, 0): |x| <= 1e-8
    if (allZeroI || allZeroC) return 0;
    let tot = 0;
    for (let c = 0; c < K; c++) { let m = -Infinity; for (let e = 0; e < K; e++) { const dist = cd[c * K + e] === 0 ? Infinity : cd[c * K + e], v = (intra[c] + intra[e]) / dist; if (v > m) m = v; } tot += m; }
    return tot / K;
  };
  out.calinskiHarabasz = function (X, labels, o) {
    const T = table(X, 'calinskiHarabasz'), { A, d, n } = T; if (labels.length !== n) throw new Error('calinskiHarabasz: labels and rows differ in length');
    const G = groups(labels, n, o && o.ignoreNoise), K = G.K, N = G.keep.length; if (K < 2) return NaN;
    const mean = new Float64Array(d); for (const i of G.keep) for (let j = 0; j < d; j++) mean[j] += A[i * d + j]; for (let j = 0; j < d; j++) mean[j] /= N;
    const { C, cnt } = centroids(T, G); let extra = 0, intra = 0;
    for (let c = 0; c < K; c++) { let s = 0; for (let j = 0; j < d; j++) { const t = C[c * d + j] - mean[j]; s += t * t; } extra += s * cnt[c]; }
    for (const i of G.keep) { const c = G.code[i]; for (let j = 0; j < d; j++) { const t = A[i * d + j] - C[c * d + j]; intra += t * t; } }
    return intra === 0 ? 1 : extra * (N - K) / (intra * (K - 1));
  };

  /* ================= stability ================= */
  const labelsOf = (r) => (r && !Array.isArray(r) && r.labels ? r.labels : r);
  /** run fitFn(rows, i); when it returns a generator (ML.hdbscanGen, ML.gmmGen) pass its progress on (mapped by `map`) instead of blocking until the fit is done */
  function* runFit(fitFn, rows, i, map) {
    let r = fitFn(rows, i);
    if (r && typeof r.next === 'function' && typeof r[Symbol.iterator] === 'function') { let s; while (!(s = r.next()).done) yield map(Math.min(1, s.value)); r = s.value; }
    return plain(labelsOf(r));
  }
  function pairScores(labs, subs, B, who) {
    const matrix = Array.from({ length: B }, (_, i) => { const r = new Array(B).fill(NaN); r[i] = 1; return r; }), scores = [];
    return { matrix, scores, add(i, j) {
      let a, b;
      if (subs) { // the rows both subsamples contain (both lists are ascending)
        a = []; b = []; const si = subs[i], sj = subs[j]; let p = 0, q = 0;
        while (p < si.length && q < sj.length) { if (si[p] === sj[q]) { a.push(labs[i][p]); b.push(labs[j][q]); p++; q++; } else if (si[p] < sj[q]) p++; else q++; }
      } else { a = labs[i]; b = labs[j]; }
      const v = ML.ari(a, b); matrix[i][j] = v; matrix[j][i] = v; scores.push(v);
    } };
  }
  function summarise(P, labs, B, extra) {
    let s = 0, mn = Infinity, mx = -Infinity; for (const v of P.scores) { s += v; if (v < mn) mn = v; if (v > mx) mx = v; }
    let noise = 0; for (const l of labs) { let c = 0; for (let i = 0; i < l.length; i++) if (l[i] < 0) c++; noise += c / l.length; }
    return Object.assign({ mean: P.scores.length ? s / P.scores.length : NaN, min: mn, max: mx, scores: P.scores, matrix: P.matrix, labels: labs, noiseShare: noise / labs.length, B }, extra);
  }
  out.subsampleStabilityGen = function* (X, fitFn, o) {
    o = o || {}; const B = o.B == null ? 20 : o.B, frac = o.frac == null ? 0.8 : o.frac, n = X.length, m = Math.floor(frac * n), r = ML.rng(o.seed == null ? 0 : o.seed);
    if (B < 2) throw new Error('subsampleStability: B must be at least 2'); if (!(m >= 2 && m <= n)) throw new Error('subsampleStability: frac must leave at least 2 rows');
    const subs = [], labs = [], totalPairs = B * (B - 1) / 2;
    for (let b = 0; b < B; b++) { // partial Fisher-Yates: m distinct rows, then ascending
      const all = Array.from({ length: n }, (_, i) => i); for (let i = 0; i < m; i++) { const j = i + Math.min(n - i - 1, Math.floor(r() * (n - i))); const t = all[i]; all[i] = all[j]; all[j] = t; }
      subs.push(all.slice(0, m).sort((p, q) => p - q));
    }
    for (let b = 0; b < B; b++) {
      const l = yield* runFit(fitFn, subs[b].map((i) => X[i]), b, (f) => 0.9 * (b + f) / B); if (l.length !== m) throw new Error('subsampleStability: fitFn must return one label per row');
      labs.push(l); yield 0.9 * (b + 1) / B;
    }
    const P = pairScores(labs, subs, B); let k = 0;
    for (let i = 0; i < B; i++) for (let j = i + 1; j < B; j++) { P.add(i, j); if (++k % 20 === 0) yield 0.9 + 0.1 * k / totalPairs; }
    return summarise(P, labs, B, { subs, frac, m });
  };
  out.subsampleStability = function (X, fitFn, o) { const g = out.subsampleStabilityGen(X, fitFn, o); let r; while (!(r = g.next()).done); return r.value; };
  out.seedStabilityGen = function* (X, fitFn, o) {
    o = o || {}; const B = o.B == null ? 10 : o.B, s0 = o.seed0 || 0, n = X.length; if (B < 2) throw new Error('seedStability: B must be at least 2');
    const labs = [], totalPairs = B * (B - 1) / 2;
    for (let b = 0; b < B; b++) { const l = yield* runFit(fitFn, X, s0 + b, (f) => 0.9 * (b + f) / B); if (l.length !== n) throw new Error('seedStability: fitFn must return one label per row'); labs.push(l); yield 0.9 * (b + 1) / B; }
    const P = pairScores(labs, null, B); let k = 0;
    for (let i = 0; i < B; i++) for (let j = i + 1; j < B; j++) { P.add(i, j); if (++k % 20 === 0) yield 0.9 + 0.1 * k / totalPairs; }
    return summarise(P, labs, B, { frac: 1, m: n });
  };
  out.seedStability = function (X, fitFn, o) { const g = out.seedStabilityGen(X, fitFn, o); let r; while (!(r = g.next()).done); return r.value; };

  /** adjusted Rand index with every noise point (label < 0, in either labeling) as a group of its own: noise is "not clustered", not a cluster. ML.ari counts the label -1 as ONE group,
   *  which is too kind: a clustering that calls a whole true group noise keeps all the pairs of that group together and still scores well. */
  out.ariNoiseApart = function (a, b) {
    let u = 1e9; const fix = (l) => Array.from(l, (v) => (v < 0 ? u++ : v)); return ML.ari(fix(a), fix(b));
  };

  /* ================= small helpers for maps and hubs ================= */
  out.topClusters = function (labels, m) {
    const c = new Map(); for (let i = 0; i < labels.length; i++) if (labels[i] >= 0) c.set(labels[i], (c.get(labels[i]) || 0) + 1);
    return Array.from(c, ([cluster, size]) => ({ cluster, size })).sort((a, b) => b.size - a.size || a.cluster - b.cluster).slice(0, m == null ? 5 : m);
  };
  out.clusterExtent = function (xy, labels, cluster) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, n = 0;
    for (let i = 0; i < xy.length; i++) if (labels[i] === cluster) { n++; const x = xy[i][0], y = xy[i][1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    return n ? { n, x0, x1, y0, y1, width: x1 - x0, height: y1 - y0 } : { n: 0, x0: NaN, x1: NaN, y0: NaN, y1: NaN, width: NaN, height: NaN };
  };
  out.hubShares = function (xy, centers, o) {
    o = o || {}; const th = o.thresholds || [25, 50], n = xy.length, dist = new Array(n), w = o.weights || null, lab = o.labels || null; let wt = 0; if (w) for (let i = 0; i < n; i++) wt += w[i];
    const over = new Array(th.length).fill(0), overW = new Array(th.length).fill(0);
    for (let i = 0; i < n; i++) {
      let d2;
      if (lab) { const c = centers[lab[i]]; d2 = (xy[i][0] - c[0]) ** 2 + (xy[i][1] - c[1]) ** 2; } else { d2 = Infinity; for (const c of centers) { const t = (xy[i][0] - c[0]) ** 2 + (xy[i][1] - c[1]) ** 2; if (t < d2) d2 = t; } }
      dist[i] = Math.sqrt(d2); for (let t = 0; t < th.length; t++) if (dist[i] > th[t]) { over[t]++; if (w) overW[t] += w[i]; }
    }
    return { dist, thresholds: th.slice(), share: over.map((v) => v / n), shareWeighted: w ? overW.map((v) => v / wt) : null };
  };

  /** exact extents of one cluster in km, all by great-circle geometry (never from the km plane): north-south = latitude range x 111.195 km per degree, east-west = longitude range measured along the cluster's
   *  mean latitude, longest = the largest great-circle distance between two of its points (exact: a pair filter in a local plane, then the haversine formula) */
  out.clusterExtentKm = function (latlon, labels, cluster) {
    const idx = []; for (let i = 0; i < latlon.length; i++) if (labels[i] === cluster) idx.push(i);
    const m = idx.length; if (!m) return { n: 0, latMin: NaN, latMax: NaN, lonMin: NaN, lonMax: NaN, meanLat: NaN, northSouthKm: NaN, eastWestKm: NaN, longestKm: NaN, longestPair: null };
    let la0 = Infinity, la1 = -Infinity, lo0 = Infinity, lo1 = -Infinity, sla = 0; const phi = new Float64Array(m), lam = new Float64Array(m), cph = new Float64Array(m);
    idx.forEach((i, t) => { const la = latlon[i][0], lo = latlon[i][1]; if (la < la0) la0 = la; if (la > la1) la1 = la; if (lo < lo0) lo0 = lo; if (lo > lo1) lo1 = lo; sla += la; phi[t] = la * DEG; lam[t] = lo * DEG; cph[t] = Math.cos(phi[t]); });
    const meanLat = sla / m, exact = (a, b) => { const s0 = Math.sin(0.5 * (phi[a] - phi[b])), s1 = Math.sin(0.5 * (lam[a] - lam[b])); return 2 * Math.asin(Math.sqrt(s0 * s0 + cph[a] * cph[b] * s1 * s1)) * R_EARTH; };
    const proj = (a, b) => { const dy = phi[a] - phi[b], dx = 0.5 * (cph[a] + cph[b]) * (lam[a] - lam[b]); return Math.sqrt(dx * dx + dy * dy) * R_EARTH; };
    // start from a good pair (the point farthest from the first one, then the point farthest from that), then keep only pairs that could beat it (the local plane is within 1% of the sphere at these distances; the filter allows 3%)
    let a = 0, best = -1; for (let t = 1; t < m; t++) { const d = proj(0, t); if (d > best) { best = d; a = t; } } let b = a; best = -1; for (let t = 0; t < m; t++) { const d = proj(a, t); if (d > best) { best = d; b = t; } }
    let pair = [a, b]; best = exact(a, b);
    for (let i = 0; i < m; i++) for (let j = i + 1; j < m; j++) { if (proj(i, j) < 0.97 * best) continue; const d = exact(i, j); if (d > best) { best = d; pair = [i, j]; } }
    return { n: m, latMin: la0, latMax: la1, lonMin: lo0, lonMax: lo1, meanLat, northSouthKm: (la1 - la0) * DEG * R_EARTH, eastWestKm: (lo1 - lo0) * DEG * R_EARTH * Math.cos(meanLat * DEG), longestKm: best, longestPair: [idx[pair[0]], idx[pair[1]]] };
  };
  /** the hub of every K-means cluster on the sphere (the normalised mean of its block groups' unit vectors, the "spherical centroid") and the GREAT-CIRCLE distance of every block group to its own hub */
  out.hubSharesGeo = function (latlon, labels, o) {
    o = o || {}; const th = o.thresholds || [25, 50], n = latlon.length, K = Math.max(...labels) + 1, w = o.weights || null, sum = Array.from({ length: K }, () => [0, 0, 0]);
    for (let i = 0; i < n; i++) { const la = latlon[i][0] * DEG, lo = latlon[i][1] * DEG, c = Math.cos(la), s = sum[labels[i]]; s[0] += c * Math.cos(lo); s[1] += c * Math.sin(lo); s[2] += Math.sin(la); }
    const hubs = sum.map((s) => { const r = Math.hypot(s[0], s[1], s[2]); return r > 0 ? [Math.asin(s[2] / r) / DEG, Math.atan2(s[1], s[0]) / DEG] : [NaN, NaN]; });
    const dist = new Array(n), over = th.map(() => 0), overW = th.map(() => 0); let wt = 0;
    for (let i = 0; i < n; i++) { const h = hubs[labels[i]]; dist[i] = out.haversineKm(latlon[i][0], latlon[i][1], h[0], h[1]); if (w) wt += w[i]; th.forEach((t, j) => { if (dist[i] > t) { over[j]++; if (w) overW[j] += w[i]; } }); }
    return { dist, hubs, thresholds: th.slice(), share: over.map((v) => v / n), shareWeighted: w ? overW.map((v) => v / wt) : null };
  };

  /* ================= toy data ================= */
  /** shuffle labelled rows [{p, y}] and split */
  function finish(rows, r) { r.shuffle(rows); return { X: rows.map((e) => e.p), y: rows.map((e) => e.y) }; }
  /** n points uniform in the box [x0, x1] x [y0, y1], label -1 */
  function uniformNoise(m, box, r) { const rows = []; for (let i = 0; i < m; i++) rows.push({ p: [box[0] + (box[1] - box[0]) * r(), box[2] + (box[3] - box[2]) * r()], y: -1 }); return rows; }
  out.toyVaryingDensity = function (n, seed, o) {
    n = n || 450; o = o || {}; const r = rngSeed(seed), share = o.noiseShare == null ? 0.07 : o.noiseShare, nNoise = Math.round(n * share), rest = n - nNoise;
    const w = [0.2, 0.28], cn = [Math.round(rest * w[0]), Math.round(rest * w[1]), 0]; cn[2] = rest - cn[0] - cn[1];
    // uniform in a disc (centre x, centre y, radius) plus a little jitter: tight (about 670 points per unit area), medium (150) and wide (8); the noise has 0.4 per unit area
    const spec = [[-3.3, 2.7, 0.2], [-2.3, 2.7, 0.5], [1.4, -1.4, 3.0]], rows = [];
    spec.forEach((s, k) => { for (let i = 0; i < cn[k]; i++) { const rad = s[2] * Math.sqrt(r()), th = 2 * Math.PI * r(); rows.push({ p: [s[0] + rad * Math.cos(th) + 0.02 * r.normal(), s[1] + rad * Math.sin(th) + 0.02 * r.normal()], y: k }); } });
    return finish(rows.concat(uniformNoise(nNoise, [-4.5, 4.5, -4.5, 4.5], r)), r);
  };
  out.toyRings = function (n, seed, o) {
    n = n || 300; o = o || {}; const r = rngSeed(seed), sd = o.noise == null ? 0.07 : o.noise, R0 = 3.0, R1 = 1.2, nOut = Math.round(n * R0 / (R0 + R1)), rows = [];
    [[R0, nOut, 0], [R1, n - nOut, 1]].forEach(([rad, m, k]) => { const ph = 2 * Math.PI * r(); for (let i = 0; i < m; i++) { const t = ph + 2 * Math.PI * i / m; rows.push({ p: [rad * Math.cos(t) + sd * r.normal(), rad * Math.sin(t) + sd * r.normal()], y: k }); } }); // equal spacing along both rings
    return finish(rows, r);
  };
  out.toyNoisyMoons = function (n, seed, o) {
    n = n || 300; o = o || {}; const r = rngSeed(seed), nNoise = Math.round(n * (o.noiseShare == null ? 0.1 : o.noiseShare)), m = ML.toyMoons(n - nNoise, r, { noise: o.noise });
    const rows = m.X.map((p, i) => ({ p, y: m.y[i] })); return finish(rows.concat(uniformNoise(nNoise, [-3.5, 3.5, -2.3, 2.3], r)), r);
  };
  out.toyBlobsNoise = function (n, seed, o) {
    n = n || 300; o = o || {}; const r = rngSeed(seed), nNoise = Math.round(n * (o.noiseShare == null ? 0.1 : o.noiseShare)), b = ML.toyBlobs(n - nNoise, r, { k: o.k || 3, sd: o.sd == null ? 0.55 : o.sd });
    const rows = b.X.map((p, i) => ({ p, y: b.y[i] })); return finish(rows.concat(uniformNoise(nNoise, [-4.3, 4.3, -4.3, 4.3], r)), r);
  };

  /* ================= geography ================= */
  out.haversineKm = function (lat1, lon1, lat2, lon2) {
    const p1 = lat1 * DEG, p2 = lat2 * DEG, s0 = Math.sin(0.5 * (p1 - p2)), s1 = Math.sin(0.5 * (lon1 * DEG - lon2 * DEG)); return 2 * Math.asin(Math.sqrt(s0 * s0 + Math.cos(p1) * Math.cos(p2) * s1 * s1)) * R_EARTH;
  };
  out.toKm = function (lat, lon, o) {
    o = o || {}; const n = lat.length; if (lon.length !== n) throw new Error('toKm: lat and lon differ in length');
    let mlon = 0, mlat = 0; for (let i = 0; i < n; i++) { mlon += lon[i]; mlat += lat[i]; } mlon /= n; mlat /= n;
    const c = o.centre || [mlon, mlat], kx = 111.32 * Math.cos((o.lat0 == null ? 37 : o.lat0) * Math.PI / 180), ky = 110.57, X = new Array(n);
    for (let i = 0; i < n; i++) X[i] = [(lon[i] - c[0]) * kx, (lat[i] - c[1]) * ky]; return X;
  };
  let calCache = null, calLatLon = null, calKm = null;
  out.california = function () {
    if (calCache) return calCache;
    const g = globalObj(); let C = g.CALIFORNIA; if (!C && typeof module === 'object' && typeof require === 'function') C = require('./data/california.js');
    if (!C) throw new Error('ML.california(): assets/data/california.js is not loaded (add "california" to the page libs)');
    const n = C.n, lon = new Array(n), lat = new Array(n), hh = new Array(n), pop = new Array(n);
    for (let i = 0; i < n; i++) { lon[i] = C.lonE2[i] / 100; lat[i] = C.latE2[i] / 100; hh[i] = C.households[i]; pop[i] = C.population[i]; }
    return (calCache = { n, lon, lat, households: hh, population: pop });
  };
  out.californiaLatLon = function () { if (!calLatLon) { const c = out.california(); calLatLon = c.lat.map((v, i) => [v, c.lon[i]]); } return calLatLon; };
  out.californiaKm = function () { if (!calKm) { const c = out.california(); calKm = out.toKm(c.lat, c.lon); } return calKm; };

  out.PINNED_NAMES = ['geo_dbscan_eps2_ms10', 'geo_dbscan_eps3_ms10', 'geo_dbscan_eps5_ms10', 'geo_dbscan_eps10_ms10', 'geo_hdbscan_mcs30_eom', 'geo_hdbscan_mcs100_eom', 'geo_hdbscan_mcs300_eom', 'geo_sample3000_indices',
    'retail_K-means_K5', 'retail_GMM_K5', 'retail_Ward_K5', 'retail_HDBSCAN_min_cluster_size100', 'retail_HDBSCAN_min_cluster_size300'];
  const pinnedCache = {};
  function b64bytes(s) {
    if (typeof atob === 'function') { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; }
    return Uint8Array.from(Buffer.from(s, 'base64'));
  }
  out.pinnedLabels = function (name) {
    if (!pinnedCache[name]) {
      const g = globalObj(); let P = g.PINNED9; if (!P && typeof module === 'object' && typeof require === 'function') P = require('./data/pinned9.js');
      if (!P) throw new Error('ML.pinnedLabels(): assets/data/pinned9.js is not loaded (add "pinned9" to the page libs)');
      const e = P.arrays[name]; if (!e) throw new Error('pinnedLabels: unknown name "' + name + '" (see ML.PINNED_NAMES)');
      const u = b64bytes(e.b64), res = new Int32Array(e.n); let p = 0;
      const varint = () => { let v = 0, m = 1, b; do { b = u[p++]; v += (b & 127) * m; m *= 128; } while (b & 128); return v; };
      if (e.kind === 'delta') { let prev = 0; for (let i = 0; i < e.n; i++) { const z = varint(); prev += z % 2 ? -(z + 1) / 2 : z / 2; res[i] = prev; } }
      else { let i = 0; while (i < e.n) { const v = varint() - 1, run = varint(); for (let t = 0; t < run; t++) res[i++] = v; } }
      pinnedCache[name] = res;
    }
    return Array.from(pinnedCache[name]);
  };
  /** the K-means hubs of the class run (K = 5, 10, 20): centres in km on the ML.californiaKm plane (scikit-learn, 10 starts, random_state 0). A fresh ML.kmeans fit lands on other local optima. */
  out.pinnedHubs = function (K) {
    const g = globalObj(); let P = g.PINNED9; if (!P && typeof module === 'object' && typeof require === 'function') P = require('./data/pinned9.js');
    if (!P || !P.hubs) throw new Error('ML.pinnedHubs(): assets/data/pinned9.js is not loaded (add "pinned9" to the page libs)');
    if (!P.hubs[K]) throw new Error('pinnedHubs: K must be 5, 10 or 20'); return P.hubs[K].map((c) => c.slice());
  };
  return out;
});
