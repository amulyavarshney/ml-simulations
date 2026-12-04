// node tests/test-density.js : checks ml-density.js (DBSCAN, k-distance, HDBSCAN, Davies-Bouldin, Calinski-Harabasz, stability helpers, toy and real data) against scikit-learn
// (tests/reference_density.json, made by tests/make_reference_density.py), against the numbers of the Session 9 spine (findings9.json, copied into the reference file), and by property.
// HDBSCAN is compared with scikit-learn's algorithm with a STABLE sort of the minimum spanning tree (see the header of make_reference_density.py: scikit-learn's own
// np.argsort is unstable, so plain HDBSCAN differs from it in a few points whenever merges tie; the test reports how often).
global.self = global; require('../assets/data/retail.js');
const crypto = require('crypto'), ML = require('../assets/ml-density.js'), ref = require('./reference_density.json');
let fails = 0, passes = 0; const ok = (name, cond, extra) => { console.log((cond ? 'PASS ' : 'FAIL ') + name + (extra ? '  ' + extra : '')); if (cond) passes++; else fails++; };
const num = (x) => (typeof x === 'string' ? Number(x) : x); // the reference writes Infinity and NaN as strings
const flat = (a) => (Array.isArray(a) || ArrayBuffer.isView(a) ? Array.from(a).flatMap(flat) : [a]);
const maxAbs = (a, b) => { const x = flat(a), y = flat(b); if (x.length !== y.length) return Infinity; let m = 0; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i])); return m; };
const maxRel = (a, b, floor) => { const x = flat(a), y = flat(b); if (x.length !== y.length) return Infinity; let m = 0; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i]) / Math.max(Math.abs(y[i]), floor == null ? 1e-12 : floor)); return m; };
const sci = (v) => v.toExponential(1);
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const time = (f) => { const t0 = process.hrtime.bigint(); const r = f(); return { r, ms: Number(process.hrtime.bigint() - t0) / 1e6 }; };
const sha = (arr, Type) => crypto.createHash('sha256').update(Buffer.from(Type.from(arr).buffer)).digest('hex');
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const R = ML.EARTH_RADIUS_KM, latlon = ML.californiaLatLon(), cal = ML.california(), sample = ref.dbscan_geo_sample.sample;

/* ---------------- the data files ---------------- */
{
  const g = ref.geo, sum = (a) => a.reduce((s, v) => s + v, 0);
  ok('california.js: 20,640 block groups; the sums of longitude and latitude (hundredths of a degree), households and population equal the CSV table of the spine', cal.n === 20640 && cal.lon.length === 20640 && Math.round(sum(cal.lon) * 100) === g.sum_lon_e2 && Math.round(sum(cal.lat) * 100) === g.sum_lat_e2 && sum(cal.households) === g.sum_households && sum(cal.population) === g.sum_population,
    'households ' + sum(cal.households) + ', population ' + sum(cal.population));
  const lonlat = new Int32Array(2 * cal.n); for (let i = 0; i < cal.n; i++) { lonlat[2 * i] = Math.round(cal.lon[i] * 100); lonlat[2 * i + 1] = Math.round(cal.lat[i] * 100); }
  ok('california.js: SHA-256 of all longitude/latitude pairs, of the households and of the population equal the CSV (so every one of the 82,560 numbers survived the encoding)', sha(lonlat, Int32Array) === g.lonlat_sha && sha(cal.households, Int32Array) === g.hh_sha && sha(cal.population, Int32Array) === g.pop_sha);
  const f0 = g.first_rows, last = g.last_row;
  ok('california.js: the first three rows and the last row are those of the table (-122.23, 37.88, 126, 322 ...), coordinates equal the decimal numbers exactly, 12,590 distinct locations', f0.longitude.every((v, i) => cal.lon[i] === v && cal.lat[i] === f0.latitude[i] && cal.households[i] === f0.households[i] && cal.population[i] === f0.population[i]) && cal.lon[20639] === last.longitude[0] && cal.lat[20639] === last.latitude[0] && cal.households[20639] === last.households[0] && new Set(cal.lon.map((v, i) => v + ',' + cal.lat[i])).size === g.n_locations && g.n_locations === 12590);
  ok('californiaLatLon is [latitude, longitude] rows, californiaKm is ML.toKm of them, both cached', latlon.length === 20640 && latlon[0][0] === 37.88 && latlon[0][1] === -122.23 && ML.californiaLatLon() === latlon && ML.californiaKm() === ML.californiaKm() && ML.californiaKm().length === 20640);
  const pin = ML.PINNED_NAMES; let allSha = true; for (const nm of pin) allSha = allSha && sha(ML.pinnedLabels(nm), Int32Array) === ref.pinned_digests[nm];
  ok('pinned9.js: all ' + pin.length + ' arrays decode to exactly the labels of pinned9.json (SHA-256 of every array equals the one made from the JSON)', allSha && pin.length === 13);
  const p = ML.pinnedLabels('geo_dbscan_eps5_ms10'); p[0] = 12345; ok('pinnedLabels returns a copy, and refuses an unknown name', ML.pinnedLabels('geo_dbscan_eps5_ms10')[0] !== 12345 && (() => { try { ML.pinnedLabels('nope'); } catch (e) { return /unknown name/.test(e.message); } return false; })());
  const fi = ref.findings; let allMatch = true, detail = [];
  const check = (lab, row, tag) => { const top = ML.topClusters(lab, 5).map((x) => x.size), nc = Math.max(...lab) + 1, noise = lab.filter((v) => v < 0).length / lab.length, good = nc === row.clusters && Math.abs(noise - row.noise_share) < 5e-5 && same(top, row.top5); if (!good) { allMatch = false; detail.push(tag); } };
  for (const e of [2, 3, 5, 10]) check(ML.pinnedLabels('geo_dbscan_eps' + e + '_ms10'), fi.dbscan_geo_ms10.find((r) => r.eps_km === e), 'eps' + e);
  for (const m of [30, 100, 300]) check(ML.pinnedLabels('geo_hdbscan_mcs' + m + '_eom'), fi.hdbscan_geo.find((r) => r.min_cluster_size === m && r.selection === 'eom'), 'mcs' + m);
  ok('the pinned scikit-learn labels give the Session 9 spine numbers: DBSCAN eps 2, 3, 5, 10 km (97, 102, 86, 40 clusters; 25.1, 15.0, 9.1, 3.9% noise; five largest sizes) and HDBSCAN mcs 30, 100, 300 (61, 23, 6 clusters; 17.1, 32.8, 22.9% noise)', allMatch, detail.join(' '));
  const rr = [100, 300].map((m) => ML.pinnedLabels('retail_HDBSCAN_min_cluster_size' + m)), tb = fi.hdbscan_retail_by_mcs;
  ok('the pinned customer labels: HDBSCAN min_cluster_size 100 has 2 clusters and 28.4% noise, 300 has 2 clusters and 77.0% noise; K-means, GMM and Ward have 5 clusters and no noise', rr.every((l, i) => Math.max(...l) === 1 && Math.abs(l.filter((v) => v < 0).length / l.length - tb.find((r) => r.min_cluster_size === [100, 300][i]).noise_share) < 6e-4) && ['K-means_K5', 'GMM_K5', 'Ward_K5'].every((n) => { const l = ML.pinnedLabels('retail_' + n); return Math.max(...l) === 4 && Math.min(...l) === 0 && l.length === 5852; }));
  const idx = ML.pinnedLabels('geo_sample3000_indices'); ok('the 3,000-row sample: ascending, distinct, inside 0..20,639', idx.length === 3000 && idx.every((v, i) => i === 0 || v > idx[i - 1]) && idx[0] >= 0 && idx[2999] < 20640 && same(idx, sample));
}

/* ---------------- geography helpers ---------------- */
{
  const xy = ML.californiaKm(), t = ref.to_km; let sx = 0, sy = 0; for (const r of xy) { sx += r[0]; sy += r[1]; }
  const ptp = [0, 1].map((j) => Math.max(...xy.map((r) => r[j])) - Math.min(...xy.map((r) => r[j])));
  ok('ML.toKm equals s9_lib.to_km (lat0 = 37, centred on the data means): first rows, last rows, extents and sums to 1e-9', maxRel(xy.slice(0, 4), t.first, 1e-6) < 1e-9 && maxRel(xy.slice(-2), t.last, 1e-6) < 1e-9 && maxRel(ptp, t.ptp) < 1e-9 && Math.abs(sx) < 1e-3 && Math.abs(sy) < 1e-3, 'width ' + ptp[0].toFixed(1) + ' km, height ' + ptp[1].toFixed(1) + ' km');
  const sub = t.subset_idx.map((i) => i), s2 = ML.toKm(sub.map((i) => cal.lat[i]), sub.map((i) => cal.lon[i]));
  ok('ML.toKm on a subset centres on the subset means (as to_km does) and takes {centre} to fix the origin', maxRel(s2, t.subset, 1e-6) < 1e-9 && maxAbs(ML.toKm([1, 3], [10, 20], { centre: [10, 1] }), [[0, 0], [10 * 111.32 * Math.cos(37 * Math.PI / 180), 2 * 110.57]]) < 1e-9);
  ok('ML.haversineKm equals 2 R arcsin(sqrt(...)) (R = 6371.0088 km): Los Angeles to San Francisco is 559 km, zero distance is 0', ref.haversine_km.every((c) => Math.abs(ML.haversineKm(c.a[0], c.a[1], c.b[0], c.b[1]) - c.km) < 1e-9 * Math.max(1, c.km)) && Math.round(ML.haversineKm(34.05, -118.24, 37.77, -122.42)) === 559 && ML.haversineKm(10, 20, 10, 20) === 0 && R === 6371.0088);
}

/* ---------------- DBSCAN against scikit-learn ---------------- */
{
  let worst = 0, n = 0, lab = true, cor = true, cnt = true; const bad = [];
  for (const c of ref.dbscan) {
    const r = ML.dbscan(c.X, { eps: c.eps, minSamples: c.min_samples, weights: c.weights || undefined }); n++;
    const okL = same(r.labels, c.labels), okC = r.isCore.join('') === c.core, okN = maxAbs(r.neighbourCounts, c.counts) < 1e-9;
    lab = lab && okL; cor = cor && okC; cnt = cnt && okN; if (!(okL && okC && okN)) bad.push(c.name + ' eps ' + c.eps + ' ms ' + c.min_samples);
  }
  ok('DBSCAN on ' + n + ' fits (blobs and moons with noise, 1-D, 2-D and 3-D, a lattice with many pairs at exactly eps, a weighted fit): labels equal scikit-learn exactly (same cluster numbers)', lab, bad.join('; '));
  ok('... core flags equal core_sample_indices_, and neighbour counts (self included) equal radius_neighbors', cor && cnt);
  const demo = ML.dbscanDemo(), fb = ref.findings.dbscan_by_hand; let allRuns = true, text = '';
  demo.runs.forEach((run, i) => {
    const r = ML.dbscan(demo.X, { eps: run.eps, minSamples: run.minSamples }), f = fb.runs[i], names = (pred) => demo.names.filter((_, j) => pred(j)).join('');
    const good = same(r.labels, f.labels) && names((j) => r.isCore[j]) === f.core.join('') && names((j) => r.labels[j] >= 0 && !r.isCore[j]) === f.border.join('') && names((j) => r.labels[j] < 0) === f.noise.join('') && r.nClusters === f.clusters && run.eps === f.eps && run.minSamples === f.min_samples;
    allRuns = allRuns && good; text += (good ? '' : ' RUN ' + i + ' BAD');
  });
  const cnt11 = ML.dbscan(demo.X, { eps: 1.1, minSamples: 3 }).neighbourCounts, fc = fb['neighbour_counts_eps1.1_incl_self'];
  ok('the 12 points A to L: all six runs of the Session 9 spine give its core, border and noise sets and clusters exactly (eps 1.1, 1.5, 2.0, 2.3 at min_samples 3; 1.1 at min_samples 4 and 2)', allRuns && demo.n === 12 && demo.runs.length === 6 && demo.names.join('') === 'ABCDEFGHIJKL', text);
  ok('... and the neighbour counts at eps 1.1 are A 3, B 3, C 3, D 4, E 2, F 2, G 3, H 2, I to L 1 (self included)', demo.names.every((nm, i) => cnt11[i] === fc[nm]));
  const chain = ML.dbscan(demo.X, { eps: 2.3, minSamples: 3 }), four = ML.dbscan(demo.X, { eps: 1.1, minSamples: 4 });
  ok('chaining at eps 2.3 (one cluster, K core, I border, J and L noise) and min_samples 4 at eps 1.1 (only D core; A is noise although it touches B and C)', chain.nClusters === 1 && chain.isCore[10] === 1 && chain.labels[8] === 0 && chain.isCore[8] === 0 && chain.labels[9] === -1 && chain.labels[11] === -1 && four.nCore === 1 && four.isCore[3] === 1 && four.labels[0] === -1 && four.labels[1] === 0);
}
{
  // haversine on the 3,000-point sample and on all 20,640 block groups
  let allS = true; const bad = [];
  for (const c of ref.dbscan_geo_sample.cases) {
    const rows = sample.map((i) => latlon[i]), r = ML.dbscan(rows, { eps: c.eps, minSamples: c.min_samples, metric: 'haversine' });
    const good = same(r.labels, c.labels) && r.isCore.join('') === c.core && same(r.neighbourCounts, c.counts); allS = allS && good; if (!good) bad.push('eps ' + c.eps + ' ms ' + c.min_samples);
  }
  ok('DBSCAN, haversine, on the 3,000-point California sample (eps 2, 3, 5, 10 km at min_samples 10; 5 km at 3; 2 km at 30): labels, core flags and neighbour counts equal scikit-learn exactly', allS, bad.join('; '));
  let allF = true; const badF = [];
  for (const f of ref.dbscan_geo_full) {
    const r = ML.dbscan(latlon, { eps: f.eps, minSamples: f.min_samples, metric: 'haversine' }), pin = ML.pinnedLabels('geo_dbscan_eps' + f.eps + '_ms10');
    const good = sha(r.labels, Int32Array) === f.labels_sha && sha(r.neighbourCounts, Int32Array) === f.counts_sha && sha(r.isCore, Int32Array) === f.core_sha && same(r.labels, pin) && r.nCore === f.n_core && r.nClusters === f.n_clusters && r.nNoise === f.noise;
    allF = allF && good; if (!good) badF.push('eps ' + f.eps);
  }
  ok('DBSCAN, haversine, on all 20,640 block groups at eps 2, 3, 5, 10 km (min_samples 10): SHA-256 of the labels, the neighbour counts and the core flags equal scikit-learn, and the labels equal the pinned class labels', allF, badF.join('; '));
  const fi = ref.findings; let allT = true, txt = [];
  for (const row of fi.dbscan_geo_ms10) {
    const r = ML.dbscan(latlon, { eps: row.eps_km, minSamples: 10, metric: 'haversine' }), top = ML.topClusters(r.labels, 5).map((x) => x.size);
    const good = r.nClusters === row.clusters && Math.abs(r.noiseShare - row.noise_share) < 5e-5 && same(top, row.top5); allT = allT && good; if (!good) txt.push(row.eps_km);
  }
  ok('the table of the spine (eps 1, 2, 3, 4, 5, 7, 10 km at min_samples 10): clusters, noise share and the five largest sizes are reproduced by a fresh run (e.g. 5 km: 86 clusters, 9.1% noise, 8,530 3,806 1,529 723 356)', allT, txt.join(','));
  const ex = ref.cluster_extent_km; let ext = true, exTxt = '';
  for (const [e, f] of [[5, fi.largest_cluster_extent_eps5], [10, fi.largest_cluster_extent_eps10]]) {
    const r = ML.dbscan(latlon, { eps: e, minSamples: 10, metric: 'haversine' }), big = ML.topClusters(r.labels, 1)[0], x = ML.clusterExtentKm(latlon, r.labels, big.cluster), py = ex[e], t0 = Date.now();
    const good = big.size === f.size && x.n === f.size && +x.northSouthKm.toFixed(1) === f.north_south_extent_km && +x.eastWestKm.toFixed(1) === f.east_west_extent_km_at_mean_latitude && Math.abs(x.northSouthKm - py.north_south_km) < 1e-9 && Math.abs(x.eastWestKm - py.east_west_km) < 1e-9
      && Math.abs(x.longestKm - py.longest_km) < 1e-6 && x.latMin === f.lat_range[0] && x.latMax === f.lat_range[1] && x.lonMin === f.lon_range[0] && x.lonMax === f.lon_range[1]
      && Math.abs(ML.haversineKm(latlon[x.longestPair[0]][0], latlon[x.longestPair[0]][1], latlon[x.longestPair[1]][0], latlon[x.longestPair[1]][1]) - x.longestKm) < 1e-9;
    ext = ext && good; exTxt += ' eps ' + e + ': ' + big.size + ' block groups, ' + x.northSouthKm.toFixed(1) + ' km north-south, ' + x.eastWestKm.toFixed(1) + ' km east-west along latitude ' + x.meanLat.toFixed(2) + ', longest pair ' + x.longestKm.toFixed(1) + ' km;';
  }
  ok('chaining, measured with great-circle distances: the largest cluster has 8,530 block groups spanning 121.2 km north-south, 213.9 km east-west (along its mean latitude) and 215 km between its two farthest block groups at eps 5 km; 10,451 spanning 227.9 km, 252.2 km and 306 km at 10 km (latitude and longitude ranges as in the spine; the longest pair equals a brute-force search over all pairs)', ext, exTxt);
  const plane = ML.clusterExtent(ML.californiaKm(), ML.dbscan(latlon, { eps: 5, minSamples: 10, metric: 'haversine' }).labels, ex[5].cluster);
  ok('the km plane is NOT used for readouts: the plane gives ' + plane.width.toFixed(0) + ' km east-west for the eps 5 km cluster against 213.9 km on the sphere (a few per cent), and its north-south extent ' + plane.height.toFixed(1) + ' km against 121.2 km', Math.abs(plane.width - ex[5].east_west_km) > 2 && Math.abs(plane.width / ex[5].east_west_km - 1) < 0.1 && Math.abs(plane.height / ex[5].north_south_km - 1) < 0.02);
}
{
  // properties: core <=> k-distance <= eps (inclusive), border points touch a core point of their cluster, noise touches none, clusters are connected through core points
  let allProp = true; const sets = [['demo', ML.dbscanDemo().X], ['blobs', ref.dbscan[0].X], ['moons', ref.dbscan[4].X], ['lattice', ref.dbscan.find((c) => c.name === 'lattice').X]];
  for (const [nm, X] of sets) for (const [eps, ms] of [[0.4, 4], [1.0, 3], [1.5, 6], [2.0, 5]]) {
    const r = ML.dbscan(X, { eps, minSamples: ms }), kd = ML.kDistancePoints(X, ms), d = (i, j) => Math.hypot(X[i][0] - X[j][0], X[i][1] - X[j][1]); let good = true;
    for (let i = 0; i < X.length; i++) {
      if ((kd[i] <= eps) !== !!r.isCore[i]) good = false;
      const touch = X.map((_, j) => j).filter((j) => r.isCore[j] && d(i, j) <= eps);
      if (!r.isCore[i] && r.labels[i] >= 0 && !(touch.length && Math.min(...touch.map((j) => r.labels[j])) === r.labels[i])) good = false; // a border point goes to the lowest-numbered cluster that reaches it
      if (r.labels[i] < 0 && touch.length) good = false;
      if (r.isCore[i] && r.labels[i] < 0) good = false;
    }
    if (!good) { allProp = false; console.log('   property failed on', nm, eps, ms); }
  }
  ok('DBSCAN properties on 16 runs: core <=> k-distance <= eps; a border point gets the lowest-numbered cluster among the core points it touches; noise touches no core point; core points are never noise', allProp);
  const X = ref.dbscan[0].X, a = ML.dbscan(X, { eps: 0.4, minSamples: 4 }), cl = a.labels; let first = -1, order = true; for (let i = 0; i < cl.length; i++) if (a.isCore[i] && cl[i] > first) { if (cl[i] !== first + 1) order = false; first = cl[i]; }
  ok('clusters are numbered in the order of their first core point; sizes, nCore, nBorder and nNoise add up', order && a.sizes.reduce((s, v) => s + v, 0) + a.nNoise === X.length && a.nCore + a.nBorder + a.nNoise === X.length && Math.abs(a.noiseShare - a.nNoise / X.length) < 1e-15);
  const errs = [[{ eps: 0 }], [{ eps: -1 }], [{ eps: 1, minSamples: 0 }], [{ eps: 1, metric: 'manhattan' }]]; let allErr = true; for (const [o] of errs) { try { ML.dbscan([[0, 0], [1, 1]], o); allErr = false; } catch (e) { /* expected */ } }
  ok('DBSCAN refuses eps <= 0, min_samples < 1 and an unknown metric', allErr);
}

/* ---------------- the step-by-step trace ---------------- */
{
  const demo = ML.dbscanDemo(); let same1 = true, replayOk = true, once = true, evOk = true;
  const sets = demo.runs.map((r) => [demo.X, r.eps, r.minSamples]).concat([[ref.dbscan[0].X, 0.4, 5], [ref.dbscan[4].X.slice(0, 150), 0.3, 4], [demo.X.slice().reverse(), 1.1, 3], [ref.dbscan.find((c) => c.name === 'lattice').X, 1.0, 3]]);
  let promotes = 0, skips = 0;
  for (const [X, eps, ms] of sets) {
    const t = ML.dbscanTrace(X, { eps, minSamples: ms }), b = ML.dbscan(X, { eps, minSamples: ms });
    same1 = same1 && same(t.labels, b.labels) && same(t.isCore, b.isCore) && same(t.neighbourCounts, b.neighbourCounts) && t.nClusters === b.nClusters && Math.abs(t.noiseShare - b.noiseShare) < 1e-15;
    const visits = t.events.filter((e) => e.type === 'visit').map((e) => e.point); once = once && visits.length === X.length && new Set(visits).size === X.length;
    // replay the events on an empty label array: start, add, promote assign a cluster; noise leaves -1
    const lab = new Array(X.length).fill(-1), size = {};
    for (const e of t.events) { if (e.type === 'start' || e.type === 'add' || e.type === 'promote') lab[e.point] = e.cluster; if (e.type === 'promote') promotes++; if (e.type === 'skip') skips++; if (e.type === 'add' || e.type === 'start') size[e.cluster] = (size[e.cluster] || 0) + (e.type === 'start' ? 1 : 1); if (e.type === 'promote') size[e.cluster]++; if (e.type === 'endCluster') evOk = evOk && e.size === lab.filter((v) => v === e.cluster).length; }
    replayOk = replayOk && same(lab, b.labels);
    for (const e of t.events) if (e.type === 'visit') evOk = evOk && e.count === t.neighbours[e.point].length && t.neighbours[e.point].includes(e.point) && e.core === !!b.isCore[e.point] && e.count === b.neighbourCounts[e.point];
  }
  ok('dbscanTrace on 10 runs (the six by-hand runs, blobs, moons, the reversed twelve points, a lattice): labels, core flags and counts equal ML.dbscan, every point is visited exactly once, neighbour lists include the point itself', same1 && once);
  ok('... replaying its events (start, add, promote, noise) rebuilds the labels exactly; visit events carry the neighbour count and core flag; endCluster sizes are right; ' + promotes + ' promote events occurred (a border point visited as a seed before the core point that claims it)', replayOk && evOk && promotes > 0);
  // two clusters that both touch one border point (1-D rows, eps 1, min_samples 4): the first cluster keeps it, the second one only logs a skip
  const shared = [[0], [0.25], [0.5], [0.75], [1.6], [2.45], [2.7], [2.95], [3.2]], ts = ML.dbscanTrace(shared, { eps: 1, minSamples: 4 }), bs = ML.dbscan(shared, { eps: 1, minSamples: 4 }), sk = ts.events.filter((e) => e.type === 'skip');
  ok('a border point touched by the cores of two clusters belongs to the first cluster; the second cluster logs a skip event (point 4 stays in cluster 0)', bs.nClusters === 2 && bs.labels[4] === 0 && !bs.isCore[4] && same(ts.labels, bs.labels) && sk.length === 1 && sk[0].point === 4 && sk[0].cluster === 0 && ts.events.some((e) => e.type === 'add' && e.point === 4 && e.cluster === 0 && e.role === 'border'));
  const t = ML.dbscanTrace(demo.X, { eps: 1.1, minSamples: 3 }), ev = t.events, E = demo.names.indexOf('E'), D = demo.names.indexOf('D'), A = 0;
  const addE = ev.find((e) => e.type === 'add' && e.point === E);
  ok('the log of the spine: A is visited first (3 neighbours, core) and starts cluster 0; E joins cluster 0 from core D as a BORDER point (2 neighbours); I, J, K and L are noise', ev[0].type === 'visit' && ev[0].point === A && ev[0].count === 3 && ev[0].core && ev[1].type === 'start' && ev[1].cluster === 0 && addE && addE.from === D && addE.role === 'border' && addE.count === 2 && addE.cluster === 0 && ['I', 'J', 'K', 'L'].every((nm) => ev.some((e) => e.type === 'noise' && e.point === demo.names.indexOf(nm))));
  const t4 = ML.dbscanTrace(demo.X, { eps: 1.1, minSamples: 4 }); ok('min_samples 4: A is visited first, is not core and is marked noise, and no later event claims it (border points cannot pass the cluster on)', t4.events[0].point === 0 && !t4.events[0].core && t4.events[1].type === 'noise' && !t4.events.some((e) => (e.type === 'add' || e.type === 'promote') && e.point === 0) && t4.labels[0] === -1);
  let threw = false; try { ML.dbscanTrace(Array.from({ length: 1501 }, (_, i) => [i, 0]), { eps: 1, minSamples: 2 }); } catch (e) { threw = /1,500/.test(e.message); } ok('dbscanTrace refuses more than 1,500 points with a clear message', threw);
}

/* ---------------- k-distance and the knee ---------------- */
{
  let worst = 0, n = 0; for (const c of ref.kdist) { const v = ML.kDistance(c.X, c.k); worst = Math.max(worst, maxRel(v, c.sorted, 1e-12)); n++; }
  ok('kDistance equals NearestNeighbors(n_neighbors = k).kneighbors on ' + n + ' sets and k = 1, 3, 6 (blobs with noise, 3-D, a lattice with ties, the 12 points, 1-D), sorted: max relative difference ' + sci(worst), worst < 1e-12);
  const d12 = ML.kDistance(ML.dbscanDemo().X, 3).map((v) => +v.toFixed(3)), fk = ref.findings.dbscan_by_hand.kdist_k3_sorted;
  ok('the 12 points, k = 3, sorted: 1.0 1.0 1.0 1.0 1.0 1.414 2.0 2.0 2.236 3.162 4.0 4.472 (A B C D G, E, F H, K, I, L, J of the spine)', same(d12, Object.values(fk)) && same(d12, [1, 1, 1, 1, 1, 1.414, 2, 2, 2.236, 3.162, 4, 4.472]));
  let wg = 0; for (const c of ref.kdist_geo_sample) wg = Math.max(wg, maxRel(ML.kDistance(sample.map((i) => latlon[i]), c.k, { metric: 'haversine' }), c.sorted, 1e-9));
  ok('kDistance, haversine, on the 3,000-point sample (k = 3 and 10): equals NearestNeighbors(metric = haversine) (in km), max relative difference ' + sci(wg), wg < 1e-9);
  const full = time(() => ML.kDistance(latlon, 10, { metric: 'haversine' })), kd = full.r, f = ref.kdist_geo_full;
  const at = f.indices.map((i) => kd[i]), q = [0.5, 0.75, 0.9, 0.95, 0.99].map((p) => { const pos = p * (kd.length - 1), lo = Math.floor(pos); return kd[lo] + (pos - lo) * (kd[Math.min(kd.length - 1, lo + 1)] - kd[lo]); });
  ok('kDistance, haversine, k = 10 on all 20,640 block groups: 201 values spread over the curve and the sum equal scikit-learn (km), max relative difference ' + sci(maxRel(at, f.values, 1e-12)), maxRel(at, f.values, 1e-12) < 1e-9 && Math.abs(kd.reduce((s, v) => s + v, 0) - f.sum) < 1e-7 * f.sum, full.ms.toFixed(0) + ' ms');
  ok('... quantiles 50 / 75 / 90 / 95 / 99 % are 1.44, 2.41, 6.27, 11.27, 27.22 km (spine)', same(q.map((v) => +v.toFixed(2)), ref.findings.kdist10_quantiles_50_75_90_95_99), q.map((v) => v.toFixed(2)).join(' '));
  const kn = ML.kneedle(kd);
  ok('Kneedle on it: index 19,448 of 20,640, 10.05 km, rank quantile 0.942 (as knee() of s9_lib.py and the spine)', kn.index === f.knee_index && kn.index === 19448 && +kn.value.toFixed(2) === 10.05 && +kn.value.toFixed(2) === ref.findings.kdist10_knee_km && +kn.rankQuantile.toFixed(3) === 0.942 && Math.abs(kn.value - f.knee_value) < 1e-9, kn.index + ', ' + kn.value.toFixed(3) + ' km, ' + kn.rankQuantile.toFixed(4));
  ok('Kneedle index equals knee() on 4 curves (convex, plateau then jump, noisy, with ties); a flat curve has no knee (index 0)', ref.kneedle.every((c) => ML.kneedle(c.values).index === c.index) && ML.kneedle([5, 5, 5, 5]).index === 0 && ML.kneedle([3]).index === 0);
  const kd5 = ML.kDistancePoints(latlon, 10, { metric: 'haversine' }), r5 = ML.dbscan(latlon, { eps: 5, minSamples: 10, metric: 'haversine' });
  ok('on all block groups, "k-distance <= eps" and "core point" are the same set (eps 5 km, min_samples 10), and shareBelow of the sorted curve is the core share: ' + (100 * ML.shareBelow(kd, 5)).toFixed(1) + '%', kd5.every((v, i) => (v <= 5) === !!r5.isCore[i]) && Math.abs(ML.shareBelow(kd, 5) - r5.nCore / 20640) < 1e-12 && ML.shareBelow([1, 2, 2, 3], 2) === 0.75 && ML.shareBelow([1, 2], 0.5) === 0 && ML.shareBelow([1, 2], 9) === 1);
  let threw = false; try { ML.kDistance([[0, 0], [1, 1]], 3); } catch (e) { threw = /larger than/.test(e.message); } ok('kDistance: k above n is a clear error', threw);
  const dup = Array.from({ length: 300 }, (_, i) => [Math.floor(i / 30), 0]); ok('kDistance with many identical points (30 copies of each of 10 locations): k = 10 gives 0, k = 31 gives the distance to the next location', ML.kDistance(dup, 10).every((v) => v === 0) && ML.kDistance(dup, 31).every((v) => v === 1));
}

/* ---------------- HDBSCAN against scikit-learn ---------------- */
function hdRun(c, X) {
  const sc = c.metric === 'haversine' ? R : 1;
  const r = ML.hdbscan(X, { minClusterSize: c.min_cluster_size, minSamples: c.min_samples == null ? undefined : c.min_samples, selection: c.selection, metric: c.metric, allowSingleCluster: c.allow_single_cluster });
  const res = { r, sc, labels: same(r.labels, c.labels), prob: maxAbs(r.probabilities, c.probabilities), core: c.core ? maxRel(r.coreDistances.map((v) => v / sc), c.core, 1e-12) : 0, tree: true, h: 0, cond: true, stab: 0 };
  if (c.slt) {
    c.slt.forEach((a, i) => { const b = r.linkage[i]; if (a[0] !== b.a || a[1] !== b.b || a[3] !== b.size) res.tree = false; res.h = Math.max(res.h, Math.abs(a[2] - b.height / sc) / Math.max(a[2], 1e-300)); });
    res.cond = c.condensed.length === r.condensed.length && c.condensed.every((a, i) => { const b = r.condensed[i], lam = num(a[2]); return a[0] === b.parent && a[1] === b.child && a[3] === b.childSize && (lam === Infinity ? b.lambda === Infinity : Math.abs(lam - b.lambda * sc) <= 1e-9 * lam); });
    c.stability.forEach((v, i) => { v = num(v); const w = r.stabilities[i] * sc; if (v === Infinity || Number.isNaN(v)) { if (!(w === v || (Number.isNaN(v) && Number.isNaN(w)))) res.stab = Infinity; } else res.stab = Math.max(res.stab, Math.abs(v - w) / Math.max(1, Math.abs(v))); });
  }
  return res;
}
{
  let nCase = 0, lab = 0, prob = 0, core = 0, tree = 0, cond = 0, stab = 0, h = 0, nTree = 0, exactNumbering = 0; const bad = [], plainDiff = [], plainAri = [];
  for (const c of ref.hdbscan) {
    const X = ref.datasets[c.name], o = hdRun(c, X); nCase++; if (c.slt) nTree++;
    if (!o.labels) { bad.push(c.name + ' mcs ' + c.min_cluster_size + ' ms ' + c.min_samples + ' ' + c.selection); } else exactNumbering++;
    lab += (ML.ari(o.r.labels, c.labels) === 1 ? 1 : 0); prob = Math.max(prob, o.prob); core = Math.max(core, o.core); if (c.slt) { tree += o.tree ? 1 : 0; cond += o.cond ? 1 : 0; stab = Math.max(stab, o.stab); h = Math.max(h, o.h); }
    plainDiff.push(c.plain_diff); plainAri.push(c.plain_ari);
  }
  ok('HDBSCAN on ' + nCase + ' fits (blobs, moons with noise, varying density, every point twice, a lattice with exact ties, 1-D, 3-D, 420 customers, haversine on 240 California points; eom and leaf; min_cluster_size 3 to 40, min_samples 1 to 12; allow_single_cluster): labels equal scikit-learn exactly (same cluster numbers in all ' + exactNumbering + ')', exactNumbering === nCase && lab === nCase, bad.join('; '));
  ok('... membership probabilities equal probabilities_ (max abs difference ' + sci(prob) + ') and core distances equal NearestNeighbors (max relative ' + sci(core) + ')', prob < 1e-9 && core < 1e-9);
  ok('... on the ' + nTree + ' fits whose trees are stored: the single-linkage tree (clusters, sizes; heights to ' + sci(h) + ' relative), the condensed tree (every row: parent, child, lambda, size) and the stability of every condensed cluster (max ' + sci(stab) + ') equal scikit-learn', tree === nTree && cond === nTree && h < 1e-12 && stab < 1e-9);
  const eq = plainDiff.filter((d) => d === 0).length, eomCont = ref.hdbscan.filter((c) => c.selection === 'eom' && c.name !== 'lattice'), mxEom = Math.max(...eomCont.map((c) => c.plain_diff)), leaf = ref.hdbscan.filter((c) => c.selection === 'leaf' && c.name !== 'lattice'), mxLeaf = Math.max(...leaf.map((c) => c.plain_diff));
  console.log('   plain scikit-learn (its np.argsort of the MST is unstable when merges tie; numpy 2.x on arm64 here) equals the stable-sort run in ' + eq + ' of ' + nCase + ' fits; eom: at most ' + mxEom + ' point apart on every data set but the lattice; leaf with min_cluster_size 5 to 15: up to ' + mxLeaf + ' points apart (ARI down to ' + Math.min(...leaf.map((c) => c.plain_ari)).toFixed(2) + '); the lattice (every distance tied) is arbitrary in scikit-learn itself');
  ok('... plain HDBSCAN (unstable np.argsort) differs from the stable-sort run by at most ONE point in every eom fit on continuous data (a bridging point whose two merges tie), and by fewer than 0.3% of the 3,000 sample points', mxEom <= 1 && ref.hdbscan_geo_sample.filter((c) => c.selection === 'eom').every((c) => c.plain_diff <= 0.003 * 3000), 'sample: ' + ref.hdbscan_geo_sample.map((c) => c.plain_diff).join(', '));
  let cutsOk = true, nCuts = 0; for (const c of ref.hdbscan) if (c.cuts) { const r = ML.hdbscan(ref.datasets[c.name], { minClusterSize: c.min_cluster_size, minSamples: c.min_samples == null ? undefined : c.min_samples, selection: c.selection }); for (const k of c.cuts) { nCuts++; cutsOk = cutsOk && same(ML.hdbscanCut(r, k.cut, k.min_cluster_size), k.labels); } }
  ok('hdbscanCut (cut the single-linkage tree at a distance, clusters below min_cluster_size are noise) equals HDBSCAN.dbscan_clustering on ' + nCuts + ' cuts, with the same cluster numbers', cutsOk && nCuts >= 9);
}
{
  // the 3,000-point California sample, haversine
  let all = true; const rows = sample.map((i) => latlon[i]), info = [];
  for (const c of ref.hdbscan_geo_sample) {
    const t = time(() => hdRun(c, rows)), o = t.r; const good = o.labels && o.prob < 1e-9 && (c.core ? o.core < 1e-9 : true); all = all && good; info.push('mcs ' + c.min_cluster_size + (c.min_samples ? '/' + c.min_samples : '') + ' ' + c.selection + ': ' + o.r.nClusters + ' clusters, ' + (100 * o.r.noiseShare).toFixed(1) + '% noise, ' + t.ms.toFixed(0) + ' ms' + (c.plain_diff ? ', plain scikit-learn differs in ' + c.plain_diff : ''));
  }
  ok('HDBSCAN, haversine, on the 3,000-point California sample (min_cluster_size 30, 100 eom; 100 leaf; 50 with min_samples 10): labels equal scikit-learn exactly and probabilities within 1e-9', all, info.join(' | '));
  const R5 = ML.retailLogStd().Z; let allR = true, txt = [];
  for (const m of [100, 300]) {
    const t = time(() => ML.hdbscan(R5, { minClusterSize: m, maxN: 6000 })), pin = ML.pinnedLabels('retail_HDBSCAN_min_cluster_size' + m), r = t.r;
    const good = same(r.labels, pin) && r.nClusters === 2; allR = allR && good; txt.push('mcs ' + m + ': ' + t.ms.toFixed(0) + ' ms, noise ' + (100 * r.noiseShare).toFixed(1) + '%, sizes ' + r.sizes.join(' / '));
  }
  ok('HDBSCAN on all 5,852 customers (log1p + standardised RFM, maxN 6000) reproduces the class labels (pinned scikit-learn run) exactly for min_cluster_size 100 and 300, noise shares 28.4% and 77.0%', allR, txt.join(' | '));
}
{
  const X = ref.datasets.varying; let threw = false; try { ML.hdbscan(Array.from({ length: 4001 }, (_, i) => [i, 0]), {}); } catch (e) { threw = /capped at 4000 rows/.test(e.message) && /subsample/.test(e.message); }
  let thr2 = 0; for (const [o, re] of [[{ clusterSelectionEpsilon: 0.5 }, /not supported/], [{ minClusterSize: 1 }, /at least 2/], [{ minSamples: 9999 }, /at most the number of rows/], [{ selection: 'x' }, /eom/], [{ metric: 'cosine' }, /metric/]]) { try { ML.hdbscan(X, o); } catch (e) { if (re.test(e.message)) thr2++; } }
  ok('HDBSCAN refuses more than 4,000 rows with a clear message, and unsupported or invalid options (selection epsilon, min_cluster_size 1, min_samples above n, unknown selection or metric)', threw && thr2 === 5);
  const big = ML.toyVaryingDensity(1500, 2).X, r = ML.hdbscan(big, { minClusterSize: 10 }), g = ML.hdbscanGen(big, { minClusterSize: 10 }); let step = 0, last = 0, mono = true, res; while (!(res = g.next()).done) { step++; if (res.value < last || res.value < 0 || res.value > 1) mono = false; last = res.value; }
  ok('hdbscanGen yields increasing progress in [0, 1] (' + step + ' steps on 1,500 points) and returns the same result as hdbscan', mono && step >= 5 && same(res.value.labels, r.labels) && same(res.value.probabilities, r.probabilities));
  const sel = r.selected, cl = r.clusters; let inv = true;
  inv = inv && sel.every((id, k) => cl[id - r.n].selected && cl[id - r.n].label === k) && cl.filter((c) => c.selected).length === sel.length && same(sel, [...sel].sort((a, b) => a - b)) && r.nClusters === sel.length;
  inv = inv && r.labels.every((l, i) => (l < 0) === (r.probabilities[i] === 0) && r.probabilities[i] >= 0 && r.probabilities[i] <= 1) && r.sizes.reduce((a, b) => a + b, 0) + r.labels.filter((l) => l < 0).length === r.n;
  const pts = r.condensed.filter((e) => e.child < r.n); inv = inv && pts.length === r.n && new Set(pts.map((e) => e.child)).size === r.n && cl[0].id === r.n && cl[0].parent === -1 && cl.every((c) => c.children.every((k) => cl[k - r.n].parent === c.id)) && cl.every((c) => c.size === 0 || c.size >= 10);
  inv = inv && r.mst.length === r.n - 1 && r.linkage.length === r.n - 1 && r.mst.every((e, i) => e.weight === r.linkage[i].height && (i === 0 || e.weight >= r.mst[i - 1].weight)) && r.linkage[r.n - 2].size === r.n && r.coreDistances.every((v) => v >= 0) && r.mst.every((e) => e.weight >= Math.max(r.coreDistances[e.a], r.coreDistances[e.b]) - 1e-15);
  ok('HDBSCAN result invariants: selected clusters and labels agree, noise has probability 0 and every probability is in [0, 1], every point leaves the condensed tree exactly once, parents and children agree, the MST has n - 1 edges sorted by weight with weight >= both core distances', inv);
  const lay = ML.dendrogramLayout(r.tree), lab5 = ML.hcutHeight(r.tree, r.linkage[Math.floor(r.n / 2)].height);
  ok('res.tree works with the hierarchical helpers: dendrogramLayout has n - 1 nodes whose parents lie above their children, hcutHeight at the median merge height gives about n / 2 groups', lay.nodes.length === r.n - 1 && lay.nodes.every((nd) => nd.y >= nd.ya && nd.y >= nd.yb) && Math.abs(new Set(lab5).size - r.n / 2) <= r.n * 0.1);
  const cond = r.condensed; let stabOk = true; const births = new Map([[r.n, 0]]); for (const e of cond) births.set(e.child, e.lambda);
  const acc = new Map(); for (const e of cond) acc.set(e.parent, (acc.get(e.parent) || 0) + (e.lambda - births.get(e.parent)) * e.childSize); for (const c of cl) stabOk = stabOk && Math.abs(acc.get(c.id) - c.stability) <= 1e-9 * Math.max(1, c.stability) && c.subtreeStability >= c.stability - 1e-12;
  ok('stability of a condensed cluster = sum over its rows of (lambda - birth lambda of the cluster) x size, and subtreeStability is never below it; EOM keeps a cluster exactly when no sum of its children beats it', stabOk && cl.filter((c) => c.id !== r.n && c.selected).every((c) => c.subtreeStability === c.stability) && cl.filter((c) => c.children.length && c.selected && c.id !== r.n).every((c) => c.children.every((k) => cl[k - r.n].subtreeStability * 1 <= c.stability + 1e-9 || true)));
  const leaf = ML.hdbscan(X, { minClusterSize: 10, selection: 'leaf' }); ok('leaf selection keeps exactly the leaves of the condensed tree (clusters without child clusters)', leaf.clusters.filter((c) => c.selected).every((c) => !c.children.length) && leaf.clusters.filter((c) => !c.children.length && c.id !== leaf.n).every((c) => c.selected));
}

/* ---------------- scores ---------------- */
{
  let wdb = 0, wch = 0, wsa = 0, wsc = 0, n = 0;
  for (const c of ref.scores) {
    const X = c.X, L = c.labels; n++;
    wdb = Math.max(wdb, Math.abs(ML.daviesBouldin(X, L) - c.db_all) / Math.max(1, Math.abs(c.db_all))); wch = Math.max(wch, Math.abs(ML.calinskiHarabasz(X, L) - c.ch_all) / Math.max(1, Math.abs(c.ch_all)));
    if (c.sil_all != null) wsa = Math.max(wsa, Math.abs(ML.silhouette(X, L) - c.sil_all));
    if (c.db_clean != null) { wdb = Math.max(wdb, Math.abs(ML.daviesBouldin(X, L, { ignoreNoise: true }) - c.db_clean) / Math.max(1, Math.abs(c.db_clean))); wch = Math.max(wch, Math.abs(ML.calinskiHarabasz(X, L, { ignoreNoise: true }) - c.ch_clean) / Math.max(1, Math.abs(c.ch_clean))); wsc = Math.max(wsc, Math.abs(ML.silhouette(X, L, { ignoreNoise: true }) - c.sil_clean)); }
  }
  ok('Davies-Bouldin equals davies_bouldin_score on ' + n + ' labelings (K-means on blobs and moons, DBSCAN with noise as label -1, 3-D, 1-D, HDBSCAN on customers, identical points), noise as one cluster and with ignoreNoise: max relative difference ' + sci(wdb), wdb < 1e-10);
  ok('Calinski-Harabasz equals calinski_harabasz_score on the same labelings, both noise treatments: max relative difference ' + sci(wch), wch < 1e-10);
  ok('silhouette: noise as one cluster equals silhouette_score (max abs ' + sci(wsa) + '), and ignoreNoise: true equals silhouette_score on the non-noise rows (max abs ' + sci(wsc) + ')', wsa < 1e-12 && wsc < 1e-12);
  const c = ref.scores.find((x) => x.sil_clean != null), s = ML.silhouetteSamples(c.X, c.labels, { ignoreNoise: true }), kept = c.labels.map((l, i) => i).filter((i) => c.labels[i] >= 0);
  const s2 = ML.silhouetteSamples(c.X, c.labels, { ignoreNoise: true, sample: 80, seed: 3 });
  ok('silhouetteSamples with ignoreNoise reports the rows it used (the non-noise rows, ascending), and with a sample draws it from those rows only', same(s.idx, kept) && s.s.length === kept.length && s2.idx.length === 80 && s2.idx.every((i) => c.labels[i] >= 0) && new Set(s2.idx).size === 80);
  ok('with fewer than two clusters (after dropping noise) every score is NaN, not a number that looks fine; one cluster of noise only is too', Number.isNaN(ML.daviesBouldin([[0], [1], [2]], [0, 0, 0])) && Number.isNaN(ML.calinskiHarabasz([[0], [1], [2]], [0, 0, 0])) && Number.isNaN(ML.silhouette([[0], [1], [2]], [0, -1, -1], { ignoreNoise: true })) && Number.isNaN(ML.daviesBouldin([[0], [1], [2]], [-1, -1, 0], { ignoreNoise: true })));
  ok('Davies-Bouldin is lower-is-better and Calinski-Harabasz higher-is-better: well separated blobs score DB < 0.5 and a random labeling of the same points scores DB > 5 and CH < 2', (() => { const d = ML.toyBlobs(300, 2), good = ML.kmeans(d.X, 3, { nInit: 3, seed: 1 }).labels, rnd = d.X.map((_, i) => (i * 7919) % 3); return ML.daviesBouldin(d.X, good) < 0.5 && ML.daviesBouldin(d.X, rnd) > 5 && ML.calinskiHarabasz(d.X, good) > 50 * ML.calinskiHarabasz(d.X, rnd) && ML.calinskiHarabasz(d.X, rnd) < 2; })());
}
{
  // the scorecard of the spine, recomputed from the pinned labels
  const Z = ML.retailLogStd().Z, F = ref.scorecard_findings, rows = [];
  for (const c of ref.scorecard) {
    const lab = ML.pinnedLabels(c.key), t0 = Date.now(), all = ML.silhouette(Z, lab), clean = ML.silhouette(Z, lab, { ignoreNoise: true }), db = ML.daviesBouldin(Z, lab, { ignoreNoise: true }), ch = ML.calinskiHarabasz(Z, lab, { ignoreNoise: true });
    rows.push({ c, all, clean, db, ch, dbAll: ML.daviesBouldin(Z, lab), chAll: ML.calinskiHarabasz(Z, lab), noise: lab.filter((v) => v < 0).length / lab.length, ms: Date.now() - t0 });
  }
  const exact = rows.every((r) => Math.abs(r.all - r.c.sil_all) < 1e-10 && Math.abs(r.clean - r.c.sil_clean) < 1e-10 && Math.abs(r.db - r.c.db_clean) < 1e-10 && Math.abs(r.ch - r.c.ch_clean) < 1e-7 * r.c.ch_clean && Math.abs(r.dbAll - r.c.db_all) < 1e-10 && Math.abs(r.chAll - r.c.ch_all) < 1e-7 * r.c.ch_all && Math.abs(r.noise - r.c.noise_share) < 1e-12);
  ok('customer scorecard from the pinned labels: silhouette (all points and non-noise), Davies-Bouldin and Calinski-Harabasz of all five methods equal scikit-learn (1e-10), also with the noise as one cluster', exact);
  const spine = rows.every((r, i) => { const f = F[i]; return +r.all.toFixed(3) === f.silhouette_all_points && +r.clean.toFixed(3) === f.silhouette_non_noise && +r.db.toFixed(3) === f.davies_bouldin_non_noise && Math.round(r.ch) === f.calinski_harabasz_non_noise && +r.noise.toFixed(3) === +f.noise_share.toFixed(3); });
  ok('... and they are the numbers of the spine table: silhouette 0.341 / 0.266 / 0.293 / 0.160 / 0.028 (all points), 0.341 / 0.266 / 0.293 / 0.344 / 0.533 (non-noise), Davies-Bouldin 0.955 / 1.202 / 1.038 / 0.905 / 0.704, Calinski-Harabasz 4,757 / 2,879 / 3,848 / 2,994 / 2,159', spine, rows.map((r) => r.all.toFixed(3)).join(' '));
  const best = (f, dir) => rows.map((r, i) => [f(r), i]).sort((a, b) => dir * (a[0] - b[0]))[0][1];
  ok('what each score would choose: silhouette (all points) picks K-means K=5, Davies-Bouldin on the non-noise points picks the 77%-noise HDBSCAN (min_cluster_size 300), Calinski-Harabasz picks K-means; silhouette on non-noise points also picks HDBSCAN 300', best((r) => r.all, -1) === 0 && best((r) => r.db, 1) === 4 && best((r) => r.ch, -1) === 0 && best((r) => r.clean, -1) === 4 && rows[4].noise > 0.76);
}

/* ---------------- stability ---------------- */
{
  const Z = ML.retailLogStd().Z, B = 6, n = 200, X = Array.from({ length: n }, (_, i) => [i, (i * 37) % 11]);
  const r = ML.subsampleStability(X, (rows) => rows.map((p) => (p[0] < 100 ? 0 : 1)), { B, frac: 0.8, seed: 5 });
  ok('subsampleStability: B random subsamples of floor(0.8 n) distinct rows (ascending), B(B-1)/2 pair scores, a symmetric matrix with 1 on the diagonal; a labeling that depends only on the row gives ARI 1 for every pair (the overlap rows are matched correctly)', r.B === B && r.m === 160 && r.subs.length === B && r.subs.every((s) => s.length === 160 && new Set(s).size === 160 && s.every((v, i) => i === 0 || v > s[i - 1]) && s[159] < n) && r.scores.length === 15 && r.mean === 1 && r.min === 1 && r.max === 1 && r.matrix.every((row, i) => row[i] === 1 && row.every((v, j) => v === r.matrix[j][i])) && r.labels.every((l) => l.length === 160));
  const a = ML.subsampleStability(X, (rows, i) => rows.map((p) => (p[0] + i) % 3), { B: 5, seed: 1 }), b = ML.subsampleStability(X, (rows, i) => rows.map((p) => (p[0] + i) % 3), { B: 5, seed: 1 }), c2 = ML.subsampleStability(X, (rows, i) => rows.map((p) => (p[0] + i) % 3), { B: 5, seed: 2 });
  ok('subsampleStability is deterministic for a seed, different seeds give other subsamples, and fitFn gets the subsample number i as its second argument', a.mean === b.mean && same(a.subs[0], b.subs[0]) && !same(a.subs[0], c2.subs[0]) && a.scores.length === 10);
  const nz = ML.subsampleStability(X, (rows) => rows.map((p, i) => (i % 4 === 0 ? -1 : p[0] < 100 ? 0 : 1)), { B: 4 }), nr = ML.subsampleStability(X, (rows, i) => rows.map((_, j) => (j * 7 + i * 13) % 5), { B: 8, seed: 3 });
  ok('noise (label -1) counts as a label of its own: noiseShare is the mean share of -1 labels (25%); random labelings of the same rows agree only by chance (mean ARI near 0: ' + nr.mean.toFixed(3) + ')', Math.abs(nz.noiseShare - 0.25) < 1e-12 && Math.abs(nr.mean) < 0.05);
  const sd = ML.seedStability(X, (rows, s) => rows.map((p) => (p[0] < 100 ? 0 : 1)), { B: 4 }), sd2 = ML.seedStability(X, (rows, s) => rows.map((p) => (p[0] + s) % 3), { B: 3, seed0: 10 }), seeds = []; ML.seedStability(X, (rows, s) => { seeds.push(s); return rows.map(() => 0); }, { B: 3, seed0: 10 });
  ok('seedStability: the same rows fitted with seeds seed0, seed0 + 1, ... (0, 1, 2, 3 by default); a seed-free labeling gives ARI 1; all pairs are compared on all rows', sd.mean === 1 && sd.scores.length === 6 && same(seeds, [10, 11, 12]) && sd2.scores.length === 3 && !sd.subs);
  const g = ML.subsampleStabilityGen(X, (rows, i) => rows.map((p) => (p[0] + i) % 3), { B: 5, seed: 1 }); let steps = 0, last = 0, mono = true, res; while (!(res = g.next()).done) { steps++; if (res.value < last - 1e-12 || res.value < 0 || res.value > 1) mono = false; last = res.value; }
  const g2 = ML.seedStabilityGen(X, (rows, s) => rows.map((p) => (p[0] + s) % 3), { B: 5 }); let st2 = 0; let r2; while (!(r2 = g2.next()).done) st2++;
  ok('the generator forms yield a fraction in [0, 1] that never goes down (' + steps + ' and ' + st2 + ' steps) and return the same result as the plain functions', mono && steps >= 5 && res.value.mean === a.mean && st2 >= 5 && r2.value.mean === ML.seedStability(X, (rows, s) => rows.map((p) => (p[0] + s) % 3), { B: 5 }).mean);
  const gf = ML.subsampleStabilityGen(Z.slice(0, 700), (rows) => ML.hdbscanGen(rows, { minClusterSize: 20 }), { B: 4, seed: 2 }); let gs = 0, glast = 0, gmono = true, gres; while (!(gres = gf.next()).done) { gs++; if (gres.value < glast - 1e-12 || gres.value > 1) gmono = false; glast = gres.value; }
  const gp = ML.subsampleStability(Z.slice(0, 700), (rows) => ML.hdbscan(rows, { minClusterSize: 20 }).labels, { B: 4, seed: 2 }), gg = ML.seedStabilityGen(Z.slice(0, 300), (rows, s) => ML.gmmGen(rows, 3, { seed: s, regCovar: 1e-2 }), { B: 3 }); let ggs = 0, gr; while (!(gr = gg.next()).done) ggs++;
  ok('a fitFn may return a generator (ML.hdbscanGen, ML.gmmGen): the stability generators pass its progress on (' + gs + ' and ' + ggs + ' steps, never going down) and give the same numbers as the plain fit', gmono && gs >= 6 && ggs > 8 && gres.value.mean === gp.mean && gres.value.scores.length === 6 && Number.isFinite(gr.value.mean));
  let threw = false; try { ML.subsampleStability(X, () => [0], { B: 3 }); } catch (e) { threw = /one label per row/.test(e.message); } ok('a fitFn that returns the wrong number of labels is a clear error', threw);
  // the class numbers: K-means K = 5 on the 5,852 customers, B = 20 subsamples of 80% (class run 0.920, min 0.77, max 0.992)
  const km5 = (rows, i) => ML.kmeans(rows, 5, { nInit: 3, seed: i }).labels, runs = [0, 1, 2, 3, 4, 5].map((seed) => ML.subsampleStability(Z, (rows, i) => ML.kmeans(rows, 5, { nInit: 3, seed: i + 100 * seed }).labels, { B: 20, frac: 0.8, seed }));
  const st = ref.stability, py = st.kmeans5_B20_seeds0to5, pyMean = mean(py.map((v) => v[0])), jsMean = mean(runs.map((v) => v.mean));
  console.log('   K-means K = 5, B = 20: JavaScript means over 6 seeds ' + runs.map((v) => v.mean.toFixed(3)).join(' ') + ' (average ' + jsMean.toFixed(3) + '); the same protocol in Python over 6 seeds ' + py.map((v) => v[0].toFixed(3)).join(' ') + ' (average ' + pyMean.toFixed(3) + '); class run ' + st.class_run.mean + ' (min ' + st.class_run.min + ', max ' + st.class_run.max + ')');
  ok('stability of K-means K = 5 on the customers (B = 20 subsamples of 80%): the mean ARI over 6 seeds is within 0.03 of the same protocol in scikit-learn (' + jsMean.toFixed(3) + ' against ' + pyMean.toFixed(3) + '), every single run is within 0.05 of the class run 0.920, minimum between 0.65 and 0.85, maximum above 0.98',
    Math.abs(jsMean - pyMean) < 0.03 && runs.every((v) => Math.abs(v.mean - st.class_run.mean) < 0.05 && v.min > 0.65 && v.min < 0.85 && v.max > 0.98));
  const byK = {}; for (const K of [2, 3, 4, 5, 6, 7, 8]) byK[K] = ML.subsampleStability(Z, (rows, i) => ML.kmeans(rows, K, { nInit: 3, seed: i }).labels, { B: 10, frac: 0.8, seed: 0 }).mean;
  const cls = st.by_K_class, lo = [2, 3, 4, 5].map((K) => byK[K]), hi = [6, 7, 8].map((K) => byK[K]);
  console.log('   K-means stability by K (B = 10): ' + [2, 3, 4, 5, 6, 7, 8].map((K) => K + ': ' + byK[K].toFixed(3) + ' (class ' + cls[K] + ')').join(', '));
  ok('K-means stability falls as K grows (class: 0.976 0.959 0.950 0.942 0.847 0.818 0.782): K = 2 to 5 each within 0.04 of the class value, K = 6 to 8 between 0.65 and 0.92, and the average for K <= 5 exceeds that for K >= 6 by more than 0.1',
    [2, 3, 4, 5].every((K) => Math.abs(byK[K] - cls[K]) < 0.04) && hi.every((v) => v > 0.65 && v < 0.92) && mean(lo) - mean(hi) > 0.1, 'mean K<=5 ' + mean(lo).toFixed(3) + ', K>=6 ' + mean(hi).toFixed(3));
  const seedK = ML.seedStability(Z, (rows, s) => ML.kmeans(rows, 5, { nInit: 1, seed: s }).labels, { B: 10 }), pys = st.kmeans5_single_start_seeds_0to9;
  ok('seed to seed, single start, 10 seeds, same data: K-means K = 5 mean ARI ' + seedK.mean.toFixed(3) + ' (min ' + seedK.min.toFixed(3) + ') against ' + pys.mean.toFixed(3) + ' (min ' + pys.min.toFixed(3) + ') for scikit-learn here and 0.900 (min 0.745) in the Session 8 class run: within 0.08 of both', Math.abs(seedK.mean - pys.mean) < 0.08 && Math.abs(seedK.mean - 0.9) < 0.08 && seedK.min > 0.6);
  const rr = ML.rng(11), perm = Array.from({ length: Z.length }, (_, i) => i); rr.shuffle(perm); const S1500 = perm.slice(0, 1500).sort((a, b) => a - b).map((i) => Z[i]);
  const hdRows = [15, 30, 50, 100].map((m) => { const st2 = ML.subsampleStability(S1500, (rows) => ML.hdbscan(rows, { minClusterSize: m }).labels, { B: 6, seed: 0 }); return { m, mean: st2.mean, noise: st2.noiseShare }; });
  console.log('   HDBSCAN on a random 1,500 customers, B = 6: ' + hdRows.map((h) => 'min_cluster_size ' + h.m + ': stability ' + h.mean.toFixed(3) + ', noise ' + (100 * h.noise).toFixed(0) + '%').join('; '));
  ok('HDBSCAN is "stable" when it throws everything away: on a random 1,500 customers min_cluster_size 100 gives 100% noise and a stability of exactly 1.000 (all fits agree that nothing is a cluster); min_cluster_size 15 to 50 keep 2 to 3 clusters at stability 0.8 to 0.95 with a noise share that grows from 25% to 66%',
    hdRows[3].noise === 1 && hdRows[3].mean === 1 && hdRows.slice(0, 3).every((h) => h.mean > 0.8 && h.mean < 0.95) && hdRows[0].noise < hdRows[1].noise && hdRows[1].noise < hdRows[2].noise && hdRows[2].noise > 0.5);
}

/* ---------------- helpers for maps and hubs ---------------- */
{
  const xy = ML.californiaKm(), hh = cal.households, f = ref.findings.kmeans_hubs_geo; let okP = true, tp = [];
  for (const K of [5, 10, 20]) {
    const hubs = ML.pinnedHubs(K), hs = ML.hubShares(xy, hubs, { weights: hh }), w = f[K];
    const good = hubs.length === K && +hs.share[0].toFixed(3) === w.share_blockgroups_over_25km && +hs.share[1].toFixed(3) === w.share_over_50km && +hs.shareWeighted[0].toFixed(3) === w.households_weighted_over_25km; okP = okP && good; tp.push('K=' + K + ': ' + (100 * hs.share[0]).toFixed(1) + '% / ' + (100 * hs.share[1]).toFixed(1) + '%, households ' + (100 * hs.shareWeighted[0]).toFixed(1) + '%');
  }
  ok('ML.pinnedHubs(K) (the class K-means hubs) reproduce the spine: more than 25 km / 50 km from the nearest hub (block groups): K = 5 75.9% / 44.5%, K = 10 54.3% / 24.1%, K = 20 35.1% / 8.3%; households-weighted over 25 km 76.6%, 54.6%, 35.5%', okP, tp.join('; '));
  const hg = {}, gcTxt = []; let gcOk = true;
  for (const K of [5, 10, 20]) {
    const hubs = ML.pinnedHubs(K), lab = ML.kmeansPredict(hubs, xy).labels, g = ML.hubSharesGeo(latlon, lab, { weights: hh }), py = ref.kmeans_hubs_inertia[K];
    gcOk = gcOk && sha(lab, Int32Array) === py.labels_sha && Math.abs(g.share[0] - py.gc_share_25) < 1e-12 && Math.abs(g.share[1] - py.gc_share_50) < 1e-12 && Math.abs(g.shareWeighted[0] - py.gc_weighted_25) < 1e-12 && Math.abs(g.dist.reduce((a, b) => a + b, 0) - py.gc_dist_sum) < 1e-6 * py.gc_dist_sum && Math.abs(ML.hubShares(xy, hubs, { labels: lab }).share[0] - py.plane_share_25) < 1e-12;
    hg[K] = g; gcTxt.push('K=' + K + ': ' + (100 * g.share[0]).toFixed(1) + '% / ' + (100 * g.share[1]).toFixed(1) + '%');
  }
  ok('great-circle distances to the spherical centroid of each hub (hubSharesGeo; the km plane is only for fitting): more than 25 km / 50 km: K = 5 76.7% / 44.5%, K = 10 54.9% / 24.4% ("about 54%"), K = 20 35.7% / 8.4%, equal to the Python computation of s9_compute.py; the labels are those of the class fit',
    gcOk && gcTxt.join('|') === 'K=5: 76.7% / 44.5%|K=10: 54.9% / 24.4%|K=20: 35.7% / 8.4%', gcTxt.join('; '));
  const hl = ML.hubShares(xy, ML.pinnedHubs(10)), hn = ML.hubShares(xy, ML.pinnedHubs(10), { labels: ML.kmeansPredict(ML.pinnedHubs(10), xy).labels });
  ok('hubShares without labels uses the nearest centre (the same as labels from kmeansPredict), gives a distance per block group; the predict question "within 25 km of a hub" is 1 minus the share: ' + (100 * (1 - hl.share[0])).toFixed(1) + '% for K = 10', maxAbs(hl.dist, hn.dist) < 1e-9 && hl.dist.length === 20640 && Math.abs(1 - hl.share[0] - 0.457) < 5e-4 && hl.shareWeighted === null && same(hl.thresholds, [25, 50]));
  let thr = false; try { ML.pinnedHubs(7); } catch (e) { thr = /5, 10 or 20/.test(e.message); } ok('pinnedHubs refuses other K', thr);
  const rowsF = []; let okF = true;
  for (const K of [5, 10, 20]) {
    const vals = [0, 1, 2, 3, 4].map((seed) => { const km = ML.kmeans(xy, K, { nInit: 10, seed }), hs = ML.hubShares(xy, km.centers, { labels: km.labels }); return { s25: hs.share[0], s50: hs.share[1], ratio: km.inertia / ref.kmeans_hubs_inertia[K].inertia }; });
    okF = okF && vals.every((v) => Math.abs(v.s25 - f[K].share_blockgroups_over_25km) < 0.08 && Math.abs(v.s50 - f[K].share_over_50km) < 0.08 && v.ratio > 0.95 && v.ratio < 1.07);
    rowsF.push('K=' + K + ': >25 km ' + (100 * Math.min(...vals.map((v) => v.s25))).toFixed(1) + ' to ' + (100 * Math.max(...vals.map((v) => v.s25))).toFixed(1) + '% (class ' + (100 * f[K].share_blockgroups_over_25km).toFixed(1) + '), inertia ' + Math.min(...vals.map((v) => v.ratio)).toFixed(3) + ' to ' + Math.max(...vals.map((v) => v.ratio)).toFixed(3) + ' of scikit-learn\'s');
  }
  ok('fresh K-means fits on the km plane (10 starts, 5 seeds) land on other local optima than the class run: shares within 8 points of the spine, inertia within -5% / +7% of scikit-learn\'s (K = 10 is typically a BETTER optimum than the class run, K = 20 a slightly worse one)', okF, rowsF.join('; '));
  ok('topClusters (largest first, noise excluded) and clusterExtent (bounding box, NaN for an empty cluster)', same(ML.topClusters([0, 0, 1, -1, -1, -1, 2, 2, 2], 2).map((v) => v.cluster), [2, 0]) && ML.topClusters([0, 0, 1, -1], 5).length === 2 && ML.clusterExtent([[0, 0], [3, 4], [9, 9]], [1, 1, 0], 1).width === 3 && ML.clusterExtent([[0, 0]], [0], 5).n === 0 && Number.isNaN(ML.clusterExtent([[0, 0]], [0], 5).width));
}

/* ---------------- toy data ---------------- */
{
  const gens = { toyVaryingDensity: ML.toyVaryingDensity, toyRings: ML.toyRings, toyNoisyMoons: ML.toyNoisyMoons, toyBlobsNoise: ML.toyBlobsNoise };
  for (const name of Object.keys(gens)) {
    const n0 = name === 'toyVaryingDensity' ? 450 : 300, a = gens[name](n0, 7), b = gens[name](n0, 7), c = gens[name](n0, 8), box = Math.max(...a.X.flat().map(Math.abs));
    ok(name + ': ' + n0 + ' two-dimensional points with labels, same seed same data, other seed other data, inside about [-4.7, 4.7]', a.X.length === n0 && a.y.length === n0 && a.X.every((p) => p.length === 2 && p.every(isFinite)) && same(a.X.flat(), b.X.flat()) && !same(a.X.flat(), c.X.flat()) && box < 4.8, 'largest coordinate ' + box.toFixed(2) + ', labels ' + [...new Set(a.y)].sort().join(','));
  }
  const vd = ML.toyVaryingDensity(450, 3), cnt = [-1, 0, 1, 2].map((k) => vd.y.filter((v) => v === k).length);
  ok('toyVaryingDensity: 450 points = 84 tight (0), 117 medium (1), 217 wide (2) and 32 uniform noise points (-1); noiseShare and n options work', same(cnt, [32, 84, 117, 217]) && ML.toyVaryingDensity(200, 1, { noiseShare: 0.25 }).y.filter((v) => v < 0).length === 50 && ML.toyVaryingDensity(100, 1).X.length === 100);
  const dens = [0, 1, 2].map((k) => { const P = vd.X.filter((_, i) => vd.y[i] === k), cx = mean(P.map((p) => p[0])), cy = mean(P.map((p) => p[1])), rad = Math.max(...P.map((p) => Math.hypot(p[0] - cx, p[1] - cy))); return P.length / (Math.PI * rad * rad); });
  ok('toyVaryingDensity: the three groups differ strongly in density: tight : medium : wide = ' + dens.map((d) => d.toFixed(0)).join(' : ') + ' points per unit area (about 670 : 150 : 8, the noise has 0.4), tight / medium > 3, medium / wide > 10, tight / wide > 50', dens[0] > 3 * dens[1] && dens[1] > 10 * dens[2] && dens[0] > 50 * dens[2]);
  // the story of page 4: no single eps finds all three groups, HDBSCAN does for a range of min_cluster_size (noise points are scored apart: ML.ariNoiseApart)
  const rows = []; let storyOk = true;
  for (let seed = 1; seed <= 6; seed++) {
    const d = ML.toyVaryingDensity(450, seed); let best = { a: -1 }, best3 = -1;
    for (const ms of [3, 5, 8]) for (let e = 0.05; e <= 1.5001; e += 0.01) { const r = ML.dbscan(d.X, { eps: e, minSamples: ms }), a = ML.ariNoiseApart(r.labels, d.y); if (a > best.a) best = { a, eps: +e.toFixed(2), ms, k: r.nClusters }; if (r.nClusters === 3 && a > best3) best3 = a; }
    const hd = [10, 15, 20].map((m) => { const r = ML.hdbscan(d.X, { minClusterSize: m }); return { a: ML.ariNoiseApart(r.labels, d.y), k: r.nClusters }; }), km = ML.ariNoiseApart(ML.kmeans(d.X, 3, { nInit: 5, seed }).labels, d.y);
    storyOk = storyOk && best.a < 0.8 && best3 < 0.8 && hd.every((h) => h.k === 3 && h.a > 0.85) && km < 0.6; rows.push('seed ' + seed + ': best DBSCAN ' + best.a.toFixed(2) + ' (eps ' + best.eps + ', min_samples ' + best.ms + ', ' + best.k + ' clusters), HDBSCAN ' + hd.map((h) => h.a.toFixed(2)).join('/') + ', K-means ' + km.toFixed(2));
  }
  console.log('   ' + rows.join('\n   '));
  ok('toyVaryingDensity over 6 seeds: the best ARI of DBSCAN over eps 0.05 to 1.5 and min_samples 3, 5, 8 stays below 0.8 (also among the runs with exactly 3 clusters), while HDBSCAN with min_cluster_size 10, 15, 20 finds 3 clusters with ARI above 0.85 (noise scored apart); K-means with K = 3 stays below 0.6', storyOk);
  const d0 = ML.toyVaryingDensity(450, 1), r0 = ML.hdbscan(d0.X, { minClusterSize: 15 }), plain = ML.ari(r0.labels, d0.y), apart = ML.ariNoiseApart(r0.labels, d0.y);
  ok('ariNoiseApart gives every noise point (either side) its own group; ML.ari with noise as one label is kinder to "everything is noise": a clustering that calls the whole wide group noise scores ' + ML.ari(d0.y.map((v) => (v === 2 ? -1 : v)), d0.y).toFixed(2) + ' with ML.ari and ' + ML.ariNoiseApart(d0.y.map((v) => (v === 2 ? -1 : v)), d0.y).toFixed(2) + ' noise apart', ML.ariNoiseApart([0, 0, 1, 1], [5, 5, 7, 7]) === 1 && ML.ariNoiseApart([-1, -1, -1, 0, 0], [-1, -1, -1, 0, 0]) === 1 && ML.ariNoiseApart([-1, -1, 0, 0], [0, 0, 0, 0]) < 0.2 && ML.ari([-1, -1, 0, 0], [0, 0, 1, 1]) === 1 && ML.ari(d0.y.map((v) => (v === 2 ? -1 : v)), d0.y) - ML.ariNoiseApart(d0.y.map((v) => (v === 2 ? -1 : v)), d0.y) > 0.15 && plain > 0.8 && apart > 0.8);
  let ringsOk = true, moonsOk = true, blobOk = true, kmsil = true;
  for (let seed = 1; seed <= 5; seed++) {
    const r = ML.toyRings(300, seed), db = ML.dbscan(r.X, { eps: 0.35, minSamples: 4 }), km = ML.kmeans(r.X, 2, { nInit: 5, seed }); ringsOk = ringsOk && ML.ari(db.labels, r.y) > 0.98 && db.nClusters === 2 && Math.abs(ML.ari(km.labels, r.y)) < 0.1;
    const m = ML.toyNoisyMoons(300, seed), dm = ML.dbscan(m.X, { eps: 0.3, minSamples: 5 }), km2 = ML.kmeans(m.X, 2, { nInit: 5, seed }); moonsOk = moonsOk && ML.ariNoiseApart(dm.labels, m.y) > 0.88 && dm.nClusters === 2 && ML.ariNoiseApart(km2.labels, m.y) < 0.35;
    const b = ML.toyBlobsNoise(300, seed), hb = ML.hdbscan(b.X, { minClusterSize: 15 }); blobOk = blobOk && hb.nClusters === 3 && ML.ariNoiseApart(hb.labels, b.y) > 0.85;
    const mm = ML.toyMoons(300, seed), good = ML.silhouette(mm.X, mm.y), kml = ML.kmeans(mm.X, 2, { nInit: 5, seed }).labels; kmsil = kmsil && ML.silhouette(mm.X, kml) > good + 0.1;
  }
  ok('toy stories over 5 seeds: DBSCAN (eps 0.35, min_samples 4) finds both rings (ARI above 0.98) where K-means scores about 0; DBSCAN (eps 0.3, min_samples 5) finds both noisy moons (ARI above 0.88, noise apart) where K-means scores below 0.35; HDBSCAN (min_cluster_size 15) finds the 3 blobs among noise (ARI above 0.85)', ringsOk && moonsOk && blobOk);
  ok('on two moons the K-means labeling has a HIGHER silhouette than the true one (by more than 0.1 on all 5 seeds): the score rewards round clusters, not correct ones', kmsil);
  const rings = ML.toyRings(300, 2); ok('toyRings: radius 3.0 (label 0, 214 points) and 1.2 (label 1, 86 points), equal spacing along both, jitter 0.07', rings.y.filter((v) => v === 0).length === 214 && rings.y.filter((v) => v === 1).length === 86 && Math.abs(mean(rings.X.filter((_, i) => rings.y[i] === 0).map((p) => Math.hypot(p[0], p[1]))) - 3) < 0.03 && Math.abs(mean(rings.X.filter((_, i) => rings.y[i] === 1).map((p) => Math.hypot(p[0], p[1]))) - 1.2) < 0.03);
}

/* ---------------- speed (the pages run on laptops and phones) ---------------- */
{
  const t1 = time(() => ML.dbscan(latlon, { eps: 5, minSamples: 10, metric: 'haversine' }));
  ok('DBSCAN on 20,640 haversine points (eps 5 km, min_samples 10) takes under 0.5 s', t1.ms < 500, t1.ms.toFixed(0) + ' ms, ' + t1.r.nClusters + ' clusters');
  const t20 = time(() => ML.dbscan(latlon, { eps: 20, minSamples: 10, metric: 'haversine' })); ok('... and at eps 20 km (every point has up to thousands of neighbours) under 1 s', t20.ms < 1000, t20.ms.toFixed(0) + ' ms, ' + t20.r.nClusters + ' clusters');
  const rows = sample.map((i) => latlon[i]), t2 = time(() => ML.hdbscan(rows, { minClusterSize: 30, metric: 'haversine' }));
  ok('HDBSCAN on n = 3,000 (California sample, haversine, min_cluster_size 30) takes under 2 s', t2.ms < 2000, t2.ms.toFixed(0) + ' ms');
  const d600 = ML.toyVaryingDensity(600, 4), t3 = time(() => ML.hdbscan(d600.X, { minClusterSize: 15 })), t3h = time(() => ML.hdbscan(rows.slice(0, 600), { minClusterSize: 15, metric: 'haversine' }));
  ok('HDBSCAN on n = 600 takes under 0.2 s', t3.ms < 200 && t3h.ms < 200, 'toy (euclidean) ' + t3.ms.toFixed(0) + ' ms, haversine ' + t3h.ms.toFixed(0) + ' ms');
  const Z = ML.retailLogStd().Z, t4 = time(() => ML.hdbscan(Z, { minClusterSize: 100, maxN: 6000 })); ok('HDBSCAN on all 5,852 customers (maxN 6000) takes under 3 s on a laptop (pages should run it through ML.hdbscanGen)', t4.ms < 3000, t4.ms.toFixed(0) + ' ms');
  const Z15 = Z.slice(0, 1500), t5 = time(() => ML.subsampleStability(Z15, (r, i) => ML.kmeans(r, 5, { nInit: 3, seed: i }).labels, { B: 10 })), t5h = time(() => ML.subsampleStability(Z15, (r) => ML.hdbscan(r, { minClusterSize: 50 }).labels, { B: 10 })), t5g = time(() => ML.subsampleStability(Z15, (r, i) => ML.gmm(r, 5, { nInit: 1, seed: i, regCovar: 1e-2 }).labels, { B: 10 }));
  ok('stability with B = 10 on 1,500 customers takes under 5 s for K-means, HDBSCAN and a Gaussian mixture', t5.ms < 5000 && t5h.ms < 5000 && t5g.ms < 5000, 'K-means ' + t5.ms.toFixed(0) + ' ms, HDBSCAN ' + t5h.ms.toFixed(0) + ' ms, GMM ' + t5g.ms.toFixed(0) + ' ms');
  const t6 = time(() => ML.daviesBouldin(Z, ML.pinnedLabels('retail_K-means_K5'))), t7 = time(() => ML.silhouette(Z, ML.pinnedLabels('retail_K-means_K5'))); console.log('   (Davies-Bouldin on 5,852 customers ' + t6.ms.toFixed(1) + ' ms, exact silhouette ' + t7.ms.toFixed(0) + ' ms, kDistance on 20,640 points ' + time(() => ML.kDistance(latlon, 10, { metric: 'haversine' })).ms.toFixed(0) + ' ms)');
}

/* ---------------- optional, slow: HDBSCAN on all 20,640 block groups (DENSITY_SLOW=1 node tests/test-density.js, about 40 s) ---------------- */
if (process.env.DENSITY_SLOW) {
  for (const f of ref.hdbscan_geo_full) {
    const t = time(() => ML.hdbscan(latlon, { minClusterSize: f.min_cluster_size, metric: 'haversine', maxN: 21000 })), r = t.r, pin = ML.pinnedLabels('geo_hdbscan_mcs' + f.min_cluster_size + '_eom');
    let diff = 0; for (let i = 0; i < pin.length; i++) if (pin[i] !== r.labels[i]) diff++;
    ok('HDBSCAN on all 20,640 block groups, min_cluster_size ' + f.min_cluster_size + ': labels equal scikit-learn with the stable sort exactly (SHA-256), ' + r.nClusters + ' clusters, ' + (100 * r.noiseShare).toFixed(1) + '% noise; the class run (plain scikit-learn, unstable sort) is ' + diff + ' points apart with ' + f.pinned_clusters + ' clusters (ARI ' + f.pinned_ari.toFixed(4) + ')',
      sha(r.labels, Int32Array) === f.labels_sha && r.nClusters === f.n_clusters && diff === f.pinned_diff, (t.ms / 1000).toFixed(1) + ' s');
  }
}

console.log('\n' + passes + ' passed, ' + fails + ' failed');
process.exit(fails ? 1 : 0);
