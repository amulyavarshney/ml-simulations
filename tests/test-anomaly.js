// node tests/test-anomaly.js : checks ml-anomaly.js (baselines, LOF, Isolation Forest, one-class SVM, alert-budget metrics, the synthetic listings and the class scores) against scikit-learn 1.9.1
// (tests/reference_anomaly.json, made by tests/make-anomaly-reference.py), against the numbers of the Session 10 spine (findings10.json, embedded in assets/data/pinned10.js) and by property.
// The Isolation Forest of scikit-learn uses its own random numbers, so the JS forest is compared with the scikit-learn EXPECTATION (mean over 20 seeds) and with the exact expected path
// length of ML.iforestExpected1D, not digit for digit. LOF and the one-class SVM are compared digit for digit (LOF 1e-12, decision values 1e-3 as required, in fact below 1e-5).
global.self = global; const crypto = require('crypto');
const ML = require('../assets/ml-anomaly.js'), ref = require('./reference_anomaly.json');
let fails = 0, passes = 0; const ok = (name, cond, extra) => { console.log((cond ? 'PASS ' : 'FAIL ') + name + (extra ? '  ' + extra : '')); if (cond) passes++; else fails++; };
const flat = (a) => (Array.isArray(a) || ArrayBuffer.isView(a) ? Array.from(a).flatMap(flat) : [a]);
const maxAbs = (a, b) => { const x = flat(a), y = flat(b); if (x.length !== y.length) return Infinity; let m = 0; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i])); return m; };
const sci = (v) => v.toExponential(1);
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const f3 = (x) => +x.toFixed(3);
const time = (f) => { const t0 = process.hrtime.bigint(); const r = f(); return { r, ms: Number(process.hrtime.bigint() - t0) / 1e6 }; };
const timings = [];
const L = ML.listings(), F = ML.class10(), y = L.suspicious, kind = L.kind, KN = ML.KIND_NAMES;
const rank = (a) => { const o = a.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]), r = []; o.forEach((p, k) => { r[p[1]] = k; }); return r; };
const spearman = (a, b) => { const ra = rank(a), rb = rank(b), n = a.length, m = (n - 1) / 2; let s = 0, sa = 0, sb = 0; for (let i = 0; i < n; i++) { s += (ra[i] - m) * (rb[i] - m); sa += (ra[i] - m) ** 2; sb += (rb[i] - m) ** 2; } return s / Math.sqrt(sa * sb); };

/* ---------------- the data files ---------------- */
{
  const R = ref.listings, sum = (a) => a.reduce((s, v) => s + v, 0), count = (a) => a.reduce((m, v) => (m[v] = (m[v] || 0) + 1, m), {});
  ok('listings10.js: 10,000 listings; the sums of age, km, price (hundredths of a lakh) and list price equal the CSV table', L.n === 10000 && sum(L.age) === R.sum_age && sum(L.km) === R.sum_km && Math.round(sum(L.price) * 100) === R.sum_price_h && Math.abs(sum(L.new_price) - R.sum_new_price) < 1e-6,
    'age ' + sum(L.age) + ', km ' + sum(L.km));
  const sc = count(L.segment), kc = count(L.kind);
  ok('listings10.js: segments 3,768 / 2,245 / 1,973 / 1,218 / 796 and kinds 45 / 40 / 35 / 30 / 9,850 (150 suspicious = 1.5%) as the spine says', R.segment_counts.Hatchback === sc[0] && R.segment_counts.Sedan === sc[1] && R.segment_counts['Compact SUV'] === sc[2] && R.segment_counts.SUV === sc[3] && R.segment_counts.Luxury === sc[4] &&
    KN.every((k, i) => R.kind_counts[k] === kc[i]) && L.nSuspicious === 150 && R.suspicious === 150 && ML.kindCounts(L.kind, L.kind.map((_, i) => i)).join() === '45,40,35,30,9850');
  const rowOf = (i) => [L.segmentNames[L.segment[i]], L.new_price[i], L.age[i], L.km[i], L.price[i], KN[L.kind[i]]];
  ok('listings10.js: the first five and the last three rows equal the table (segment, list price, age, km, price, kind) and ids run 1 to 10,000', JSON.stringify([0, 1, 2, 3, 4].map(rowOf)) === JSON.stringify(R.first) && JSON.stringify([9997, 9998, 9999].map(rowOf)) === JSON.stringify(R.last) && L.id[0] === 1 && L.id[9999] === 10000);
  const buf = Buffer.alloc(8 * 5 * L.n); for (let i = 0; i < L.n; i++) [L.age[i], L.km[i], L.price[i], L.new_price[i], L.suspicious[i]].forEach((v, j) => buf.writeDoubleLE(v, 8 * (5 * i + j)));
  ok('listings10.js: SHA-256 of (age, km, price, new_price, is_suspicious) as float64 starts with b9eec7304ec1483c, the fingerprint of the table in the spine', crypto.createHash('sha256').update(buf).digest('hex').startsWith(R.sha256_prefix) && R.sha256_prefix === 'b9eec7304ec1483c' && F.data.sha256_prefix === R.sha256_prefix);
  const ctx = ML.listingContext(), raw = ML.listingRawLogs();
  ok('listingContext: mean (5.0581, 9.3257, -0.9245) and sd (2.7547, 0.4233, 0.5404) of the spine; the standardised matrix equals the Python one (first five rows and the last row to 1e-9), cached', maxAbs(ctx.mean, R.ctx_mean) < 1e-9 && maxAbs(ctx.sd, R.ctx_sd) < 1e-9 && maxAbs(ctx.X.slice(0, 5), R.ctx_first) < 1e-9 && maxAbs(ctx.X[9999], R.ctx_rows_9999) < 1e-9 &&
    same(ctx.mean.map((v) => +v.toFixed(4)), F.context_features.mean) && same(ctx.sd.map((v) => +v.toFixed(4)), F.context_features.sd) && ML.listingContext() === ctx, 'max diff ' + sci(maxAbs(ctx.X.slice(0, 5), R.ctx_first)));
  ok('listingRawLogs: age, ln km_k, ln price, ln list price, each standardised, equal s10_lib.X_std (first five rows and the last row to 1e-9)', raw.X.length === 10000 && raw.X[0].length === 4 && maxAbs(raw.X.slice(0, 5), R.raw_first) < 1e-9 && maxAbs(raw.X[9999], R.raw_last) < 1e-9, 'max diff ' + sci(maxAbs(raw.X.slice(0, 5), R.raw_first)));
  const mk = F.data.median_by_kind, med = (a) => { const s = a.slice().sort((p, q) => p - q), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  let okMed = true; for (let k = 0; k < 5; k++) { const idx = L.kind.map((v, i) => (v === k ? i : -1)).filter((i) => i >= 0), nm = KN[k] === 'normal' ? 'normal' : KN[k]; okMed = okMed && +med(idx.map((i) => L.km_k[i])).toFixed(2) === mk[nm].km_k && +med(idx.map((i) => L.price[i])).toFixed(2) === mk[nm].price && med(idx.map((i) => L.age[i])) === mk[nm].age; }
  ok('median age, km (thousand) and price of every kind equal the spine (bait 4, 48.0, 1.84; rollback 7, 6.3, 2.98; price typo 5, 51.3, 6.30; km typo 4, 254.65, 3.88; genuine 5, 50.7, 4.25)', okMed);
  const P = ML.pinnedScores('lof75'); P[0] = -1;
  ok('pinnedScores returns a copy, the 15 names are there, the this-month arrays have 5,000 elements, an unknown name throws', ML.pinnedScores('lof75')[0] !== -1 && ML.PINNED10_NAMES.length === 15 && ML.PINNED10_NAMES.every((n) => ML.pinnedScores(n).length === (/now_half/.test(n) ? 5000 : 10000)) && (() => { try { ML.pinnedScores('nope'); } catch (e) { return true; } return false; })());
}

/* ---------------- statistical baselines ---------------- */
{
  const T = F.univariate.masking_toy, u = ML.univariate(ML.MASKING_TOY);
  ok('masking toy by hand: mean 11.38, sd 14.562, z of 41 is 2.034 and of 40 is 1.965 (both below 3: missed), median 4.15, MAD 0.15', same([u.mean, u.sd, u.z[8], u.z[9]].map(f3), [T.mean, T.sd_population, T.z_of_41, T.z_of_40]) && u.median === 4.15 && Math.abs(u.mad - 0.15) < 1e-12 && u.nZ3 === 0 && u.maxAbsZ < 3,
    'z ' + u.z[8].toFixed(4) + ', ' + u.z[9].toFixed(4));
  ok('masking toy by hand: robust z is 165.7 for 41 and 161.2 for 40; Q1 4.025, Q3 4.275, IQR 0.25, upper fence 4.65; the two prices are the only ones outside the fences', +u.robustZ[8].toFixed(1) === T.robust_z_of_41 && +u.robustZ[9].toFixed(1) === T.robust_z_of_40 && u.q1 === T.q1 && u.q3 === T.q3 && Math.abs(u.iqr - T.iqr) < 1e-12 && Math.abs(u.upperFence - T.upper_fence) < 1e-12 && u.nIqr === 2 && u.nRobust35 === 2 && u.iqrDist[8] > 0 && u.iqrDist[0] === 0);
  const far = Array(9).fill(0).concat([1e9]);
  ok('largest |z| with n points: (n-1)/sqrt(n) = 1.789, 2.846, 4.249, 9.900 for n = 5, 10, 20, 100 (the spine; exact for the SAMPLE sd, ddof 1) and sqrt(n-1) = 2.000, 3.000, 4.359, 9.950 for the POPULATION sd (ddof 0, the sd of ML.zScores); each is reached when one point is far away',
    [5, 10, 20, 100].every((n) => +ML.zBound(n).toFixed(3) === F.univariate.max_abs_z_bound[n]) && same([5, 10, 20, 100].map((n) => f3(ML.zBound(n, 0))), [2, 3, 4.359, 9.95]) && Math.abs(Math.max(...ML.zScores(far, { ddof: 1 }).map(Math.abs)) - ML.zBound(10)) < 1e-6 && Math.abs(Math.max(...ML.zScores(far).map(Math.abs)) - ML.zBound(10, 0)) < 1e-6);
  let worst = 0, worst0 = 0; const r = ML.rng(7);
  for (let t = 0; t < 200; t++) { const n = 3 + Math.floor(r() * 40), x = Array.from({ length: n }, () => Math.exp(2 * r.normal())); worst = Math.max(worst, Math.max(...ML.zScores(x, { ddof: 1 }).map(Math.abs)) - ML.zBound(n)); worst0 = Math.max(worst0, Math.max(...ML.zScores(x).map(Math.abs)) - ML.zBound(n, 0)); }
  ok('property: over 200 random samples no |z| exceeds the bound (sample sd: (n-1)/sqrt(n); population sd: sqrt(n-1)); with 10 points a value can never exceed z = 3', worst < 1e-9 && worst0 < 1e-9 && ML.zBound(10, 0) <= 3, 'largest excess ' + sci(Math.max(worst, worst0)));
  const rz = ML.robustZ([1, 1, 1, 1, 5]), id = ML.iqrFenceDistance([1, 1, 1, 1, 5]);
  ok('MAD = 0 and IQR = 0: robust z is 0 at the median and infinite elsewhere, the fence distance is 0 inside and infinite outside, a constant column has z = 0', rz[0] === 0 && rz[4] === Infinity && id[0] === 0 && id[4] === Infinity && ML.zScores([3, 3, 3]).every((v) => v === 0));
  // the three baselines on the listings reproduce the pinned arrays digit for digit (4 decimals)
  const cols = [L.price, L.km_k, L.age], lg = [L.price.map(Math.log), L.km_k.map(Math.log), L.age];
  const pairs = [['z_max', ML.baselineScore(cols, 'z')], ['robust_z_max', ML.baselineScore(cols, 'robust')], ['iqr', ML.baselineScore(cols, 'iqr')], ['z_max_log', ML.baselineScore(lg, 'z')], ['robust_z_max_log', ML.baselineScore(lg, 'robust')]];
  ok('baselineScore on the listings reproduces the five pinned baseline arrays (z, robust z, IQR; z and robust z on logs) to the 4th decimal', pairs.every(([nm, s]) => maxAbs(s, ML.pinnedScores(nm)) <= 5.001e-5), pairs.map(([nm, s]) => nm + ' ' + sci(maxAbs(s, ML.pinnedScores(nm)))).join(', '));
  const cnt = F.univariate.columns; let okc = true; const note = [];
  for (const [c, x] of [['price', L.price], ['km_k', L.km_k], ['age', L.age]]) { const v = ML.univariate(x); okc = okc && v.nZ3 === cnt[c].z_gt_3 && v.nRobust35 === cnt[c]['robust_gt_3.5'] && v.nIqr === cnt[c].iqr_outside; note.push(c + ' ' + v.nZ3 + '/' + v.nRobust35 + '/' + v.nIqr); }
  ok('flag counts on the raw columns: price 220 (z>3), 608 (robust>3.5), 711 (IQR); km 128, 261, 394; age 0, 0, 0 as in the spine', okc, note.join(', '));
  const lc = F.univariate.columns_log; const vp = ML.univariate(lg[0]), vk = ML.univariate(lg[1]);
  ok('flag counts on log price and log km: 31 / 17 / 144 and 34 / 12 / 100', vp.nZ3 === lc.price.z_gt_3 && vp.nRobust35 === lc.price['robust_gt_3.5'] && vp.nIqr === lc.price.iqr_outside && vk.nZ3 === lc.km_k.z_gt_3 && vk.nRobust35 === lc.km_k['robust_gt_3.5'] && vk.nIqr === lc.km_k.iqr_outside);
  const rp = ML.rankPct([3, 1, 2, 2]), ra = ML.rankAverage([[1, 2, 3, 4], [4, 3, 2, 1]]);
  ok('rankPct uses average ranks for ties (pandas rank(pct=True)); rankAverage is the mean of the rank percentiles', same(rp, [1, 0.25, 0.625, 0.625]) && ra.every((v) => v === 0.625));
}

/* ---------------- Local Outlier Factor ---------------- */
{
  const toy = ML.LOF_TOY, T8 = F.lof_toy_8_points;
  for (const k of [2, 3]) {
    const res = ML.lof(toy.x, k), t = T8['k' + k], names = toy.names, sk = ref.lof_toy['k' + k];
    ok('LOF on the eight points, k = ' + k + ': equals scikit-learn to 1e-12 and the spine to 3 decimals (' + names.map((nm, i) => nm + ' ' + res.lof[i].toFixed(3)).join(', ') + ')', maxAbs(res.lof, sk) < 1e-12 && names.every((nm, i) => f3(res.lof[i]) === t.lof_textbook[nm]),
      'max diff to scikit-learn ' + sci(maxAbs(res.lof, sk)));
    ok('LOF on the eight points, k = ' + k + ': k-distances, neighbour sets (ties included) and local reachability densities equal the spine', names.every((nm, i) => res.kDistance[i] === t.k_distance[nm] && [...res.neighbours[i]].map((j) => names[j]).sort().join('') === t.neighbours[nm] && +res.lrd[i].toFixed(4) === t.lrd[nm]));
  }
  { const r2 = ML.lof(toy.x, 2); ok('LOF toy k = 2: A to D are 1.000, E is 3.667 and G is 1.292 although E and G are both 5 away from their nearest point; ranking E, G, A..D, H, F', f3(r2.lof[4]) === 3.667 && f3(r2.lof[6]) === 1.292 && r2.lof.slice(0, 4).every((v) => f3(v) === 1) && ML.rankOrder(r2.lof).map((i) => toy.names[i]).join('') === 'EGABCDHF'); }
  const S = ref.lof_sample, ks = Object.keys(S.k); let md = 0; for (const k of ks) md = Math.max(md, maxAbs(ML.lofScores(S.X, +k), S.k[k]));
  ok('LOF on 300 listings (context features), k = ' + ks.join(', ') + ': equals scikit-learn (max difference ' + sci(md) + ')', md < 1e-12);
  const fit = ML.lof(S.X, 20), qs = S.query.map((q) => ML.lofQuery(fit, q).lof);
  ok('lofQuery (a new point against the fitted rows) equals scikit-learn LocalOutlierFactor(novelty=True).score_samples negated on 25 new points', maxAbs(qs, S.novelty_k20) < 1e-12, 'max diff ' + sci(maxAbs(qs, S.novelty_k20)));
  ok('sample data: ML.listingContext rows of the sample equal the Python features (so the live LOF sees what scikit-learn saw)', maxAbs(S.rows.map((i) => ML.listingContext().X[i]), S.X) < 1e-9);
  // ties
  const lat = ref.lof_lattice; let tie = [];
  for (const k of [3, 5]) tie.push('k=' + k + ': textbook ' + maxAbs(ML.lofScores(lat.X, k), lat['k' + k]).toFixed(3) + ', ties by index ' + maxAbs(ML.lofScores(lat.X, k, { ties: 'index' }), lat['k' + k]).toFixed(3));
  ok('ties (6 x 6 lattice, informational): ties by index equals scikit-learn at k = 3, the textbook (all tied points are neighbours) differs from it; at k = 5 scikit-learn\'s search order is not strictly by index', maxAbs(ML.lofScores(lat.X, 3, { ties: 'index' }), lat.k3) < 1e-12 && maxAbs(ML.lofScores(lat.X, 3), lat.k3) > 1e-3 && ML.lof(lat.X, 3).neighbours.every((a) => a.length >= 3) && ML.lof(lat.X, 3, { ties: 'index' }).neighbours.every((a) => a.length === 3), tie.join('; '));
  // properties
  const r = ML.rng(3), P = Array.from({ length: 120 }, () => [r.normal(), r.normal()]), base = ML.lofScores(P, 10);
  ok('LOF is unchanged by scaling every coordinate and by reordering the rows; a far point has a large LOF and the middle of a blob is near 1', maxAbs(ML.lofScores(P.map((q) => [7 * q[0], 7 * q[1]]), 10), base) < 1e-8 && (() => { const perm = ML.rng(1).shuffle(P.map((_, i) => i)), s2 = ML.lofScores(perm.map((i) => P[i]), 10); return perm.every((i, j) => Math.abs(s2[j] - base[i]) < 1e-9); })() &&
    ML.lofScores(P.concat([[12, 12]]), 10)[120] > 5 && base.sort((a, b) => a - b)[60] < 1.1);
  const dup = ML.lofScores([[0, 0], [0, 0], [0, 0], [1, 1], [1, 1], [5, 5], [5, 6]], 2);
  ok('duplicate points (distance 0) give finite LOF values (the 1e-10 guard of scikit-learn)', dup.every((v) => isFinite(v) && v > 0), dup.map((v) => v.toFixed(2)).join(' '));
  const ex = ML.lofExplain(ML.lof(toy.x, 2), 4);
  ok('lofExplain(E, k = 2): the arithmetic of the spine (k-distance 6, neighbours D at 5 and C at 6 with reach 5 and 6, lrd 2/11 = 0.1818, mean neighbour lrd 0.6667, LOF 3.667) and the ratios average to the LOF', ex.kDistance === 6 && ex.neighbours.length === 2 && ex.neighbours.map((q) => q.reach).join() === '5,6' && ex.neighbours.map((q) => toy.names[q.j]).join('') === 'DC' && +ex.lrd.toFixed(4) === 0.1818 && +ex.meanLrdOther.toFixed(4) === 0.6667 && f3(ex.lof) === 3.667 &&
    Math.abs(ex.neighbours.reduce((s, q) => s + q.ratio, 0) / 2 - ex.lof) < 1e-12 && !ex.tied && ML.lofExplain(ML.lof(toy.x, 2), 6).neighbours.map((q) => toy.names[q.j]).sort().join('') === 'FH');
  const t1 = time(() => ML.lofScores(ML.listingContext().X.slice(0, 1500), 20)), t2 = time(() => ML.lofScores(ML.listingContext().X.slice(0, 3000), 75)), t3 = time(() => ML.lofScores(ML.listingContext().X, 75));
  timings.push('LOF k=20 on 1,500 listings ' + t1.ms.toFixed(0) + ' ms; LOF k=75 on 3,000 ' + t2.ms.toFixed(0) + ' ms; LOF k=75 on all 10,000 ' + t3.ms.toFixed(0) + ' ms');
  // the full 10,000 listings: LOF k = 75 equals the class run (pinned) to rounding of the stored scores
  const X10 = ML.listingContext().X, t4 = time(() => ML.lofScores(X10, 75, { ties: 'index' })), s20 = ML.lofScores(X10, 20, { ties: 'index' }), p75 = ML.pinnedScores('lof75'), p20 = ML.pinnedScores('lof20');
  const d75 = maxAbs(t4.r, p75), d20 = maxAbs(s20, p20), nd = (a, p) => a.filter((v, i) => Math.abs(v - p[i]) > 5.001e-5).length, nDup = (() => { const m = new Set(); let c = 0; X10.forEach((r) => { const k = r.join(); if (m.has(k)) c++; else m.add(k); }); return c; })();
  ok('LOF on all 10,000 listings (context features) with scikit-learn\'s tie rule ({ties: "index"}) equals the class scores of scikit-learn to the 4th decimal: k = 75 (largest difference ' + sci(d75) + ', ' + t4.ms.toFixed(0) + ' ms) and k = 20 (' + sci(d20) + ')', d75 <= 5.001e-5 && d20 <= 5.001e-5);
  ok('the listings hold ' + nDup + ' duplicate feature rows, so the textbook rule (all tied points are neighbours, the default of ML.lof) differs from scikit-learn there: ' + nd(t3.r, p75) + ' of 10,000 rows at k = 75 (largest ' + sci(maxAbs(t3.r, p75)) + ') and ' + nd(ML.lofScores(X10, 20), p20) + ' at k = 20; pass {ties: "index"} to reproduce the class run', nDup > 0 && nd(t3.r, p75) > 0 && nd(t3.r, p75) < 500 && maxAbs(t3.r, p75) < 0.02);
}

/* ---------------- Isolation Forest ---------------- */
{
  const C = ref.cn; let mc = 0; C.n.forEach((m, i) => { mc = Math.max(mc, Math.abs(ML.cFn(m) - C.c[i])); });
  ok('c(n) equals scikit-learn _average_path_length for n = 1..300, 500, 1,000 and 10,000 (largest difference ' + sci(mc) + '); c(2) 1, c(3) 1.207, c(8) 3.296, c(10) 3.749, c(256) 10.245', mc < 1e-12 && Object.entries(F.isolation.c_n).every(([m, v]) => f3(ML.cFn(+m)) === v));
  const ex = F.isolation.score_formula_examples, c = ML.cFn(256);
  ok('score formula: E[h] = c gives 0.5, c(256)/4 gives 0.841, c(256)/2 gives 0.707, 2 c(256) gives 0.25', f3(ML.iforestScore(c, 256)) === ex['E_h=c(n)'] && f3(ML.iforestScore(c / 4, 256)) === ex['E_h=c(256)/4'] && f3(ML.iforestScore(c / 2, 256)) === ex['E_h=c(256)/2'] && f3(ML.iforestScore(2 * c, 256)) === ex['E_h=2*c(256)']);
  const toy = F.isolation.toy_1d, tv = toy.points, E = ML.iforestExpected1D(tv), mcE = tv.map((v) => toy.expected_path_length_20000_trees_no_depth_limit[v.toFixed(1)]);
  ok('exact expected path length of 1, 2, 3, 4, 5, 6, 7, 20 (' + E.map((v) => v.toFixed(3)).join(', ') + ') agrees with the 20,000-tree values of the spine within their Monte Carlo error (0.02); 20 is 1.37 and scores 0.750', maxAbs(E, mcE) < 0.02 && f3(E[7]) === 1.368 && f3(ML.iforestScore(E[7], 8)) === 0.75 && tv.every((v, i) => Math.abs(ML.iforestScore(E[i], 8) - toy.score[v.toFixed(1)]) < 0.003), 'largest difference ' + maxAbs(E, mcE).toFixed(3));
  ok('exact expectation, small cases: two points are isolated by one cut (1), three equally spaced points 1, 2, 3 give 1.5 + ... (end points 1 + 0.5 x 1 = 1.5, middle 2)', Math.abs(ML.iforestExpected1D([1, 2])[0] - 1) < 1e-12 && Math.abs(ML.iforestExpected1D([1, 2, 3])[0] - 1.5) < 1e-12 && Math.abs(ML.iforestExpected1D([1, 2, 3])[1] - 2) < 1e-12 && ML.iforestExpected1D([5, 5, 5])[0] === ML.cFn(3));
  const mcF = time(() => ML.iforest(tv, { nTrees: 20000, maxSamples: 8, maxDepth: Infinity, seed: 5 })), mcP = mcF.r.pathLengths(tv);
  ok('a JS forest of 20,000 trees on the toy (no depth limit) converges to the exact expectation (largest difference ' + maxAbs(mcP, E).toFixed(3) + ', Monte Carlo error about 0.01 to 0.02)', maxAbs(mcP, E) < 0.06 && mcF.r.psi === 8 && mcF.r.c === ML.cFn(8) && Math.abs(mcF.r.score(20) - 0.75) < 0.02);
  let sum = 0, N = 20000; const rg = ML.rng(9); for (let t = 0; t < N; t++) sum += ML.iforestIsolate(tv.map((v) => [v]), 7, { rng: rg }).pathLength;
  ok('the step API (cuts that isolate the point 20) averages to the exact expectation: ' + (sum / N).toFixed(3) + ' against ' + E[7].toFixed(3), Math.abs(sum / N - E[7]) < 0.03);
  // step API invariants
  let inv = true; const r3 = ML.rng(4), P2 = Array.from({ length: 40 }, () => [r3.normal(), r3.normal()]);
  for (let s = 0; s < 30; s++) {
    const tgt = s % 40, o = ML.iforestIsolate(P2, tgt, { rng: r3 }); let before = 40, lo = o.bounds.lo.slice(), hi = o.bounds.hi.slice();
    for (const st of o.steps) { inv = inv && st.before === before && st.after + st.removed.length === before && st.cut >= st.lo && st.cut < st.hi && (st.side === 'low' ? P2[tgt][st.feature] <= st.cut : P2[tgt][st.feature] > st.cut) && !st.removed.includes(tgt) && st.region.lo.every((v, j) => v >= lo[j]) && st.region.hi.every((v, j) => v <= hi[j]) && P2[tgt].every((v, j) => v >= st.region.lo[j] && v <= st.region.hi[j]); before = st.after; lo = st.region.lo; hi = st.region.hi; }
    inv = inv && o.leafSize === 1 && o.leafRows.length === 1 && o.leafRows[0] === tgt && o.cuts === o.steps.length && Math.abs(o.pathLength - o.cuts) < 1e-12;
  }
  ok('step API invariants over 30 isolations in 2-D: each cut lies between the node\'s minimum and maximum, the target stays on its side, the box shrinks around it, the last node holds the target alone, path length = number of cuts', inv);
  const dups = ML.iforestIsolate([[1], [1], [1], [2]], 3, { seed: 1 }), dd = ML.iforestIsolate([[1], [1], [1]], 0, { seed: 1 });
  ok('identical rows cannot be separated: the cutting stops and c(size) is added (three identical rows: 0 cuts, path length c(3) = 1.207; the lone point 2 among three 1s is isolated in 1 cut)', dd.cuts === 0 && dd.leafSize === 3 && Math.abs(dd.pathLength - ML.cFn(3)) < 1e-12 && dups.cuts === 1 && dups.leafSize === 1);
  const tf = ML.iforest(P2, { nTrees: 10, seed: 3, maxSamples: 16 }); let leafOk = tf.trees.every((tr) => { let s = 0; for (let i = 0; i < tr.feature.length; i++) if (tr.feature[i] < 0) s += tr.size[i]; return s === 16 && tr.size[0] === 16; });
  ok('forest structure: psi = min(maxSamples, n), the leaves of every tree hold psi rows between them, the default depth limit is ceil(log2(psi)), a tree is never deeper than that', leafOk && tf.psi === 16 && tf.maxDepth === 4 && ML.iforest(P2, { nTrees: 2 }).psi === 40 && ML.iforest(P2, { nTrees: 2 }).maxDepth === 6 && (() => { const dep = (tr, id = 0) => (tr.feature[id] < 0 ? 0 : 1 + Math.max(dep(tr, tr.left[id]), dep(tr, tr.right[id]))); return tf.trees.every((tr) => dep(tr) <= 4); })());
  const a1 = ML.iforest(P2, { nTrees: 30, seed: 11 }).scores(P2), a2 = ML.iforest(P2, { nTrees: 30, seed: 11 }).scores(P2), a3 = ML.iforest(P2, { nTrees: 30, seed: 12 }).scores(P2);
  ok('the same seed gives the same forest, another seed another one; scores lie between 0 and 1; a far point scores highest', maxAbs(a1, a2) === 0 && maxAbs(a1, a3) > 0 && a1.every((v) => v > 0 && v < 1) && (() => { const f = ML.iforest(P2.concat([[9, 9]]), { nTrees: 100, seed: 2 }), s = f.scores(P2.concat([[9, 9]])); return s[40] === Math.max(...s) && f.score([9, 9]) === s[40]; })());
  const S = ref.iforest_sample, tm = time(() => ML.iforest(S.X, { nTrees: 200, seed: 1 })), sc = tm.r.scores(S.X), mad = sc.reduce((s, v, i) => s + Math.abs(v - S.mean_score[i]), 0) / sc.length, sp = spearman(sc, S.mean_score);
  const meanSd = S.sd_over_seeds.reduce((a, b) => a + b, 0) / S.sd_over_seeds.length;
  ok('a fresh JS forest (200 trees, 256 per tree) on 600 listings vs the scikit-learn expectation (mean of 20 seeds): rank correlation ' + sp.toFixed(3) + ' (at least 0.97), mean absolute score difference ' + mad.toFixed(4) + ' (at most 0.012; one scikit-learn seed differs by about ' + meanSd.toFixed(4) + ')', sp > 0.97 && mad < 0.012 && Math.abs(sc.reduce((s, v, i) => s + v - S.mean_score[i], 0) / sc.length) < 0.005);
  const flagged = (s, p) => { const top = ML.topK(s, 30); return top.filter((i) => p[i] === 1).length; };
  timings.push('Isolation Forest, 200 trees x 256 rows, build and score 600 listings ' + tm.ms.toFixed(0) + ' ms');
  const fit10k = time(() => ML.iforest(ML.listingContext().X, { nTrees: 200, seed: 0 })), sc10k = fit10k.r.scores(ML.listingContext().X), p100 = ML.precisionAtK(y, sc10k, 100), cls = F.model_based.if_seeds_p100;
  timings.push('Isolation Forest, 200 trees x 256 rows on the 10,000 listings: build ' + fit10k.ms.toFixed(0) + ' ms');
  ok('on all 10,000 listings a fresh JS forest (seed 0, 200 trees) gets precision@100 ' + p100.toFixed(2) + ' and ' + flagged(S.mean_score, S.planted) + ' of 30 in the scikit-learn expectation; the class run has 0.48 (seeds 0 to 9: ' + Math.min(...cls) + ' to ' + Math.max(...cls) + '): the JS value must lie in the range scikit-learn gives over seeds (0.30 to 0.60 allowed)', p100 >= 0.3 && p100 <= 0.6 && Math.min(...sc10k) > 0.3 && Math.max(...sc10k) < 0.8,
    'scores run ' + Math.min(...sc10k).toFixed(3) + ' to ' + Math.max(...sc10k).toFixed(3) + ' (class: 0.395 to 0.720)');
}

/* ---------------- one-class SVM ---------------- */
{
  const O = ref.ocsvm_toy; let worst = 0, worstD = 0, nsvDiff = 0, holds = true; const lines = [];
  for (const f of O.fits) {
    const m = ML.ocsvm(O.X, { nu: f.nu, gamma: f.gamma, tol: 1e-6 }), dq = maxAbs(m.decisionMany(O.T), f.exact.dec_query), dt = maxAbs(m.decisionTrain, f.exact.dec_train);
    worst = Math.max(worst, dq, dt); nsvDiff = Math.max(nsvDiff, Math.abs(m.nSV - f.exact.nsv)); holds = holds && m.nuHolds && m.converged && Math.abs(m.gamma - f.exact.gamma_used) < 1e-12; worstD = Math.max(worstD, maxAbs(m.decisionMany(O.T), f.default.dec_query));
    lines.push('nu ' + f.nu + ', gamma ' + f.gamma + ': ' + m.nSV + ' support vectors (scikit-learn ' + f.exact.nsv + '), ' + m.nFlagged + ' flagged');
  }
  ok('one-class SVM on a fixed 2-D toy (nu 0.05 and 0.2, gamma scale and 0.5): decision values equal scikit-learn (tol 1e-8) to ' + sci(worst) + ' (required 1e-3); support-vector counts differ by at most ' + nsvDiff + ' (required 2); gamma scale is scikit-learn\'s', worst < 1e-3 && nsvDiff <= 2 && holds, lines.join('; '));
  ok('against scikit-learn\'s DEFAULT tolerance (1e-3) the difference is larger, as expected (largest ' + sci(worstD) + '): that run is itself only accurate to about 1e-3', worstD < 3e-3);
  const S = ref.ocsvm_sample; let w2 = 0, n2 = 0, h2 = true; const out2 = [];
  for (const f of S.fits) { const t = time(() => ML.ocsvm(S.X, { nu: f.nu })); const m = t.r; w2 = Math.max(w2, maxAbs(m.decisionTrain, f.dec_train)); n2 = Math.max(n2, Math.abs(m.nSV - f.nsv)); h2 = h2 && m.nuHolds && m.converged && Math.abs(m.gamma - f.gamma_used) < 1e-12; out2.push('nu ' + f.nu + ': ' + m.nSV + ' support vectors, ' + m.nFlagged + ' flagged, ' + t.ms.toFixed(0) + ' ms'); timings.push('one-class SVM, 400 listings, nu ' + f.nu + ': ' + t.ms.toFixed(0) + ' ms, ' + m.iter + ' iterations'); }
  ok('one-class SVM on 400 listings (context features, nu 0.02 and 0.1, gamma scale = ' + (1 / 3).toFixed(4) + '-ish): decision values equal scikit-learn to ' + sci(w2) + ', support-vector counts differ by at most ' + n2, w2 < 1e-3 && n2 <= 2 && h2, out2.join('; '));
  // the nu property over a grid: outlier share <= nu <= support-vector share
  let prop = true, cases = 0, minGap = 1; const r = ML.rng(8), blob = Array.from({ length: 200 }, () => [r.normal(), r.normal()]).concat(Array.from({ length: 8 }, () => [(r() < 0.5 ? -1 : 1) * (4 + 3 * r()), (r() < 0.5 ? -1 : 1) * (4 + 3 * r())]));
  for (const nu of [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]) for (const gamma of [0.05, 0.3, 'scale', 1, 5]) { const m = ML.ocsvm(blob, { nu, gamma }); cases++; prop = prop && m.nuHolds && m.outlierShare <= nu + 1 / blob.length + 1e-9 && m.svShare >= nu - 1e-9 && m.converged; minGap = Math.min(minGap, m.svShare - nu); }
  ok('nu property (outlier share <= nu <= support-vector share) holds in all ' + cases + ' fits of 208 points over nu 0.01 to 0.5 and gamma 0.05 to 5 (smallest gap support-vector share minus nu: ' + minGap.toFixed(4) + ')', prop);
  const big = ML.ocsvm(blob, { nu: 0.2, gamma: 'scale' });
  ok('with nu = 0.2 about a fifth of the points are flagged and the share of support vectors is at least nu', big.outlierShare > 0.1 && big.outlierShare <= 0.2 + 1 / 208 && big.svShare >= 0.2 && big.atBound <= 0.2 * 208 + 1e-6 && big.flagged.length === big.nFlagged, 'flagged ' + (100 * big.outlierShare).toFixed(1) + '%, support vectors ' + (100 * big.svShare).toFixed(1) + '%');
  ok('bad input: nu 0 and gamma 0 throw; the predict sign follows the decision function', (() => { try { ML.ocsvm(blob, { nu: 0 }); } catch (e) { try { ML.ocsvm(blob, { gamma: 0 }); } catch (e2) { return true; } } return false; })() && blob.slice(0, 20).every((x) => (big.decision(x) < 0 ? -1 : 1) === big.predict(x)));
}

/* ---------------- alert-budget metrics ---------------- */
{
  const M = ref.metrics, ys = M.y, sc = M.score;
  ok('average precision and ROC AUC equal scikit-learn on 500 scores with many ties (' + M.distinct_scores + ' distinct values): ' + ML.averagePrecision(ys, sc).toFixed(6) + ' and ' + ML.rocAuc(ys, sc).toFixed(6), Math.abs(ML.averagePrecision(ys, sc) - M.ap) < 1e-12 && Math.abs(ML.rocAuc(ys, sc) - M.auc) < 1e-12);
  ok('precision and recall at k = 1, 10, 50, 100, 400 and the first 20 rows of the ranking equal numpy (np.argsort(-score, kind="stable")): ties go to the lower row number', Object.entries(M.at_k).every(([k, v]) => Math.abs(ML.precisionAtK(ys, sc, +k) - v.precision) < 1e-12 && Math.abs(ML.recallAtK(ys, sc, +k) - v.recall) < 1e-12) && same(ML.topK(sc, 20), M.top20) && same(ML.alertTopK(sc, 20), M.top20));
  const hc = ML.hitsCurve(ys, sc, 400);
  ok('hitsCurve gives precision and recall at every k in one pass and agrees with precisionAtK and recallAtK', [1, 10, 50, 100, 400].every((k) => Math.abs(hc.precision[k] - ML.precisionAtK(ys, sc, k)) < 1e-12 && Math.abs(hc.recall[k] - ML.recallAtK(ys, sc, k)) < 1e-12) && hc.hits[0] === 0 && hc.hits.every((h, k) => k === 0 || (h - hc.hits[k - 1] === 0 || h - hc.hits[k - 1] === 1)));
  ok('ranking: NaN scores come last, equal scores keep row order; precision@k on random scores is near the base rate; a perfect score gives precision 1 and recall k / positives', same(ML.rankOrder([1, NaN, 3, 3, 2]), [2, 3, 4, 0, 1]) && ML.precisionAtK([1, 1, 0, 0], [4, 3, 2, 1], 2) === 1 && ML.recallAtK([1, 1, 0, 0], [4, 3, 2, 1], 1) === 0.5 && Number.isNaN(ML.rocAuc([1, 1], [1, 2])) && Number.isNaN(ML.recallAtK([0, 0], [1, 2], 1)));
  ok('quotaSelect: the top a of the primary score, then the best b of the secondary not already chosen', same(ML.quotaSelect([9, 8, 7, 1, 2, 3], [0, 9, 0, 8, 7, 0], 2, 2), [0, 1, 3, 4]) && same(ML.quotaSelect([1, 2, 3], [3, 2, 1], 0, 2), [0, 1]) && same(ML.quotaSelect([1, 2, 3], [3, 2, 1], 3, 2), [2, 1, 0]));
  const s = ML.listingSample(1500, 10), s2 = ML.listingSample(1500, 10), s3 = ML.listingSample(1500, 11);
  ok('listingSample: 1,500 distinct genuine rows (ascending, all genuine) and the 150 planted rows, the same call gives the same rows, another seed other rows', s.genuine.length === 1500 && new Set(s.genuine).size === 1500 && s.genuine.every((i, j) => (j === 0 || i > s.genuine[j - 1]) && kind[i] === 4) && s.planted.length === 150 && s.planted.every((i) => kind[i] < 4) && s.all.length === 1650 && same(s.genuine, s2.genuine) && !same(s.genuine, s3.genuine) && same(ML.sampleRows(20, 5, 3), ML.sampleRows(20, 5, 3)) && ML.sampleRows(10, 20, 1).length === 10);
}

/* ---------------- the class numbers, reproduced from the pinned scores ---------------- */
{
  const rowFor = (name, k) => { const s = ML.pinnedScores(name), t = ML.topK(s, k || 100); return { p: ML.precisionAtK(y, s, k || 100), r: ML.recallAtK(y, s, k || 100), ap: ML.averagePrecision(y, s), auc: ML.rocAuc(y, s), kinds: ML.kindCounts(kind, t) }; };
  const claim = (c) => [c.precision_at_k, c.recall_at_k, c.average_precision, c.roc_auc, ...KN.map((k) => c.kinds_in_top_k[k])];
  const mine = (r) => [f3(r.p), f3(r.r), f3(r.ap), f3(r.auc), ...r.kinds];
  const U = F.univariate, Mb = F.model_based;
  const table = [['z_max', U.scorecard[0]], ['robust_z_max', U.scorecard[1]], ['iqr', U.scorecard[2]], ['z_max_log', U.scorecard_on_logs[0]], ['robust_z_max_log', U.scorecard_on_logs[1]], ['lof20', Mb.scorecard[0]], ['lof75', Mb.scorecard[1]], ['iforest_seed0', Mb.scorecard[2]], ['ocsvm_nu0.02', Mb.scorecard[3]],
    ['lof75_raw', Mb.on_raw_columns[0]], ['iforest_raw_seed0', Mb.on_raw_columns[1]], ['ocsvm_raw', Mb.on_raw_columns[2]], ['residual_robust_z', Mb.price_residual_robust_z]];
  let bad = [];
  for (const [nm, c] of table) { const m = mine(rowFor(nm)), cc = claim(c); if (!same(m, cc)) bad.push(nm + ' ' + m.join('/') + ' vs ' + cc.join('/')); }
  ok('all 13 scorecard rows of the spine (precision, recall, AP, ROC AUC to 3 decimals and the kinds found, at k = 100) are reproduced exactly from the pinned scores, with ties by row number', bad.length === 0, bad.join('; '));
  const pin = ref.pinned; let badp = [];
  for (const nm of ML.PINNED10_NAMES.filter((n) => !/now_half/.test(n))) { const r = rowFor(nm), p = pin[nm]; if (!(Math.abs(r.ap - p.ap) < 1e-12 && Math.abs(r.auc - p.auc) < 1e-12 && r.p === p.precision && Math.abs(r.r - p.recall) < 1e-12 && same(r.kinds, p.kinds))) badp.push(nm); }
  ok('the JS metrics of every pinned array equal scikit-learn on the same numbers (average precision and ROC AUC to 1e-12, an independent Python decode of pinned10.js), so the file encoding is lossless', badp.length === 0, badp.join(', '));
  const lg = [ML.listings().price.map(Math.log), ML.listings().km_k.map(Math.log), ML.listings().age], iq = ML.baselineScore(lg, 'iqr'), cl = U.scorecard_on_logs[2];
  const ri = { p: ML.precisionAtK(y, iq, 100), r: ML.recallAtK(y, iq, 100), ap: ML.averagePrecision(y, iq), auc: ML.rocAuc(y, iq), kinds: ML.kindCounts(kind, ML.topK(iq, 100)) };
  ok('IQR fences on log price, log km and age (computed live): 0.51 / 0.34 / 0.323 / 0.704 and kinds 3, 17, 24, 7, 49 as in the spine', same(mine(ri), claim(cl)), mine(ri).join('/'));
  const a = ML.rankAverage([ML.pinnedScores('lof75'), ML.pinnedScores('iforest_seed0'), ML.pinnedScores('ocsvm_nu0.02')]), ra = { p: ML.precisionAtK(y, a, 100), r: ML.recallAtK(y, a, 100), ap: ML.averagePrecision(y, a), auc: ML.rocAuc(y, a), kinds: ML.kindCounts(kind, ML.topK(a, 100)) };
  ok('the rank average of LOF k=75, Isolation Forest and one-class SVM: 0.75 / 0.5 / 0.706 / 0.985, kinds 3, 33, 31, 8, 25: worse than LOF alone (1.00)', same(mine(ra), claim(Mb.rank_average_lof_if_ocsvm)) && ra.p < 1, mine(ra).join('/'));
  let badc = [];
  for (const [label, nm] of [['robust z', 'robust_z_max'], ['LOF k=75', 'lof75'], ['Isolation Forest', 'iforest_seed0'], ['One-class SVM', 'ocsvm_nu0.02']]) { const s = ML.pinnedScores(nm), hc = ML.hitsCurve(y, s, 500); for (const [k, v] of Object.entries(F.precision_recall_at_k[label])) if (!(f3(hc.precision[+k]) === v.precision && f3(hc.recall[+k]) === v.recall)) badc.push(label + ' k=' + k); }
  ok('precision and recall at k = 10, 25, 50, 100, 150, 200, 300, 500 of robust z, LOF k=75, Isolation Forest and one-class SVM equal the spine (32 pairs); the recall at 100 can never exceed 100/150 = 0.667', badc.length === 0 && f3(100 / 150) === F.roc_vs_budget.max_possible_recall_at_100, badc.join(', '));
  const isf = ML.pinnedScores('iforest_seed0'), rb = F.roc_vs_budget;
  ok('ROC AUC flatters when positives are rare: the Isolation Forest has ROC AUC 0.950 and AP 0.318 but only 48 of its top 100 are suspicious; a random list has precision 0.015', f3(ML.rocAuc(y, isf)) === rb.if_roc_auc && f3(ML.averagePrecision(y, isf)) === rb.if_ap && ML.precisionAtK(y, isf, 100) === rb.if_p100 && rb.random_expected_p100 === 0.015 && L.nSuspicious / L.n === 0.015);
  // this month: listings 5,001 to 10,000
  const S = F.supervised, yn = y.slice(5000), kn = kind.slice(5000), rf = ML.pinnedScores('rf_now_half'), lof = ML.pinnedScores('lof75').slice(5000), oc = ML.pinnedScores('ocsvm_nu0.02').slice(5000), ifo = ML.pinnedScores('iforest_seed0').slice(5000);
  const sRow = (sel) => ({ p: sel.reduce((s, i) => s + yn[i], 0) / sel.length, r: sel.reduce((s, i) => s + yn[i], 0) / yn.reduce((a, b) => a + b, 0), kinds: ML.kindCounts(kn, sel) });
  const sCheck = (sel, c) => { const r = sRow(sel); return f3(r.p) === c.p_at_50 && f3(r.r) === c.recall_at_50 && same(r.kinds, KN.map((k) => c.kinds_in_top50[k] || 0)); };
  const cases = [['supervised random forest', ML.topK(rf, 50), S.supervised_rf], ['LOF k=75 this month', ML.topK(lof, 50), S.lof_k75], ['one-class SVM this month', ML.topK(oc, 50), S.one_class_svm], ['Isolation Forest this month', ML.topK(ifo, 50), S.isolation_forest],
    ['quota 40 forest + 10 LOF', ML.quotaSelect(rf, lof, 40, 10), S.quota_40_supervised_10_lof_k75], ['quota 40 forest + 10 one-class SVM', ML.quotaSelect(rf, oc, 40, 10), S.quota_40_supervised_10_one_class_svm], ['quota 40 forest + 10 Isolation Forest', ML.quotaSelect(rf, ifo, 40, 10), S.quota_40_supervised_10_isolation_forest],
    ['rank average forest + LOF', ML.topK(ML.rankAverage([rf, lof]), 50), S.rank_average_rf_and_lof_k75], ['rank average forest + one-class SVM', ML.topK(ML.rankAverage([rf, oc]), 50), S.rank_average_rf_and_one_class_svm], ['forest with the scores as features', ML.topK(ML.pinnedScores('rf_scores_as_features_now_half'), 50), S.supervised_rf_with_scores_as_features]];
  ok('the supervised experiment (this month, budget 50) is reproduced from the pinned scores: forest, LOF, one-class SVM, Isolation Forest, the three quotas, two rank averages and the forest with scores as features: precision, recall and kinds found of all ten rows', cases.every(([n, sel, c]) => sCheck(sel, c)), cases.filter(([n, sel, c]) => !sCheck(sel, c)).map(([n]) => n).join(', '));
  const rollbacks = (sel) => ML.kindCounts(kn, sel)[1], q = (b) => rollbacks(ML.quotaSelect(rf, lof, 50 - b, b));
  ok('the quota slider of the labels-combine page: 0 of the 17 rollbacks caught at quota 0, 5 at quota 10 (precision 1.00), 12 at quota 50; precision stays at 1.00 for quotas 10 and 50; 17 rollbacks and 75 suspicious this month', q(0) === 0 && q(10) === 5 && q(50) === 12 && sRow(ML.quotaSelect(rf, lof, 40, 10)).p === 1 && sRow(ML.quotaSelect(rf, lof, 0, 50)).p === 1 && ML.kindCounts(kn, kn.map((_, i) => i))[1] === 17 && yn.reduce((a, b) => a + b, 0) === S.now_suspicious,
    'rollbacks by quota 0, 5, 10, 20, 30, 40, 50: ' + [0, 5, 10, 20, 30, 40, 50].map(q).join(', '));
  ok('recall from a labelled sample (class numbers): 20 of 26 positives in the random sample of 2,000 are in the LOF top 100: estimated recall 0.769 against the true 0.667', F.recall_from_sample.caught_by_lof75_top100 === 20 && f3(20 / 26) === F.recall_from_sample.estimated_recall && F.recall_from_sample.true_recall === 0.667);
  const lofk = F.lof_top100_overlap_next_k;
  ok('class sweeps are in the file (class numbers, not recomputed here): LOF k 5 to 200 with the overlap rule (75 vs 100 share 91 of 100), one-class SVM nu and gamma sweeps, Isolation Forest seeds 0 to 9 (mean 0.44)', lofk['75_vs_100'] === 91 && F.model_based.lof_k_sweep['75'].p100 === 1 && F.model_based.lof_k_sweep['75'].ap === 0.98 && F.model_based.ocsvm_nu_sweep['0.02'].p100 === 0.86 && F.model_based['ocsvm_gamma_sweep_nu0.02_p100'].scale === 0.86 && F.model_based.if_seeds_p100.length === 10 && F.model_based.if_seeds_summary.mean === 0.44);
}

/* ---------------- numbers quoted in the page drafts (assets/sims.js) and in the header of ml-anomaly.js ---------------- */
{
  const base = [4.0, 4.2, 4.1, 3.9, 4.3, 4.1, 4.0, 4.2], one = ML.univariate(base.concat([41])), three = ML.univariate(base.concat([41, 40, 39]));
  ok('masking toy variants: one high price (41, n = 9) has z = 2.828 (below 3, still missed); with three high prices (41, 40, 39 among 11) the IQR upper fence is 48.05 and flags nothing, robust z is still 117 to 124', f3(one.z[8]) === 2.828 && one.z[8] < 3 && f3(three.upperFence) === 48.05 && three.nIqr === 0 && three.robustZ.slice(8).every((v) => v > 117 && v < 125) && f3(ML.univariate(base.concat([41, 40])).upperFence) === 4.65);
  const E3 = ML.iforestExpected1D([1, 2, 3, 4, 5, 6, 7, 20], { maxDepth: 3 }), E = ML.iforestExpected1D([1, 2, 3, 4, 5, 6, 7, 20]);
  ok('toy exact path lengths (header gotcha 7b): no depth limit 3.134, 4.006, 4.348, 4.479, 4.450, 4.212, 3.450, 1.368; depth limit 3 (scikit-learn for 8 points) 3.112, 3.869, 4.118, 4.221, 4.190, 4.033, 3.420, 1.368', same(E.map(f3), [3.134, 4.006, 4.348, 4.479, 4.45, 4.212, 3.45, 1.368]) && same(E3.map(f3), [3.112, 3.869, 4.118, 4.221, 4.19, 4.033, 3.42, 1.368]) && same(E.map((v) => f3(ML.iforestScore(v, 8))), [0.517, 0.431, 0.401, 0.39, 0.392, 0.412, 0.484, 0.75]));
  const X400 = ML.listingContext().X.slice(0, 400), oc = ML.ocsvm(X400, { nu: 0.02 });
  ok('one-class SVM on the first 400 listings at nu = 0.02 (gamma scale ' + oc.gamma.toFixed(4) + '): no point has f < 0 and 30 are support vectors: the flagged share is a bound, not an equality', oc.nFlagged === 0 && oc.nSV === 30 && oc.nuHolds && oc.nSV / 400 >= 0.02);
  const T = L.age.map((a, i) => i), same8 = T.filter((i) => L.age[i] === 8), same1 = T.filter((i) => L.age[i] === 1), uk = ML.univariate(L.km_k), up = ML.univariate(L.price);
  const few = (rows) => rows.filter((i) => L.km_k[i] <= 6);
  ok('anomaly-types draft: a listing of age 8 and 6 thousand km has km z-score -1.19; 1 of the 593 eight-year-old listings (0 of 578 genuine) and 30 of the 581 one-year-old listings have so few km', f3((6 - uk.mean) / uk.sd) === -1.191 && same8.length === 593 && few(same8).length === 1 && L.kind[few(same8)[0]] === 1 && same8.filter((i) => L.kind[i] === 4).length === 578 && few(same8.filter((i) => L.kind[i] === 4)).length === 0 && same1.length === 581 && few(same1).length === 30);
  const maxBy = (k, f) => Math.max(...T.filter((i) => L.kind[i] === k).map(f));
  ok('anomaly-types draft: no bait price has |z| above 1.53, no odometer rollback has |km z| above 1.28, the price typos reach z = 22 (22.2)', +maxBy(0, (i) => Math.abs(up.z[i])).toFixed(2) === 1.53 && +maxBy(1, (i) => Math.abs(uk.z[i])).toFixed(2) === 1.28 && +maxBy(2, (i) => up.z[i]).toFixed(1) === 22.2, 'bait ' + maxBy(0, (i) => Math.abs(up.z[i])).toFixed(3) + ', rollback ' + maxBy(1, (i) => Math.abs(uk.z[i])).toFixed(3));
  const toy = ML.LOF_TOY.x.slice(); toy[4] = 7; const moved = ML.lof(toy, 2).lof;
  ok('lof-steps draft: dragging E from 12 to 7 (onto D) lowers its LOF from 3.667 to 1.000; k = 3 ranks E, G, H, F, B, C, A, D', f3(moved[4]) === 1 && ML.rankOrder(ML.lof(ML.LOF_TOY.x, 3).lof).map((i) => ML.LOF_TOY.names[i]).join('') === 'EGHFBCAD');
}

console.log('\nTIMINGS (this machine, Node ' + process.version + '):\n  ' + timings.join('\n  '));
console.log('\n' + passes + ' passed, ' + fails + ' failed');
process.exit(fails ? 1 : 0);
