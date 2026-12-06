/* Isolation trees: random cuts isolate a point, the path length is the number of cuts, and the anomaly score is 2^(-E[h] / c(n)).
 * A 1-D toy (1 2 3 4 5 6 7 20) and a 2-D toy. "Isolate this point" animates the cuts one by one and records the path length; "Run 200 trees" builds a fresh forest;
 * the exact expected path length of the 1-D toy (every possible random tree, no random numbers) is the number a forest of many trees converges to. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const TOY1D = [1, 2, 3, 4, 5, 6, 7, 20];
  const FAR2 = [[4.6, 3.8], [-4.2, 4.4], [4.9, -4.1]]; // the three distant points of the 2-D toy
  const NTREES = 200, NFOREST = 20;
  const round2 = (v) => Math.round(v * 100) / 100;
  const toy2D = (seed) => { const r = ML.rng(seed), X = []; for (let i = 0; i < 30; i++) X.push([round2(r.normal()), round2(r.normal())]); return X.concat(FAR2.map((q) => q.slice())); };
  const SETS = {
    line: { key: 'line', label: '1-D toy: 1 2 3 4 5 6 7 20', dim: 1, start: 7, base: 5000, make: () => ({ X: TOY1D.slice(), names: TOY1D.map(String) }) },
    plane: { key: 'plane', label: '2-D toy: a blob of 30 points and 3 distant points', dim: 2, start: 30, base: 36337, make: (seed) => { const X = toy2D(seed); return { X, names: X.map((_, i) => (i < 30 ? String(i + 1) : 'D' + (i - 29))) }; } },
  };
  const depthLimit = (n) => Math.ceil(Math.log2(Math.max(n, 2))); // scikit-learn's max_depth = ceil(log2(max_samples))
  const depthOf = (n, limit) => (limit ? depthLimit(n) : Infinity);
  const isoSeed = (set, pt, run) => set.base + 97 * pt + run;
  const forestSeed = (k) => 9000 + 13 * k;
  /** one isolation of row pt in a random sample of psi of the n rows (psi = n: all rows; the sample always holds the target) */
  function isolate(X, pt, seed, psi, n, limit) {
    let rows; if (psi < n) { const pool = []; for (let i = 0; i < n; i++) if (i !== pt) pool.push(i); rows = ML.sampleRows(pool, psi - 1, seed + 7).concat([pt]).sort((a, b) => a - b); }
    return ML.iforestIsolate(X, pt, { seed, maxDepth: depthOf(psi, limit), rows });
  }
  const makeForest = (X, seed, psi, limit) => ML.iforest(X, { nTrees: NTREES, maxSamples: psi, maxDepth: depthOf(psi, limit), seed });
  const score = (meanPath, n) => ML.iforestScore(meanPath, n);
  /** exact distribution of the number of cuts for value index t of a 1-D list of distinct values (no depth limit): P[k] = probability of exactly k cuts */
  function exactDist(values, t) {
    const v = values.slice().sort((a, b) => a - b), ti = v.indexOf(values[t]), m = v.length, memo = new Map();
    function D(a, b) {
      if (a === b) return [1]; const key = a * m + b; if (memo.has(key)) return memo.get(key);
      const W = v[b] - v[a], res = [];
      for (let g = a; g < b; g++) { const p = (v[g + 1] - v[g]) / W, sub = ti <= g ? D(a, g) : D(g + 1, b); for (let k = 0; k < sub.length; k++) res[k + 1] = (res[k + 1] || 0) + p * sub[k]; }
      for (let k = 0; k < res.length; k++) if (res[k] === undefined) res[k] = 0;
      memo.set(key, res); return res;
    }
    return D(0, m - 1);
  }
  const histBins = (paths) => { const c = []; for (const v of paths) { const k = Math.floor(v + 1e-9); while (c.length <= k) c.push(0); c[k]++; } return c; };
  const median = (a) => { const s = a.slice().sort((x, y) => x - y), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  /** NFOREST fresh forests: for every point the lowest, median and highest mean path length over the forests */
  function stability(X, n, limit, firstSeed) {
    const rows = X.map(() => []);
    for (let k = 0; k < NFOREST; k++) { const f = makeForest(X, forestSeed(firstSeed + k), n, limit); X.forEach((x, i) => rows[i].push(f.pathLength(x))); }
    return rows.map((a) => ({ lo: Math.min.apply(null, a), med: median(a), hi: Math.max.apply(null, a) }));
  }
  /** the sentence for one cut of an isolation (the page shows it under the plot) */
  function stepText(set, X, names, iso, s) {
    const st = iso.steps[s], d = set.dim, f2 = (v) => (Math.round(v * 100) / 100).toFixed(2).replace('-', '−'), what = d === 1 ? 'value' : st.feature === 0 ? 'x' : 'y';
    const range = d === 1 ? 'between the smallest and the largest of the ' + st.before + ' remaining values (' + f2(st.lo) + ' and ' + f2(st.hi) + ')' : 'between the smallest and the largest ' + what + ' among the ' + st.before + ' remaining points (' + f2(st.lo) + ' and ' + f2(st.hi) + ')';
    const where = d === 1 ? (st.side === 'low' ? 'on the left of the cut' : 'on the right of the cut') : st.feature === 0 ? (st.side === 'low' ? 'on the left of the cut' : 'on the right of the cut') : (st.side === 'low' ? 'below the cut' : 'above the cut');
    const out = st.removed.length;
    return '<b>Cut ' + (s + 1) + '.</b> ' + (d === 2 ? 'A random feature: ' + what + '. ' : '') + 'A random position ' + range + ': <b>' + f2(st.cut) + '</b>. The target is ' + where + ', so the ' + out + ' point' + (out === 1 ? '' : 's') + ' on the other side ' + (out === 1 ? 'is' : 'are') + ' removed and <b>' + st.after + '</b> remain' + (st.after === 1 ? 's: the target is alone.' : '.');
  }
  function endText(iso, limit, n, fmt) {
    const c = iso.cuts, h = iso.pathLength;
    if (iso.leafSize > 1) return '<b>The depth limit stopped it.</b> After ' + c + ' cuts (the limit is ceil(log2 ' + n + ') = ' + depthLimit(n) + ') ' + iso.leafSize + ' points are still together, so scikit-learn adds c(' + iso.leafSize + ') = ' + fmt(iso.c) + ': path length h = ' + c + ' + ' + fmt(iso.c) + ' = <b>' + fmt(h) + '</b>.';
    return '<b>Alone after ' + c + ' cut' + (c === 1 ? '' : 's') + '.</b> Path length h = ' + c + (c === 1 ? '' : '') + ' (one point left, so nothing is added: c(1) = 0).';
  }
  const PSIS = { line: [4, 6, 8], plane: [8, 16, 33] }; // points per tree offered on the page (the last one is every point)
  const API = { PSIS, TOY1D, FAR2, NTREES, NFOREST, SETS, toy2D, depthLimit, isoSeed, forestSeed, isolate, makeForest, score, exactDist, histBins, stability, stepText, endText, median };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('anomaly/isolation-trees');
  const h = UI.h, f2 = (v) => ANO.f(v, 2), f3 = (v) => ANO.f(v, 3);
  let key = 'line', seed2d = 1, sel = SETS.line.start, limit = false, revealed = false, psi = null;
  let D = null, cur = null, timer = 0, forest = null, forestRuns = 0, stab = null, stabKey = '';
  const runs = { line: {}, plane: {} }, counter = { line: {}, plane: {} };
  const SET = () => SETS[key];
  const PS = () => (psi == null ? D.n : Math.min(psi, D.n)); // points per tree

  document.head.append(h('style', { text: '.it-story{margin:8px 6px 0;min-height:5.6em}.it-formula{font-size:15px;color:var(--ink2);margin:4px 6px 6px}.it-formula b{color:var(--ink)}.it-formula .big{display:block;font:700 17px var(--mono);color:var(--ink);margin:6px 0;overflow-wrap:anywhere}.it-scroll{max-height:360px;overflow:auto;border:1px solid var(--line);border-radius:8px}.it-stab{margin:8px 6px 0}.it-side .btns{margin-bottom:8px}.it-state{font-size:13.5px;color:var(--muted);margin:6px 0 0}' }));
  side.classList.add('it-side');

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'The 1-D toy has the points <b>1, 2, 3, 4, 5, 6, 7 and 20</b>. You cut at random positions until one point is alone. Which point needs the <b>fewest cuts</b> on average?',
    options: ['The point 20', 'The point 4, in the middle', 'All points need about the same'], answer: 0, reveal: '',
    onReveal() {
      const ex = ML.iforestExpected1D(TOY1D), d = exactDist(TOY1D, 7);
      box.querySelector('.reveal').innerHTML = '<b>The point 20.</b> One cut isolates it as soon as the cut lands between 7 and 20, and that has probability 13 / 19 = <b>' + ANO.pct(d[1], 0) + '</b> on the first cut. Over all possible random trees 20 needs <b>' + f2(ex[7]) + '</b> cuts on average and the point 4 needs <b>' + f2(ex[3]) + '</b>. The page now shows the exact values in the table. Press <i>Isolate this point</i> to watch it happen.';
      revealed = true; if (key !== 'line') switchSet('line'); else { selectPoint(SETS.line.start); } renderAll();
    },
  });

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'Data and the point');
  const dsSel = UI.select(c1, { label: 'Data', value: key, options: Object.keys(SETS).map((k) => ({ value: k, label: SETS[k].label })), onChange(v) { switchSet(v); } });
  const newBtn = UI.buttons(c1, [{ id: 'new', label: 'New random 2-D points', onClick() { seed2d++; clearAll(); build(); renderAll(); } }]).new;
  const selS = UI.slider(c1, { label: 'Point to isolate (or click it on the plot)', min: 0, max: 7, step: 1, value: sel, fmt: (v) => (D ? (D.names[Math.round(v)] === undefined ? '' : D.names[Math.round(v)]) : ''), onInput(v) { selectPoint(Math.round(v)); } });
  const psiSegs = {};
  Object.keys(PSIS).forEach((k) => { psiSegs[k] = UI.seg(c1, { label: 'Points per tree (max_samples)', value: String(PSIS[k][PSIS[k].length - 1]), options: PSIS[k].map((v, i) => ({ value: String(v), label: i === PSIS[k].length - 1 ? v + ' (all)' : String(v) })), help: 'Each tree sees a random sample of this many points. A small sample hides how rare the odd point is.', onChange(v) { psi = +v; clearAll(); renderAll(); } }); });
  const limCk = UI.check(c1, { label: 'Stop at the scikit-learn depth limit', value: limit, help: 'scikit-learn stops a tree at depth ceil(log2 n): 3 for the 8 points, 6 for the 33. Then the leaf adds c(size).', onChange(v) { limit = v; clearAll(); renderAll(); } });
  const c2 = UI.panel(side, 'Isolate and count');
  const B = UI.buttons(c2, [
    { id: 'iso', label: 'Isolate this point', primary: true, title: 'Make random cuts until the selected point is alone', onClick() { startIso(true); } },
    { id: 'iso20', label: 'Isolate 20 times', title: 'Twenty isolations of the selected point without the animation', onClick() { for (let k = 0; k < 20; k++) startIso(false); } },
    { id: 'forest', label: 'Run 200 trees', primary: true, title: 'Build a fresh forest of 200 trees and average the path length of every point', onClick() { runForest(); } },
    { id: 'clear', label: 'Clear my isolations', onClick() { runs[key] = {}; cancel(); cur = null; renderAll(); } }]);
  UI.note(c2, 'One isolation is one random tree for one point. A forest of 200 trees repeats it 200 times for every point and averages.');
  const c3 = UI.panel(side, 'Selected point');
  const RD = UI.read(c3, [{ id: 'pt', label: 'Point' }, { id: 'last', label: 'Last isolation: cuts' }, { id: 'path', label: 'Last isolation: path length h' }, { id: 'mine', label: 'Your isolations: runs and mean h' }, { id: 'forest', label: '200 trees: mean path E[h]' }, { id: 'score', label: 'Score s = 2^(−E[h] / c(n))' }, { id: 'exact', label: 'Exact E[h] (all possible trees)', title: 'Only for the 1-D toy: the average over every possible random tree, no random numbers' }, { id: 'cn', label: 'c(n) for this data' }]);
  const stateNote = h('p', { class: 'it-state' }); c3.append(stateNote);

  /* ----- stage: the cuts ----- */
  const cutCard = UI.plotCard(stage, 'Random cuts until the point is alone',
    { hover: true, aspectFn: (w) => (SET().dim === 1 ? (w < 520 ? 1.6 : 3.0) : (w < 520 ? 1.05 : 1.65)), margin: { l: 40, r: 14, t: 16, b: 40 }, label: 'Random cuts that isolate the selected point' },
    'Orange star = the point to isolate. Blue circles = points still together with it. Pale grey circles = points already cut away. Empty circles = points that are not in this tree\'s sample. Each line is one random cut; the shaded side is thrown away and the dashed box is the room that is left. Click a point, or focus the plot and press the arrow keys, to choose another.');
  const story = h('p', { class: 'note callout it-story', 'aria-live': 'polite' }); cutCard.cap.before(story);
  cutCard.plot.canvas.tabIndex = 0;

  const board = h('section', { class: 'card panel' }, h('h3', { text: 'Every point: path length and score' })); stage.append(board);
  const boardNote = UI.note(board, '');
  const tab = ANO.table(board, { caption: 'Path length and score of every point', onRow(i) { selectPoint(i); } }); tab.wrap.classList.add('it-scroll');

  const row = h('div', { class: 'row' }); stage.append(row);
  const histCard = UI.plotCard(row, 'Path lengths of the selected point over the 200 trees', { aspectFn: (w) => (w < 520 ? 1.35 : 1.5), margin: { l: 46, r: 12, t: 14, b: 44 }, label: 'Histogram of the path length of the selected point' },
    'Bars: the share of the 200 trees in which the point needed this many cuts. Dots: the exact share over every possible random tree (1-D toy, no depth limit). Solid line: mean of the 200 trees. Dashed line: exact mean.');
  const curveCard = UI.plotCard(row, 'From path length to score', { aspectFn: (w) => (w < 520 ? 1.35 : 1.5), margin: { l: 46, r: 12, t: 14, b: 44 }, label: 'Score against mean path length' },
    'The score 2^(−E[h] / c(n)) falls from 1 towards 0 as the mean path grows. A mean path of c(n) gives exactly 0.5. Each dot is a point of the data; the star is the selected one.');
  const formula = h('section', { class: 'card panel' }, h('h3', { text: 'The score of the selected point' })); stage.append(formula);
  const fBody = h('div', { class: 'it-formula', 'aria-live': 'polite' }); formula.append(fBody);
  const stabCard = h('section', { class: 'card panel' }, h('h3', { text: 'Is a forest of 200 trees stable? Twenty fresh forests' })); stage.append(stabCard);
  UI.note(stabCard, 'A forest is a fresh random draw each time, so its mean path wobbles a little. Build twenty fresh forests of 200 trees and see how far the mean path of the selected point moves.');
  UI.buttons(stabCard, [{ id: 'stab', label: 'Build 20 fresh forests', onClick() { runStab(); } }]);
  const stabOut = h('div', { class: 'it-stab note', 'aria-live': 'polite' }); stabCard.append(stabOut);

  /* ----- data and state ----- */
  function build() {
    const S = SET(), d = S.make(seed2d), X = d.X, col = (j) => X.map((q) => (S.dim === 1 ? q : q[j]));
    const box = S.dim === 1 ? [Math.min.apply(null, X), Math.max.apply(null, X), 0.04, 0.96] : [Math.min.apply(null, col(0)), Math.max.apply(null, col(0)), Math.min.apply(null, col(1)), Math.max.apply(null, col(1))];
    D = { X, names: d.names, n: X.length, dim: S.dim, box }; sel = Math.min(sel, D.n - 1); selS.setRange(0, D.n - 1); selS.set(sel);
    Object.keys(psiSegs).forEach((k) => { psiSegs[k].el.style.display = k === key ? '' : 'none'; if (k === key) psiSegs[k].set(String(psi == null ? D.n : psi)); });
  }
  function switchSet(v) { cancel(); cur = null; key = v; dsSel.set(v); sel = SET().start; psi = null; build(); stabKey = ''; forest = null; stab = null; stabOut.textContent = ''; cutCard.plot.resize(); renderAll(); }
  function clearAll() { cancel(); cur = null; runs[key] = {}; forest = null; stab = null; stabKey = ''; stabOut.textContent = ''; }
  function selectPoint(i) { if (!D || i < 0 || i >= D.n) return; cancel(); cur = null; sel = i; selS.set(i); renderAll(); }
  function cancel() { if (timer) { clearTimeout(timer); timer = 0; } }
  const runsOf = (i) => runs[key][i] || (runs[key][i] = []);
  const ctr = (i) => (counter[key][i] = (counter[key][i] || 0) + 1);
  const pointText = (i) => (D.dim === 1 ? D.names[i] : (isFar(i) ? 'D' + (i - 29) : '#' + D.names[i]) + ' at (' + f2(D.X[i][0]) + ', ' + f2(D.X[i][1]) + ')');
  const isFar = (i) => D.dim === 2 && i >= 30;

  /* ----- isolations ----- */
  function startIso(animate) {
    finishAnim(); cancel();
    const run = ctr(sel), iso = isolate(D.X, sel, isoSeed(SET(), sel, run), PS(), D.n, limit), N = iso.steps.length;
    cur = { iso, pt: sel, shown: animate && !UI.reduced ? Math.min(1, N) : N, done: false };
    if (cur.shown >= N) { complete(); renderAll(); return; }
    renderAll(); tick();
  }
  function tick() {
    const N = cur.iso.steps.length, delay = Math.max(160, Math.min(800, 5200 / Math.max(1, N)));
    timer = setTimeout(() => { timer = 0; if (!cur || cur.done) return; cur.shown++; if (cur.shown >= N) complete(); renderAll(); if (!cur.done) tick(); }, delay);
  }
  function finishAnim() { if (cur && !cur.done) { cancel(); cur.shown = cur.iso.steps.length; complete(); } }
  function complete() { if (cur.done) return; cur.done = true; runsOf(cur.pt).push({ cuts: cur.iso.cuts, h: cur.iso.pathLength }); }

  /* ----- forests ----- */
  function runForest() {
    finishAnim(); forestRuns++; const f = makeForest(D.X, forestSeed(forestRuns), PS(), limit);
    const means = D.X.map((x) => f.pathLength(x)); forest = { f, means, scores: means.map((m) => score(m, PS())), run: forestRuns }; revealed = true; renderAll();
  }
  function runStab() {
    stab = { rows: stability(D.X, PS(), limit, 100 + 20 * forestRuns), pt: sel }; stabKey = key + seed2d + limit + PS(); renderStab();
  }
  function renderStab() {
    if (!stab || stabKey !== key + seed2d + limit + PS()) { stabOut.innerHTML = ''; return; }
    const r = stab.rows[sel], ex = exactAll() ? exactAll()[sel] : null;
    stabOut.innerHTML = 'Point <b>' + pointText(sel) + '</b>, twenty fresh forests of ' + NTREES + ' trees: mean path from <b>' + f2(r.lo) + '</b> to <b>' + f2(r.hi) + '</b> (median ' + f2(r.med) + '), score from <b>' + f3(score(r.hi, PS())) + '</b> to <b>' + f3(score(r.lo, PS())) + '</b>.' + (ex != null ? ' The exact value over every possible tree is <b>' + f2(ex) + '</b>, score <b>' + f3(score(ex, PS())) + '</b>.' : '') + ' Pick another point and read its row: the twenty forests were built once for every point.';
  }

  /* ----- what is on screen now ----- */
  const exactAll = () => (D.dim === 1 && PS() === D.n ? ML.iforestExpected1D(D.X, { maxDepth: depthOf(D.n, limit) }) : null);
  function renderSide() {
    const rs = runsOf(sel), last = cur && cur.pt === sel && cur.done ? cur : null, ex = exactAll(), S = SET();
    RD.set('pt', pointText(sel));
    RD.set('last', last ? String(last.iso.cuts) : cur && cur.pt === sel ? cur.shown + ' so far' : '–');
    RD.set('path', last ? f2(last.iso.pathLength) : '–');
    const mean = rs.length ? rs.reduce((a, r) => a + r.h, 0) / rs.length : NaN; RD.set('mine', rs.length ? rs.length + ' runs, mean ' + f2(mean) : '–');
    RD.set('forest', forest ? f2(forest.means[sel]) : '–'); RD.set('score', forest ? f3(forest.scores[sel]) : '–');
    RD.set('exact', ex && revealed ? f2(ex[sel]) + ' (score ' + f3(score(ex[sel], PS())) + ')' : D.dim === 1 && PS() === D.n ? '–' : D.dim === 1 ? 'only with all points per tree' : 'not available in 2-D');
    RD.set('cn', f3(ML.cFn(PS())) + '  (n = ' + PS() + ' per tree)');
    stateNote.textContent = (limit ? 'Depth limit on: ' + depthLimit(PS()) + ' cuts at most, then c(size). ' : 'No depth limit. ') + (forest ? 'Forest number ' + forest.run + ' (a fresh random draw).' : 'No forest yet: press Run 200 trees.');
  }
  function renderBoard() {
    const ex = exactAll(), withExact = !!ex, head = ['Point', 'Your isolations', '200 trees: E[h]', 'Score s'].concat(withExact ? ['Exact E[h]'] : []), rows = [];
    for (let i = 0; i < D.n; i++) {
      const rs = runs[key][i] || [], mean = rs.length ? rs.reduce((a, r) => a + r.h, 0) / rs.length : NaN, r = [D.dim === 1 ? D.names[i] : (isFar(i) ? 'D' + (i - 29) : '#' + D.names[i]), rs.length ? rs.length + ' runs: ' + f2(mean) : '–', forest ? f2(forest.means[i]) : '–', forest ? { text: f3(forest.scores[i]), strong: i === sel } : '–'];
      if (withExact) r.push(revealed ? f2(ex[i]) + ' (' + f3(score(ex[i], PS())) + ')' : '–'); rows.push(r);
    }
    tab.set(head, rows, { selected: sel, highlight: sel });
    boardNote.innerHTML = D.dim === 1 ? 'Click a row to choose the point. The exact column (with its score in brackets) appears once you answer the prediction or run a forest. Short path = anomalous: the point 20 has the shortest path and the highest score.' : 'Click a row to choose the point. The three distant points D1, D2 and D3 should get the shortest paths and the highest scores. There is no exact column in 2-D: only a forest gives the numbers.';
  }
  function renderFormula() {
    const n = PS(), c = ML.cFn(n), ex = exactAll(), useForest = !!forest, m = useForest ? forest.means[sel] : ex && revealed ? ex[sel] : NaN, src = useForest ? 'the mean of the 200 trees' : 'the exact value';
    let html = '<b>c(n)</b> is the average path length of a point in a tree of n points built at random: <b>c(n) = 2 (ln(n − 1) + 0.5772) − 2 (n − 1) / n</b>. Here every tree sees n = ' + n + ' points, so c(' + n + ') = <b>' + f3(c) + '</b>. (c(2) = 1, c(8) = 3.296, c(256) = 10.245.) It scales the path so that scores of different sample sizes can be compared.';
    if (isFinite(m)) html += '<span class="big">s = 2^(−E[h] / c(n)) = 2^(−' + f2(m) + ' / ' + f3(c) + ') = 2^(−' + f3(m / c) + ') = ' + f3(score(m, n)) + '</span>Point <b>' + pointText(sel) + '</b>, E[h] from ' + src + '. ' + (score(m, n) > 0.55 ? 'A score well above 0.5 means shorter paths than a typical point: likely an anomaly.' : score(m, n) < 0.45 ? 'A score below 0.5 means longer paths than a typical point: an ordinary point.' : 'A score near 0.5 means a typical path length: no sign of an anomaly either way.');
    else html += '<span class="big">s = 2^(−E[h] / c(n))</span>Press <i>Run 200 trees</i> to get E[h] for every point and see its score.';
    html += ' <b>scikit-learn’s <code>score_samples</code> returns the negative of this score</b>, so there a more negative number means more anomalous.';
    fBody.innerHTML = html;
  }

  /* ----- drawing ----- */
  const lim = () => {
    if (D.dim === 1) return { xlim: [0, 21.2], ylim: [0, 1] };
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; for (const q of D.X) { x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]); }
    const pad = 0.5; return { xlim: [x0 - pad, x1 + pad], ylim: [y0 - pad, y1 + pad] };
  };
  function boxOf(region, dim) { return dim === 1 ? [region.lo[0], region.hi[0], 0.04, 0.96] : [region.lo[0], region.hi[0], region.lo[1], region.hi[1]]; }
  cutCard.plot.draw = (p) => {
    if (!D) return; const L = lim(); p.xlim = L.xlim; p.ylim = L.ylim; p.opts.equal = D.dim === 2; p._layout();
    const c = p.ctx, col = p.col, one = D.dim === 1, X = D.X, shown = cur && cur.pt === sel ? cur.shown : 0, iso = cur && cur.pt === sel ? cur.iso : null;
    p.axes(one ? { xticks: X.slice(), yticks: [], xlabel: 'value', grid: false } : { xlabel: 'x', ylabel: 'y', grid: true });
    const removed = new Set(); if (iso) for (let s = 0; s < shown; s++) for (const r of iso.steps[s].removed) removed.add(r);
    p.clip(() => {
      for (let s = 0; s < shown; s++) {
        const st = iso.steps[s], prev = s === 0 ? iso.bounds : iso.steps[s - 1].region, b = boxOf(prev, D.dim), f = one ? 0 : st.feature;
        const r = b.slice(); if (f === 0) { if (st.side === 'low') r[0] = st.cut; else r[1] = st.cut; } else { if (st.side === 'low') r[2] = st.cut; else r[3] = st.cut; }
        p.rect(r[0], r[2], r[1], r[3], { fill: col.muted, alpha: 0.16 });
        const lat = s === shown - 1, o = { color: lat ? col.ink : col.ink2, w: lat ? 2.8 : 1.6 };
        if (f === 0) p.seg(st.cut, b[2], st.cut, b[3], o); else p.seg(b[0], st.cut, b[1], st.cut, o);
      }
    });
    // the room that is left: the box of the node after the last shown cut (or the range of the data before any cut)
    const room = shown > 0 ? boxOf(iso.steps[shown - 1].region, D.dim) : iso ? boxOf(iso.bounds, D.dim) : D.box;
    p.clip(() => p.rect(room[0], room[2], room[1], room[3], { stroke: col.ink, w: 1.6, dash: [6, 4] }));
    // numbers of the cuts
    if (iso) p.clip(() => { for (let s = 0; s < shown; s++) { const st = iso.steps[s], prev = s === 0 ? iso.bounds : iso.steps[s - 1].region, b = boxOf(prev, D.dim), f = one ? 0 : st.feature; const lab = String(s + 1);
      if (f === 0) p.text(st.cut, one ? 0.96 - 0.085 * (s % 5) : b[3], lab, { align: 'center', dy: one ? 0 : -9, size: 12.5, weight: 700, halo: true, color: col.ink, base: 'middle' }); else p.text(b[1], st.cut, lab, { align: 'right', dx: -4, dy: -9, size: 12.5, weight: 700, halo: true, color: col.ink }); } });
    // points
    const done = iso && iso.steps.length === shown, r0 = one ? 7 : 4.4, inSample = iso && iso.rows.length < D.n ? new Set(iso.rows) : null;
    for (let i = 0; i < D.n; i++) {
      if (i === sel) continue; const x = one ? X[i] : X[i][0], y = one ? 0.5 : X[i][1], gone = removed.has(i), outside = iso && inSample && !inSample.has(i);
      if (outside) { p.dot(x, y, { r: r0 - 1.5, fill: col.surface, stroke: col.muted, lw: 1.4 }); if (one) p.text(x, 0.5, D.names[i], { dy: -17, align: 'center', size: 12.5, weight: 500, color: col.muted }); continue; }
      p.dot(x, y, { r: r0, fill: gone ? col.muted : col.c[0], alpha: gone ? 0.35 : 1, stroke: col.surface, lw: gone ? 0.8 : 1.4 });
      if (one) p.text(x, 0.5, D.names[i], { dy: -17, align: 'center', size: 12.5, weight: 600, color: gone ? col.muted : col.ink2, halo: true });
    }
    { const x = one ? X[sel] : X[sel][0], y = one ? 0.5 : X[sel][1]; p.dot(x, y, { shape: 'star', r: one ? 9 : 8, fill: col.c[1], stroke: col.ink, lw: 1.6 }); if (done) p.ring(x, y, (one ? 9 : 8) + 7, { color: col.ink, w: 2.2 }); if (one) p.text(x, 0.5, D.names[sel], { dy: -22, align: 'center', size: 13.5, weight: 800, color: col.ink, halo: true }); }
    if (!iso && !one) p.text(p.m.l + 8, p.m.t + 12, 'dashed box: range of all points', { px: true, size: 12, color: col.muted, halo: true });
    if (!iso && one) p.text(p.X(X[0]) + 4, p.Y(0.92), 'dashed box: range of all points', { px: true, size: 12, color: col.muted, halo: true });
  };
  cutCard.plot.on('down', (e) => {
    let best = -1, bd = 22 * 22; for (let i = 0; i < D.n; i++) { const x = cutCard.plot.X(D.dim === 1 ? D.X[i] : D.X[i][0]), y = cutCard.plot.Y(D.dim === 1 ? 0.5 : D.X[i][1]), d = (x - e.px) ** 2 + (y - e.py) ** 2; if (d < bd) { bd = d; best = i; } }
    if (best >= 0) selectPoint(best); return false;
  });
  cutCard.plot.canvas.addEventListener('keydown', (ev) => {
    const d = ev.key === 'ArrowRight' || ev.key === 'ArrowDown' ? 1 : ev.key === 'ArrowLeft' || ev.key === 'ArrowUp' ? -1 : 0; if (!d) return; selectPoint((sel + d + D.n) % D.n); ev.preventDefault();
  });

  histCard.plot.draw = (p) => {
    const col = p.col; p.xlim = [0, 8]; p.ylim = [0, 1]; p._layout();
    const tp = forest ? forest.f.treePathLengths(D.X[sel]) : null, bins = tp ? histBins(tp) : [], ex = D.dim === 1 && !limit && PS() === D.n ? exactDist(D.X, sel) : null;
    const K = Math.max(7, bins.length - 1, ex ? ex.length - 1 : 0), shares = bins.map((v) => v / NTREES); let top = 0.1; for (const v of shares) top = Math.max(top, v); if (ex) for (const v of ex) top = Math.max(top, v); top = Math.min(1, Math.ceil((top + 0.04) * 10) / 10);
    p.xlim = [-0.5, K + 0.5]; p.ylim = [0, top]; p._layout();
    const xt = []; for (let k = 0; k <= K; k++) xt.push(k); p.axes({ xticks: xt, xlabel: limit ? 'path length h (bins of width 1: 4 means 4 to 4.99)' : 'path length h = number of cuts', ylabel: 'share of the trees', grid: true, yfmt: (v) => ANO.pct(v, 0) });
    if (!forest) { p.text(p.W / 2, p.H / 2 - 10, 'Press Run 200 trees to fill the bars', { px: true, align: 'center', size: 13.5, weight: 600, color: col.muted }); }
    p.clip(() => { shares.forEach((v, k) => { if (v > 0) p.rect(k - 0.36, 0, k + 0.36, v, { fill: col.c[0], alpha: 0.85 }); }); });
    if (ex) ex.forEach((v, k) => { if (k >= 1) p.dot(k, v, { r: 5.5, fill: col.surface, stroke: col.ink, lw: 2.2 }); });
    if (forest) { const m = forest.means[sel]; p.clip(() => p.seg(m, 0, m, top, { color: col.c[1], w: 2.6 })); p.text(m, top, 'mean ' + f2(m), { dx: m > K / 2 ? -6 : 6, align: m > K / 2 ? 'right' : 'left', dy: 10, size: 12, weight: 700, halo: true, color: col.ink }); }
    if (ex) { const m = ML.iforestExpected1D(D.X)[sel]; p.clip(() => p.seg(m, 0, m, top, { color: col.ink, w: 1.8, dash: [5, 4] })); }
  };
  curveCard.plot.draw = (p) => {
    const col = p.col, n = PS(), c = ML.cFn(n), ex = exactAll(), pts = forest ? forest.means : ex && revealed ? ex : null;
    let xmax = 2 * c; if (pts) xmax = Math.max(xmax, Math.max.apply(null, pts) * 1.1); xmax = Math.ceil(xmax);
    p.xlim = [0, xmax]; p.ylim = [0, 1]; p._layout(); p.axes({ xlabel: 'mean path length E[h]', ylabel: 'score s', grid: true, xfmt: (v) => String(+v.toFixed(1)), yfmt: (v) => v.toFixed(2) });
    const cv = []; for (let i = 0; i <= 80; i++) { const x = xmax * i / 80; cv.push([x, Math.pow(2, -x / c)]); }
    p.clip(() => { p.line(cv, { color: col.ink2, w: 2.6 }); p.seg(0, 0.5, xmax, 0.5, { color: col.muted, w: 1.4, dash: [5, 4] }); p.seg(c, 0, c, 1, { color: col.muted, w: 1.4, dash: [5, 4] }); });
    p.text(c, 0.02, 'c(n) = ' + f3(c), { dx: 5, dy: -8, size: 12, weight: 600, halo: true, color: col.ink2 }); p.text(xmax, 0.5, 's = 0.5', { align: 'right', dy: -9, size: 12, weight: 600, halo: true, color: col.ink2 });
    if (pts) { for (let i = 0; i < D.n; i++) if (i !== sel) p.dot(pts[i], score(pts[i], n), { r: 4.6, fill: col.c[0], stroke: col.surface, lw: 1.4 }); const m = pts[sel]; p.dot(m, score(m, n), { shape: 'star', r: 9, fill: col.c[1], stroke: col.ink, lw: 1.6 }); p.text(m, score(m, n), pointText(sel).split(' at ')[0] + ' (s ' + f2(score(m, n)) + ')', { dx: m > xmax * 0.55 ? -12 : 12, align: m > xmax * 0.55 ? 'right' : 'left', dy: -12, size: 12.5, weight: 700, halo: true, color: col.ink }); }
    else p.text(p.W / 2, p.H * 0.35, 'Run 200 trees to place the points', { px: true, align: 'center', size: 13.5, weight: 600, color: col.muted });
  };

  /* ----- the story under the plot and the whole page ----- */
  function renderStory() {
    const iso = cur && cur.pt === sel ? cur.iso : null, shown = iso ? cur.shown : 0;
    if (!iso) { story.innerHTML = '<b>Start.</b> The orange star is the point <b>' + pointText(sel) + '</b>. The dashed box is the range of all ' + D.n + ' points' + (PS() < D.n ? '; each tree sees a random sample of ' + PS() + ' of them, and the target is always in the sample' : '') + '. Press <b>Isolate this point</b>: each cut picks ' + (D.dim === 1 ? 'a random position in the range' : 'a random feature and a random position in its range') + ', and the points on the other side of the target are thrown away.'; return; }
    if (shown === 0) { story.innerHTML = '<b>Start.</b>'; return; }
    story.innerHTML = stepText(SET(), D.X, D.names, iso, shown - 1) + (cur.done ? ' ' + endText(iso, limit, PS(), f2) : '');
  }
  function renderAll() {
    renderSide(); renderBoard(); renderFormula(); renderStory(); renderStab();
    newBtn.style.display = D.dim === 2 ? '' : 'none';
    const iso = cur && cur.pt === sel ? cur : null;
    cutCard.plot.setLabel((D.dim === 1 ? 'Number line with the points 1 to 7 and 20. ' : 'Scatter plot of 33 points. ') + (iso ? 'Isolating ' + pointText(sel) + ': ' + iso.shown + ' of ' + iso.iso.steps.length + ' cuts shown.' : 'Selected point ' + pointText(sel) + '.'));
    cutCard.plot.redraw(); histCard.plot.redraw(); curveCard.plot.redraw();
  }
  window.addEventListener('themechange', () => { renderAll(); });

  build(); renderAll(); cutCard.plot.resize();
})();
