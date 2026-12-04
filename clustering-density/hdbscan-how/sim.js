/* How HDBSCAN builds its clusters: core distances, mutual reachability, the spanning tree, the hierarchy cut at a level lambda, the condensed tree,
 * stability and the choice of clusters (eom or leaf), and the final labels with membership probabilities. Every number comes from ML.hdbscan
 * (scikit-learn's algorithm); the page only draws it and shows the arithmetic. */
(function () {
  'use strict';
  const { stage, side } = UI.shell('clustering-density/hdbscan-how');
  const h = UI.h;

  /* ---------- presets and steps ---------- */
  const HAND = [7, 13, 20, 21, 31, 32, 34, 36];
  const PRESETS = [{ value: 'varying', label: 'Three groups of different density (100 points)' }, { value: 'hand', label: 'Eight points on a line (by hand)' }, { value: 'moons', label: 'Two moons plus noise (100 points)' }];
  const DEFAULTS = { hand: { mcs: 3, ms: 3 }, varying: { mcs: 8, ms: 5 }, moons: { mcs: 10, ms: 5 } };
  const STEPS = [
    { short: '1 Core', title: 'Core distance of every point' }, { short: '2 Reach', title: 'Mutual reachability distance of a pair' }, { short: '3 Tree', title: 'The minimum spanning tree' },
    { short: '4 Cut', title: 'Cut the hierarchy at a level' }, { short: '5 Condense', title: 'The condensed tree' }, { short: '6 Select', title: 'Stability and the choice of clusters' }, { short: '7 Labels', title: 'Final labels and probabilities' }];

  let preset = 'varying', seed = 1, mcs = 8, ms = 5, tied = false, selMode = 'eom', step = 0, A = 0, B = 1, nextPick = 'A', selC = null, lam = 1, lamAuto = true, playT = 0;
  let D = null, R = null, M = null, Ly = null, cutInfo = null, pairDirty = true;

  /* ---------- data and fit ---------- */
  function makeData() {
    if (preset === 'hand') return { X: HAND.map((v) => [v, 0]), y: null, hand: true };
    const d = preset === 'varying' ? ML.toyVaryingDensity(100, seed) : ML.toyNoisyMoons(100, seed);
    return { X: d.X, y: d.y, hand: false };
  }
  const dist = (i, j) => Math.hypot(D.X[i][0] - D.X[j][0], D.X[i][1] - D.X[j][1]);
  const fx = (v) => (D.hand ? String(+v.toFixed(3)) : v.toFixed(2));
  const f3 = (v) => (v === Infinity ? 'infinity' : String(+v.toPrecision(3)));
  const pname = (i) => (D.hand ? 'the point ' + HAND[i] : 'point #' + i);
  const ptName = (i) => (D.hand ? String(HAND[i]) : '#' + i);
  const cname = (id) => (R.clusters[id - R.n].parent < 0 ? 'root' : 'N' + (id - R.n));

  function derive() {
    const n = R.n, C = R.clusters, fromCl = new Array(n).fill(-1), lamPoint = new Array(n).fill(NaN);
    for (const r of R.condensed) if (r.child < n) { fromCl[r.child] = r.parent; lamPoint[r.child] = r.lambda; }
    const chains = fromCl.map((c0) => { const ch = []; for (let c = c0; c >= 0; c = C[c - n].parent) ch.push(c); return ch; });
    const adj = Array.from({ length: n }, () => []); R.mst.forEach((e, k) => { adj[e.a].push([e.b, k]); adj[e.b].push([e.a, k]); });
    let raised = 0, pairs = 0; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { pairs++; if (Math.max(R.coreDistances[i], R.coreDistances[j], dist(i, j)) > dist(i, j) + 1e-12) raised++; }
    const sc = R.coreDistances.slice().sort((a, b) => a - b), L = DEN.condensedLayout(R), top = R.linkage[n - 2].height;
    const lamLo = 1 / (top * 1.05), lamHi = Math.max(L.maxLambda * 1.05, lamLo * 2), sel = R.clusters.filter((c) => c.selected), bornAny = R.clusters.filter((c) => c.parent >= 0).map((c) => c.lambdaBirth);
    // the level at which the most kept clusters are alive at the same time (a cluster is alive for birth < lambda <= death)
    const cuts = [lamLo, lamHi].concat(...sel.map((c) => [c.lambdaBirth, c.lambdaDeath])).filter((v) => isFinite(v) && v >= lamLo && v <= lamHi).sort((a, b) => a - b);
    const aliveAt = (v) => sel.filter((c) => c.lambdaBirth < v && v <= c.lambdaDeath).length; let bestN = 0, bestLam = null;
    for (let k = 0; k + 1 < cuts.length; k++) { if (cuts[k + 1] <= cuts[k] * 1.0001) continue; const v = Math.sqrt(cuts[k] * cuts[k + 1]), c = aliveAt(v); if (c > bestN) { bestN = c; bestLam = v; } }
    const base = bestLam != null ? bestLam : bornAny.length ? Math.max.apply(null, bornAny) * 1.1 : Math.sqrt(lamLo * lamHi);
    M = { n, fromCl, lamPoint, chains, adj, bestAlive: bestN, raisedShare: raised / pairs, raised, pairs, coreMin: sc[0], coreMed: sc[n >> 1], coreMax: sc[n - 1], lamLo, lamHi, lamDef: Math.min(lamHi, Math.max(lamLo, base)),
      splits: (C.length - 1) / 2, noiseN: R.labels.filter((l) => l < 0).length };
    Ly = ML.dendrogramLayout(R.tree);
  }
  function fit() {
    if (tied) ms = mcs;
    R = ML.hdbscan(D.X, { minClusterSize: mcs, minSamples: ms, selection: selMode }); derive();
    if (pairDirty) { pairDirty = false; let a = 0; for (let i = 1; i < R.n; i++) if (R.coreDistances[i] > R.coreDistances[a]) a = i; const nb = nearestOf(a)[1]; A = a; B = nb.j; if (aSel) { aSel.set(String(A)); bSel.set(String(B)); } }
    lamS.setRange(M.lamLo, M.lamHi); if (lamAuto || lam < M.lamLo || lam > M.lamHi) lam = M.lamDef; lamS.set(lam);
    if (selC == null || selC - R.n >= R.clusters.length || !R.clusters[selC - R.n]) selC = (R.selected[0] != null ? R.selected[0] : R.n);
    cutInfo = cutAt(lam);
  }

  /* ---------- the cut at a level lambda ---------- */
  function cutAt(lamV) {
    const n = R.n, par = new Int32Array(n).map((_, i) => i), thr = 1 / lamV + 1e-12, kept = [], gone = [];
    const find = (x) => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
    R.mst.forEach((e, k) => { if (e.weight <= thr) { par[find(e.a)] = find(e.b); kept.push(k); } else gone.push(k); });
    const root = new Int32Array(n), size = new Map(); for (let i = 0; i < n; i++) { root[i] = find(i); size.set(root[i], (size.get(root[i]) || 0) + 1); }
    const comps = Array.from(size.keys()).sort((a, b) => size.get(b) - size.get(a) || a - b), rank = new Map(); let r = 0; comps.forEach((c) => { if (size.get(c) >= 2) rank.set(c, r++); });
    const big = comps.filter((c) => size.get(c) >= R.minClusterSize), alive = new Map();
    for (const c of big) { let i = 0; while (root[i] !== c) i++; let a = M.fromCl[i]; while (R.clusters[a - n].parent >= 0 && R.clusters[a - n].lambdaBirth >= lamV) a = R.clusters[a - n].parent; alive.set(c, a); }
    return { root, size, kept, gone, nComp: comps.length, nBig: big.length, nSmall: comps.length - big.length, pieceLabel: (i) => (rank.has(root[i]) ? rank.get(root[i]) : -1), alive: (i) => (size.get(root[i]) >= R.minClusterSize ? alive.get(root[i]) : -1), smallPts: Array.from(root).filter((c) => size.get(c) < R.minClusterSize).length };
  }
  function pathEdges(a, b) {
    const prev = new Map([[a, null]]), q = [a];
    for (let k = 0; k < q.length; k++) { const u = q[k]; if (u === b) break; for (const [v, e] of M.adj[u]) if (!prev.has(v)) { prev.set(v, [u, e]); q.push(v); } }
    const out = []; let u = b; while (prev.get(u)) { const [pu, e] = prev.get(u); out.push(e); u = pu; } return out.reverse();
  }

  /* ---------- styles ---------- */
  document.head.append(h('style', { text: '.hdh .arith{font-family:var(--mono);font-size:13.5px;background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin:8px 0;overflow-x:auto;color:var(--ink)}' +
    '.hdh .stephead{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;margin:0 0 6px}.hdh .stephead b{font-size:15px}.hdh .stephead span{color:var(--muted);font-size:13px}' +
    '.hdh .body p{margin:6px 0;font-size:14.5px;color:var(--ink2)}.hdh .body p b,.hdh .body li b{color:var(--ink)}.hdh .body ul{margin:6px 0;padding-left:20px;font-size:14.5px;color:var(--ink2)}' +
    '.hdh .scroll{overflow-x:auto;max-width:100%}.hdh .scroll-tall{overflow:auto;max-height:290px;max-width:100%}.hdh .scroll-tall thead th{position:sticky;top:0;background:var(--card)}' +
    '.hdh .pick{font:inherit;color:var(--ink);background:none;border:0;padding:2px 4px;cursor:pointer;border-radius:6px;font-variant-numeric:tabular-nums}.hdh .pick:hover{background:var(--mid)}.hdh .pick:focus-visible{outline:3px solid var(--focus)}' +
    '.hdh td.up{background:var(--mid)}.hdh td.pair .pick{outline:2px solid var(--ink);font-weight:700}.hdh tr.cur td{background:var(--mid)}.hdh .mx{min-width:380px}' +
    '.hdh .eq{font-family:var(--mono);background:var(--mid);padding:1px 6px;border-radius:6px;color:var(--ink)}.hdh .sw{display:inline-flex;vertical-align:middle;margin-right:5px}.hdh .sw svg{width:14px;height:14px}.hdh details{font-size:14px;margin-top:6px}.hdh summary{cursor:pointer;font-weight:600}' }));
  stage.classList.add('hdh'); side.classList.add('hdh');

  /* ---------- predict first ---------- */
  const box = UI.predict(side, { title: 'Predict first', q: 'You raise <b>min_samples</b> and keep everything else the same. <b>What happens to the core distances and to the number of noise points?</b>',
    options: ['Core distances grow, and usually more points become noise', 'Core distances shrink, and fewer points become noise', 'Core distances stay the same: only the tree changes', 'Core distances grow, but the number of noise points never changes'], answer: 0, reveal: 'Press a button to see the answer.',
    onReveal() { preset = 'varying'; seed = 1; presetSel.set('varying'); mcs = 8; tied = false; tiedC.set(false); selMode = 'eom'; selSeg.set('eom'); setStep(0); applyPreset(true); ms = 5; msS.set(5); recompute(); box.querySelector('.reveal').innerHTML = revealText(); } });
  function revealText() {
    const d = ML.toyVaryingDensity(100, 1), rows = [3, 5, 12, 20].map((m) => { const q = ML.hdbscan(d.X, { minClusterSize: 8, minSamples: m }), s = q.coreDistances.slice().sort((a, b) => a - b); return { m, med: s[50], mean: q.coreDistances.reduce((a, b) => a + b, 0) / 100, noise: q.labels.filter((l) => l < 0).length, k: q.nClusters }; });
    return '<b>Core distances grow, and usually more points become noise.</b> A core distance is the distance to the m-th nearest point. A farther neighbour is never closer, so every circle can only stay the same or grow. On the 100 points of the page (min_cluster_size 8): ' + rows.map((r) => 'min_samples ' + r.m + ' gives a median core distance of ' + r.med.toFixed(2) + ' and ' + r.noise + ' noise point' + (r.noise === 1 ? '' : 's') + ' (' + r.k + ' clusters)').join('; ') + '. Noise does not always rise at every step (it can stay level or dip), but the trend is clear, and the page now shows step 1 so you can drag the slider yourself.';
  }

  /* ---------- controls ---------- */
  const c1 = UI.panel(side, 'Data and settings');
  const presetSel = UI.select(c1, { label: 'Data', options: PRESETS, value: preset, onChange(v) { preset = v; seed = 1; applyPreset(true); recompute(); } });
  const mcsS = UI.slider(c1, { label: 'min_cluster_size', min: 2, max: 30, step: 1, value: mcs, fmt: (v) => String(Math.round(v)), help: 'A group needs at least this many points to count as a cluster.', onInput(v) { mcs = Math.round(v); if (tied) { ms = mcs; msS.set(ms); } recompute(); } });
  const msS = UI.slider(c1, { label: 'min_samples', min: 1, max: 30, step: 1, value: ms, fmt: (v) => String(Math.round(v)), help: 'How many points (the point itself counts) you must reach to measure the core distance.', onInput(v) { ms = Math.round(v); recompute(); } });
  const tiedC = UI.check(c1, { label: 'min_samples = min_cluster_size', value: false, help: 'scikit-learn does this when you leave min_samples as None.', onChange(v) { tied = v; msS.el.style.opacity = v ? 0.5 : 1; msS.input.disabled = v; if (v) { ms = mcs; msS.set(ms); } recompute(); } });
  const selSeg = UI.seg(c1, { label: 'cluster_selection_method', value: selMode, options: [{ value: 'eom', label: 'eom (default)' }, { value: 'leaf', label: 'leaf' }], onChange(v) { selMode = v; recompute(); } });
  const btnNew = UI.buttons(c1, [{ id: 'new', label: 'New data', title: 'Draw the same kind of data again with another seed', onClick() { seed++; recompute(true); } }]);
  function applyPreset(reset) {
    const d = DEFAULTS[preset], hand = preset === 'hand';
    if (reset) { mcs = d.mcs; ms = d.ms; tied = false; tiedC.set(false); msS.input.disabled = false; msS.el.style.opacity = 1; pairDirty = true; lamAuto = true; selC = null; nextPick = 'A'; }
    const top = hand ? 8 : 30; mcsS.setRange(2, top); msS.setRange(1, top); mcsS.set(mcs); msS.set(ms); btnNew.new.style.display = hand ? 'none' : '';
    D = makeData(); fillPointSelects();
  }

  const c2 = UI.panel(side, 'Walk through the steps');
  const stepSeg = UI.seg(c2, { label: 'Step', value: '0', options: STEPS.map((s, i) => ({ value: String(i), label: s.short })), onChange(v) { setStep(+v); render(); } });
  UI.buttons(c2, [{ id: 'back', label: '◀ Back', onClick() { setStep(step - 1); render(); } }, { id: 'next', label: 'Next step ▶', primary: true, onClick() { setStep(step + 1); render(); } }]);
  function setStep(k) { step = Math.max(0, Math.min(STEPS.length - 1, k)); stepSeg.set(String(step)); }

  let lamS, lamBtn;
  const c3 = UI.panel(side, 'Level of the cut (steps 4 and 5)'); lamBox();
  function lamBox() {
    lamS = UI.slider(c3, { label: 'λ = 1 / distance', min: 0.1, max: 10, step: 0.005, log: true, value: 1, fmt: (v) => 'λ ' + f3(v) + '  (distance ≤ ' + f3(1 / v) + ')', help: 'Small λ: long distances allowed, everything is joined. Large λ: only the densest points stay together.', onInput(v) { lam = v; lamAuto = false; stopPlay(); cutInfo = cutAt(lam); render(); } });
    lamBtn = UI.buttons(c3, [{ id: 'play', label: '▶ Play λ upwards', onClick() { playT ? stopPlay() : startPlay(); } }, { id: 'auto', label: 'Reset level', title: 'Put λ just above the births of the clusters that were kept', onClick() { stopPlay(); lamAuto = true; lam = M.lamDef; lamS.set(lam); cutInfo = cutAt(lam); render(); } }]);
  }
  function startPlay() {
    if (UI.reduced) { lam = M.lamHi; lamS.set(lam); cutInfo = cutAt(lam); render(); return; }
    lamAuto = false; lamBtn.play.textContent = '❚❚ Pause'; let t = Math.log(Math.max(M.lamLo, Math.min(lam, M.lamHi))); const a = Math.log(M.lamLo), b = Math.log(M.lamHi); if (t > b * 0.98 + a * 0.02) t = a;
    const tick = () => { t += (b - a) / 90; if (t >= b) { lam = M.lamHi; lamS.set(lam); cutInfo = cutAt(lam); render(); stopPlay(); return; } lam = Math.exp(t); lamS.set(lam); cutInfo = cutAt(lam); render(); playT = setTimeout(tick, 70); };
    playT = setTimeout(tick, 0);
  }
  function stopPlay() { if (playT) { clearTimeout(playT); playT = 0; } if (lamBtn) lamBtn.play.textContent = '▶ Play λ upwards'; }

  const c4 = UI.panel(side, 'Points to look at (steps 1, 2, 3 and 7)');
  let aSel, bSel;
  function fillPointSelects() {
    const opts = D.X.map((r, i) => ({ value: String(i), label: D.hand ? 'the point ' + HAND[i] : '#' + i + '  (' + r[0].toFixed(2) + ', ' + r[1].toFixed(2) + ')' }));
    if (!aSel) { aSel = UI.select(c4, { label: 'Point A', options: opts, value: String(A), onChange(v) { A = +v; render(); } }); bSel = UI.select(c4, { label: 'Point B (step 2 and 3)', options: opts, value: String(B), onChange(v) { B = +v; render(); } }); UI.note(c4, 'You can also click a point on the picture (in step 2 clicks choose A, then B, then A again), or focus the picture and press ← or →.'); return; }
    [aSel, bSel].forEach((s) => { const el = s.el.querySelector('select'); el.textContent = ''; opts.forEach((o) => el.append(h('option', { value: o.value, text: o.label }))); });
    aSel.set(String(A)); bSel.set(String(B));
  }
  const c5 = UI.panel(side, 'Readouts');
  const RD = UI.read(c5, [{ id: 'core', label: 'Core distance: min / median / max' }, { id: 'spl', label: 'Real splits', title: 'Splits where both sides have at least min_cluster_size points' }, { id: 'cand', label: 'Nodes in the condensed tree', title: 'The root and every cluster born at a real split' },
    { id: 'kept', label: 'Clusters kept' }, { id: 'noise', label: 'Noise points' }, { id: 'ari', label: 'ARI vs true groups', title: 'Adjusted Rand index, every noise point (in either labelling) scored as a group of its own' }]);
  const rdNote = UI.note(c5, '');

  /* ---------- the picture ---------- */
  const S = UI.plotCard(stage, 'Step 1', { equal: true, hover: true, xlim: [0, 1], ylim: [0, 1], aspect: 1.25, margin: { l: 40, r: 12, t: 12, b: 36 }, label: 'Scatter of the points for the current step' }, '');
  const legendBox = h('div'); S.card.append(legendBox);
  const title = S.card.querySelector('h3');
  const EX = h('section', { class: 'card panel' }); stage.append(EX);
  const dWrap = h('div', { class: 'scroll' }), dHost = h('div'); dWrap.append(dHost);
  const dCard = h('section', { class: 'card plotcard' }, h('h3', { text: 'The hierarchy: single-linkage tree of the mutual reachability distance' }), dWrap, h('div', { class: 'cap', html: 'Each ∩ is a merge, drawn at the distance where two pieces joined. The dashed line is the cut. Pieces with two points or more are coloured, single points are grey. Click or drag on the tree to move the cut, or scroll sideways on a small screen.' })); stage.append(dCard);
  const dendro = new UI.Plot(dHost, { xlim: [0, 1], ylim: [0, 1], aspectFn: (w) => w / 250, margin: { l: 48, r: 8, t: 10, b: 28 }, interactive: true, label: 'Dendrogram of the single-linkage tree' }); dendro.canvas.style.touchAction = 'pan-x pan-y';
  const cWrap = h('div', { class: 'scroll' }), cHost = h('div'); cWrap.append(cHost);
  const cCap = h('div', { class: 'cap' });
  const cCard = h('section', { class: 'card plotcard' }, h('h3', { text: 'The condensed tree' }), cWrap, cCap); stage.append(cCard);
  const ctree = new UI.Plot(cHost, { xlim: [0, 1], ylim: [0, 1], aspectFn: (w) => w / 330, margin: { l: 62, r: 8, t: 12, b: 36 }, hover: true, label: 'Condensed tree' }); ctree.canvas.tabIndex = 0; ctree.canvas.style.cursor = 'pointer';
  S.plot.canvas.tabIndex = 0; S.plot.canvas.style.cursor = 'pointer';
  const sizeScroll = () => { const w = Math.max(dWrap.clientWidth, D ? D.X.length * 6.2 + 90 : 0); dHost.style.width = w + 'px'; cHost.style.width = Math.max(cWrap.clientWidth, D && D.hand ? 420 : 660) + 'px'; };
  new ResizeObserver(sizeScroll).observe(dWrap); new ResizeObserver(sizeScroll).observe(cWrap);
  const EOM = h('section', { class: 'card panel' }, h('h3', { text: 'Which nodes are kept? The stability comparison' })); stage.append(EOM);
  const eomBody = h('div'); EOM.append(eomBody);
  const PT = h('section', { class: 'card panel' }, h('h3', { text: 'The numbers for every point' })); stage.append(PT);
  const ptBody = h('div'); PT.append(ptBody);
  const CV = h('section', { class: 'card panel' }, h('h3', { text: 'Conventions used on this page' })); stage.append(CV);
  CV.append(h('div', { class: 'note', html: '<ul style="margin:0;padding-left:20px"><li><b>min_samples counts the point itself.</b> The core distance of a point is the distance to its min_samples-th nearest point, with the point as the first (distance 0). So min_samples = 1 gives 0, and 2 gives the distance to the nearest other point.</li>' +
    '<li><b>Mutual reachability</b> of a and b = max(core(a), core(b), d(a, b)).</li><li><b>Stability</b> of a node = the sum, over the rows of the condensed tree that leave it, of (λ of the row − λ where the node was born) × (points in the row). The root is born at λ = 0.</li>' +
    '<li><b>eom (excess of mass)</b> goes from the leaves up and keeps a node when its own stability is at least the total of the best choices below it (a tie keeps the parent). <b>leaf</b> keeps every leaf. The root is never a cluster (allow_single_cluster is False).</li>' +
    '<li><b>Probability</b> of a clustered point = min(λ<sub>p</sub>, λ<sub>max</sub>) / λ<sub>max</sub>, where λ<sub>p</sub> is the λ at which the point falls out and λ<sub>max</sub> is the largest λ at which any point leaves the cluster. Noise has probability 0.</li>' +
    '<li>The numbers come from the library function that matches scikit-learn\'s <code>HDBSCAN</code> (labels, probabilities, condensed tree and stabilities, checked on 68 fits). With many tied distances scikit-learn itself can differ by a point.</li></ul>' }));

  /* ---------- drawing ---------- */
  function limits(p) {
    if (D.hand) { p.xlim = [3, 41]; p.ylim = [-1, 1]; } else { const l = CLU.limits(D.X, 0.12); p.xlim = l.xlim; p.ylim = l.ylim; } p._layout();
    p.axes({ grid: true, xlabel: D.hand ? 'position on the line' : 'feature 1', ylabel: D.hand ? '' : 'feature 2', yticks: D.hand ? [] : undefined });
  }
  function dot(p, i, o) {
    const c = p.ctx, x = p.X(D.X[i][0]), y = p.Y(D.X[i][1]), r = o.r || (D.hand ? 6.5 : 4.4); c.save(); c.globalAlpha = o.alpha == null ? 0.9 : o.alpha; UI.markerPath(c, o.shape || 'circle', x, y, r);
    if (o.shape === 'cross') { c.strokeStyle = o.color; c.lineWidth = 2; c.lineCap = 'round'; c.stroke(); } else { c.fillStyle = o.color; c.fill(); c.lineWidth = o.lw == null ? 1 : o.lw; c.strokeStyle = o.stroke || p.col.surface; if (c.lineWidth > 0) c.stroke(); } c.restore();
  }
  const markAB = (p, col) => { p.ring(D.X[A][0], D.X[A][1], 11, { color: col.ink, w: 2.2 }); p.text(D.X[A][0], D.X[A][1], 'A', { dx: 13, dy: -13, weight: 800, size: 14, halo: true, color: col.ink }); if (step === 1 || step === 2) { p.ring(D.X[B][0], D.X[B][1], 11, { color: col.ink, w: 2.2, dash: [3, 3] }); p.text(D.X[B][0], D.X[B][1], 'B', { dx: 13, dy: -13, weight: 800, size: 14, halo: true, color: col.ink }); } };
  const handLabels = (p, col) => { if (D.hand) D.X.forEach((r, i) => p.text(r[0], 0, String(HAND[i]), { dy: 20, align: 'center', size: 12.5, weight: 600, color: col.ink2 })); };
  function finalStyle(i, big) {
    const k = R.labels[i]; return k < 0 ? { color: UI.colors().muted, shape: 'cross', r: big ? 4.6 : 3.6 } : Object.assign({ r: big ? 6 : 4.6 }, UI.cls(k));
  }
  function drawScatter(p) {
    if (!D || !R) return; const col = p.col, n = R.n; limits(p);
    if (step === 0) {
      DEN.coreCircles(p, D.X, R.coreDistances, { alpha: 0.22, color: col.ink2 });
      const near = nearestOf(A, R.minSamples); DEN.epsCircle(p, D.X[A], R.coreDistances[A], { color: col.c[1], w: 2.4, fill: 0.1, dash: null });
      DEN.links(p, D.X, A, near.slice(0, R.minSamples).map((o) => o.j), { color: col.c[1], w: 1.4, alpha: 0.7 });
      for (let i = 0; i < n; i++) dot(p, i, { color: col.ink2, alpha: 0.8 }); near.slice(0, R.minSamples).forEach((o) => dot(p, o.j, { color: col.c[1], r: D.hand ? 7 : 5, alpha: 1 }));
      const far = near[Math.min(R.minSamples, n) - 1]; if (far && far.j !== A) p.ring(D.X[far.j][0], D.X[far.j][1], 10, { color: col.c[1], w: 2.4 });
    } else if (step === 1) {
      DEN.coreCircles(p, D.X, R.coreDistances, { alpha: 0.12, color: col.ink2 });
      DEN.epsCircle(p, D.X[A], R.coreDistances[A], { color: col.c[1], w: 2.4, fill: 0.08, dash: null }); DEN.epsCircle(p, D.X[B], R.coreDistances[B], { color: col.c[2], w: 2.4, fill: 0.08, dash: null });
      p.clip(() => p.seg(D.X[A][0], D.X[A][1], D.X[B][0], D.X[B][1], { color: col.ink, w: 2, dash: [6, 4] }));
      for (let i = 0; i < n; i++) dot(p, i, { color: col.ink2, alpha: 0.8 });
      p.text((D.X[A][0] + D.X[B][0]) / 2, (D.X[A][1] + D.X[B][1]) / 2, 'd = ' + fx(dist(A, B)), { dy: -10, align: 'center', weight: 700, size: 12.5, halo: true, color: col.ink });
    } else if (step === 2) {
      const path = pathEdges(A, B); DEN.mst(p, D.X, R.mst, { color: col.ink2, w: 1.5, alpha: 0.7 });
      if (path.length) { DEN.mst(p, D.X, path.map((k) => R.mst[k]), { color: col.c[1], w: 4, alpha: 1 }); const hv = path.reduce((a, k) => (R.mst[k].weight > R.mst[a].weight ? k : a), path[0]); DEN.mst(p, D.X, [R.mst[hv]], { color: col.ink, w: 5, alpha: 1 }); }
      if (D.hand) R.mst.forEach((e) => p.text((D.X[e.a][0] + D.X[e.b][0]) / 2, 0, String(+e.weight.toFixed(3)), { dy: -14, align: 'center', size: 12, weight: 700, halo: true, color: col.ink2 }));
      for (let i = 0; i < n; i++) dot(p, i, { color: col.ink2, alpha: 0.9 });
    } else if (step === 3) {
      const ci = cutInfo, by = new Map(); ci.kept.forEach((k) => { const e = R.mst[k], lab = ci.pieceLabel(e.a); if (!by.has(lab)) by.set(lab, []); by.get(lab).push(e); });
      DEN.mst(p, D.X, ci.gone.map((k) => R.mst[k]), { color: col.axis, w: 1.2, alpha: 0.5 });
      for (const [lab, es] of by) DEN.mst(p, D.X, es, { color: UI.cls(lab).color, w: 2.6, alpha: 0.95 });
      for (let i = 0; i < n; i++) { const lab = ci.pieceLabel(i); if (lab < 0) dot(p, i, { color: col.muted, r: D.hand ? 5 : 3, alpha: 0.9 }); else { const st = UI.cls(lab); dot(p, i, { color: st.color, shape: st.shape }); } }
    } else if (step === 4) {
      const ci = cutInfo; for (let i = 0; i < n; i++) { const a = ci.alive(i); if (a < 0) dot(p, i, { color: col.muted, shape: 'cross', r: D.hand ? 5 : 3.6 }); else { const c = R.clusters[a - n]; if (c.selected) { const st = UI.cls(c.label); dot(p, i, { color: st.color, shape: st.shape }); } else dot(p, i, { color: col.ink2, alpha: 0.85 }); } }
    } else if (step === 5) {
      const C = R.clusters[selC - n], mem = membersOf(selC), inSel = new Set(mem);
      for (let i = 0; i < n; i++) { const st = finalStyle(i, false); dot(p, i, { color: st.color, shape: st.shape, r: st.r, alpha: inSel.has(i) || C.parent < 0 ? 0.95 : 0.45 }); }
      mem.forEach((i) => p.ring(D.X[i][0], D.X[i][1], (D.hand ? 10 : 7.2), { color: col.ink, w: 1.4 }));
    } else {
      DEN.probScatter(p, D.X, R.labels, R.probabilities, { rMin: D.hand ? 4 : 2.5, rMax: D.hand ? 10 : 7.5 });
    }
    handLabels(p, col); if (step <= 2 || step === 6) markAB(p, col);
  }
  S.plot.draw = drawScatter;
  const nearestOf = (i) => D.X.map((r, j) => ({ j, d: dist(i, j) })).sort((a, b) => a.d - b.d || a.j - b.j);
  const membersOf = (cid) => { const out = []; for (let i = 0; i < R.n; i++) if (M.chains[i].includes(cid)) out.push(i); return out; };

  dendro.draw = (p) => {
    if (!R) return; const ci = cutInfo, labs = new Array(R.n); for (let i = 0; i < R.n; i++) labs[i] = ci.pieceLabel(i);
    CLU.dendrogram(p, Ly, { labels: labs, cut: 1 / lam, leaves: R.n <= 120, xlabel: 'points, in tree order', ylabel: 'mutual reachability distance' });
  };
  const cutFromEvent = (e) => { const d = Math.max(Ly.maxHeight * 0.002, Math.min(Ly.maxHeight * 1.04, e.y)); lam = Math.max(M.lamLo, Math.min(M.lamHi, 1 / d)); lamAuto = false; stopPlay(); lamS.set(lam); cutInfo = cutAt(lam); render(); };
  dendro.on('down', (e) => { cutFromEvent(e); return true; }).on('move', (e) => cutFromEvent(e));
  dendro.canvas.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' || ev.key === 'ArrowUp' ? 1 : ev.key === 'ArrowLeft' || ev.key === 'ArrowDown' ? -1 : 0; if (!d) return; ev.preventDefault(); lam = Math.max(M.lamLo, Math.min(M.lamHi, lam * (d > 0 ? 1.08 : 1 / 1.08))); lamAuto = false; stopPlay(); lamS.set(lam); cutInfo = cutAt(lam); render(); });

  let treeLayout = null;
  ctree.draw = (p) => {
    if (!R) return; const col = p.col, n = R.n; treeLayout = DEN.condensedTree(p, R, { stability: step >= 5, minLabelWidth: 54, highlight: step >= 5 ? selC : null });
    const bar = (nd) => p.X(nd.x);
    treeLayout.nodes.forEach((nd) => { const wpx = nd.size * p.pw / (n * 1.04), hpx = Math.abs(p.Y(nd.lambdaDeath) - p.Y(nd.lambdaBirth)); if (wpx >= 26 && (nd.selected || hpx >= 18 || nd.parent < 0)) p.text(nd.x, nd.lambdaBirth, cname(nd.id), { px: false, dy: -8, align: 'center', size: 12, weight: 700, halo: true, color: col.ink }); });
    if (step === 3 || step === 4) { p.seg(p.vx[0], lam, p.vx[1], lam, { color: col.ink, w: 1.8, dash: [6, 5] }); p.text(p.vx[1], lam, 'λ = ' + f3(lam), { align: 'right', dy: -9, size: 12, weight: 700, halo: true, color: col.ink }); }
    if (step === 6 && R.labels[A] >= 0) { const nd = treeLayout.nodes[M.fromCl[A] - n], lp = M.lamPoint[A]; if (nd && isFinite(lp)) { p.dot(nd.x, lp, { r: 6, fill: col.surface, stroke: col.ink, lw: 2.2 }); p.text(nd.x, lp, 'A leaves at λ = ' + f3(lp), { dx: 10, dy: 0, size: 12, weight: 700, halo: true, color: col.ink }); } }
    p.setLabel('Condensed tree with ' + R.clusters.length + ' nodes; ' + R.nClusters + ' kept as clusters');
  };
  ctree.on('down', (e) => {
    if (!treeLayout) return false; const n = R.n, sc = ctree.pw / (n * 1.04); let best = null;
    for (const nd of treeLayout.nodes) { if (Math.abs(e.x - nd.x) <= nd.size / 2 + 6 / sc && e.y >= nd.lambdaBirth - 1e-9 && e.y <= nd.lambdaDeath + 1e-9 && (!best || nd.size < best.size)) best = nd; }
    if (best) { selC = best.id; if (step < 5) setStep(5); render(); } return false;
  });
  ctree.canvas.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' || ev.key === 'ArrowDown' ? 1 : ev.key === 'ArrowLeft' || ev.key === 'ArrowUp' ? -1 : 0; if (!d) return; ev.preventDefault(); const k = Math.max(0, Math.min(R.clusters.length - 1, selC - R.n + d)); selC = R.n + k; if (step < 5) setStep(5); render(); });
  window.addEventListener('themechange', () => render());

  /* ---------- clicks and keys on the scatter ---------- */
  S.plot.on('down', (e) => {
    const i = DEN.nearest(S.plot, D.X, e.px, e.py, 16); if (i < 0) return false;
    if (step === 1 || step === 2) { if (nextPick === 'A') { A = i; nextPick = 'B'; } else { B = i; nextPick = 'A'; } } else A = i;
    aSel.set(String(A)); bSel.set(String(B)); render(); return false;
  });
  S.plot.on('hover', (e) => {
    const i = DEN.nearest(S.plot, D.X, e.px, e.py, 14); if (i < 0) return UI.tip.hide();
    UI.tip.show('<b>' + (D.hand ? 'the point ' + HAND[i] : 'point #' + i) + '</b><br>core distance ' + fx(R.coreDistances[i]) + '<br>' + (step >= 5 ? (R.labels[i] < 0 ? 'noise' : 'cluster ' + (R.labels[i] + 1)) + ', probability ' + R.probabilities[i].toFixed(2) : 'click to select'), e.cx, e.cy);
  });
  S.plot.on('leave', () => UI.tip.hide());
  S.plot.canvas.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0; if (!d) return; A = (A + d + R.n) % R.n; aSel.set(String(A)); ev.preventDefault(); render(); });

  /* ---------- text for each step ---------- */
  const eq = (s) => '<span class="eq">' + s + '</span>';
  function stepText() {
    const n = R.n, m = R.minSamples, cd = R.coreDistances;
    if (step === 0) {
      const near = nearestOf(A, m).slice(0, m).map((o) => o.d), shown = m <= 6 ? near.map((v, k) => (k === 0 ? '0 (itself)' : fx(v))) : ['0 (itself)', fx(near[1]), fx(near[2]), '…', fx(near[m - 2]), fx(near[m - 1])];
      shown[shown.length - 1] = '<b>' + shown[shown.length - 1] + '</b>';
      return '<p>Every point gets a <b>core distance</b>: how far you must go to reach <b>' + m + '</b> point' + (m === 1 ? '' : 's') + ', <b>counting the point itself as the first</b>. A dense area gives a small core distance, a sparse area a big one. The thin circles on the picture have the core distance as their radius.</p>' +
        '<p>Point A is ' + pname(A) + (D.hand ? '' : ' at (' + D.X[A][0].toFixed(2) + ', ' + D.X[A][1].toFixed(2) + ')') + '. The distances from A to the points nearest to it, nearest first:</p><div class="arith">' + shown.join(', ') + '</div>' +
        '<p>The ' + m + (m === 1 ? 'st' : m === 2 ? 'nd' : m === 3 ? 'rd' : 'th') + ' one is the core distance: <b>core(A) = ' + fx(cd[A]) + '</b> (the orange circle; the orange points are the ' + m + ' nearest). Over all points the core distance is ' + fx(M.coreMin) + ' at the smallest, ' + fx(M.coreMed) + ' in the middle and ' + fx(M.coreMax) + ' at the largest.</p>';
    }
    if (step === 1) {
      const d = dist(A, B), ca = cd[A], cb = cd[B], mr = Math.max(ca, cb, d), who = mr === ca && ca > Math.max(cb, d) ? 'core(A)' : mr === cb && cb > Math.max(ca, d) ? 'core(B)' : mr === d && d >= Math.max(ca, cb) ? 'the plain distance d(A, B)' : 'a tie';
      const said = A === B ? 'A and B are the same point: choose two different points.' : who === 'the plain distance d(A, B)' ? 'The plain distance is the biggest of the three, so it is kept: the two points are in dense areas and nothing changes.' : who === 'a tie' ? 'Two of the three are equal and largest.' : who + ' is the biggest of the three, so the pair is pushed away from each other: the distance rises from ' + fx(d) + ' to ' + fx(mr) + '.';
      return '<p>HDBSCAN replaces every distance by the <b>mutual reachability distance</b>: ' + eq('d<sub>mreach</sub>(a, b) = max( core(a), core(b), d(a, b) )') + '. It never makes a distance smaller. A point in a sparse area is treated as far from everything, as far as its own core distance.</p>' +
        '<p>Arithmetic for A (' + ptName(A) + ') and B (' + ptName(B) + '):</p><div class="arith">d(A, B) = ' + fx(d) + '<br>core(A) = ' + fx(ca) + '<br>core(B) = ' + fx(cb) + '<br>d<sub>mreach</sub> = max(' + fx(ca) + ', ' + fx(cb) + ', ' + fx(d) + ') = <b>' + fx(mr) + '</b></div><p>' + said + '</p>' +
        '<p>Over all ' + CLU.n(M.pairs) + ' pairs of points, <b>' + CLU.pct(M.raisedShare, 0) + '</b> have their distance raised (' + CLU.n(M.raised) + ' pairs). The others keep their plain distance.</p>' + (D.hand ? matrixHtml() : '');
    }
    if (step === 2) {
      const path = pathEdges(A, B), ws = path.map((k) => R.mst[k].weight), hv = ws.length ? Math.max.apply(null, ws) : 0, heavy = R.mst.slice(-5).reverse().map((e) => fx(e.weight));
      return '<p>Now connect all ' + n + ' points with the mutual reachability distances so that <b>everything is joined, there is no loop, and the total length is smallest</b>. That is the <b>minimum spanning tree</b>: ' + (n - 1) + ' edges for ' + n + ' points. Its total weight is ' + fx(R.mst.reduce((s, e) => s + e.weight, 0)) + '.</p>' +
        '<p>Why this is enough: two points are in the same piece at distance level t exactly when a chain of edges of weight at most t joins them, and the tree holds the best chains. So <b>the tree is the whole hierarchy</b>.</p>' +
        (path.length && A !== B ? '<p>The orange path joins A and B through ' + path.length + ' edge' + (path.length === 1 ? '' : 's') + ' of weight ' + ws.map((w) => fx(w)).join(', ') + '. A and B belong to the same piece once the level reaches the <b>heaviest edge on the path, ' + fx(hv) + '</b> (the thick black edge), that is at λ = 1 / ' + fx(hv) + ' = ' + f3(1 / hv) + '.</p>' : '<p>Choose two different points A and B to see the path between them.</p>') +
        '<p>The five heaviest edges of the whole tree weigh ' + heavy.join(', ') + '. They are the last merges: cut them and the data falls apart into its main pieces.</p>';
    }
    if (step === 3) {
      const ci = cutInfo;
      return '<p>Let ' + eq('λ = 1 / distance') + '. A large λ means a short distance: only the densest points stay joined. <b>Keep the tree edges of weight at most 1/λ and look at the connected pieces</b>: that is the clustering of the hierarchy at that level (single linkage on the mutual reachability distance). The grey faint lines are the edges that are cut.</p>' +
        '<div class="arith">λ = ' + f3(lam) + '  →  keep edges of weight ≤ 1 / ' + f3(lam) + ' = ' + fx(1 / lam) + '<br>edges kept: ' + ci.kept.length + ' of ' + (n - 1) + '<br>pieces: ' + ci.nComp + ' = ' + ci.nBig + ' with at least ' + R.minClusterSize + ' points (min_cluster_size) + ' + ci.nSmall + ' smaller</div>' +
        '<p>Drag λ from small to large, or press <b>Play</b>. At a small λ everything is one piece. As λ grows the groups separate first, then single points peel off. HDBSCAN looks at <b>all levels at once</b>, instead of choosing one eps.</p>' + bestText();
    }
    if (step === 4) {
      const ci = cutInfo, kids = R.clusters.length;
      return '<p>The hierarchy has ' + (n - 1) + ' merges, too many details. <b>Condense</b> it by walking down from the top (λ grows). At each split of a piece:</p><ul><li>both parts have at least <b>' + R.minClusterSize + '</b> points: a real split, two new nodes are born;</li><li>only one part does: that part is the <b>same</b> node going on, and the points of the small part <b>fall out</b> at this λ;</li><li>neither does: the node ends and all its points fall out.</li></ul>' +
        '<p>Here ' + (n - 1) + ' merges leave <b>' + M.splits + ' real split' + (M.splits === 1 ? '' : 's') + '</b>, so the condensed tree has ' + kids + ' node' + (kids === 1 ? '' : 's') + ' (root included). A bar is as wide as the number of points still in the node. The dashed line at λ = ' + f3(lam) + ' crosses <b>' + ci.nBig + '</b> bar' + (ci.nBig === 1 ? '' : 's') + ': the pieces with at least ' + R.minClusterSize + ' points. The ' + ci.smallPts + ' point' + (ci.smallPts === 1 ? '' : 's') + ' in smaller pieces ' + (ci.smallPts === 1 ? 'has' : 'have') + ' already fallen out (grey crosses).</p>' +
        '<p>On the picture the coloured points belong to a node that is kept at the end; the dark dots belong to a node that will be replaced by its children (or is the root).</p>';
    }
    if (step === 5) return stabilityText();
    return probabilityText();
  }
  function bestText() {
    if (R.nClusters < 2) return ''; const aliveNow = R.clusters.filter((c) => c.selected && c.lambdaBirth < lam && lam <= c.lambdaDeath).length;
    return '<p>At this level <b>' + aliveNow + ' of the ' + R.nClusters + '</b> clusters that HDBSCAN will keep are alive (as pieces of at least ' + R.minClusterSize + ' points). ' + (M.bestAlive < R.nClusters ? 'No single level has all ' + R.nClusters + ' alive together: the best level has ' + M.bestAlive + '. A dense group separates at a high λ, but by then a sparse group has already dissolved into single points. That is why one eps (one cut) cannot find them all, and why HDBSCAN keeps each group from its own level.' : 'There is a level where all of them are alive together, so one cut would also work on this data.') + '</p>';
  }
  function groupRows(cid) {
    const rows = R.condensed.filter((r) => r.parent === cid), by = new Map(); rows.forEach((r) => { const key = r.lambda; if (!by.has(key)) by.set(key, { lambda: key, size: 0, count: 0 }); const g = by.get(key); g.size += r.childSize; g.count++; });
    return Array.from(by.values()).sort((a, b) => a.lambda - b.lambda);
  }
  function stabilityText() {
    const n = R.n, C = R.clusters[selC - n], birth = C.lambdaBirth, rows = groupRows(selC);
    const terms = rows.map((g) => '(' + f3(g.lambda) + ' − ' + f3(birth) + ') × ' + g.size + ' = ' + f3((g.lambda - birth) * g.size)), total = rows.reduce((s, g) => s + (g.lambda - birth) * g.size, 0);
    const longList = terms.length > 6 ? terms.slice(0, 4).concat(['… ' + (terms.length - 5) + ' more rows …', terms[terms.length - 1]]) : terms;
    const kids = C.children.map((c) => R.clusters[c - n]), sum = kids.reduce((s, k) => s + k.subtreeStability, 0);
    let decide;
    if (selMode === 'leaf') decide = C.parent < 0 ? 'The root is never a cluster.' : kids.length ? 'leaf keeps only nodes with no children, so <b>' + cname(selC) + ' is not kept</b>.' : '<b>' + cname(selC) + ' is a leaf, so leaf keeps it</b>.';
    else if (C.parent < 0) decide = kids.length ? 'The root is never a cluster. (If it could be, eom would compare its S = ' + f3(C.stability) + ' with its children\'s best total ' + f3(sum) + ': ' + (C.stability >= sum ? 'the root would win' : 'the children win') + '.)' : 'The root has no real split below it, so nothing can be kept: <b>every point is noise</b>.';
    else if (!kids.length) decide = 'A leaf has nothing below it to compare with, so eom keeps it' + (C.selected ? '.' : ' (unless a node above it is kept).');
    else decide = 'eom compares S(' + cname(selC) + ') = ' + f3(C.stability) + ' with the best total of its children, ' + kids.map((k) => f3(k.subtreeStability)).join(' + ') + ' = ' + f3(sum) + '. ' + (C.stability >= sum ? '<b>S is at least as big, so ' + cname(selC) + ' is kept</b> and everything below it is dropped.' : '<b>The children are better, so ' + cname(selC) + ' is not kept</b> and the children\'s choice is passed up.');
    return '<p><b>Stability</b> says how long a node lives and how many points it holds. ' + eq('S(C) = Σ (λ<sub>row</sub> − λ<sub>birth</sub>) × points in the row') + ', summed over the rows that leave the node. A node that stays wide over a long range of λ is stable.</p>' +
      '<p>Node <b>' + cname(selC) + '</b> (' + (C.size) + ' points at birth, born at λ = ' + f3(birth) + '. Click another bar in the tree to explain it):</p><div class="arith">' + longList.join('<br>') + '<br>S = ' + f3(total) + (Math.abs(total - C.stability) > 1e-9 * Math.max(1, total) ? '' : '') + '</div><p>' + decide + '</p>' +
      '<p>The table below the tree lists every node and the decision. Selection method now: <b>' + selMode + '</b>' + (selMode === 'eom' ? ' (excess of mass).' : ' (every leaf; more, smaller clusters and more noise).') + '</p>';
  }
  function probabilityText() {
    const n = R.n, i = A, k = R.labels[i], p = R.probabilities[i];
    if (!R.nClusters) return '<p>No node was kept, so <b>every point is noise</b> with probability 0. Lower min_cluster_size to allow a real split.</p>';
    if (k < 0) return '<p>Point A (' + ptName(i) + ') is <b>noise</b>: it never belongs to a node that was kept, so its label is −1 and its probability is 0. It fell out of the root at λ = ' + f3(M.lamPoint[i]) + (M.fromCl[i] === n ? '' : ' (from ' + cname(M.fromCl[i]) + ')') + '.</p>' + probNote();
    const C = R.clusters[R.selected[k] - n], lp = M.lamPoint[i], mx = C.lambdaDeath, direct = M.fromCl[i];
    return '<p>Every clustered point gets a <b>probability</b>: how long it stays in its cluster, compared with the longest-lived point of that cluster. The marker size shows it: a big marker is a strong member, a small one fell out early.</p>' +
      '<p>Point A (' + ptName(i) + ') is in <b>cluster ' + (k + 1) + '</b> (node ' + cname(R.selected[k]) + '). It falls out of ' + (direct === R.selected[k] ? 'that node' : cname(direct) + ', inside it') + ' at λ<sub>p</sub> = ' + f3(lp) + ', and the largest λ at which any point leaves the cluster is λ<sub>max</sub> = ' + f3(mx) + '.</p>' +
      '<div class="arith">probability = min(' + f3(lp) + ', ' + f3(mx) + ') / ' + f3(mx) + ' = <b>' + p.toFixed(2) + '</b></div>' + probNote();
  }
  const probNote = () => '<p>Cluster sizes: ' + (R.nClusters ? R.sizes.map((s, k) => 'cluster ' + (k + 1) + ' has ' + s).join(', ') : 'none') + '; noise ' + M.noiseN + ' (' + CLU.pct(M.noiseN / R.n, 0) + '). Points with a probability below 0.5: ' + R.probabilities.filter((q, i) => R.labels[i] >= 0 && q < 0.5).length + '.</p>';
  function matrixHtml() {
    const n = R.n, th = HAND.map((v) => '<th scope="col">' + v + '</th>').join('');
    let rows = ''; for (let i = 0; i < n; i++) { rows += '<tr><th scope="row">' + HAND[i] + '</th>'; for (let j = 0; j < n; j++) { const d = dist(i, j), mr = i === j ? 0 : Math.max(R.coreDistances[i], R.coreDistances[j], d), cls = (i === A && j === B) || (i === B && j === A) ? 'pair ' : '', up = mr > d + 1e-12 ? 'up' : ''; rows += '<td class="' + cls + up + '"><button class="pick" type="button" data-a="' + i + '" data-b="' + j + '" aria-label="' + HAND[i] + ' and ' + HAND[j] + ': ' + mr + '">' + mr + '</button></td>'; } rows += '</tr>'; }
    return '<p><b>All mutual reachability distances</b> of the eight points. A shaded cell is a distance that was raised above the plain distance. Click a cell to choose that pair.</p><div class="scroll"><table class="t compact mx"><caption class="sr-only">Mutual reachability distance of every pair of the eight points</caption><thead><tr><th></th>' + th + '</tr></thead><tbody>' + rows + '</tbody></table></div>';
  }

  /* ---------- tables ---------- */
  function sw(k) { const st = UI.cls(k), s = UI.legendSwatch(st.shape, st.color); const w = h('span', { class: 'sw' }); w.append(s); return w; }
  function drawEom() {
    const n = R.n, C = R.clusters; eomBody.textContent = '';
    const head = ['Node', 'Born at λ', 'Points at birth', 'Stability S', selMode === 'eom' ? 'Best total of its children' : 'Children', 'Decision'];
    const covered = new Set(); R.selected.forEach((id) => { const st = [id]; while (st.length) { const c = st.pop(); C[c - n].children.forEach((k) => { covered.add(k); st.push(k); }); } });
    const tb = h('tbody'); C.forEach((c) => {
      const kids = c.children.map((k) => C[k - n]), sum = kids.reduce((s, k) => s + k.subtreeStability, 0); let dec;
      if (c.selected) dec = 'kept as cluster ' + (c.label + 1) + (selMode === 'eom' ? (kids.length ? ' (S ≥ children)' : ' (leaf)') : ' (leaf)');
      else if (covered.has(c.id)) dec = 'inside a kept node';
      else if (c.parent < 0) dec = 'root: never a cluster';
      else dec = selMode === 'leaf' ? 'not a leaf' : 'children win (S < ' + f3(sum) + ')';
      tb.append(h('tr', { class: c.id === selC ? 'cur' : '' }, h('td', null, h('button', { class: 'pick', type: 'button', onclick() { selC = c.id; render(); } }, c.selected ? sw(c.label) : null, cname(c.id))), h('td', { text: f3(c.lambdaBirth) }), h('td', { text: String(c.size) }), h('td', { text: f3(c.stability) }), h('td', { text: kids.length ? (selMode === 'eom' ? f3(sum) : kids.map((k) => cname(k.id)).join(', ')) : '–' }), h('td', { text: dec, style: { textAlign: 'left', fontWeight: c.selected ? '700' : '500' } })));
    });
    eomBody.append(h('div', { class: 'scroll' }, h('table', { class: 't compact', style: { minWidth: '520px' } }, h('caption', { class: 'sr-only', text: 'Every node of the condensed tree with its stability and the decision of the selection method' }), h('thead', null, h('tr', null, head.map((t, k) => h('th', { scope: 'col', text: t, style: k === head.length - 1 ? { textAlign: 'left' } : null })))), tb)));
    eomBody.append(h('p', { class: 'note', html: 'The "best total of its children" is the larger of each child\'s own stability and the total of the best choices below it. Click a node name to explain it above. Nodes are named <b>root</b> and N1, N2, … in the order scikit-learn numbers them.' }));
  }
  function drawPoints() {
    const n = R.n, cols = ['Point', D.hand ? 'Position' : 'Position (x, y)', 'Core distance']; if (step >= 5) cols.push('Cluster'); if (step >= 6) cols.push('Probability'); if (step >= 3) cols.push('Falls out of', 'at λ');
    const tb = h('tbody');
    for (let i = 0; i < n; i++) {
      const cells = [h('td', null, h('button', { class: 'pick', type: 'button', 'aria-label': 'Select ' + ptName(i) + ' as point A', onclick() { A = i; aSel.set(String(i)); render(); } }, ptName(i))), h('td', { text: D.hand ? String(HAND[i]) : D.X[i][0].toFixed(2) + ', ' + D.X[i][1].toFixed(2) }), h('td', { text: fx(R.coreDistances[i]) })];
      if (step >= 5) cells.push(h('td', null, R.labels[i] < 0 ? 'noise' : h('span', null, sw(R.labels[i]), String(R.labels[i] + 1))));
      if (step >= 6) cells.push(h('td', { text: R.probabilities[i].toFixed(2) }));
      if (step >= 3) cells.push(h('td', { text: cname(M.fromCl[i]) }), h('td', { text: f3(M.lamPoint[i]) }));
      tb.append(h('tr', { class: i === A ? 'cur' : '' }, cells));
    }
    ptBody.textContent = ''; ptBody.append(h('div', { class: 'scroll-tall' }, h('table', { class: 't compact', style: { minWidth: '320px' } }, h('caption', { class: 'sr-only', text: 'Core distance, cluster and probability of every point' }), h('thead', null, h('tr', null, cols.map((t) => h('th', { scope: 'col', text: t })))), tb)));
  }

  /* ---------- render ---------- */
  function ariText() {
    if (!D.y) return 'no true groups here'; const a = ML.ariNoiseApart(R.labels, D.y); return Math.abs(a) < 0.005 ? '0.00' : a.toFixed(2);
  }
  function render() {
    if (!R) return;
    title.textContent = 'Step ' + (step + 1) + ' of ' + STEPS.length + ': ' + STEPS[step].title;
    const tOf = { 0: 'The thin circles are core distances. The orange circle belongs to point A.', 1: 'The two bold circles are the core distances of A and B; the dashed line is their plain distance.', 2: 'Grey lines are the spanning tree. The orange path joins A and B; the thick black edge is its heaviest.', 3: 'Coloured lines are tree edges kept at this level; faint grey lines are cut. Each coloured piece is one connected component.', 4: 'Colour and shape: nodes that will be kept. Dark dots: nodes that will not be kept as they are. Grey crosses: points that have already fallen out.', 5: 'The final clusters. Rings mark the points of the node you chose to explain.', 6: 'Marker size = membership probability. Grey crosses = noise (probability 0).' };
    legendBox.textContent = ''; legendBox.append(h('p', { class: 'cap', style: { fontSize: '13px', color: 'var(--muted)', margin: '8px 6px 0' }, text: tOf[step] }));
    if (step >= 5 && R.nClusters) CLU.legend(legendBox, R.nClusters).append(h('span', null, UI.legendSwatch('cross', UI.colors().muted), 'noise'));
    S.plot.setLabel('Step ' + (step + 1) + ': ' + STEPS[step].title + '. ' + R.nClusters + ' clusters, ' + M.noiseN + ' noise points.');
    EX.textContent = ''; EX.append(h('div', { class: 'stephead' }, h('b', { text: 'What happens in step ' + (step + 1) }), h('span', { text: STEPS[step].title })), h('div', { class: 'body', html: stepText() }));
    EX.querySelectorAll('button[data-a]').forEach((b) => b.addEventListener('click', () => { A = +b.dataset.a; B = +b.dataset.b; aSel.set(String(A)); bSel.set(String(B)); render(); }));
    dCard.style.display = step === 3 ? '' : 'none'; cCard.style.display = step >= 4 ? '' : 'none'; EOM.style.display = step === 5 ? '' : 'none';
    c3.style.display = step === 3 || step === 4 ? '' : 'none'; bSel.el.style.display = step === 1 || step === 2 ? '' : 'none';
    cCap.innerHTML = step === 4 ? 'The vertical axis is λ = 1 / distance: the root is at the top and density grows downwards. Each bar is a node, as wide as the number of points still in it; a step inwards on a bar is a point falling out. Horizontal lines are real splits. Coloured bars will be kept as clusters. Click a bar to explain it.' :
      step === 5 ? 'The number on each bar is its stability S. The outlined bar is the node explained above. Coloured bars are kept as clusters; grey bars are not.' : 'The node A belongs to is marked with a dot where A falls out. Coloured bars are the kept clusters.';
    const sel = R.selected.length;
    RD.set('core', fx(M.coreMin) + ' / ' + fx(M.coreMed) + ' / ' + fx(M.coreMax));
    RD.set('spl', String(M.splits)); RD.set('cand', String(R.clusters.length)); RD.set('kept', String(sel), sel ? '' : 'bad'); RD.set('noise', M.noiseN + ' (' + CLU.pct(M.noiseN / R.n, 0) + ')'); RD.set('ari', D.y ? ariText() : '–');
    rdNote.innerHTML = D.y ? 'ARI scores every noise point of the generator and of HDBSCAN as a group of its own (ML.ariNoiseApart), so calling a true group noise is not rewarded. The generator drew ' + trueText() + '.' : 'The eight points of the by-hand example have no true groups: two clusters appear, and the point 7 is noise.';
    if (step === 5) drawEom(); drawPoints();
    S.plot.redraw(); dendro.redraw(); ctree.redraw(); sizeScroll();
  }
  function trueText() { const c = {}; D.y.forEach((v) => { c[v] = (c[v] || 0) + 1; }); const ks = Object.keys(c).filter((k) => +k >= 0).sort(); return ks.map((k) => c[k]).join(', ') + ' points in its ' + ks.length + ' groups and ' + (c[-1] || 0) + ' noise points'; }
  function recompute() { fit(); render(); }
  applyPreset(true); fit(); lamS.set(lam); render();
})();
