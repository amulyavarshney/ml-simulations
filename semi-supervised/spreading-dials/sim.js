/* Label spreading dials: live label spreading (scikit-learn's LabelSpreading, ML.spreader) on the 300 moons or on 600 overlapping blobs, both TOYS made by us, next to a supervised logistic regression
 * trained on the same labels. Dials: kernel (rbf or knn), gamma or k, alpha, rounds allowed (max_iter). Labels: the two tips (default), click to add or remove, one wrong label, random labels.
 * ACCURACY (the same rule as the class numbers): moons = share of the points that are NOT labelled that the model gets right (scikit-learn's score, which uses predict); blobs = share of 2,000 NEW points from the same recipe.
 * CLASS NUMBERS come from pinned12.js (findings12.json); a draw made on the page is a "fresh run" with JavaScript random numbers. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const GAMMAS = [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50];
  const CURVE_ALPHAS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99];
  const ROUNDS = [5, 30, 5000];
  const TYPICAL_SEED = 157; // the blobs draw (JavaScript random numbers) that sits closest to the class means: spreading 63.1%, supervised 70.7%
  const TEST_OFFSET = 90000, LABEL_OFFSET = 5000;
  const CLASS_DIALS = { moons: { kernel: 'rbf', gamma: 20, k: 7, alpha: 0.99, rounds: 5000 }, blobs: { kernel: 'knn', gamma: 1, k: 7, alpha: 0.2, rounds: 5000 } };

  /** a data set: {id, n, X, y (the truth), xlim, ylim, lab0 [[row, label]] (the starting labels), wrongRow, test ({X, y} or null), title} */
  function makeDataset(id, kind, seed) {
    if (id === 'moons') {
      const M = ML.moons12(); let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const q of M.X) { x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]); }
      return { id, n: M.X.length, X: M.X, y: M.y, xlim: [x0 - 0.25, x1 + 0.25], ylim: [y0 - 0.2, y1 + 0.25], lab0: [[M.tip0, 0], [M.tip1, 1]], wrongRow: M.wrongPoint, test: null, title: 'two moons (300 points)', kind: 'class', seed: 0 };
    }
    let X, y, lab;
    if (kind === 'slide') { const O = ML.toys12().overlap; X = O.X; y = Array.from(O.y); lab = O.labelled.slice(); seed = 0; }
    else { const b = ML.overlapBlobs(600, { seed }); X = b.X; y = Array.from(b.y); lab = ML.labelledDraw(y, 5, { seed: seed + LABEL_OFFSET }); }
    const te = ML.overlapBlobs(2000, { seed: (kind === 'slide' ? 0 : seed) + TEST_OFFSET }); let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const q of X) { x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]); }
    // the centre of the first class, for "add one wrong label": the unlabelled point of class 0 closest to (-1, 0)
    let wr = -1, wd = Infinity; for (let i = 0; i < X.length; i++) if (y[i] === 0 && lab.indexOf(i) < 0) { const dd = (X[i][0] + 1) ** 2 + X[i][1] ** 2; if (dd < wd) { wd = dd; wr = i; } }
    return { id, n: X.length, X, y, xlim: [x0 - 0.5, x1 + 0.5], ylim: [y0 - 0.5, y1 + 0.5], lab0: lab.map((r) => [r, y[r]]), wrongRow: wr, test: { X: te.X, y: Array.from(te.y) }, title: 'two overlapping blobs (600 points)', kind: kind === 'slide' ? 'slide' : kind === 'typical' ? 'typical' : 'random', seed };
  }

  const graphCache = new Map();
  function graphFor(ds, d) {
    const key = ds.id + '|' + ds.kind + '|' + ds.seed + '|' + d.kernel + '|' + (d.kernel === 'rbf' ? d.gamma : d.k);
    let g = graphCache.get(key); if (g) return g;
    g = d.kernel === 'rbf' ? ML.rbfGraph(ds.X, d.gamma) : ML.knnGraph(ds.X, d.k);
    if (graphCache.size > 5) graphCache.delete(graphCache.keys().next().value); graphCache.set(key, g); return g;
  }
  /** the labels array (-1 = unlabelled) of a Map row -> label */
  function labelArray(n, labels) { const yl = new Array(n).fill(-1); labels.forEach((v, r) => { yl[r] = v; }); return yl; }
  function runSpread(ds, yl, d, alpha) {
    return ML.spreader('spreading', ds.X, yl, { graph: graphFor(ds, d), kernel: d.kernel, alpha: alpha == null ? d.alpha : alpha, maxIter: d.rounds, tol: 1e-3 }).run().result();
  }
  /** accuracy of predictions with the page's rule: moons = the points that are not labelled (predAll indexed by row), blobs = 2,000 new points */
  function accuracyOf(ds, unl, predAll, predTest) {
    if (ds.test) return ML.accuracyOf(ds.test.y, predTest);
    if (!unl.length) return NaN; let c = 0; for (const i of unl) if (predAll[i] === ds.y[i]) c++; return c / unl.length;
  }
  /** everything the page shows for one state: labels (Map row -> label), dials d = {kernel, gamma, k, alpha, rounds} */
  function fitAll(ds, labels, d) {
    const n = ds.n, yl = labelArray(n, labels), rows = [...labels.keys()].sort((a, b) => a - b), unl = []; for (let i = 0; i < n; i++) if (yl[i] < 0) unl.push(i);
    const R = { ds, yl, rows, unl, nLab: rows.length, nUnl: unl.length, counts: [0, 0], wrong: 0, d: Object.assign({}, d) };
    rows.forEach((r) => { R.counts[yl[r]]++; if (yl[r] !== ds.y[r]) R.wrong++; });
    if (!rows.length) { R.error = 'none'; return R; }
    const res = runSpread(ds, yl, d), predAll = res.predict(ds.X), predTest = ds.test ? res.predict(ds.test.X) : null, unreached = [];
    for (const i of unl) if (!res.reached[i]) unreached.push(i);
    let tAll = 0; for (let i = 0; i < n; i++) if (res.transduction[i] === ds.y[i]) tAll++;
    R.ls = { pred: predAll, acc: accuracyOf(ds, unl, predAll, predTest), nIter: res.nIter, converged: res.converged, unreached, transAllAcc: tAll / n, classes: res.classes };
    if (R.counts[0] > 0 && R.counts[1] > 0) {
      const model = ML.lrFit(ds.X, yl, { C: 1, rows }), pa = model.predict(ds.X), pt = ds.test ? model.predict(ds.test.X) : null;
      R.sup = { model, pred: pa, acc: accuracyOf(ds, unl, pa, pt) };
    } else R.sup = null;
    return R;
  }
  /** label spreading accuracy at each alpha of CURVE_ALPHAS with the other dials as they are */
  function alphaCurve(ds, labels, d) {
    const yl = labelArray(ds.n, labels), unl = []; for (let i = 0; i < ds.n; i++) if (yl[i] < 0) unl.push(i); if (!labels.size) return CURVE_ALPHAS.map(() => NaN);
    const Xu = unl.map((i) => ds.X[i]);
    return CURVE_ALPHAS.map((a) => { const res = runSpread(ds, yl, d, a); if (ds.test) return ML.accuracyOf(ds.test.y, res.predict(ds.test.X)); if (!unl.length) return NaN; return ML.accuracyOf(unl.map((i) => ds.y[i]), res.predict(Xu)); });
  }
  const stats = (a) => {
    const n = a.length, m = a.reduce((x, y) => x + y, 0) / n, sd = Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / Math.max(1, n - 1)), s = a.slice().sort((x, y) => x - y);
    return { mean: m, sd, p5: s[Math.floor(0.05 * n)], p95: s[Math.min(n - 1, Math.floor(0.95 * n))], min: s[0], max: s[n - 1] };
  };
  /** one fresh draw of the labels for `count` draws: moons = one random point per moon, blobs = a new set of blobs with 5 labels per class (JavaScript random numbers) */
  function* draws(ids, d, count, seed0, out) {
    const moons = ids === 'moons', M = moons ? makeDataset('moons') : null, c0 = [], c1 = []; if (moons) for (let i = 0; i < M.n; i++) (M.y[i] === 0 ? c0 : c1).push(i);
    for (let s = 0; s < count; s++) {
      let ds, labels = new Map();
      if (moons) { const rng = ML.safeRng(seed0 + s); ds = M; labels.set(c0[Math.floor(rng() * c0.length)], 0); labels.set(c1[Math.floor(rng() * c1.length)], 1); }
      else { ds = makeDataset('blobs', 'random', seed0 + s); ds.lab0.forEach((q) => labels.set(q[0], q[1])); }
      const yl = labelArray(ds.n, labels), unl = []; for (let i = 0; i < ds.n; i++) if (yl[i] < 0) unl.push(i);
      const res = ML.spreader('spreading', ds.X, yl, { graph: moons ? graphFor(ds, d) : (d.kernel === 'rbf' ? ML.rbfGraph(ds.X, d.gamma) : ML.knnGraph(ds.X, d.k)), kernel: d.kernel, alpha: d.alpha, maxIter: d.rounds, tol: 1e-3 }).run().result();
      const rows = [...labels.keys()], model = ML.lrFit(ds.X, yl, { C: 1, rows });
      if (ds.test) { out.ls.push(ML.accuracyOf(ds.test.y, res.predict(ds.test.X))); out.sup.push(ML.accuracyOf(ds.test.y, model.predict(ds.test.X))); }
      else { const Xu = unl.map((i) => ds.X[i]), yu = unl.map((i) => ds.y[i]); out.ls.push(ML.accuracyOf(yu, res.predict(Xu))); out.sup.push(ML.accuracyOf(yu, model.predict(Xu))); }
      yield (s + 1) / count;
    }
  }
  /** the class number that matches a state exactly (moons, the two tips, rbf gamma 20, converged), or null */
  function classMatch(R) {
    const P = ML.pinned12().findings, ds = R.ds, d = R.d; if (ds.id !== 'moons' || d.kernel !== 'rbf' || d.gamma !== 20 || d.rounds < 5000) return null;
    const M = ML.moons12(), keys = R.rows.join(',');
    if (keys === [M.tip0, M.tip1].sort((a, b) => a - b).join(',') && !R.wrong) { const v = P.moons.tips.label_spreading_by_alpha[String(d.alpha)]; return v == null ? null : { ls: v, sup: P.moons.tips.supervised, what: 'the two tips' }; }
    if (keys === [M.tip0, M.tip1, M.wrongPoint].sort((a, b) => a - b).join(',') && R.wrong === 1 && d.alpha === 0.99) return { ls: P.moons.one_wrong_label.label_spreading_accuracy_on_unlabelled, sup: null, what: 'the two tips and one wrong label' };
    return null;
  }
  const API = { GAMMAS, CURVE_ALPHAS, ROUNDS, TYPICAL_SEED, CLASS_DIALS, makeDataset, fitAll, alphaCurve, classMatch, stats, draws, labelArray, runSpread };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('semi-supervised/spreading-dials');
  const h = UI.h, P12 = ML.pinned12().findings, pct = SSL.pct, f = SSL.f;
  const dialsOf = { moons: Object.assign({}, CLASS_DIALS.moons), blobs: Object.assign({}, CLASS_DIALS.blobs) };
  const S = { id: 'moons', ds: makeDataset('moons'), labels: null, mode: 'true', blobKind: 'typical', blobSeed: TYPICAL_SEED, randomCount: 0, showGraph: false, cur: -1, R: null, curve: null, batch: null, lastMsg: '' };
  const D = () => dialsOf[S.id];
  const resetLabels = () => { S.labels = new Map(S.ds.lab0.map((q) => [q[0], q[1]])); };
  resetLabels();

  document.head.append(h('style', { text: '.sd-score{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;padding:12px 14px}.sd-tile{border:1px solid var(--line);border-radius:10px;padding:8px 10px;background:var(--surface);min-width:0}.sd-tile .k{display:block;font-size:12.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}.sd-tile b{display:block;font-size:28px;line-height:1.15;font-variant-numeric:tabular-nums;color:var(--ink)}.sd-tile .s{display:block;font-size:12.5px;color:var(--ink2)}.sd-tile.good b{color:var(--good)}.sd-tile.bad b{color:var(--bad)}.sd-cap{margin:0 14px 12px;font-size:13px}.sd-two{display:grid;gap:14px;grid-template-columns:repeat(2,minmax(0,1fr))}.sd-msg{margin:0 6px}.sd-cls table.t td small{display:block;color:var(--muted);font-size:11.5px;font-weight:500;margin-top:1px}table.t td:first-child{min-width:0}@media (max-width:760px){.sd-two{grid-template-columns:minmax(0,1fr)}.sd-score{gap:6px;padding:10px}.sd-tile{padding:6px 7px}.sd-tile .k{font-size:10.5px;letter-spacing:.02em}.sd-tile b{font-size:21px}.sd-tile .s{font-size:11px}}@media (max-width:960px){.layout>.stage,.layout>.side{display:contents}.sd-o0{order:0}.sd-o1{order:1}.sd-o2{order:2}.sd-o3{order:3}.sd-o4{order:4}.sd-o5{order:5}.sd-o6{order:6}.sd-o7{order:7}.sd-o8{order:8}.sd-o9{order:9}.sd-o10{order:10}.sd-o11{order:11}}' }));

  /* ----- predict first ----- */
  const quick = (alpha) => { const R = fitAll(makeDataset('moons'), new Map(makeDataset('moons').lab0), Object.assign({}, CLASS_DIALS.moons, { alpha })); return { ls: R.ls.acc, sup: R.sup.acc, n: R.ls.nIter }; };
  const q99 = quick(0.99), q20 = quick(0.2);
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'Two points are labelled: the far tip of each moon. Label spreading with <b>alpha 0.99</b> gets <b>' + pct(q99.ls) + '</b> of the other 298 points right. A straight-line classifier trained on the same two labels gets <b>' + pct(q99.sup) + '</b>. Now you lower alpha to <b>0.2</b>, so every point listens mostly to its own starting label and little to its neighbours. What happens to label spreading?',
    options: ['It stays near 99%', 'It falls to about 71%', 'It rises above 99%'], answer: 1, reveal: '',
    onReveal() {
      D().alpha = 0.2; syncControls(); update();
      box.querySelector('.reveal').innerHTML = '<b>It falls to ' + pct(q20.ls) + '.</b> With alpha 0.2 the run stops after ' + q20.n + ' rounds (alpha 0.99 needs ' + q99.n + '), so a label only travels a few steps along the graph. The two tips never reach the middle of their moons. The page now shows alpha 0.2: drag the alpha slider back up and watch the accuracy climb.';
    },
  });

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'Data and labels');
  const dataSeg = UI.seg(c1, { label: 'Data (both are TOYS made by us)', value: S.id, options: [{ value: 'moons', label: 'Two moons' }, { value: 'blobs', label: 'Overlapping blobs' }], onChange(v) { switchData(v); } });
  const modeSeg = UI.seg(c1, { label: 'A click on an unlabelled point labels it as', value: S.mode, options: [{ value: 'true', label: 'its true class' }, { value: 'wrong', label: 'the wrong class' }], onChange(v) { S.mode = v; }, help: 'Click a labelled star to remove its label. Keyboard: Tab to a plot, arrow keys move the ring, Enter labels or unlabels.' });
  const blobBtns = UI.buttons(c1, [{ id: 'typical', label: 'Typical draw', title: 'The blobs draw closest to the 100-draw averages', onClick() { newBlobs('typical'); } }, { id: 'slide', label: 'Slide 17 picture', title: 'The 600 points and 10 labels of the slide', onClick() { newBlobs('slide'); } }]);
  const lblBtns = UI.buttons(c1, [
    { id: 'reset', label: 'Back to the class labels', onClick() { resetLabels(); S.cur = -1; msg('Labels reset: ' + labelText() + '.'); update(); } },
    { id: 'wrong', label: 'Add one wrong label', onClick() { addWrong(); } },
    { id: 'rand', label: 'Two random labels', onClick() { randomLabels(); } },
    { id: 'clear', label: 'Clear all labels', onClick() { S.labels.clear(); S.cur = -1; msg('All labels removed: nothing to spread.'); update(); } },
  ]);
  const c2 = UI.panel(side, 'Label spreading dials');
  const kernSeg = UI.seg(c2, { label: 'Kernel (how the similarity graph is built)', value: D().kernel, options: [{ value: 'rbf', label: 'rbf' }, { value: 'knn', label: 'knn' }], onChange(v) { D().kernel = v; syncControls(); dialUpdate(); }, help: 'rbf: every pair of points is linked, the weight falls fast with distance. knn: each point is linked to its k nearest points, and the point itself counts as one of the k.' });
  const gamS = UI.slider(c2, { label: 'gamma (rbf: how fast the link weight falls)', min: 0, max: GAMMAS.length - 1, step: 1, value: GAMMAS.indexOf(D().gamma), fmt: (v) => String(GAMMAS[Math.round(v)]), onInput(v) { D().gamma = GAMMAS[Math.round(v)]; dialUpdate(); }, help: 'Big gamma: only very close points are linked. The class used 20.' });
  const kS = UI.slider(c2, { label: 'k (knn: the point itself counts, so k = 7 means 6 other neighbours)', min: 3, max: 30, step: 1, value: D().k, fmt: (v) => String(Math.round(v)), onInput(v) { D().k = Math.round(v); dialUpdate(); }, help: 'The class used k = 7 on the digits: each image linked to its 6 nearest other images.' });
  const alS = UI.slider(c2, { label: 'alpha (how far labels travel)', min: 0.05, max: 0.99, step: 0.01, value: D().alpha, fmt: (v) => (+v).toFixed(2), onInput(v) { D().alpha = Math.round(v * 100) / 100; dialUpdate(); }, help: 'Small alpha: a point trusts its own starting label. Close to 1: it trusts its neighbours, so labels travel far.' });
  const rSeg = UI.seg(c2, { label: 'Rounds allowed (max_iter)', value: String(D().rounds), options: ROUNDS.map((r) => ({ value: String(r), label: r === 30 ? '30 (scikit-learn default)' : String(r) })), onChange(v) { D().rounds = +v; dialUpdate(); }, help: 'Each round passes the scores one step along the graph. The run also stops early when the scores stop changing.' });
  UI.buttons(c2, [{ id: 'cls', label: 'Back to the class dials', onClick() { dialsOf[S.id] = Object.assign({}, CLASS_DIALS[S.id]); syncControls(); S.lastMsg = ''; update(); } }]);
  const c3 = UI.panel(side, 'Readouts');
  const RD = UI.read(c3, [{ id: 'lab', label: 'Labelled points' }, { id: 'unl', label: 'Accuracy is counted on' }, { id: 'ls', label: 'Label spreading' }, { id: 'sup', label: 'Supervised, same labels' }, { id: 'gain', label: 'Spreading minus supervised' }, { id: 'cls', label: 'Class number, same setting' }, { id: 'rounds', label: 'Rounds run' }, { id: 'unr', label: 'Points no label reaches' }]);
  UI.note(c3, 'The supervised model is scikit-learn\'s <code>LogisticRegression()</code> (C = 1) trained only on the labelled points. Both models see the same labels.');

  /* ----- stage ----- */
  const scoreCard = h('section', { class: 'card' }); stage.append(scoreCard);
  const tiles = [0, 1, 2].map(() => h('div', { class: 'sd-tile' }, h('span', { class: 'k' }), h('b'), h('span', { class: 's' })));
  const scoreGrid = h('div', { class: 'sd-score' }, tiles); scoreCard.append(scoreGrid);
  const scoreCap = h('p', { class: 'note sd-cap', 'aria-live': 'polite' }); scoreCard.append(scoreCap);
  const tileSet = (i, k, v, s, cls) => { const t = tiles[i]; t.querySelector('.k').textContent = k; t.querySelector('b').textContent = v; t.querySelector('.s').textContent = s; t.className = 'sd-tile' + (cls ? ' ' + cls : ''); };

  const two = h('div', { class: 'sd-two' }); stage.append(two);
  const mkPlot = (title, label) => UI.plotCard(two, title, { equal: true, aspectFn: (w) => (S.id === 'moons' ? (w < 380 ? 1.55 : 1.7) : 1.15), interactive: true, label, margin: { l: 36, r: 10, t: 10, b: 30 } });
  const pcLS = mkPlot('Label spreading: predicted classes', 'Label spreading predictions'), pcSup = mkPlot('Supervised model: predicted classes', 'Supervised model predictions');
  const keyBox = h('div'); stage.append(keyBox);
  const msgEl = h('p', { class: 'note callout sd-msg', 'aria-live': 'polite' }); stage.append(msgEl);

  const curveCard = UI.plotCard(stage, 'Accuracy as alpha changes (the other dials stay as you set them)', { aspectFn: (w) => (w < 520 ? 1.35 : 2.6), margin: { l: 52, r: 14, t: 12, b: 42 }, label: 'Label spreading accuracy against alpha' }, 'The line is computed live for 12 values of alpha. The supervised dashed line does not depend on alpha. Diamonds are the class numbers for the moons with the two tips, rbf, gamma 20.');
  const curveLegend = h('div'); curveCard.cap.before(curveLegend);

  const batchCard = UI.panel(stage, 'Is one picture typical? Run 100 fresh draws'); batchCard.classList.add('sd-batch');
  UI.note(batchCard, 'Moons: 100 times pick one random point from each moon as the two labels. Blobs: 100 times make new blobs and label 5 points per class. Same dials as now. JavaScript random numbers, so the class numbers (numpy) differ a little.');
  const batchBtn = UI.buttons(batchCard, [{ id: 'go', label: 'Run 100 draws', primary: true, onClick() { runBatch(); } }]).go;
  const prog = UI.progress(batchCard); const batchTable = SSL.table(batchCard, { caption: 'Accuracy over 100 fresh draws' }); const batchNote = UI.note(batchCard, '');

  const classCard = UI.panel(stage, 'The class numbers'); classCard.classList.add('sd-cls'); const classTable = SSL.table(classCard, { caption: 'Class numbers for label spreading on the toys' }); const classNote = UI.note(classCard, '');
  const finalNote = UI.note(stage, SSL.NOTE_TOY + ' Settings such as gamma 20, alpha 0.99 and k 7 were chosen after looking at sweeps, so the headline accuracies are optimistic: they show what is possible when the clusters are really separate, not what you get on any data.', 'callout');

  [[box, 0], [scoreCard, 1], [c2, 2], [two, 3], [keyBox, 4], [msgEl, 5], [c1, 6], [curveCard.card, 7], [batchCard, 8], [c3, 9], [classCard, 10], [finalNote, 11]].forEach((q) => q[0].classList.add('sd-o' + q[1])); // on a phone the page reads in this order (see the CSS)

  /* ----- helpers ----- */
  const labelText = () => { const c = [0, 0]; S.labels.forEach((v) => c[v]++); return S.labels.size + ' labelled (' + c[0] + ' of class 0, ' + c[1] + ' of class 1)'; };
  function msg(t) { S.lastMsg = t; msgEl.innerHTML = t; }
  const classLabelBtn = () => { lblBtns.reset.textContent = S.id === 'moons' ? 'Back to the two tips' : 'Back to this draw\'s 10 labels'; lblBtns.rand.textContent = S.id === 'moons' ? 'Two random labels' : 'New random draw'; blobBtns.typical.parentNode.style.display = S.id === 'blobs' ? '' : 'none'; };
  function syncControls() {
    const d = D(); kernSeg.set(d.kernel); gamS.set(GAMMAS.indexOf(d.gamma)); kS.set(d.k); alS.set(d.alpha); rSeg.set(String(d.rounds)); gamS.el.style.display = d.kernel === 'rbf' ? '' : 'none'; kS.el.style.display = d.kernel === 'knn' ? '' : 'none'; dataSeg.set(S.id); modeSeg.set(S.mode); classLabelBtn();
  }
  function switchData(id) {
    if (id === S.id) return; S.id = id; S.cur = -1; S.ds = id === 'moons' ? makeDataset('moons') : makeDataset('blobs', S.blobKind === 'slide' ? 'slide' : S.blobKind, S.blobSeed);
    resetLabels(); S.batch = null; renderBatch(); syncControls(); S.curve = null; pcLS.plot.resize(); pcSup.plot.resize();
    msg(id === 'moons' ? 'Two moons: two labelled tips. The dials are the class dials (rbf, gamma 20, alpha 0.99).' : 'Overlapping blobs: 10 labelled points (5 per class). The dials are the class dials for this toy (knn, k = 7, alpha 0.2). The classes overlap, so there is no gap for the labels to follow.');
    update();
  }
  function newBlobs(kind) {
    S.blobKind = kind; if (kind === 'typical') S.blobSeed = TYPICAL_SEED; else if (kind === 'random') { S.randomCount++; S.blobSeed = 1000 + S.randomCount; }
    S.ds = makeDataset('blobs', kind, S.blobSeed); resetLabels(); S.cur = -1; S.curve = null;
    msg(kind === 'typical' ? 'Typical draw: new blobs made with seed ' + TYPICAL_SEED + ', chosen because its accuracies sit close to the 100-draw averages.' : kind === 'slide' ? 'The picture of slide 17: 600 points and the 10 labels of the slide. One picture is one draw: it is not the average.' : 'A fresh random draw of blobs and 10 labels (fresh run: JavaScript random numbers).');
    update();
  }
  function addWrong() {
    const r = S.ds.wrongRow; if (r < 0) return; S.labels.set(r, 1 - S.ds.y[r]); S.cur = r;
    msg(S.id === 'moons' ? 'Added a wrong label: the point at the top of the upper moon (point ' + r + ') is labelled as the other moon.' : 'Added a wrong label: point ' + r + ', a class 0 point near the middle of its cloud, is labelled class 1.'); update();
  }
  function randomLabels() {
    if (S.id === 'blobs') { newBlobs('random'); return; }
    S.randomCount++; const rng = ML.safeRng(1000 + S.randomCount), c = [[], []]; for (let i = 0; i < S.ds.n; i++) c[S.ds.y[i]].push(i);
    S.labels = new Map([[c[0][Math.floor(rng() * c[0].length)], 0], [c[1][Math.floor(rng() * c[1].length)], 1]]); S.cur = -1; msg('Two random labels, one in each moon (fresh run: JavaScript random numbers).'); update();
  }
  function toggle(i) {
    if (S.labels.has(i)) { S.labels.delete(i); msg('Removed the label of point ' + i + '.'); }
    else { const t = S.ds.y[i], v = S.mode === 'wrong' ? 1 - t : t; S.labels.set(i, v); msg('Point ' + i + ' (true class ' + t + ') is now labelled ' + v + (v !== t ? ': a wrong label.' : '.')); }
    update();
  }

  /* ----- update ----- */
  let curveTimer = 0;
  function dialUpdate() { S.lastMsg = ''; update(); }
  function update() {
    S.R = fitAll(S.ds, S.labels, D()); render(); S.curve = null; clearTimeout(curveTimer); curveTimer = setTimeout(() => { S.curve = alphaCurve(S.ds, S.labels, D()); curveCard.plot.redraw(); }, 140); curveCard.plot.redraw();
  }
  const kernelText = (d) => (d.kernel === 'rbf' ? 'rbf, gamma ' + d.gamma : 'knn, k ' + d.k) + ', alpha ' + (+d.alpha).toFixed(2);
  function render() {
    const R = S.R, ds = S.ds, d = D(), moons = S.id === 'moons', unit = moons ? R.nUnl + ' unlabelled points' : '2,000 new points';
    const lt = R.counts[0] + ' + ' + R.counts[1] + (R.wrong ? ', ' + R.wrong + ' wrong' : '');
    RD.set('lab', R.nLab + ' (' + lt + ')'); RD.set('unl', unit, '');
    scoreCap.innerHTML = 'Accuracy = the share of ' + (moons ? 'the ' + R.nUnl + ' points that are <b>not labelled</b>' : '<b>2,000 new points</b> from the same recipe') + ' that the model gets right' + (moons ? ' (scikit-learn\'s <code>score</code>, which uses <code>predict</code>)' : '') + '. The class numbers use the same rule. ' + SSL.NOTE_TOY;
    let note = '';
    if (R.error === 'none') {
      tileSet(0, 'Label spreading', 'n/a', 'no labelled point', ''); tileSet(1, 'Supervised', 'n/a', 'no labelled point', ''); tileSet(2, 'Spreading minus supervised', 'n/a', '', '');
      RD.set('ls', 'n/a'); RD.set('sup', 'n/a'); RD.set('gain', 'n/a'); RD.set('cls', 'n/a'); RD.set('rounds', 'n/a'); RD.set('unr', 'n/a');
      msgEl.innerHTML = 'No point is labelled, so there is nothing to spread. Click a point, or press "Back to the ' + (moons ? 'two tips' : 'class labels') + '".';
    } else {
      const m = classMatch(R), ls = R.ls, sp = R.sup, gain = sp ? ls.acc - sp.acc : NaN;
      tileSet(0, 'Label spreading', pct(ls.acc), (moons ? 'of ' + R.nUnl + ' unlabelled points' : 'of 2,000 new points') + (m ? ' (class ' + pct(m.ls) + ')' : ''), '');
      tileSet(1, 'Supervised, same labels', sp ? pct(sp.acc) : 'n/a', sp ? 'logistic regression' + (m && m.sup != null ? ' (class ' + pct(m.sup) + ')' : '') : 'needs labels of both classes', '');
      tileSet(2, 'Spreading minus supervised', sp ? (gain >= 0 ? '+' : '') + f(100 * gain, 1) + ' pts' : 'n/a', sp ? (gain >= 0 ? 'spreading is ahead' : 'spreading is behind') : '', sp ? (gain >= 0 ? 'good' : 'bad') : '');
      RD.set('ls', pct(ls.acc), ''); RD.set('sup', sp ? pct(sp.acc) : 'n/a'); RD.set('gain', sp ? (gain >= 0 ? '+' : '') + f(100 * gain, 1) + ' points' : 'n/a', sp ? (gain >= 0 ? 'good' : 'bad') : '');
      RD.set('cls', m ? pct(m.ls) + ' (' + m.what + ')' : moons ? 'none for these labels or dials' : 'means of 100 draws: see the table');
      RD.set('rounds', ls.nIter + ' of ' + d.rounds + (ls.converged ? ' (scores settled)' : ' (round limit)'));
      RD.set('unr', ls.unreached.length + (ls.unreached.length ? ' of ' + R.nUnl : ''), ls.unreached.length ? 'bad' : '');
      const parts = [];
      if (!ls.converged) parts.push('<b>The run stopped at the round limit (' + d.rounds + ') before the scores settled.</b> scikit-learn\'s default is 30 rounds.' + (moons && classMatch(Object.assign({}, R, { d: Object.assign({}, R.d, { rounds: 5000 }) })) ? ' With the class dials and this limit it gives ' + pct(ls.acc) + ' on the unlabelled points (and ' + pct(ls.transAllAcc) + ' over all 300 points, the labelled ones counted as right).' : ' Raise the rounds to see the settled answer.'));
      if (ls.unreached.length) parts.push('<b>' + ls.unreached.length + ' of ' + R.nUnl + ' unlabelled points have no score yet</b> (grey dots): no label reached them before the run stopped after ' + ls.nIter + ' round' + (ls.nIter === 1 ? '' : 's') + '. scikit-learn calls such a point class ' + ls.classes[0] + '. Labels travel further with a bigger alpha, and the links must reach further: a bigger k (knn) or a smaller gamma (rbf).');
      if (R.counts[0] === 0 || R.counts[1] === 0) parts.push('Only class ' + (R.counts[0] ? 0 : 1) + ' is labelled, so everything spreads to that class and a supervised model cannot be fitted.');
      if (R.wrong) parts.push(R.wrong + ' wrong label' + (R.wrong > 1 ? 's' : '') + ' (red cross on the star): both models trust the labels they are given.');
      if (S.showGraph) { const e = edgeInfo(); parts.push(e.text); }
      note = parts.join(' '); if (note) msgEl.innerHTML = note + (S.lastMsg ? '<br>' + S.lastMsg : ''); else msgEl.innerHTML = S.lastMsg || 'Click a point to label it, or move the dials.';
    }
    pcLS.card.querySelector('h3').textContent = 'Label spreading: ' + (R.ls ? pct(R.ls.acc) + ' right' : 'no labels');
    pcSup.card.querySelector('h3').textContent = 'Supervised model: ' + (R.sup ? pct(R.sup.acc) + ' right' : R.ls ? 'needs both classes' : 'no labels');
    const lab = (what, acc) => what + ' on the ' + ds.title + '. ' + R.nLab + ' labelled points. ' + (acc == null ? 'No result.' : 'Accuracy ' + pct(acc) + '.');
    pcLS.plot.setLabel(lab('Label spreading predictions', R.ls ? R.ls.acc : null)); pcSup.plot.setLabel(lab('Supervised model predictions', R.sup ? R.sup.acc : null));
    pcLS.plot.redraw(); pcSup.plot.redraw(); renderClassTable(); renderBatch();
  }

  /* ----- graph edges ----- */
  let edgeSig = '', edgeCnt = 0;
  function edgeInfo() {
    const g = graphFor(S.ds, D()), sig = S.ds.id + S.ds.seed + S.ds.kind + D().kernel + D().gamma + D().k; const n = g.n;
    if (sig !== edgeSig) {
      edgeSig = sig; let c = 0;
      if (g.kind === 'knn') { const seen = new Set(); for (let i = 0; i < n; i++) for (let t = 0; t < g.k; t++) { const j = g.nbr[i * g.k + t]; if (j === i) continue; const a = Math.min(i, j), b = Math.max(i, j); seen.add(a * n + b); } c = seen.size; }
      else for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (g.K[i * n + j] > 0.3678) c++;
      edgeCnt = c;
    }
    const ok = edgeCnt <= 3000, desc = g.kind === 'knn' ? 'between each point and its ' + (g.k - 1) + ' nearest others (k = ' + g.k + ' counts the point itself)' : 'links with weight above 0.37 (points closer than 1 / sqrt(gamma) = ' + (1 / Math.sqrt(g.gamma)).toFixed(2) + ')';
    return { ok, count: edgeCnt, g, text: ok ? 'Lines: ' + SSL.n(edgeCnt) + ' ' + desc + '. A label travels along them, a little at each round.' : SSL.n(edgeCnt) + ' ' + desc + ': too many to draw. The model still uses every one of them.' };
  }

  /* ----- drawing ----- */
  const mkKey = () => {
    keyBox.textContent = ''; const c = UI.colors(), lg = SSL.classLegend(null, 2, ['class 0', 'class 1']); keyBox.append(lg);
    const st = SSL.statusLegend(null, { pseudo: false }); const sw = (inner) => { const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); s.setAttribute('viewBox', '0 0 14 14'); s.setAttribute('aria-hidden', 'true'); s.innerHTML = inner; return s; };
    const chk = h('label', { class: 'check', style: { margin: '6px 6px 0', fontSize: '13px', fontWeight: '600' } }, h('input', { type: 'checkbox', checked: S.showGraph, onchange(ev) { S.showGraph = ev.target.checked; update(); } }), h('span', { text: 'Draw the similarity graph (lines between linked points) on the left plot' }));
    st.append(h('span', null, sw('<path d="M2 2L12 12M12 2L2 12" stroke="' + c.bad + '" stroke-width="2.4" fill="none"/>'), 'red cross: wrong prediction or wrong label'));
    keyBox.append(st, chk);
  };
  window.addEventListener('themechange', mkKey);
  function cross(c, x, y, q, w, color) { c.beginPath(); c.moveTo(x - q, y - q); c.lineTo(x + q, y + q); c.moveTo(x + q, y - q); c.lineTo(x - q, y + q); c.lineWidth = w; c.strokeStyle = color; c.stroke(); }
  function drawPanel(p, which) {
    const R = S.R, ds = S.ds, c = p.ctx, col = p.col; p.xlim = ds.xlim.slice(); p.ylim = ds.ylim.slice(); p._layout();
    p.axes({ grid: true });
    if (!R) return; const preds = which === 'ls' ? (R.ls && R.ls.pred) : (R.sup && R.sup.pred), r = ds.id === 'moons' ? 4.3 : 3.4;
    if (which === 'sup' && R.sup) { const m = R.sup.model, ci = m.classes.indexOf(1); SSL.boundary(p, (x, y) => m.proba([x, y])[ci], { nx: 64, ny: 48, strength: 0.28 }); }
    if (which === 'ls' && S.showGraph && R.ls) { const e = edgeInfo(); if (e.ok) SSL.edges(p, ds.X, e.g, { threshold: 0.3678, alpha: 0.28, max: 3200 }); }
    const unreached = which === 'ls' && R.ls ? new Set(R.ls.unreached) : null;
    p.clip(() => {
      for (let i = 0; i < ds.n; i++) {
        if (R.yl[i] >= 0) continue; const x = p.X(ds.X[i][0]), y = p.Y(ds.X[i][1]);
        if (!preds) { SSL.mark(c, col, 'unlabelled', -1, x, y, { r }); continue; }
        if (unreached && unreached.has(i)) { SSL.mark(c, col, 'unlabelled', -1, x, y, { r: r * 1.15 }); continue; }
        const k = preds[i], st = UI.cls(k); UI.markerPath(c, st.shape, x, y, r * 0.95);
        if (st.shape === 'cross') { c.strokeStyle = st.color; c.lineWidth = 2; c.stroke(); } else { c.fillStyle = st.color; c.globalAlpha = 0.9; c.fill(); c.globalAlpha = 1; c.lineWidth = 0.8; c.strokeStyle = col.surface; c.stroke(); }
        if (k !== ds.y[i]) cross(c, x, y, r * 0.95, 1.8, UI.colors().bad);
      }
      for (const i of R.rows) { const x = p.X(ds.X[i][0]), y = p.Y(ds.X[i][1]); SSL.mark(c, col, 'labelled', R.yl[i], x, y, { r: r * 1.3 }); if (R.yl[i] !== ds.y[i]) cross(c, x, y, r * 1.5, 2.6, UI.colors().bad); }
      if (S.cur >= 0) { const q = ds.X[S.cur]; c.beginPath(); c.arc(p.X(q[0]), p.Y(q[1]), r + 7, 0, 2 * Math.PI); c.lineWidth = 2.6; c.strokeStyle = col.accent; c.stroke(); }
    });
  }
  pcLS.plot.draw = (p) => drawPanel(p, 'ls'); pcSup.plot.draw = (p) => drawPanel(p, 'sup');

  /* curve */
  const mkCurveLegend = () => { curveLegend.textContent = ''; const c = UI.colors(); UI.legend(curveLegend, [{ label: 'label spreading (live, your dials)', color: c.c[0], shape: 'circle' }, { label: 'supervised, same labels (dashed)', color: c.c[1], shape: 'dash' }, { label: 'class numbers (moons, two tips, rbf, gamma 20)', color: c.ink, shape: 'diamond' }]); };
  window.addEventListener('themechange', mkCurveLegend);
  curveCard.plot.draw = (p) => {
    const R = S.R, col = p.col, d = D(); if (!R || !R.ls || !S.curve) { p.xlim = [0, 1]; p.ylim = [0.4, 1]; p._layout(); p.axes({ xlabel: 'alpha', yfmt: (v) => Math.round(v * 100) + '%' }); p.text(p.m.l + p.pw / 2, p.m.t + p.ph / 2, R && R.error ? 'No labelled point.' : 'Computing the curve...', { px: true, align: 'center', color: col.muted }); return; }
    const sup = R.sup ? R.sup.acc : null, vals = S.curve.filter(isFinite).concat(sup != null ? [sup] : []), lo = Math.max(0, Math.floor((Math.min.apply(null, vals) - 0.02) * 10) / 10);
    const series = [{ label: 'label spreading', x: CURVE_ALPHAS, mean: S.curve, k: 0 }]; if (sup != null) series.push({ label: 'supervised', x: [0.05, 0.99], mean: [sup, sup], k: 1, dash: [7, 5], markers: false, w: 2 });
    SSL.curves(p, series, { xlabel: 'alpha', ylabel: 'accuracy', xlim: [0, 1.02], ylim: [lo, 1.0], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1], vline: { x: d.alpha } });
    p.text(d.alpha, p.vy[1], 'alpha ' + (+d.alpha).toFixed(2), { align: d.alpha > 0.6 ? 'right' : 'left', dx: d.alpha > 0.6 ? -6 : 6, dy: 10, color: col.ink2, size: 12, halo: true });
    if (S.id === 'moons' && d.kernel === 'rbf' && d.gamma === 20 && R.rows.length === 2 && !R.wrong && R.rows.includes(ML.moons12().tip0) && R.rows.includes(ML.moons12().tip1) && d.rounds >= 5000) {
      const T = P12.moons.tips.label_spreading_by_alpha; Object.keys(T).forEach((a) => p.dot(+a, T[a], { shape: 'diamond', fill: col.surface, stroke: col.ink, lw: 2, r: 5.5 }));
    }
  };

  /* class table */
  function renderClassTable() {
    const M = P12.moons, O = P12.overlap, OS = P12.overlap_label_spreading_settings, T = M.tips.label_spreading_by_alpha, R = S.R, d = D(), m = R && R.ls ? classMatch(R) : null, hi = [];
    const ms = (o) => '<span style="white-space:nowrap">' + pct(o.mean) + ' <small style="display:inline">sd ' + (100 * o.sd).toFixed(1) + '</small></span>';
    const rows = [], set = (html, what) => ({ html: html + '<small>' + what + '</small>' });
    ['0.99', '0.95', '0.8', '0.5', '0.2'].forEach((a) => { if (m && m.what === 'the two tips' && String(d.alpha) === a) hi.push(rows.length); rows.push([set('Moons, the two tips, rbf gamma 20, <b>alpha ' + a + '</b>', 'one run, scikit-learn'), pct(T[a]), pct(M.tips.supervised)]); });
    if (m && m.what !== 'the two tips') hi.push(rows.length);
    rows.push([set('Moons, the two tips <b>and one wrong label</b>, alpha 0.99', 'one run; ' + pct(M.one_wrong_label.share_of_moon0_turned_wrong, 0) + ' of the upper moon turned wrong'), pct(M.one_wrong_label.label_spreading_accuracy_on_unlabelled), 'n/a']);
    const R2 = M.random_two_labels_200_draws;
    rows.push([set('Moons, <b>random two labels</b> (one per moon), alpha 0.99', 'mean of 200 draws; spreading ahead in ' + R2.ls99_beats_sup_in_draws + ' of 200'), { html: ms(R2['label_spreading_alpha_0.99']) }, { html: ms(R2.supervised) }]);
    rows.push([set('Moons, random two labels, <b>alpha 0.2</b>', 'mean of 200 draws'), { html: ms(R2['label_spreading_alpha_0.2']) }, { html: ms(R2.supervised) }]);
    rows.push([set('<b>Overlapping blobs</b>, 10 labels, knn 7, alpha 0.2', 'mean of 100 draws; spreading ahead in ' + O.ls_beats_sup_in_draws + ' of 100; best possible ' + pct(O.best_possible_accuracy)), { html: ms(O.label_spreading) }, { html: ms(O.supervised) }]);
    ['knn 15, alpha 0.2', 'knn 7, alpha 0.8', 'rbf gamma 1, alpha 0.2', 'rbf gamma 1, alpha 0.8'].forEach((q) => rows.push([set('Blobs, 10 labels, ' + q, 'mean of 100 draws'), { html: ms(OS[q]) }, { html: ms(O.supervised) }]));
    classTable.set(['Setting', 'Label spreading', 'Supervised'], rows, { highlight: hi });
    classNote.innerHTML = 'Moons: accuracy on the points that are not labelled, scikit-learn\'s <code>LabelSpreading(..., max_iter=5000)</code> with <code>score</code>. Blobs: accuracy on 2,000 new points. <b>No setting we tried beat the supervised model on the blobs.</b> The classes overlap, so no cut through a gap exists; the best possible accuracy is ' + pct(O.best_possible_accuracy) + '. A row in bold is the one your page matches.';
  }

  /* batch */
  let job = null;
  function runBatch() {
    if (job) return; const d = Object.assign({}, D()), id = S.id, out = { ls: [], sup: [] }; batchBtn.disabled = true; prog.set(0);
    const gen = draws(id, d, 100, id === 'moons' ? 40000 : 200000, out);
    job = EVU.job(gen, { progress: prog, frame(more) { if (!more) { job = null; batchBtn.disabled = false; S.batch = { id, d, ls: stats(out.ls), sup: stats(out.sup), ahead: out.ls.filter((v, i) => v > out.sup[i]).length, n: out.ls.length }; renderBatch(); } } });
  }
  function renderBatch() {
    const B = S.batch; if (!B || B.id !== S.id) { batchTable.set(['', 'Label spreading', 'Supervised'], []); batchNote.innerHTML = 'Press the button. 100 draws take about ' + (S.id === 'moons' ? '2' : '1 to 3') + ' seconds.'; return; }
    const q = (s) => pct(s.mean) + ' (sd ' + (100 * s.sd).toFixed(1) + ')', r = (s) => pct(s.p5) + ' to ' + pct(s.p95);
    const O = P12.overlap, M = P12.moons.random_two_labels_200_draws; let ref = null;
    if (B.id === 'blobs' && B.d.kernel === 'knn' && B.d.k === 7 && B.d.alpha === 0.2) ref = { ls: O.label_spreading, sup: O.supervised, ahead: O.ls_beats_sup_in_draws, of: 100 };
    if (B.id === 'moons' && B.d.kernel === 'rbf' && B.d.gamma === 20 && B.d.alpha === 0.99 && B.d.rounds >= 5000) ref = { ls: M['label_spreading_alpha_0.99'], sup: M.supervised, ahead: M.ls99_beats_sup_in_draws, of: 200 };
    if (B.id === 'moons' && B.d.kernel === 'rbf' && B.d.gamma === 20 && B.d.alpha === 0.2 && B.d.rounds >= 5000) ref = { ls: M['label_spreading_alpha_0.2'], sup: M.supervised, ahead: null, of: 200 };
    const rows = [[{ text: 'Your 100 draws: mean (sd)', strong: true }, q(B.ls), q(B.sup)], ['Your 100 draws: 5th to 95th percentile', r(B.ls), r(B.sup)], ['Your 100 draws: lowest to highest', pct(B.ls.min) + ' to ' + pct(B.ls.max), pct(B.sup.min) + ' to ' + pct(B.sup.max)]];
    if (ref) rows.push(['Class numbers: mean (sd)', q(ref.ls), q(ref.sup)]);
    batchTable.set(['', 'Label spreading', 'Supervised'], rows);
    batchNote.innerHTML = 'Dials of this run: ' + kernelText(B.d) + ', ' + B.d.rounds + ' rounds allowed. Label spreading was ahead of the supervised model in <b>' + B.ahead + ' of ' + B.n + '</b> draws' + (ref && ref.ahead != null ? ' (class: ' + ref.ahead + ' of its ' + ref.of + ' draws)' : '') + '. ' + (ref ? '' : 'There is no class number for these dials. ') + SSL.NOTE_FRESH;
  }

  /* ----- pointer and keyboard ----- */
  function pick(p, e) { const rows = []; for (let i = 0; i < S.ds.n; i++) rows.push(i); return SSL.nearest(p, S.ds.X, rows, e.px, e.py, 16); }
  function tipText(i) {
    const R = S.R, ds = S.ds; if (!R || i < 0) return ''; const given = R.yl[i], truth = ds.y[i]; let t = '<b>point ' + i + '</b>, true class ' + truth;
    if (given >= 0) t += '<br>labelled ' + given + (given !== truth ? ' (a wrong label)' : '') + '<br>click to remove the label';
    else { if (R.ls) t += '<br>spreading says ' + R.ls.pred[i] + (R.ls.pred[i] === truth ? ' (right)' : ' (wrong)') + (R.ls.unreached.indexOf(i) >= 0 ? ', no label reaches it' : ''); if (R.sup) t += '<br>supervised says ' + R.sup.pred[i] + (R.sup.pred[i] === truth ? ' (right)' : ' (wrong)'); t += '<br>click to label it ' + (S.mode === 'wrong' ? (1 - truth) + ' (wrong)' : truth); }
    return t;
  }
  [pcLS, pcSup].forEach((pc) => {
    pc.plot.on('down', (e) => { const i = pick(pc.plot, e); if (i >= 0) { S.cur = i; toggle(i); } return false; });
    pc.plot.on('hover', (e) => { const i = pick(pc.plot, e); pc.plot.canvas.style.cursor = i >= 0 ? 'pointer' : ''; if (i >= 0) UI.tip.show(tipText(i), e.cx, e.cy); else UI.tip.hide(); });
    pc.plot.canvas.addEventListener('keydown', (ev) => {
      const key = ev.key, ds = S.ds; if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].indexOf(key) >= 0) {
        ev.preventDefault(); if (S.cur < 0) { S.cur = ds.lab0[0][0]; } else {
          const q = ds.X[S.cur], dx = key === 'ArrowRight' ? 1 : key === 'ArrowLeft' ? -1 : 0, dy = key === 'ArrowUp' ? 1 : key === 'ArrowDown' ? -1 : 0; let best = -1, bs = Infinity;
          for (let j = 0; j < ds.n; j++) { if (j === S.cur) continue; const vx = ds.X[j][0] - q[0], vy = ds.X[j][1] - q[1], along = vx * dx + vy * dy; if (along <= 1e-9) continue; const across = Math.abs(vx * dy - vy * dx), sc = along * along + 4 * across * across; if (sc < bs) { bs = sc; best = j; } }
          if (best >= 0) S.cur = best;
        }
        msg('Ring on point ' + S.cur + ' (true class ' + ds.y[S.cur] + (S.R && S.R.yl[S.cur] >= 0 ? ', labelled ' + S.R.yl[S.cur] : ', not labelled') + '). Press Enter to ' + (S.R && S.R.yl[S.cur] >= 0 ? 'remove its label.' : 'label it.')); pcLS.plot.redraw(); pcSup.plot.redraw();
      } else if ((key === 'Enter' || key === ' ') && S.cur >= 0) { ev.preventDefault(); toggle(S.cur); } else if (key === 'Escape') { S.cur = -1; pcLS.plot.redraw(); pcSup.plot.redraw(); }
    });
    pc.plot.canvas.addEventListener('pointerleave', () => UI.tip.hide());
  });

  mkKey(); mkCurveLegend(); syncControls(); msg('Click any point to label it (you play the oracle), or move the dials. The page opens on the class setting.'); update();
})();
