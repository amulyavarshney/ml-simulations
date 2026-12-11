/* Active learning race (Session 12). Left: a LIVE TOY (made by us): 2 or 3 long lanes of points, logistic regression (C = 10, the model of the digits), an oracle that answers with the true class, four strategies
 * (random, least confidence, margin, entropy) and a learning curve against RANDOM LABELLING on the same points from the same start labels. Right: the DIGITS curves of the class (pinned: mean of 20 runs,
 * scikit-learn 1.9.1) with a target accuracy that reads off how many labels each strategy needed.
 * FAIRNESS OF THE TOY: the random line is the average of 20 random orders on the same 150 points from the same start labels (one random point per class); every accuracy is measured on 600 (or 900) fresh points
 * of the same recipe that the model never sees; ties go to the lower row number (as in ML.activeLearner). */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const STRATS = ['random', 'least confidence', 'margin', 'entropy'];
  const NAMES = { random: 'Random', 'least confidence': 'Least confidence', margin: 'Margin', entropy: 'Entropy' };
  const BUDGET = 30, NRAND = 20, C = 10, TEST_PER = 300;
  /** the two recipes of the toy: lanes (x spread sdx, y spread sdy, lane centres cy) */
  const RECIPE = { 2: { per: 75, sdx: 3, sdy: 0.5, cy: [-1, 1] }, 3: { per: 50, sdx: 3, sdy: 0.45, cy: [-1.6, 0, 1.6] } };
  const TOY_SEED = 1;

  /** a toy: pool (150 points, shuffled), a test set (TEST_PER points per class), the start rows (one random pool row per class) and the best possible accuracy (nearest lane centre: the recipe's own best rule) */
  function makeToy(seed, K) {
    const R = RECIPE[K], rng = ML.safeRng(seed), rt = ML.safeRng(seed + 7919), rs = ML.safeRng(seed + 31);
    const gen = (r, per) => { const X = [], y = []; for (let k = 0; k < K; k++) for (let i = 0; i < per; i++) { X.push([R.sdx * r.normal(), R.cy[k] + R.sdy * r.normal()]); y.push(k); } return { X, y }; };
    const raw = gen(rng, R.per), ord = rng.shuffle(raw.X.map((_, i) => i)), pool = { X: ord.map((i) => raw.X[i]), y: ord.map((i) => raw.y[i]) }, test = gen(rt, TEST_PER);
    const start = []; for (let k = 0; k < K; k++) { const rows = []; pool.y.forEach((c, i) => { if (c === k) rows.push(i); }); start.push(rows[Math.floor(rs() * rows.length)]); }
    let ok = 0; test.X.forEach((q, i) => { let b = 0, bd = Infinity; for (let k = 0; k < K; k++) { const d = Math.abs(q[1] - R.cy[k]); if (d < bd) { bd = d; b = k; } } if (b === test.y[i]) ok++; });
    return { seed, K, pool, test, start, best: ok / test.y.length, recipe: R };
  }
  /** a random order of all pool rows (the "random labelling" strategy asks the first unlabelled row of it) */
  const randOrder = (toy, r) => ML.safeRng(toy.seed * 977 + r + 11).shuffle(toy.pool.X.map((_, i) => i));
  /** a learner on a toy (the library loop: ML.activeLearner, one label per step unless you pass n) */
  function learner(toy, strategy, order) {
    return ML.activeLearner(toy.pool.X, toy.pool.y, { strategy, batch: 1, C, start: toy.start, evalX: toy.test.X, evalY: toy.test.y, randomOrder: strategy === 'random' ? (order || randOrder(toy, 100)) : undefined });
  }
  /** test accuracy after 0, 1, ..., asks questions (one question at a time) */
  function curveOf(toy, strategy, asks, order) { const al = learner(toy, strategy, order); for (let i = 0; i < asks; i++) al.step(1); return al.history.map((h) => h.accuracy); }
  /** random labelling on this toy: mean and sd over nr random orders, test accuracy after 0 .. asks questions */
  function baseline(toy, asks, nr) {
    const sum = new Array(asks + 1).fill(0), sq = new Array(asks + 1).fill(0), n = nr || NRAND;
    for (let r = 0; r < n; r++) { const c = curveOf(toy, 'random', asks, randOrder(toy, r)); for (let i = 0; i <= asks; i++) { sum[i] += c[i]; sq[i] += c[i] * c[i]; } }
    const mean = sum.map((s) => s / n), sd = sq.map((s, i) => Math.sqrt(Math.max(0, s / n - mean[i] * mean[i])));
    return { mean, sd, n };
  }
  /** the row that a strategy would ask next (null when the pool is empty): the top score, ties to the lower row; random: the first unlabelled row of its order */
  function nextPick(al) {
    const pl = al.pool(); if (!pl.length) return null;
    if (al.strategy === 'random') { const lab = new Set(al.labelled); for (const i of al.randomOrder) if (!lab.has(i)) return i; return null; }
    const sc = al.queryScores(); let b = 0; for (let i = 1; i < pl.length; i++) if (sc[i] > sc[b]) b = i; return pl[b];
  }
  /** one toy of the race: the strategy against ONE random order, test accuracy after 0 .. asks questions */
  function raceToy(seed, K, strategy, asks) { const toy = makeToy(seed, K); return { s: curveOf(toy, strategy, asks), r: curveOf(toy, 'random', asks, randOrder(toy, 0)), K }; }
  /** the summary of a list of race toys at the label counts in `at` (labels used = K + asks) */
  function summarise(list, K, at) {
    return at.map((L) => {
      const i = L - K; let a = 0, b = 0, ahead = 0, equal = 0, behind = 0, g2 = 0;
      for (const t of list) { const d = t.s[i] - t.r[i]; a += t.s[i]; b += t.r[i]; g2 += d * d; if (d > 1e-9) ahead++; else if (d < -1e-9) behind++; else equal++; }
      const n = list.length, gap = (a - b) / n, v = Math.max(0, g2 / n - gap * gap);
      return { labels: L, n, strategy: a / n, random: b / n, gap, se: Math.sqrt(v / n), ahead, equal, behind };
    });
  }
  /* digits (pinned class numbers) */
  const DIGITS = () => ML.pinned12().findings.active_learning;
  /** the first label count (on the grid 10, 20, ... 160) at which the mean curve of a strategy reaches the target (0..1), or null */
  function labelsFor(strategy, target) { const c = DIGITS().curves[strategy]; for (let i = 0; i < c.labels.length; i++) if (c.mean[i] >= target - 1e-9) return c.labels[i]; return null; }
  function accAt(strategy, labels) { const c = DIGITS().curves[strategy], i = c.labels.indexOf(labels); return { mean: c.mean[i], sd: c.sd[i] }; }
  const API = { STRATS, NAMES, BUDGET, NRAND, C, RECIPE, TOY_SEED, makeToy, randOrder, learner, curveOf, baseline, nextPick, raceToy, summarise, labelsFor, accAt };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const shell = UI.shell('semi-supervised/active-learning-race'), stage = shell.stage, h = UI.h;
  UI.wide(shell); stage.classList.add('alr');
  document.head.append(h('style', { text: '.alr .alr-grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));align-items:start}.alr .alr-grid>*{min-width:0}.alr .ctlrow{margin:6px 2px 8px}.alr .sw{display:inline-flex;align-items:center;gap:6px;text-align:left}.alr .sw svg{width:14px;height:14px;flex:none}.alr dl.read{margin:10px 4px 4px}.alr p.note{margin:8px 4px 0}.alr .subh{font-size:14px;font-weight:700;margin:14px 4px 4px;color:var(--ink)}.alr .tablewrap{margin:6px 2px 0}.alr .progwrap{margin:8px 4px 0}.alr .legend{margin:6px 4px 0}.alr .btns{margin:4px 2px 8px}.alr table.t td small,.alr table.t th small{display:block;color:var(--muted);font-size:11.5px;font-weight:500}.alr .alr-small{font-size:13px;color:var(--muted)}.alr .ctl label.check{justify-content:flex-start}@media(max-width:560px){.alr .seg span{padding:7px 7px;font-size:13px}.alr dl.read{grid-template-columns:minmax(0,1fr);gap:0}.alr dl.read dt{margin-top:8px;font-size:13px;color:var(--muted)}.alr dl.read dd{text-align:left}}' }));
  const css = (v) => 'var(' + v + ')';
  const col0 = () => UI.colors();
  /** strategy style: colour (series colour or the neutral ink for random), marker shape, dash. Colour AND shape. */
  const SSTY = { random: { ci: -1, shape: 'cross', dash: [7, 4] }, 'least confidence': { ci: 4, shape: 'triangle' }, margin: { ci: 6, shape: 'circle' }, entropy: { ci: 3, shape: 'diamond' } };
  const stColor = (s) => (SSTY[s].ci < 0 ? col0().ink2 : col0().c[SSTY[s].ci]);
  const swHtml = (s, label) => '<span class="sw">' + UI.legendSwatch(SSTY[s].shape, stColor(s)).outerHTML + '<span>' + (label || NAMES[s]) + '</span></span>';
  const pc1 = (x) => SSL.pct(x, 1), pts1 = (x) => { const v = Math.abs(x * 100).toFixed(1); return (x < 0 && +v !== 0 ? '−' : '+') + v; };
  const D = DIGITS(), LABS = D.curves.random.labels, ALL = D.all_labels_upper_bound;
  const S = { strat: 'margin', K: 2, seed: TOY_SEED, toy: null, al: null, order: null, base: null, cmp: 'margin', target: 90, N: 110, anim: null, race: null, raceRuns: 0, fresh: [], freshJob: null, freshSeed: 0, lastPick: null, lastGuess: null, showTruth: true };

  /* ----- predict first ----- */
  const box = UI.predict(stage, {
    title: 'Predict first',
    q: 'On the digits, a logistic regression starts with <b>10 labelled images</b> (one per digit). Then the oracle (a person) labels <b>10 more images</b> each round. To reach <b>90% test accuracy</b>, which way of choosing the images needs the <b>fewest labels</b>?',
    options: ['Random images', 'Least confidence: the image whose top probability is lowest', 'Margin: the image whose top two probabilities are closest', 'Entropy: the image with the flattest probabilities'], answer: 2, reveal: '',
    onReveal() { box.querySelector('.reveal').innerHTML = revealText(); },
  });
  function revealText() {
    const n = {}; STRATS.forEach((s) => (n[s] = labelsFor(s, 0.9)));
    return '<b>Margin: ' + n.margin + ' labels.</b> Least confidence needed ' + n['least confidence'] + ', random ' + n.random + ' and entropy ' + n.entropy + ' (mean of 20 runs, class numbers). Margin saves ' + (n.random - n.margin) + ' labels, ' + Math.round(100 * (n.random - n.margin) / n.random) + '% of random labelling. <b>Entropy needed more labels than random</b>: a clever-sounding rule does not always win. This is one data set and one model, so say "on this data". Open the digits panel and drag the target.';
  }

  /* ----- the grid with the two panels ----- */
  const grid = h('div', { class: 'alr-grid' }); stage.append(grid);
  const toyCard = h('section', { class: 'card panel' }, h('h3', { text: 'Live toy: ask the oracle, one label at a time' })), digCard = h('section', { class: 'card panel' }, h('h3', { text: 'Real digits: how many labels does each strategy need?' }));
  grid.append(toyCard, digCard);

  /* ===== the TOY panel ===== */
  UI.note(toyCard, '<b>TOY made by us</b>: the points come from a recipe, so we know every true class. Start with one labelled point per class. The model asks the oracle for the label of one more point, learns, and asks again. <b>Reset</b> keeps the same toy and start labels.');
  const crow = h('div', { class: 'ctlrow' }); toyCard.append(crow);
  const stratSeg = UI.seg(crow, { label: 'Strategy (which point to ask about)', value: S.strat, options: STRATS.map((s) => ({ value: s, label: NAMES[s] })), help: 'Changing the strategy resets the toy (same points, same start labels).', onChange(v) { S.strat = v; resetLoop(); } });
  const kSeg = UI.seg(crow, { label: 'Classes', value: String(S.K), options: [{ value: '2', label: '2 classes' }, { value: '3', label: '3 classes' }], help: 'With 2 classes the three uncertainty strategies always ask about the same point.', onChange(v) { S.K = +v; newToy(S.seed); } });
  const btn = UI.buttons(toyCard, [
    { id: 'ask1', label: 'Ask the oracle (1)', primary: true, title: 'The strategy picks one point, the oracle gives its true class, the model learns', onClick() { askNow(1); } },
    { id: 'ask5', label: 'Ask 5', title: 'The strategy picks the 5 best points at once from the same model', onClick() { askNow(5); } },
    { id: 'run', label: 'Run to the end', title: 'Ask one at a time until the budget of ' + BUDGET + ' questions is used', onClick() { runToEnd(); } },
    { id: 'reset', label: 'Reset', title: 'Same toy, same start labels, no questions asked', onClick() { resetLoop(); } },
    { id: 'new', label: 'New toy', title: 'A new random toy with new start labels', onClick() { newToy(S.seed + 1); } }]);
  const truthCk = UI.check(toyCard, { label: 'Show the true class of every point', value: true, help: 'The oracle knows it, the model does not: the model only sees the stars.', onChange(v) { S.showTruth = v; renderToy(); } });
  const legHost = h('div'); toyCard.append(legHost);
  const sc = { host: h('div') }; toyCard.append(sc.host);
  sc.plot = new UI.Plot(sc.host, { aspectFn: (w) => (w < 520 ? 1.45 : 2.1), margin: { l: 40, r: 12, t: 12, b: 38 }, label: 'Toy points, the model boundary and the labelled points' });
  const RD = UI.read(toyCard, [{ id: 'labels', label: 'Labels used (start + asked)' }, { id: 'next', label: 'Next question', title: 'The point the strategy would ask about now' }, { id: 'last', label: 'Last question', title: 'What the oracle said and whether the model had it right' },
    { id: 'acc', label: 'Test accuracy of this run' }, { id: 'rnd', label: 'Random labelling, average of 20 orders' }, { id: 'gap', label: 'Gap (this run minus random)' }, { id: 'best', label: 'Best possible (knows the recipe)' }]);
  const acc = { host: h('div') }; toyCard.append(acc.host); acc.plot = new UI.Plot(acc.host, { aspectFn: (w) => (w < 520 ? 1.25 : 1.9), margin: { l: 48, r: 14, t: 16, b: 42 }, label: 'Test accuracy against labels used' });
  const accLeg = h('div'); toyCard.append(accLeg);
  const toyNote = UI.note(toyCard, '', 'callout');
  const fairNote = UI.note(toyCard, '<b>How the race is kept fair.</b> The grey line is random labelling on the same 150 points from the same start labels, averaged over 20 random orders (the band is ± 1 sd of those orders), so luck in one random order does not decide the picture. Accuracy is measured on 600 fresh points of the same recipe (900 with 3 classes) that the model never sees. The dotted "best possible" line is the rule that knows the recipe (the nearest lane) on the same test points: a model can land a little above it by luck of those test points. If two points tie, the lower row number is asked first. The start labels are one random point per class.');
  /* the race on many toys */
  toyCard.append(h('p', { class: 'subh', text: 'Is this toy typical? Race the strategy on 100 new toys' }));
  const raceBtn = UI.buttons(toyCard, [{ id: 'race', label: 'Race on 100 new toys', title: 'Fresh toys each time: the chosen strategy against one random order, same start labels, about 1 second', onClick() { startRace(); } }]);
  const raceProg = h('div', { class: 'progwrap' }); toyCard.append(raceProg); const prog = UI.progress(raceProg); raceProg.style.display = 'none';
  const raceTable = SSL.table(toyCard, { caption: 'The chosen strategy against random labelling on 100 new toys, at several label counts' });
  const raceNote = UI.note(toyCard, 'Press the button. Each press uses 100 new toys (a fresh run: the JavaScript random numbers are not the class numbers). Each toy compares ONE run of the strategy with ONE random order, from the same start labels.');
  const batchNote = UI.note(toyCard, '<b>Ask 5 is not the same as asking one at a time.</b> The 5 best points of one model are often neighbours, so they teach the model almost the same thing. On 1,000 toys with 2 classes, at 12 labels, margin asking one at a time reached about 96.9%, margin asking 5 at once about 93.0%, random labelling (one random order per toy) about 94.5%. The class loop on the digits asks 10 at a time because a person labels in batches: it pays for that.');

  /* ===== the DIGITS panel ===== */
  UI.note(digCard, '<b>Real data</b>: scikit-learn\'s digits (8 by 8 pixels): 1,257 images to choose from, 540 test images the model never sees. Logistic regression, C = 10. Each run starts with 10 labelled images (one random image per digit, the same start for all four strategies), then asks 10 images per round for 15 rounds. <b>The curves are the class numbers: the mean of 20 runs</b> (scikit-learn 1.9.1).');
  const dcrow = h('div', { class: 'ctlrow' }); digCard.append(dcrow);
  const tgtS = UI.slider(dcrow, { label: 'Target accuracy', min: 80, max: 95, step: 0.5, value: S.target, fmt: (v) => v.toFixed(1) + '%', help: 'Reads off how many labels each strategy needed to reach it.', onInput(v) { S.target = v; renderDigits(); } });
  const nS = UI.slider(dcrow, { label: 'Read the curves at (labels)', min: 10, max: 160, step: 10, value: S.N, fmt: (v) => Math.round(v) + ' labels', help: 'The vertical line. The table shows every strategy at this label count.', onInput(v) { S.N = Math.round(v); renderDigits(); } });
  const cmpSeg = UI.seg(digCard, { label: 'Compare with random (band and savings)', value: S.cmp, options: ['least confidence', 'margin', 'entropy'].map((s) => ({ value: s, label: NAMES[s] })), onChange(v) { S.cmp = v; renderDigits(); } });
  UI.buttons(digCard, [{ id: 't85', label: 'Target 85%', onClick() { setTarget(85); } }, { id: 't90', label: 'Target 90%', onClick() { setTarget(90); } }, { id: 'n60', label: '60 labels', onClick() { setN(60); } }, { id: 'n110', label: '110 labels', onClick() { setN(110); } }]);
  const dLegend = h('div'); digCard.append(dLegend);
  const dg = { host: h('div') }; digCard.append(dg.host);
  dg.plot = new UI.Plot(dg.host, { interactive: true, aspectFn: (w) => (w < 520 ? 1.15 : 1.5), margin: { l: 48, r: 14, t: 16, b: 44 }, label: 'Digits: test accuracy against labels for four strategies' });
  const dgCap = h('p', { class: 'note alr-small', html: 'Drag along the plot, or use the arrow keys when it is focused, to move the vertical line. The shaded bands are ± 1 sd over the 20 runs (the spread of single runs, not the uncertainty of the mean). Open rings mark where each curve first reaches the target.' }); digCard.append(dgCap);
  const dCall = UI.note(digCard, '', 'callout'), dCall2 = UI.note(digCard, '');
  const dTable = SSL.table(digCard, { caption: 'Labels each strategy needed to reach 85%, 90% and the target, and its accuracy at the chosen label count' });
  const freshRow = h('div', { class: 'btns' }); digCard.append(freshRow);
  const freshBtn = h('button', { class: 'btn', type: 'button', text: 'Add a fresh run (about 1 second)', title: 'Runs the same loop in your browser: the chosen strategy and random, from one new random start', onclick() { startFresh(); } });
  const freshClear = h('button', { class: 'btn', type: 'button', text: 'Clear fresh runs', onclick() { clearFresh(); } });
  freshRow.append(freshBtn, freshClear);
  const freshProgWrap = h('div', { class: 'progwrap' }); digCard.append(freshProgWrap); const freshProg = UI.progress(freshProgWrap); freshProgWrap.style.display = 'none';
  const freshNote = UI.note(digCard, 'A <b>fresh run</b> is one run of the loop in your browser (thin lines on the plot). It starts from one random image per digit. One run is noisy: it can sit above or below the mean of 20, and its numbers can differ from the class loop by a few tenths of a point, because the class loop used scikit-learn\'s default tolerance, which stops the logistic regression early.');
  digCard.append(h('p', { class: 'subh', text: 'What to take from the digits curves' }));
  UI.note(digCard, '<b>On this data</b>, with this model, margin sampling needed the fewest labels to reach 85% and 90%, and entropy needed more labels than random labelling. At small label counts the bands overlap, so small gaps are not reliable. <b>Not shown here</b>: other models, other data or other batch sizes can reorder the strategies. If two images tie, the lower row number is asked first; the first batch is the start set above. The class loop is plain scikit-learn (no modAL library), and the 20 runs share their start sets across the four strategies.');

  /* ----- logic of the panels ----- */
  function setTarget(v) { S.target = v; tgtS.set(v); renderDigits(); }
  function setN(v) { S.N = v; nS.set(v); renderDigits(); }
  function newToy(seed) {
    stopAnim(); S.seed = seed; S.toy = makeToy(seed, S.K); S.order = randOrder(S.toy, 100); S.base = baseline(S.toy, BUDGET, NRAND); resetLoop();
  }
  function resetLoop() {
    stopAnim(); S.al = learner(S.toy, S.strat, S.order); S.lastPick = null; S.lastGuess = null; renderToy();
  }
  const asked = () => S.al.labelled.length - S.toy.K;
  /** ask k questions with the current strategy, remember which points they were and what the model guessed for them BEFORE the oracle answered */
  function doAsk(k) { const m0 = S.al.model, X = S.toy.pool.X, n0 = S.al.labelled.length; S.al.step(k); S.lastPick = S.al.labelled.slice(n0); S.lastGuess = S.lastPick.map((i) => m0.predict([X[i]])[0]); }
  function askNow(n) { const left = BUDGET - asked(); if (left <= 0) return; doAsk(Math.min(n, left)); renderToy(); }
  function stopAnim() { if (S.anim) { S.anim.stop(); S.anim = null; } }
  function runToEnd() {
    if (S.anim || BUDGET - asked() <= 0) return; let last = 0;
    if (UI.reduced) { while (BUDGET - asked() > 0) doAsk(1); renderToy(); return; }
    S.anim = UI.animate(() => { const now = performance.now(); if (now - last < 110) return true; last = now; if (BUDGET - asked() <= 0) return false; doAsk(1); return BUDGET - asked() > 0; }, () => renderToy(), { done() { S.anim = null; renderToy(); } });
    S.anim.start(); renderToy();
  }

  /* ----- the race on many toys ----- */
  function startRace() {
    if (S.race) return; const K = S.K, strat = S.strat, AT = [6, 10, 15, 20, 30], N = 100, base = 1000 + 100 * S.raceRuns++;
    S.race = { K, strat, list: [], i: 0, N, base, AT }; raceProg.style.display = ''; prog.set(0); raceBtn.race.disabled = true; raceBtn.race.textContent = 'Racing ...';
    UI.animate((ms) => { const t0 = performance.now(); const R = S.race; do { R.list.push(raceToy(R.base + R.i, R.K, R.strat, BUDGET)); R.i++; } while (R.i < R.N && performance.now() - t0 < ms); prog.set(R.i / R.N); return R.i < R.N; },
      () => {}, { budget: 20, done() { finishRace(); } }).start();
  }
  function finishRace() {
    const R = S.race, sum = summarise(R.list, R.K, R.AT); S.race = null; S.raceDone = { K: R.K, strat: R.strat, sum, base: R.base }; raceProg.style.display = 'none'; raceBtn.race.disabled = false; raceBtn.race.textContent = 'Race on 100 new toys'; renderRace();
  }
  function renderRace() {
    const r = S.raceDone; if (!r) { raceTable.wrap.style.display = 'none'; return; } raceTable.wrap.style.display = '';
    const rows = r.sum.map((q) => [{ text: q.labels + ' labels', strong: true }, pc1(q.strategy), pc1(q.random), { text: pts1(q.gap) + ' ± ' + (q.se * 100).toFixed(1), cls: q.gap > 2 * q.se ? 'good' : q.gap < -2 * q.se ? 'bad' : '' }, q.ahead + ' / ' + q.equal + ' / ' + q.behind]);
    raceTable.set(['At', NAMES[r.strat], 'Random', { text: 'Gap in points (± 1 se)', title: 'mean difference over the 100 toys; se = standard error' }, { text: 'Ahead / equal / behind', title: 'number of toys where the strategy ended ahead of, level with or behind one random order' }], rows);
    const q10 = r.sum[1], q30 = r.sum[4], q6 = r.sum[0];
    raceNote.innerHTML = '<b>' + NAMES[r.strat] + ', ' + r.K + ' classes, 100 new toys (a fresh run).</b> At ' + q10.labels + ' labels it was ahead of one random order in ' + q10.ahead + ' toys, level in ' + q10.equal + ' and behind in ' + q10.behind + ', on average ' + pts1(q10.gap) + ' points (± ' + (q10.se * 100).toFixed(1) + '). At ' + q6.labels + ' labels the mean gap was ' + pts1(q6.gap) + ' and at ' + q30.labels + ' labels ' + pts1(q30.gap) + '. ' + (r.strat === 'random' ? 'Random against random: the gap should be near zero.' : r.K === 2 ? 'Press again: another 100 toys gives another answer. Measured on 3,000 toys (30 sets of 100): the mean gap at 10 labels was +3.1 points, the mean of a set of 100 toys ranged from +1.9 to +4.7, and the strategy was ahead in 60 to 83 toys of each 100 and behind in 17 to 38. At 6 labels the mean gap was +4.1 (sets of 100 from +0.8 to +8.2) and at 30 labels +0.8 (from +0.5 to +1.2). It is a gain on average, not on every toy.' : 'With 3 classes the picture changes. Measured on 3,000 toys for margin (30 sets of 100) and 1,000 for each of the others: on average the strategies were <b>behind</b> random at 6 labels (margin by 1.5 points, least confidence and entropy by 4.2; the sets of 100 ranged from −6.5 to +2.2), about level at 10 labels (from −0.9 to +0.2), and ahead at 20 and 30 labels by 1.4 to 1.8 points. With few labels the model is too poor for its own doubt to be a good guide.');
  }

  /* ----- the fresh digits run ----- */
  function clearFresh() { if (S.freshJob) { S.freshJob.stop(); S.freshJob = null; } S.fresh = []; freshProgWrap.style.display = 'none'; freshBtn.disabled = false; freshBtn.textContent = 'Add a fresh run (about 1 second)'; renderDigits(); }
  function startFresh() {
    if (S.freshJob) return; const SP = ML.digitsSplit(), strat = S.cmp, seed = S.freshSeed++, TEST = SP.test, yT = Array.from(TEST.y), yP = Array.from(SP.pool.y);
    const start = []; { const r = ML.safeRng(500 + seed); for (let c = 0; c < 10; c++) { const rows = []; for (let i = 0; i < SP.pool.n; i++) if (yP[i] === c) rows.push(i); start.push(rows[Math.floor(r() * rows.length)]); } }
    const mk = (s) => ML.activeLearner(SP.pool, yP, { strategy: s, batch: 10, C: 10, start, evalX: TEST, evalY: yT, seed: 900 + seed });
    const run = { strat, seed, labels: [10], a: [], r: [], done: false }, A1 = mk(strat), A2 = mk('random'); run.a.push(A1.history[0].accuracy); run.r.push(A2.history[0].accuracy);
    S.fresh.push(run); if (S.fresh.length > 3) S.fresh.shift();
    freshProgWrap.style.display = ''; freshProg.set(0); freshBtn.disabled = true; freshBtn.textContent = 'Running ...';
    S.freshJob = UI.animate(() => { if (run.labels.length >= 16) return false; A1.step(10); A2.step(10); run.labels.push(A1.labelled.length); run.a.push(A1.history[A1.history.length - 1].accuracy); run.r.push(A2.history[A2.history.length - 1].accuracy); freshProg.set((run.labels.length - 1) / 15); return run.labels.length < 16; },
      () => renderDigits(), { budget: 5, done() { run.done = true; S.freshJob = null; freshProgWrap.style.display = 'none'; freshBtn.disabled = false; freshBtn.textContent = 'Add a fresh run (about 1 second)'; renderDigits(); } });
    S.freshJob.start();
  }

  /* ----- drawing: toy scatter ----- */
  const regionField = (p, model, K) => { const f = p.field((x, y) => { const q = model.proba([x, y]); let b = 0; for (let k = 1; k < K; k++) if (q[k] > q[b]) b = k; return b + 0.999 * ((q[b] - 1 / K) / (1 - 1 / K)); }, 96, 44); return f; };
  sc.plot.draw = (p) => {
    const T = S.toy, al = S.al, K = T.K, col = p.col, X = T.pool.X;
    p.xlim = [-9, 9]; p.ylim = K === 2 ? [-2.8, 2.8] : [-3.2, 3.2]; p._layout();
    const f = regionField(p, al.model, K); p.heat(f, (v) => { const k = Math.floor(v), q = v - k, c = UI.rgb(col.c[k]); return [c[0], c[1], c[2], Math.round(255 * 0.30 * (0.1 + 0.9 * q))]; });
    const am = new Float32Array(f.vals.length); for (let i = 0; i < am.length; i++) am[i] = Math.floor(f.vals[i]); for (let k = 0; k < K - 1; k++) p.contour({ nx: f.nx, ny: f.ny, vals: am }, k + 0.5, { color: col.ink, w: 2.2 });
    const status = new Array(X.length).fill(0), label = new Array(X.length).fill(-1); al.labelled.forEach((i) => { status[i] = 1; label[i] = T.pool.y[i]; });
    const guess = al.model.predict(X), nx = nextPick(al), ring = S.lastPick ? S.lastPick.slice() : [];
    SSL.scatter(p, X, { status, label, truth: T.pool.y, showTruth: S.showTruth, xlim: p.xlim, ylim: p.ylim, ring, halo: nx == null ? [] : [nx], xlabel: 'feature 1', ylabel: 'feature 2', r: 4.4 });
    if (nx != null) p.text(X[nx][0], X[nx][1], 'next', { dy: -16, align: 'center', size: 12, weight: 700, halo: true, color: col.ink });
    p.setLabel('Toy with ' + K + ' classes. ' + al.labelled.length + ' points are labelled, test accuracy ' + SSL.pct(al.history[al.history.length - 1].accuracy, 1) + '. Dashed lines are the model boundary.');
  };
  /* ----- drawing: toy accuracy curve ----- */
  acc.plot.draw = (p) => {
    const T = S.toy, K = T.K, col = p.col, B = S.base, al = S.al, h2 = al.history, x0 = K, x1 = K + BUDGET;
    let lo = 1; for (let i = 0; i <= BUDGET; i++) lo = Math.min(lo, B.mean[i] - B.sd[i]); h2.forEach((q) => { lo = Math.min(lo, q.accuracy); });
    p.xlim = [x0, x1]; p.ylim = [Math.max(0.3, Math.floor((lo - 0.02) * 20) / 20), 1]; p._layout();
    p.axes({ xlabel: 'labels used (start labels included)', ylabel: 'test accuracy', yfmt: (v) => Math.round(v * 100) + '%' });
    const bp = []; for (let i = 0; i <= BUDGET; i++) bp.push([x0 + i, B.mean[i] + B.sd[i]]); for (let i = BUDGET; i >= 0; i--) bp.push([x0 + i, B.mean[i] - B.sd[i]]);
    p.clip(() => { p.poly(bp, { fill: col.ink2, alpha: 0.16 }); p.seg(x0, T.best, x1, T.best, { color: col.muted, w: 1.5, dash: [2, 4] }); });
    p.text(x0, T.best, 'best possible ' + SSL.pct(T.best, 1), { align: 'left', dx: 4, dy: -9, size: 12, color: col.ink2, halo: true });
    const bl = []; for (let i = 0; i <= BUDGET; i++) bl.push([x0 + i, B.mean[i]]); p.line(bl, { color: col.ink2, w: 2, dash: SSTY.random.dash });
    const st = SSTY[S.strat], sc2 = stColor(S.strat), pts = h2.map((q) => [q.labels, q.accuracy]); p.line(pts, { color: sc2, w: 2.8 }); pts.forEach((q) => p.dot(q[0], q[1], { shape: st.shape, fill: sc2, r: 4 }));
    const e = pts[pts.length - 1]; p.dot(e[0], e[1], { shape: st.shape, fill: sc2, r: 7, lw: 2 });
    p.setLabel('Test accuracy against labels used on the toy. ' + NAMES[S.strat] + ' is at ' + SSL.pct(e[1], 1) + ' with ' + e[0] + ' labels; random labelling averages ' + SSL.pct(B.mean[e[0] - K], 1) + '.');
  };

  /* ----- drawing: digits curves ----- */
  dg.plot.draw = (p) => {
    const col = p.col, cmp = S.cmp, T = S.target / 100, N = S.N;
    p.xlim = [10, 160]; p.ylim = [0.58, 1]; p._layout();
    p.axes({ xlabel: 'labelled digits (10 to start, 10 more each round)', ylabel: 'test accuracy (540 images)', xticks: [10, 40, 70, 100, 130, 160], yfmt: (v) => Math.round(v * 100) + '%' });
    p.clip(() => { p.seg(10, ALL, 160, ALL, { color: col.muted, w: 1.5, dash: [6, 4] }); p.seg(10, T, 160, T, { color: col.ink, w: 1.3, dash: [2, 3] }); p.seg(N, p.vy[0], N, p.vy[1], { color: col.accent, w: 1.8, dash: [3, 3] }); });
    p.text(160, ALL, 'all 1,257 labels: ' + SSL.pct(ALL, 1), { align: 'right', dy: -9, size: 12, color: col.ink2, halo: true });
    p.text(10, T, 'target ' + S.target.toFixed(1) + '%', { dx: 4, dy: -9, size: 12, weight: 700, color: col.ink, halo: true });
    const band = (s) => { const c = D.curves[s], up = LABS.map((l, i) => [l, c.mean[i] + c.sd[i]]), dn = LABS.map((l, i) => [l, c.mean[i] - c.sd[i]]).reverse(); p.clip(() => p.poly(up.concat(dn), { fill: stColor(s), alpha: 0.15 })); };
    band('random'); if (cmp !== 'random') band(cmp);
    const order = STRATS.filter((s) => s !== 'random' && s !== cmp).concat(['random', cmp]);
    order.forEach((s) => { const c = D.curves[s], sty = SSTY[s], on = s === cmp || s === 'random', pts = LABS.map((l, i) => [l, c.mean[i]]); p.line(pts, { color: stColor(s), w: on ? 2.8 : 1.6, dash: sty.dash, alpha: on ? 1 : 0.75 }); pts.forEach((q) => p.dot(q[0], q[1], { shape: sty.shape, fill: stColor(s), r: on ? 3.8 : 2.8, lw: 1 })); });
    STRATS.forEach((s) => { const L = labelsFor(s, T); if (L != null) { const m = accAt(s, L).mean; p.dot(L, m, { shape: 'circle', fill: 'rgba(0,0,0,0)', stroke: stColor(s), r: 8.5, lw: 2.2 }); } });
    S.fresh.forEach((run, ri) => { [['a', run.strat], ['r', 'random']].forEach(([key, s]) => { const pts = run.labels.map((l, i) => [l, run[key][i]]); p.line(pts, { color: stColor(s), w: 1.2, dash: [2, 3], alpha: 0.9 }); pts.forEach((q) => p.dot(q[0], q[1], { shape: SSTY[s].shape, fill: col.surface, stroke: stColor(s), r: 2.6, lw: 1.2 })); }); });
    p.setLabel('Digits learning curves, mean of 20 runs. Target ' + S.target.toFixed(1) + '%: ' + STRATS.map((s) => NAMES[s] + ' ' + (labelsFor(s, T) == null ? 'not reached' : labelsFor(s, T) + ' labels')).join(', ') + '.');
  };
  /* drag / keys on the digits plot move the "read at" line */
  { const setFromX = (pt) => { const L = Math.max(10, Math.min(160, Math.round(pt.x / 10) * 10)); if (L !== S.N) setN(L); };
    dg.plot.canvas.style.cursor = 'ew-resize'; dg.plot.on('down', (pt) => { setFromX(pt); return true; }).on('move', (pt) => setFromX(pt));
    dg.plot.canvas.addEventListener('keydown', (ev) => { if (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight') { ev.preventDefault(); setN(Math.max(10, Math.min(160, S.N + (ev.key === 'ArrowRight' ? 10 : -10)))); } }); }

  /* ----- rendering ----- */
  function drawLegends() {
    legHost.textContent = ''; SSL.statusLegend(legHost, { pseudo: false });
    UI.legend(legHost, SSL.classes(S.K).map((c) => ({ label: 'class ' + (c.index + 1) + (c.index === 0 ? ' (lowest lane)' : ''), color: c.color, shape: c.shape })));
    legHost.lastElementChild.after(h('p', { class: 'note alr-small', style: { margin: '4px 4px 0' }, html: (S.showTruth ? 'Small shapes: the true class of an unlabelled point (the model does not see it). ' : 'Grey dots: unlabelled points. ') + 'Colours in the background: what the model predicts there. Thick ring: the point the strategy would ask about next. Thin ring: the point asked last. Solid line: the model boundary. The pale strip around it is where the model is unsure.' }));
    accLeg.textContent = ''; UI.legend(accLeg, [{ label: NAMES[S.strat] + ' (this run)', color: stColor(S.strat), shape: SSTY[S.strat].shape }, { label: 'Random labelling (average of 20 orders, band ± 1 sd)', color: col0().ink2, shape: 'dash' }, { label: 'Best possible', color: col0().muted, shape: 'dash' }]);
    dLegend.textContent = ''; UI.legend(dLegend, STRATS.map((s) => ({ label: NAMES[s], color: stColor(s), shape: SSTY[s].shape })).concat([{ label: 'all 1,257 labels', color: col0().muted, shape: 'dash' }]));
  }
  function renderToy() {
    const T = S.toy, al = S.al, h2 = al.history, a = asked(), accNow = h2[h2.length - 1].accuracy, rnd = S.base.mean[a], nx = nextPick(al), cls = (k) => 'class ' + (k + 1);
    drawLegends();
    RD.set('labels', al.labelled.length + ' (' + T.K + ' start + ' + a + ' asked of ' + BUDGET + ')');
    RD.set('next', nx == null || a >= BUDGET ? (a >= BUDGET ? 'budget used' : 'none left') : (S.strat === 'random' ? 'a random point' : 'point ' + nx + ', model unsure (top prob ' + Math.max.apply(null, al.model.proba(T.pool.X[nx])).toFixed(2) + ')'));
    if (S.lastPick) { const i = S.lastPick[S.lastPick.length - 1], gs = S.lastGuess[S.lastGuess.length - 1]; RD.set('last', (S.lastPick.length > 1 ? S.lastPick.length + ' points; the last is ' : '') + cls(T.pool.y[i]) + (gs === T.pool.y[i] ? ', the model had guessed it right' : ', the model had guessed ' + cls(gs))); } else RD.set('last', 'none yet');
    RD.set('acc', SSL.pct(accNow, 1)); RD.set('rnd', SSL.pct(rnd, 1) + ' (± ' + (S.base.sd[a] * 100).toFixed(1) + ')'); const g = accNow - rnd; RD.set('gap', pts1(g) + ' points', a === 0 ? '' : g > 0.005 ? 'good' : g < -0.005 ? 'bad' : ''); RD.set('best', SSL.pct(T.best, 1));
    ['ask1', 'ask5', 'run'].forEach((id) => { btn[id].disabled = a >= BUDGET; }); btn.run.textContent = S.anim ? 'Running ...' : 'Run to the end';
    toyNote.innerHTML = toyText();
    sc.plot.redraw(); acc.plot.redraw();
  }
  function toyText() {
    const T = S.toy, a = asked(), h2 = S.al.history, accNow = h2[h2.length - 1].accuracy, rnd = S.base.mean[a], K = T.K, nm = NAMES[S.strat].toLowerCase();
    const same = K === 2 && S.strat !== 'random' && S.strat !== 'margin' ? ' With 2 classes least confidence, margin and entropy always ask about the same point.' : '';
    if (a === 0) return '<b>Start:</b> ' + K + ' labelled points, one per class. The model has ' + SSL.pct(accNow, 1) + ' test accuracy; the best possible is ' + SSL.pct(T.best, 1) + '. Press <b>Ask the oracle (1)</b> or <b>Run to the end</b>.' + same;
    if (S.strat === 'random') return '<b>' + a + ' random questions:</b> ' + SSL.pct(accNow, 1) + ', against ' + SSL.pct(rnd, 1) + ' for the average of 20 random orders. One random order is only one draw, so it can sit above or below the average.';
    return '<b>' + a + ' questions with ' + nm + ':</b> ' + SSL.pct(accNow, 1) + '; random labelling averages ' + SSL.pct(rnd, 1) + ' at the same number of labels (' + pts1(accNow - rnd) + ' points). This is ONE toy: use the race below to see how often the strategy is ahead.' + same;
  }
  function renderDigits() {
    const T = S.target / 100, N = S.N, cmp = S.cmp;
    drawLegends();
    const a = labelsFor(cmp, T), b = labelsFor('random', T), tx = S.target.toFixed(1) + '%';
    let msg; if (a == null && b == null) msg = 'Neither ' + NAMES[cmp].toLowerCase() + ' nor random reaches ' + tx + ' within 160 labels (best mean ' + pc1(Math.max.apply(null, D.curves[cmp].mean)) + ' and ' + pc1(Math.max.apply(null, D.curves.random.mean)) + ').';
    else if (a == null) msg = '<b>' + NAMES[cmp] + ' does not reach ' + tx + ' within 160 labels</b>; random needs ' + b + '.'; else if (b == null) msg = 'To reach ' + tx + ': <b>' + NAMES[cmp].toLowerCase() + ' needs ' + a + ' labels</b>; random labelling does not reach it within 160 labels.';
    else if (a < b) msg = 'To reach ' + tx + ': <b>' + NAMES[cmp].toLowerCase() + ' needs ' + a + ' labels, random needs ' + b + '.</b> ' + NAMES[cmp] + ' saves ' + (b - a) + ' labels (' + Math.round(100 * (b - a) / b) + '%).'; else if (a === b) msg = 'To reach ' + tx + ': ' + NAMES[cmp].toLowerCase() + ' and random both need ' + a + ' labels. No saving.'; else msg = 'To reach ' + tx + ': <b>' + NAMES[cmp].toLowerCase() + ' needs ' + a + ' labels, random needs ' + b + '.</b> Here ' + NAMES[cmp].toLowerCase() + ' needs ' + (a - b) + ' MORE labels than random.';
    dCall.innerHTML = msg + ' (first label count on the grid 10, 20, ... 160 where the mean curve reaches the target)';
    const ac = accAt(cmp, N), ar = accAt('random', N), dd = ac.mean - ar.mean;
    dCall2.innerHTML = '<b>At ' + N + ' labels:</b> random ' + pc1(ar.mean) + ' (sd ' + (ar.sd * 100).toFixed(1) + '), ' + NAMES[cmp].toLowerCase() + ' ' + pc1(ac.mean) + ' (sd ' + (ac.sd * 100).toFixed(1) + '), ' + (dd >= 0 ? NAMES[cmp].toLowerCase() + ' is ahead by ' : NAMES[cmp].toLowerCase() + ' is BEHIND random by ') + Math.abs(dd * 100).toFixed(1) + ' points.' + (Math.abs(dd) < Math.max(ac.sd, ar.sd) / 2 ? ' That gap is small next to the run-to-run spread.' : '');
    const need = (s, t) => { const L = labelsFor(s, t); return L == null ? '> 160' : String(L); };
    const best = (t) => { let m = Infinity; STRATS.forEach((s) => { const L = labelsFor(s, t); if (L != null && L < m) m = L; }); return m; };
    const rows = STRATS.map((s) => {
      const A = accAt(s, N), cell = (t) => { const L = labelsFor(s, t), r = labelsFor('random', t); return { text: need(s, t), cls: L != null && L === best(t) ? 'good' : (L == null || (r != null && L > r)) ? 'bad' : '' }; };
      const bestAcc = Math.max.apply(null, STRATS.map((q) => accAt(q, N).mean));
      return [{ html: swHtml(s), strong: s === cmp }, cell(0.85), cell(0.9), cell(T), { text: pc1(A.mean) + ' ± ' + (A.sd * 100).toFixed(1), cls: A.mean >= bestAcc - 1e-12 ? 'good' : A.mean < accAt('random', N).mean - 1e-12 ? 'bad' : '' }];
    });
    dTable.set(['Strategy', { text: 'Labels for 85%' }, { text: 'Labels for 90%' }, { text: 'Labels for ' + S.target.toFixed(1) + '%', title: 'the target slider' }, { text: 'Accuracy at ' + N + ' labels', title: 'mean ± sd of 20 runs' }], rows, { highlight: STRATS.indexOf(cmp) });
    freshClearState(); dg.plot.redraw();
  }
  function freshClearState() { freshClear.disabled = !S.fresh.length; if (S.fresh.length) { const r = S.fresh[S.fresh.length - 1], n = r.labels.length - 1, l = r.labels[n]; freshNote.innerHTML = 'A <b>fresh run</b> (thin dotted lines; seed ' + r.seed + ', ' + NAMES[r.strat].toLowerCase() + ' against random, the same start): at ' + l + ' labels ' + NAMES[r.strat].toLowerCase() + ' reaches ' + pc1(r.a[n]) + ' and random ' + pc1(r.r[n]) + ' (class means at ' + (l <= 160 ? '160: ' + pc1(accAt(r.strat, Math.min(160, l)).mean) + ' and ' + pc1(accAt('random', Math.min(160, l)).mean) : '') + '). One run is noisy: press again for another start.'; } }
  window.addEventListener('themechange', () => { drawLegends(); renderToy(); renderDigits(); renderRace(); });
  newToy(TOY_SEED); renderDigits(); renderRace();
})();
