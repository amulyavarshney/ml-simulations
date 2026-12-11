/* Self-training, one round at a time (Session 12). Two views:
 *  TOY (2-D): 150 points in two blobs, 6 labelled by hand, TOY MADE BY US (the page knows every true label, the model does not). Step, Run to the end, Reset, New toy; threshold and C (the base model's strength).
 *  CLASS RUN (digits): the class draw 27 of 30 (50 labelled images, C 10, threshold 0.8) replayed from the pinned numbers of scikit-learn 1.9.1 (assets/data/pinned12.js), and a "fresh run" on the same
 *  50 labels with the sliders (the library's exact optimum: about 1.2 s, one round per animation frame, with a progress bar).
 * Numbers on the page come from code: the toy and the fresh run from ML.selfTrainer, the class run from PINNED12. The statistics over fresh toys quoted in the notes were measured over 100 draws in Node. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const NAMES = ['A', 'B'];
  const DEFAULT = { C: 1, th: 0.8 }, DECK = { C: 10, th: 0.9 };
  const CS = [0.1, 1, 10, 100];
  /** the pinned toy of slide 8 (150 points, 6 labelled) */
  function deckToy() { const T = ML.toys12().selftrain; return { kind: 'deck', draw: 0, X: T.X, truth: T.y, labelled: T.labelled.slice() }; }
  /** a fresh toy of the same recipe (two blobs, centres -1.8 and +1.8, sd 1.1, 75 points each, 3 labelled per blob); draw = 1, 2, 3, ... */
  function freshToy(draw) {
    const b = ML.makeBlobs({ n: [75, 75], centres: [[-1.8, 0], [1.8, 0]], sd: 1.1, seed: draw }), rows = ML.labelledDraw(b.y, 3, { seed: draw + 1000 });
    return { kind: 'fresh', draw, X: b.X, truth: b.y, labelled: rows };
  }
  function bounds(X) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; for (const q of X) { x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]); }
    return { x: [Math.floor(x0 - 0.4), Math.ceil(x1 + 0.4)], y: [Math.floor(y0 - 0.4), Math.ceil(y1 + 0.4)] };
  }
  const labelledRows = (label) => { const r = []; for (let i = 0; i < label.length; i++) if (label[i] !== -1) r.push(i); return r; };
  /** a run of the toy: the trainer, the records, the model fitted on everything labelled so far (what the next round will use) and its accuracy on all points after every round */
  function startRun(toy, C, th) {
    const n = toy.X.length, y = new Array(n).fill(-1); toy.labelled.forEach((i) => (y[i] = toy.truth[i]));
    const tr = ML.selfTrainer(toy.X, y, { C, threshold: th, maxIter: Infinity, truth: toy.truth });
    const run = { toy, C, th, tr, rec: [], acc: [], model: null, done: false, reason: null };
    run.model = ML.lrFit(toy.X, tr.label, { C, rows: labelledRows(tr.label) }); run.acc.push(run.model.score(toy.X, toy.truth)); return run;
  }
  /** one round; returns the record, or null when the run was already over */
  function advance(run) {
    if (run.done) return null;
    const rec = run.tr.step(); if (!rec) { run.done = true; run.reason = 'all_labeled'; return null; }
    run.rec.push(rec);
    if (rec.nSelected > 0) run.model = ML.lrFit(run.toy.X, run.tr.label, { C: run.C, rows: labelledRows(run.tr.label) });
    run.acc.push(run.model.score(run.toy.X, run.toy.truth));
    if (run.tr.done) { run.done = true; run.reason = run.tr.nLabelled() === run.toy.X.length ? 'all_labeled' : 'no_change'; }
    return rec;
  }
  function runAll(toy, C, th) { const run = startRun(toy, C, th); while (advance(run)); return run; }
  /** numbers of a run so far */
  function summary(run) {
    const tr = run.tr, pa = tr.pseudoAccuracy(), n = run.toy.X.length, r = run.rec.length;
    return { round: r, n, byHand: run.toy.labelled.length, pseudo: pa.n, right: pa.correct, wrong: pa.n - pa.correct, pseudoAcc: pa.accuracy, unlabelled: n - tr.nLabelled(), acc: run.acc[r], supAcc: run.acc[0], done: run.done, reason: run.reason };
  }

  /* the class run: pinned (scikit-learn) or fresh (this library); the same shape for both */
  function classPinned() {
    const cd = ML.classDraw(), st = cd.self_training;
    return { source: 'class', C: 10, th: 0.8, supAcc: cd.supervised.accuracy, finalAcc: st.accuracy, accAfter: st.accuracy_after_round.slice(),
      rounds: st.rounds.map((q) => ({ round: q.round, nNew: q.new, perClass: q.per_class.slice(), right: q.right })), iter: Int32Array.from(st.labeled_iter), label: Int32Array.from(st.transduction), reason: st.termination, labelled: cd.labelled.slice() };
  }
  function classTrainer(C, th) {
    const cd = ML.classDraw(), S = ML.digitsSplit(), P = S.pool, T = S.test, y = ML.partialLabels(P.y, cd.labelled);
    return ML.selfTrainer(P, y, { C, threshold: th, maxIter: 10, truth: P.y, evalX: T, evalY: T.y });
  }
  function classFromTrainer(tr, C, th) {
    tr.finish(); const cd = ML.classDraw();
    return { source: 'fresh', C, th, supAcc: tr.accuracy[0], finalAcc: tr.accuracy[tr.accuracy.length - 1], accAfter: tr.accuracy.slice(),
      rounds: tr.rounds.map((q) => ({ round: q.round, nNew: q.nSelected, perClass: q.perClass.slice(), right: q.correct })), iter: Int32Array.from(tr.labeledIter), label: Int32Array.from(tr.label), reason: tr.reason, labelled: cd.labelled.slice() };
  }
  /** pseudo-labels per digit up to round r (by the label they got), the pseudo-labels that are right and wrong, from the arrays */
  function classCounts(data, r) {
    const P = ML.digitsSplit().pool, perDigit = new Array(10).fill(0); let n = 0, ok = 0;
    for (let i = 0; i < P.n; i++) { const it = data.iter[i]; if (it >= 1 && it <= r) { perDigit[data.label[i]]++; n++; if (data.label[i] === P.y[i]) ok++; } }
    return { perDigit, n, right: ok, wrong: n - ok };
  }
  const poolCounts = () => { const P = ML.digitsSplit().pool, c = new Array(10).fill(0); for (let i = 0; i < P.n; i++) c[P.y[i]]++; return c; };
  /** pool rows to show for round r: round 0 the first 3 labelled images of every digit; otherwise up to 12 wrong ones, then a spread of the right ones, M (default 30) in all */
  function gridRows(data, r, max) {
    const P = ML.digitsSplit().pool, M = max || 30;
    if (r === 0) { const per = new Array(10).fill(0), rows = data.labelled.slice().sort((a, b) => P.y[a] - P.y[b] || a - b).filter((i) => per[P.y[i]]++ < 3); return { rows, nWrong: 0, nRight: data.labelled.length, shownWrong: 0 }; }
    const wrong = [], right = []; for (let i = 0; i < P.n; i++) if (data.iter[i] === r) (data.label[i] === P.y[i] ? right : wrong).push(i);
    const w = wrong.slice(0, 12), need = M - w.length, stride = Math.max(1, Math.floor(right.length / Math.max(1, need))), picks = []; for (let i = 0; i < right.length && picks.length < need; i += stride) picks.push(right[i]);
    return { rows: w.concat(picks), nWrong: wrong.length, nRight: right.length, shownWrong: w.length };
  }
  const API = { NAMES, DEFAULT, DECK, CS, deckToy, freshToy, bounds, startRun, advance, runAll, summary, classPinned, classTrainer, classFromTrainer, classCounts, poolCounts, gridRows };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('semi-supervised/self-training-steps');
  const h = UI.h, f2 = (v) => (+v).toFixed(2), pct1 = (v) => SSL.pct(v, 1);
  const st = { view: 'toy', toy: deckToy(), C: DEFAULT.C, th: DEFAULT.th, run: null, hover: -1, cls: { data: null, r: 0, pinned: null, busy: false }, timer: 0 };
  st.run = startRun(st.toy, st.C, st.th); st.cls.pinned = classPinned(); st.cls.data = st.cls.pinned;

  document.head.append(h('style', { text: '.sts .sts-two{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(320px,1fr))}.sts .sts-two>*{min-width:0}.sts .sts-line{margin:8px 6px 0;min-height:2.6em}.sts .sts-hint{margin:6px 6px 0}.sts .sts-ctl{margin:4px 6px 0}.sts .btns{margin:6px 6px 2px}.sts [hidden]{display:none!important}.sts table.t td small{display:block;color:var(--muted);font-size:11.5px;font-weight:500}.sts .sts-src{margin:2px 6px 8px}.sts .sts-prog{margin:8px 6px 0}.sts .legendrow{margin:4px 0 0}.sts .sts-kv{display:flex;flex-wrap:wrap;gap:6px 18px;margin:6px 6px 0;font-size:14px;color:var(--ink2)}.sts .sts-kv b{color:var(--ink);font-variant-numeric:tabular-nums}' }));
  stage.classList.add('sts'); side.classList.add('sts');

  /* ----- side: predict first ----- */
  const pre = runAll(deckToy(), DEFAULT.C, DEFAULT.th), pre1 = pre.rec[0], preSum = summary(pre);
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'The toy has 150 points and you labelled only 6 of them by hand. The model is a logistic regression with C = 1 and the confidence threshold is 0.80: it labels every unlabelled point it is more than 80% sure about. You press <b>Step</b> once. <b>About how many of the 144 unlabelled points get a pseudo-label in round 1?</b>',
    options: ['About 10', 'About 70', 'About 100', 'All 144'], answer: 2, reveal: '',
    onReveal() {
      box.querySelector('.reveal').innerHTML = '<b>About 100: ' + pre1.nSelected + ' of 144.</b> They are the points far from the boundary, and all ' + pre1.correct + ' are right. The other ' + (144 - pre1.nSelected) + ' sit in the unsure band between the two dotted lines. Press <b>Step</b> three more times: round 2 adds ' + pre.rec[1].nSelected + ', round 3 adds ' + pre.rec[2].nSelected + ', round 4 adds ' + pre.rec[3].nSelected + ' and the run stops with ' + preSum.pseudo + ' pseudo-labels, ' + preSum.wrong + ' of them wrong. The count grows, then stalls: the points left are the ones the model is never sure about.';
    },
  });

  /* ----- stage: controls ----- */
  const ctl = UI.panel(stage, 'Controls');
  const tabSeg = UI.seg(ctl, { label: 'What to run', value: 'toy', options: [{ value: 'toy', label: 'Toy: 2-D points' }, { value: 'class', label: 'Class run: digits' }], onChange(v) { setView(v); } });
  const row = h('div', { class: 'ctlrow' }); ctl.append(row);
  const thS = UI.slider(row, { label: 'Confidence threshold', min: 0.5, max: 0.99, step: 0.01, value: st.th, fmt: (v) => f2(v), help: 'A point gets a pseudo-label only if the model gives its best class <b>more than</b> this probability. Changing it starts the run again.', onInput(v) { st.th = +(+v).toFixed(2); onSettings(); } });
  const cSeg = UI.seg(row, { label: 'Base model C (how sure it dares to be)', value: st.C, options: CS.map((c) => ({ value: c, label: String(c) })), help: 'C is the strength setting of the logistic regression. A small C keeps it cautious (probabilities near 0.5), a large C lets it be confident.', onChange(v) { st.C = +v; onSettings(); } });
  const B = UI.buttons(ctl, [
    { id: 'step', label: 'Step', primary: true, title: 'One round: fit, label the sure points, add them', onClick() { stopAuto(); doStep(); } },
    { id: 'run', label: 'Run to the end', onClick() { runToEnd(); } },
    { id: 'reset', label: 'Reset', onClick() { stopAuto(); resetView(); } },
    { id: 'newtoy', label: 'New toy', title: 'A fresh toy of the same recipe with 3 new labels per blob', onClick() { stopAuto(); newToy(); } },
    { id: 'deck', label: 'Slide 8 setting', title: 'The deck toy with C = 10 and threshold 0.90', onClick() { stopAuto(); useDeck(); } }]);
  const hint = UI.note(ctl, ''); hint.classList.add('sts-hint'); hint.setAttribute('aria-live', 'polite');

  /* ----- stage: toy view ----- */
  const toyView = h('div', { style: { display: 'flex', flexDirection: 'column', gap: '14px' } }); stage.append(toyView);
  const toyCard = UI.plotCard(toyView, 'Self-training on 150 points (TOY made by us)', { equal: true, hover: true, aspectFn: (w) => (w < 520 ? 1.15 : 1.5), margin: { l: 38, r: 12, t: 12, b: 36 }, label: 'Self-training toy' },
    SSL.NOTE_TOY + ' The dashed line is the model\'s boundary (probability 0.5). The dotted lines are where its probability reaches the threshold: a point outside them is sure enough to get a pseudo-label. Hover or tap a point to inspect it.');
  const toyLegend = h('div', { class: 'legendrow' }); toyCard.plot.host.after(toyLegend);
  SSL.statusLegend(toyLegend, { pseudo: true, wrong: true, guess: true }); SSL.classLegend(toyLegend, 2, ['class A (circle)', 'class B (triangle)']);
  const toyLine = h('p', { class: 'note callout sts-line', 'aria-live': 'polite' }); toyCard.plot.host.parentNode.insertBefore(toyLine, toyCard.cap);
  const inspect = h('p', { class: 'note sts-line', 'aria-live': 'polite', text: 'Inspect a point: hover over it or tap it.' }); toyCard.plot.host.parentNode.insertBefore(inspect, toyCard.cap);
  const toyTblCard = UI.panel(toyView, 'Round by round');
  const toyTbl = SSL.table(toyTblCard, { caption: 'Self-training on the toy, round by round: new pseudo-labels, how many are right, the model accuracy' });
  const toyNote = UI.note(toyTblCard, ''); toyNote.style.margin = '8px 6px 0';

  /* ----- stage: class view ----- */
  const clsView = h('div', { style: { display: 'flex', flexDirection: 'column', gap: '14px' }, hidden: true }); stage.append(clsView);
  const clsTop = UI.panel(clsView, 'The class run on the digits');
  const clsSrc = h('p', { class: 'note callout sts-src' }); clsTop.append(clsSrc);
  const clsBtns = UI.buttons(clsTop, [
    { id: 'live', label: 'Run it live with these settings (about 1 second)', onClick() { startLive(); } },
    { id: 'back', label: 'Back to the class run', onClick() { backToClass(); } }]);
  const prog = UI.progress(clsTop); prog.set(0); const progBox = clsTop.lastElementChild; progBox.classList.add('sts-prog'); progBox.style.display = 'none';
  const clsKv = h('div', { class: 'sts-kv', 'aria-live': 'polite' }); clsTop.append(clsKv);
  const clsNote = UI.note(clsTop, SSL.NOTE_DIGITS + ' The class run is draw 27 of the 30 random draws of 5 labelled images per digit (the draw closest to the mean). C = 10 and threshold 0.8 were chosen after looking at sweeps on the test set, so the gain is optimistic. Over the 30 draws: 85.9% to 90.7%, better in 30 of 30.'); clsNote.style.margin = '8px 6px 0';
  const clsTwo = h('div', { class: 'sts-two' }); clsView.append(clsTwo);
  const bars = SSL.classBars(clsTwo, { title: 'Pseudo-labels per digit so far', K: 10 });
  const gridCard = UI.panel(clsTwo, 'Images that got a pseudo-label in this round');
  const grid = SSL.digitGrid(gridCard, { size: 44, maxRows: 4, label: 'Digit images that got a pseudo-label in this round' });
  const gridNote = UI.note(gridCard, ''); gridNote.style.margin = '6px 6px 0';
  SSL.statusLegend(gridCard, { pseudo: true, wrong: true });
  const clsTblCard = UI.panel(clsView, 'Round by round');
  const clsTbl = SSL.table(clsTblCard, { caption: 'Self-training on the digits, round by round: new pseudo-labels, how many are right, the test accuracy' });
  const curveCard = UI.plotCard(clsView, 'Test accuracy after each round', { aspectFn: (w) => (w < 520 ? 1.25 : 2.3), margin: { l: 52, r: 16, t: 16, b: 42 }, label: 'Test accuracy of the digits model after each round of self-training' },
    'The model that has seen the pseudo-labels of the first r rounds, scored on the 540 test images (never used for fitting). Round 0 is the 50 labels alone.');
  const curveLegend = h('div'); curveCard.plot.host.after(curveLegend);

  /* ----- side: readouts ----- */
  const rdToy = UI.panel(side, 'Readouts: the toy');
  const RT = UI.read(rdToy, [{ id: 'round', label: 'Round (0 = only your labels)' }, { id: 'hand', label: 'Labelled by hand' }, { id: 'pseudo', label: 'Pseudo-labelled so far' }, { id: 'unl', label: 'Still unlabelled' }, { id: 'pacc', label: 'Pseudo-label accuracy', title: 'The page knows the true classes of the toy; the model does not' },
    { id: 'acc', label: 'Model accuracy, all 150 points' }, { id: 'sup', label: 'Supervised only (6 labels)' }, { id: 'stop', label: 'Stopped because' }]);
  const rdCls = UI.panel(side, 'Readouts: the digits'); rdCls.hidden = true;
  const RC = UI.read(rdCls, [{ id: 'round', label: 'Round (0 = only the 50 labels)' }, { id: 'hand', label: 'Labelled by hand' }, { id: 'pseudo', label: 'Pseudo-labelled so far' }, { id: 'unl', label: 'Still unlabelled' }, { id: 'pacc', label: 'Pseudo-label accuracy' },
    { id: 'acc', label: 'Test accuracy (540 images)' }, { id: 'sup', label: 'Supervised only (50 labels)' }, { id: 'stop', label: 'Stopped because' }]);
  const sideNote = UI.note(side, 'Self-training is a loop: <b>fit</b> on the labelled points, <b>predict</b> the unlabelled ones, <b>keep</b> the predictions above the threshold as pseudo-labels, <b>add</b> them and repeat. A pseudo-label is a label the model gave itself, not a person. It stops when a round adds nothing.');

  /* ---------- state changes ---------- */
  function stopAuto() { if (st.timer) { clearTimeout(st.timer); st.timer = 0; } }
  function auto(stepFn, ms) { stopAuto(); const tick = () => { st.timer = 0; const more = stepFn(); render(); if (more) st.timer = setTimeout(tick, UI.reduced ? 0 : ms); }; tick(); }
  function setView(v) { stopAuto(); st.view = v; tabSeg.set(v); render(); }
  function restartToy() { st.run = startRun(st.toy, st.C, st.th); st.hover = -1; inspect.textContent = 'Inspect a point: hover over it or tap it.'; }
  function onSettings() {
    stopAuto();
    if (st.view === 'toy') { restartToy(); hint.textContent = ''; } else hint.textContent = st.cls.data.source === 'class' ? 'The class run keeps C = 10 and threshold 0.80. Press "Run it live with these settings" to use C = ' + st.C + ' and threshold ' + f2(st.th) + '.' : 'The settings changed. Press "Run it live with these settings" to run again with them.';
    render();
  }
  function resetView() { if (st.view === 'toy') { restartToy(); hint.textContent = ''; } else { st.cls.r = 0; } render(); }
  function doStep() {
    if (st.view === 'toy') { if (!st.run.done) advance(st.run); }
    else if (!st.cls.busy && st.cls.r < st.cls.data.rounds.length) st.cls.r++;
    render();
  }
  function runToEnd() {
    if (st.view === 'toy') { if (st.run.done) { restartToy(); } auto(() => { advance(st.run); return !st.run.done; }, 420); }
    else { if (st.cls.r >= st.cls.data.rounds.length) st.cls.r = 0; auto(() => { st.cls.r++; return st.cls.r < st.cls.data.rounds.length; }, 520); }
  }
  function newToy() { st.toy = freshToy(st.toy.kind === 'fresh' ? st.toy.draw + 1 : 1); restartToy(); hint.textContent = ''; render(); }
  function useDeck() {
    st.toy = deckToy(); st.C = DECK.C; st.th = DECK.th; cSeg.set(st.C); thS.set(st.th); restartToy(); setViewQuiet('toy');
    const r = runAll(deckToy(), DECK.C, DECK.th), T = ML.toys12().selftrain, at = (k) => (k === 0 ? r.toy.labelled.length : r.toy.labelled.length + r.rec[k - 1].cumPseudo), ks = T.rounds_in_deck.map((q) => q.round);
    hint.textContent = 'The deck toy with C = 10 and threshold 0.90. Labelled after rounds ' + ks.join(', ') + ': slide ' + T.rounds_in_deck.map((q) => q.labelled).join(', ') + ' (scikit-learn, default tolerance), this page ' + ks.map(at).join(', ') + ' (exact fit), and it ends at ' + at(r.rec.length - 1) + '.';
    render();
  }
  function setViewQuiet(v) { st.view = v; tabSeg.set(v); }
  function backToClass() { st.cls.data = st.cls.pinned; st.cls.r = 0; hint.textContent = ''; render(); }

  /* the fresh run on the digits: one round per animation frame, with a progress bar */
  function startLive() {
    if (st.cls.busy) return; stopAuto(); st.cls.busy = true; progBox.style.display = ''; prog.set(0); const C = st.C, th = st.th, tr = classTrainer(C, th); let rounds = 0; render();
    const frame = () => {
      let rec = null; try { rec = tr.step(); } catch (e) { console.error(e); }
      if (rec) { rounds++; prog.set(rounds / 10); requestAnimationFrame(frame); return; }
      st.cls.data = classFromTrainer(tr, C, th); st.cls.r = st.cls.data.rounds.length; st.cls.busy = false; progBox.style.display = 'none'; hint.textContent = ''; render();
    };
    requestAnimationFrame(frame);
  }

  /* ---------- drawing the toy ---------- */
  function statusArrays() {
    const run = st.run, tr = run.tr, n = run.toy.X.length, status = new Array(n), label = new Array(n);
    for (let i = 0; i < n; i++) { const it = tr.labeledIter[i]; status[i] = it === 0 ? 1 : it > 0 ? 2 : 0; label[i] = tr.label[i]; }
    return { status, label };
  }
  toyCard.plot.draw = (p) => {
    const run = st.run, toy = run.toy, X = toy.X, bd = bounds(X), sa = statusArrays(), mdl = run.model, th = run.th;
    p.xlim = bd.x.slice(); p.ylim = bd.y.slice(); p._layout();
    const prob = (x, y) => mdl.proba([x, y])[1];
    SSL.boundary(p, prob, { nx: 80, ny: 60, strength: 0.28 });
    const f = p.field(prob, 80, 60); p.contour(f, th, { color: p.col.c[1], w: 2, dash: [2, 4] }); p.contour(f, 1 - th, { color: p.col.c[0], w: 2, dash: [2, 4] });
    const guess = mdl.predict(X), last = run.rec.length ? Array.from(run.rec[run.rec.length - 1].selected) : [];
    SSL.scatter(p, X, { status: sa.status, label: sa.label, truth: toy.truth, guess, xlim: bd.x, ylim: bd.y, halo: last, ring: st.hover >= 0 ? [st.hover] : null, r: 4.6, xlabel: 'feature 1', ylabel: 'feature 2' });
  };
  const nearestPoint = (e) => SSL.nearest(toyCard.plot, st.run.toy.X, st.run.toy.X.map((_, i) => i), e.px, e.py, 16);
  function inspectText(i) {
    const run = st.run, p = run.model.proba(run.toy.X[i]), k = p[1] >= p[0] ? 1 : 0, it = run.tr.labeledIter[i], truth = run.toy.truth[i], th = run.th;
    const head = '<b>Point ' + i + '</b> (true class ' + NAMES[truth] + ': the page knows it, the model does not). ';
    if (it === 0) return head + 'You labelled it by hand as class ' + NAMES[truth] + '.';
    if (it > 0) { const lab = run.tr.label[i]; return head + 'It got the pseudo-label ' + NAMES[lab] + ' in round ' + it + ', and that label is <b>' + (lab === truth ? 'right' : 'wrong') + '</b>.'; }
    return head + 'Unlabelled. The model gives class ' + NAMES[k] + ' a probability of <b>' + f2(p[k]) + '</b>' + (run.done ? '. The run is over, so it stays unlabelled.' : p[k] > th ? ', which is above ' + f2(th) + ': it gets a pseudo-label in the next round' + (k === truth ? ' (and it would be right).' : ' (and it would be wrong).') : ', which is not above ' + f2(th) + ': it stays unlabelled for now.');
  }
  toyCard.plot.on('hover', (e) => { const i = nearestPoint(e); if (i !== st.hover) { st.hover = i; if (i >= 0) inspect.innerHTML = inspectText(i); toyCard.plot.redraw(); } });
  toyCard.plot.on('leave', () => { if (st.hover >= 0) { st.hover = -1; toyCard.plot.redraw(); } });
  toyCard.plot.on('down', (e) => { const i = nearestPoint(e); if (i >= 0) { st.hover = i; inspect.innerHTML = inspectText(i); toyCard.plot.redraw(); } return false; });

  /* ---------- drawing the class-run curve ---------- */
  curveCard.plot.draw = (p) => {
    const d = st.cls.data, series = [{ label: d.source === 'class' ? 'class run (scikit-learn)' : 'fresh run (C ' + d.C + ', threshold ' + f2(d.th) + ')', x: d.accAfter.map((_, i) => i), mean: d.accAfter, k: 0 }];
    if (d.source === 'fresh') { const q = st.cls.pinned; series.push({ label: 'class run (scikit-learn)', x: q.accAfter.map((_, i) => i), mean: q.accAfter, k: 1, dash: [6, 4], markers: false }); }
    const all = series.flatMap((s) => s.mean), lo = Math.floor((Math.min.apply(null, all) - 0.01) * 50) / 50, hi = Math.ceil((Math.max.apply(null, all) + 0.01) * 50) / 50;
    SSL.curves(p, series, { xlabel: 'round', ylabel: 'test accuracy', ylim: [Math.max(0, lo), Math.min(1, hi)], xlim: [0, Math.max(10, d.rounds.length)], xticks: d.rounds.length > 12 ? undefined : Array.from({ length: Math.max(10, d.rounds.length) + 1 }, (_, i) => i), hlines: [{ y: d.supAcc, label: 'supervised only ' + pct1(d.supAcc) }], vline: { x: st.cls.r } });
    curveLegend.textContent = ''; SSL.curveLegend(curveLegend, series);
  };

  /* ---------- the rest of the screen ---------- */
  const reasonText = { all_labeled: 'every point has a label', no_change: 'a round added nothing', max_iter: 'it reached the limit of 10 rounds' };
  function renderToy() {
    const run = st.run, s = summary(run), rec = run.rec, th = f2(run.th), n = s.n;
    RT.set('round', String(s.round)); RT.set('hand', String(s.byHand)); RT.set('pseudo', s.pseudo ? SSL.n(s.pseudo) + ' (' + s.right + ' right, ' + s.wrong + ' wrong)' : '0'); RT.set('unl', SSL.n(s.unlabelled) + ' of ' + n);
    RT.set('pacc', s.pseudo ? pct1(s.pseudoAcc) : 'n/a', s.pseudo ? (s.wrong === 0 ? 'good' : s.pseudoAcc < 0.9 ? 'bad' : '') : ''); RT.set('acc', pct1(s.acc)); RT.set('sup', pct1(s.supAcc)); RT.set('stop', run.done ? reasonText[run.reason] : 'not yet');
    toyLine.innerHTML = s.round === 0 ? '<b>Round 0.</b> Only your ' + s.byHand + ' labels. The model fitted on them is shown: its dotted lines are the edges of the "sure" zone (threshold ' + th + '). Press <b>Step</b> to label every point outside them.'
      : '<b>Round ' + s.round + ' (threshold ' + th + ').</b> ' + (rec[s.round - 1].nSelected ? 'The model added <b>' + rec[s.round - 1].nSelected + '</b> pseudo-labels' + (rec[s.round - 1].correct === rec[s.round - 1].nSelected ? ', all right' : ' (' + rec[s.round - 1].correct + ' right, ' + (rec[s.round - 1].nSelected - rec[s.round - 1].correct) + ' wrong)') + ' (yellow halos). ' : '<b>Nothing</b> was above ' + th + ' this round. ')
        + SSL.n(s.byHand + s.pseudo) + ' of ' + n + ' points are labelled. ' + (run.done ? '<b>Stopped: ' + reasonText[run.reason] + '.</b>' : 'Press Step again.');
    const head = ['Round', 'New pseudo-labels', 'Right', 'Wrong', 'Pseudo-labelled so far', 'Pseudo-label accuracy so far', 'Model accuracy'], rows = [[{ text: '0', strong: true }, { html: 'only your ' + s.byHand + ' labels' }, '', '', '0', '', pct1(run.acc[0])]];
    rec.forEach((q, i) => rows.push([{ text: String(q.round), strong: true }, { html: String(q.nSelected) + '<small>A ' + q.perClass[0] + ', B ' + q.perClass[1] + '</small>' }, String(q.correct), { text: String(q.nSelected - q.correct), cls: q.nSelected - q.correct > 0 ? 'bad' : '' }, String(q.cumPseudo), q.cumPseudo ? pct1(q.cumAccuracy) : '', pct1(run.acc[i + 1])]));
    toyTbl.set(head, rows, { selected: rec.length });
    const first = run.toy.kind === 'deck' ? 'the deck toy' : 'fresh toy ' + run.toy.draw;
    toyNote.innerHTML = '<b>' + first + ', C = ' + run.C + ', threshold ' + th + '.</b> ' + (s.round === 0 ? 'The table fills in as you press Step.' : 'The first model is right on ' + pct1(s.supAcc) + ' of the points and the model after ' + s.round + ' round' + (s.round === 1 ? '' : 's') + ' on ' + pct1(s.acc) + ': on this toy self-training mainly adds labels, it does not move the accuracy much. ')
      + (run.toy.kind === 'fresh' ? 'Over 100 fresh toys (C = 1, threshold 0.80) the accuracy changed by between −5 and +11 points, half of them by between 0 and +2 (a fresh run: your toy will differ).' : 'The page knows every true class, so the pseudo-label accuracy is exact; a real project does not.');
    toyCard.plot.setLabel('Self-training toy, round ' + s.round + ': ' + (s.byHand + s.pseudo) + ' of ' + n + ' points labelled, ' + s.pseudo + ' pseudo-labels, ' + s.wrong + ' wrong. Model accuracy ' + pct1(s.acc) + '.');
    toyCard.plot.redraw();
  }
  function renderClass() {
    const c = st.cls, d = c.data, r = c.r, N = d.rounds.length, P = ML.digitsSplit().pool, cnt = classCounts(d, r), pool = P.n, share = cnt.n / pool;
    clsSrc.innerHTML = d.source === 'class' ? '<b>Showing the class run</b> (scikit-learn 1.9.1, draw 27, C = 10, threshold 0.8, at most 10 rounds). It is a replay: Step, Run to the end and Reset move through its rounds.'
      : '<b>Showing a fresh run</b> (JavaScript, same 50 labelled images, C = ' + d.C + ', threshold ' + f2(d.th) + ', at most 10 rounds). The logistic regression here is fitted to its exact optimum; scikit-learn stops its optimiser early, so a fresh run can differ from the class run by tenths of a point and a few pseudo-labels per round. That is not a better method, just a different stopping point.';
    clsBtns.live.disabled = c.busy; clsBtns.back.style.display = d.source === 'fresh' ? '' : 'none';
    const lastAcc = d.accAfter[r], pa = cnt.n ? cnt.right / cnt.n : NaN;
    RC.set('round', String(r)); RC.set('hand', '50'); RC.set('pseudo', cnt.n ? SSL.n(cnt.n) + ' (' + SSL.pct(share, 1) + ' of the pool)' : '0'); RC.set('unl', SSL.n(pool - 50 - cnt.n) + ' of ' + SSL.n(pool - 50));
    RC.set('pacc', cnt.n ? pct1(pa) : 'n/a'); RC.set('acc', pct1(lastAcc)); RC.set('sup', pct1(d.supAcc)); RC.set('stop', r >= N ? (reasonText[d.reason] || d.reason) : 'not yet');
    clsKv.innerHTML = '<span>Round <b>' + r + '</b> of ' + N + '</span><span>pseudo-labels <b>' + SSL.n(cnt.n) + '</b> (' + cnt.right + ' right, ' + cnt.wrong + ' wrong)</span><span>test accuracy <b>' + pct1(lastAcc) + '</b> against <b>' + pct1(d.supAcc) + '</b> with the 50 labels alone</span>';
    bars.set(cnt.perDigit, { of: poolCounts(), note: r === 0 ? 'Round 0: no pseudo-labels yet. Each digit has about 125 images in the pool, 5 of them labelled.' : 'Bars show pseudo-labels by the digit the model gave, out of all images of that digit in the pool (5 per digit are labelled by hand).' });
    const g = gridRows(d, r, 28);
    if (r === 0) { grid.set(SSL.digitItems(g.rows, { labelled: new Set(d.labelled) })); gridNote.innerHTML = 'Round 0: <b>some of the 50 images labelled by hand</b> (stars, three per digit). Press Step to see the images the model labels in round 1.'; gridCard.querySelector('h3').textContent = 'The labelled images'; }
    else { grid.set(SSL.digitItems(g.rows, { labelled: new Set(d.labelled), pseudo: d.label })); gridCard.querySelector('h3').textContent = 'Images that got a pseudo-label in round ' + r;
      gridNote.innerHTML = g.nRight + g.nWrong === 0 ? 'Round ' + r + ' added <b>no</b> pseudo-label: nothing was above ' + f2(d.th) + '.' : 'Round ' + r + ' labelled <b>' + (g.nRight + g.nWrong) + '</b> images; <b>' + g.nWrong + '</b> are wrong (red). Shown: ' + (g.shownWrong < g.nWrong ? g.shownWrong + ' of the wrong ones' : 'all the wrong ones') + ' first, then a spread of the right ones. The corner shows the label the model gave.'; }
    const head = ['Round', 'New pseudo-labels', 'Right', 'Wrong', 'Pseudo-label accuracy (this round)', 'Pseudo-labelled so far', 'Test accuracy after the round'], rows = [[{ text: '0', strong: true }, { html: 'the 50 labels' }, '', '', '', '0', pct1(d.accAfter[0])]];
    let cum = 0; d.rounds.slice(0, r).forEach((q, i) => { cum += q.nNew; rows.push([{ text: String(q.round), strong: true }, SSL.n(q.nNew), SSL.n(q.right), { text: String(q.nNew - q.right), cls: q.nNew - q.right > 0 ? 'warn' : '' }, q.nNew ? pct1(q.right / q.nNew) : '', SSL.n(cum) + ' (' + SSL.pct(cum / pool, 1) + ')', pct1(d.accAfter[i + 1])]); });
    clsTbl.set(head, rows, { selected: r });
    if (c.busy) clsNote.innerHTML = 'Running the digits live: one round at a time, about 1 second in all.';
    else if (r >= N) { const never = pool - 50 - cnt.n; clsNote.innerHTML = '<b>End of the run.</b> ' + SSL.n(cnt.n) + ' pseudo-labels (' + SSL.pct(share, 1) + ' of the pool), ' + pct1(pa) + ' of them right; test accuracy <b>' + pct1(d.finalAcc) + '</b> against <b>' + pct1(d.supAcc) + '</b> for the 50 labels alone. ' + never + ' images never got a label. ' + (d.source === 'class' ? 'Over the 30 random draws the average is 85.9% to 90.7%, better in 30 of 30 draws. These settings were chosen after looking at test-set sweeps, so the gain is optimistic.' : 'This is one fresh run on one draw of labels, not an average.'); }
    else clsNote.innerHTML = SSL.NOTE_DIGITS + ' Round ' + r + ' of ' + N + '. Press Step for the next round.';
    curveCard.plot.setLabel('Test accuracy after each round of self-training on the digits: ' + d.accAfter.slice(0, r + 1).map((v, i) => 'round ' + i + ' ' + pct1(v)).join(', '));
    curveCard.plot.redraw();
  }
  function render() {
    const toy = st.view === 'toy';
    toyView.hidden = !toy; clsView.hidden = toy; rdToy.hidden = !toy; rdCls.hidden = toy;
    const over = toy ? st.run.done : st.cls.r >= st.cls.data.rounds.length;
    B.step.disabled = over || st.cls.busy; B.newtoy.style.display = toy ? '' : 'none'; B.deck.style.display = toy ? '' : 'none'; B.run.textContent = over ? 'Run again' : 'Run to the end'; B.run.disabled = st.cls.busy; B.reset.disabled = st.cls.busy;
    if (toy) renderToy(); else renderClass();
  }
  window.addEventListener('themechange', () => render());
  render();
})();
