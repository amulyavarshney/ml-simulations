/* Confirmation bias in self-training (Session 12). Four parts:
 *  1. DIGITS, threshold x base model: the class numbers of scikit-learn 1.9.1 (assets/data/pinned12.js, findings12.json: self_training_sweep, mean of 30 random draws of 5 labelled images per digit, at most 10 rounds). Nothing is refitted.
 *  2. DIGITS, per digit, C = 1 at threshold 0.8 (the only setting with per-digit numbers in the class files): pseudo-labels per run by digit and the test accuracy of every digit before and after.
 *  3. A LIVE TOY MADE BY US: three blobs, the middle one overlaps the other two, 3 labelled points per blob, 60 pool points per blob, 150 held-out points per blob. A fresh run (JavaScript random numbers);
 *     the ranges quoted next to it were measured over draws 1 to 100 with the functions of this file (TOY_RANGES; regenerate them if the toy recipe changes).
 *  4. The three habits.
 * The logic part (before the line "the page") runs in Node: global.window = {}, global.ML = require('assets/ml-semisup.js'), require('semi-supervised/confirmation-bias/sim.js'). */
(function () {
  'use strict';

  /* ---------- logic without the page ---------- */
/* LOGIC part of confirmation-bias (kept identical to the top of sim.js) */
  const NAMES = ['A: left blob', 'B: right blob', 'C: middle blob'];
  const THS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], CS = [1, 10];
  const DEFAULT = { C: 1, th: 0.8, digit: 8 };
  const TOYD = { n: [60, 60, 60], centres: [[-2.5, 0], [2.5, 0], [0, 0.4]], sd: 1.0, per: 3, nTest: 150, offset: 96 };
  const KEY = { 1: 'LogisticRegression C=1 (default)', 10: 'LogisticRegression C=10' };
  /** the pinned sweep (30 draws, scikit-learn 1.9.1) for one C and threshold */
  function sweepAt(C, th) {
    const r = ML.pinned12().findings.self_training_sweep[KEY[C]][String(th)];
    return { C, th, sup: r.supervised.mean, supSd: r.supervised.sd, st: r.self_training.mean, stSd: r.self_training.sd, gain: r.gain_points, wins: r.wins, losses: r.losses, ties: 30 - r.wins - r.losses, share: r.share_pseudo_labelled, pseudoAcc: r.pseudo_label_accuracy, rounds: r.mean_rounds };
  }
  /** pinned per-digit numbers for C = 1 at threshold 0.8 */
  function digitRows() {
    const d = ML.pinned12().findings['self_training_per_digit_C1_thr0.8'];
    return d.pseudo_labels_per_run_by_predicted_digit.map((v, k) => ({ digit: k, pseudo: v, pool: d.digits_in_the_pool[k], share: v / d.digits_in_the_pool[k], sup: d.test_accuracy_supervised[k], st: d.test_accuracy_self_training[k], change: 100 * (d.test_accuracy_self_training[k] - d.test_accuracy_supervised[k]) }));
  }
  /** the live toy: three blobs, the middle one overlaps both; draw = 1, 2, 3, ...; held-out points from their own recipe seed */
  function toyDraw(draw) {
    const s = TOYD.offset + draw, pool = ML.makeBlobs({ n: TOYD.n, centres: TOYD.centres, sd: TOYD.sd, seed: 100 + s }), test = ML.makeBlobs({ n: [TOYD.nTest, TOYD.nTest, TOYD.nTest], centres: TOYD.centres, sd: TOYD.sd, seed: 5000 + s }), rows = ML.labelledDraw(pool.y, TOYD.per, { seed: 300 + s });
    return { draw, X: pool.X, truth: pool.y, labelled: rows, tX: test.X, tY: test.y };
  }
  const labelledRows = (label) => { const r = []; for (let i = 0; i < label.length; i++) if (label[i] !== -1) r.push(i); return r; };
  function startRun(toy, C, th) {
    const n = toy.X.length, y = new Array(n).fill(-1); toy.labelled.forEach((i) => (y[i] = toy.truth[i]));
    const tr = ML.selfTrainer(toy.X, y, { C, threshold: th, maxIter: Infinity, truth: toy.truth }), sup = ML.lrFit(toy.X, y, { C, rows: toy.labelled });
    return { toy, C, th, tr, rec: [], sup, model: sup, done: false, reason: null };
  }
  function advance(run) {
    if (run.done) return null;
    const rec = run.tr.step(); if (!rec) { run.done = true; run.reason = 'all_labeled'; return null; }
    run.rec.push(rec);
    if (rec.nSelected > 0) run.model = ML.lrFit(run.toy.X, run.tr.label, { C: run.C, rows: labelledRows(run.tr.label) });
    if (run.tr.done) { run.done = true; run.reason = run.tr.nLabelled() === run.toy.X.length ? 'all_labeled' : 'no_change'; }
    return rec;
  }
  function runAll(toy, C, th) { const run = startRun(toy, C, th); while (advance(run)); return run; }
  /** numbers of a run so far: pseudo-labels per class (right and wrong), held-out accuracy and recall of the supervised start model and of the current model */
  function stats(run) {
    const tr = run.tr, T = run.toy, K = 3, pseudo = [0, 0, 0], right = [0, 0, 0], X = T.tX, Y = T.tY;
    for (let i = 0; i < T.X.length; i++) if (tr.labeledIter[i] > 0) { const k = tr.label[i]; pseudo[k]++; if (k === T.truth[i]) right[k]++; }
    const called = (mdl) => { const c = [0, 0, 0], p = mdl.predict(X); for (let i = 0; i < Y.length; i++) if (Y[i] === 2) c[p[i]]++; return c; };
    const ps = ML.perClassAccuracy(Y, run.sup.predict(X), K).acc, pn = ML.perClassAccuracy(Y, run.model.predict(X), K).acc, supAcc = run.sup.score(X, Y), acc = run.model.score(X, Y), nPseudo = pseudo[0] + pseudo[1] + pseudo[2], nRight = right[0] + right[1] + right[2];
    return { round: run.rec.length, pseudo, right, wrong: pseudo.map((v, k) => v - right[k]), nPseudo, nRight, pseudoAcc: nPseudo ? nRight / nPseudo : NaN, supAcc, acc, dAcc: 100 * (acc - supAcc), supRecall: ps, recall: pn, supCalled: called(run.sup), called: called(run.model), dRecall: pn.map((v, k) => 100 * (v - ps[k])), unlabelled: T.X.length - tr.nLabelled(), done: run.done, reason: run.reason };
  }
  /** measured over fresh draws 1 to 100 of the toy with this file's functions (Node): [mean change in held-out accuracy (points), 10th and 90th percentile of the change, draws that got worse, draws that got better,
   *  supervised accuracy %, self-training accuracy %, middle-blob recall before %, after %, draws in which that recall fell, mean pseudo-labels the middle blob got, draws in which it got none, mean pseudo-labels in all] */
  const TOY_RANGES = {
    '1|0.5': [-1, -3.6, 1.1, 64, 31, 79.9, 78.8, 67, 63, 68, 50.8, 0, 171],
    '1|0.6': [-3.6, -9.6, 1.6, 74, 25, 79.9, 76.2, 67, 52, 86, 39.8, 4, 164],
    '1|0.7': [-7.4, -17.1, 0, 88, 10, 79.9, 72.4, 67, 35, 93, 24.7, 17, 154],
    '1|0.8': [-10.2, -18.9, -2, 94, 5, 79.9, 69.7, 67, 22, 98, 12.1, 30, 140],
    '1|0.9': [-10.2, -16.9, -3.3, 94, 5, 79.9, 69.7, 67, 20, 99, 3.9, 60, 107],
    '1|0.95': [-5.2, -10.2, 0, 88, 9, 79.9, 74.7, 67, 43, 98, 1.1, 79, 53],
    '10|0.5': [-0.1, -1.1, 1.1, 47, 40, 79.1, 79.1, 70, 69, 49, 56.7, 0, 171],
    '10|0.6': [-0.4, -2.4, 1.6, 55, 39, 79.1, 78.8, 70, 69, 60, 55.4, 0, 169],
    '10|0.7': [-0.6, -3.8, 2, 59, 39, 79.1, 78.6, 70, 67, 60, 51.6, 0, 163],
    '10|0.8': [-1.1, -4.4, 2, 59, 36, 79.1, 78.1, 70, 65, 70, 45.5, 0, 154],
    '10|0.9': [-2, -6.9, 1.6, 67, 26, 79.1, 77.1, 70, 61, 78, 35.6, 5, 137],
    '10|0.95': [-3.1, -7.1, 1.1, 80, 18, 79.1, 76.1, 70, 57, 84, 22.7, 16, 114]

  };
  const rangeAt = (C, th) => { const a = TOY_RANGES[C + '|' + th]; return a && { mean: a[0], q10: a[1], q90: a[2], worse: a[3], better: a[4], sup: a[5], st: a[6], recBefore: a[7], recAfter: a[8], recFalls: a[9], pcMean: a[10], pcZero: a[11], total: a[12] }; };
  const API = { NAMES, THS, CS, DEFAULT, TOYD, TOY_RANGES, sweepAt, digitRows, toyDraw, startRun, advance, runAll, stats, rangeAt };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('semi-supervised/confirmation-bias');
  const h = UI.h, f2 = (v) => (+v).toFixed(2), pct1 = (v) => SSL.pct(v, 1), pct0 = (v) => SSL.pct(v, 0);
  const sgn = (v, d) => (v > 0.0005 ? '+' : v < -0.0005 ? '−' : '') + Math.abs(v).toFixed(d == null ? 1 : d), pts = (v, d) => sgn(v, d) + ' points';
  const st = { C: DEFAULT.C, th: DEFAULT.th, digit: DEFAULT.digit, draw: 1, run: null, hover: -1, timer: 0 };
  const DIG = digitRows(), POOL_N = 1257;
  st.run = startRun(toyDraw(st.draw), st.C, st.th);

  document.head.append(h('style', { text: '.cb .cb-two{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}.cb .cb-two>*{min-width:0}.cb .cb-line{margin:8px 6px 0;min-height:2.6em}.cb .btns{margin:6px 6px 2px}.cb .legendrow{margin:4px 0 0}.cb .cb-note{margin:8px 6px 0}.cb table.t td small{display:block;color:var(--muted);font-size:11.5px;font-weight:500}.cb .cb-bar{display:block;height:8px;border-radius:3px;margin-top:4px;min-width:2px}.cb .cb-habits{margin:4px 6px 0;padding-left:1.2em}.cb .cb-habits li{margin:0 0 10px}.cb [hidden]{display:none!important}' }));
  stage.classList.add('cb'); side.classList.add('cb');

  /* ----- side: predict first ----- */
  const p1 = sweepAt(1, 0.8), p10 = sweepAt(10, 0.8);
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'The digits model has 50 labelled images. With scikit-learn\'s default <b>C = 1</b> and a confidence threshold of <b>0.80</b> it labels about ' + pct0(p1.share) + ' of the pool itself, and ' + pct0(p1.pseudoAcc) + ' of those pseudo-labels are right. <b>What happens to its accuracy on the test images, compared with the 50 labels alone?</b>',
    options: ['It rises by about 5 points', 'It stays about the same', 'It falls by about 8 points', 'It falls to a coin flip'], answer: 2, reveal: '',
    onReveal() {
      box.querySelector('.reveal').innerHTML = '<b>It falls by about 8 points: ' + pct1(p1.sup) + ' to ' + pct1(p1.st) + ' (' + pts(p1.gain) + ').</b> The supervised model was better in ' + p1.losses + ' of 30 draws, self-training in ' + p1.wins + '. The pseudo-labels are mostly right, so the damage does not come from the wrong ones: it comes from <b>which</b> digits get labelled. Click <b>C = 10</b> above: the same threshold now gives ' + pts(p10.gain) + ' (' + pct0(p10.share) + ' of the pool labelled). Then open the per-digit bars.';
    },
  });

  /* ----- stage: controls ----- */
  const ctl = UI.panel(stage, 'Controls');
  const cSeg = UI.seg(ctl, { label: 'Base model C (how sure the model dares to be)', value: st.C, options: [{ value: 1, label: 'C = 1 (scikit-learn default)' }, { value: 10, label: 'C = 10' }], help: 'The same logistic regression, two strengths. The digits panels use the class numbers; the toy below uses the same two settings in a fresh run.', onChange(v) { st.C = +v; onSettings(); } });
  const thSeg = UI.seg(ctl, { label: 'Confidence threshold (a point is pseudo-labelled only if the model is more sure than this)', value: st.th, options: THS.map((t) => ({ value: t, label: f2(t) })), onChange(v) { st.th = +v; onSettings(); } });
  const sweepLine = h('p', { class: 'note callout cb-line', 'aria-live': 'polite' }); ctl.append(sweepLine);

  /* ----- stage: digits, threshold x base model ----- */
  const dg = UI.panel(stage, 'Digits: threshold by base model (class numbers)');
  UI.note(dg, SSL.NOTE_DIGITS + ' Class numbers of scikit-learn 1.9.1: the mean of 30 random draws of 5 labelled images per digit, at most 10 rounds; nothing on this panel is refitted. Click a row or a point to choose a setting.').classList.add('cb-note');
  const plots = h('div', { class: 'cb-two' }); dg.append(plots);
  const chgCard = UI.plotCard(plots, 'Change in test accuracy', { aspectFn: (w) => (w < 480 ? 1.15 : 1.35), margin: { l: 50, r: 14, t: 16, b: 46 }, interactive: true, label: 'Change in test accuracy of self-training against the supervised model, for C = 1 and C = 10, against the threshold' }, 'Points of test accuracy against the supervised model with the same 50 labels. Below the dotted zero line self-training does worse than not using the unlabelled images.');
  const shrCard = UI.plotCard(plots, 'Share of the pool pseudo-labelled', { aspectFn: (w) => (w < 480 ? 1.15 : 1.35), margin: { l: 50, r: 14, t: 16, b: 46 }, interactive: true, label: 'Share of the 1,257 pool images that get a pseudo-label, for C = 1 and C = 10, against the threshold' }, 'Of the 1,257 pool images (50 labelled by hand). A higher threshold keeps fewer, surer pseudo-labels.');
  const plotLegend = h('div', { class: 'legendrow' }); dg.append(plotLegend);
  const tbl = SSL.table(dg, { caption: 'Self-training on the digits for the chosen C: supervised and self-training test accuracy, the change, the share of the pool pseudo-labelled, how many of those labels are right and in how many of 30 draws it was better or worse', onRow(i) { setTh(THS[i]); } });
  const tblNote = UI.note(dg, ''); tblNote.classList.add('cb-note');

  /* ----- stage: digits, per digit ----- */
  const pd = UI.panel(stage, 'Which digits pay for it? (C = 1, threshold 0.80)');
  const pdLine = h('p', { class: 'note callout cb-line', 'aria-live': 'polite' }); pd.append(pdLine);
  const dumbCard = UI.plotCard(pd, 'Test accuracy of each digit, before and after self-training', { aspectFn: (w) => (w < 480 ? 1.0 : 1.9), margin: { l: 62, r: 66, t: 22, b: 44 }, interactive: true, label: 'Test accuracy of every digit with the 50 labels alone and after self-training with C = 1 and threshold 0.8' }, 'Circle = the 50 labels alone, triangle = after self-training. Class numbers, mean of 30 draws. Click a row, or use the table below.');
  const dtbl = SSL.table(pd, { caption: 'Per digit: images in the pool, pseudo-labels the model gave as this digit per run, test accuracy before and after', onRow(i) { setDigit(i); } });
  UI.note(pd, 'The pseudo-label counts are by the digit the model <b>gave</b> (right or wrong), per run, against the images of that digit in the pool. This panel is always C = 1 at threshold 0.80: the class files hold per-digit numbers for that setting only. The numbers show <b>how many</b> labels each digit got and what happened to its accuracy; they do not show where the 8s went.').classList.add('cb-note');

  /* ----- stage: the live toy ----- */
  const ty = UI.panel(stage, 'Live toy: a class the model is never sure about');
  const tyLead = h('p', { class: 'note cb-note' }); ty.append(tyLead);
  const B = UI.buttons(ty, [
    { id: 'step', label: 'Step', primary: true, title: 'One round: fit, label the sure points, add them', onClick() { stopAuto(); doStep(); } },
    { id: 'run', label: 'Run to the end', onClick() { runToEnd(); } },
    { id: 'reset', label: 'Reset', title: 'Start this draw again', onClick() { stopAuto(); restart(); render(); } },
    { id: 'new', label: 'New draw', title: 'A fresh toy of the same recipe', onClick() { stopAuto(); st.draw++; restart(); render(); } }]);
  const tyCard = UI.plotCard(ty, 'Self-training on 180 points (TOY made by us)', { equal: true, hover: true, aspectFn: (w) => (w < 520 ? 1.1 : 1.75), margin: { l: 38, r: 12, t: 12, b: 36 }, label: 'Self-training on a three-blob toy' },
    SSL.NOTE_TOY + ' Three blobs, the middle one (C) overlaps the other two. The shading is the model\'s current guess, paler where it is less sure; the dotted line is where its top probability equals the threshold: a point outside it is sure enough to be pseudo-labelled. 150 held-out points per blob score the model and are not drawn.');
  const tyLegend = h('div', { class: 'legendrow' }); tyCard.plot.host.after(tyLegend);
  SSL.statusLegend(tyLegend, { pseudo: true, wrong: true, guess: true }); SSL.classLegend(tyLegend, 3, NAMES);
  const tyLine = h('p', { class: 'note callout cb-line', 'aria-live': 'polite' }); tyCard.plot.host.parentNode.insertBefore(tyLine, tyCard.cap);
  const tyBars = SSL.classBars(ty, { title: 'Pseudo-labels per blob so far (of 60 pool points each)', K: 3, names: ['A', 'B', 'C'] });
  const tyTbl = SSL.table(ty, { caption: 'Per blob: pseudo-labels, held-out recall of the supervised model and of the model now' });
  const tyVerdict = h('p', { class: 'note cb-note', 'aria-live': 'polite' }); ty.append(tyVerdict);

  /* ----- stage: the three habits ----- */
  const hb = UI.panel(stage, 'Three habits before you trust self-training');
  const hl = h('ol', { class: 'cb-habits' }); hb.append(hl);

  /* ----- side: readouts ----- */
  const rdD = UI.panel(side, 'Readouts: the digits (class numbers)');
  const RD = UI.read(rdD, [{ id: 'set', label: 'Setting' }, { id: 'sup', label: 'Supervised only' }, { id: 'st', label: 'Self-training' }, { id: 'gain', label: 'Change' }, { id: 'share', label: 'Pool pseudo-labelled' }, { id: 'pacc', label: 'Pseudo-labels right' }, { id: 'wl', label: 'Better / worse of 30 draws' }, { id: 'dig', label: 'Digit ' + st.digit + ' (C = 1, 0.80)' }]);
  const rdT = UI.panel(side, 'Readouts: the toy (fresh run)');
  const RT = UI.read(rdT, [{ id: 'draw', label: 'Draw, round' }, { id: 'ps', label: 'Pseudo-labels A / B / C' }, { id: 'pacc', label: 'Pseudo-labels right' }, { id: 'acc', label: 'Held-out accuracy now' }, { id: 'sup', label: 'Supervised only (9 labels)' }, { id: 'ch', label: 'Change' }, { id: 'rec', label: 'Blob C recall now' }, { id: 'recs', label: 'Blob C recall, supervised' }]);
  UI.note(side, 'Self-training adds the labels the model is <b>surest</b> about. If a class never looks sure, it never gets labels, and every round the model learns from classes it already knew. <b>Confirmation bias</b>: the model keeps confirming what it already believes.');

  /* ---------- state changes ---------- */
  function stopAuto() { if (st.timer) { clearTimeout(st.timer); st.timer = 0; } }
  function restart() { st.run = startRun(toyDraw(st.draw), st.C, st.th); st.hover = -1; }
  function onSettings() { stopAuto(); restart(); render(); }
  function setTh(t) { st.th = t; thSeg.set(t); onSettings(); }
  function setC(c) { st.C = c; cSeg.set(c); onSettings(); }
  function setDigit(d) { st.digit = d; render(); }
  function doStep() { if (!st.run.done) advance(st.run); render(); }
  function runToEnd() { stopAuto(); if (st.run.done) restart(); const tick = () => { st.timer = 0; advance(st.run); render(); if (!st.run.done) st.timer = setTimeout(tick, UI.reduced ? 0 : 420); }; tick(); }

  /* ---------- drawing ---------- */
  const xTh = THS.slice(), thLim = [0.47, 0.98];
  function seriesFor(field) { return CS.map((C, i) => ({ label: C === 1 ? 'C = 1 (default)' : 'C = 10', x: xTh, mean: THS.map((t) => { const q = sweepAt(C, t); return field === 'gain' ? q.gain : q.share; }), k: i })); }
  function drawSweep(p, field) {
    const series = seriesFor(field), gain = field === 'gain';
    SSL.curves(p, series, { xlabel: 'confidence threshold', ylabel: gain ? 'change (points)' : 'share of the pool', xlim: thLim, xticks: THS, ylim: gain ? [-10, 6] : [0, 1], yfmt: gain ? (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(0) : undefined, hlines: gain ? [{ y: 0, dash: [2, 4] }] : [], vline: { x: st.th } });
    const i = CS.indexOf(st.C), s = UI.cls(i), v = series[i].mean[THS.indexOf(st.th)];
    p.dot(st.th, v, { shape: s.shape, fill: s.color, r: 8, lw: 2.2 });
    p.text(st.th, v, gain ? sgn(v) : pct0(v), { dy: v > (gain ? 0 : 0.5) ? 18 : -16, align: 'center', size: 12, weight: 700, color: p.col.ink, halo: true });
  }
  chgCard.plot.draw = (p) => drawSweep(p, 'gain'); shrCard.plot.draw = (p) => drawSweep(p, 'share');
  [chgCard, shrCard].forEach((c) => { c.plot.canvas.style.cursor = 'pointer'; c.plot.on('down', (e) => {
    const gain = c === chgCard, ti = THS.reduce((b, t, i) => (Math.abs(t - e.x) < Math.abs(THS[b] - e.x) ? i : b), 0), val = (C) => { const q = sweepAt(C, THS[ti]); return gain ? q.gain : q.share; };
    const C = Math.abs(val(1) - e.y) <= Math.abs(val(10) - e.y) ? 1 : 10; st.C = C; cSeg.set(C); st.th = THS[ti]; thSeg.set(st.th); onSettings(); return false; }); });

  dumbCard.plot.draw = (p) => {
    const c = p.col, narrow = p.W < 480; p.xlim = [0.2, 1.04]; p.ylim = [-0.6, 9.6]; p._layout();
    p.axes({ xlabel: 'test accuracy of the digit', xticks: [0.2, 0.4, 0.6, 0.8, 1], xfmt: (v) => Math.round(v * 100) + '%', yticks: [], grid: true });
    p.text(p.vx[1], p.vy[1], 'change', { align: 'left', dx: 8, dy: -9, size: 11.5, weight: 700, color: c.ink2 });
    DIG.forEach((r) => {
      const y = 9 - r.digit, sel = r.digit === st.digit, drop = r.change < -0.5, col = drop ? c.bad : c.good, a = UI.cls(0), b = UI.cls(1);
      if (sel) p.rect(p.vx[0], y - 0.5, p.vx[1], y + 0.5, { fill: c.accent, alpha: 0.12 });
      p.line([[r.sup, y], [r.st, y]], { color: col, w: sel ? 3.6 : 2.4 });
      p.dot(r.sup, y, { shape: a.shape, fill: a.color, r: sel ? 7 : 5, lw: 1.5 }); p.dot(r.st, y, { shape: b.shape, fill: b.color, r: sel ? 7.5 : 5.5, lw: 1.5 });
      p.text(p.vx[0], y, 'digit ' + r.digit, { align: 'right', dx: -8, size: 12, weight: sel ? 700 : 500, color: sel ? c.ink : c.ink2 });
      p.text(p.vx[1], y, sgn(r.change, narrow ? 0 : 1), { px: false, align: 'left', dx: 8, size: 12, weight: sel ? 700 : 500, color: drop ? c.bad : c.ink2 });
    });
    dumbCard.plot.setLabel('Test accuracy per digit before and after self-training (C = 1, threshold 0.8): ' + DIG.map((r) => 'digit ' + r.digit + ' ' + pct1(r.sup) + ' to ' + pct1(r.st)).join(', ') + '. Selected: digit ' + st.digit + '.');
  };
  dumbCard.plot.canvas.style.cursor = 'pointer';
  dumbCard.plot.on('down', (e) => { const d = Math.round(9 - e.y); if (d >= 0 && d <= 9) setDigit(d); return false; });

  function toyBounds(X) { let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; for (const q of X) { x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]); } return { x: [Math.floor(x0 - 0.4), Math.ceil(x1 + 0.4)], y: [Math.floor(y0 - 0.4), Math.ceil(y1 + 0.4)] }; }
  function statusArrays() { const run = st.run, tr = run.tr, n = run.toy.X.length, status = new Array(n), label = new Array(n); for (let i = 0; i < n; i++) { const it = tr.labeledIter[i]; status[i] = it === 0 ? 1 : it > 0 ? 2 : 0; label[i] = tr.label[i]; } return { status, label }; }
  tyCard.plot.draw = (p) => {
    const run = st.run, toy = run.toy, X = toy.X, bd = toyBounds(X), sa = statusArrays(), mdl = run.model;
    p.xlim = bd.x.slice(); p.ylim = bd.y.slice(); p._layout();
    const NX = 72, NY = 48, f = p.field((x, y) => { const pr = mdl.proba([x, y]); let k = 0; for (let j = 1; j < 3; j++) if (pr[j] > pr[k]) k = j; return k + 0.999 * pr[k]; }, NX, NY), rgb = [0, 1, 2].map((k) => UI.rgb(p.col.c[k]));
    p.heat(f, (v) => { const k = Math.min(2, Math.floor(v)), q = (v - k - 1 / 3) * 1.5, cc = rgb[k]; return [cc[0], cc[1], cc[2], Math.round(255 * 0.3 * (0.2 + 0.8 * Math.max(0, Math.min(1, q))))]; });
    const conf = { nx: f.nx, ny: f.ny, vals: Float32Array.from(f.vals, (v) => v - Math.floor(v)), xs: f.xs, ys: f.ys }; p.contour(conf, run.th, { color: p.col.ink, w: 2, dash: [2, 4] });
    const guess = mdl.predict(X), last = run.rec.length ? Array.from(run.rec[run.rec.length - 1].selected) : [];
    SSL.scatter(p, X, { status: sa.status, label: sa.label, truth: toy.truth, guess, xlim: bd.x, ylim: bd.y, halo: last, ring: st.hover >= 0 ? [st.hover] : null, r: 4.6, xlabel: 'feature 1', ylabel: 'feature 2' });
  };
  const nearestPoint = (e) => SSL.nearest(tyCard.plot, st.run.toy.X, st.run.toy.X.map((_, i) => i), e.px, e.py, 16);
  tyCard.plot.on('hover', (e) => { const i = nearestPoint(e); if (i !== st.hover) { st.hover = i; tyCard.plot.redraw(); } });
  tyCard.plot.on('leave', () => { if (st.hover >= 0) { st.hover = -1; tyCard.plot.redraw(); } });

  /* ---------- the rest of the screen ---------- */
  const reasonText = { all_labeled: 'every point has a label', no_change: 'a round added nothing' };
  const barCell = (frac, color, text) => ({ html: text + '<i class="cb-bar" style="width:' + Math.round(100 * Math.max(0, Math.min(1, frac))) + '%;background:' + color + '"></i>' });
  function renderDigits() {
    const q = sweepAt(st.C, st.th), other = sweepAt(st.C === 1 ? 10 : 1, st.th), thS = f2(st.th), none = q.share === 0;
    sweepLine.innerHTML = '<b>C = ' + st.C + ', threshold ' + thS + ':</b> ' + (none ? 'nothing is sure enough, so nothing is pseudo-labelled and self-training equals the supervised model (' + pct1(q.sup) + ').' : 'self-training <b>' + pct1(q.st) + '</b> against <b>' + pct1(q.sup) + '</b> for the 50 labels alone (<b>' + pts(q.gain) + '</b>). It pseudo-labelled <b>' + pct0(q.share) + '</b> of the pool and ' + pct1(q.pseudoAcc) + ' of those labels are right; it was better in ' + q.wins + ' of 30 draws and worse in ' + q.losses + '.')
      + (!none && q.gain < -0.5 && q.pseudoAcc > 0.9 ? ' <b>The labels are mostly right and the model still gets worse.</b>' : '') + ' With C = ' + other.C + ' the same threshold gives ' + pts(other.gain) + '.';
    RD.set('set', 'C = ' + st.C + ', ' + thS); RD.set('sup', pct1(q.sup)); RD.set('st', pct1(q.st)); RD.set('gain', pts(q.gain), q.gain > 0.05 ? 'good' : q.gain < -0.05 ? 'bad' : ''); RD.set('share', pct1(q.share) + ' (' + SSL.n(Math.round(q.share * POOL_N)) + ' images)');
    RD.set('pacc', q.pseudoAcc == null ? 'n/a (none)' : pct1(q.pseudoAcc)); RD.set('wl', q.wins + ' better, ' + q.losses + ' worse' + (q.ties ? ', ' + q.ties + ' tied' : ''));
    const d = DIG[st.digit]; RD.set('dig', pct1(d.sup) + ' to ' + pct1(d.st), d.change < -0.5 ? 'bad' : 'good');
    const rows = THS.map((t) => { const r = sweepAt(st.C, t), sel = t === st.th; return [{ text: f2(t), strong: true }, pct1(r.sup), pct1(r.st), { text: pts(r.gain), cls: r.gain > 0.05 ? 'good' : r.gain < -0.05 ? 'bad' : '' }, r.share === 0 ? '0.0%' : pct1(r.share), r.pseudoAcc == null ? 'n/a' : pct1(r.pseudoAcc), { html: r.wins + ' / ' + r.losses + (r.ties ? '<small>' + r.ties + ' tied</small>' : '') }, f2(r.rounds)]; });
    tbl.set(['Threshold', 'Supervised only', 'Self-training', 'Change', 'Pool pseudo-labelled', 'Pseudo-labels right', 'Better / worse (of 30)', 'Rounds (mean)'], rows, { selected: THS.indexOf(st.th) });
    tblNote.innerHTML = 'Rows for <b>C = ' + st.C + '</b>. ' + (st.C === 1 ? 'At 0.5 and 0.6 the model labels almost everything and gains; at 0.7 to 0.9 it labels 2% to 82% of the pool and loses; at 0.95 it labels nothing.' : 'Every threshold gains here, most at 0.8.') + ' Rounds counts scikit-learn\'s <code>n_iter</code>; the limit is its default of 10, so a mean near 10 means the runs used the whole allowance and may have been cut short. <b>C = 10 and threshold 0.8 were picked after looking at sweeps on the test set</b>, so even the +4.8 is optimistic.';
    chgCard.plot.setLabel('Change in test accuracy against the threshold. C = 1: ' + THS.map((t) => f2(t) + ' ' + sgn(sweepAt(1, t).gain)).join(', ') + '. C = 10: ' + THS.map((t) => f2(t) + ' ' + sgn(sweepAt(10, t).gain)).join(', ') + '. Selected: C = ' + st.C + ', threshold ' + thS + '.');
    shrCard.plot.setLabel('Share of the pool pseudo-labelled against the threshold. Selected: C = ' + st.C + ', threshold ' + thS + ': ' + pct1(q.share) + '.');
    plotLegend.textContent = ''; SSL.curveLegend(plotLegend, seriesFor('gain'));
    chgCard.plot.redraw(); shrCard.plot.redraw();
  }
  function renderPerDigit() {
    const d = DIG[st.digit], worst = DIG.reduce((b, r) => (r.change < b.change ? r : b)), nDrop = DIG.filter((r) => r.change < -0.5).length;
    pdLine.innerHTML = '<b>Digit ' + d.digit + ':</b> the model gave the label ' + d.digit + ' to <b>' + SSL.f(d.pseudo, 1) + '</b> images per run, out of <b>' + d.pool + '</b> images of the digit ' + d.digit + ' in the pool (' + pct1(d.share) + '). Its test accuracy on digit ' + d.digit + ' went from <b>' + pct1(d.sup) + '</b> to <b>' + pct1(d.st) + '</b> (' + pts(d.change) + '). ' + (d.digit === 8 ? 'This is the digit that fell furthest: it almost never looked sure. ' : '') + nDrop + ' of the 10 digits got worse; the biggest fall is digit ' + worst.digit + ' (' + pts(worst.change) + ').';
    const rows = DIG.map((r) => { const drop = r.change < -0.5; return [{ html: '<b>' + r.digit + '</b>' }, SSL.n(r.pool), barCell(r.share, UI.cls(r.digit).color, SSL.f(r.pseudo, 1) + ' <small>' + pct0(r.share) + ' of the pool images</small>'), pct1(r.sup), pct1(r.st), { text: pts(r.change), cls: drop ? 'bad' : 'good' }]; });
    dtbl.set(['Digit', 'Images in the pool', 'Pseudo-labels given per run', 'Supervised only', 'Self-training', 'Change'], rows, { selected: st.digit });
    dumbCard.plot.redraw();
  }
  function renderToy() {
    const run = st.run, s = stats(run), th = f2(run.th), rec = run.rec, R = rangeAt(run.C, run.th), none = s.nPseudo === 0, first = rec.length ? rec[rec.length - 1] : null;
    tyLead.innerHTML = 'Fresh run of a toy <b>made by us</b>: 180 points in three blobs, <b>3 labelled in each</b> (9 in all), the rest unlabelled. The model is a logistic regression with <b>C = ' + run.C + '</b> and the threshold <b>' + th + '</b> chosen above (changing either starts the run again). Blob <b>C</b>, in the middle, overlaps the other two, so the model is rarely sure about it. Press <b>Step</b>.';
    tyLine.innerHTML = s.round === 0 ? '<b>Round 0.</b> Only the 9 labels. Held-out accuracy ' + pct1(s.supAcc) + '; blob C is found in ' + pct0(s.supRecall[2]) + ' of its held-out points.'
      : '<b>Round ' + s.round + '.</b> ' + (first.nSelected ? 'The model added <b>' + first.nSelected + '</b> pseudo-labels (A ' + first.perClass[0] + ', B ' + first.perClass[1] + ', C ' + first.perClass[2] + '; yellow halos). ' : '<b>Nothing</b> was above ' + th + ' this round. ') + SSL.n(9 + s.nPseudo) + ' of 180 points are labelled. ' + (run.done ? '<b>Stopped: ' + reasonText[run.reason] + '.</b>' : 'Press Step again.');
    tyBars.set(s.pseudo, { of: [60, 60, 60], note: s.round === 0 ? 'No pseudo-labels yet. Each blob has 60 points in the pool, 3 of them labelled by hand.' : 'Bars count pseudo-labels by the class the model gave. ' + s.wrong.reduce((a, b) => a + b, 0) + ' of the ' + s.nPseudo + ' are wrong (' + s.wrong.join(' / ') + ' in A / B / C).' });
    tyTbl.set(['Blob', 'Pseudo-labels (right / wrong)', 'Held-out recall, supervised', 'Held-out recall, now', 'Change'], [0, 1, 2].map((k) => [{ html: '<span>' + NAMES[k] + '</span>', strong: true }, s.pseudo[k] + ' (' + s.right[k] + ' / ' + s.wrong[k] + ')', pct0(s.supRecall[k]), pct0(s.recall[k]), { text: sgn(s.dRecall[k], 0) + ' points', cls: s.dRecall[k] < -0.5 ? 'bad' : s.dRecall[k] > 0.5 ? 'good' : '' }]));
    const sameStart = s.round === 0;
    tyVerdict.innerHTML = (sameStart ? 'The table fills in as you step. ' : '<b>This draw:</b> held-out accuracy ' + pct1(s.supAcc) + ' with the 9 labels alone, <b>' + pct1(s.acc) + '</b> now (' + pts(s.dAcc) + '). The 150 held-out points of blob C are now called A, B, C: ' + s.called.join(', ') + ' (with the 9 labels alone: ' + s.supCalled.join(', ') + '). ')
      + (R ? '<b>Over 100 fresh draws at C = ' + run.C + ', threshold ' + th + '</b> (measured with this page\'s code): held-out accuracy changed by ' + pts(R.mean) + ' on average, from ' + SSL.f(R.q10, 1) + ' to ' + (R.q90 > 0 ? '+' : '') + SSL.f(R.q90, 1) + ' in the middle 80% of draws; it was worse in ' + R.worse + ' and better in ' + R.better + '. Recall of blob C went from ' + R.recBefore + '% to ' + R.recAfter + '% and fell in ' + R.recFalls + ' draws; blob C got ' + SSL.f(R.pcMean, 1) + ' of about ' + R.total + ' pseudo-labels on average and none at all in ' + R.pcZero + ' draws. ' : '')
      + (run.C === 10 ? 'In this toy C = 10 hurts much less than C = 1 but does <b>not</b> turn the loss into a gain, unlike the digits: a toy shows the mechanism, not the digits\' numbers. ' : '') + 'A fresh run: JavaScript draws its own numbers, so your draw will differ.';
    RT.set('draw', 'draw ' + st.draw + ', round ' + s.round); RT.set('ps', s.pseudo.join(' / ')); RT.set('pacc', none ? 'n/a (none yet)' : pct1(s.pseudoAcc) + ' (' + s.nRight + ' of ' + s.nPseudo + ')'); RT.set('acc', pct1(s.acc)); RT.set('sup', pct1(s.supAcc));
    RT.set('ch', pts(s.dAcc), s.dAcc > 0.05 ? 'good' : s.dAcc < -0.05 ? 'bad' : ''); RT.set('rec', pct0(s.recall[2]), s.dRecall[2] < -0.5 ? 'bad' : ''); RT.set('recs', pct0(s.supRecall[2]));
    tyCard.plot.setLabel('Three-blob toy, round ' + s.round + ': ' + s.pseudo[0] + ' pseudo-labels in blob A, ' + s.pseudo[1] + ' in B, ' + s.pseudo[2] + ' in C. Held-out accuracy ' + pct1(s.acc) + ' against ' + pct1(s.supAcc) + ' with the 9 labels alone.');
    B.step.disabled = run.done; B.run.textContent = run.done ? 'Run again' : 'Run to the end';
    tyCard.plot.redraw();
  }
  function renderHabits() {
    const d8 = DIG[8], q1 = sweepAt(1, 0.8), q10 = sweepAt(10, 0.8), q95 = sweepAt(10, 0.95);
    hl.innerHTML = '<li><b>Count the pseudo-labels per class.</b> A high overall share hides the problem: at C = 1 and 0.80 the model labels ' + pct0(q1.share) + ' of the pool, but the digit 8 gets ' + SSL.f(d8.pseudo, 1) + ' of ' + d8.pool + '. If one class gets almost none, the model is not learning it, it is forgetting it.</li>'
      + '<li><b>Choose the threshold on held-out labelled data, not on the test set.</b> The class settings (C = 10, 0.80) were picked after looking at test-set sweeps, so ' + pts(q10.gain) + ' is optimistic; at 0.95 the same model gives ' + pts(q95.gain) + '. Keep some labelled images aside, try several thresholds on them and only then look at the test set once.</li>'
      + '<li><b>Beat the supervised baseline or drop self-training.</b> Always fit the model on the labels alone with the same C and compare. At C = 1 and 0.80 self-training lost to it in ' + q1.losses + ' of 30 draws. If you cannot show a gain, the unlabelled images did not help.</li>';
  }
  function render() { renderDigits(); renderPerDigit(); renderToy(); renderHabits(); }
  window.addEventListener('themechange', () => render());
  render();
})();
