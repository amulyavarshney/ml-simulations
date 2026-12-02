/* K-means step by step: assign, update, repeat. Random and K-means++ starts, the inertia staircase, and 20 restarts that show local minima. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const PRESETS = {
    four: { label: 'Four round blobs', K: 4, make: (seed) => ML.toyBlobs(300, seed, { k: 4, sd: 0.65 }) },
    three: { label: 'Three overlapping blobs', K: 3, make: (seed) => ML.toyBlobs(300, seed, { k: 3, sd: 1.15 }) },
    six: { label: 'Six blobs', K: 6, make: (seed) => ML.toyBlobs(300, seed, { k: 6, sd: 0.5 }) },
  };
  const NST = 20, SAME = 0.01, MAXHALF = 400;
  const METHODS = ['random', 'plusplus'];
  /** run K-means with the step API until it converges; returns the state (with history) */
  function runToEnd(X, K, init, seed) {
    const s = ML.kmeansInit(X, K, init, seed); let g = 0;
    while (!s.converged && g++ < MAXHALF) ML.kmeansStep(s);
    return s;
  }
  /** generator: NST starts of each method, one after the other; pushes into out.random / out.plusplus; yields the fraction done */
  function* startsGen(X, K, base, out, alive) {
    for (let r = 0; r < NST; r++) for (let m = 0; m < 2; m++) {
      if (alive && !alive()) return;
      const s = runToEnd(X, K, METHODS[m], base * 100 + r * 2 + m);
      out[METHODS[m]].push({ init0: s.history[0].centers, centers: s.centers, labels: s.labels.slice(), inertia: s.inertia, iters: s.iter, no: r + 1 });
      yield (r * 2 + m + 1) / (2 * NST);
    }
    out.best = Math.min.apply(null, out.random.concat(out.plusplus).map((e) => e.inertia)); out.done = true;
  }
  const median = (a) => { const s = a.slice().sort((x, y) => x - y), n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : NaN; };
  /** numbers for one method: how many starts ended within 1% of the best inertia, the worst start as a multiple of the best, the median iterations */
  function summary(list, best) {
    if (!list.length || !(best > 0)) return null;
    const ine = list.map((e) => e.inertia);
    return { n: list.length, reached: ine.filter((v) => v <= best * (1 + SAME)).length, worst: Math.max.apply(null, ine) / best, medIters: median(list.map((e) => e.iters)) };
  }
  const API = { PRESETS, NST, SAME, runToEnd, startsGen, summary, median };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('clustering/kmeans-steps');
  const h = UI.h;
  /** a legend whose swatch colours follow the theme */
  function themedLegend(card, items) { const el = h('div'); card.append(el); const draw = () => { el.textContent = ''; UI.legend(el, items()); }; draw(); window.addEventListener('themechange', draw); }
  const xr = (v) => (v < 10 ? v.toFixed(2) : v.toFixed(1)); // a ratio to the best inertia: 1.04 must not show as 1.0
  const f1 = (v) => (v == null || !isFinite(v) ? '–' : v.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 }));
  let preset = 'four', K = PRESETS.four.K, startKind = 'random', dataSeed = 1, startNo = 26, runNo = 0, showRegions = true, showLines = false;
  let X = null, lims = null, S = null, replay = null, starts = null, job = null, jobGen = 0, runner = null, lastT = 0, reveal = null;

  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'K-means starts from K guessed centres. You run it on these 300 points again and again, each time from different random centres. Will it always finish in the same place?',
    options: ['Yes: it finds the same clusters every time', 'No: different starts can end in different places, and some are worse', 'Yes, as long as K is correct'], answer: 1,
    reveal: 'Press a button to see the answer.',
    onReveal() { reveal = true; box.querySelector('.reveal').innerHTML = revealText(); },
  });
  function revealText() {
    const a = starts && starts.done ? summary(starts.random, starts.best) : null, b = starts && starts.done ? summary(starts.plusplus, starts.best) : null;
    let t = '<b>No.</b> K-means only ever lowers the inertia, so it stops at the first valley it falls into. That valley can be a poor one.';
    if (a && b) t += ' On the data now shown (K = ' + K + '), <b>' + a.reached + ' of ' + NST + '</b> random starts and <b>' + b.reached + ' of ' + NST + '</b> K-means++ starts end within 1% of the best result found. The worst random start ends at <b>' + xr(a.worst) + ' ×</b> the best inertia. See the strip plot below.';
    else t += ' The 20 + 20 starts are still running: see the strip plot below.';
    return t;
  }

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'Data and starting centres');
  const presetSel = UI.select(c1, { label: 'Data', value: preset, options: Object.keys(PRESETS).map((k) => ({ value: k, label: PRESETS[k].label })), onChange(v) { preset = v; K = PRESETS[v].K; kSlider.set(K); newData(); } });
  const kSlider = UI.slider(c1, { label: 'Number of clusters K', min: 2, max: 8, step: 1, value: K, fmt: (v) => String(Math.round(v)), onInput(v) { K = Math.round(v); resetRun(); scheduleStarts(); } });
  const startSeg = UI.seg(c1, { label: 'Starting centres', value: startKind, options: [{ value: 'random', label: 'Random data points' }, { value: 'plusplus', label: 'K-means++' }], onChange(v) { startKind = v; resetRun(); }, help: 'Random: K different data points. K-means++: the first centre is random, each next one is chosen far from the centres so far.' });
  UI.check(c1, { label: 'Show the nearest-centre regions (light tint)', value: showRegions, onChange(v) { showRegions = v; plot.plot.redraw(); } });
  UI.check(c1, { label: 'Show a line from each point to its centre', value: showLines, onChange(v) { showLines = v; plot.plot.redraw(); } });
  UI.buttons(c1, [{ id: 'data', label: 'New data', title: 'Same kind of data, new random points', onClick() { dataSeed++; newData(); } }]);
  UI.note(c1, 'There are 300 made-up points in two features. New data keeps the kind of data and draws new points.');

  const c2 = UI.panel(side, 'Now');
  const R = UI.read(c2, [{ id: 'iter', label: 'Iteration (assign + update pairs done)' }, { id: 'last', label: 'Last half-step' }, { id: 'inertia', label: 'Inertia', title: 'Sum of squared distances from every point to its centre' }, { id: 'changed', label: 'Points that changed cluster in the last assign' }, { id: 'conv', label: 'Converged?' }, { id: 'sizes', label: 'Cluster sizes' }]);

  const c3 = UI.panel(side, '20 starts of each kind');
  const S2 = UI.read(c3, [{ id: 'rr', label: 'Random starts that reached the best' }, { id: 'rp', label: 'K-means++ starts that reached the best' }, { id: 'wr', label: 'Worst random start' }, { id: 'wp', label: 'Worst K-means++ start' }, { id: 'it', label: 'Median iterations (random, K-means++)' }, { id: 'best', label: 'Best inertia found in 40 starts' }]);
  const pg = UI.progress(c3);
  UI.note(c3, '"Reached the best" means the final inertia is within 1% of the lowest of the 40. The numbers vary a little from one run of 20 to the next.');
  const sb = UI.buttons(c3, [{ id: 'again', label: 'Run 20 + 20 new starts', onClick() { runNo++; startJob(); } }, { id: 'best', label: 'Replay the best start', onClick() { replayExtreme('best'); } }, { id: 'worst', label: 'Replay the worst start', onClick() { replayExtreme('worst'); } }]);

  /* ----- plots ----- */
  const plot = UI.plotCard(stage, 'Points, centres and the K-means loop', { equal: true, aspectFn: (w) => (w < 520 ? 1.0 : 1.45), margin: { l: 44, r: 12, t: 12, b: 38 }, label: 'Scatter plot of the points, coloured by cluster, with the centres' }, 'Each dot is a point, coloured and shaped by its cluster (grey before the first Assign). The large stars are the centres; the dashed path shows where each centre has been. The tint shows which centre is nearest to each spot.');
  const legendBox = h('div'); plot.card.append(legendBox);
  const bar = h('div', { class: 'btns ctl', style: { margin: '10px 6px 6px' } }); plot.card.append(bar);
  const B = {};
  [['assign', 'Assign', 'Every point joins its nearest centre', () => { stopRun(); doHalf('assign'); }], ['update', 'Update', 'Every centre moves to the mean of its points', () => { stopRun(); doHalf('update'); }],
    ['run', 'Run to the end', 'Do the steps one after another, with a pause', () => toggleRun()], ['jump', 'Jump to the end', 'Do all the remaining steps at once', () => { stopRun(); jump(); }], ['new', 'New start', 'New starting centres, same data', () => { startNo++; resetRun(); }]]
    .forEach(([id, label, title, fn]) => { B[id] = h('button', { class: 'btn' + (id === 'assign' ? ' primary' : ''), type: 'button', text: label, title, onclick: fn }); bar.append(B[id]); });
  const story = UI.note(plot.card, '', 'callout'); story.style.margin = '6px 6px 0';
  const row = h('div', { class: 'row' }); stage.append(row);
  const stairs = UI.plotCard(row, 'Inertia after each half-step', { aspectFn: (w) => (w < 520 ? 1.15 : 1.5), margin: { l: 62, r: 12, t: 12, b: 42 }, hover: true, label: 'Staircase of inertia against half-steps' }, 'It only ever goes down: an assign step lowers it, and an update step lowers it again. It stops when an assign step moves no point.');
  themedLegend(stairs.card, () => [{ label: 'after an assign', color: UI.colors().c[0], shape: 'circle' }, { label: 'after an update', color: UI.colors().c[1], shape: 'diamond' }, { label: 'best of the 40 starts', color: UI.colors().muted, shape: 'dash' }]);
  const strips = UI.plotCard(row, 'Where the 40 starts end', { aspectFn: (w) => (w < 520 ? 1.15 : 1.5), margin: { l: 92, r: 14, t: 12, b: 42 }, hover: true, label: 'Final inertia of 20 random starts and 20 K-means++ starts' }, 'One dot per start: its final inertia. Dots in the same place found the same answer. Click a dot, or use the buttons on the left, to replay that start step by step.');
  themedLegend(strips.card, () => [{ label: 'random start', color: UI.colors().c[1], shape: 'triangle' }, { label: 'K-means++ start', color: UI.colors().c[0], shape: 'circle' }, { label: 'best found', color: UI.colors().ink, shape: 'dash' }]);

  /* ----- state ----- */
  function newData() {
    stopRun(); X = PRESETS[preset].make(dataSeed).X; lims = CLU.limits(X, 0.07); plot.plot.xlim = lims.xlim.slice(); plot.plot.ylim = lims.ylim.slice();
    replay = null; resetRun(); scheduleStarts(true);
  }
  function resetRun() { stopRun(); S = ML.kmeansInit(X, K, startKind, 5000 * dataSeed + startNo); replay = null; refresh(); }
  const sched = UI.debounce(() => startJob(), 220);
  function scheduleStarts(now) { runNo = 0; if (job) job.stop(); jobGen++; starts = { random: [], plusplus: [], done: false, best: NaN }; setStartReads(); strips.plot.redraw(); if (now) startJob(); else sched(); }
  function startJob() {
    const my = ++jobGen; if (job) job.stop(); starts = { random: [], plusplus: [], done: false, best: NaN }; setStartReads(); pg.set(0);
    job = EVU.job(startsGen(X, K, 1000 * dataSeed + 10 * K + runNo, starts, () => my === jobGen), { progress: pg, frame: () => { setStartReads(); strips.plot.redraw(); }, done() { if (my !== jobGen) return; setStartReads(); strips.plot.redraw(); refresh(); if (reveal) box.querySelector('.reveal').innerHTML = revealText(); } });
  }
  function doHalf(which) {
    if (S.converged) return;
    if (which === 'assign' && S.phase !== 'assign') ML.kmeansAssign(S); else if (which === 'update' && S.phase === 'assign') ML.kmeansUpdate(S); else return;
    refresh();
  }
  function halfAuto() { if (S.converged) return false; if (S.phase === 'assign') ML.kmeansUpdate(S); else ML.kmeansAssign(S); return !S.converged && S.history.length < MAXHALF; }
  function jump() { let g = 0; while (!S.converged && g++ < MAXHALF) halfAuto(); refresh(); }
  function stopRun() { if (runner) runner.stop(); runner = null; B.run.textContent = 'Run to the end'; }
  function toggleRun() {
    if (runner) { stopRun(); refresh(); return; }
    if (S.converged) return;
    const delay = UI.reduced ? 0 : 520; lastT = 0; B.run.textContent = 'Pause';
    runner = UI.animate(() => { const now = performance.now(); if (now - lastT < delay) return true; lastT = now; return halfAuto(); }, () => refresh(), { done() { runner = null; B.run.textContent = 'Run to the end'; refresh(); } });
    runner.start();
  }
  function replayStart(e, label) { stopRun(); S = ML.kmeansInit(X, K, e.init0); replay = label; refresh(); }
  function replayExtreme(kind) {
    if (!starts || !starts.done) return; const all = [];
    METHODS.forEach((m) => starts[m].forEach((e) => all.push({ e, m }))); all.sort((a, b) => a.e.inertia - b.e.inertia || a.e.no - b.e.no);
    const pick = kind === 'best' ? all[0] : all[all.length - 1]; replayStart(pick.e, (pick.m === 'random' ? 'Random' : 'K-means++') + ' start ' + pick.e.no + ' of 20 (' + (kind === 'best' ? 'best' : 'worst') + ' of the 40)');
  }

  /* ----- text and readouts ----- */
  function storyHtml() {
    const H = S.history, last = H[H.length - 1], prev = H.length > 1 ? H[H.length - 2] : null, n = S.n;
    const best = starts && starts.done ? starts.best : NaN; let t = '';
    if (last.phase === 'init') t = '<b>Start.</b> ' + K + ' centres were placed by ' + (replay ? 'the replayed start' : startKind === 'random' ? 'picking ' + K + ' different data points at random' : 'K-means++: the first on a random point, each next one on a point chosen far from the centres so far') + '. No point belongs to a cluster yet. Press <b>Assign</b>.';
    else if (last.phase === 'assign') {
      if (S.converged) t = '<b>Assign.</b> No point changed cluster, so no centre can move any more: K-means has <b>converged</b> after ' + S.iter + ' iterations, with inertia <b>' + f1(S.inertia) + '</b>.';
      else if (prev && prev.phase === 'init') t = '<b>Assign.</b> Every point joined its nearest centre, so all ' + n + ' points now have a cluster. Inertia (the sum of squared distances to the centres) is <b>' + f1(S.inertia) + '</b>. Next: <b>Update</b>.';
      else t = '<b>Assign.</b> <b>' + S.changed + '</b> of ' + n + ' points were closer to a different centre and changed cluster. Inertia fell from ' + f1(prev.inertia) + ' to <b>' + f1(S.inertia) + '</b>. Next: <b>Update</b>.';
      if (S.empty.length) t += ' Cluster ' + S.empty.map((k) => k + 1).join(', ') + ' has no points, so its centre stays where it is.';
    } else t = '<b>Update.</b> Every centre moved to the mean of its points (total squared movement ' + f1(S.shift) + '). Inertia fell from ' + f1(prev.inertia) + ' to <b>' + f1(S.inertia) + '</b>. Next: <b>Assign</b>.';
    if (S.converged && isFinite(best)) {
      const r = S.inertia / best;
      t += r <= 1 + SAME ? ' This run reached the best inertia found in the 40 starts (' + f1(best) + ').' : ' <b>This is a local minimum:</b> the best of the 40 starts reached ' + f1(best) + ', so this run ended at ' + xr(r) + ' × the best. K-means stopped because no point wants to move, not because the answer is the best one.';
    } else if (S.converged) t += ' Compare it with the best of the 40 starts once they have finished.';
    return t;
  }
  function refresh() {
    const H = S.history, last = H[H.length - 1], conv = S.converged;
    R.set('iter', String(S.iter)); R.set('last', last.phase === 'init' ? 'none yet (initial centres)' : last.phase); R.set('inertia', isFinite(S.inertia) ? f1(S.inertia) : '– (press Assign)');
    R.set('changed', last.phase === 'init' ? '–' : S.history.filter((e) => e.phase === 'assign').length === 1 ? 'all ' + S.n + ' (first assign)' : String(S.changed));
    R.set('conv', conv ? 'yes' : 'no', conv ? 'good' : ''); R.set('sizes', last.phase === 'init' ? '–' : S.counts.join(' / '));
    B.assign.disabled = conv || S.phase === 'assign'; B.update.disabled = conv || S.phase !== 'assign'; B.run.disabled = conv && !runner; B.jump.disabled = conv;
    B.assign.classList.toggle('primary', !B.assign.disabled); B.update.classList.toggle('primary', !B.update.disabled && B.assign.disabled);
    story.innerHTML = (replay ? '<i>Replaying: ' + replay + '.</i> ' : '') + storyHtml();
    plot.plot.redraw(); stairs.plot.redraw(); strips.plot.redraw(); renderLegend();
  }
  function setStartReads() {
    const a = starts && starts.random.length ? summary(starts.random, Math.min.apply(null, starts.random.concat(starts.plusplus).map((e) => e.inertia))) : null, b = starts && starts.plusplus.length ? summary(starts.plusplus, Math.min.apply(null, starts.random.concat(starts.plusplus).map((e) => e.inertia))) : null;
    const best = starts && starts.random.length ? Math.min.apply(null, starts.random.concat(starts.plusplus).map((e) => e.inertia)) : NaN, fin = starts && starts.done;
    S2.set('rr', a ? a.reached + ' of ' + a.n + (fin ? '' : ' so far') : '…'); S2.set('rp', b ? b.reached + ' of ' + b.n + (fin ? '' : ' so far') : '…');
    S2.set('wr', a ? xr(a.worst) + ' × the best' : '…', a && a.worst > 1.5 ? 'warn' : ''); S2.set('wp', b ? xr(b.worst) + ' × the best' : '…', b && b.worst > 1.5 ? 'warn' : '');
    S2.set('it', a && b ? a.medIters + ' and ' + b.medIters : '…'); S2.set('best', isFinite(best) ? f1(best) : '…'); sb.best.disabled = sb.worst.disabled = !fin;
  }
  let legendSig = '';
  function renderLegend() { const sig = K + UI.themeMode(); if (sig === legendSig) return; legendSig = sig; legendBox.textContent = ''; CLU.legend(legendBox, K); }
  window.addEventListener('themechange', () => { legendSig = ''; renderLegend(); });

  /* ----- drawing ----- */
  plot.plot.draw = (p) => {
    const col = p.col, c = p.ctx, assigned = S.phase !== 'init', rgb = S.centers.map((_, k) => UI.rgb(col.c[k % 8]));
    if (showRegions) {
      const fld = p.field((x, y) => { let b = 0, bd = Infinity; for (let k = 0; k < S.k; k++) { const dx = x - S.centers[k][0], dy = y - S.centers[k][1], d = dx * dx + dy * dy; if (d < bd) { bd = d; b = k; } } return b; }, 150, 105);
      p.heat(fld, (v) => [rgb[v][0], rgb[v][1], rgb[v][2], 52]);
    }
    p.axes({ xlabel: 'feature 1', ylabel: 'feature 2', grid: true });
    if (showLines && assigned) { c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip(); c.beginPath(); c.strokeStyle = col.ink2; c.globalAlpha = 0.28; c.lineWidth = 1; X.forEach((q, i) => { const m = S.centers[S.labels[i]]; c.moveTo(p.X(q[0]), p.Y(q[1])); c.lineTo(p.X(m[0]), p.Y(m[1])); }); c.stroke(); c.restore(); }
    if (assigned) CLU.scatter(p, X, S.labels, { r: 3.7 }); else X.forEach((q) => p.dot(q[0], q[1], { fill: col.muted, r: 3.5, alpha: 0.75, lw: 0.8 }));
    CLU.trails(p, S.history.filter((e) => e.phase === 'init' || e.phase === 'update').map((e) => e.centers));
    CLU.centres(p, S.centers, { r: 9 });
    p.setLabel('Scatter of ' + X.length + ' points and ' + S.k + ' centres. ' + (assigned ? 'After ' + S.iter + ' iterations the inertia is ' + f1(S.inertia) + (S.converged ? ' and K-means has converged.' : '.') : 'No assign step has been done yet.'));
  };
  stairs.plot.draw = (p) => {
    const col = p.col, pts = []; S.history.forEach((e, i) => { if (e.phase !== 'init') pts.push({ i, v: e.inertia, ph: e.phase }); });
    const hi = pts.length ? pts[0].v * 1.08 : 1, xmax = Math.max(8, pts.length + 1), best = starts && starts.done ? starts.best : NaN;
    p.xlim = [0, xmax]; p.ylim = [0, hi]; p._layout();
    const xt = []; for (let v = 0; v <= xmax; v += xmax > 16 ? 4 : 2) xt.push(v);
    p.axes({ xlabel: 'half-step (1 = first assign, 2 = first update, ...)', ylabel: 'inertia', xticks: xt, grid: true, yfmt: (v) => v.toLocaleString('en-US') });
    if (isFinite(best) && best < hi) { p.seg(0, best, xmax, best, { color: col.muted, w: 1.8, dash: [6, 5] }); p.text(xmax, best, 'best of 40: ' + f1(best), { align: 'right', dy: -9, size: 12, halo: true, color: col.ink2 }); }
    if (!pts.length) { p.text(xmax / 2, hi / 2, 'Press Assign to see the first value', { align: 'center', size: 13.5, color: col.muted }); p.setLabel('Inertia staircase: no value yet'); return; }
    const line = [[pts[0].i, pts[0].v]]; for (let j = 1; j < pts.length; j++) { line.push([pts[j].i, pts[j - 1].v]); line.push([pts[j].i, pts[j].v]); }
    p.line(line, { color: col.ink, w: 2.2 });
    pts.forEach((q) => p.dot(q.i, q.v, { fill: q.ph === 'assign' ? col.c[0] : col.c[1], shape: q.ph === 'assign' ? 'circle' : 'diamond', r: 5.5 }));
    p.setLabel('Inertia after each half-step: from ' + f1(pts[0].v) + ' to ' + f1(pts[pts.length - 1].v) + ' in ' + pts.length + ' half-steps');
  };
  function stairTip(e) {
    const i = Math.round(e.x), q = S.history[i], prev = S.history[i - 1]; if (!q || q.phase === 'init' || Math.abs(e.px - stairs.plot.X(i)) > 16) { UI.tip.hide(); return; }
    const d = prev && isFinite(prev.inertia) ? q.inertia - prev.inertia : NaN;
    UI.tip.show('<b>Half-step ' + i + ': ' + q.phase + '</b><br>inertia ' + f1(q.inertia) + (isFinite(d) ? '<br>change ' + (d === 0 ? '0.0' : '−' + f1(-d)) : ''), e.cx, e.cy);
  }
  stairs.plot.on('hover', stairTip); stairs.plot.on('down', (e) => { stairTip(e); return false; });
  /** dot positions of the strip plot: fixed jitter so the picture is stable */
  function stripDots() {
    const out = [], rows = [['random', 1, UI.colors().c[1], 'triangle'], ['plusplus', 0, UI.colors().c[0], 'circle']];
    rows.forEach(([m, y, color, shape]) => { const r = ML.rng(m === 'random' ? 11 : 12); (starts ? starts[m] : []).forEach((e) => out.push({ e, m, y: y + (r() - 0.5) * 0.62, color, shape })); });
    return out;
  }
  strips.plot.draw = (p) => {
    const col = p.col, dots = stripDots(), all = dots.map((d) => d.e.inertia), done = starts && starts.done;
    let lo = all.length ? Math.min.apply(null, all) : 0, hi = all.length ? Math.max.apply(null, all) : 1; const pad = (hi - lo) * 0.06 || Math.max(1, hi * 0.08); lo = Math.max(0, lo - pad); hi += pad;
    p.xlim = [lo, hi]; p.ylim = [-0.7, 1.7]; p._layout();
    p.axes({ xlabel: 'final inertia (lower is better)', yticks: [0, 1], yfmt: (v) => (v === 1 ? 'Random' : 'K-means++'), grid: true, xfmt: (v) => v.toLocaleString('en-US') });
    if (!all.length) { p.text((lo + hi) / 2, 0.5, 'Running 40 starts…', { align: 'center', size: 13.5, color: col.muted }); return; }
    if (done) { p.seg(starts.best, p.vy[0], starts.best, p.vy[1], { color: col.ink, w: 1.6, dash: [6, 5] }); p.text(starts.best, p.vy[1], 'best ' + f1(starts.best), { dy: 12, dx: 5, size: 12, halo: true, color: col.ink2 }); }
    dots.forEach((d) => p.dot(d.e.inertia, d.y, { fill: d.color, shape: d.shape, r: 5, alpha: 0.78 }));
    if (replay && S.history.length) { const cur = dots.find((d) => replay.indexOf((d.m === 'random' ? 'Random' : 'K-means++') + ' start ' + d.e.no + ' ') === 0); if (cur) p.ring(cur.e.inertia, cur.y, 10, { color: col.ink, w: 2 }); }
    const a = summary(starts.random, Math.min.apply(null, all)), b = summary(starts.plusplus, Math.min.apply(null, all));
    p.setLabel('Final inertia of ' + starts.random.length + ' random starts and ' + starts.plusplus.length + ' K-means++ starts' + (done && a && b ? ': ' + a.reached + ' random and ' + b.reached + ' K-means++ starts reached the best; the worst random start ended at ' + xr(a.worst) + ' times the best' : ''));
  };
  function nearestDot(p, e) { let bestD = 14 * 14, hit = null; stripDots().forEach((d) => { const dx = p.X(d.e.inertia) - e.px, dy = p.Y(d.y) - e.py, q = dx * dx + dy * dy; if (q < bestD) { bestD = q; hit = d; } }); return hit; }
  strips.plot.on('hover', (e) => { const d = nearestDot(strips.plot, e); if (!d) return UI.tip.hide(); UI.tip.show('<b>' + (d.m === 'random' ? 'Random' : 'K-means++') + ' start ' + d.e.no + '</b><br>final inertia ' + f1(d.e.inertia) + (starts.done ? ' (' + (d.e.inertia / starts.best).toFixed(2) + ' × the best)' : '') + '<br>' + d.e.iters + ' iterations<br><i>click to replay</i>', e.cx, e.cy); });
  strips.plot.on('down', (e) => { const d = nearestDot(strips.plot, e); if (d && starts.done) replayStart(d.e, (d.m === 'random' ? 'Random' : 'K-means++') + ' start ' + d.e.no + ' of 20'); return false; });
  window.addEventListener('themechange', () => { refresh(); });

  newData();
})();
