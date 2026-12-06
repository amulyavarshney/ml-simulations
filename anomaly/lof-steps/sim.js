/* LOF by hand on eight points on a number line (4, 5, 6, 7, 12, 20, 25, 30 = A to H): the five steps (k-distance, neighbours, reachability distance, local reachability density,
 * LOF), the arithmetic of the selected point, a table of every point, a drag that recomputes everything and an honest note when a drag creates a distance tie.
 * THE EIGHT POINTS ARE A TEACHING TOY, not data. The values are the textbook definition (ML.lof, ties included): equal to scikit-learn exactly when no tie lands at the k-th place. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const NAMES = ML.LOF_TOY.names, BASE = ML.LOF_TOY.x.slice(), XMIN = 0, XMAX = 36;
  const STEPS = [
    { key: 'kd', label: '1 k-distance', title: 'k-distance' },
    { key: 'nb', label: '2 neighbours', title: 'neighbours' },
    { key: 'reach', label: '3 reachability distance', title: 'mean reach-dist' },
    { key: 'lrd', label: '4 lrd', title: 'lrd' },
    { key: 'lof', label: '5 LOF', title: 'LOF' },
  ];
  const r6 = (v) => Math.round(v * 1e6) / 1e6;
  const fx = (v, d) => String(+(+v).toFixed(d == null ? 4 : d)); // 5.5 -> '5.5', 0.18181818 -> '0.1818'
  const f3 = (v) => (+v).toFixed(3), f4 = (v) => (+v).toFixed(4);
  const ord = (k) => (k === 1 ? '1st' : k === 2 ? '2nd' : k === 3 ? '3rd' : k + 'th');
  const list = (a) => (a.length <= 1 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]);
  const nm = (j) => NAMES[j];

  /** LOF of the eight positions with the textbook definition; order = indices by LOF, highest first (equal values by name); ties = points that have more than k neighbours */
  function solve(xs, k) {
    const res = ML.lof(xs.map((v) => [v]), k), n = xs.length;
    const order = xs.map((_, i) => i).sort((a, b) => r6(res.lof[b]) - r6(res.lof[a]) || a - b), ties = [];
    for (let i = 0; i < n; i++) if (res.neighbours[i].length > k) {
      const kd = res.kDistance[i], at = res.neighbours[i].filter((j) => Math.abs(Math.abs(xs[j] - xs[i]) - kd) < 1e-9);
      ties.push({ i, count: res.neighbours[i].length, at, kd });
    }
    return { xs: xs.slice(), k, res, order, ties };
  }
  /** a new position list with point i moved to x, or null when x is out of range or taken */
  function moved(xs, i, x) { x = Math.round(x); if (!(x >= XMIN && x <= XMAX) || xs.some((v, j) => j !== i && v === x)) return null; const a = xs.slice(); a[i] = x; return a; }
  /** the next free whole position from point i in direction dir (+1 or -1), or null */
  function nextFree(xs, i, dir, stepSize) { let x = xs[i] + dir * (stepSize || 1); while (x >= XMIN && x <= XMAX && xs.some((v, j) => j !== i && v === x)) x += dir; return x >= XMIN && x <= XMAX ? x : null; }
  const distList = (xs, i) => xs.map((v, j) => ({ j, d: Math.abs(v - xs[i]) })).filter((o) => o.j !== i).sort((a, b) => a.d - b.d || a.j - b.j);

  /** the arithmetic of point i, one HTML string per step up to `upto` (1 to 5) */
  function explainLines(S, i, upto) {
    const { xs, k, res } = S, e = ML.lofExplain(res, i), out = [], others = distList(xs, i), kd = res.kDistance[i], sub = '<sub>' + k + '</sub>', N = nm(i);
    const kth = others[k - 1], sameBeyond = others.slice(k).filter((o) => Math.abs(o.d - kd) < 1e-9);
    if (upto >= 1) {
      out.push('<b>Step 1: k-distance.</b> Distances from <b>' + N + '</b> (at ' + xs[i] + ') to the other points, nearest first: ' + others.map((o, q) => (q < k ? '<b>' + nm(o.j) + ' ' + o.d + '</b>' : nm(o.j) + ' ' + o.d)).join(', ') + '. The ' + ord(k) + ' one is ' + nm(kth.j) + ' at ' + kth.d + ', so <b>k-distance(' + N + ') = ' + fx(kd) + '</b>.' +
        (sameBeyond.length ? ' ' + list(sameBeyond.map((o) => nm(o.j))) + (sameBeyond.length === 1 ? ' is' : ' are') + ' also ' + fx(kd) + ' away: a <b>tie</b> at the ' + ord(k) + ' place.' : ''));
    }
    if (upto >= 2) {
      const names = e.neighbours.map((o) => nm(o.j));
      out.push('<b>Step 2: neighbours.</b> N' + sub + '(' + N + ') is every point whose distance to ' + N + ' is at most k-distance(' + N + ') = ' + fx(kd) + ': <b>' + names.join(', ') + '</b> (' + names.length + ' point' + (names.length === 1 ? '' : 's') + (e.tied ? ', one more than k = ' + k + ' because of the tie: the textbook definition keeps every tied point' : '') + ').');
    }
    if (upto >= 3) {
      out.push('<b>Step 3: reachability distance.</b> From ' + N + ' to each neighbour o: reach-dist(' + N + ', o) = max(k-distance(o), d(' + N + ', o)).<br>' + e.neighbours.map((o) => nm(o.j) + ': max(' + fx(o.kDistOther) + ', ' + fx(o.dist) + ') = <b>' + fx(o.reach) + '</b>' + (o.kDistOther > o.dist + 1e-9 ? ' <i>(' + nm(o.j) + '\'s own k-distance is larger, so it replaces the distance)</i>' : '')).join('<br>'));
    }
    if (upto >= 4) {
      const rs = e.neighbours.map((o) => fx(o.reach));
      out.push('<b>Step 4: local reachability density.</b> lrd(' + N + ') = 1 / mean of the reach-dists = 1 / ' + (rs.length > 1 ? '((' + rs.join(' + ') + ') / ' + rs.length + ')' : rs[0]) + ' = 1 / ' + fx(e.meanReach) + ' = <b>' + f4(e.lrd) + '</b>. The shorter the reach-dists, the bigger the density.');
    }
    if (upto >= 5) {
      const v = e.lof, verdict = v > 1.15 ? N + ' is ' + fx(v, 2) + ' times less dense than its neighbours' : v < 0.87 ? N + ' is denser than its neighbours' : N + ' is about as dense as its neighbours';
      out.push('<b>Step 5: LOF.</b> Compare each neighbour\'s density with ' + N + '\'s own (from the unrounded lrd):<br>' + e.neighbours.map((o) => 'lrd(' + nm(o.j) + ') / lrd(' + N + ') = ' + f4(o.lrdOther) + ' / ' + f4(e.lrd) + ' = ' + f4(o.ratio)).join('<br>') + '<br>LOF(' + N + ') = mean = <b>' + f3(v) + '</b>. About 1 means "as dense as my neighbours"; here ' + verdict + '.');
    }
    return out;
  }
  /** the rows of the comparison of points a and b: {head, rows, text} (every number from the same solve) */
  function compare(S, a, b) {
    const { xs, res } = S, A = ML.lofExplain(res, a), B = ML.lofExplain(res, b), near = (i) => distList(xs, i)[0].d;
    const nbs = (e) => e.neighbours.map((o) => nm(o.j)).join(', '), avgLrd = (e) => e.meanLrdOther;
    const rows = [['Position', String(xs[a]), String(xs[b])], ['Distance to its nearest point', fx(near(a)), fx(near(b))], ['Neighbours N' + S.k, nbs(A), nbs(B)],
      ['Mean reach-dist to its neighbours', fx(A.meanReach), fx(B.meanReach)], ['Its lrd (1 / mean reach-dist)', f4(A.lrd), f4(B.lrd)], ['Its neighbours\' average lrd', f4(avgLrd(A)), f4(avgLrd(B))],
      [{ text: 'LOF = neighbours\' average lrd / its own lrd', strong: true }, { text: f3(A.lof), strong: true }, { text: f3(B.lof), strong: true }]];
    const na = near(a), nb = near(b), A_ = nm(a), B_ = nm(b);
    const text = '<b>' + A_ + '</b> is ' + fx(na) + ' from its nearest point and <b>' + B_ + '</b> is ' + fx(nb) + (Math.abs(na - nb) < 1e-9 ? ', the same distance' : '') + ', yet LOF(' + A_ + ') = ' + f3(A.lof) + ' and LOF(' + B_ + ') = ' + f3(B.lof) + '. The difference is in the neighbours. ' +
      A_ + '\'s neighbours (' + nbs(A) + ') have an average lrd of ' + f4(avgLrd(A)) + ' and ' + A_ + ' itself has ' + f4(A.lrd) + ': ratio ' + f3(A.lof) + '. ' + B_ + '\'s neighbours (' + nbs(B) + ') have an average lrd of ' + f4(avgLrd(B)) + ' and ' + B_ + ' itself has ' + f4(B.lrd) + ': ratio ' + f3(B.lof) + '. LOF does not ask "how far is the nearest point?" but "is this point much sparser than the points around it?".';
    return { head: ['', A_, B_], rows, text };
  }
  /** the note about distance ties for the current positions (an empty tie list gives the all-clear) */
  function tieText(S) {
    if (!S.ties.length) return '<b>No distance ties.</b> Every point has exactly k = ' + S.k + ' neighbours, so these numbers equal scikit-learn\'s <code>LocalOutlierFactor(n_neighbors=' + S.k + ')</code> exactly.';
    return '<b>Distance tie.</b> ' + S.ties.map((t) => nm(t.i) + ' has ' + t.count + ' neighbours, not k = ' + S.k + ': ' + list(t.at.map(nm)) + (t.at.length === 2 ? ' are both ' : ' are all ') + fx(t.kd) + ' away, so the ' + ord(S.k) + ' nearest point is tied').join('. ') +
      '. This page uses the textbook definition and keeps every tied point. scikit-learn keeps exactly k = ' + S.k + ' neighbours, so its LOF differs for the tied points and for the points that use them as neighbours. Move one point by 1 to break the tie.';
  }
  const API = { NAMES, BASE, XMIN, XMAX, STEPS, solve, moved, nextFree, explainLines, compare, tieText, distList, fx };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('anomaly/lof-steps');
  const h = UI.h;
  let k = 2, step = 5, sel = 4, xs = BASE.slice(), S = null, drag = -1, cmpA = 4, cmpB = 6;
  const geom = { lineY: 0, r: 8 };

  document.head.append(h('style', { text: '.lofs-steps{margin:2px 6px 8px}.lofs-steps .btn.on{background:var(--accent);color:var(--accent-ink);border-color:transparent}.lofs-math{margin:8px 6px 0;padding:0;list-style:none;font-size:14.5px;color:var(--ink2)}.lofs-math li{margin:0 0 10px;padding:0 0 10px;border-bottom:1px solid var(--line)}.lofs-math li:last-child{border-bottom:0;margin-bottom:0;padding-bottom:0}.lofs-math b{color:var(--ink)}.lofs-math sub{font-size:.8em}.lofs-cmp p{margin:8px 6px 0}.lofs-tie{margin:8px 6px 0}.lofs-hint{margin:6px 6px 0}' }));

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'The page opens with E at 12, 5 away from D, and LOF(E) = 3.667 (k = 2). Now suppose E moves to <b>8</b>, right next to D, so it sits at the end of a row of five evenly spaced points. What is LOF(E) then?',
    options: ['Still about 3.7', 'Close to 1', 'Below 0.5'], answer: 1, reveal: '',
    onReveal() {
      const a = moved(BASE, 4, 8); xs = a; sel = 4; k = 2; kSeg.set(2); step = 5; solveAll(); syncControls(); render();
      box.querySelector('.reveal').innerHTML = '<b>Close to 1</b> (exactly 1.250). At 8 the points 4, 5, 6, 7, 8 are evenly spaced, so E is as dense as its neighbours D and C, apart from the small end effect: A, B, D and E all read 1.250 and the middle point C reads 0.667. The page now shows E at 8: read the table, then press <i>Reset the eight points</i>.';
    },
  });

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'Settings');
  const kSeg = UI.seg(c1, { label: 'k (how many neighbours)', value: k, options: [{ value: 2, label: 'k = 2' }, { value: 3, label: 'k = 3' }], onChange(v) { k = +v; solveAll(); render(); }, help: 'k = 2 is the by-hand case of the class. k = 3 changes every number.' });
  const ptSeg = UI.seg(c1, { label: 'Selected point (or click a point on the plot)', value: sel, options: NAMES.map((t, i) => ({ value: i, label: t })), onChange(v) { selectPoint(+v); } });
  const posS = UI.slider(c1, { label: 'Position of the selected point (or drag it)', min: XMIN, max: XMAX, step: 1, value: xs[sel], fmt: (v) => String(Math.round(v)), onInput(v) { setPos(sel, Math.round(v)); }, help: 'Positions are whole numbers, so you can redo the arithmetic by hand.' });
  UI.buttons(c1, [{ id: 'reset', label: 'Reset the eight points', onClick() { xs = BASE.slice(); solveAll(); syncControls(); render(); } }]);
  const c2 = UI.panel(side, 'The selected point');
  const RD = UI.read(c2, [{ id: 'pt', label: 'Point' }, { id: 'kd', label: 'k-distance' }, { id: 'nb', label: 'Neighbours' }, { id: 'mr', label: 'Mean reach-dist' }, { id: 'lrd', label: 'lrd' }, { id: 'lof', label: 'LOF' }, { id: 'top', label: 'Highest LOF in the data' }, { id: 'order', label: 'Order, highest first' }]);
  UI.note(c2, 'Values for steps you have not reached yet show a dash. LOF near 1 means as dense as the neighbours.');

  /* ----- stage: the plot with the step buttons above it ----- */
  const plot = UI.plotCard(stage, 'Eight points on a number line', { xlim: [XMIN - 0.8, XMAX + 0.8], ylim: [0, 1], aspectFn: (w) => (w < 520 ? 1.35 : 3.1), margin: { l: 12, r: 12, t: 10, b: 8 }, interactive: true, label: 'Eight points on a number line' },
    'Drag a point along the line, or click the plot, press the up and down arrows to choose a point and the left and right arrows to move it (shift: 5 steps). The numbers under the points belong to the step you have reached.');
  plot.plot.canvas.style.touchAction = 'pan-y';
  const sb = UI.buttons(plot.card, [{ id: 'start', label: 'Start over', onClick() { step = 0; render(); } }, { id: 'next', label: 'Next step ▶', primary: true, onClick() { step = Math.min(5, step + 1); render(); } }].concat(STEPS.map((s, q) => ({ id: 's' + (q + 1), label: s.label, onClick() { step = q + 1; render(); } }))));
  const bar = sb.start.parentNode; bar.classList.add('lofs-steps'); plot.host.before(bar);
  const legendBox = h('div'), tieNote = h('p', { class: 'note callout lofs-tie', 'aria-live': 'polite' }); plot.cap.before(legendBox, tieNote);

  /* ----- stage: the arithmetic ----- */
  const mathCard = UI.panel(stage, 'The arithmetic of the selected point');
  const mathTitle = UI.note(mathCard, '');
  const math = h('ol', { class: 'lofs-math', 'aria-live': 'polite' }); mathCard.append(math);

  /* ----- stage: compare two points ----- */
  const cmpCard = UI.panel(stage, 'Compare two points (try E and G)'); cmpCard.classList.add('lofs-cmp');
  const crow = h('div', { class: 'ctlrow' }); cmpCard.append(crow);
  const optsAll = NAMES.map((t, i) => ({ value: String(i), label: t + (i === 4 ? ' (the outlier of the class example)' : '') }));
  const selA = UI.select(crow, { label: 'Compare', value: String(cmpA), options: optsAll, onChange(v) { cmpA = +v; renderCompare(); } });
  const selB = UI.select(crow, { label: 'with', value: String(cmpB), options: optsAll, onChange(v) { cmpB = +v; renderCompare(); } });
  const cmpTable = ANO.table(cmpCard, { caption: 'Two points compared' });
  const cmpNote = UI.note(cmpCard, ''); cmpNote.style.marginTop = '8px';

  /* ----- stage: the table ----- */
  const tcard = UI.panel(stage, 'Every point'); UI.note(tcard, 'Click a row to select a point. A column fills in when you reach its step. Distances are on the number line.');
  const table = ANO.table(tcard, { caption: 'k-distance, neighbours, reach-dist, lrd and LOF of every point', onRow(i) { selectPoint(i); } });

  /* ----- state changes ----- */
  function solveAll() { S = solve(xs, k); }
  function syncControls() { kSeg.set(k); ptSeg.set(sel); posS.set(xs[sel]); }
  function selectPoint(i) { if (i < 0 || i > 7) return; sel = i; syncControls(); render(); }
  function setPos(i, x) { const a = moved(xs, i, x); if (!a) { posS.set(xs[i]); return false; } xs = a; solveAll(); syncControls(); render(); return true; }

  /* ----- what is on screen now ----- */
  function value(i, st) { const R = S.res; return st === 1 ? fx(R.kDistance[i], 3) : st === 2 ? String(R.neighbours[i].length) : st === 3 ? fx(R.sumReach[i] / R.neighbours[i].length, 3) : st === 4 ? f4(R.lrd[i]) : f3(R.lof[i]); }
  function render() {
    const R = S.res, i = sel, e = ML.lofExplain(R, i), N = NAMES[i], top = S.order[0];
    const at = (s, text) => (step >= s ? text : '–');
    RD.set('pt', N + ' (at ' + xs[i] + ')'); RD.set('kd', at(1, fx(R.kDistance[i], 3))); RD.set('nb', at(2, e.neighbours.map((o) => NAMES[o.j]).join(', '))); RD.set('mr', at(3, fx(e.meanReach, 3))); RD.set('lrd', at(4, f4(e.lrd))); RD.set('lof', at(5, f3(e.lof)));
    RD.set('top', at(5, NAMES[top] + ', ' + f3(R.lof[top]))); RD.set('order', at(5, S.order.map((j) => NAMES[j]).join(', ')));
    sb.next.disabled = step >= 5; sb.start.disabled = step === 0; STEPS.forEach((s, q) => { const b = sb['s' + (q + 1)]; b.classList.toggle('on', step === q + 1); b.setAttribute('aria-pressed', step === q + 1 ? 'true' : 'false'); });
    mathTitle.innerHTML = '<b>' + N + '</b> at ' + xs[i] + ', k = ' + k + '. ' + (step === 0 ? 'Nothing is computed yet: press <b>Next step</b>.' : 'One line for each step you have reached; the same arithmetic for every point, so click another point to see it.');
    math.textContent = ''; explainLines(S, i, step).forEach((html) => math.append(h('li', { html })));
    tieNote.innerHTML = tieText(S);
    renderCompare(); renderTable();
    plot.plot.setLabel('Eight points on a number line at ' + xs.map((v, j) => NAMES[j] + ' ' + v).join(', ') + ', k = ' + k + '. Selected ' + N + '. ' + (step >= 5 ? 'LOF: ' + xs.map((v, j) => NAMES[j] + ' ' + f3(R.lof[j])).join(', ') : 'Step ' + step + ' of 5.'));
    plot.plot.redraw();
  }
  function renderCompare() {
    selA.set(String(cmpA)); selB.set(String(cmpB));
    if (cmpA === cmpB) { cmpTable.set(['', NAMES[cmpA]], []); cmpNote.innerHTML = 'Choose two different points to compare them.'; return; }
    const c = compare(S, cmpA, cmpB); cmpTable.set(c.head, c.rows); cmpNote.innerHTML = c.text;
  }
  function renderTable() {
    const R = S.res, top = S.order[0], rows = NAMES.map((t, i) => {
      const nb = R.neighbours[i].map((j) => NAMES[j]).join(', '), tied = R.neighbours[i].length > k;
      return [{ text: t, strong: true }, String(xs[i]), step >= 1 ? fx(R.kDistance[i], 3) : '–', step >= 2 ? { text: nb + (tied ? ' (tie)' : ''), title: tied ? 'More than k neighbours because of a tie' : null } : '–', step >= 3 ? fx(R.sumReach[i] / R.neighbours[i].length, 3) : '–', step >= 4 ? f4(R.lrd[i]) : '–', step >= 5 ? { text: f3(R.lof[i]), strong: i === top } : '–'];
    });
    table.set(['Point', 'Position', 'k-distance', 'Neighbours N' + k, 'Mean reach-dist', 'lrd', 'LOF'], rows, { selected: sel });
  }
  let legendSig = '';
  function renderLegend() {
    const sig = UI.themeMode() + (document.documentElement.getAttribute('data-theme') || ''); if (sig === legendSig && legendBox.firstChild) return; legendSig = sig; legendBox.textContent = '';
    const col = UI.colors(), sv = (inner) => { const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); s.setAttribute('viewBox', '0 0 14 14'); s.setAttribute('aria-hidden', 'true'); s.innerHTML = inner; return s; };
    const lg = UI.legend(legendBox, [{ label: 'Selected point', color: UI.cls(1).color, shape: 'diamond' }, { label: 'Other points', color: UI.cls(0).color, shape: 'circle' }]);
    lg.append(h('span', null, sv('<circle cx="7" cy="7" r="5.2" fill="none" stroke="var(--ink)" stroke-width="1.8"/>'), 'ring: neighbour of the selected point'), h('span', null, sv('<rect x="1" y="3" width="12" height="8" fill="var(--c2)" fill-opacity="0.25" stroke="var(--c2)" stroke-dasharray="2 2"/>'), 'band: within the k-distance (steps 1 and 2)'));
  }
  window.addEventListener('themechange', () => { legendSig = ''; renderLegend(); });

  /* ----- drawing ----- */
  plot.plot.draw = (p) => {
    if (!S) return; const c = p.ctx, col = p.col, R = S.res, ff = getComputedStyle(document.body).fontFamily, base = p.m.t + p.ph, small = p.W < 520, lineY = base - (small ? 116 : 92);
    const ppu = p.pw / (p.vx[1] - p.vx[0]), r = Math.max(4.2, Math.min(9, ppu * 0.38)), sc = UI.cls(1).color, bc = UI.cls(0).color; geom.lineY = lineY; geom.r = r;
    // grid every 5, numbers at the bottom
    c.save(); c.lineWidth = 1; c.strokeStyle = col.grid; c.beginPath(); for (let v = 0; v <= XMAX; v += 5) { const x = Math.round(p.X(v)) + 0.5; c.moveTo(x, p.m.t); c.lineTo(x, base); } c.stroke();
    c.fillStyle = col.muted; c.font = '11.5px ' + ff; c.textAlign = 'center'; c.textBaseline = 'alphabetic'; for (let v = 0; v <= XMAX; v += 5) c.fillText(String(v), p.X(v), base - 4);
    c.strokeStyle = col.axis; c.lineWidth = 2; c.beginPath(); c.moveTo(p.X(XMIN) - 8, lineY); c.lineTo(p.X(XMAX) + 8, lineY); c.stroke();
    c.lineWidth = 1; c.beginPath(); for (let v = XMIN; v <= XMAX; v++) { const x = p.X(v); c.moveTo(x, lineY - 3.5); c.lineTo(x, lineY + 3.5); } c.stroke(); c.restore();
    const e = ML.lofExplain(R, sel), px = (i) => p.X(xs[i]), kdSel = R.kDistance[sel];
    const label = (text, x, y, align, o) => p.text(x, y, text, Object.assign({ px: true, align, size: small ? 11.5 : 12.5, weight: 600, halo: true, color: col.ink }, o || {}));
    // band (steps 1 and 2): everything within the k-distance of the selected point
    if (step === 1 || step === 2) {
      c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip();
      const a = p.X(xs[sel] - kdSel), b = p.X(xs[sel] + kdSel); c.fillStyle = UI.alpha(sc, 0.16); c.fillRect(a, lineY - 30, b - a, 60); c.strokeStyle = sc; c.lineWidth = 1.4; c.setLineDash([5, 4]); c.strokeRect(a, lineY - 30, b - a, 60); c.restore();
    }
    // brackets
    const bracket = (xFrom, xTo, y, color, o) => {
      o = o || {}; const a = p.X(xFrom), b = p.X(xTo); c.save(); c.strokeStyle = color; c.lineWidth = o.w || 2.2; c.beginPath();
      c.moveTo(a, y - 5); c.lineTo(a, y + 5); c.moveTo(b, y - 5); c.lineTo(b, y + 5); c.moveTo(a, y); c.lineTo(o.solidTo == null ? b : p.X(o.solidTo), y); c.stroke();
      if (o.solidTo != null) { c.setLineDash([4, 4]); c.beginPath(); c.moveTo(p.X(o.solidTo), y); c.lineTo(b, y); c.stroke(); } c.restore();
    };
    const anchored = (text, xFrom, dir, y) => { c.save(); c.font = '600 ' + (small ? 11.5 : 12.5) + 'px ' + ff; const w = c.measureText(text).width; c.restore(); let d = dir; if (d > 0 && p.X(xFrom) + 4 + w > p.W - 4) d = -1; if (d < 0 && p.X(xFrom) - 4 - w < 4) d = d === dir ? 1 : -1; label(text, p.X(xFrom) + 4 * d, y, d > 0 ? 'left' : 'right'); };
    if (step === 1) {
      const kth = distList(xs, sel)[k - 1], dir = Math.sign(xs[kth.j] - xs[sel]) || 1, y = lineY - 48; bracket(xs[sel], xs[sel] + dir * kdSel, y, sc);
      anchored('k-distance = ' + fx(kdSel), xs[sel], dir, y - 12);
    }
    if (step === 3) {
      e.neighbours.forEach((o, q) => { const dir = Math.sign(xs[o.j] - xs[sel]) || 1, y = lineY - 48 - 24 * q; bracket(xs[sel], xs[sel] + dir * o.reach, y, sc, { solidTo: o.reach > o.dist + 1e-9 ? xs[sel] + dir * o.dist : null }); anchored(NAMES[o.j] + ': max(' + fx(o.kDistOther) + ', ' + fx(o.dist) + ') = ' + fx(o.reach), xs[sel], dir, y - 12); });
    }
    // points: letters above, markers, rings on the neighbours of the selected point
    if (step >= 2) { c.save(); c.strokeStyle = col.ink; c.lineWidth = 2; for (const o of e.neighbours) { c.beginPath(); c.arc(px(o.j), lineY, r + 5, 0, 2 * Math.PI); c.stroke(); } c.restore(); }
    for (let i = 0; i < xs.length; i++) {
      const isSel = i === sel; UI.markerPath(c, isSel ? 'diamond' : 'circle', px(i), lineY, isSel ? r * 1.15 : r); c.fillStyle = isSel ? sc : bc; c.fill(); c.lineWidth = 1.6; c.strokeStyle = col.surface; c.stroke();
      label(NAMES[i], px(i), lineY - r - 11, 'center', { size: small ? 11.5 : 13.5, weight: 700 });
    }
    if (step >= 1) { // the number of the step under every point, staggered in rows so close points do not overlap
      c.save(); c.font = '600 ' + (small ? 11 : 12) + 'px ' + ff; const items = xs.map((v, i) => { const t = value(i, step); return { i, t, x: px(i), w: c.measureText(t).width }; }).sort((a, b) => a.x - b.x), rows = [];
      for (const it of items) { let row = 0; while ((rows[row] || -1e9) > it.x - it.w / 2 - 3) row++; rows[row] = it.x + it.w / 2; it.row = row; }
      c.restore(); for (const it of items) label(it.t, it.x, lineY + 22 + it.row * (small ? 15 : 17), 'center', { color: it.i === sel ? col.ink : col.ink2, weight: it.i === sel ? 800 : 600, halo: false });
    }
    p.text(p.m.l + 6, p.m.t + 12, step === 0 ? 'Press Next step to begin.' : 'Under each point: ' + STEPS[step - 1].title + (step === 3 ? ' (mean of the reach-dists)' : ''), { px: true, size: 12, weight: 600, color: col.muted });
  };
  const pickPoint = (e) => {
    let best = -1, bd = Infinity; const lim = Math.max(15, geom.r + 7);
    for (let i = 0; i < xs.length; i++) { const dx = Math.abs(e.px - plot.plot.X(xs[i])); if (dx <= lim && Math.abs(e.py - geom.lineY) <= 90 && (dx < bd || (dx === bd && i === sel))) { bd = dx; best = i; } }
    return best;
  };
  plot.plot.on('down', (e) => { const i = pickPoint(e); if (i < 0) return false; selectPoint(i); drag = i; plot.plot.canvas.style.cursor = 'grabbing'; return true; });
  plot.plot.on('move', (e) => { if (drag < 0) return; const x = Math.max(XMIN, Math.min(XMAX, Math.round(e.x))); if (x !== xs[drag]) { const a = moved(xs, drag, x); if (a) { xs = a; solveAll(); syncControls(); render(); } } });
  plot.plot.on('up', () => { drag = -1; plot.plot.canvas.style.cursor = ''; });
  plot.plot.on('hover', (e) => { plot.plot.canvas.style.cursor = pickPoint(e) >= 0 ? 'grab' : ''; });
  plot.plot.canvas.addEventListener('keydown', (ev) => {
    const key = ev.key; if (key === 'ArrowUp' || key === 'ArrowDown') { selectPoint((sel + (key === 'ArrowDown' ? 1 : 7)) % 8); ev.preventDefault(); return; }
    if (key === 'ArrowLeft' || key === 'ArrowRight') { const x = nextFree(xs, sel, key === 'ArrowRight' ? 1 : -1, ev.shiftKey ? 5 : 1); if (x != null) setPos(sel, x); ev.preventDefault(); }
  });

  solveAll(); renderLegend(); syncControls(); render();
})();
