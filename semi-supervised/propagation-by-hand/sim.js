/* Session 12, propagation-by-hand: label propagation on six nodes (a TOY made by us), one round at a time.
 * Graph: two triangles a1-a2-a3 and b1-b2-b3 (every edge weight 1) joined by a bridge a3-b1 (weight 0.2 by default). a1 is labelled +1 and b3 is labelled -1; the other four nodes start at 0 ("no idea yet").
 * CLAMPED PROPAGATION (the by-hand rule of slides 12 and 13): every free node becomes the weighted average of its neighbours' scores, f_i = sum_j W_ij f_j / sum_j W_ij; a1 and b3 keep +1 and -1.
 *   Numbers: round 1 a2 0.5, a3 0.4545; round 10 a2 0.8945, a3 0.7893; converged 0.8947 and 0.7895 (bridge 0.2); with bridge 1 converged 0.7143 and 0.4286 (findings12.json, ML.avgPropagation).
 * SPREADING (alpha): f <- alpha S f + (1 - alpha) y0 with S = D^-1/2 W D^-1/2, y0 = +1, -1 and 0: even the labelled nodes may change (ML.signedSpreading).
 * scikit-learn's LabelPropagation keeps TWO columns (one per class) and divides each row by its sum after every round, so its round-1 numbers differ (a2 gets 1.0, not 0.5); it ends with the same signs.
 * "Converged" on this page means the largest change in one round is below 1e-9. Nothing on this page is random. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const NAMES = ['a1', 'a2', 'a3', 'b1', 'b2', 'b3'], FIXED = ML.GRAPH_TOY_FIXED, Y0 = FIXED.map((v) => (v == null ? 0 : v)), MAXR = 6000, TOL = 1e-9, ROUNDS = [0, 1, 2, 3, 5, 10], EPS0 = 1e-12;
  /** all the rounds of one setting: hist[r] = the six scores after round r (hist[0] = the start); conv = the round at which the largest change fell below 1e-9 (null if not within MAXR rounds) */
  function build(mode, bridge, alpha) {
    const W = ML.graphToyW(bridge), res = mode === 'spread' ? ML.signedSpreading(W, FIXED, { alpha, rounds: MAXR, tol: TOL }) : ML.avgPropagation(W, FIXED, { rounds: MAXR, tol: TOL });
    const hist = res.history, last = hist.length - 1, conv = res.converged ? last : null, sg = (v) => (Math.abs(v) < EPS0 ? 0 : v > 0 ? 1 : -1), fin = Array.from(hist[last], sg);
    let sf = last; while (sf > 0 && Array.from(hist[sf - 1], sg).every((v, i) => v === fin[i])) sf--;
    return { mode, bridge, alpha, W, hist, last, conv, signsFinal: sf, finalSigns: fin };
  }
  /** how many of the six signs match the groups (a1 a2 a3 are group A = +, b1 b2 b3 are group B = -); a score of 0 counts as no answer */
  function signsRight(f) { let n = 0; for (let i = 0; i < 6; i++) { const v = f[i]; if ((i < 3 && v > EPS0) || (i >= 3 && v < -EPS0)) n++; } return n; }
  const pred = (v) => (v > EPS0 ? 'A' : v < -EPS0 ? 'B' : '?');
  /** the arithmetic of one free node in clamped propagation: the neighbours, their weights and scores of round r - 1 (ML.avgPropagationExplain) */
  function explainClamped(W, f, i) { return ML.avgPropagationExplain(W, f, i); }
  /** the arithmetic of one node in spreading: alpha * sum_j (W_ij / sqrt(d_i d_j)) f_j + (1 - alpha) y0_i, which must equal the next round of ML.signedSpreading */
  function explainSpread(W, f, i, alpha) {
    const n = W.length, d = W.map((row, a) => row.reduce((s, v, b) => (a === b ? s : s + v), 0)), terms = []; let sum = 0;
    for (let j = 0; j < n; j++) { if (j === i || !(W[i][j] > 0)) continue; const s = W[i][j] / Math.sqrt(d[i] * d[j]); terms.push({ j, w: W[i][j], s, score: f[j], product: s * f[j] }); sum += s * f[j]; }
    return { i, terms, sum, aSum: alpha * sum, yi: Y0[i], yPart: (1 - alpha) * Y0[i], value: alpha * sum + (1 - alpha) * Y0[i], d };
  }
  const API = { NAMES, FIXED, Y0, MAXR, TOL, ROUNDS, build, signsRight, pred, explainClamped, explainSpread };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('semi-supervised/propagation-by-hand'), h = UI.h;
  const n0 = SSL.n, f4 = (x) => SSL.f(x, 4), f3 = (x) => SSL.f(x, 3), f2 = (x) => SSL.f(x, 2), small = innerWidth < 560, DEC = 4;
  let mode = 'clamped', bridge = 0.2, alpha = 0.2, r = 0, sel = 2, atEnd = false, B = build('clamped', bridge, alpha), hit = null, nodeLay = null, msg = '';

  document.head.append(h('style', { text: '.pb-side .ctl label.check{justify-content:flex-start}.pb-side dl.read{grid-template-columns:minmax(0,1fr);gap:0}.pb-side dl.read dt{margin-top:9px;font-size:13px;color:var(--muted)}.pb-side dl.read dt:first-child{margin-top:0}.pb-side dl.read dd{text-align:left}.pb-msg{margin:0}.pb-cap{margin:6px 6px 0}.pb-ar p{margin:8px 6px 4px;color:var(--ink2);font-size:14.5px}.pb-ar p b{color:var(--ink)}.pb-ar .eq{font-family:var(--mono);font-size:13.5px;color:var(--ink);background:var(--surface);border-radius:8px;padding:8px 10px;margin:8px 6px;overflow-x:auto;white-space:nowrap}.pb-glyph{display:inline-block;width:1.1em;text-align:center}.pb-tbl td,.pb-tbl th{white-space:nowrap}.stage div.tablewrap{position:relative}.pb-ar [hidden],.pb-side .ctl[hidden]{display:none!important}' }));
  side.classList.add('pb-side');

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'The bridge between a3 and b1 has weight <b>0.2</b>. a1 is labelled +1 and b3 is labelled −1. After many rounds a3 settles at <b>0.7895</b>. Now the bridge gets weight <b>1</b>: as strong as every other edge. Where does a3 settle?',
    options: ['Higher than 0.79: a3 has more friends now', 'About the same, 0.79', 'Lower, around 0.43: group B pulls on a3 harder'], answer: 2,
    reveal: 'a3 settles at <b>0.4286</b> and a2 at <b>0.7143</b>. With a strong bridge a3 listens to b1 (a node of group B with a negative score) as much as to a2 and a1, so its average falls. The signs are still right: a3 stays above 0, only less sure. Try it: set the bridge to 1 and press Run to convergence.',
  });

  /* ----- controls ----- */
  const cR = UI.panel(side, 'The rule and the graph');
  const modeSeg = UI.seg(cR, { label: 'Rule', value: mode, options: [{ value: 'clamped', label: 'Clamped (propagation)' }, { value: 'spread', label: 'Spreading (alpha)' }], onChange(v) { mode = v; rebuild(); },
    help: 'Clamped: a1 and b3 keep +1 and −1 forever. Spreading: they are only pulled back to +1 and −1 with strength 1 − alpha, so they may change.' });
  const alphaS = UI.slider(cR, { label: 'Alpha (spreading only)', min: 0.05, max: 0.99, step: 0.01, value: alpha, fmt: (v) => (+v).toFixed(2), onInput(v) { alpha = Math.round(v * 100) / 100; rebuild(); }, help: 'Alpha near 0: each node trusts its own start value. Alpha near 1: each node trusts its neighbours.' });
  const bridgeS = UI.slider(cR, { label: 'Weight of the bridge a3 to b1', min: 0.05, max: 1, step: 0.05, value: bridge, fmt: (v) => (+v).toFixed(2), onInput(v) { bridge = Math.round(v * 100) / 100; rebuild(); } });
  UI.buttons(cR, [{ id: 'b02', label: 'Bridge 0.2', onClick() { bridge = 0.2; bridgeS.set(bridge); rebuild(); } }, { id: 'b1', label: 'Bridge 1', onClick() { bridge = 1; bridgeS.set(bridge); rebuild(); } }]);
  const cB = UI.panel(side, 'Rounds');
  const btn = UI.buttons(cB, [{ id: 'step', label: 'Step', primary: true, onClick() { go(r + 1); } }, { id: 'run10', label: 'Run 10', onClick() { go(r + 10); } }, { id: 'conv', label: 'Run to convergence', onClick() { atEnd = true; go(B.last); } }, { id: 'reset', label: 'Reset', onClick() { atEnd = false; go(0); } }]);
  const nodeSeg = UI.seg(cB, { label: 'Node whose arithmetic you see (or click it in the picture)', value: String(sel), options: NAMES.map((nm, i) => ({ value: String(i), label: nm })), onChange(v) { sel = +v; refresh(); } });
  const cRead = UI.panel(side, 'At this round');
  const RD = UI.read(cRead, [{ id: 'round', label: 'Round' }, { id: 'now', label: 'a2 and a3 now' }, { id: 'right', label: 'Signs that match the groups' }, { id: 'conv', label: 'Converged a2 and a3 (this setting)' }, { id: 'signs', label: 'Signs are final from round', title: 'The first round after which no sign ever changes again' }, { id: 'bridge', label: 'Bridge weight a3 to b1' }]);

  /* ----- stage: graph, message, arithmetic, curves, table ----- */
  const gp = UI.plotCard(stage, 'Six nodes, two labels', { interactive: true, aspectFn: (w) => (w < 520 ? 1.15 : 2.05), margin: { l: 10, r: 10, t: 12, b: 10 }, label: 'Graph of six nodes a1 to b3 with their scores' },
    '<b>' + SSL.NOTE_TOY + '</b> A star marks a labelled node. Circle and blue: a positive score, group A. Triangle and orange: a negative score, group B. The fill grows with the size of the score; a node at exactly 0 is drawn as a faint circle. The number on an edge is its weight (an edge with no number has weight 1). The picture rounds the scores; the readouts, the arithmetic and the table show 4 decimals.');
  gp.plot.canvas.style.touchAction = 'pan-y';
  const msgEl = UI.note(stage, '', 'callout'); msgEl.classList.add('pb-msg'); msgEl.setAttribute('aria-live', 'polite');
  const arCard = UI.panel(stage, 'The arithmetic', 'pb-ar');
  const arHead = arCard.querySelector('h3'), arIntro = h('p'), arTable = SSL.table(arCard, { caption: 'The neighbours of the picked node, their weights and their scores' }), arEq = h('div', { class: 'eq', tabindex: '0', role: 'group', 'aria-label': 'The sum written out' }), arOut = h('p');
  arCard.insertBefore(arIntro, arTable.wrap); arCard.append(arEq, arOut);
  const cvCard = UI.plotCard(stage, 'a2 and a3, round by round', { interactive: false, aspectFn: (w) => (w < 520 ? 1.35 : 2.6), margin: { l: 52, r: 14, t: 14, b: 42 }, label: 'Line chart of the scores of a2 and a3 by round' },
    'The mirror nodes b2 and b1 have the same curves with the sign flipped (the toy is symmetric). The dotted vertical line is the round you are at; the dashed lines are the converged values.');
  cvCard.plot.canvas.style.touchAction = 'pan-y';
  const cvLeg = h('div'); cvCard.card.insertBefore(cvLeg, cvCard.cap);
  const tCard = UI.panel(stage, 'Scores by round');
  const tbl = SSL.table(tCard, { caption: 'Scores of the six nodes at chosen rounds' }); tbl.el.classList.add('pb-tbl');
  UI.note(tCard, 'A row appears when you reach its round. ● blue = positive, ▲ orange = negative, ○ = exactly 0 (no idea yet). "Signs that match" counts nodes whose sign agrees with their group: a1, a2, a3 should be positive, b1, b2, b3 negative. The groups are our own construction (a toy), so the page knows the right answer; a real graph does not.').classList.add('pb-cap');
  UI.note(tCard, '<b>How this differs from scikit-learn.</b> LabelPropagation in scikit-learn keeps two columns (one per class) and divides every row by its sum after each round, so in round 1 a2 gets 1.0 and not 0.5, and the sizes in the table are not the same. At convergence its probability for group A is (1 + score) ÷ 2: for a2 with the default bridge, (1 + 0.8947) ÷ 2 = 0.9474, so the final answers agree on that scale and the signs agree from round 1. LabelSpreading in scikit-learn also keeps two columns, so its sizes differ from the single column here, but its signs agree too.').classList.add('pb-cap');

  /* ----- state changes ----- */
  function go(to) { r = Math.max(0, Math.min(B.last, to)); msg = ''; refresh(); }
  function rebuild() { B = build(mode, bridge, alpha); if (atEnd) r = B.last; else r = Math.min(r, B.last); msg = ''; alphaS.el.hidden = mode !== 'spread'; refresh(); }
  const fmtv = (v) => f4(v), dig = (v) => SSL.f(v, DEC);

  function refresh() {
    const f = B.hist[r], conv = B.conv, right = signsRight(f), cf = B.hist[B.last];
    modeSeg.set(mode); nodeSeg.set(String(sel)); alphaS.el.hidden = mode !== 'spread';
    const done = r >= B.last;
    btn.step.disabled = done; btn.run10.disabled = done; btn.conv.disabled = done;
    RD.set('round', r + (conv != null && r === conv ? ' (converged)' : '')); RD.set('now', fmtv(f[1]) + ' and ' + fmtv(f[2])); RD.set('right', right + ' of 6', right === 6 ? 'good' : right <= 2 ? 'bad' : 'warn');
    RD.set('conv', fmtv(cf[1]) + ' and ' + fmtv(cf[2]) + (conv != null ? ' (round ' + conv + ')' : ' (not converged in ' + n0(MAXR) + ' rounds)')); RD.set('signs', B.signsFinal === 0 ? '0' : String(B.signsFinal)); RD.set('bridge', f2(bridge) + (mode === 'spread' ? ' · alpha ' + f2(alpha) : ''));
    msgEl.innerHTML = message(f, right);
    gp.plot.setLabel('Six nodes at round ' + r + ': ' + NAMES.map((nm, i) => nm + ' ' + f4(f[i])).join(', '));
    gp.plot.redraw(); cvCard.plot.redraw(); renderArith(); renderTable(); renderCurveLegend();
  }
  function message(f, right) {
    if (msg) return '<b>' + msg + '</b>';
    const ruleTxt = mode === 'spread' ? 'Every node mixed its neighbours\' scores (weight alpha ' + f2(alpha) + ') with its own start value (weight ' + f2(1 - alpha) + '). Compare the signs more than the sizes: the sizes are small because only the share alpha of each round comes from the neighbours.' : 'Every free node became the average of its neighbours\' scores; a1 and b3 stayed at +1 and −1.';
    if (r === 0) return '<b>Round 0: the start.</b> Only a1 (+1) and b3 (−1) have a score. The other four nodes are at 0, which means "no idea yet". Press <b>Step</b> to do round 1.';
    const done = B.conv != null && r >= B.conv;
    if (done) return '<b>Converged at round ' + r + '.</b> Another round changes no score by more than 1e-9. a2 = ' + f4(f[1]) + ', a3 = ' + f4(f[2]) + ', b1 = ' + f4(f[3]) + ', b2 = ' + f4(f[4]) + '. ' + right + ' of 6 signs match the groups' + (right === 6 ? '. a3 and b1 sit next to the bridge, so they are less sure than a2 and b2. Move the bridge weight and watch them change.' : '.');
    return '<b>Round ' + r + '.</b> ' + ruleTxt + ' ' + right + ' of 6 signs match the groups' + (r >= B.signsFinal && right === 6 ? '; from this round on no sign changes, only the sizes of the scores.' : '.');
  }

  /* ----- the arithmetic of the picked node ----- */
  function renderArith() {
    const i = sel, nm = NAMES[i], k = Math.max(0, r - 1), fin = B.hist[k], shown = r >= 1;
    arHead.textContent = 'The arithmetic for ' + nm + (shown ? ' at round ' + r : ': the next round (round 1)');
    const labelled = FIXED[i] != null;
    if (mode === 'clamped' && labelled) {
      arIntro.innerHTML = '<b>' + nm + ' is labelled.</b> In clamped propagation a labelled node does not average anything: it keeps its label <b>' + (FIXED[i] > 0 ? '+1' : '−1') + '</b> in every round. That is what makes the labels flow into the other nodes and not the other way round.';
      arTable.wrap.hidden = true; arEq.hidden = true; arOut.hidden = true; return;
    }
    arTable.wrap.hidden = false; arEq.hidden = false; arOut.hidden = false;
    const src = r >= 1 ? 'round ' + (r - 1) : 'round 0 (the start)';
    if (mode === 'clamped') {
      const e = explainClamped(B.W, fin, i);
      arIntro.innerHTML = (shown ? '<b>' + nm + '</b> takes the <b>weighted average of its neighbours\' scores</b> from ' + src + '. ' : '<b>Round 0 is the start</b>, so ' + nm + ' has no new value yet. This is what it will compute in round 1, from the scores at round 0. ') + 'Each neighbour counts as many times as the weight of the edge.';
      arTable.set(['Neighbour', 'Weight', 'Its score (' + (r >= 1 ? 'round ' + (r - 1) : 'round 0') + ')', 'Weight × score'], e.terms.map((t) => [{ text: NAMES[t.j], strong: true }, f2(t.w).replace(/\.?0+$/, '') || '0', dig(t.score), dig(t.product)]));
      const wt = (w) => f2(w).replace(/\.?0+$/, ''), term = (t, first) => { const neg = t.score < 0 && !first, mag = neg ? SSL.f(-t.score, DEC) : dig(t.score), core = (t.w === 1 ? '' : wt(t.w) + ' × ') + mag; return first ? core : (neg ? ' − ' : ' + ') + core; };
      arEq.textContent = nm + ' = (' + e.terms.map((t, q) => term(t, q === 0)).join('') + ') / (' + e.terms.map((t) => f2(t.w).replace(/\.?0+$/, '')).join(' + ') + ') = ' + f4(e.sumProduct) + ' / ' + f2(e.sumW).replace(/\.?0+$/, '') + ' = ' + f4(e.value);
      arOut.innerHTML = nm + (shown ? ' now has ' : ' will have ') + '<b>' + f4(e.value) + '</b>' + (shown ? '.' : ' after round 1.') + (i === 2 || i === 3 ? (bridge >= 0.995 ? ' The bridge now counts as much as every other edge, so the other group has an equal say.' : ' The bridge counts only ' + f2(bridge) + ' next to the weight-1 edges, so the other group has a small say.') : '');
    } else {
      const e = explainSpread(B.W, fin, i, alpha);
      arIntro.innerHTML = (shown ? '<b>' + nm + '</b> mixes two things from ' + src + ':' : '<b>Round 0 is the start.</b> This is what ' + nm + ' will compute in round 1, from the scores at round 0:') + ' (1) its neighbours\' scores, each shrunk by the weight divided by √(d<sub>' + nm + '</sub> × d<sub>neighbour</sub>) where d is the sum of a node\'s edge weights, and (2) its own start value (+1, −1 or 0), pulling it back.';
      arTable.set(['Neighbour', 'Weight', 'Weight ÷ √(d × d)', 'Its score', 'Product'], e.terms.map((t) => [{ text: NAMES[t.j], strong: true }, f2(t.w).replace(/\.?0+$/, ''), f4(t.s), dig(t.score), dig(t.product)]));
      arEq.textContent = nm + ' = ' + f2(alpha) + ' × ' + f4(e.sum) + ' + ' + f2(1 - alpha) + ' × ' + SSL.f(e.yi, 0) + ' = ' + f4(e.aSum) + ' + ' + f4(e.yPart) + ' = ' + f4(e.value);
      arOut.innerHTML = nm + (shown ? ' now has ' : ' will have ') + '<b>' + f4(e.value) + '</b>' + (shown ? '.' : ' after round 1.') + (labelled ? ' It is labelled, so its own start value pulls it back to ' + (FIXED[i] > 0 ? '+1' : '−1') + ' with weight ' + f2(1 - alpha) + ' but it is not clamped: it is allowed to change.' : ' It is a free node: its start value is 0, so only its neighbours move it.');
    }
  }

  /* ----- table by round ----- */
  let tSig = '';
  function renderTable() {
    const col = UI.colors(), glyph = (v) => (v > EPS0 ? '<span class="pb-glyph" style="color:' + col.c[0] + '" aria-hidden="true">●</span>' : v < -EPS0 ? '<span class="pb-glyph" style="color:' + col.c[1] + '" aria-hidden="true">▲</span>' : '<span class="pb-glyph" style="color:' + col.muted + '" aria-hidden="true">○</span>');
    const rounds = ROUNDS.filter((x) => x <= r && x < B.last); if (!rounds.includes(r) && r < B.last) rounds.push(r); rounds.sort((a, b) => a - b); const rows = [];
    rounds.forEach((rr) => rows.push(rr)); if (r >= B.last) rows.push(B.last);
    const body = rows.map((rr) => {
      const f = B.hist[rr], isConv = B.conv != null && rr === B.conv, now = rr === r;
      return [{ text: (isConv ? 'converged (round ' + rr + ')' : rr === B.last && B.conv == null ? 'round ' + rr + ' (limit)' : 'round ' + rr) + (now && !isConv ? ' (now)' : ''), strong: true }]
        .concat(Array.from(f, (v, i) => ({ html: glyph(v) + '<span class="sr-only">' + (v > EPS0 ? 'positive ' : v < -EPS0 ? 'negative ' : 'zero ') + '</span>' + (v < 0 ? '−' : '') + Math.abs(v).toFixed(DEC), title: NAMES[i] + ' at round ' + rr + ': ' + f4(v) })))
        .concat([{ text: signsRight(f) + ' of 6', cls: signsRight(f) === 6 ? 'good' : signsRight(f) <= 2 ? 'bad' : 'warn' }]);
    });
    tbl.set(['Round'].concat(NAMES).concat([{ text: 'Signs that match', title: 'Nodes whose sign agrees with their group' }]), body, { highlight: rows.indexOf(r) >= 0 ? rows.indexOf(r) : rows.length - 1 });
  }

  /* ----- curves ----- */
  let curSig = '';
  function renderCurveLegend() {
    const sig = UI.themeMode() + (document.documentElement.getAttribute('data-theme') || ''); if (sig === curSig && cvLeg.firstChild) return; curSig = sig; cvLeg.textContent = '';
    SSL.curveLegend(cvLeg, [{ label: 'a2', k: 0 }, { label: 'a3', k: 2 }]);
  }
  cvCard.plot.draw = (p) => {
    const view = Math.max(12, Math.min(B.last, Math.max(r, B.conv != null ? Math.min(B.conv, 120) : 120))), xs = [], a2 = [], a3 = [];
    for (let t = 0; t <= Math.min(view, B.last); t++) { xs.push(t); a2.push(B.hist[t][1]); a3.push(B.hist[t][2]); }
    const cf = B.hist[B.last], ymax = Math.max(1, ...a2, ...a3) * 1.06;
    SSL.curves(p, [{ label: 'a2', k: 0, x: xs, mean: a2, markers: xs.length <= (small ? 16 : 45) }, { label: 'a3', k: 2, x: xs, mean: a3, markers: xs.length <= (small ? 16 : 45) }], { xlabel: 'round', ylabel: 'score', ylim: [-0.03, ymax], xlim: [0, Math.max(view, 1) * 1.02], yfmt: (v) => SSL.f(v, 1), xticks: null,
      hlines: [{ y: cf[1], label: small ? '' : 'a2 converged ' + f4(cf[1]) }, { y: cf[2], label: small ? '' : 'a3 converged ' + f4(cf[2]), dash: [3, 4] }], vline: r <= view ? { x: r } : null });
    if (r <= view && !small) p.text(p.X(r) + (r > view * 0.6 ? -5 : 5), p.m.t + 12, 'round ' + r, { px: true, align: r > view * 0.6 ? 'right' : 'left', color: p.col.ink2, size: 12, halo: true });
  };

  /* ----- the graph drawing and clicks ----- */
  gp.plot.draw = (p) => {
    const f = B.hist[r]; nodeLay = SSL.nodeGraph(p, { W: B.W, names: NAMES, scores: Array.from(f), fixed: FIXED, selected: sel, explain: sel, decimals: small ? 2 : 3 });
    p.text(p.m.l + 6, p.m.t + 8, 'Round ' + r + ' · ' + (mode === 'spread' ? 'spreading, alpha ' + f2(alpha) : 'clamped propagation') + ' · bridge ' + f2(bridge), { px: true, size: 12.5, weight: 600, color: p.col.ink2, halo: true });
  };
  gp.plot.on('down', (e) => {
    if (!nodeLay) return false; let best = -1, bd = Infinity;
    nodeLay.px.forEach((q, i) => { const d = Math.hypot(q.x - e.px, q.y - e.py); if (d < bd) { bd = d; best = i; } });
    if (best >= 0 && bd <= nodeLay.radius + 10) { sel = best; refresh(); } return false;
  });
  gp.plot.on('hover', (e) => { if (!nodeLay) return; const near = nodeLay.px.some((q) => Math.hypot(q.x - e.px, q.y - e.py) <= nodeLay.radius + 10); gp.plot.canvas.style.cursor = near ? 'pointer' : ''; });
  gp.plot.canvas.addEventListener('keydown', (ev) => {
    const d = ev.key === 'ArrowRight' || ev.key === 'ArrowDown' ? 1 : ev.key === 'ArrowLeft' || ev.key === 'ArrowUp' ? -1 : 0;
    if (ev.key === 'Enter' || ev.key === ' ') { go(r + 1); ev.preventDefault(); return; }
    if (!d) return; sel = (sel + d + 6) % 6; refresh(); ev.preventDefault();
  });
  gp.cap.append(h('span', { class: 'sr-only', text: ' Keyboard: focus the picture, press the arrow keys to pick another node and Enter for one step.' }));
  window.addEventListener('themechange', () => { curSig = ''; renderCurveLegend(); renderTable(); });

  /* ----- start ----- */
  alphaS.el.hidden = true; refresh();
})();
