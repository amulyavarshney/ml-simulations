/* Labels and the quota: this month's 5,000 SYNTHETIC listings (ids 5,001 to 10,000, 75 planted suspicious ones: bait 23, rollback 17, price typo 18, km typo 17), a budget of 50 alerts.
 * A random forest trained on the history (in which the 23 odometer rollbacks were labelled genuine) and an unsupervised detector (LOF k=75 by default) share the 50 alerts: the slider is the
 * quota of alerts taken from the detector. Every score is a pinned class score (scikit-learn 1.9.1); nothing is refitted on the page. The class numbers (quota 0, 10, 50, the other detectors,
 * the rank average) are the Session 10 supervised experiment. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const BUDGET = 50, ROW0 = 5000;
  const FORESTS = [
    { key: 'rf', name: 'Random forest on the listing features', short: 'Forest', pin: 'rf_now_half' },
    { key: 'rfs', name: 'Random forest with the three anomaly scores added as features', short: 'Forest + scores', pin: 'rf_scores_as_features_now_half' },
  ];
  const DETS = [
    { key: 'lof', name: 'LOF, k = 75', short: 'LOF k=75', pin: 'lof75' },
    { key: 'oc', name: 'One-class SVM', short: 'One-class SVM', pin: 'ocsvm_nu0.02' },
    { key: 'if', name: 'Isolation Forest', short: 'Isolation Forest', pin: 'iforest_seed0' },
  ];
  let built = null;
  /** this month's kinds, the forest and detector scores with their rankings (the detector scores are the class scores fitted on all 10,000 listings, without labels, restricted to this month) */
  function build() {
    if (built) return built;
    const L = ML.listings(), kind = L.kind.slice(ROW0), M = kind.length, all = Array.from({ length: M }, (_, i) => i), P = kind.filter((k) => k < 4).length;
    const make = (d, slice) => { const s = ML.pinnedScores(d.pin), score = slice ? s.slice(ROW0) : s; return Object.assign({}, d, { score, order: ML.rankOrder(score) }); };
    return (built = { L, kind, M, P, forests: FORESTS.map((d) => make(d, false)), dets: DETS.map((d) => make(d, true)), totals: ML.kindCounts(kind, all), history: ML.kindCounts(L.kind.slice(0, ROW0), all.slice(0, ROW0)), sweepCache: {}, avgCache: {} });
  }
  /** the 50 alerts for a quota q: the top (50 - q) of the forest, then the best q of the detector that the forest has not chosen (the rule of ML.quotaSelect, with the rankings cached) */
  function pick(fo, de, q) {
    const first = fo.order.slice(0, BUDGET - q), taken = new Set(first), rest = [];
    for (let i = 0; i < de.order.length && rest.length < q; i++) { const r = de.order[i]; if (!taken.has(r)) rest.push(r); }
    return first.concat(rest);
  }
  /** what a list of alerts finds: kinds [bait, rollback, price typo, km typo, genuine], hits, precision@50, recall, rollbacks */
  function evalRows(rows) {
    const B = build(), kinds = ML.kindCounts(B.kind, rows), hits = kinds[0] + kinds[1] + kinds[2] + kinds[3];
    return { rows, kinds, hits, n: rows.length, precision: hits / rows.length, recall: hits / B.P, rollbacks: kinds[1], falseAlarms: kinds[4] };
  }
  const byKey = (list, key) => list.find((d) => d.key === key);
  /** the result of a quota recipe */
  function quota(forestKey, detKey, q) { const B = build(); return evalRows(pick(byKey(B.forests, forestKey), byKey(B.dets, detKey), q)); }
  /** the kinds of the 50 alerts at every quota 0..50 (cached per forest and detector) */
  function sweep(forestKey, detKey) {
    const B = build(), key = forestKey + ':' + detKey; if (B.sweepCache[key]) return B.sweepCache[key];
    const fo = byKey(B.forests, forestKey), de = byKey(B.dets, detKey), out = [];
    for (let q = 0; q <= BUDGET; q++) out.push(evalRows(pick(fo, de, q)).kinds);
    return (B.sweepCache[key] = out);
  }
  /** the average of the two rank percentiles (pandas rank(pct=True)), top 50 */
  function rankAverage(forestKey, detKey) {
    const B = build(), key = forestKey + ':' + detKey; if (B.avgCache[key]) return B.avgCache[key];
    const fo = byKey(B.forests, forestKey), de = byKey(B.dets, detKey);
    return (B.avgCache[key] = evalRows(ML.topK(ML.rankAverage([fo.score, de.score]), BUDGET)));
  }
  /** where the 17 rollbacks sit in the forest's ranking and in LOF's (1 = first), for the note on the rank average */
  function rollbackRanks(forestKey, detKey) {
    const B = build(), pos = (order) => { const p = new Array(order.length); order.forEach((r, i) => { p[r] = i + 1; }); return p; };
    const fp = pos(byKey(B.forests, forestKey).order), dp = pos(byKey(B.dets, detKey).order), rows = []; for (let i = 0; i < B.M; i++) if (B.kind[i] === 1) rows.push(i);
    return { forest: rows.map((i) => fp[i]).sort((a, b) => a - b), det: rows.map((i) => dp[i]).sort((a, b) => a - b) };
  }
  const fmtPrecision = (hits, n) => { const v = hits / n; return Math.abs(v * 100 - Math.round(v * 100)) < 1e-9 ? v.toFixed(2) : v.toFixed(3); };
  const API = { BUDGET, ROW0, FORESTS, DETS, build, pick, evalRows, quota, sweep, rankAverage, rollbackRanks, fmtPrecision };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('anomaly/labels-combine');
  const h = UI.h, B = build(), P = B.P, F10 = ML.class10(), SUP = F10.supervised;
  const state = { q: 10, forest: 'rf', det: 'lof' };
  const fo = () => byKey(B.forests, state.forest), de = () => byKey(B.dets, state.det);
  const KS = [1, 0, 2, 3, 4]; // stack order from the bottom: rollbacks first, because they are the point
  const f3 = (v) => v.toFixed(3), recallText = (hits) => f3(hits / P);
  const KN = ['Bait price', 'Odometer rollback', 'Price typo', 'Km typo', 'Genuine'];

  document.head.append(h('style', { text: '.lc table.t td small,.lc table.t th small{display:block;color:var(--muted);font-size:11.5px;font-weight:500}.lc .tablewrap table{min-width:560px}.lc .swipe{display:none}@media(max-width:700px){.lc .swipe{display:block;margin:4px 6px 6px}}.lc .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin:2px 6px 4px}.lc .tile{border:1px solid var(--line);border-radius:10px;padding:8px 12px;background:var(--surface)}.lc .tile .n{font-size:26px;font-weight:700;line-height:1.2;font-variant-numeric:tabular-nums;color:var(--ink)}.lc .tile .n small{font-size:14px;font-weight:600;color:var(--muted)}.lc .tile .l{font-size:12.5px;color:var(--muted)}.lc .tile.key{border-color:var(--c2);border-width:2px}.lc .kb{margin-top:10px}.lc .cardnote{margin:8px 6px 0}.lc ul.points{margin:8px 6px 0;padding-left:20px;color:var(--ink2);font-size:14px}.lc ul.points li{margin:6px 0}.lc ul.points b{color:var(--ink)}.lc table.t tr.ref td:first-child{font-weight:600}.lc .rowtitle{font-weight:600}.lc .tablewrap td.l,.lc .tablewrap th.l{text-align:left}' }));
  stage.classList.add('lc'); side.classList.add('lc');
  const card = (title) => { const c = h('section', { class: 'card plotcard' }, h('h3', { text: title })); stage.append(c); return c; };
  const note = (parent, html, cls) => { const n = UI.note(parent, html, cls); n.classList.add('cardnote'); return n; };

  /* ---------- side column ---------- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'A random forest learned from last period\'s labels. In that history <b>23 odometer rollbacks</b> (old cars with very few km) were never spotted, so they were labelled genuine. This month brings <b>17 new rollbacks</b>, and you may read 50 alerts. <b>How many of the 17 does the forest alone catch, and how many if 10 of the 50 alerts come from LOF instead?</b>',
    options: ['Forest alone about 8, with 10 LOF alerts about 9', 'Forest alone 0, with 10 LOF alerts about 5', 'Forest alone 17, with 10 LOF alerts 17', 'Forest alone 0, with 10 LOF alerts still 0'], answer: 1, reveal: '',
    onReveal() { box.querySelector('.reveal').innerHTML = revealText(); },
  });
  function revealText() {
    const a = quota('rf', 'lof', 0), b = quota('rf', 'lof', 10), c = quota('rf', 'lof', 50);
    return '<b>The forest alone catches ' + a.rollbacks + ' of the 17; with 10 alerts from LOF it catches ' + b.rollbacks + '.</b> The forest never saw a rollback labelled as suspicious, so it ranks them low (its top 50 hold ' + a.kinds[0] + ' bait, ' + a.kinds[2] + ' price typo and ' + a.kinds[3] + ' km typo listings, and ' + a.falseAlarms + ' genuine ones). The precision is ' + fmtPrecision(a.hits, 50) + ' for the forest and ' + fmtPrecision(b.hits, 50) + ' with the quota, so you lose nothing. LOF never used labels, so it ranks a rollback high because it is odd: with all 50 alerts from LOF you catch ' + c.rollbacks + ' (precision ' + fmtPrecision(c.hits, 50) + '). Slide the quota from 0 to 50 to see it.';
  }

  const c1 = UI.panel(side, 'Split the 50 alerts');
  const qS = UI.slider(c1, { label: 'Quota: alerts taken from the detector', min: 0, max: BUDGET, step: 1, value: state.q, fmt: (v) => String(Math.round(v)), help: 'The other (50 minus the quota) alerts come from the forest. The detector gives its best listings that the forest has not chosen already.', onInput(v) { setQ(Math.round(v), true); } });
  UI.buttons(c1, [{ id: 'q0', label: '0: forest alone', onClick() { setQ(0); } }, { id: 'q10', label: '10', onClick() { setQ(10); } }, { id: 'q50', label: '50: detector alone', onClick() { setQ(50); } }]);
  const c2 = UI.panel(side, 'The two lists');
  const fSel = UI.select(c2, { label: 'Supervised model (the forest)', value: state.forest, options: FORESTS.map((d) => ({ value: d.key, label: d.name })), help: 'Both forests were trained on listings 1 to 5,000 with the history labels.', onChange(v) { state.forest = v; render(); } });
  const dSel = UI.select(c2, { label: 'Detector (no labels)', value: state.det, options: DETS.map((d) => ({ value: d.key, label: d.name })), help: 'LOF k=75 is the class detector. The other two are there to compare.', onChange(v) { state.det = v; render(); } });
  const c3 = UI.panel(side, 'Readouts');
  const RD = UI.read(c3, [{ id: 'from', label: 'Alerts from the forest and from the detector' }, { id: 'prec', label: 'Precision@50', title: 'suspicious listings among the 50 alerts, divided by 50' }, { id: 'rec', label: 'Recall@50', title: 'suspicious listings among the 50 alerts, divided by the 75 suspicious this month' },
    { id: 'roll', label: 'Rollbacks caught', title: 'odometer rollbacks among the 50 alerts' }, { id: 'false', label: 'Genuine listings among the 50 (false alarms)' }, { id: 'best', label: 'Best possible precision@50 and recall@50' }]);
  const arith = UI.note(c3, '');
  UI.note(c3, ANO.NOTE + ' The forest scores and the detector scores are the class run (scikit-learn 1.9.1), saved: nothing is refitted on this page.');

  /* ---------- stage ---------- */
  const sc = card('The setup: a history with a hidden trick, then a new month');
  const setupTbl = ANO.table(sc, { caption: 'Listings, planted kinds and labels in the history and in this month' });
  const hist = B.history;
  setupTbl.set(['', 'Listings', 'Bait price', 'Odometer rollback', 'Price typo', 'Km typo', 'Suspicious'], [
    [{ text: 'History: the forest learns from these listings and the labels analysts gave them', cls: 'l' }, '1 to 5,000', { text: String(hist[0]) }, { html: hist[1] + '<small>labelled genuine</small>', cls: 'warn' }, String(hist[2]), String(hist[3]), { html: SUP.history_positive_labels + '<small>labelled</small>' }],
    [{ text: 'This month: the forest and the detectors are scored on these listings, labels hidden', cls: 'l' }, '5,001 to 10,000', { text: String(B.totals[0]) }, { text: String(B.totals[1]) }, String(B.totals[2]), String(B.totals[3]), { html: P + '<small>unknown to the models</small>' }]]);
  Array.from(setupTbl.el.querySelectorAll('td:first-child')).forEach((td) => { td.style.textAlign = 'left'; td.style.maxWidth = '17rem'; });
  note(sc, 'Nobody had spotted odometer rollbacks in the history, so those <b>' + hist[1] + ' listings sit in the training data labelled genuine</b>: the forest was taught that old cars with very few km are normal. This month <b>' + B.totals[1] + ' rollbacks</b> arrive. The budget is 50 alerts (1% of 5,000), so the best possible precision@50 is <b>1.00</b> and the best possible recall is <b>50 ÷ 75 = ' + f3(50 / P) + '</b>.');

  const rcard = card('Your 50 alerts');
  const tiles = h('div', { class: 'tiles' }); rcard.append(tiles);
  const bars = ANO.kindBars(null, { totals: [B.totals[0], B.totals[1], B.totals[2], B.totals[3]], genuineLabel: 'Genuine listings (false alarms)' }); bars.el.className = 'kb'; bars.el.style.padding = '0 2px'; rcard.append(bars.el);
  const rNote = note(rcard, '', 'callout');

  const ch = UI.plotCard(stage, 'The 50 alerts, kind by kind, for every quota from 0 to 50', { hover: true, aspectFn: (w) => (w < 520 ? 1.15 : 1.9), margin: { l: 46, r: 14, t: 22, b: 52 }, label: 'Stacked columns: the kinds of the 50 alerts for every quota' },
    'Each column is one choice of quota: the 50 alerts, stacked by kind from the bottom (rollbacks, bait, price typos, km typos, genuine). Drag along the plot, or use the slider. The outlined column is your quota.');
  const legBox = h('div'); ch.card.append(legBox);

  const tcard = card('Same 50 alerts, different recipes');
  tcard.append(h('p', { class: 'note swipe', text: 'Swipe the table sideways to see every column.' }));
  const recTbl = ANO.table(tcard, { caption: 'Precision, recall and kinds found at 50 alerts for six recipes' });
  const tNote = note(tcard, '', 'callout');

  const ncard = card('What to take from this');
  const points = h('ul', { class: 'points' }); ncard.append(points);

  /* ---------- state changes ---------- */
  function setQ(q, fromSlider) { state.q = Math.max(0, Math.min(BUDGET, Math.round(q))); if (!fromSlider) qS.set(state.q); render(); }

  /* ---------- drawing ---------- */
  ch.plot.draw = (p) => {
    const col = p.col, c = p.ctx, sw = sweep(state.forest, state.det), n = sw.length, q = state.q;
    p.xlim = [-0.5, BUDGET + 0.5]; p.ylim = [0, BUDGET]; p._layout();
    p.axes({ xlabel: 'quota: alerts from the detector', ylabel: 'alerts', xticks: [0, 10, 20, 30, 40, 50], yticks: [0, 10, 20, 30, 40, 50], grid: false });
    const cw = p.pw / n;
    p.clip(() => {
      for (let i = 0; i < n; i++) {
        let y = 0; for (const k of KS) { const v = sw[i][k]; if (!v) continue; const x0 = p.X(i - 0.5), y0 = p.Y(y), y1 = p.Y(y + v); c.fillStyle = ANO.kindStyle(k).color; c.globalAlpha = i === q ? 1 : 0.85; c.fillRect(x0, y1, cw, y0 - y1); c.strokeStyle = col.surface; c.lineWidth = 0.8; c.strokeRect(x0, y1, cw, y0 - y1); y += v; }
      }
      c.globalAlpha = 1;
    });
    const x0 = p.X(q - 0.5); c.save(); c.lineWidth = 2.5; c.strokeStyle = col.ink; c.strokeRect(x0, p.Y(BUDGET) - 1, cw, p.ph + 2); c.restore();
    const right = q > BUDGET * 0.8; p.text(q, BUDGET, 'quota ' + q, { align: right ? 'right' : 'left', dx: right ? -cw / 2 - 5 : cw / 2 + 5, dy: -8, size: 12.5, weight: 700, color: col.ink, halo: true });
    const k = sw[q]; p.setLabel('Stacked columns of the kinds of the 50 alerts for every quota from 0 to 50. At quota ' + q + ': ' + k[1] + ' rollbacks, ' + k[0] + ' bait, ' + k[2] + ' price typos, ' + k[3] + ' km typos and ' + k[4] + ' genuine.');
  };
  ch.plot.on('down', (pt) => { setQ(pt.x, false); return true; }).on('move', (pt) => setQ(pt.x, false)); ch.plot.canvas.style.cursor = 'ew-resize';
  function drawLegend() {
    legBox.textContent = ''; const items = KS.map((k) => { const st = ANO.kindStyle(k); return { label: k === 4 ? 'Genuine (false alarm)' : KN[k], color: st.color, shape: st.shape }; }); UI.legend(legBox, items);
  }

  /* ---------- the screen ---------- */
  const PL = ['rollback', 'bait listing', 'price typo', 'km typo', 'genuine listing'], KI = [1, 0, 2, 3, 4];
  /** "5 more rollbacks, 1 more price typo, 3 fewer km typos and 3 fewer genuine listings" for the change from list a to list b */
  function deltaText(a, b) {
    const parts = KI.map((k) => ({ k, d: b.kinds[k] - a.kinds[k] })).filter((x) => x.d !== 0).map((x) => Math.abs(x.d) + (x.d > 0 ? ' more ' : ' fewer ') + PL[KI.indexOf(x.k)] + (Math.abs(x.d) === 1 ? '' : 's'));
    return parts.length === 0 ? 'no change in the kinds' : parts.length === 1 ? parts[0] : parts.slice(0, -1).join(', ') + ' and ' + parts[parts.length - 1];
  }
  function tile(parent, n, sub, label, key) { parent.append(h('div', { class: 'tile' + (key ? ' key' : '') }, h('div', { class: 'n' }, n, sub ? h('small', { text: ' ' + sub }) : null), h('div', { class: 'l', text: label }))); }
  function render() {
    const q = state.q, F = fo(), D = de(), r = quota(state.forest, state.det, q), f0 = quota(state.forest, state.det, 0), dd = quota(state.forest, state.det, BUDGET), ra = rankAverage(state.forest, state.det);
    // readouts and tiles
    RD.set('from', (BUDGET - q) + ' and ' + q); RD.set('prec', fmtPrecision(r.hits, 50), r.precision === 1 ? 'good' : r.precision < 0.9 ? 'warn' : ''); RD.set('rec', recallText(r.hits)); RD.set('roll', r.rollbacks + ' of ' + B.totals[1], r.rollbacks === 0 ? 'bad' : 'good');
    RD.set('false', String(r.falseAlarms) + ' of 50'); RD.set('best', '1.00 and ' + f3(50 / P) + ' (50 ÷ ' + P + ')');
    arith.innerHTML = '<b>Precision@50</b> = ' + r.hits + ' ÷ 50 = ' + fmtPrecision(r.hits, 50) + '. <b>Recall@50</b> = ' + r.hits + ' ÷ ' + P + ' = ' + recallText(r.hits) + (r.hits === 50 ? ': all 50 alerts are suspicious, so this is the best any list of 50 can do.' : '. A list of 50 with only suspicious listings would have precision 1.00 and recall ' + f3(50 / P) + '.');
    tiles.textContent = '';
    tile(tiles, fmtPrecision(r.hits, 50), '', 'Precision@50 (best possible 1.00)'); tile(tiles, recallText(r.hits), '', 'Recall@50 (best possible ' + f3(50 / P) + ')'); tile(tiles, String(r.rollbacks), 'of ' + B.totals[1], 'Odometer rollbacks caught', true); tile(tiles, String(r.falseAlarms), 'of 50', 'Genuine listings among the alerts');
    bars.set(r.kinds, { listSize: 50, note: 'Quota ' + q + ': ' + (BUDGET - q) + ' alerts from the ' + (state.forest === 'rf' ? 'forest' : 'forest with the scores') + ' and ' + q + ' from ' + D.short + '. The bar of a kind is the share of that kind found; the grey bar is the share of the 50 alerts that are genuine.' });
    rNote.innerHTML = q === 0 ? '<b>Quota 0: the forest alone.</b> It catches <b>' + r.rollbacks + '</b> of the ' + B.totals[1] + ' rollbacks: it only knows the kinds it was shown labelled as suspicious. Its precision is ' + fmtPrecision(r.hits, 50) + '.'
      : '<b>Compared with the forest alone (quota 0):</b> ' + deltaText(f0, r) + '. Precision goes from ' + fmtPrecision(f0.hits, 50) + ' to ' + fmtPrecision(r.hits, 50) + '.' + (q === BUDGET ? ' All 50 alerts come from ' + D.short + ': it catches ' + r.rollbacks + ' of the ' + B.totals[1] + ' rollbacks and misses the others because they rank below its top 50.' : '');
    // recipes table
    const other = byKey(B.forests, state.forest === 'rf' ? 'rfs' : 'rf'), otherAlone = evalRows(other.order.slice(0, BUDGET));
    const row = (name, e, opts) => { opts = opts || {}; return [{ html: '<span class="rowtitle">' + name + '</span>' + (opts.sub ? '<small>' + opts.sub + '</small>' : ''), cls: 'l' }, { text: fmtPrecision(e.hits, 50), cls: e.precision === 1 ? 'good' : '' }, { text: recallText(e.hits) }, { text: e.rollbacks + ' of ' + B.totals[1], cls: e.rollbacks === 0 ? 'bad' : e.rollbacks >= 10 ? 'good' : '' }, { text: String(e.kinds[0]) }, { text: String(e.kinds[2]) }, { text: String(e.kinds[3]) }, { text: String(e.kinds[4]) }]; };
    const rowsT = [row('Forest alone', f0, { sub: F.short === 'Forest' ? 'quota 0' : 'quota 0, with the three scores as features' }), row('Your split', r, { sub: 'quota ' + q + ' from ' + D.short }), row('Detector alone', dd, { sub: D.short + ', quota 50' }), row('Average of the two ranks', ra, { sub: 'forest and ' + D.short + ', no quota' }), row(state.forest === 'rf' ? 'Forest with the three scores as features, alone' : 'Forest on the listing features, alone', otherAlone, { sub: 'quota 0' })];
    recTbl.set(['Recipe', { html: 'Precision@50' }, { html: 'Recall@50' }, { html: 'Rollbacks caught' }, { html: 'Bait<small>of ' + B.totals[0] + '</small>' }, { html: 'Price typo<small>of ' + B.totals[2] + '</small>' }, { html: 'Km typo<small>of ' + B.totals[3] + '</small>' }, { html: 'Genuine<small>false alarms</small>' }], rowsT, { highlight: 1, selected: 1 });
    Array.from(recTbl.el.querySelectorAll('tbody tr td:first-child')).forEach((td) => { td.style.textAlign = 'left'; td.style.whiteSpace = 'normal'; });
    tNote.innerHTML = '<b>Precision alone would pick the wrong recipe.</b> The ' + (state.forest === 'rf' ? 'forest with the three scores as features' : 'forest on the listing features') + ' alone has precision ' + fmtPrecision(otherAlone.hits, 50) + ' and catches ' + otherAlone.rollbacks + ' rollbacks. The average of the two ranks has precision ' + fmtPrecision(ra.hits, 50) + ' and catches ' + ra.rollbacks + ': the rank average gives a rollback a middling average, so the detector\'s best listings are drowned out. The quota keeps them. Red cells are kinds the recipe misses completely; green rollbacks mean 10 or more of the 17.';
    drawPoints();
    ch.plot.redraw();
  }
  let pointsSig = '';
  function drawPoints() {
    const sig = state.forest + state.det; if (sig === pointsSig) return; pointsSig = sig;
    const D = de(), q10 = quota(state.forest, state.det, 10), f0 = quota(state.forest, state.det, 0), dd = quota(state.forest, state.det, BUDGET), ra = rankAverage(state.forest, state.det), rr = rollbackRanks(state.forest, state.det);
    const med = (a) => a[(a.length - 1) >> 1];
    points.innerHTML = '';
    const add = (html) => points.append(h('li', { html }));
    add('<b>Precision alone hides the new trick.</b> The forest alone (quota 0) has precision ' + fmtPrecision(f0.hits, 50) + ' and catches ' + f0.rollbacks + ' of the ' + B.totals[1] + ' rollbacks. Track <b>which kinds</b> you find, not only how many alerts were right.');
    add('<b>Keep a quota for the detector.</b> 10 of the 50 alerts from ' + D.short + ' give precision ' + fmtPrecision(q10.hits, 50) + ' and ' + q10.rollbacks + ' rollbacks; all 50 from ' + D.short + ' give ' + fmtPrecision(dd.hits, 50) + ' and ' + dd.rollbacks + '. A quota costs places: at quota 10, compared with the forest alone, the list has ' + deltaText(f0, q10) + '.');
    add('<b>Why averaging ranks fails here.</b> ' + D.short + ' ranks the ' + B.totals[1] + ' rollbacks between ' + rr.det[0] + ' and ' + rr.det[rr.det.length - 1] + ' of 5,000, but the forest ranks them between ' + rr.forest[0] + ' and ' + rr.forest[rr.forest.length - 1] + ' (median ' + med(rr.forest) + '). A rollback is high in one list and low in the other, so its average rank is middling: the average of the two ranks catches ' + ra.rollbacks + ' rollbacks, not ' + dd.rollbacks + '.');
    add('<b>Labels you collect are biased towards what the detector shows.</b> Analysts label the alerts they read. A kind that no alert list ever showed has no labels, so the next forest will not know it either. The quota is how a new kind gets its first labels.');
    add('<b>The supervised and the unsupervised results are measured on the same 5,000 listings</b> of this month, with the same ' + P + ' suspicious ones. They are one draw of planted data: ' + q10.rollbacks + ' or ' + dd.rollbacks + ' rollbacks are what happened here, not constants. The detector scores come from the class run on all 10,000 listings, without labels. Best possible precision@50 is 1.0 and best possible recall is 50 ÷ ' + P + ' = ' + f3(50 / P) + '.');
  }
  window.addEventListener('themechange', () => { drawLegend(); ch.plot.redraw(); });
  drawLegend(); render();
})();
