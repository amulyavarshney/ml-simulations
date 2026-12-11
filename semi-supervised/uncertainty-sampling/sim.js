/* Uncertainty sampling: least confidence, margin and entropy on three editable probability rows (A, B, C of the deck, a TOY made by us), a probability triangle that shows which region each measure
 * calls "unsure", and the same three measures on REAL digit images: the logistic regression (C = 10) trained on 10 labelled images (one per digit, the start set of the active-learning runs).
 * The class figure is pinned (pinned12.js uncertain); the lists "ask the model yourself" come from a fresh fit on the page (the exact optimum: its probabilities equal the class figure's to about 0.001). */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const NAMES = ['A', 'B', 'C'];
  const BASE = [[0.90, 0.05, 0.05], [0.40, 0.35, 0.25], [0.50, 0.49, 0.01]];
  const MEASURES = [
    { key: 'lc', name: 'Least confidence', short: 'least confidence', formula: '1 − highest probability', big: 'unsure', dec: 2, ask: 'max' },
    { key: 'mg', name: 'Margin', short: 'margin', formula: 'highest − second highest', big: 'sure', dec: 2, ask: 'min' },
    { key: 'en', name: 'Entropy', short: 'entropy', formula: '−Σ p ln p (nats)', big: 'unsure', dec: 3, ask: 'max' },
  ];
  const r2 = (v) => Math.round(v * 100) / 100;
  /** the three numbers of a probability row */
  function measures(p) { return { lc: ML.leastConfidence(p), mg: ML.top2Margin(p), en: ML.entropy(p) }; }
  /** which rows each measure asks about: {lc: {rows: [indices], value}, ...}; rows that tie to 1e-9 are all listed */
  function asks(rows) {
    const m = rows.map(measures), out = {};
    MEASURES.forEach((M) => {
      const v = m.map((x) => x[M.key]), best = M.ask === 'max' ? Math.max.apply(null, v) : Math.min.apply(null, v), idx = []; v.forEach((x, i) => { if (Math.abs(x - best) < 1e-9) idx.push(i); });
      out[M.key] = { rows: idx, value: best };
    });
    return { m, asked: out };
  }
  /** a row from two sliders: class 1 and class 2 are free, class 3 takes what is left (all multiples of 0.01) */
  function rowFrom(p1, p2) { p1 = Math.min(1, Math.max(0, r2(p1))); p2 = Math.min(1 - p1, Math.max(0, r2(p2))); return [p1, p2, r2(1 - p1 - p2)]; }
  /** triangle corners: class 1 bottom left, class 2 bottom right, class 3 top */
  const H3 = Math.sqrt(3) / 2;
  const toXY = (p) => [p[1] + 0.5 * p[2], H3 * p[2]];
  function fromXY(x, y) {
    let p3 = y / H3, p2 = x - 0.5 * p3, p1 = 1 - p2 - p3; const q = [p1, p2, p3].map((v) => Math.max(0, v)), s = q[0] + q[1] + q[2] || 1;
    const a = r2(q[0] / s), b = r2(q[1] / s); return rowFrom(a, b);
  }
  /** shading value 0..1 of a measure at a probability row (1 = the unsure end) */
  function shade(key, p) { const m = measures(p); return key === 'lc' ? m.lc / (2 / 3) : key === 'mg' ? 1 - m.mg : m.en / Math.log(3); }

  let digitCache = null;
  /** the 10-label digit model: a fresh fit, and every pool image's top two guesses and measures; computed once */
  function digitModel() {
    if (digitCache) return digitCache;
    const P = ML.pinned12(), sp = ML.digitsSplit(), pool = sp.pool, test = sp.test, start = P.uncertain.start.slice(), y = Array.from(pool.y);
    const model = ML.lrFit({ A: pool.A, n: pool.n, d: pool.d }, y, { C: 10, rows: start }), K = model.K, Pm = model.predictProba({ A: pool.A, n: pool.n, d: pool.d }), set = new Set(start), items = [];
    const testAcc = ML.accuracyOf(Array.from(test.y), model.predict({ A: test.A, n: test.n, d: test.d }));
    for (let i = 0; i < pool.n; i++) {
      if (set.has(i)) continue; const p = Array.from(Pm.subarray(i * K, (i + 1) * K)), idx = p.map((v, k) => k).sort((a, b) => p[b] - p[a] || a - b), m = measures(p);
      items.push({ row: i, truth: y[i], top: idx[0], p1: p[idx[0]], second: idx[1], p2: p[idx[1]], lc: m.lc, mg: m.mg, en: m.en });
    }
    const order = (key, asc) => items.slice().sort((a, b) => (asc ? a[key] - b[key] : b[key] - a[key]) || a.row - b.row), lists = { lc: order('lc', false), mg: order('mg', true), en: order('en', false) };
    const rank = (key) => { const m = new Map(); lists[key].forEach((it, i) => m.set(it.row, i)); return m; }, ranks = { lc: rank('lc'), mg: rank('mg'), en: rank('en') };
    const top = (key, n) => new Set(lists[key].slice(0, n).map((it) => it.row)), share = (a, b, n) => { const A = top(a, n), B = top(b, n); let c = 0; A.forEach((r) => { if (B.has(r)) c++; }); return c; };
    const sure = items.filter((it) => it.p1 > 0.9).length;
    return (digitCache = { model, items, start, testAcc, lists, ranks, share, sure, nPool: items.length, byRow: new Map(items.map((it) => [it.row, it])) });
  }
  const API = { NAMES, BASE, MEASURES, measures, asks, rowFrom, toXY, fromXY, shade, digitModel };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('semi-supervised/uncertainty-sampling');
  const h = UI.h, F = ML.pinned12().findings, f = SSL.f;
  const S = { rows: BASE.map((r) => r.slice()), sel: 1, shadeKey: 'lc' };
  const rowStyle = (i) => UI.cls(i);
  const fmtM = (M, v) => f(v, M.dec);
  const fmtMargin = (v) => (v < 0.0005 ? '< 0.001' : f(v, 3));

  document.head.append(h('style', { text: '.us-rows{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));padding:4px 10px 12px}.us-row{border:1px solid var(--line);border-radius:10px;padding:10px 12px;background:var(--surface);min-width:0}.us-row.sel{outline:2px solid var(--accent);outline-offset:1px}.us-head{display:flex;align-items:center;gap:8px;font-weight:700;margin-bottom:6px}.us-head svg{width:20px;height:20px;flex:none}.us-head small{font-weight:500;color:var(--ink2);margin-left:auto;font-variant-numeric:tabular-nums}.us-bar{display:grid;grid-template-columns:48px minmax(0,1fr) 78px;align-items:center;gap:8px;font-size:13px;margin:2px 0}.us-bar .tr{height:10px;background:var(--grid);border-radius:3px;overflow:hidden}.us-bar .tr i{display:block;height:100%;background:var(--muted);border-radius:3px}.us-bar.t1 .tr i{background:var(--ink)}.us-bar.t2 .tr i{background:var(--ink2)}.us-bar .v{text-align:right;font-variant-numeric:tabular-nums}.us-bar .v small{color:var(--muted);margin-left:4px}.us-row .ctl{margin:8px 0 0}.us-row .ctl label{font-size:13px}.us-meas{display:flex;flex-wrap:wrap;gap:2px 12px;font-size:13px;margin:8px 0 2px;color:var(--ink2);font-variant-numeric:tabular-nums}.us-meas .f{font-weight:700;color:var(--ink)}.us-rest{display:flex;justify-content:space-between;font-size:13px;font-weight:600;margin-top:8px;color:var(--ink2)}.us-rest span:last-child{font-family:var(--mono);color:var(--accent);font-size:13px}.us-ask{margin:8px 6px 0;padding:0;list-style:none}.us-ask li{margin:4px 0;font-size:14.5px;color:var(--ink2)}.us-ask b{color:var(--ink)}.us-figs{display:flex;flex-wrap:wrap;gap:10px;margin:6px 6px 4px}.us-fig{margin:0;width:112px;font-size:11.5px;color:var(--ink2);line-height:1.35}.us-fig canvas{display:block;width:84px;height:84px;border-radius:3px;margin-bottom:6px}.us-fig b{color:var(--ink)}.us-fig.pick canvas{outline:3px solid var(--accent);outline-offset:1px}.us-grp{margin:10px 6px 0;font-size:14px;font-weight:700;color:var(--ink)}.us-grp small{font-weight:500;color:var(--ink2)}@media (max-width:960px){.layout>.stage,.layout>.side{display:contents}.us-o0{order:0}.us-o1{order:1}.us-o2{order:2}.us-o3{order:3}.us-o4{order:4}.us-o5{order:5}.us-o6{order:6}.us-o7{order:7}}@media (max-width:480px){.us-fig{width:92px}.us-fig canvas{width:76px;height:76px}.us-bar{grid-template-columns:44px minmax(0,1fr) 70px}}' }));

  /* ----- predict first ----- */
  const A0 = asks(BASE);
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'You can ask a human (the oracle) to label only <b>one</b> of three items. The model\'s probabilities for the three classes are <b>A</b> = (0.90, 0.05, 0.05), <b>B</b> = (0.40, 0.35, 0.25) and <b>C</b> = (0.50, 0.49, 0.01). Least confidence asks about B. Which item does the <b>margin</b> (highest probability minus second highest) ask about?',
    options: ['A', 'B', 'C'], answer: 2, reveal: '',
    onReveal() {
      box.querySelector('.reveal').innerHTML = '<b>C.</b> The margin of B is ' + f(A0.m[1].mg, 2) + ' and the margin of C is ' + f(A0.m[2].mg, 2) + ': C is torn between its first and second class, so the margin asks about C. Least confidence only looks at the highest probability (B: ' + f(A0.m[1].lc, 2) + ', C: ' + f(A0.m[2].lc, 2) + '), so it asks about B. The page below shows all three measures. Now drag the class 2 slider of C up to 0.50.';
    },
  });

  /* ----- side controls ----- */
  const c1 = UI.panel(side, 'The probability triangle');
  const shadeSeg = UI.seg(c1, { label: 'Shade the triangle by', value: S.shadeKey, options: MEASURES.map((M) => ({ value: M.key, label: M.name })), onChange(v) { S.shadeKey = v; render(); }, help: 'Darker means the measure says "ask first". Each corner is a sure prediction of one class, the middle is a three-way tie.' });
  const selSeg = UI.seg(c1, { label: 'Selected row (or click a point; keys A, B, C)', value: String(S.sel), options: NAMES.map((n, i) => ({ value: String(i), label: n })), onChange(v) { S.sel = +v; render(); } });
  UI.buttons(c1, [{ id: 'reset', label: 'Back to the class rows A, B, C', onClick() { S.rows = BASE.map((r) => r.slice()); syncSliders(); render(); } }]);
  const c2 = UI.panel(side, 'Who asks about what');
  const RD = UI.read(c2, [{ id: 'lc', label: 'Least confidence asks about' }, { id: 'mg', label: 'Margin asks about' }, { id: 'en', label: 'Entropy asks about' }, { id: 'agree', label: 'The three measures' }, { id: 'sel', label: 'Selected row' }]);
  UI.note(c2, 'Higher least confidence, higher entropy and a <b>smaller</b> margin all mean "the model is unsure". The oracle is asked about the most unsure item.');

  /* ----- stage: the three rows ----- */
  const rowsCard = h('section', { class: 'card plotcard' }, h('h3', { text: 'Three items, the model\'s probabilities for three classes (TOY made by us)' })); stage.append(rowsCard);
  const rowsGrid = h('div', { class: 'us-rows' }); rowsCard.append(rowsGrid);
  const ui = NAMES.map((nm, i) => {
    const st = rowStyle(i), sw = UI.legendSwatch(st.shape, st.color), head = h('div', { class: 'us-head' }, sw, h('span', { text: 'Item ' + nm }), h('small')), bars = h('div'), meas = h('div', { class: 'us-meas', 'aria-hidden': 'true' }), el = h('div', { class: 'us-row' }, head, bars, meas);
    const s1 = UI.slider(el, { label: nm + ', class 1', min: 0, max: 1, step: 0.01, value: BASE[i][0], fmt: (v) => (+v).toFixed(2), onInput(v) { S.sel = i; S.rows[i] = rowFrom(v, S.rows[i][1]); syncSliders(); render(); } });
    const s2 = UI.slider(el, { label: nm + ', class 2', min: 0, max: 1, step: 0.01, value: BASE[i][1], fmt: (v) => (+v).toFixed(2), onInput(v) { S.sel = i; S.rows[i] = rowFrom(S.rows[i][0], v); syncSliders(); render(); } });
    const rest = h('div', { class: 'us-rest' }, h('span', { text: nm + ', class 3 (what is left)' }), h('span'));
    el.append(rest); rowsGrid.append(el); el.addEventListener('pointerdown', () => { if (S.sel !== i) { S.sel = i; selSeg.set(String(i)); render(); } });
    return { el, head, bars, meas, s1, s2, rest };
  });
  UI.note(rowsCard, 'Move the class 1 and class 2 sliders: class 3 takes what is left, so every item always adds up to 1.00. Class 1 and class 2 together cannot pass 1.00.').style.margin = '0 12px 10px';

  /* ----- stage: the measures ----- */
  const mCard = UI.panel(stage, 'The three measures for the three items');
  const mTable = SSL.table(mCard, { caption: 'Least confidence, margin and entropy of items A, B and C' });
  const askList = h('ul', { class: 'us-ask', 'aria-live': 'polite' }); mCard.append(askList);
  UI.note(mCard, '<b>Least confidence</b> = 1 − (highest probability). <b>Margin</b> = highest − second highest. <b>Entropy</b> = −Σ p ln p, in nats. A cell marked ◆ is the one that measure asks about first.');

  /* ----- stage: the triangle ----- */
  const tri = UI.plotCard(stage, 'The probability triangle: where the measures say "unsure"', { equal: true, aspectFn: (w) => (w < 480 ? 1.12 : 1.55), interactive: true, label: 'Probability triangle with items A, B and C', margin: { l: 12, r: 12, t: 22, b: 30 } },
    'Drag a point, or click the plot and press the arrow keys (the keys A, B and C choose the item). The three corners are the three classes. The darker the shade, the more that measure wants an answer.');

  /* ----- stage: real digits ----- */
  const dig = digitModel(), digCard = UI.panel(stage, 'Real digits: a model that has seen only 10 labelled images');
  UI.note(digCard, SSL.NOTE_DIGITS + ' The model is a logistic regression (C = 10) trained on <b>10 labelled images, one per digit</b> (the start of the active-learning runs). It gets <b>' + SSL.pct(dig.testAcc) + '</b> on the 540 test images (class figure: ' + SSL.pct(ML.pinned12().uncertain.test_accuracy) + '; scikit-learn stops its solver early and this page solves it exactly, so they differ by 0.2 points). Below, the images it is most unsure and most sure about, with the true digit and its two best guesses.');
  const figs = [];
  function figure(item, o) {
    o = o || {}; const cv = h('canvas', { width: 160, height: 160, role: 'img', 'aria-label': 'Digit image, true digit ' + item.truth }), fig = h('figure', { class: 'us-fig' + (o.pick ? ' pick' : '') }, cv,
      h('div', { html: '<b>true ' + item.truth + '</b><br>guess ' + item.top + ': ' + f(item.p1, 3) + '<br>guess ' + item.second + ': ' + f(item.p2, 3) + (o.extra ? '<br>' + o.extra : '') + (o.pick ? '<br><b>in the class figure</b>' : '') }));
    figs.push({ cv, pixels: ML.digitPixels(item.row) }); return fig;
  }
  function paintFigs() { const col = UI.colors(); figs.forEach((q) => { const c = q.cv.getContext('2d'); c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, 160, 160); UI.drawDigit(c, q.pixels, 0, 0, 160, col); }); }
  window.addEventListener('themechange', paintFigs);
  const pin = ML.pinned12().uncertain.items;
  const grpTorn = h('div', { class: 'us-grp', html: 'Torn: the two best guesses are tied <small>(from the class figure: the two best guesses differ by less than 0.001)</small>' }), figsTorn = h('div', { class: 'us-figs' }), grpSure = h('div', { class: 'us-grp', html: 'Sure: a high top probability and a big margin <small>(class figure)</small>' }), figsSure = h('div', { class: 'us-figs' });
  pin.forEach((it) => { const item = { row: it.pool_row, truth: it.truth, top: it.top, p1: it.p_top, second: it.second, p2: it.p_second }; (it.group === 'torn' ? figsTorn : figsSure).append(figure(item, { extra: 'margin ' + fmtMargin(it.margin) })); });
  digCard.append(grpTorn, figsTorn, grpSure, figsSure);
  UI.note(digCard, 'All three torn images are really a <b>5</b>, but the model has seen only one 5 and splits its guess between two digits. The class figure is one scikit-learn run. A fresh fit on this page gives the same probabilities to about 0.001.');

  const askCard = UI.panel(stage, 'Ask the model yourself: the five images each measure would send to the oracle');
  UI.note(askCard, 'A fresh fit on the same 10 labelled images, then every one of the other ' + SSL.n(dig.nPool) + ' pool images is scored. The three lists are different. A ring marks an image that is in the class figure above.');
  const listBox = h('div'); askCard.append(listBox); const overlapNote = UI.note(askCard, '');
  const pinnedRows = new Set(pin.map((it) => it.pool_row));
  MEASURES.forEach((M) => {
    const lst = dig.lists[M.key].slice(0, 5), fs = h('div', { class: 'us-figs' });
    lst.forEach((it) => fs.append(figure(it, { pick: pinnedRows.has(it.row), extra: 'least conf. ' + f(it.lc, 2) + '<br>margin ' + fmtMargin(it.mg) + '<br>entropy ' + f(it.en, 2) })));
    listBox.append(h('div', { class: 'us-grp', html: M.name + ' <small>(' + (M.ask === 'max' ? 'highest ' : 'smallest ') + M.short + ' first)</small>' }), fs);
  });
  const shareLC_MG = dig.share('lc', 'mg', 20), shareLC_EN = dig.share('lc', 'en', 20), shareMG_EN = dig.share('mg', 'en', 20), rk = (k, row) => dig.ranks[k].get(row) + 1;
  overlapNote.innerHTML = 'Among each measure\'s <b>top 20</b> images, least confidence and margin share <b>' + shareLC_MG + '</b>, least confidence and entropy share <b>' + shareLC_EN + '</b>, margin and entropy share <b>' + shareMG_EN + '</b>.';
  const tornRows = pin.filter((it) => it.group === 'torn').map((it) => it.pool_row), nums = (k) => tornRows.map((r) => rk(k, r)).join(', ').replace(/, (\d+)$/, ' and $1');
  UI.note(askCard, 'The three torn 5s of the class figure are number <b>' + nums('mg') + '</b> in the margin list. Least confidence ranks them <b>' + nums('lc') + '</b> and entropy ranks them <b>' + nums('en') + '</b> (out of ' + SSL.n(dig.nPool) + '). Only ' + dig.sure + ' of the ' + SSL.n(dig.nPool) + ' images ' + (dig.sure === 1 ? 'gets' : 'get') + ' a top probability above 0.9: with 10 labels the model is rarely sure.');
  const AL = ML.pinned12().findings.active_learning, L90 = AL['labels_to_reach_0.90'], cv = AL.curves;
  UI.note(askCard, '<b>Does asking about the unsure ones pay off?</b> Class numbers, mean of ' + AL.seeds + ' runs. Start from ' + AL.start_labels + ' labels, add ' + AL.batch + ' per round, same model. Labels needed to reach 90% test accuracy: <b>' + L90.margin + '</b> for margin, <b>' + L90['least confidence'] + '</b> for least confidence, <b>' + L90.random + '</b> for random labelling, <b>' + L90.entropy + '</b> for entropy. After the first round (20 labels) least confidence was at <b>' + SSL.pct(cv['least confidence'].mean[1]) + '</b>, below random labelling at <b>' + SSL.pct(cv.random.mean[1]) + '</b>. So a measure can lose to random labelling early on, and entropy needed more labels than random here. With other data or another model the order can change.');
  paintFigs();
  const mk = (e, n) => e.classList.add('us-o' + n); [[box, 0], [rowsCard, 1], [mCard, 2], [c1, 3], [tri.card, 4], [c2, 5], [digCard, 6], [askCard, 7]].forEach((q) => mk(q[0], q[1]));

  /* ----- state to screen ----- */
  function syncSliders() { ui.forEach((u, i) => { u.s1.set(S.rows[i][0]); u.s2.set(S.rows[i][1]); }); selSeg.set(String(S.sel)); }
  function render() {
    const A = asks(S.rows), m = A.m;
    ui.forEach((u, i) => {
      const p = S.rows[i], order = p.map((v, k) => k).sort((a, b) => p[b] - p[a] || a - b), rank = new Map(order.map((k, r) => [k, r]));
      u.el.classList.toggle('sel', i === S.sel); u.head.querySelector('small').textContent = p.map((v) => v.toFixed(2)).join(' / '); u.bars.textContent = '';
      p.forEach((v, k) => { const r = rank.get(k); u.bars.append(h('div', { class: 'us-bar' + (r === 0 ? ' t1' : r === 1 ? ' t2' : '') }, h('span', { text: 'class ' + (k + 1) }), h('span', { class: 'tr', 'aria-hidden': 'true' }, h('i', { style: { width: (100 * v) + '%' } })), h('span', { class: 'v' }, v.toFixed(2), r === 0 ? h('small', { text: '1st' }) : r === 1 ? h('small', { text: '2nd' }) : null))); });
      u.rest.lastChild.textContent = p[2].toFixed(2);
      u.meas.innerHTML = MEASURES.map((M) => { const first = A.asked[M.key].rows.indexOf(i) >= 0; return '<span' + (first ? ' class="f"' : '') + '>' + (M.key === 'lc' ? 'least conf.' : M.key === 'mg' ? 'margin' : 'entropy') + ' ' + fmtM(M, m[i][M.key]) + (first ? ' \u25C6' : '') + '</span>'; }).join('');
    });
    const head = ['Item', 'Probabilities'].concat(MEASURES.map((M) => ({ text: M.name, title: M.formula })));
    const rows = NAMES.map((nm, i) => [{ text: 'Item ' + nm, strong: true }, S.rows[i].map((v) => v.toFixed(2)).join(' / ')].concat(MEASURES.map((M) => { const first = A.asked[M.key].rows.indexOf(i) >= 0; return { text: fmtM(M, m[i][M.key]) + (first ? ' ◆' : ''), strong: first, cls: first ? 'good' : null, title: first ? M.name + ' asks about this item first' : null }; })));
    mTable.set(head, rows);
    const names = (M) => A.asked[M.key].rows.map((i) => NAMES[i]), val = (M) => fmtM(M, A.asked[M.key].value);
    const phrase = (M) => { const n = names(M); return n.length === 3 ? 'nobody in particular: all three items tie' : n.length === 2 ? 'a tie between ' + n.join(' and ') : 'item ' + n[0]; };
    askList.textContent = ''; MEASURES.forEach((M) => askList.append(h('li', { html: '<b>' + M.name + '</b> asks about ' + phrase(M) + ' (' + val(M) + ').' })));
    MEASURES.forEach((M) => { const n = names(M); RD.set(M.key, (n.length === 3 ? 'all three tie' : n.length === 2 ? n.join(' and ') + ' tie' : n[0]) + ' (' + val(M) + ')'); });
    const key = (M) => A.asked[M.key].rows.join(','), same = (a, b) => key(MEASURES[a]) === key(MEASURES[b]);
    RD.set('agree', same(0, 1) && same(1, 2) ? 'all ask about the same item' : same(0, 2) ? 'least confidence and entropy agree, margin differs' : same(0, 1) ? 'least confidence and margin agree, entropy differs' : same(1, 2) ? 'margin and entropy agree, least confidence differs' : 'all three differ');
    const sm = m[S.sel]; RD.set('sel', NAMES[S.sel] + ': least conf. ' + f(sm.lc, 2) + ', margin ' + f(sm.mg, 2) + ', entropy ' + f(sm.en, 3));
    tri.plot.setLabel('Probability triangle. ' + NAMES.map((n, i) => 'Item ' + n + ' at ' + S.rows[i].map((v) => v.toFixed(2)).join(', ')).join('. ') + '. Shaded by ' + MEASURES.find((M) => M.key === S.shadeKey).name + '.');
    tri.plot.redraw();
  }

  /* ----- the triangle ----- */
  const V = [[0, 0], [1, 0], [0.5, H3]];
  tri.plot.draw = (p) => {
    const c = p.ctx, col = p.col, ff = getComputedStyle(document.body).fontFamily; p.xlim = [-0.04, 1.04]; p.ylim = [-0.1, H3 + 0.1]; p._layout();
    const base = UI.rgb(col.accent), key = S.shadeKey;
    const T = V.map((q) => [p.X(q[0]), p.Y(q[1])]);
    const field = p.field((x, y) => shade(key, clampBary(x, y)), 120, 100);
    c.save(); c.beginPath(); c.moveTo(T[0][0], T[0][1]); c.lineTo(T[1][0], T[1][1]); c.lineTo(T[2][0], T[2][1]); c.closePath(); c.clip();
    p.heat(field, (v) => [base[0], base[1], base[2], Math.round(255 * (0.05 + 0.6 * Math.min(1, Math.max(0, v))))]); c.restore();
    c.save(); c.beginPath(); c.moveTo(T[0][0], T[0][1]); c.lineTo(T[1][0], T[1][1]); c.lineTo(T[2][0], T[2][1]); c.closePath(); c.lineWidth = 2; c.strokeStyle = col.axis; c.stroke(); c.restore();
    // the three half lines where the two highest classes tie (the margin is 0 there): from the middle to the middle of each edge
    c.save(); c.setLineDash([4, 5]); c.lineWidth = 1.2; c.strokeStyle = col.muted; const mid = [(V[0][0] + V[1][0] + V[2][0]) / 3, (V[0][1] + V[1][1] + V[2][1]) / 3];
    [[V[0], V[1]], [V[1], V[2]], [V[2], V[0]]].forEach((t) => { c.beginPath(); c.moveTo(p.X(mid[0]), p.Y(mid[1])); c.lineTo(p.X((t[0][0] + t[1][0]) / 2), p.Y((t[0][1] + t[1][1]) / 2)); c.stroke(); }); c.restore();
    c.save(); c.font = '600 12.5px ' + ff; c.fillStyle = col.ink2; c.textAlign = 'center';
    c.textBaseline = 'top'; c.fillText('sure of class 1', T[0][0] + 28, T[0][1] + 7); c.fillText('sure of class 2', T[1][0] - 28, T[1][1] + 7); c.textBaseline = 'bottom'; c.fillText('sure of class 3', T[2][0], T[2][1] - 6); c.restore();
    p.text(p.m.l + p.pw - 2, p.m.t + 8, 'dashed lines: the two highest classes tie (margin 0)', { px: true, align: 'right', size: 11.5, color: col.muted });
    // the item each measure asks about first: a ring in the selected measure
    const A = asks(S.rows), first = A.asked[key].rows;
    NAMES.forEach((nm, i) => {
      const xy = toXY(S.rows[i]), x = p.X(xy[0]), y = p.Y(xy[1]), st = rowStyle(i), sel = i === S.sel;
      if (first.indexOf(i) >= 0) { c.beginPath(); c.arc(x, y, 17, 0, 2 * Math.PI); c.lineWidth = 3; c.strokeStyle = col.ink; c.setLineDash([]); c.stroke(); }
      UI.markerPath(c, st.shape, x, y, sel ? 10.5 : 9); if (st.shape === 'cross') { c.strokeStyle = st.color; c.lineWidth = 3; c.stroke(); } else { c.fillStyle = st.color; c.fill(); c.lineWidth = sel ? 3 : 1.8; c.strokeStyle = sel ? col.accent : col.surface; c.stroke(); }
      p.text(x + 13, y - 13, nm, { px: true, size: 14, weight: 800, color: col.ink, halo: true });
    });
    p.text(p.m.l + 4, p.m.t + p.ph - 2, 'ring: the item ' + MEASURES.find((M) => M.key === key).short + ' asks about', { px: true, size: 11.5, color: col.muted, base: 'bottom' });
  };
  /** barycentric of a point of the plane, pushed inside the triangle (the shading is clipped to the triangle) */
  function clampBary(x, y) { const p3 = y / H3, p2 = x - 0.5 * p3, p1 = 1 - p2 - p3, q = [p1, p2, p3].map((v) => Math.max(0, v)), t = q[0] + q[1] + q[2] || 1; return [q[0] / t, q[1] / t, q[2] / t]; }
  const nearestRow = (e) => { let best = -1, bd = Infinity; NAMES.forEach((n, i) => { const xy = toXY(S.rows[i]), dx = tri.plot.X(xy[0]) - e.px, dy = tri.plot.Y(xy[1]) - e.py, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }); return bd <= 26 * 26 ? best : -1; };
  let drag = -1;
  tri.plot.on('down', (e) => { const i = nearestRow(e); if (i < 0) return false; S.sel = i; drag = i; tri.plot.canvas.style.cursor = 'grabbing'; render(); syncSliders(); return true; });
  tri.plot.on('move', (e) => { if (drag < 0) return; S.rows[drag] = fromXY(e.x, e.y); syncSliders(); render(); });
  tri.plot.on('up', () => { drag = -1; tri.plot.canvas.style.cursor = ''; });
  tri.plot.on('hover', (e) => { tri.plot.canvas.style.cursor = nearestRow(e) >= 0 ? 'grab' : ''; });
  tri.plot.canvas.addEventListener('keydown', (ev) => {
    const k = ev.key.toUpperCase(), i = NAMES.indexOf(k); if (i >= 0) { S.sel = i; syncSliders(); render(); ev.preventDefault(); return; }
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[ev.key]; if (!d) return; ev.preventDefault();
    const xy = toXY(S.rows[S.sel]), step = ev.shiftKey ? 0.05 : 0.012; let q = fromXY(xy[0] + d[0] * step, xy[1] + d[1] * step * 1.2); if (q.join() === S.rows[S.sel].join()) q = fromXY(xy[0] + d[0] * step * 2, xy[1] + d[1] * step * 2.4);
    S.rows[S.sel] = q; syncSliders(); render();
  });

  syncSliders(); render();
})();
