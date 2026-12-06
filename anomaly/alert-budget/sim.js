/* Alert budget: precision@k and recall@k of four detectors (robust z, LOF k=75, Isolation Forest, one-class SVM) on the 10,000 SYNTHETIC used-car listings, 150 of them planted by us.
 * The scores are the class scores (scikit-learn 1.9.1, seed 0): the page shows saved scores, it never refits the 10,000 listings. The numbers at k = 100 and k = 150 equal the Session 10 table. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const KMAX = 500;
  /** the four class detectors. ci = which series colour (UI.colors().c[ci]), shape = marker shape: colour AND shape, so colour is never the only cue */
  const DETS = [
    { key: 'rz', short: 'Robust z', name: 'Robust z (raw columns)', pin: 'robust_z_max', ci: 4, shape: 'diamond' },
    { key: 'lof', short: 'LOF k=75', name: 'LOF, k = 75', pin: 'lof75', ci: 6, shape: 'circle' },
    { key: 'if', short: 'Isolation Forest', name: 'Isolation Forest', pin: 'iforest_seed0', ci: 5, shape: 'triangle' },
    { key: 'oc', short: 'One-class SVM', name: 'One-class SVM', pin: 'ocsvm_nu0.02', ci: 7, shape: 'square' },
  ];
  let built = null;
  /** scores, hit curves, the kinds found in every top-k (k = 0..500), ROC AUC and average precision of the four detectors; computed once (about 40 ms) */
  function build() {
    if (built) return built;
    const L = ML.listings(), y = L.suspicious, P = L.nSuspicious, n = L.n;
    const dets = DETS.map((d) => {
      const score = ML.pinnedScores(d.pin), curve = ML.hitsCurve(y, score, KMAX), cum = new Int32Array((KMAX + 1) * 5);
      for (let k = 1; k <= KMAX; k++) { for (let j = 0; j < 5; j++) cum[k * 5 + j] = cum[(k - 1) * 5 + j]; cum[k * 5 + L.kind[curve.order[k - 1]]]++; }
      return Object.assign({}, d, { score, curve, cum, auc: ML.rocAuc(y, score), ap: ML.averagePrecision(y, score) });
    });
    return (built = { L, y, P, n, dets });
  }
  /** what a detector finds in its top k: hits (suspicious), precision, recall, the kinds found [bait, rollback, price typo, km typo, genuine] */
  function at(d, k) {
    const B = build(), hits = d.curve.hits[k];
    return { k, hits, precision: hits / k, recall: hits / B.P, kinds: Array.from(d.cum.subarray(k * 5, k * 5 + 5)), falseAlarms: k - hits };
  }
  /** a perfect detector puts all 150 suspicious listings first: precision min(1, 150 / k), recall min(1, k / 150) */
  function ceiling(k) { const P = build().P, hits = Math.min(k, P); return { k, hits, precision: hits / k, recall: hits / P }; }
  /** a random list: the share of suspicious listings is 150 / 10,000 = 0.015 wherever you look, and a list of k finds about k / 10,000 of them */
  function randomList(k) { const B = build(); return { k, hits: k * B.P / B.n, precision: B.P / B.n, recall: k / B.n }; }
  /** precision in the style of the class table: two decimals when that is exact (0.22, 1.00, 0.94), else three (0.447, 0.497) */
  function fmtPrecision(hits, k) { const v = hits / k; return Math.abs(v * 100 - Math.round(v * 100)) < 1e-9 ? v.toFixed(2) : v.toFixed(3); }
  const fmtRecall = (hits, P) => (hits / P).toFixed(3);
  const API = { KMAX, DETS, build, at, ceiling, randomList, fmtPrecision, fmtRecall };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('anomaly/alert-budget');
  const h = UI.h, B = build(), P = B.P, N = B.n, F10 = ML.class10();
  const state = { k: 100, sel: 'lof' };
  const detOf = (key) => B.dets.find((d) => d.key === key);
  const sel = () => detOf(state.sel);
  const style = (d) => ({ color: UI.colors().c[d.ci], shape: d.shape });
  const swatchHtml = (d) => { const st = style(d), sv = UI.legendSwatch(st.shape, st.color); return '<span class="sw">' + sv.outerHTML + '<span>' + d.name + '</span></span>'; };
  const f3 = (v) => v.toFixed(3);

  document.head.append(h('style', { text: '.ab table.t td small,.ab table.t th small{display:block;color:var(--muted);font-size:11.5px;font-weight:500}.ab .sw{display:inline-flex;align-items:center;gap:6px;text-align:left}.ab .sw svg{width:14px;height:14px;flex:none}.ab .tablewrap table{min-width:600px}.ab .swipe{display:none}@media(max-width:700px){.ab .swipe{display:block;margin:4px 6px 6px}}.ab table.t td.muted,.ab table.t tr.ref td{color:var(--muted)}.ab table.t tr.ref td:first-child{font-style:italic}.ab-plots{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}.ab-plots>*{min-width:0}.ab .kb{margin-top:12px}.ab .bars-title{font-size:14px;margin:12px 6px 0;color:var(--ink)}.ab .figure{width:100%;height:auto;display:block;margin:8px 0 2px}.ab .cardnote{margin:8px 6px 0}.ab p.note{margin:8px 6px 0}.ab .plotcard .tablewrap{margin:0 2px}.ab table.txt th,.ab table.txt td{text-align:left;vertical-align:top}.ab table.txt td:first-child{white-space:nowrap}' }));
  stage.classList.add('ab'); side.classList.add('ab');
  const card = (title) => { const c = h('section', { class: 'card plotcard' }, h('h3', { text: title })); stage.append(c); return c; };
  const note = (parent, html, cls) => { const n = UI.note(parent, html, cls); n.classList.add('cardnote'); return n; };

  /* ---------- side column ---------- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'Each detector gives you a ranked list. The analysts read the top <b>k</b> listings. You will raise the budget k from 100 to 300. <b>What happens to precision@k (the share of the k listings that are suspicious) and to recall@k (the share of all 150 suspicious listings you find)?</b>',
    options: ['Both rise: reading more listings is always better', 'Precision falls and recall rises', 'Precision rises and recall falls', 'Both stay the same'], answer: 1, reveal: '',
    onReveal() { box.querySelector('.reveal').innerHTML = revealText(); },
  });
  function revealText() {
    const d = detOf('lof'), a = at(d, 100), b = at(d, 300), c = at(d, 150);
    return '<b>Precision falls and recall rises.</b> For LOF k=75, precision goes from ' + fmtPrecision(a.hits, 100) + ' at k = 100 to ' + fmtPrecision(b.hits, 300) + ' at k = 300, and recall from ' + fmtRecall(a.hits, P) + ' to ' + fmtRecall(b.hits, P) + '. Every extra listing you read adds to k, but only a suspicious one adds to the hits, and there are only 150 of them. At <b>k = 150</b> the two lines cross: precision and recall are both (hits ÷ 150), so they are equal (' + fmtPrecision(c.hits, 150) + ' for LOF). Drag the budget to see it for all four detectors.';
  }

  const c1 = UI.panel(side, 'Your alert budget');
  const kS = UI.slider(c1, { label: 'Alert budget k (listings reviewed)', min: 10, max: KMAX, step: 1, value: state.k, fmt: (v) => String(Math.round(v)), help: 'The analysts can read 100 of the 10,000 listings a day. 150 of the listings are suspicious.', onInput(v) { setK(Math.round(v), true); } });
  UI.buttons(c1, [{ id: 'b100', label: 'k = 100', title: 'The analysts\' day: 1% of the 10,000 listings', onClick() { setK(100); } }, { id: 'b150', label: 'k = 150', title: 'The number of suspicious listings', onClick() { setK(150); } }, { id: 'b300', label: 'k = 300', onClick() { setK(300); } }]);
  const c2 = UI.panel(side, 'Detector for the readouts and the bars');
  const detSeg = UI.seg(c2, { label: 'Detector', value: state.sel, options: DETS.map((d) => ({ value: d.key, label: d.short })), help: 'You can also click a row of the table.', onChange(v) { setSel(v); } });
  const c3 = UI.panel(side, 'Readouts');
  const RD = UI.read(c3, [{ id: 'det', label: 'Detector' }, { id: 'k', label: 'Budget k' }, { id: 'found', label: 'Suspicious found in the top k', title: 'The hits' }, { id: 'prec', label: 'Precision@k', title: 'hits divided by k' }, { id: 'rec', label: 'Recall@k', title: 'hits divided by 150' },
    { id: 'ceil', label: 'Highest recall any detector can reach', title: 'A perfect detector finds min(k, 150) of the 150' }, { id: 'false', label: 'Genuine listings among the k (false alarms)' }, { id: 'rand', label: 'Precision of a random list' }]);
  const arith = UI.note(c3, '');
  UI.note(c3, ANO.NOTE + ' The numbers are the class run (scikit-learn 1.9.1), saved: the page does not refit anything.');

  /* ---------- stage ---------- */
  const tc = card('Four detectors at your budget');
  tc.append(h('p', { class: 'note swipe', text: 'Swipe the table sideways to see every column.' }));
  const tbl = ANO.table(tc, { caption: 'Precision, recall, suspicious listings found, ROC AUC and average precision of four detectors, a perfect detector and a random list at the budget k', onRow(i) { if (i < B.dets.length) setSel(B.dets[i].key); } });
  const tNote = note(tc, '', 'callout');
  note(tc, '<b>Precision@k</b> = suspicious listings among the top k, divided by k. <b>Recall@k</b> = suspicious listings among the top k, divided by all 150. <b>Green</b> means as good as a perfect detector can be at this k. ROC AUC and average precision look at the whole ranking of 10,000 listings, so they do not change with k.');

  const plots = h('div', { class: 'ab-plots' }); stage.append(plots);
  const legendHost = h('div', { style: { gridColumn: '1 / -1' } });
  const pPlot = UI.plotCard(plots, 'Precision@k as the budget grows', { hover: true, aspectFn: (w) => (w < 480 ? 1.1 : 1.3), margin: { l: 52, r: 14, t: 22, b: 44 }, label: 'Precision at k against the budget k for four detectors' }, 'Drag along the plot, or use the slider. The thin dotted vertical line is k = 150, the number of suspicious listings.');
  const rPlot = UI.plotCard(plots, 'Recall@k as the budget grows', { hover: true, aspectFn: (w) => (w < 480 ? 1.1 : 1.3), margin: { l: 52, r: 14, t: 22, b: 44 }, label: 'Recall at k against the budget k for four detectors' }, 'The dotted line is a perfect detector.');
  plots.prepend(legendHost);

  const kc = card('Which kinds of suspicious listing does each detector find in its top k?');
  const kindTbl = ANO.table(kc, { caption: 'Kinds found in the top k by each detector', onRow(i) { setSel(B.dets[i].key); } });
  const barsTitle = h('p', { class: 'bars-title' });
  const bars = ANO.kindBars(null, { genuineLabel: 'Genuine listings (false alarms)' }); bars.el.className = 'kb'; bars.el.style.padding = '0 2px';
  kc.append(barsTitle, bars.el);
  const kNote = note(kc, '', 'callout');

  const rc = card('ROC AUC and precision@k can disagree');
  const rocNote = note(rc, '', 'callout');
  UI.buttons(rc, [{ id: 'showif', label: 'Show the Isolation Forest at k = 100', onClick() { setSel('if'); setK(100); } }]);
  rc.lastElementChild.style.margin = '8px 6px 0';

  const sc = card('How would you know the recall in real life?');
  const rs = F10.recall_from_sample;
  note(sc, 'You do not have the labels of all 10,000 listings, so you cannot count the 150. <b>Precision@k</b> you get by having the analysts read the alerts. <b>Recall@k</b> needs a <b>random sample</b> of listings that analysts label in full, so that the suspicious ones in the sample show how many the detector caught.');
  const fig = h('div'); sc.append(fig);
  const sampleNote = note(sc, '');
  const dc = card('What the four detectors are');
  const whatTbl = ANO.table(dc, { caption: 'The four detectors: what each one scores and which columns it sees' }); whatTbl.el.classList.add('txt'); whatTbl.set(['Detector', 'What it scores', 'What it sees'], [
    [{ html: swatchHtml(DETS[0]) }, 'How many robust standard deviations (median and MAD) the price, the km or the age is from the middle; the largest of the three.', 'The raw columns, one at a time.'],
    [{ html: swatchHtml(DETS[1]) }, 'How much sparser the listing\'s neighbourhood is than the neighbourhoods of its 75 nearest listings.', 'Context features: age, km per year, price as a share of the list price.'],
    [{ html: swatchHtml(DETS[2]) }, 'How few random cuts are needed to isolate the listing (200 trees, seed 0).', 'The same context features.'],
    [{ html: swatchHtml(DETS[3]) }, 'How far outside a boundary around the normal listings it lies (nu = 0.02, rbf kernel).', 'The same context features.']]);
  const f20 = F10.model_based.scorecard.find((r) => r.name.indexOf('LOF k=20') === 0), seeds = F10.model_based.if_seeds_summary;
  note(dc, '<b>This ranking belongs to this table.</b> The listings are synthetic and the 150 suspicious ones are planted by us, so LOF with k = 75 wins here. LOF with scikit-learn\'s default k = 20 has precision@100 ' + f20.precision_at_k.toFixed(2) + ', and the Isolation Forest ' + seeds.min.toFixed(2) + ' to ' + seeds.max.toFixed(2) + ' over ten seeds. Other data, other features or other kinds of anomaly can reorder the detectors.');

  /* ---------- the figure for recall from a sample (static) ---------- */
  function sampleFigure() {
    const NS = 'http://www.w3.org/2000/svg', W = 640, x = (v) => 30 + v * 580, [lo, hi] = rs.clopper_pearson_95;
    const el = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };
    const s = el('svg', { viewBox: '0 0 ' + W + ' 100', class: 'figure', role: 'img', 'aria-label': 'Recall from a random labelled sample: the estimate ' + f3(rs.estimated_recall) + ', the 95% interval ' + f3(lo) + ' to ' + f3(hi) + ', and the true recall ' + f3(rs.true_recall) + ' on a scale from 0 to 1' });
    s.append(el('line', { x1: x(0), x2: x(1), y1: 62, y2: 62, style: 'stroke:var(--axis);stroke-width:1.5' }));
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => { s.append(el('line', { x1: x(v), x2: x(v), y1: 58, y2: 66, style: 'stroke:var(--axis);stroke-width:1.5' }), el('text', { x: x(v), y: 84, 'text-anchor': 'middle', style: 'fill:var(--muted);font-size:12px' }, String(v))); });
    s.append(el('rect', { x: x(lo), y: 53, width: x(hi) - x(lo), height: 18, rx: 4, style: 'fill:var(--c1);fill-opacity:.28;stroke:var(--c1);stroke-width:1.5' }),
      el('text', { x: (x(lo) + x(hi)) / 2, y: 22, 'text-anchor': 'middle', style: 'fill:var(--ink2);font-size:12.5px;font-weight:600' }, '95% interval ' + f3(lo) + ' to ' + f3(hi)),
      el('circle', { cx: x(rs.estimated_recall), cy: 62, r: 7, style: 'fill:var(--c1);stroke:var(--card);stroke-width:2' }),
      el('text', { x: x(rs.estimated_recall) + 8, y: 44, 'text-anchor': 'start', style: 'fill:var(--ink);font-size:12.5px;font-weight:700' }, 'sample estimate ' + f3(rs.estimated_recall)),
      el('path', { d: 'M' + x(rs.true_recall) + ' 53 L' + (x(rs.true_recall) + 8) + ' 62 L' + x(rs.true_recall) + ' 71 L' + (x(rs.true_recall) - 8) + ' 62 Z', style: 'fill:var(--c2);stroke:var(--card);stroke-width:2' }),
      el('text', { x: x(rs.true_recall) - 9, y: 44, 'text-anchor': 'end', style: 'fill:var(--ink);font-size:12.5px;font-weight:700' }, 'true recall ' + f3(rs.true_recall)));
    return s;
  }
  fig.append(sampleFigure());
  sampleNote.innerHTML = 'One random sample of <b>' + ANO.n(rs.sample_size) + '</b> listings (seed 0) holds <b>' + rs.positives_in_sample + '</b> suspicious ones (we expected ' + Math.round(rs.expected_positives) + '). LOF k=75\'s top 100 caught <b>' + rs.caught_by_lof75_top100 + '</b> of them: estimated recall ' + rs.caught_by_lof75_top100 + ' ÷ ' + rs.positives_in_sample + ' = <b>' + f3(rs.estimated_recall) + '</b>. With so few suspicious listings the exact 95% interval (Clopper-Pearson) is wide: <b>' + f3(rs.clopper_pearson_95[0]) + ' to ' + f3(rs.clopper_pearson_95[1]) + '</b>. Because the data is planted we know the truth, <b>' + f3(rs.true_recall) + '</b>, and it lies inside. A different sample gives a different estimate.';

  /* ---------- state changes ---------- */
  function setK(k, fromSlider) { state.k = Math.max(10, Math.min(KMAX, Math.round(k))); if (!fromSlider) kS.set(state.k); render(); }
  function setSel(key) { state.sel = key; detSeg.set(key); render(); }

  /* ---------- drawing ---------- */
  function drawCurves(p, metric) {
    p.xlim = [0, KMAX]; p.ylim = [0, 1.06]; p._layout(); const col = p.col, c = p.ctx, k = state.k, lab = metric === 'p' ? 'precision@k' : 'recall@k';
    p.axes({ xlabel: 'budget k (listings reviewed)', ylabel: lab, xticks: [0, 100, 200, 300, 400, 500], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: (v) => v.toFixed(2) });
    const val = (d, kk) => { const r = at(d, kk); return metric === 'p' ? r.precision : r.recall; }, cv = (kk) => { const r = ceiling(kk); return metric === 'p' ? r.precision : r.recall; };
    p.clip(() => {
      p.seg(P, 0, P, 1.06, { color: col.axis, w: 1.2, dash: [2, 4] });
      const ce = []; for (let kk = 1; kk <= KMAX; kk++) ce.push([kk, cv(kk)]); p.line(ce, { color: col.ink2, w: 1.8, dash: [2, 5] });
      const order = B.dets.filter((d) => d.key !== state.sel).concat([sel()]);
      order.forEach((d) => { const st = style(d), pts = []; for (let kk = 1; kk <= KMAX; kk++) pts.push([kk, val(d, kk)]); p.line(pts, { color: st.color, w: d.key === state.sel ? 3.2 : 2, alpha: d.key === state.sel ? 1 : 0.8 }); });
      p.seg(k, 0, k, 1.06, { color: col.ink, w: 1.5, dash: [6, 4] });
    });
    p.text(P, 0.035, '150', { align: 'left', dx: 4, size: 11.5, color: col.muted });
    p.dot(k, cv(k), { r: 4.5, shape: 'circle', fill: col.surface, stroke: col.ink2, lw: 2 });
    B.dets.forEach((d) => { if (d.key === state.sel) return; const st = style(d); p.dot(k, val(d, k), { r: 5.5, shape: st.shape, fill: st.color }); });
    const sd = sel(), ss = style(sd), sv = val(sd, k); p.dot(k, sv, { r: 8, shape: ss.shape, fill: ss.color, lw: 2 });
    const right = k > KMAX * 0.78; p.text(k, sv, metric === 'p' ? fmtPrecision(at(sd, k).hits, k) : fmtRecall(at(sd, k).hits, P), { dx: right ? -13 : 13, dy: sv > 0.9 ? 14 : -12, align: right ? 'right' : 'left', halo: true, weight: 700, size: 12.5, color: col.ink });
    p.text(k, 1.06, 'k = ' + k, { align: right ? 'right' : 'left', dx: right ? -5 : 5, dy: 9, size: 12, weight: 700, color: col.ink, halo: true });
    const r = at(sd, k); p.setLabel(lab + ' against the budget k. At k = ' + k + ', ' + sd.name + ' has ' + (metric === 'p' ? 'precision ' + fmtPrecision(r.hits, k) : 'recall ' + fmtRecall(r.hits, P)) + '. A perfect detector has ' + (metric === 'p' ? ceiling(k).precision.toFixed(2) : ceiling(k).recall.toFixed(3)) + '.');
    return c;
  }
  pPlot.plot.draw = (p) => drawCurves(p, 'p'); rPlot.plot.draw = (p) => drawCurves(p, 'r');
  [pPlot.plot, rPlot.plot].forEach((pl) => {
    const set = (pt) => setK(pt.x, false); pl.canvas.style.cursor = 'ew-resize';
    pl.on('down', (pt) => { set(pt); return true; }).on('move', (pt) => set(pt));
  });

  /* ---------- the rest of the screen ---------- */
  function drawLegend() {
    legendHost.textContent = '';
    const items = B.dets.map((d) => { const st = style(d); return { label: d.name, color: st.color, shape: st.shape }; }); items.push({ label: 'A perfect detector', color: UI.colors().ink2, shape: 'dash' });
    UI.legend(legendHost, items);
  }
  function render() {
    const k = state.k, d0 = sel(), cur = ceiling(k), rnd = randomList(k), eps = 1e-9;
    // metrics table
    const rows = B.dets.map((d) => {
      const r = at(d, k);
      return [{ html: swatchHtml(d), strong: d.key === state.sel },
        { html: fmtPrecision(r.hits, k) + '<small>' + r.hits + ' / ' + k + '</small>', cls: r.precision >= cur.precision - eps ? 'good' : '' },
        { html: fmtRecall(r.hits, P) + '<small>' + r.hits + ' / ' + P + '</small>', cls: r.recall >= cur.recall - eps ? 'good' : '' },
        { text: r.hits + ' of ' + P }, { text: f3(d.auc) }, { text: f3(d.ap) }];
    });
    rows.push([{ text: 'A perfect detector (the ceiling)' }, { html: fmtPrecision(cur.hits, k) + '<small>' + cur.hits + ' / ' + k + '</small>' }, { html: fmtRecall(cur.hits, P) + '<small>' + cur.hits + ' / ' + P + '</small>' }, { text: cur.hits + ' of ' + P }, { text: '1.000' }, { text: '1.000' }]);
    rows.push([{ text: 'A random list (on average)' }, { text: f3(rnd.precision) }, { text: f3(rnd.recall) }, { text: 'about ' + (rnd.hits < 10 ? rnd.hits.toFixed(1) : Math.round(rnd.hits)) + ' of ' + P }, { text: '0.500' }, { text: 'about ' + f3(rnd.precision) }]);
    tbl.set(['Detector', { html: 'Precision@k<small>hits ÷ k</small>' }, { html: 'Recall@k<small>hits ÷ 150</small>' }, { html: 'Suspicious found<small>the hits</small>' }, { html: 'ROC AUC<small>all 10,000, not k</small>' }, { html: 'Average precision<small>all 10,000, not k</small>' }], rows, { highlight: B.dets.indexOf(d0), selected: B.dets.indexOf(d0) });
    Array.from(tbl.el.querySelectorAll('tbody tr')).slice(B.dets.length).forEach((tr) => { tr.classList.add('ref'); tr.style.cursor = 'default'; tr.removeAttribute('tabindex'); });
    tNote.innerHTML = k === P ? '<b>k = 150: precision equals recall for every detector.</b> Both are the number of hits divided by 150: precision divides by k, recall divides by the number of suspicious listings, and here the two numbers are the same.'
      : k < P ? 'At k = ' + k + ' even a perfect detector finds only ' + k + ' of the 150, so its recall is ' + fmtRecall(k, P) + ' (k ÷ 150), not 1. A detector with precision 1.00 here is already at that ceiling.'
        : 'Past k = 150 you read more listings than there are suspicious ones. Even a perfect detector now has precision ' + fmtPrecision(P, k) + ' (150 ÷ k) while its recall is 1. Real detectors lose precision faster: <b>precision falls and recall rises</b>.';
    // readouts
    const r = at(d0, k);
    RD.set('det', d0.name); RD.set('k', ANO.n(k)); RD.set('found', r.hits + ' of ' + P); RD.set('prec', fmtPrecision(r.hits, k), r.precision >= cur.precision - eps ? 'good' : r.precision < 0.5 ? 'bad' : '');
    RD.set('rec', fmtRecall(r.hits, P), r.recall >= cur.recall - eps ? 'good' : ''); RD.set('ceil', fmtRecall(cur.hits, P) + ' (' + cur.hits + ' ÷ ' + P + ')'); RD.set('false', ANO.n(r.falseAlarms) + ' of ' + ANO.n(k)); RD.set('rand', f3(rnd.precision) + ' (150 ÷ 10,000)');
    arith.innerHTML = '<b>' + d0.short + ':</b> precision@' + k + ' = ' + r.hits + ' ÷ ' + k + ' = ' + fmtPrecision(r.hits, k) + '. Recall@' + k + ' = ' + r.hits + ' ÷ ' + P + ' = ' + fmtRecall(r.hits, P) + '. ' + (r.recall >= cur.recall - eps ? 'A perfect detector also finds ' + cur.hits + ' of the 150, so ' + d0.short + ' is at the ceiling.' : 'A perfect detector would find ' + cur.hits + ' of the 150: this detector finds ' + (100 * r.hits / cur.hits).toFixed(0) + '% of that.');
    // kinds
    const names = ['Bait price', 'Odometer rollback', 'Price typo', 'Km typo'], totals = [45, 40, 35, 30];
    kindTbl.set(['Detector'].concat(names.map((nm, j) => ({ html: nm + '<small>of ' + totals[j] + '</small>' }))).concat([{ html: 'Genuine<small>false alarms</small>' }]), B.dets.map((d) => {
      const kk = at(d, k).kinds; return [{ html: swatchHtml(d), strong: d.key === state.sel }].concat([0, 1, 2, 3].map((j) => ({ text: String(kk[j]), cls: kk[j] === 0 ? 'bad' : kk[j] >= totals[j] ? 'good' : '' }))).concat([{ text: String(kk[4]) }]);
    }), { highlight: B.dets.indexOf(d0), selected: B.dets.indexOf(d0) });
    barsTitle.innerHTML = '<b>' + d0.name + '</b>: the top ' + ANO.n(k) + ' listings, kind by kind';
    bars.set(r.kinds, { listSize: k, note: ANO.n(r.hits) + ' suspicious and ' + ANO.n(r.falseAlarms) + ' genuine in the top ' + ANO.n(k) + '. The bar of a kind is the share of that kind found; the grey bar is the share of the list that is genuine.' });
    const zero = [0, 1, 2, 3].filter((j) => r.kinds[j] === 0).map((j) => names[j].toLowerCase()), full = [0, 1, 2, 3].filter((j) => r.kinds[j] >= totals[j]).map((j) => names[j].toLowerCase());
    kNote.innerHTML = '<b>' + d0.short + ' at k = ' + k + ':</b> ' + (zero.length ? 'finds none of the ' + zero.join(' or ') + ' listings' : 'finds at least one of every kind') + (full.length ? '; finds every ' + full.join(' and every ') + ' listing' : '') + '. Red cells in the table are kinds that detector misses completely. The kinds are the planted truth, which no detector ever sees. In real life an analyst would have to read each alert to know.';
    // ROC AUC against precision@k
    const di = detOf('if'), dv = detOf('oc'), ri = at(di, k), rv = at(dv, k);
    const same = f3(di.auc) === f3(dv.auc), r500 = at(di, 500), r100 = at(di, 100);
    rocNote.innerHTML = 'The Isolation Forest and the one-class SVM have ' + (same ? 'the <b>same ROC AUC, ' + f3(di.auc) + '</b>' : 'ROC AUC <b>' + f3(di.auc) + '</b> and <b>' + f3(dv.auc) + '</b>') + ', but at k = ' + k + ' their precision is <b>' + fmtPrecision(ri.hits, k) + '</b> and <b>' + fmtPrecision(rv.hits, k) + '</b>. Their average precision is ' + f3(di.ap) + ' and ' + f3(dv.ap) + '. A random list has ROC AUC 0.500 and precision ' + f3(rnd.precision) + '. <b>ROC AUC flatters when positives are rare.</b> Only 150 of the 10,000 listings are suspicious, so a ranking can hold most of them in its top 5% and still fill its top 100 with genuine listings: the Isolation Forest holds ' + r500.hits + ' of the 150 in its top 500, yet ' + r100.kinds[4] + ' genuine listings fill its top 100. The analysts read the top ' + k + ', so judge a detector by precision@k at the budget you really have.';
    pPlot.plot.redraw(); rPlot.plot.redraw();
  }
  window.addEventListener('themechange', () => { drawLegend(); render(); });
  drawLegend(); render();
})();
