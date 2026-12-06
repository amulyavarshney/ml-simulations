/* Detector scorecard on the 10,000 SYNTHETIC used-car listings (the 150 suspicious ones are planted by us): twelve detectors by kind of suspicious listing at the alert budget you choose
 * (precision@k, recall@k, average precision, ROC AUC, and how many baits, rollbacks, price typos, km typos and genuine listings are in the top k), a feature toggle (context features or raw
 * columns, which changes LOF k=75, Isolation Forest, one-class SVM and their rank average) and the class sweeps (LOF k and the label-free overlap rule, one-class SVM nu and gamma,
 * Isolation Forest over ten seeds). Every score is read from the class run (scikit-learn 1.9.1, seed 0; ML.pinnedScores), so the k = 100 rows equal the slides. Nothing is fitted live. */
(function () {
  'use strict';
  const { stage, side } = UI.shell('anomaly/detector-scorecard');
  const h = UI.h;

  /* DATA-BEGIN: no UI in this block, so the same code can be run in Node to check every number on the page */
  const Lst = ML.listings(), Y = Lst.suspicious, KIND = Lst.kind, F = ML.class10(), MB = F.model_based;
  const TOTALS = [45, 40, 35, 30], NPLANT = 150, KLAB = ['bait', 'rollback', 'price typo', 'km typo'];
  /** the rows of the scorecard. pin = the class score array (context features or raw columns for the model-based rows); rawPin = the class score on the raw columns (null: no class run);
   *  members = a rank average of other rows; compute = made on this page from the listings. mdl = the row follows the feature toggle. */
  const ROWS = [
    { key: 'z', grp: 'raw', short: 'z-score', label: 'z-score', name: 'z-score', sees: 'price, km, age', pin: 'z_max' },
    { key: 'rz', grp: 'raw', short: 'robust z', label: 'Robust z (median and MAD)', name: 'Robust z', sees: 'price, km, age', pin: 'robust_z_max' },
    { key: 'iqr', grp: 'raw', short: 'IQR', label: 'IQR fences', name: 'IQR fences', sees: 'price, km, age', pin: 'iqr' },
    { key: 'zl', grp: 'logs', short: 'z (logs)', label: 'z-score on logs', name: 'z-score on logs', sees: 'ln price, ln km, age', pin: 'z_max_log' },
    { key: 'rzl', grp: 'logs', short: 'robust z (logs)', label: 'Robust z on logs', name: 'Robust z on logs', sees: 'ln price, ln km, age', pin: 'robust_z_max_log' },
    { key: 'iqrl', grp: 'logs', short: 'IQR (logs)', label: 'IQR fences on logs', name: 'IQR fences on logs', sees: 'ln price, ln km, age', compute: () => ML.baselineScore([Lst.price.map(Math.log), Lst.km_k.map(Math.log), Lst.age], 'iqr') },
    { key: 'res', grp: 'res', short: 'residual', label: 'Robust z of the log-price residual', name: 'Price residual, robust z', sees: 'ln price given age, km, segment, fuel', pin: 'residual_robust_z' },
    { key: 'lof20', grp: 'det', mdl: true, short: 'LOF 20', label: 'LOF, k = 20 (scikit-learn default)', name: 'LOF, k = 20', pin: 'lof20', rawPin: null },
    { key: 'lof75', grp: 'det', mdl: true, short: 'LOF 75', label: 'LOF, k = 75', name: 'LOF, k = 75', pin: 'lof75', rawPin: 'lof75_raw' },
    { key: 'if', grp: 'det', mdl: true, short: 'Isolation Forest', label: 'Isolation Forest, 200 trees, seed 0', name: 'Isolation Forest', pin: 'iforest_seed0', rawPin: 'iforest_raw_seed0' },
    { key: 'oc', grp: 'det', mdl: true, short: 'one-class SVM', label: 'One-class SVM, nu = 0.02', name: 'One-class SVM', pin: 'ocsvm_nu0.02', rawPin: 'ocsvm_raw' },
    { key: 'avg', grp: 'det', mdl: true, short: 'rank average', label: 'Rank average of LOF 75, Isolation Forest, one-class SVM', name: 'Rank average', members: ['lof75', 'if', 'oc'] },
  ];
  const rowOf = (key) => ROWS.find((r) => r.key === key);
  const CTX_SEES = 'age, km/year, price share', RAW_SEES = 'age, ln km, ln price, ln list price';
  const seesOf = (row, mode) => (row.mdl ? (row.members ? 'rank average of the three rows above' : mode === 'raw' ? RAW_SEES : CTX_SEES) : row.sees);
  const cache = {};
  /** the score array (higher = more anomalous) of a row in a feature mode ('ctx' or 'raw'), or null when the class run has none */
  function scoreOf(row, mode) {
    const key = row.key + ':' + (row.mdl ? mode : 'x'); if (key in cache) return cache[key];
    let s = null;
    if (!row.mdl) s = row.pin ? ML.pinnedScores(row.pin) : row.compute();
    else if (row.members) { const parts = row.members.map((m) => scoreOf(rowOf(m), mode)); s = parts.every(Boolean) ? ML.rankAverage(parts) : null; }
    else { const pin = mode === 'raw' ? row.rawPin : row.pin; s = pin ? ML.pinnedScores(pin) : null; }
    cache[key] = s; return s;
  }
  const evCache = {};
  /** {score, order (every row, highest score first, ties by row number), ap, auc} or null */
  function evalOf(row, mode) {
    const key = row.key + ':' + (row.mdl ? mode : 'x'); if (key in evCache) return evCache[key];
    const s = scoreOf(row, mode); let ev = null;
    if (s) ev = { score: s, order: ML.rankOrder(s), ap: ML.averagePrecision(Y, s), auc: ML.rocAuc(Y, s), pos: null };
    evCache[key] = ev; return ev;
  }
  /** the top k of a detector: kinds found [bait, rollback, price typo, km typo, genuine], precision and recall */
  function atK(ev, k) {
    const top = ev.order.slice(0, k), counts = [0, 0, 0, 0, 0]; for (const i of top) counts[KIND[i]]++;
    const found = k - counts[4]; return { k, top, counts, found, p: found / k, r: found / NPLANT };
  }
  const tableAt = (k, mode) => ROWS.map((row) => { const ev = evalOf(row, mode); return { row, ev, m: ev ? atK(ev, k) : null }; });
  /** the rank of every row in a detector's list (0 = top), made once on demand */
  function posOf(ev) { if (!ev.pos) { ev.pos = new Int32Array(ev.order.length); ev.order.forEach((i, j) => { ev.pos[i] = j; }); } return ev.pos; }

  const COLS = [
    { id: 'p', dir: 1, get: (t) => t.m.p }, { id: 'r', dir: 1, get: (t) => t.m.r }, { id: 'ap', dir: 1, get: (t) => t.ev.ap }, { id: 'auc', dir: 1, get: (t) => t.ev.auc },
    { id: 'c0', dir: 1, get: (t) => t.m.counts[0] }, { id: 'c1', dir: 1, get: (t) => t.m.counts[1] }, { id: 'c2', dir: 1, get: (t) => t.m.counts[2] }, { id: 'c3', dir: 1, get: (t) => t.m.counts[3] },
    { id: 'c4', dir: -1, get: (t) => t.m.counts[4] },
  ];
  /** per column the indices of the best rows (all rows that tie) and the best value; rows without a class run are skipped */
  function leaders(tab) {
    const out = {};
    COLS.forEach((c) => {
      let best = NaN; tab.forEach((t) => { if (!t.m) return; const v = c.get(t); if (Number.isNaN(best) || (c.dir > 0 ? v > best + 1e-12 : v < best - 1e-12)) best = v; });
      out[c.id] = { best, idx: tab.map((t, i) => (t.m && Math.abs(c.get(t) - best) < 1e-9 ? i : -1)).filter((i) => i >= 0) };
    });
    return out;
  }
  /** the share of a planted kind that a list found: 10% or fewer is a miss (red), 25% or fewer is weak (amber) */
  const share = (m, kd) => m.counts[kd] / TOTALS[kd];
  const level = (m, kd) => (share(m, kd) <= 0.1 + 1e-9 ? 'bad' : share(m, kd) <= 0.25 + 1e-9 ? 'warn' : '');
  const f2 = (v) => (+v).toFixed(2), f3 = (v) => (+v).toFixed(3);
  const names = (tab, idx, max) => { const n = idx.map((i) => tab[i].row.short); return n.length > (max || 4) ? n.slice(0, max || 4).join(', ') + ' and ' + (n.length - (max || 4)) + ' more' : n.join(n.length === 2 ? ' and ' : ', '); };
  /** the sentences under the table, built from the numbers of the table (HTML) */
  function facts(tab, k, mode) {
    const lead = leaders(tab), ids = ['p', 'c0', 'c1', 'c2', 'c3'], distinct = new Set(); ids.forEach((id) => lead[id].idx.forEach((i) => distinct.add(i)));
    const kindLead = [0, 1, 2, 3].map((kd) => KLAB[kd] + ': <b>' + names(tab, lead['c' + kd].idx, 3) + '</b> (' + lead['c' + kd].best + ' of ' + TOTALS[kd] + ')').join('; ');
    const a = '<b>No row leads every column.</b> Precision@' + k + ': <b>' + names(tab, lead.p.idx, 3) + '</b> (' + f2(lead.p.best) + '). Most found, by kind, ' + kindLead + '. ' + distinct.size + ' different rows lead at least one of these five columns.';
    const miss = [0, 1, 2, 3].map((kd) => { const n = tab.filter((t) => t.m && share(t.m, kd) <= 0.1 + 1e-9).map((t) => t.row.short); return KLAB[kd] + ': ' + (n.length ? n.join(', ') : 'no row'); });
    const withRun = tab.filter((t) => t.m), flagged = withRun.filter((t) => [0, 1, 2, 3].some((kd) => level(t.m, kd))), clean = withRun.filter((t) => !flagged.includes(t));
    const b = '<b>Blind spots.</b> Rows that find 10% or fewer of a kind (red), by kind. ' + miss.join('. ') + '. ' + flagged.length + ' of the ' + withRun.length + ' rows have at least one red or amber cell' +
      (clean.length ? '; ' + (clean.length === 1 ? 'the exception is ' : 'the exceptions are ') + clean.map((t) => t.row.short).join(' and ') + ', but ' + (clean.length === 1 ? 'it' : 'neither') + ' still does not lead every column.' : ', so each detector is blind to something.');
    const avg = tab.find((t) => t.row.key === 'avg'), mem = ['lof75', 'if', 'oc'].map((key) => tab.find((t) => t.row.key === key)).filter((t) => t.m);
    let c = '';
    if (avg && avg.m && mem.length === 3) {
      const bestM = mem.reduce((u, v) => (v.m.p > u.m.p + 1e-12 ? v : u)), rel = avg.m.p < bestM.m.p - 1e-9 ? 'below' : avg.m.p > bestM.m.p + 1e-9 ? 'above' : 'equal to';
      c = '<b>' + (rel === 'below' ? 'Averaging is not a free win.' : 'Averaging against its best member.') + '</b> The rank average of LOF 75, Isolation Forest and one-class SVM has precision@' + k + ' ' + f2(avg.m.p) + ', ' + rel + ' its best member (' + bestM.row.short + ', ' + f2(bestM.m.p) + ')' + (rel === 'below' ? ', because a weak detector dilutes a strong one.' : '.') +
        (lead.c1.idx.includes(tab.indexOf(avg)) ? ' It does find the most rollbacks of all rows (' + avg.m.counts[1] + ' of 40): averaging helps that kind' + (rel === 'below' ? ' and costs precision.' : '.') : '');
    }
    const ifr = tab.find((t) => t.row.key === 'if'), d = '<b>ROC AUC flatters.</b> The Isolation Forest has ROC AUC ' + f3(ifr.ev.auc) + ' but precision@' + k + ' ' + f2(ifr.m.p) + '. A random list has precision ' + (NPLANT / Lst.n).toFixed(3) + ' (1.5% of the listings are suspicious). Judge a detector by precision at the budget you can afford.';
    let e = '';
    if (mode === 'raw' && ifr.m) { const sg = ifSegments('raw', k), lux = sg[4]; e = '<b>Why the forest falls on the raw columns.</b> ' + lux + ' of its top ' + k + ' are Luxury listings, and Luxury is only ' + (100 * TABLE_SEGMENTS[4] / Lst.n).toFixed(1) + '%' + ' of the table. The list-price column takes only five values, so the forest cuts a rare segment off after a few cuts and scores it as odd. Without that column it reaches ' + RAW_NO_LIST_PRICE.toFixed(2) + ' at k = 100 (mean of 5 seeds).'; }
    return { lead, a, b, c, d, e };
  }

  /* the class sweeps (findings10.json through pinned10.js) */
  const LOFK = [5, 10, 20, 35, 50, 75, 100, 200].map((k) => ({ k, p: MB.lof_k_sweep[k].p100, ap: MB.lof_k_sweep[k].ap }));
  const OVERLAP = LOFK.slice(0, -1).map((q, i) => ({ a: q.k, b: LOFK[i + 1].k, shared: F.lof_top100_overlap_next_k[q.k + '_vs_' + LOFK[i + 1].k] }));
  const KINDS_BY_LOFK = { 20: MB.scorecard.find((s) => /k=20/.test(s.name)).kinds_in_top_k, 75: MB.scorecard.find((s) => s.name === 'LOF k=75').kinds_in_top_k };
  const NU = ['0.005', '0.01', '0.02', '0.05', '0.1'].map((s) => ({ nu: +s, key: s, p: MB.ocsvm_nu_sweep[s].p100, ap: MB.ocsvm_nu_sweep[s].ap }));
  const NU_PROP = { '0.02': MB['ocsvm_nu0.02_property'], '0.05': MB['ocsvm_nu0.05_property'] };
  const GAMMA = [['0.1', 0.1, '0.1'], ['0.3', 0.3, '0.3'], ['scale', 1 / 3, 'scale (0.333)'], ['1.0', 1, '1'], ['3.0', 3, '3']].map((q) => ({ key: q[0], x: q[1], label: q[2], p: MB['ocsvm_gamma_sweep_nu0.02_p100'][q[0]] }));
  const SEEDS = MB.if_seeds_p100, SEED_SUM = MB.if_seeds_summary, TREES = ['10', '50', '100', '200', '500'].map((t) => ({ trees: +t, p: MB.if_trees_sweep_p100_mean_5_seeds[t] })), IF_RAW_MEAN5 = MB.on_raw_columns_if_mean_5_seeds_p100;
  /* Isolation Forest max_samples (points drawn for each tree), context features, precision@100, mean of 5 seeds: findings10.json isolation.max_samples_sweep_context_p100_mean_5_seeds (the class run, seed 0, at the
   * default 256 is 0.48, its 5-seed mean 0.458). The core file's copy of the findings may not have the key yet, so the numbers are repeated here as the fallback. */
  const MS_SRC = (F.isolation && F.isolation.max_samples_sweep_context_p100_mean_5_seeds) || { 64: 0.052, 256: 0.458, 1024: 0.778, 10000: 0.89 };
  const MAXS = [64, 256, 1024, 10000].map((m) => ({ m, p: MS_SRC[m], share: m / Lst.n }));
  /* findings10.json isolation.raw_columns: the same forest on the raw columns WITHOUT the list-price column reaches 0.25 (mean of 5 seeds); with it, 0.07 (seed 0) */
  const RAW_NO_LIST_PRICE = (F.isolation && F.isolation.raw_columns && F.isolation.raw_columns.p100_without_list_price_column_5_seed_mean) || 0.25;
  /** the segments (Hatchback, Sedan, Compact SUV, SUV, Luxury) of the top k of the Isolation Forest in a feature mode, and of the whole table */
  const SEGS = Lst.segmentNames;
  function segCounts(rows) { const c = SEGS.map(() => 0); for (const i of rows) c[Lst.segment[i]]++; return c; }
  const ifSegments = (mode, k) => segCounts(evalOf(rowOf('if'), mode).order.slice(0, k));
  const TABLE_SEGMENTS = segCounts(Lst.segment.map((_, i) => i));
  /** the overlap rule: the first pair of neighbouring k whose top-100 lists share at least `thr` listings; the rule keeps the smaller k of the pair (null when no pair passes) */
  function pickK(thr) { const i = OVERLAP.findIndex((o) => o.shared >= thr); return i < 0 ? null : { k: OVERLAP[i].a, pair: OVERLAP[i], row: LOFK.find((q) => q.k === OVERLAP[i].a) }; }
  const kindsText = (c) => 'bait ' + c.bait_price + ', rollback ' + c.odometer_rollback + ', price typo ' + c.price_typo + ', km typo ' + c.km_typo + ', genuine ' + c.normal;
  /* DATA-END */

  /* ---------- state ---------- */
  const state = { k: 100, mode: 'ctx', sel: 'lof75', view: 'ctx', sweep: 'lof', thr: 90, ik: 5, nui: 2, gi: 2, seed: 0, msi: 1 };
  const css = h('style', { text: '.dsc .ctlgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:4px 24px;align-items:start}.dsc .tablewrap table{min-width:800px}.dsc table.t td small,.dsc table.t th small{display:block;color:var(--muted);font-size:11.5px;font-weight:500;line-height:1.25}.dsc table.t td.nm{width:178px;min-width:178px}.dsc table.t.compact th,.dsc table.t.compact td{padding:4px 5px}.dsc tr.grp th{background:var(--mid);text-align:left;font-size:12.5px;color:var(--ink2);padding:5px 8px}.dsc tr.cur td{outline:2px solid var(--c1);outline-offset:-2px}.dsc tr.cur td:not(:first-child){outline:none}.dsc tr.cur td:first-child{box-shadow:inset 4px 0 0 var(--c1)}.dsc td.dim{color:var(--muted);text-align:right}.dsc tfoot th,.dsc tfoot td{border-top:2px solid var(--axis);font-weight:700;vertical-align:top;font-size:12.5px}.dsc tfoot td small{font-weight:500}.dsc .rsel{display:flex;gap:8px;align-items:flex-start;text-align:left}.dsc .rsel input{margin-top:3px;flex:none;width:16px;height:16px;accent-color:var(--c1)}.dsc .rsel label{font-weight:600;cursor:pointer}.dsc .sw{display:inline-flex;align-items:center;gap:5px}.dsc .sw svg{width:13px;height:13px;flex:none}.dsc .swipe{display:none}@media(max-width:700px){.dsc .swipe{display:block;margin:4px 6px 6px}}.dsc .facts p{margin:6px 6px 0}.dsc .facts p+p{margin-top:8px}.dsc .ovbar{display:inline-block;height:9px;border-radius:3px;background:var(--c1);vertical-align:middle;margin-right:6px}.dsc td.pass{background:color-mix(in srgb,var(--good) 14%,transparent)}.dsc tr.pick td{font-weight:700}.dsc .sweeppane>*+*{margin-top:10px}.dsc .plot{margin-top:6px}' });
  document.head.append(css); stage.classList.add('dsc'); side.classList.add('dsc');
  const modeName = () => (state.mode === 'raw' ? 'the raw columns' : 'the context features');

  /* ---------- side column: predict first, the selected detector ---------- */
  const IFR = rowOf('if'), LOFR = rowOf('lof75'), OCR = rowOf('oc');
  const box = UI.predict(side, { title: 'Predict first', q: 'Three detectors look at the same 10,000 listings with a budget of 100 alerts. You change what they are given: instead of the context features (age, km per year, price as a share of the list price) they get the raw columns (age, log km, log price, log list price). <b>What happens to precision@100 of LOF k = 75, the Isolation Forest and the one-class SVM?</b>',
    options: ['All three fall by about the same amount, because the raw columns carry less information', 'The Isolation Forest collapses, LOF stays at 1.00 and the one-class SVM falls only a little', 'LOF collapses because it needs the ratio features, and the Isolation Forest stays near 0.48', 'Nothing changes: a good detector finds odd listings whatever columns you give it'], answer: 1, reveal: 'Press a button to see the answer.',
    onReveal() { box.querySelector('.reveal').innerHTML = revealText(); } });
  function revealText() {
    const g = (row, mode) => atK(evalOf(row, mode), 100);
    return '<b>The Isolation Forest collapses: precision@100 falls from ' + f2(g(IFR, 'ctx').p) + ' to ' + f2(g(IFR, 'raw').p) + ' (' + g(IFR, 'raw').counts[4] + ' of its 100 alerts are genuine listings). LOF k = 75 stays at ' + f2(g(LOFR, 'raw').p) + ' and the one-class SVM goes from ' + f2(g(OCR, 'ctx').p) + ' to ' + f2(g(OCR, 'raw').p) + '.</b> ' +
      'Why: on the raw columns the list price takes only five values and Luxury is rare (' + (100 * TABLE_SEGMENTS[4] / Lst.n).toFixed(1) + '% of the listings), so the forest cuts Luxury cars off after a few cuts: ' + ifSegments('raw', 100)[4] + ' of its 100 alerts are Luxury listings, not suspicious ones. LOF and the SVM use the distance in all columns together. Features decide what a detector can see. This is a result for these features on this synthetic table, not a verdict on Isolation Forest.';
  }
  const sp = UI.panel(side, 'The selected detector');
  const selSel = UI.select(sp, { label: 'Detector', value: state.sel, options: ROWS.map((r) => ({ value: r.key, label: r.label })), help: 'Also set by the round buttons in the table. It drives the kinds-found bars and the scatter below.', onChange(v) { state.sel = v; renderAll(); } });
  const R = UI.read(sp, [{ id: 'd', label: 'Detector' }, { id: 'sees', label: 'Sees' }, { id: 'a', label: 'Alerts (the top k)' }, { id: 'found', label: 'Planted listings among them' }, { id: 'fa', label: 'False alarms (genuine)' }, { id: 'p', label: 'Precision@k' }, { id: 'r', label: 'Recall@k' }, { id: 'ceil', label: 'Best possible at this k' }]);
  const bars = ANO.kindBars(side, { title: 'Kinds found by the selected detector' });

  /* ---------- stage: the controls ---------- */
  const cc = UI.panel(stage, 'Choose the alert budget and the features');
  const grid = h('div', { class: 'ctlgrid' }), colA = h('div'), colB = h('div'); grid.append(colA, colB); cc.append(grid);
  const kS = UI.slider(colA, { label: 'Alert budget k', min: 10, max: 500, step: 10, value: state.k, fmt: (v) => Math.round(v) + ' listings a day', help: 'How many listings the analysts can read in a day. The class budget is 100, which is 1% of the 10,000 listings. Only 150 listings are planted, so even a perfect detector finds at most k of them: recall tops out at k ÷ 150.', onInput(v) { state.k = Math.round(v); renderAll(); } });
  UI.buttons(colA, [25, 50, 100, 150, 300].map((v) => ({ id: 'k' + v, label: v === 100 ? '100 (class)' : String(v), title: 'Set the budget to ' + v + ' alerts', onClick() { kS.set(v); state.k = v; renderAll(); } })));
  const modeSeg = UI.seg(colB, { label: 'Features of LOF, Isolation Forest and one-class SVM', value: state.mode, options: [{ value: 'ctx', label: 'Context features' }, { value: 'raw', label: 'Raw columns' }], help: '<b>Context features</b> (the class run): age, km per year, price as a share of the list price. <b>Raw columns</b>: age, log km, log price, log list price. The switch changes the LOF 75, Isolation Forest and one-class SVM rows and the rank average of the three. LOF 20 has no class run on the raw columns. The other rows keep their own inputs.', onChange(v) { state.mode = v; renderAll(); } });

  /* ---------- stage: the scorecard ---------- */
  const tc = UI.panel(stage, 'The scorecard'); const tcTitle = tc.querySelector('h3');
  const sub = h('p', { class: 'note', style: { margin: '0 6px 6px' } }); tc.append(sub);
  const thead = h('thead'), tbody = h('tbody'), tfoot = h('tfoot');
  tc.append(h('p', { class: 'note swipe', text: 'Swipe the table sideways to see every column.' }));
  tc.append(h('div', { class: 'tablewrap' }, h('table', { class: 't compact', id: 'scorecard' }, h('caption', { class: 'sr-only', text: 'Twelve detectors at the chosen alert budget: precision, recall, average precision, ROC AUC and how many listings of each kind are in the top k' }), thead, tbody, tfoot)));
  const factsBox = h('div', { class: 'facts' }); tc.append(factsBox);
  UI.note(tc, ANO.NOTE + ' <b>The ranking belongs to this table, these features and these planted kinds: on other data the order can change.</b> Every score is read from the class run (scikit-learn 1.9.1, seed 0), so the k = 100 rows equal the slides; nothing is fitted on this page. The rank average and the IQR on logs are computed here from the same listings and equal the class numbers. Red cell: 10% or fewer of that kind found. Amber: 25% or fewer. The kinds columns count the top k, so at a small budget most cells are red: raise k.');
  const th = (a, b, extra) => h('th', Object.assign({ scope: 'col' }, extra || {}), a, b ? h('small', { text: b }) : null);
  const kindTh = (kd) => { const st = ANO.kindStyle(kd), sw = UI.legendSwatch(st.shape, st.color); return h('th', { scope: 'col' }, h('span', { class: 'sw' }, sw, (kd === 4 ? 'Genuine' : ANO.KINDS[kd].label)), h('small', { text: kd < 4 ? 'of ' + TOTALS[kd] : 'false alarms' })); };
  const heat = (frac, cssVar) => 'color-mix(in srgb, ' + cssVar + ' ' + Math.round(8 + 34 * Math.min(1, frac)) + '%, transparent)';
  function renderTable() {
    const k = state.k, tab = tableAt(k, state.mode), lead = leaders(tab), ctxTab = state.mode === 'raw' ? tableAt(k, 'ctx') : null, win = (c, i) => (lead[c].idx.includes(i) ? 'good' : '');
    tcTitle.textContent = 'The scorecard at a budget of ' + ANO.n(k) + ' alerts, ' + (state.mode === 'raw' ? 'raw columns' : 'context features');
    sub.innerHTML = 'Twelve detectors, the top ' + ANO.n(k) + ' of 10,000 listings each. A perfect list would have precision <b>' + f2(Math.min(1, NPLANT / k)) + '</b> and recall <b>' + f3(Math.min(1, k / NPLANT)) + '</b>. A random list has precision 0.015. Click a round button to look at one detector.';
    thead.textContent = ''; tbody.textContent = ''; tfoot.textContent = '';
    thead.append(h('tr', null, th('Detector', 'what it sees'), th('Precision@k', 'higher is better'), th('Recall@k', 'at most k ÷ 150'), th('AP', 'average precision'), th('ROC AUC', 'flatters'), kindTh(0), kindTh(1), kindTh(2), kindTh(3), kindTh(4)));
    let lastGrp = null; const GL = { raw: 'Statistical baselines on the raw columns (largest score over price, km and age)', logs: 'The same baselines on logs', res: 'A model of the price given the context', det: 'Model-based detectors on ' + modeName() + (state.mode === 'raw' ? ' (age, log km, log price, log list price)' : ' (age, km per year, price share)') };
    tab.forEach((t, i) => {
      const row = t.row, m = t.m; if (row.grp !== lastGrp) { lastGrp = row.grp; tbody.append(h('tr', { class: 'grp' }, h('th', { colspan: 10, scope: 'colgroup', text: GL[row.grp] }))); }
      const radio = h('input', { type: 'radio', name: 'detector', id: 'det-' + row.key, checked: state.sel === row.key, onchange() { state.sel = row.key; selSel.set(row.key); renderAll(); } });
      const first = h('td', { class: 'nm' }, h('div', { class: 'rsel' }, radio, h('label', { for: 'det-' + row.key, title: row.label }, row.name, h('small', { text: m ? seesOf(row, state.mode) : 'no class run on the raw columns' }))));
      const tr = h('tr', { class: state.sel === row.key ? 'cur' : '' }, first);
      if (!m) { for (let c = 0; c < 9; c++) tr.append(h('td', { class: 'dim', text: '–' })); tbody.append(tr); return; }
      const was = ctxTab && row.mdl && ctxTab[i].m ? ctxTab[i].m : null;
      tr.append(h('td', { class: win('p', i) }, f2(m.p), was ? h('small', { text: 'context: ' + f2(was.p) }) : null), h('td', { class: win('r', i), text: f3(m.r) }),
        h('td', { class: win('ap', i) }, f3(t.ev.ap), was ? h('small', { text: 'context: ' + f3(ctxTab[i].ev.ap) }) : null), h('td', { class: win('auc', i) }, f3(t.ev.auc), was ? h('small', { text: 'context: ' + f3(ctxTab[i].ev.auc) }) : null));
      for (let kd = 0; kd < 4; kd++) {
        const lv = level(m, kd), c = m.counts[kd], td = h('td', { class: lv, title: c + ' of ' + TOTALS[kd] + ' ' + KLAB[kd] + ' listings (' + ANO.pct(c / TOTALS[kd], 0) + ') are in the top ' + k + ' of ' + row.label, text: String(c) }, was ? h('small', { text: 'was ' + ctxTab[i].m.counts[kd] }) : null);
        td.style.background = heat(c / TOTALS[kd], ANO.kindCssVar(kd)); if (lead['c' + kd].idx.includes(i)) td.style.textDecoration = 'underline'; tr.append(td);
      }
      const g = m.counts[4], tdg = h('td', { class: lead.c4.idx.includes(i) ? 'good' : '', title: g + ' of the top ' + k + ' are genuine listings (false alarms)', text: String(g) }, was ? h('small', { text: 'was ' + ctxTab[i].m.counts[4] }) : null); tdg.style.background = heat(g / k, 'var(--muted)'); tr.append(tdg);
      tbody.append(tr);
    });
    const ld = (id, fmt) => h('td', null, names(tab, lead[id].idx, 3), h('small', { text: fmt(lead[id].best) }));
    tfoot.append(h('tr', null, h('th', { scope: 'row', text: 'Best in column' }), ld('p', f2), ld('r', f3), ld('ap', f3), ld('auc', f3), ld('c0', (v) => v + ' of 45'), ld('c1', (v) => v + ' of 40'), ld('c2', (v) => v + ' of 35'), ld('c3', (v) => v + ' of 30'), ld('c4', (v) => v + ' false alarms')));
    const fx = facts(tab, k, state.mode); factsBox.textContent = '';
    [fx.a, fx.b, fx.c, fx.d, fx.e].forEach((html, i) => { if (html) factsBox.append(h('p', { class: 'note' + (i === 0 ? ' callout' : ''), html })); });
  }

  /* ---------- the selected detector: readouts and the scatter ---------- */
  const SC = UI.plotCard(stage, 'Where the selected detector\'s alerts sit', { hover: true, aspectFn: (w) => (w < 520 ? 1.1 : 1.7), margin: { l: 64, r: 12, t: 12, b: 46 }, label: 'Scatter of the listings with the selected detector\'s alerts ringed' },
    ANO.NOTE + ' Grey dots: a sample of 1,500 genuine listings, plus every genuine listing the detector flags. Coloured markers: all 150 planted listings, one colour and shape per kind. <b>A ring is an alert at this budget.</b> A coloured marker without a ring is a planted listing the detector missed. Hover a dot for its row.');
  const viewSel = UI.seg(h('div'), { label: 'View', value: state.view, options: [{ value: 'ctx', label: 'Km per year and price share (the context features)' }, { value: 'age-km', label: 'Age and km' }], onChange(v) { state.view = v; SC.plot.redraw(); } });
  SC.card.insertBefore(viewSel.el, SC.host); viewSel.el.style.margin = '4px 6px 0';
  const legBox = h('div'); SC.card.insertBefore(legBox, SC.cap); ANO.kindLegend(legBox, { kinds: [0, 1, 2, 3], genuine: true });
  let drawn = [];
  const current = () => { const row = rowOf(state.sel), ev = evalOf(row, state.mode); return { row, ev, m: ev ? atK(ev, state.k) : null }; };
  SC.plot.draw = (p) => {
    const cur = current(), smp = ANO.sample(), alerts = cur.m ? cur.m.top : [], gen = smp.genuine.slice(), seen = new Set(gen);
    alerts.forEach((i) => { if (KIND[i] === 4 && !seen.has(i)) { gen.push(i); seen.add(i); } });
    drawn = gen.concat(smp.planted); ANO.listingPlot(p, { view: state.view, genuine: gen, planted: smp.planted, ring: alerts });
    if (!cur.m) p.text(p.m.l + p.pw / 2, p.m.t + p.ph / 2, 'No class run for this detector on the raw columns', { px: true, align: 'center', size: 14, halo: true, color: p.col.ink });
    p.setLabel('Scatter of the listings in the ' + (state.view === 'ctx' ? 'km per year and price share' : 'age and km') + ' view with the alerts of ' + cur.row.label + ' at k = ' + state.k + ' ringed' + (cur.m ? ': ' + (cur.m.k - cur.m.counts[4]) + ' planted and ' + cur.m.counts[4] + ' genuine' : ''));
  };
  SC.plot.on('hover', (e) => {
    const i = ANO.nearestListing(SC.plot, state.view, drawn, e.px, e.py, 11); if (i < 0) return UI.tip.hide();
    const cur = current(), pos = cur.ev ? posOf(cur.ev)[i] + 1 : null, kd = KIND[i];
    UI.tip.show('<b>Listing ' + ANO.n(Lst.id[i]) + '</b> (' + ['bait price', 'odometer rollback', 'price typo', 'km typo', 'genuine'][kd] + ')<br>age ' + Lst.age[i] + ' years, ' + ANO.kmk(Lst.km_k[i]) + '<br>price ' + ANO.lakh(Lst.price[i]) + ', new ' + ANO.lakh(Lst.new_price[i], 1) + (pos ? '<br>rank ' + ANO.n(pos) + ' of 10,000 for ' + cur.row.short + (pos <= state.k ? ' (an alert)' : ' (not an alert)') : ''), e.cx, e.cy);
  });
  SC.plot.on('leave', () => UI.tip.hide());
  function renderSel() {
    const cur = current(), m = cur.m;
    R.set('d', cur.row.short); R.set('sees', m ? seesOf(cur.row, state.mode) : '–');
    if (!m) { ['a', 'found', 'fa', 'p', 'r', 'ceil'].forEach((id) => R.set(id, '–')); bars.set([0, 0, 0, 0, 0], { listSize: 1, note: 'There is no class run of this detector on the raw columns.' }); return; }
    R.set('a', ANO.n(state.k)); R.set('found', m.found + ' of ' + NPLANT, m.found >= 0.9 * Math.min(state.k, NPLANT) ? 'good' : ''); R.set('fa', String(m.counts[4]), m.counts[4] === 0 ? 'good' : m.counts[4] >= state.k / 2 ? 'bad' : 'warn');
    R.set('p', f2(m.p)); R.set('r', f3(m.r)); R.set('ceil', 'precision ' + f2(Math.min(1, NPLANT / state.k)) + ', recall ' + f3(Math.min(1, state.k / NPLANT)));
    bars.set(m.counts, { listSize: state.k, note: 'Top ' + ANO.n(state.k) + ' of ' + cur.row.label + ' (' + (state.mode === 'raw' && cur.row.mdl ? 'raw columns' : cur.row.mdl ? 'context features' : 'its own inputs') + '): ' + m.found + ' planted, ' + m.counts[4] + ' genuine.' });
  }
  function renderAll() { renderTable(); renderSel(); SC.plot.redraw(); }

  /* ---------- the sweeps ---------- */
  const swp = UI.panel(stage, 'Settings sweeps: the same detector with other settings');
  UI.note(swp, 'Class numbers of the sweeps (context features, precision@100 and average precision), read from the saved results. A setting changes the answer a lot: look at what a detector does across its settings before you trust one number.');
  UI.seg(swp, { label: 'Sweep', value: state.sweep, options: [{ value: 'lof', label: 'LOF: k' }, { value: 'oc', label: 'One-class SVM: nu and gamma' }, { value: 'if', label: 'Isolation Forest: seeds and raw columns' }, { value: 'ms', label: 'Isolation Forest: max_samples' }], onChange(v) { state.sweep = v; showSweep(); } });
  const panes = { lof: h('div', { class: 'sweeppane' }), oc: h('div', { class: 'sweeppane' }), if: h('div', { class: 'sweeppane' }), ms: h('div', { class: 'sweeppane' }) }; Object.values(panes).forEach((p) => swp.append(p));
  const aria = (s, text) => s.input.setAttribute('aria-valuetext', text);
  /** a line plot of one or two series over a list of x values (log scale), the selected x marked */
  function curvePlot(parent, cfg) {
    const host = h('div'); parent.append(host); const plot = new UI.Plot(host, { aspectFn: (w) => (w < 480 ? 1.25 : 2.2), margin: { l: 52, r: 16, t: 14, b: 46 }, label: cfg.label });
    plot.draw = (p) => {
      const xs = cfg.xs.map(Math.log), x0 = xs[0], x1 = xs[xs.length - 1], pad = (x1 - x0) * 0.07; p.xlim = [x0 - pad, x1 + pad]; p.ylim = [0, 1.06]; p._layout();
      p.axes({ xticks: xs, yticks: [0, 0.25, 0.5, 0.75, 1], xfmt: (v) => { const i = xs.findIndex((q) => Math.abs(q - v) < 1e-9); return i < 0 ? '' : cfg.xlab[i]; }, yfmt: (v) => ANO.f(v, 2), xlabel: cfg.xlabel, ylabel: cfg.ylabel });
      const sel = cfg.sel(); p.seg(xs[sel], 0, xs[sel], 1.06, { color: p.col.ink2, w: 1.2, dash: [4, 4] });
      cfg.series.forEach((s, si) => {
        const st = si === 0 ? { color: p.col.c[0], shape: 'circle' } : { color: p.col.c[1], shape: 'diamond' }; p.line(s.ys.map((v, i) => [xs[i], v]), { color: st.color, w: 2.4, dash: si === 0 ? null : [7, 4] });
        s.ys.forEach((v, i) => p.dot(xs[i], v, { fill: st.color, shape: st.shape, r: i === sel ? 7.5 : 4.5, lw: 1.5 }));
      });
      if (cfg.extra) cfg.extra(p, xs);
      p.setLabel(cfg.label + '. Selected: ' + cfg.xlab[sel] + '; ' + cfg.series.map((s) => s.name + ' ' + ANO.f(s.ys[sel], 2)).join(', '));
    };
    return plot;
  }
  const seriesLegend = (parent, names) => UI.legend(parent, [{ label: names[0], color: UI.colors().c[0], shape: 'circle' }].concat(names[1] ? [{ label: names[1], color: UI.colors().c[1], shape: 'diamond' }] : []));

  /* --- LOF k --- */
  const LP = panes.lof;
  const lofS = UI.slider(LP, { label: 'LOF k (n_neighbors)', min: 0, max: LOFK.length - 1, step: 1, value: state.ik, fmt: (v) => String(LOFK[Math.round(v)].k), help: 'The eight values of the class sweep. LOF of every listing against its k nearest neighbours, on the context features. The class default is k = 20.', onInput(v) { state.ik = Math.round(v); renderLof(); } });
  const lofPlot = curvePlot(LP, { label: 'Precision at 100 and average precision of LOF against k', xs: LOFK.map((q) => q.k), xlab: LOFK.map((q) => String(q.k)), xlabel: 'k (log scale)', ylabel: 'score', sel: () => state.ik, series: [{ name: 'precision@100', ys: LOFK.map((q) => q.p) }, { name: 'average precision', ys: LOFK.map((q) => q.ap) }] });
  const lofLeg = h('div'); LP.append(lofLeg); seriesLegend(lofLeg, ['precision@100', 'average precision']);
  const LR = UI.read(LP, [{ id: 'k', label: 'k' }, { id: 'p', label: 'Precision@100' }, { id: 'ap', label: 'Average precision' }, { id: 'sh', label: 'Shared with the next k (top 100)' }, { id: 'kinds', label: 'Kinds found (class run)' }]);
  LP.append(h('h4', { text: 'The label-free rule for k', style: { margin: '14px 6px 0', fontSize: '15px' } }));
  UI.note(LP, 'Compare the top-100 lists of neighbouring k. When two neighbouring k share almost the same 100 listings, the list has stopped changing, and the smaller k is enough. No labels are used.');
  const ovBody = h('tbody'), ovTable = h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'Listings shared between the top-100 lists of neighbouring k' }), h('thead', null, h('tr', null, th('Neighbouring k'), th('Shared of 100'), th('Precision@100 of the smaller k', 'uses labels, only to check'))), ovBody);
  LP.append(h('div', { class: 'tablewrap' }, ovTable));
  const thrS = UI.slider(LP, { label: 'Stop when two neighbouring k share at least', min: 50, max: 100, step: 1, value: state.thr, fmt: (v) => Math.round(v) + ' of 100', help: 'The class rule uses 90. The choice of 90 is a judgement call: move the slider to see what other thresholds would pick.', onInput(v) { state.thr = Math.round(v); renderLof(); } });
  const ovNote = UI.note(LP, '', 'callout');
  function renderLof() {
    const q = LOFK[state.ik], ov = OVERLAP[state.ik], pick = pickK(state.thr);
    aria(lofS, 'k = ' + q.k); LR.set('k', String(q.k)); LR.set('p', f2(q.p), q.p >= 0.95 ? 'good' : q.p < 0.5 ? 'bad' : 'warn'); LR.set('ap', f3(q.ap)); LR.set('sh', ov ? ov.shared + ' (k = ' + q.k + ' and ' + ov.b + ')' : 'no larger k in the sweep');
    LR.set('kinds', KINDS_BY_LOFK[q.k] ? kindsText(KINDS_BY_LOFK[q.k]) : 'only saved for k = 20 and 75');
    ovBody.textContent = '';
    OVERLAP.forEach((o, i) => { const pass = o.shared >= state.thr, isPick = pick && pick.pair === o, p = LOFK.find((x) => x.k === o.a).p; ovBody.append(h('tr', { class: isPick ? 'pick' : '' }, h('td', { text: o.a + ' and ' + o.b }), h('td', { class: pass ? 'pass' : '' }, h('span', { class: 'ovbar', style: { width: (o.shared * 0.7) + 'px' } }), String(o.shared)), h('td', { text: f2(p) }))); });
    ovNote.innerHTML = pick ? 'With a threshold of ' + state.thr + ' the rule stops at <b>k = ' + pick.k + '</b>: the lists for k = ' + pick.pair.a + ' and k = ' + pick.pair.b + ' share ' + pick.pair.shared + ' listings. Checking with the labels afterwards: precision@100 at k = ' + pick.k + ' is ' + f2(pick.row.p) + '. ' + (state.thr === 90 ? 'This is the class rule: it picks k = 75 (91 shared between 75 and 100), and the labels then confirm 1.00. We did not tune k on labels.' : 'The class rule uses 90 and picks k = 75.')
      : 'With a threshold of ' + state.thr + ' no pair of neighbouring k in this sweep shares that many listings (the largest is ' + Math.max.apply(null, OVERLAP.map((o) => o.shared)) + '). The rule would say: keep raising k beyond 200.';
    lofPlot.redraw();
  }
  UI.note(LP, 'What the sweep shows: small k gives noisy local densities (at k = 20, 38 of the top 100 are genuine listings). It does <b>not</b> show that k must be larger than a group of anomalies: with k = 20 LOF still finds 37 of the 45 baits. The overlap rule is a way to stop, not a guarantee, and the lists do not always settle in order (50 and 75 share only 73).');

  /* --- one-class SVM --- */
  const OP = panes.oc;
  const nuS = UI.slider(OP, { label: 'nu (the share of listings the SVM may call outliers)', min: 0, max: NU.length - 1, step: 1, value: state.nui, fmt: (v) => String(NU[Math.round(v)].nu), help: 'The five class values at gamma = scale (0.333). nu is, about, the share of the training listings the boundary leaves outside. The class run uses 0.02.', onInput(v) { state.nui = Math.round(v); renderOc(); } });
  const nuPlot = curvePlot(OP, { label: 'Precision at 100 and average precision of the one-class SVM against nu', xs: NU.map((q) => q.nu), xlab: NU.map((q) => String(q.nu)), xlabel: 'nu (log scale)', ylabel: 'score', sel: () => state.nui, series: [{ name: 'precision@100', ys: NU.map((q) => q.p) }, { name: 'average precision', ys: NU.map((q) => q.ap) }] });
  const nuLeg = h('div'); OP.append(nuLeg); seriesLegend(nuLeg, ['precision@100', 'average precision']);
  const OR = UI.read(OP, [{ id: 'nu', label: 'nu' }, { id: 'p', label: 'Precision@100' }, { id: 'ap', label: 'Average precision' }, { id: 'fl', label: 'Listings outside the boundary (f < 0)' }, { id: 'sv', label: 'Support vectors' }]);
  const gS = UI.slider(OP, { label: 'gamma (how local the boundary is), nu = 0.02', min: 0, max: GAMMA.length - 1, step: 1, value: state.gi, fmt: (v) => GAMMA[Math.round(v)].label, help: 'The five class values at nu = 0.02. "scale" is 1 ÷ (number of features × variance of the data) = 0.333 here, scikit-learn\'s default. A larger gamma wraps the boundary closer to each point.', onInput(v) { state.gi = Math.round(v); renderOc(); } });
  const gPlot = curvePlot(OP, { label: 'Precision at 100 of the one-class SVM against gamma', xs: GAMMA.map((q) => q.x), xlab: GAMMA.map((q) => (q.key === '0.3' ? '' : q.label.replace(' (0.333)', ''))), xlabel: 'gamma (log scale; the point left of "scale" is 0.3)', ylabel: 'precision@100', sel: () => state.gi, series: [{ name: 'precision@100', ys: GAMMA.map((q) => q.p) }] });
  const GR = UI.read(OP, [{ id: 'g', label: 'gamma' }, { id: 'p', label: 'Precision@100 (nu = 0.02)' }]);
  UI.note(OP, 'nu works as promised: with nu = 0.02 the boundary leaves 2.01% of the 10,000 listings outside (about nu: the property says at most nu, and the tiny excess is numerical) and 2.13% are support vectors (at least nu). We chose nu = 0.02 without labels: it is the share of suspicious listings we expect (1.5%), rounded up. A larger nu does better here (0.96 at nu = 0.05), but that depends on this table: no nu is right for every dataset. gamma matters less here: 0.87 at 0.1 and 0.3, 0.72 at 3.');
  function renderOc() {
    const q = NU[state.nui], g = GAMMA[state.gi], pr = NU_PROP[q.key];
    aria(nuS, 'nu = ' + q.nu); OR.set('nu', String(q.nu)); OR.set('p', f2(q.p), q.p >= 0.95 ? 'good' : q.p < 0.5 ? 'bad' : 'warn'); OR.set('ap', f3(q.ap)); OR.set('fl', pr ? ANO.pct(pr.outlier_fraction_decision_lt_0, 2) + ' (nu = ' + q.nu + ')' : 'only saved for nu = 0.02 and 0.05'); OR.set('sv', pr ? ANO.pct(pr.support_vector_fraction, 2) : 'only saved for nu = 0.02 and 0.05');
    aria(gS, 'gamma = ' + g.label); GR.set('g', g.label); GR.set('p', f2(g.p), g.p >= 0.95 ? 'good' : g.p < 0.5 ? 'bad' : 'warn'); nuPlot.redraw(); gPlot.redraw();
  }

  /* --- Isolation Forest seeds --- */
  const IP = panes.if;
  const seedS = UI.slider(IP, { label: 'Seed of the forest (random_state)', min: 0, max: SEEDS.length - 1, step: 1, value: state.seed, fmt: (v) => String(Math.round(v)), help: 'Ten class forests with 200 trees on the context features, seeds 0 to 9. Seed 0 is the forest of the scorecard above.', onInput(v) { state.seed = Math.round(v); renderIf(); } });
  const seedPlot = new UI.Plot(IP.appendChild(h('div')), { aspectFn: (w) => (w < 480 ? 1.25 : 2.2), margin: { l: 52, r: 16, t: 14, b: 46 }, label: 'Precision at 100 of the Isolation Forest for ten seeds' });
  seedPlot.draw = (p) => {
    p.xlim = [-0.7, SEEDS.length - 0.3]; p.ylim = [0, 1.06]; p._layout(); const xt = SEEDS.map((_, i) => i);
    p.axes({ xticks: xt, yticks: [0, 0.25, 0.5, 0.75, 1], xfmt: (v) => String(Math.round(v)), yfmt: (v) => ANO.f(v, 2), xlabel: 'seed', ylabel: 'precision@100' });
    p.rect(-0.7, SEED_SUM.min, SEEDS.length - 0.3, SEED_SUM.max, { fill: p.col.c[0], alpha: 0.13 }); p.seg(-0.7, SEED_SUM.mean, SEEDS.length - 0.3, SEED_SUM.mean, { color: p.col.c[0], w: 2, dash: [7, 4] });
    p.text(SEEDS.length - 0.35, SEED_SUM.mean + 0.075, 'mean ' + f2(SEED_SUM.mean) + ', range ' + f2(SEED_SUM.min) + ' to ' + f2(SEED_SUM.max), { align: 'right', size: 12.5, halo: true, color: p.col.ink });
    p.seg(-0.7, IF_RAW_MEAN5, SEEDS.length - 0.3, IF_RAW_MEAN5, { color: p.col.c[1], w: 2, dash: [3, 4] }); p.text(SEEDS.length - 0.35, IF_RAW_MEAN5 + 0.075, 'raw columns: mean of 5 seeds ' + f3(IF_RAW_MEAN5), { align: 'right', size: 12.5, halo: true, color: p.col.ink });
    p.seg(state.seed, 0, state.seed, 1.06, { color: p.col.ink2, w: 1.2, dash: [4, 4] });
    SEEDS.forEach((v, i) => p.dot(i, v, { fill: p.col.c[0], shape: 'circle', r: i === state.seed ? 7.5 : 4.8 }));
    p.setLabel('Precision at 100 of the Isolation Forest for seeds 0 to 9, from ' + f2(SEED_SUM.min) + ' to ' + f2(SEED_SUM.max) + ', mean ' + f2(SEED_SUM.mean) + '. Selected seed ' + state.seed + ': ' + f2(SEEDS[state.seed]));
  };
  const IR = UI.read(IP, [{ id: 's', label: 'Seed' }, { id: 'p', label: 'Precision@100 of this seed' }, { id: 'rng', label: 'Over seeds 0 to 9' }, { id: 'raw', label: 'Same forest on the raw columns' }]);
  IP.append(h('h4', { text: 'More trees do not fix it', style: { margin: '14px 6px 0', fontSize: '15px' } }));
  const trT = ANO.table(IP, { caption: 'Precision at 100 of the Isolation Forest by number of trees, mean of 5 seeds' }); trT.set(['Trees'].concat(TREES.map((t) => String(t.trees))), [['Precision@100, mean of 5 seeds'].concat(TREES.map((t) => f3(t.p)))]);
  UI.note(IP, 'The scorecard shows seed 0 (0.48), near the top of the range: another seed would give another number, from 0.38 to 0.50. Mean 0.44. More trees do not remove this spread (the mean over 5 seeds is 0.446, 0.472, 0.446, 0.458 and 0.418 for 10, 50, 100, 200 and 500 trees). What does change the answer is max_samples: see the next sweep.');
  IP.append(h('h4', { text: 'Why the forest falls on the raw columns', style: { margin: '14px 6px 0', fontSize: '15px' } }));
  const segT = ANO.table(IP, { caption: 'Segments of the top 100 of the Isolation Forest, context features and raw columns' }), pc = (v) => (Math.round(v * 1000) / 10).toFixed(1) + '%';
  segT.set(['Top 100 of the forest'].concat(SEGS), [['Share of the whole table'].concat(TABLE_SEGMENTS.map((c) => pc(c / Lst.n))), ['Context features (seed 0)'].concat(ifSegments('ctx', 100).map(String)), [{ text: 'Raw columns (seed 0)', strong: true }].concat(ifSegments('raw', 100).map((c, i) => ({ text: String(c), cls: i === 4 ? 'bad' : '' })))]);
  UI.note(IP, 'On the raw columns (age, log km, log price, log list price) the forest has precision@100 0.07, and <b>' + ifSegments('raw', 100)[4] + ' of its 100 alerts are Luxury listings</b>, a segment that is ' + pc(TABLE_SEGMENTS[4] / Lst.n) + ' of the table. The list-price column takes only five values and Luxury is rare, so the forest cuts Luxury cars off after a few cuts and scores them as odd. Without the list-price column the same forest reaches ' + f2(RAW_NO_LIST_PRICE) + ' (mean of 5 seeds). On the context features the same forest has no such shortcut. So the raw-column failure is mostly a rare segment, not proof that a forest cannot see combinations. It is a result for these features and this table: features decide what a detector can see.');
  function renderIf() { aria(seedS, 'seed ' + state.seed); IR.set('s', String(state.seed)); IR.set('p', f2(SEEDS[state.seed]), SEEDS[state.seed] >= 0.7 ? 'good' : 'warn'); IR.set('rng', f2(SEED_SUM.min) + ' to ' + f2(SEED_SUM.max) + ', mean ' + f2(SEED_SUM.mean)); IR.set('raw', '0.07 (seed 0), mean of 5 seeds ' + f3(IF_RAW_MEAN5)); seedPlot.redraw(); }
  /* --- Isolation Forest max_samples --- */
  const MP = panes.ms;
  const msS = UI.slider(MP, { label: 'max_samples (points drawn for each tree)', min: 0, max: MAXS.length - 1, step: 1, value: state.msi, fmt: (v) => ANO.n(MAXS[Math.round(v)].m) + (MAXS[Math.round(v)].m === 256 ? ' (default)' : MAXS[Math.round(v)].m === 10000 ? ' (all rows)' : ''), help: 'Each tree is built on a random subsample of this many listings. scikit-learn uses 256 by default. Class numbers: 200 trees on the context features, precision@100 as a mean of 5 seeds.', onInput(v) { state.msi = Math.round(v); renderMs(); } });
  const msPlot = curvePlot(MP, { label: 'Precision at 100 of the Isolation Forest against max_samples', xs: MAXS.map((q) => q.m), xlab: MAXS.map((q) => ANO.n(q.m)), xlabel: 'max_samples (log scale)', ylabel: 'precision@100', sel: () => state.msi, series: [{ name: 'precision@100, mean of 5 seeds', ys: MAXS.map((q) => q.p) }],
    extra(p, xs) { const y0 = SEEDS[0], x = xs[1]; p.dot(x, y0, { fill: p.col.surface, stroke: p.col.ink, shape: 'diamond', r: 6.5, lw: 2 }); p.text(x + 0.1, y0 + 0.02, 'class run, seed 0: ' + f2(y0), { size: 12.5, halo: true, color: p.col.ink, dy: 12 }); } });
  const msLeg = h('div'); MP.append(msLeg); UI.legend(msLeg, [{ label: 'precision@100, mean of 5 seeds', color: UI.colors().c[0], shape: 'circle' }]);
  const MR = UI.read(MP, [{ id: 'm', label: 'max_samples' }, { id: 'sh', label: 'Share of the table in each tree' }, { id: 'p', label: 'Precision@100 (mean of 5 seeds)' }, { id: 'note', label: 'Which forest is this' }]);
  UI.note(MP, 'The class value 0.48 in the scorecard belongs to the default of 256 points per tree (its 5-seed mean is 0.458). A bigger subsample makes the forest competitive here: 0.778 with 1,024 points per tree and 0.890 with all 10,000 rows, while 64 points give 0.052. The price is speed and memory: a forest whose trees each see all 10,000 rows loses part of the speed advantage that makes Isolation Forest attractive on millions of rows. This is still a result for this table and these features, not a verdict on Isolation Forest.');
  function renderMs() {
    const q = MAXS[state.msi]; aria(msS, ANO.n(q.m) + ' points per tree'); MR.set('m', ANO.n(q.m)); MR.set('sh', pc(q.share)); MR.set('p', f3(q.p), q.p >= 0.7 ? 'good' : q.p < 0.2 ? 'bad' : 'warn');
    MR.set('note', q.m === 256 ? 'the scorecard (default), seed 0 gives ' + f2(SEEDS[0]) : q.m === 10000 ? 'every tree sees every listing' : 'a class forest, 5 seeds'); msPlot.redraw();
  }
  function showSweep() { Object.keys(panes).forEach((key) => { panes[key].style.display = key === state.sweep ? '' : 'none'; }); const pl = { lof: [lofPlot], oc: [nuPlot, gPlot], if: [seedPlot], ms: [msPlot] }[state.sweep]; pl.forEach((p) => p.resize()); }

  window.addEventListener('themechange', () => { renderTable(); });
  renderAll(); renderLof(); renderOc(); renderIf(); renderMs(); showSweep();
})();
