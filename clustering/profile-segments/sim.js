/* Profile and name the segments: the five-component Gaussian mixture of the class (or a fresh fit with K = 3 to 7) on the 5,852 real customers.
 * Profile table (medians, size, share of revenue), names and actions you can edit, soft-coloured scatter, customers against revenue,
 * a customer picker with responsibilities, a usefulness check and a stability button. */
(function () {
  'use strict';
  const { stage, side } = UI.shell('clustering/profile-segments');
  const h = UI.h, NI = 5, AMB = 200, MINSEG = 30;
  const R0 = ML.retail(), IDS = R0.ids, N = R0.n, S = ML.retailLogStd(), Z = S.Z, RAW = S.raw;
  const idIndex = new Map(IDS.map((id, i) => [id, i]));
  const OVERALL = [0, 1, 2].map((j) => ML.median(RAW.map((r) => r[j])));
  let K = 5, fitCount = {}, stabCount = {}, M = null, M0 = null, job = null, busy = false, cust = 0, stab = null, view = 'os', soft = true, themeVer = 0, colCache = null;
  const custom = {}; // model id -> {names: [], actions: []}: what the learner typed, kept in this page only

  /* ---------- the model: components renumbered by median spend, responsibilities, profile ---------- */
  function build(gm, id, label) {
    const Kk = gm.weights.length, resp = ML.gmmPredictProba(gm, Z), hard = resp.map((r) => { let b = 0; for (let k = 1; k < Kk; k++) if (r[k] > r[b]) b = k; return b; });
    const prof = ML.clusterProfile(RAW, hard, Kk), val = (p) => (isFinite(p.median[2]) ? p.median[2] : -Infinity);
    const order = prof.map((p, i) => i).sort((a, b) => val(prof[b]) - val(prof[a])), rank = []; order.forEach((c, r) => { rank[c] = r; });
    const rr = resp.map((r) => order.map((c) => r[c])), lab = hard.map((c) => rank[c]), profR = order.map((c) => prof[c]);
    const names0 = ML.nameSegments(profR.map((p) => p.median)), actions0 = names0.map((n) => (Kk === 5 ? ML.SEGMENT_ACTIONS[n] || '' : ''));
    const mx = rr.map((r) => Math.max.apply(null, r)), byAmb = mx.map((v, i) => i).sort((a, b) => mx[a] - mx[b] || a - b), ambRank = new Int32Array(N); byAmb.forEach((i, k) => { ambRank[i] = k + 1; });
    const share = (f) => mx.filter(f).length / N;
    return { id, label, K: Kk, gm, rr, lab, prof: profR, names0, actions0, mx, amb: byAmb.slice(0, AMB), ambRank, ll: ML.gmmLogLik(gm, Z) / N, bic: ML.gmmBic(gm, Z), below8: share((v) => v < 0.8), below6: share((v) => v < 0.6), above95: share((v) => v > 0.95), weights: gm.weights };
  }
  M0 = build(ML.gmmModel(ML.retailPinned('gmm5')), 'class', 'class model (scikit-learn)');
  const C = () => custom[M.id] || (custom[M.id] = { names: [], actions: [] });
  const nm = (r) => { const t = C().names[r]; return t != null && t.trim() ? t.trim() : M.names0[r]; };
  const act = (r) => { const t = C().actions[r]; return t != null ? t : M.actions0[r]; };
  const names = () => M.prof.map((_, r) => nm(r));

  /* ---------- side column ---------- */
  const box = UI.predict(side, { title: 'Predict first', q: 'A shop has 5,852 customers. The model finds a small segment of big spenders: <b>118 customers, 2.0% of everyone</b>. What share of the shop\'s total revenue do you think these 118 customers bring in?',
    options: ['About 2%', 'About 10%', 'About 37%', 'About 80%'], answer: 2, reveal: 'Press a button to see the answer.',
    onReveal() { useClass(); box.querySelector('.reveal').innerHTML = '<b>About 37%.</b> The ' + M0.prof[0].n + ' ' + M0.names0[0] + ' are ' + CLU.pct(M0.prof[0].share, 1) + ' of the customers and bring in <b>' + CLU.pct(M0.prof[0].valueShare, 1) + '</b> of the revenue. Their median spend is ' + CLU.money(M0.prof[0].median[2]) + ' against ' + CLU.money(OVERALL[2]) + ' for a typical customer. The page now shows the class model so you can see it in the table and in the bars.'; } });
  const c1 = UI.panel(side, 'Which model');
  const status = h('p', { class: 'note callout' }); c1.append(status);
  const kS = UI.slider(c1, { label: 'Segments K for "Refit here"', min: 3, max: 7, step: 1, value: K, fmt: (v) => String(Math.round(v)), onInput(v) { K = Math.round(v); btn.fit.textContent = fitLabel(); } });
  const fitLabel = () => 'Refit here with K = ' + K;
  const btn = UI.buttons(c1, [{ id: 'fit', label: fitLabel(), primary: true, onClick() { refit(); } }, { id: 'cls', label: 'Back to the class model', onClick() { useClass(); } }]);
  UI.note(c1, 'The class model is scikit-learn\'s five-component fit (full covariance, reg_covar 0.01). "Refit here" fits a fresh mixture in your browser (full covariance, reg_covar 0.01, K-means start, the best of ' + NI + ' starts) and takes about a second. It starts from a different seed each time, so the groups can differ a little from the class model, and for some K more than a little.');
  const pg = UI.progress(c1);
  const c2 = UI.panel(side, 'What this model says');
  const R = UI.read(c2, [{ id: 'model', label: 'Model shown' }, { id: 'bic', label: 'BIC' }, { id: 'll', label: 'Mean log-likelihood per customer' }, { id: 'b8', label: 'Customers whose largest responsibility is below 0.8' }, { id: 'b6', label: '... below 0.6' }, { id: 'a95', label: '... above 0.95' }]);
  UI.note(c2, 'A <b>responsibility</b> is the probability that a customer belongs to a segment. The three lowest readouts show how soft the answer is: many customers sit between segments.');
  const c3 = UI.panel(side, 'Is this segmentation useful?');
  const checks = h('div', { class: 'chk' }); c3.append(checks);
  const bs = UI.buttons(c3, [{ id: 'stab', label: 'Check stability: refit with 5 other seeds', onClick() { stability(); } }]);
  const pg2 = UI.progress(c3);
  UI.note(c3, 'Stability uses the adjusted Rand index (ARI): 1 means the same groups, about 0 means unrelated. It varies from run to run: in 30 fresh fits of K = 5 the ARI against the class model was 0.94 to 1.00 (median 0.98), while K = 4, 6 and 7 can land on quite different solutions. Rule of thumb used here: lowest ARI of 0.9 or more is stable, 0.75 to 0.9 is shaky, below that the segments change with the seed.');

  /* ---------- stage ---------- */
  stage.classList.add('psg');
  document.head.append(h('style', { text: '.psg .ctl label.check { justify-content: flex-start; } .psg .sh { white-space: nowrap; } @media (max-width: 480px) { .psg .sh { display: block; } .psg table.t.compact { font-size: 11px; } .psg table.t.compact th { font-size: 10.5px; } .psg table.t.compact th, .psg table.t.compact td { padding: 4px 1px; } .psg table.t.compact td b { font-size: 11px; } .psg table.t.compact td svg { width: 11px !important; height: 11px !important; } } .psg .ctlrow .ctl { margin-bottom: 0; } .psg .ctlrow { align-items: end; } .psg .nm { display: grid; grid-template-columns: 1.6rem minmax(9rem, 14rem) minmax(0, 1fr); gap: 6px 10px; align-items: center; padding: 8px 0; border-bottom: 1px solid var(--line); } .psg .nm:last-child { border-bottom: 0; } .psg input[type=text], .psg input[type=number] { width: 100%; padding: 7px 9px; border-radius: 8px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); font: inherit; font-size: 14px; } .psg .nm label { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); } @media (max-width: 640px) { .psg .nm { grid-template-columns: 1.6rem minmax(0, 1fr); } .psg .nm .actin { grid-column: 1 / -1; } } .psg .stackrow { margin: 10px 6px; } .psg .stackrow b { display: block; font-size: 13.5px; margin-bottom: 3px; } .psg .stack { display: flex; height: 26px; border-radius: 6px; overflow: hidden; border: 1px solid var(--line); background: var(--surface); } .psg .stack i { display: block; height: 100%; min-width: 2px; border-right: 1px solid var(--surface); } .psg .key { display: grid; gap: 4px; margin: 10px 6px 0; font-size: 13.5px; color: var(--ink2); } .psg .key > div { display: flex; gap: 8px; align-items: flex-start; } .psg .key svg { width: 14px; height: 14px; flex: none; margin-top: 3px; } .psg .rb { display: grid; grid-template-columns: minmax(7rem, 11rem) minmax(0, 1fr) 3rem; gap: 8px; align-items: center; font-size: 14px; margin: 5px 0; } .psg .rb .tr { height: 14px; background: var(--grid); border-radius: 4px; overflow: hidden; } .psg .rb i { display: block; height: 100%; border-radius: 4px; min-width: 2px; } .psg .rb span:last-child { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; } @media (max-width: 480px) { .psg .rb { grid-template-columns: minmax(5.5rem, 8rem) minmax(0, 1fr) 2.6rem; font-size: 13px; } } .chk > div { display: grid; grid-template-columns: 4.6rem minmax(0, 1fr); gap: 8px; margin: 6px 0; font-size: 14px; } .chk b.ok { color: var(--good); } .chk b.warn { color: var(--warn); } .chk b.bad { color: var(--bad); } .chk .lab { color: var(--ink2); }' }));

  const profCard = EVU.card(stage, '1. Profile: size, medians and share of revenue');
  const profWrap = h('div', { class: 'tablewrap' }); profCard.append(profWrap);
  UI.note(profCard, 'Segments are numbered from the highest median spend. The table shows <b>medians</b>, not means, because spend is very skewed: the average customer spent ' + CLU.money(RAW.reduce((a, r) => a + r[2], 0) / N) + ' but the median customer only ' + CLU.money(OVERALL[2]) + ', pulled up by a few very big spenders. <b>Share of revenue</b> is the segment\'s total spend divided by everyone\'s.', 'callout');
  const profNote = UI.note(profCard, '', 'callout');

  const nameCard = EVU.card(stage, '2. Name each segment and say what the team should do');
  const nameHelp = UI.note(nameCard, '', '');
  const nameBox = h('div'); nameCard.append(nameBox);
  UI.buttons(nameCard, [{ label: 'Reset names and actions to the suggestions', onClick() { delete custom[M.id]; buildNameInputs(); renderNames(); } }]);

  const scat = UI.plotCard(stage, '3. The customers, coloured by how sure the model is', { xlim: [0, 3], ylim: [0, 6], aspect: 1.35, margin: { l: 58, r: 12, t: 12, b: 44 }, interactive: true, label: 'Customers on a log scale coloured by segment' },
    'Each dot is one customer. A dot takes the colour of its most likely segment, mixed with the other colours in proportion to its responsibilities, and has the marker shape of its most likely segment. A dark outline means the largest responsibility is below 0.6. Click a dot to look at that customer below.');
  const ctlRow = h('div', { class: 'ctlrow' }); scat.card.insertBefore(ctlRow, scat.host);
  const vS = UI.select(ctlRow, { label: 'Axes', value: view, options: [{ value: 'os', label: 'Orders against spend' }, { value: 'rs', label: 'Recency against spend' }, { value: 'ro', label: 'Recency against orders' }], onChange(v) { view = v; scat.plot.redraw(); } });
  const sC = UI.check(ctlRow, { label: 'Soft colours (mix by responsibility)', value: soft, onChange(v) { soft = v; scat.plot.redraw(); } });
  const legBox = h('div'); scat.card.append(legBox);

  const barCard = EVU.card(stage, '4. Customers against revenue');
  const barBox = h('div'); barCard.append(barBox);
  const barNote = UI.note(barCard, '', 'callout');

  const custCard = EVU.card(stage, '5. One customer, and how sure the model is');
  const custCtl = h('div', { class: 'ctlrow' }); custCard.append(custCtl);
  const rS = UI.slider(custCtl, { label: 'Ambiguous customer number (1 = the most ambiguous)', min: 1, max: AMB, step: 1, value: 1, fmt: (v) => String(Math.round(v)), onInput(v) { setCust(M.amb[Math.round(v) - 1], true); } });
  const idWrap = h('div', { class: 'ctl' }), idIn = h('input', { type: 'number', id: 'custid', min: 0, step: 1, inputmode: 'numeric', 'aria-label': 'Customer id' });
  idWrap.append(h('label', { for: 'custid', text: 'Or type a customer id' }), idIn); custCtl.append(idWrap);
  idIn.addEventListener('change', () => { const i = idIndex.get(+idIn.value); if (i == null) { custMsg.style.display = ''; custMsg.textContent = 'There is no customer with id ' + idIn.value + '. Ids run from ' + IDS[0] + ' to ' + IDS[N - 1] + '. Try one of the three most ambiguous: ' + M.amb.slice(0, 3).map((j) => IDS[j]).join(', ') + '.'; return; } setCust(i, false); });
  const custMsg = UI.note(custCard, '', 'callout'); custMsg.style.display = 'none'; const custHead = h('p', { class: 'note' }), custBars = h('div'), custSent = UI.note(custCard, '', 'callout');
  custCard.insertBefore(custHead, custSent); custCard.insertBefore(custBars, custSent);

  /* ---------- rendering ---------- */
  const fmtRev = (r) => CLU.pct(M.prof[r].valueShare, 1);
  function renderStatus() {
    status.innerHTML = M.id === 'class' ? 'Showing the <b>class model</b> (scikit-learn, K = 5). It reproduces the table on the slides exactly.' : 'Showing a <b>fresh fit made in this page</b>: K = ' + M.K + ', seed ' + M.seed + '. It can differ a little from the class model.';
    R.set('model', M.id === 'class' ? 'class model, K = 5' : 'fresh fit, K = ' + M.K + ', seed ' + M.seed); R.set('bic', CLU.n(M.bic)); R.set('ll', CLU.f(M.ll, 4)); R.set('b8', CLU.pct(M.below8, 1)); R.set('b6', CLU.pct(M.below6, 1)); R.set('a95', CLU.pct(M.above95, 1));
  }
  function renderProfile() {
    const head = h('tr', null, ['Segment', 'Customers (share)', 'Median recency (days)', 'Median orders', 'Median spend', 'Revenue share'].map((t) => h('th', { scope: 'col', text: t })));
    const rows = M.prof.map((p, r) => { const st = UI.cls(r), sw = UI.legendSwatch(st.shape, st.color); sw.style.width = '14px'; sw.style.height = '14px'; sw.style.flex = 'none';
      return h('tr', null, h('td', null, h('span', { style: { display: 'inline-flex', alignItems: 'center', gap: '4px', textAlign: 'left' } }, sw, h('b', { text: (r + 1) + '. ' + nm(r) }))), h('td', null, p.n ? [CLU.n(p.n), ' ', h('span', { class: 'sh', text: '(' + CLU.pct(p.share, 1) + ')' })] : '0'), h('td', { text: p.n ? CLU.sig(p.median[0]) : '–' }), h('td', { text: p.n ? CLU.sig(p.median[1]) : '–' }), h('td', { text: p.n ? CLU.money(p.median[2]) : '–' }), h('td', { text: fmtRev(r) })); });
    rows.push(h('tr', { style: { color: 'var(--muted)' } }, h('td', { text: 'All customers' }), h('td', { text: CLU.n(N) + ' (100%)' }), h('td', { text: CLU.sig(OVERALL[0]) }), h('td', { text: CLU.sig(OVERALL[1]) }), h('td', { text: CLU.money(OVERALL[2]) }), h('td', { text: '100%' })));
    profWrap.textContent = ''; profWrap.append(h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'Profile of every segment: customers, medians and share of revenue' }), h('thead', null, head), h('tbody', null, rows)));
    const dup = new Set(names()).size < M.K;
    profNote.innerHTML = M.id === 'class' ? 'In the class model the rules in the page give <b>five different names</b>, one per segment. Names come from a few rules on the medians (spend above £10,000: Champions; recency above 300 days: Lost one-timers or Slipping repeaters; at most 2 orders: Recent newcomers; the rest: Loyal regulars).' : (dup ? '<b>Two or more segments got the same name</b>, because the naming rules only know five names. For K other than 5 the rules cannot tell neighbouring segments apart: type your own names in the next card.' : 'For K other than 5 the naming rules often give the same name to two segments. Here the names happen to be different. Check that each name really fits the medians.');
  }
  function buildNameInputs() {
    nameBox.textContent = '';
    nameHelp.innerHTML = M.K === 5 ? 'The names and actions below are the suggestions from the class for K = 5. <b>Change any of them</b>: the table, the bars, the legend and the customer sentence use what you type. Your text stays in this page only.' : '<b>K is not 5, so no actions are suggested.</b> The rules may have given two segments the same name. Look at the medians in the table, then type your own name and action for each segment. Your text stays in this page only (a refit clears it).';
    M.prof.forEach((p, r) => {
      const st = UI.cls(r), sw = UI.legendSwatch(st.shape, st.color), ni = h('input', { type: 'text', id: 'nm' + r, value: nm(r), maxlength: 40, 'aria-label': 'Name of segment ' + (r + 1) }), ai = h('input', { type: 'text', id: 'ac' + r, value: act(r), maxlength: 120, placeholder: 'Type an action for the team', 'aria-label': 'Action for segment ' + (r + 1) });
      ni.addEventListener('input', () => { C().names[r] = ni.value; renderNames(); }); ai.addEventListener('input', () => { C().actions[r] = ai.value; renderChecks(); });
      nameBox.append(h('div', { class: 'nm' }, h('span', { style: { display: 'flex', alignItems: 'center', gap: '4px', fontWeight: 700 } }, h('span', { style: { width: '14px', height: '14px', display: 'inline-block' } }, sw), h('span', { text: String(r + 1) })), h('div', null, h('label', { for: 'nm' + r, text: 'Name of segment ' + (r + 1) }), ni), h('div', { class: 'actin' }, h('label', { for: 'ac' + r, text: 'Action for segment ' + (r + 1) }), ai)));
    });
  }
  /** everything that shows a name (not the inputs themselves, so typing keeps its focus) */
  function renderNames() { renderProfile(); renderLegend(); renderBars(); renderCust(); renderChecks(); }
  function renderLegend() { legBox.textContent = ''; CLU.legend(legBox, M.K, names()); }
  function renderBars() {
    const tot = M.prof.map((p) => p.share), rev = M.prof.map((p) => (isFinite(p.valueShare) ? p.valueShare : 0)), seg = (arr, what) => h('div', { class: 'stack', role: 'img', 'aria-label': 'Share of ' + what + ' by segment: ' + arr.map((v, r) => nm(r) + ' ' + CLU.pct(v, 1)).join(', ') }, arr.map((v, r) => h('i', { style: { width: (100 * v) + '%', background: CLU.cssVar(r) }, title: nm(r) + ': ' + CLU.pct(v, 1) })));
    barBox.textContent = ''; barBox.append(h('div', { class: 'stackrow' }, h('b', { text: 'Share of customers' }), seg(tot, 'customers')), h('div', { class: 'stackrow' }, h('b', { text: 'Share of revenue' }), seg(rev, 'revenue')),
      h('div', { class: 'key' }, M.prof.map((p, r) => { const st = UI.cls(r); return h('div', null, UI.legendSwatch(st.shape, st.color), h('span', null, h('b', { text: nm(r) + ': ' }), CLU.pct(p.share, 1) + ' of customers, ' + CLU.pct(p.valueShare, 1) + ' of revenue')); })));
    const t = M.prof[0], big = M.prof.reduce((a, p, r) => (p.n > M.prof[a].n ? r : a), 0);
    barNote.innerHTML = '<b>' + nm(0) + '</b>, the segment with the highest median spend, is ' + CLU.pct(t.share, 1) + ' of the customers and brings in <b>' + CLU.pct(t.valueShare, 1) + '</b> of the revenue. The segment with the most customers, <b>' + nm(big) + '</b>, has ' + CLU.pct(M.prof[big].share, 1) + ' of the customers and ' + CLU.pct(M.prof[big].valueShare, 1) + ' of the revenue. A team with one phone call to make should know which row to call.';
  }
  function renderChecks() {
    const sz = M.prof.map((p) => p.n), mn = Math.min.apply(null, sz), mxs = Math.max.apply(null, sz), sh = mn / N;
    const sizeCls = mn < MINSEG || mxs / N > 0.8 ? 'bad' : mn < 0.01 * N ? 'warn' : 'ok';
    const nmList = names(), distinct = new Set(nmList).size === M.K, acts = M.prof.map((_, r) => (act(r) || '').trim()), allActs = acts.every((a) => a.length > 0);
    const expCls = distinct && allActs ? 'ok' : 'bad';
    const line = (cls, tag, lab, txt) => h('div', null, h('b', { class: cls, text: tag }), h('span', null, h('span', { class: 'lab', text: lab + ': ' }), txt));
    let sCls = 'warn', sTag = 'Not yet', sTxt = 'press the button below to refit with 5 other seeds.';
    if (stab && stab.id === M.id) { const a = stab.aris, mnA = Math.min.apply(null, a), mean = a.reduce((x, y) => x + y, 0) / a.length; sCls = mnA >= 0.9 ? 'ok' : mnA >= 0.75 ? 'warn' : 'bad'; sTag = sCls === 'ok' ? 'OK' : sCls === 'warn' ? 'Shaky' : 'Unstable'; sTxt = 'ARI against 5 other seeds: ' + a.map((v) => CLU.f(v, 3)).join(', ') + '. Lowest ' + CLU.f(mnA, 3) + ', mean ' + CLU.f(mean, 3) + '.'; }
    checks.textContent = '';
    checks.append(line(sizeCls, sizeCls === 'ok' ? 'OK' : sizeCls === 'warn' ? 'Small' : 'Problem', 'Size', 'smallest segment ' + CLU.n(mn) + ' customers (' + CLU.pct(sh, 1) + '), largest ' + CLU.pct(mxs / N, 1) + '. Under ' + MINSEG + ' customers, or one segment above 80%, is a warning.'),
      line(sCls, sTag, 'Stable', sTxt),
      line(expCls, expCls === 'ok' ? 'OK' : 'To do', 'Explainable', distinct ? (allActs ? 'every segment has its own name and an action.' : 'names are different, but some segments have no action yet.') : 'two segments share a name: give each its own name.'));
  }
  function renderCust() {
    const i = cust, r = M.rr[i], order = r.map((v, k) => [v, k]).sort((a, b) => b[0] - a[0]), raw = RAW[i];
    idIn.value = IDS[i]; const pos = M.amb.indexOf(i); if (pos >= 0) rS.set(pos + 1);
    custMsg.style.display = 'none';
    custHead.innerHTML = '<b>Customer ' + IDS[i] + '</b>: last order ' + CLU.n(raw[0]) + ' days ago, ' + CLU.n(raw[1]) + (raw[1] === 1 ? ' order' : ' orders') + ', spend ' + CLU.money(raw[2]) + '. This is the <b>' + CLU.n(M.ambRank[i]) + (M.ambRank[i] === 1 ? 'st' : M.ambRank[i] === 2 ? 'nd' : M.ambRank[i] === 3 ? 'rd' : 'th') + ' most ambiguous</b> of ' + CLU.n(N) + ' customers' + (pos < 0 ? ' (outside the 200 on the slider)' : '') + '.';
    custBars.textContent = '';
    order.forEach(([v, k]) => { const st = UI.cls(k), sw = UI.legendSwatch(st.shape, st.color); sw.style.width = '14px'; sw.style.height = '14px'; sw.style.flex = 'none';
      custBars.append(h('div', { class: 'rb' }, h('span', { style: { display: 'inline-flex', alignItems: 'center', gap: '6px', minWidth: 0 } }, sw, h('span', { text: nm(k), style: { overflowWrap: 'anywhere' } })), h('div', { class: 'tr', 'aria-hidden': 'true' }, h('i', { style: { width: (100 * v) + '%', background: CLU.cssVar(k) } })), h('span', { text: CLU.pct(v, 0) }))); });
    const parts = order.filter((e) => e[0] >= 0.05).map((e) => CLU.pct(e[0], 0) + ' ' + nm(e[1])), top = order[0];
    const list = parts.length === 1 ? parts[0] : parts.slice(0, -1).join(', ') + ' and ' + parts[parts.length - 1];
    const sure = top[0] >= 0.95 ? 'The model is very sure.' : top[0] >= 0.8 ? 'The model is fairly sure.' : top[0] >= 0.6 ? 'The model leans one way but is not sure.' : 'The model is not sure at all.';
    custSent.innerHTML = 'Customer ' + IDS[i] + ' is <b>' + list + '</b>. ' + sure + ' A hard clustering would say only "' + nm(top[1]) + '" and hide the rest' + (top[0] < 0.8 ? ', so a rule that acts on "' + nm(top[1]) + '" would treat this ' + CLU.pct(top[0], 0) + ' customer like a 100% one' : '') + '.';
  }
  function setCust(i, fromSlider) { cust = i; if (fromSlider) { /* slider already moved */ } renderCust(); scat.plot.redraw(); }

  /* ---------- the scatter (soft colours, no white outlines, so thousands of dots do not wash out) ---------- */
  const AX = { rec: { col: 0, f: (v) => Math.log10(v + 1), ticks: [0, 1, 3, 10, 30, 100, 300], fmt: (v) => CLU.n(v), label: 'days since the last order (log scale)' }, ord: { col: 1, f: (v) => Math.log10(v), ticks: [1, 2, 5, 10, 20, 50, 100, 300], fmt: (v) => CLU.n(v), label: 'orders (log scale)' }, spend: { col: 2, f: (v) => Math.log10(v), ticks: [10, 100, 1000, 10000, 100000], fmt: (v) => '£' + CLU.n(v), label: 'total spend (log scale)' } };
  const AXV = {}; Object.keys(AX).forEach((k) => { AXV[k] = RAW.map((r) => AX[k].f(r[AX[k].col])); });
  const VIEWS = { os: ['ord', 'spend'], rs: ['rec', 'spend'], ro: ['rec', 'ord'] };
  function pointColours() {
    if (colCache && colCache.id === M.id && colCache.ver === themeVer && colCache.soft === soft) return colCache.cols;
    const cols = soft ? M.rr.map((r) => CLU.blend(r)) : M.lab.map((l) => UI.colors().c[l % 8]); colCache = { id: M.id, ver: themeVer, soft, cols }; return cols;
  }
  scat.plot.draw = (p) => {
    const [ax, ay] = VIEWS[view], A = AX[ax], B = AX[ay], xs = AXV[ax], ys = AXV[ay], col = p.col;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; for (let i = 0; i < N; i++) { if (xs[i] < x0) x0 = xs[i]; if (xs[i] > x1) x1 = xs[i]; if (ys[i] < y0) y0 = ys[i]; if (ys[i] > y1) y1 = ys[i]; }
    p.xlim = [x0 - 0.06 * (x1 - x0) - 0.02, x1 + 0.06 * (x1 - x0)]; p.ylim = [y0 - 0.06 * (y1 - y0), y1 + 0.06 * (y1 - y0)]; p._layout();
    const tf = (a) => (v) => { const t = a.ticks.find((q) => Math.abs(a.f(q) - v) < 1e-9); return t == null ? '' : a.fmt(t); };
    p.axes({ xticks: A.ticks.map(A.f), yticks: B.ticks.map(B.f), xfmt: tf(A), yfmt: tf(B), xlabel: A.label, ylabel: B.label });
    const c = p.ctx, cols = pointColours(), r = 3.4; c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip(); c.globalAlpha = 0.8;
    for (let i = 0; i < N; i++) {
      const x = p.X(xs[i]), y = p.Y(ys[i]), shape = UI.SHAPES[M.lab[i] % 5]; c.beginPath();
      if (shape === 'triangle') { c.moveTo(x, y - r * 1.15); c.lineTo(x + r * 1.05, y + r * 0.8); c.lineTo(x - r * 1.05, y + r * 0.8); c.closePath(); }
      else if (shape === 'square') c.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8);
      else if (shape === 'diamond') { c.moveTo(x, y - r * 1.2); c.lineTo(x + r * 1.2, y); c.lineTo(x, y + r * 1.2); c.lineTo(x - r * 1.2, y); c.closePath(); }
      else if (shape === 'cross') { c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x + r, y - r); c.lineTo(x - r, y + r); }
      else c.arc(x, y, r, 0, 2 * Math.PI);
      if (shape === 'cross') { c.strokeStyle = cols[i]; c.lineWidth = 1.8; c.stroke(); } else { c.fillStyle = cols[i]; c.fill(); }
      if (M.mx[i] < 0.6) { c.lineWidth = 1; c.strokeStyle = col.ink; c.stroke(); }
    }
    c.restore(); p.ring(xs[cust], ys[cust], 10, { color: col.ink, w: 2.4 });
    p.setLabel('Press the left or right arrow to move through the most ambiguous customers. Scatter of ' + N + ' customers, ' + A.label + ' against ' + B.label + ', coloured by ' + M.K + ' segments. Selected customer ' + IDS[cust] + '.');
  };
  scat.plot.on('down', (e) => {
    const [ax, ay] = VIEWS[view], xs = AXV[ax], ys = AXV[ay], p = scat.plot; let best = -1, bd = 14 * 14;
    for (let i = 0; i < N; i++) { const dx = p.X(xs[i]) - e.px, dy = p.Y(ys[i]) - e.py, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
    if (best >= 0) setCust(best, false); return false;
  });

  /** keyboard: with the plot focused, the left and right arrows walk through the most ambiguous customers (the same as the slider in card 5) */
  scat.plot.canvas.addEventListener('keydown', (ev) => {
    const d = ev.key === 'ArrowRight' || ev.key === 'ArrowUp' ? 1 : ev.key === 'ArrowLeft' || ev.key === 'ArrowDown' ? -1 : 0; if (!d) return; ev.preventDefault();
    const pos = M.amb.indexOf(cust), next = Math.min(AMB - 1, Math.max(0, (pos < 0 ? 0 : pos) + d)); setCust(M.amb[next], false);
  });

  /* ---------- fitting jobs ---------- */
  function lock(on) { busy = on; btn.fit.disabled = on; btn.cls.disabled = on; bs.stab.disabled = on; }
  function useClass() { if (job) job.stop(); lock(false); pg.set(0); pg2.set(0); setModel(M0); }
  function refit() {
    // the first refit at each K uses seed 2, the next one seed 3, and so on, so what you see does not depend on the order of your presses
    if (busy) return; const k = K, sd = 1 + (fitCount[k] = (fitCount[k] || 0) + 1); lock(true); btn.fit.textContent = 'Fitting K = ' + k + '…';
    job = EVU.job(fitGen(k, sd), { progress: pg, frame() { }, done() { lock(false); btn.fit.textContent = fitLabel(); } });
  }
  function* fitGen(k, sd) {
    const g = ML.gmmGen(Z, k, { cov: 'full', regCovar: 1e-2, nInit: NI, seed: sd }); let r;
    while (!(r = g.next()).done) yield r.value;
    const m = build(r.value, 'fit-' + k + '-' + sd, 'fresh fit'); m.seed = sd; setModel(m);
  }
  function stability() {
    if (busy) return; const base = M, run = (stabCount[base.id] = (stabCount[base.id] || 0) + 1); lock(true); pg2.set(0); // the first press on a model uses seeds 11 to 15, the next one 21 to 25
    job = EVU.job(stabGen(run, base), { progress: pg2, frame() { }, done() { lock(false); btn.fit.textContent = fitLabel(); } });
  }
  function* stabGen(run, base) {
    const aris = [];
    for (let s = 0; s < 5; s++) {
      const g = ML.gmmGen(Z, base.K, { cov: 'full', regCovar: 1e-2, nInit: NI, seed: 10 * run + 1 + s }); let r;
      while (!(r = g.next()).done) yield (s + r.value) / 5;
      aris.push(ML.ari(base.lab, r.value.labels)); yield (s + 1) / 5;
    }
    stab = { id: base.id, aris, run }; renderChecks();
  }
  function setModel(m) {
    M = m; cust = M.amb[0]; // what you typed is kept per model for as long as the page is open
    renderStatus(); buildNameInputs(); renderNames(); scat.plot.redraw();
  }

  window.addEventListener('themechange', () => { themeVer++; renderNames(); });
  setModel(M0);
})();
