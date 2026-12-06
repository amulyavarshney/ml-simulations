/* The ten-price toy (Session 10): the z-score, the robust z-score (median and MAD) and the IQR fences on eight ordinary prices plus up to three high ones.
 * The z-score is masked: the high prices inflate the mean and the standard deviation and hide themselves. With n values no z can exceed sqrt(n - 1) (population sd). */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const GOOD = [4.0, 4.2, 4.1, 3.9, 4.3, 4.1, 4.0, 4.2];   // the eight ordinary prices of ML.MASKING_TOY (lakh)
  const Z_CUT = 3, R_CUT = 3.5, C_IQR = 1.5;
  /** the prices: eight ordinary ones plus k high ones, v, v - 1, v - 2 (k = 2 and v = 41 is the toy of the class: 41 and 40) */
  const prices = (k, v) => GOOD.concat([v, v - 1, v - 2].slice(0, k));
  function analyse(k, v, sd) {
    const x = prices(k, v), n = x.length, u = ML.univariate(x, { c: C_IQR }), ddof = sd === 'samp' ? 1 : 0;
    const sdv = ddof ? Math.sqrt(x.reduce((s, a) => s + (a - u.mean) * (a - u.mean), 0) / (n - 1)) : u.sd, z = x.map((a) => (a - u.mean) / sdv);
    const flags = { z: z.map((a) => Math.abs(a) > Z_CUT), robust: u.robustZ.map((a) => Math.abs(a) > R_CUT), iqr: u.iqrDist.map((a) => a > 0) };
    const high = (arr) => arr.slice(8).filter(Boolean).length, count = (arr) => arr.filter(Boolean).length;
    const score = { z: z.map(Math.abs), robust: u.robustZ.map(Math.abs), iqr: u.iqrDist };
    return { x, n, k, v, ddof, mean: u.mean, sd: sdv, median: u.median, mad: u.mad, q1: u.q1, q3: u.q3, iqr: u.iqr, lo: u.lowerFence, hi: u.upperFence, z, rz: u.robustZ, dist: u.iqrDist, flags, score,
      hiFlagged: { z: high(flags.z), robust: high(flags.robust), iqr: high(flags.iqr) }, flagged: { z: count(flags.z), robust: count(flags.robust), iqr: count(flags.iqr) }, bound: ML.zBound(n, ddof), boundPop: ML.zBound(n, 0), boundSamp: ML.zBound(n, 1),
      maxI: x.indexOf(Math.max.apply(null, x)) };
  }
  /** the zone of prices a method does NOT flag: [low, high] */
  function zone(a, method) {
    if (method === 'z') return [a.mean - Z_CUT * a.sd, a.mean + Z_CUT * a.sd];
    if (method === 'robust') return [a.median - R_CUT * ML.MAD_SIGMA * a.mad, a.median + R_CUT * ML.MAD_SIGMA * a.mad];
    return [a.lo, a.hi];
  }
  const API = { GOOD, Z_CUT, R_CUT, C_IQR, prices, analyse, zone };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('anomaly/masking-z'), h = UI.h;
  side.classList.add('mz-side');
  let k = 2, v = 41, method = 'z', sd = 'pop', showBound = false;
  const T = (x) => String(+x.toFixed(3)).replace('-', '−'), T2 = (x) => String(+x.toFixed(2)).replace('-', '−'), T1 = (x) => String(+x.toFixed(1)).replace('-', '−'), P = (x) => ANO.f(x, 1), METHODS = { z: 'z-score', robust: 'Robust z', iqr: 'IQR fences' };
  const NAMES = { z: 'The z-score', robust: 'The robust z-score', iqr: 'The IQR fences' };

  document.head.append(h('style', { text: '.mz-side .ctl label.check{justify-content:flex-start}.mz-side dl.read{grid-template-columns:minmax(0,1fr);gap:0}.mz-side dl.read dt{margin-top:9px;font-size:13px;color:var(--muted)}.mz-side dl.read dt:first-child{margin-top:0}.mz-side dl.read dd{text-align:left}.mz-math{margin:0;padding:0;list-style:none;display:grid;gap:10px}.mz-math li{padding:10px 12px;border:1px solid var(--line);border-radius:10px;background:var(--surface);font-size:14.5px;color:var(--ink2)}.mz-math li b{color:var(--ink)}.mz-math .eq{font-family:var(--mono);background:var(--mid);padding:2px 7px;border-radius:6px;color:var(--ink)}.mz-math li.sel{border-color:var(--c1);box-shadow:0 0 0 1px var(--c1)}.mz-verdict{margin:0}.mz-verdict b{color:var(--ink)}' }));

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'Eight prices are about <b>4 lakh</b>. Two more are <b>41</b> and <b>40</b>. The z-score flags a price when |z| is above 3. How many of the two high prices will it flag?',
    options: ['Both', 'Only 41', 'Neither'], answer: 2, reveal: '',
    onReveal() { k = 2; v = 41; method = 'z'; sd = 'pop'; showBound = true; syncControls(); refresh(); box.querySelector('.reveal').innerHTML = revealText(); },
  });
  function revealText() {
    const a = analyse(2, 41, 'pop');
    return '<b>Neither.</b> The z-score of 41 is <b>' + T(a.z[8]) + '</b> and of 40 is <b>' + T(a.z[9]) + '</b>, both below 3. The two high prices pull the mean up to ' + T(a.mean) + ' and the standard deviation up to ' + T(a.sd) + ', so they hide themselves. This is called <b>masking</b>. With ' + a.n + ' prices no z can ever pass <b>' + a.bound.toFixed(3) + '</b> (the dashed line on the chart). Now press <i>Robust z</i>.';
  }

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'The prices');
  const kS = UI.slider(c1, { label: 'Number of high prices', min: 0, max: 3, step: 1, value: k, fmt: (x) => String(Math.round(x)), help: 'Eight ordinary prices stay. The high ones are the value below, then 1 and 2 lakh less.', onInput(x) { k = Math.round(x); syncControls(); refresh(); } });
  const vS = UI.slider(c1, { label: 'Value of the highest price (lakh)', min: 6, max: 400, step: 1, value: v, fmt: (x) => String(Math.round(x)), onInput(x) { v = Math.round(x); refresh(); } });
  const listNote = UI.note(c1, '');
  UI.buttons(c1, [{ id: 'toy', label: 'Back to the toy: 41 and 40', onClick() { k = 2; v = 41; syncControls(); refresh(); } }]);
  const c2 = UI.panel(side, 'The rule');
  const mSeg = UI.seg(c2, { label: 'Method', value: method, options: [{ value: 'z', label: 'z-score' }, { value: 'robust', label: 'Robust z' }, { value: 'iqr', label: 'IQR fences' }], onChange(x) { method = x; refresh(); } });
  const sdSeg = UI.seg(c2, { label: 'Standard deviation of the z-score', value: sd, options: [{ value: 'pop', label: 'Population (numpy)' }, { value: 'samp', label: 'Sample (pandas)' }], help: 'The class uses the population sd (divide by n). pandas <code>.std()</code> divides by n − 1.', onChange(x) { sd = x; refresh(); } });
  const bCk = UI.check(c2, { label: 'Show the bound line', value: showBound, help: 'The largest |z| any value can reach with this many prices.', onChange(x) { showBound = x; refresh(); } });
  const c3 = UI.panel(side, 'The numbers');
  const RD = UI.read(c3, [{ id: 'n', label: 'Prices' }, { id: 'mean', label: 'Mean' }, { id: 'sd', label: 'Standard deviation' }, { id: 'med', label: 'Median' }, { id: 'mad', label: 'MAD (median of |price − median|)' }, { id: 'q', label: 'Q1 and Q3' }, { id: 'iqr', label: 'IQR (Q3 − Q1)' }, { id: 'fence', label: 'Fences (Q1 − 1.5 IQR, Q3 + 1.5 IQR)' },
    { id: 'bound', label: 'Largest |z| possible' }, { id: 'rz', label: 'z of the highest price' }, { id: 'rr', label: 'Robust z of the highest price' }, { id: 'rf', label: 'Highest price beyond the upper fence by' }]);
  const c4 = UI.panel(side, 'What each rule flags');
  UI.note(c4, 'Green: the rule flags every high price and nothing else. Red: it misses some.');
  const RF = UI.read(c4, [{ id: 'z', label: 'z-score (|z| above 3)' }, { id: 'robust', label: 'Robust z (|robust z| above 3.5)' }, { id: 'iqr', label: 'IQR fences (outside the fences)' }]);
  function syncControls() { kS.set(k); vS.set(v); vS.input.disabled = k === 0; mSeg.set(method); sdSeg.set(sd); bCk.set(showBound); }

  /* ----- stage ----- */
  const np = UI.plotCard(stage, 'The prices on a number line', { aspectFn: (w) => (w < 520 ? 1.5 : 2.9), margin: { l: 14, r: 14, t: 14, b: 44 }, label: 'Dot plot of the prices with the zone the selected method does not flag' },
    'Each dot is a price. The shaded zone holds the prices the selected method does <b>not</b> flag; dots outside it are flagged. Switch the method and watch the zone move.');
  const legBox = h('div'); np.card.insertBefore(legBox, np.cap);
  const sp = UI.plotCard(stage, 'The score of each price', { aspectFn: (w) => (w < 520 ? 1.4 : 2.5), margin: { l: 52, r: 14, t: 16, b: 44 }, label: 'Bar chart of the score of each price under the selected method' },
    'The bar is the score of the selected method: |z|, |robust z|, or how far outside the nearest fence a price is, counted in IQRs. A bar above the solid line is flagged.');
  const verdict = UI.note(stage, '', 'callout'); verdict.classList.add('mz-verdict');
  const tcard = h('section', { class: 'card panel' }, h('h3', { text: 'Every price under the three rules' })); stage.append(tcard);
  const tbl = ANO.table(tcard, { caption: 'Score of each price under the z-score, the robust z-score and the IQR fences' });
  UI.note(tcard, 'Amber cells are flagged. The column of the selected method is in bold, and the high prices are in bold.');
  const mcard = h('section', { class: 'card panel' }, h('h3', { text: 'The arithmetic for the highest price' })); stage.append(mcard);
  const mathList = h('ul', { class: 'mz-math' }); mcard.append(mathList);
  const bcard = h('section', { class: 'card panel' }, h('h3', { text: 'Why the three rules react differently' })); stage.append(bcard);
  UI.note(bcard, '<b>The mean and the standard deviation move when one value moves.</b> A single value far away drags the mean towards it and blows up the standard deviation, so its own z-score cannot grow beyond sqrt(n − 1). <b>The median and the MAD barely move:</b> half of the prices must be extreme before they change much (breakdown point 50%). <b>The quartiles</b> are in between: when more than a quarter of the prices are high, Q3 jumps into them (breakdown point 25%). Try 3 high prices with the IQR fences.');
  UI.note(bcard, 'These ten prices are a small teaching example. On big, real columns the same ideas hold, but one rule can still miss a pattern another rule sees.');

  /* ----- computing and showing ----- */
  const cur = () => analyse(k, v, sd);
  function refresh() {
    const a = cur(), z = zone(a, method), top = a.maxI;
    listNote.innerHTML = 'Prices: <b>' + a.x.map((q) => P(q)).join(', ') + '</b>';
    RD.set('n', String(a.n)); RD.set('mean', T(a.mean)); RD.set('sd', T(a.sd) + (a.ddof ? ' (sample, n − 1)' : ' (population, n)')); RD.set('med', T(a.median)); RD.set('mad', T(a.mad)); RD.set('q', T(a.q1) + ' and ' + T(a.q3)); RD.set('iqr', T(a.iqr)); RD.set('fence', T(a.lo) + ' and ' + T(a.hi));
    RD.set('bound', a.bound.toFixed(3) + (a.ddof ? ' = (n − 1) / √n' : ' = √(n − 1)') + (a.ddof ? ' (population: ' + a.boundPop.toFixed(3) + ')' : ' (sample: ' + a.boundSamp.toFixed(3) + ')'));
    RD.set('rz', T(a.z[top]) + (Math.abs(a.z[top]) > Z_CUT ? ' (flagged)' : ' (not flagged)'));
    RD.set('rr', T1(a.rz[top]) + (Math.abs(a.rz[top]) > R_CUT ? ' (flagged)' : ' (not flagged)'));
    RD.set('rf', a.dist[top] > 0 ? T1(a.dist[top]) + ' IQRs (flagged)' : 'inside the fences (not flagged)');
    ['z', 'robust', 'iqr'].forEach((m) => RF.set(m, k ? a.hiFlagged[m] + ' of the ' + k + ' high price' + (k === 1 ? '' : 's') + '; ' + a.flagged[m] + ' of ' + a.n + ' in all' : 'no high prices; ' + a.flagged[m] + ' of ' + a.n + ' flagged', k ? (a.hiFlagged[m] === k && a.flagged[m] === k ? 'good' : 'bad') : (a.flagged[m] ? 'bad' : 'good')));
    verdict.innerHTML = verdictText(a);
    tbl.set(['Price (lakh)', { text: 'z-score', title: '(price − mean) / sd; flagged when |z| is above 3' }, { text: 'Robust z', title: '(price − median) / (1.4826 × MAD); flagged when |robust z| is above 3.5' }, { text: 'Outside the fences by (IQRs)', title: 'Distance beyond the nearest fence in IQRs; 0 means inside; flagged when above 0' }],
      a.x.map((q, i) => [{ text: P(q), strong: i >= 8 }, { text: T(a.z[i]), cls: a.flags.z[i] ? 'warn' : '', strong: method === 'z' }, { text: T1(a.rz[i]), cls: a.flags.robust[i] ? 'warn' : '', strong: method === 'robust' }, { text: a.dist[i] > 0 ? T1(a.dist[i]) : '0', cls: a.flags.iqr[i] ? 'warn' : '', strong: method === 'iqr' }]));
    mathList.innerHTML = mathHtml(a, top);
    np.plot.setLabel('Prices on a number line. ' + METHODS[method] + ' flags ' + a.flagged[method] + ' of ' + a.n + ' prices; the unflagged zone runs from ' + T(z[0]) + ' to ' + T(z[1]) + ' lakh');
    sp.plot.setLabel('Score of each price under the ' + METHODS[method] + '; the highest price scores ' + T1(a.score[method][top]));
    legBox.textContent = ''; UI.legend(legBox, [{ label: 'not flagged', color: UI.colors().c[0], shape: 'circle' }, { label: 'flagged by ' + METHODS[method], color: UI.colors().c[1], shape: 'triangle' }]);
    np.plot.redraw(); sp.plot.redraw();
  }
  function verdictText(a) {
    const top = a.maxI;
    if (!a.k) return '<b>No high prices.</b> The eight prices lie between 3.9 and 4.3, and no rule flags anything. Add a high price with the slider <i>Number of high prices</i>.';
    if (method === 'z') {
      if (a.hiFlagged.z === a.k) return '<b>The z-score flags ' + (a.k === 1 ? 'the high price' : 'all ' + a.k + ' high prices') + ' here.</b>';
      return '<b>Masking.</b> The high price' + (a.k === 1 ? ' pulls' : 's pull') + ' the mean up to ' + T(a.mean) + ' and the standard deviation up to ' + T(a.sd) + '. So the highest price has z = ' + T(a.z[top]) + ', below 3, and the z-score flags ' + a.hiFlagged.z + ' of the ' + a.k + '. With ' + a.n + ' prices no z can pass ' + a.bound.toFixed(3) + (a.bound <= 3 ? ', so a rule "above 3" can never fire.' : '. The bound is above 3 here, but a z reaches it only when one value is far away and all the others are equal. With several high prices each one hides the others.');
    }
    if (method === 'robust') return '<b>The robust z-score flags ' + a.hiFlagged.robust + ' of the ' + a.k + ' high price' + (a.k === 1 ? '' : 's') + '.</b> The median ' + T(a.median) + ' and the MAD ' + T(a.mad) + ' hardly move, so the highest price has a robust z of ' + T1(a.rz[top]) + '. No high price can hide behind a few other high prices until half of all prices are high.';
    if (a.hiFlagged.iqr === a.k) return '<b>The IQR fences flag ' + (a.k === 1 ? 'the high price' : 'all ' + a.k + ' high prices') + '.</b> The upper fence stays at ' + T(a.hi) + ' lakh because Q3 is ' + T(a.q3) + '. Add a third high price to see them fail.';
    return '<b>The IQR fences fail.</b> ' + a.k + ' of ' + a.n + ' prices are high, more than a quarter, so Q3 jumps to ' + T(a.q3) + ' and the upper fence to ' + T(a.hi) + ' lakh. The high prices now sit inside the fences and the rule flags ' + a.flagged.iqr + ' prices. The robust z still flags ' + a.hiFlagged.robust + '.';
  }
  function mathHtml(a, top) {
    const x = a.x[top], sdName = a.ddof ? 'sample sd' : 'sd';
    const li = (m, body) => '<li' + (method === m ? ' class="sel"' : '') + '>' + body + '</li>';
    return li('z', '<b>z-score.</b> <span class="eq">(' + P(x) + ' − ' + T(a.mean) + ') / ' + T(a.sd) + ' = ' + T(a.z[top]) + '</span> using the mean and the ' + sdName + '. Flag if |z| is above 3.')
      + li('robust', '<b>Robust z.</b> <span class="eq">(' + P(x) + ' − ' + T(a.median) + ') / (1.4826 × ' + T(a.mad) + ') = ' + T1(a.rz[top]) + '</span> using the median and the MAD. The 1.4826 makes the MAD comparable to a standard deviation for bell-shaped data. Flag if |robust z| is above 3.5.')
      + li('iqr', '<b>IQR fences.</b> Q1 = ' + T(a.q1) + ', Q3 = ' + T(a.q3) + ', IQR = ' + T(a.iqr) + '. <span class="eq">Q3 + 1.5 × IQR = ' + T(a.q3) + ' + ' + T(1.5 * a.iqr) + ' = ' + T(a.hi) + '</span>. ' + (a.dist[top] > 0 ? P(x) + ' is above it by (' + P(x) + ' − ' + T(a.hi) + ') / ' + T(a.iqr) + ' = ' + T1(a.dist[top]) + ' IQRs.' : P(x) + ' is below it, so it is not flagged.') + ' Flag anything outside the fences.');
  }

  /* ----- drawing ----- */
  function stackLevels(p, xs, r) {
    const idx = xs.map((_, i) => i).sort((p1, q1) => xs[p1] - xs[q1]), lev = new Array(xs.length), placed = [];
    for (const i of idx) { let l = 0; const px = p.X(xs[i]); while (placed.some((q) => q.l === l && Math.abs(q.px - px) < 2 * r + 1)) l++; lev[i] = l; placed.push({ l, px }); }
    return lev;
  }
  np.plot.draw = (p) => {
    const a = cur(), col = p.col, hiX = Math.max.apply(null, a.x), z = zone(a, method), r = 6.5;
    p.xlim = [0, Math.max(8, hiX * 1.08)]; p.ylim = [0, 1]; p._layout();
    p.axes({ grid: true, xlabel: 'price (lakh)', yticks: [] });
    p.clip(() => { p.rect(Math.max(z[0], p.vx[0] - 5), 0, Math.min(z[1], p.vx[1] + 5), 1, { fill: col.c[0], alpha: 0.13 }); p.seg(z[0], 0, z[0], 1, { color: col.c[0], w: 1.6, dash: [6, 4] }); p.seg(z[1], 0, z[1], 1, { color: col.c[0], w: 1.6, dash: [6, 4] }); });
    const centre = method === 'z' ? a.mean : a.median; p.clip(() => p.seg(centre, 0, centre, 1, { color: col.muted, w: 1.3, dash: [2, 4] }));
    const lev = stackLevels(p, a.x, r), c = p.ctx, flagged = a.flags[method];
    const ys = a.x.map((_, i) => p.m.t + p.ph - (r + 4 + lev[i] * (2 * r + 2.5)));
    a.x.forEach((q, i) => {
      const x = p.X(q), y = ys[i], fl = flagged[i], st = fl ? { color: col.c[1], shape: 'triangle' } : { color: col.c[0], shape: 'circle' };
      UI.markerPath(c, st.shape, x, y, r); c.fillStyle = st.color; c.fill(); c.lineWidth = 1.4; c.strokeStyle = col.surface; c.stroke();
    });
    const highs = a.x.map((_, i) => i).filter((i) => i >= 8).sort((i, j) => a.x[i] - a.x[j]); // the labels of the high prices share one baseline and alternate in height, so they never overlap
    if (highs.length) { const baseY = Math.min.apply(null, highs.map((i) => ys[i])) - r - 9; highs.forEach((i, j) => p.text(p.X(a.x[i]), baseY - (j % 2) * 14, P(a.x[i]), { px: true, align: 'center', size: 12, weight: 700, halo: true, color: col.ink })); }
    const label = method === 'z' ? 'z-score: not flagged from ' + T2(z[0]) + ' to ' + T2(z[1]) + ' lakh (mean ± 3 sd)' : method === 'robust' ? 'robust z: not flagged from ' + T2(z[0]) + ' to ' + T2(z[1]) + ' lakh (median ± 3.5 × 1.4826 MAD)' : 'IQR fences: not flagged from ' + T2(z[0]) + ' to ' + T2(z[1]) + ' lakh';
    const tx = p.X(Math.min(z[1], p.vx[1])) + 12 < p.W * 0.4 ? p.X(Math.min(z[1], p.vx[1])) + 12 : p.m.l + 8;
    p.text(tx, p.m.t + 12, label, { px: true, size: 12.5, weight: 700, halo: true, color: col.ink2 });
    p.text(tx, p.m.t + 28, 'dotted line: ' + (method === 'z' ? 'mean ' : 'median ') + T(centre), { px: true, size: 12, weight: 500, halo: true, color: col.muted });
  };
  sp.plot.draw = (p) => {
    const a = cur(), col = p.col, sc = a.score[method], cut = method === 'z' ? Z_CUT : method === 'robust' ? R_CUT : 0, mx = Math.max.apply(null, sc);
    const top = Math.max(1.15 * mx, method === 'iqr' ? 1 : cut * 1.5, showBound && method === 'z' ? a.bound * 1.15 : 0, 1);
    p.xlim = [0.4, a.n + 0.6]; p.ylim = [0, top]; p._layout();
    p.axes({ grid: true, xlabel: 'price (lakh)', ylabel: method === 'z' ? '|z|' : method === 'robust' ? '|robust z|' : 'IQRs outside', xticks: a.x.map((_, i) => i + 1), xfmt: (t) => P(a.x[Math.round(t) - 1]) });
    sc.forEach((s, i) => { const fl = a.flags[method][i]; if (s > 0) p.rect(i + 1 - 0.36, 0, i + 1 + 0.36, s, { fill: fl ? col.c[1] : col.c[0], alpha: fl ? 1 : 0.75, stroke: col.surface, w: 1 }); if (i >= 8 || p.pw / a.n >= 38) p.text(i + 1, s, s >= 10 ? T1(s) : ANO.f(s, 2), { align: 'center', dy: -10, size: 11.5, weight: i >= 8 ? 700 : 500, halo: true, color: col.ink }); });
    if (method === 'iqr') p.text(a.n + 0.5, 0, 'flagged when above 0 (outside the fences)', { align: 'right', dy: -24, size: 12, weight: 700, halo: true, color: col.ink2 });
    else { p.seg(0.4, cut, a.n + 0.6, cut, { color: col.ink, w: 1.8 }); p.text(0.5, cut, 'flag above ' + cut, { dy: -10, size: 12, weight: 700, halo: true, color: col.ink }); }
    if (showBound && method === 'z') { p.seg(0.4, a.bound, a.n + 0.6, a.bound, { color: col.c[3], w: 2.2, dash: [8, 5] }); p.text(a.n + 0.5, a.bound, 'largest |z| possible with ' + a.n + ' prices: ' + a.bound.toFixed(3), { align: 'right', dy: a.bound > cut + 0.3 * top / 6 ? -10 : 12, size: 12, weight: 700, halo: true, color: col.ink }); }
  };
  window.addEventListener('themechange', refresh);

  syncControls(); refresh();
})();
