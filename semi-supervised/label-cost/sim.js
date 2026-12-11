/* Session 12, label-cost: the label bottleneck. Left card: a COST CALCULATOR that is an ILLUSTRATION (the minutes per item are our assumptions: 30 s a ticket, 5 min a scan, 30 min a contract; hours = items x minutes / 60).
 * Right cards: WHAT A LABEL BUYS on the real handwritten digits: the supervised accuracy at 10, 20, 30, 50, 100, 200, 400 labels and all 1,257, read from the class run (pinned12.js: mean and sd of 30 random
 * labelled sets, logistic regression C = 10, 540 test images never used for fitting), a time cost at your seconds per digit, and the 50 labelled and 30 unlabelled images of slide 3.
 * Nothing on this page is fitted live: the accuracy between the measured label counts is NOT measured, so the slider only stops on the measured counts. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const TYPES = [
    { key: 'ticket', label: 'Support ticket', plural: 'support tickets', minutes: 0.5 },
    { key: 'scan', label: 'Medical scan', plural: 'medical scans', minutes: 5 },
    { key: 'contract', label: 'Legal contract', plural: 'legal contracts', minutes: 30 },
  ];
  const WEEK = 5, MONTH = 21, YEAR = 250;                         // working days in a week, a month and a year (assumptions of this page)
  /** the arithmetic of the cost card: hours = items x minutes / 60, days = hours / (labellers x hours per day) */
  function cost(items, minutes, labellers, hoursPerDay) {
    const hours = items * minutes / 60, days = hours / (labellers * hoursPerDay);
    return { items, minutes, labellers, hoursPerDay, hours, days, weeks: days / WEEK, months: days / MONTH, years: days / YEAR };
  }
  /** the measured supervised curve of the class: [{labels, mean, sd}] for 10, 20, 30, 50, 100, 200, 400 and all 1,257 pool labels */
  let curveCache = null;
  function labelCurve() {
    if (curveCache) return curveCache;
    const F = ML.pinned12().findings, rows = F.digits_label_sweep.map((r) => ({ labels: r.labels, mean: r.supervised.mean, sd: r.supervised.sd }));
    rows.push({ labels: F.digits.n_pool, mean: F.digits_main.all_labels_upper_bound.mean, sd: F.digits_main.all_labels_upper_bound.sd });
    return (curveCache = rows);
  }
  /** points gained per extra label between the measured count i - 1 and i (null for the first) */
  function perLabel(i) { const C = labelCurve(); return i < 1 ? null : 100 * (C[i].mean - C[i - 1].mean) / (C[i].labels - C[i - 1].labels); }
  /** how many labels `hours` of labelling buy at `sec` seconds each, and the index of the largest MEASURED count that fits (-1: fewer than the smallest measured count) */
  function afford(hours, sec) {
    const n = Math.floor(hours * 3600 / sec + 1e-9), C = labelCurve(); let idx = -1; for (let i = 0; i < C.length; i++) if (C[i].labels <= n) idx = i;
    return { n, idx };
  }
  /** a duration given in seconds, in the unit that reads best */
  function span(sec) { return sec < 90 ? Math.round(sec) + ' seconds' : sec < 5400 ? (sec / 60).toFixed(1) + ' minutes' : (sec / 3600).toFixed(1) + ' hours'; }
  const API = { TYPES, WEEK, MONTH, YEAR, cost, labelCurve, perLabel, afford, span };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('semi-supervised/label-cost'), h = UI.h;
  const P = ML.pinned12(), F = P.findings, CURVE = labelCurve(), POOL = F.digits.n_pool, ALL = CURVE[CURVE.length - 1];
  const n0 = SSL.n, pc = (x, d) => SSL.pct(x, d);
  const fh = (x) => (x < 100 ? x.toFixed(1) : n0(x));            // hours
  const fd = (x) => (x < 10 ? x.toFixed(1) : n0(x));             // working days
  const fw = (x) => (x < 100 ? x.toFixed(1) : n0(x));            // weeks, months, years
  const hrs = (n) => n + (n === 1 ? ' hour' : ' hours');
  let items = 10000, type = 'scan', minutes = 5, labellers = 1, perDay = 8, idx = 0, sec = 20, budgetH = 1, showTruth = false;
  const small = innerWidth < 560;

  document.head.append(h('style', { text: '.lc-bars{display:grid;gap:10px;margin:4px 6px 2px}.lc-row .top{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:14px;color:var(--ink2);flex-wrap:wrap}.lc-row .top span:first-child{display:inline-flex;align-items:center;gap:6px}.lc-row .top svg{width:16px;height:16px;flex:none}.lc-row .top b{color:var(--ink);font-variant-numeric:tabular-nums}.lc-row .track{display:block;height:12px;background:var(--surface);border-radius:4px;overflow:hidden;margin-top:4px}.lc-row .track i{display:block;height:100%;border-radius:4px;min-width:2px}.lc-row.sel .top{color:var(--ink);font-weight:700}.lc-head{margin:8px 6px 0}.lc-num input{width:100%;padding:7px 8px;border-radius:8px;border:1px solid var(--line);background:var(--surface);color:var(--ink);font:inherit;font-size:14px}.lc-small{margin:6px 6px 0}.lc-side .ctl label.check,.lc-grid .ctl label.check{justify-content:flex-start}.lc-side dl.read{grid-template-columns:minmax(0,1fr)}.lc-side dl.read dt{margin-top:8px;font-size:13px;color:var(--muted)}.lc-side dl.read dt:first-child{margin-top:0}.lc-side dl.read dd{text-align:left}.lc-ill{display:inline-block;font-size:12px;font-weight:700;letter-spacing:.06em;border:1px solid var(--axis);border-radius:999px;padding:1px 8px;margin-left:6px;color:var(--ink2);vertical-align:middle}' }));
  side.classList.add('lc-side');

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'You must label <b>10,000 medical scans</b>. A doctor needs <b>5 minutes</b> per scan and works <b>8 hours a day</b>. How long does one doctor need?',
    options: ['About 2 weeks', 'About 5 months', 'About 5 years'], answer: 1, reveal: '',
    onReveal() {
      items = 10000; type = 'scan'; minutes = 5; labellers = 1; perDay = 8; syncCost(); renderCost();
      box.querySelector('.reveal').innerHTML = '<b>About 5 months.</b> 10,000 scans × 5 minutes = 50,000 minutes = 833 hours. At 8 hours a day that is 104 working days, which is 20.8 weeks of 5 days, or about 5.0 months. The minutes are <b>our assumption</b> (this card is an ILLUSTRATION), but the arithmetic is the same for any numbers you believe. Now change the item type, then add labellers.';
    },
  });

  /* ----- small controls: a number field ----- */
  function numField(parent, o) {
    const id = 'lcn' + Math.random().toString(36).slice(2, 8), input = h('input', { type: 'number', id, min: o.min, max: o.max, step: o.step, inputmode: 'decimal', 'aria-label': o.label });
    const wrap = h('div', { class: 'ctl lc-num' }, h('label', { for: id, text: o.label }), input, o.help ? h('div', { class: 'help', html: o.help }) : null); parent.append(wrap);
    input.value = String(o.value);
    input.addEventListener('input', () => { const v = parseFloat(input.value); if (isFinite(v)) o.onInput(Math.min(o.max, Math.max(o.min, v))); });
    input.addEventListener('change', () => { const v = parseFloat(input.value); input.value = String(isFinite(v) ? Math.min(o.max, Math.max(o.min, v)) : o.value); const w = parseFloat(input.value); if (isFinite(w)) o.onInput(w); });
    return { el: wrap, input, set(v) { input.value = String(v); } };
  }

  /* ----- controls: the cost card ----- */
  const c1 = UI.panel(side, 'The labelling job (ILLUSTRATION)');
  const itemsS = UI.slider(c1, { label: 'Number of items to label', min: 1000, max: 100000, step: 1000, value: items, fmt: (v) => n0(v), onInput(v) { items = Math.round(v); renderCost(); } });
  const typeSeg = UI.seg(c1, { label: 'Kind of item', value: type, options: TYPES.map((t) => ({ value: t.key, label: t.label })).concat([{ value: 'own', label: 'Your own' }]),
    onChange(v) { type = v; if (v !== 'own') minutes = TYPES.find((t) => t.key === v).minutes; syncCost(); renderCost(); }, help: 'Assumed minutes per item: ticket 0.5, scan 5, contract 30. Change the minutes below to use your own.' });
  const minF = numField(c1, { label: 'Minutes to label one item', min: 0.05, max: 600, step: 0.5, value: minutes, onInput(v) { minutes = v; const t = TYPES.find((q) => q.minutes === v); type = t ? t.key : 'own'; typeSeg.set(type); renderCost(); } });
  const labS = UI.slider(c1, { label: 'Labellers working in parallel', min: 1, max: 20, step: 1, value: labellers, fmt: (v) => String(Math.round(v)), onInput(v) { labellers = Math.round(v); renderCost(); }, help: 'We assume the work divides evenly: no training time, no checking each other.' });
  const dayS = UI.slider(c1, { label: 'Hours of labelling per day', min: 1, max: 12, step: 1, value: perDay, fmt: (v) => String(Math.round(v)), onInput(v) { perDay = Math.round(v); renderCost(); } });
  function syncCost() { itemsS.set(items); typeSeg.set(type); minF.set(minutes); labS.set(labellers); dayS.set(perDay); }
  const c1r = UI.panel(side, 'The job in numbers');
  const RC = UI.read(c1r, [{ id: 'hours', label: 'Hours of labelling in all' }, { id: 'days', label: 'Working days' }, { id: 'weeks', label: 'Weeks (5 working days)' }, { id: 'long', label: 'In months or years' }]);
  UI.note(c1r, 'A month is 21 working days, a year 250. These are assumptions, not a real project plan.');

  /* ----- controls: what a label buys ----- */
  const c2 = UI.panel(side, 'What a label buys (real digits)');
  const lab = UI.slider(c2, { label: 'Labels you pay for', min: 0, max: CURVE.length - 1, step: 1, value: idx, fmt: (v) => n0(CURVE[Math.round(v)].labels), onInput(v) { idx = Math.round(v); renderBuy(); }, help: 'The slider stops only on the label counts the class measured.' });
  const secF = numField(c2, { label: 'Seconds to label one digit image', min: 1, max: 600, step: 1, value: sec, onInput(v) { sec = v; renderBuy(); }, help: 'A digit takes seconds. Try 300 (5 minutes, like a scan) to feel what a doctor\'s labels cost.' });
  const budF = numField(c2, { label: 'Or: hours you can spend labelling', min: 0.01, max: 1000, step: 0.25, value: budgetH, onInput(v) { budgetH = v; renderBuy(); } });
  const budText = h('p', { class: 'note', 'aria-live': 'polite' }), budBtn = h('button', { class: 'btn', type: 'button', text: 'Move the slider there', onclick() { const a = afford(budgetH, sec); if (a.idx >= 0) { idx = a.idx; lab.set(idx); renderBuy(); } } });
  c2.append(budText, h('div', { class: 'btns ctl' }, budBtn));
  const c2r = UI.panel(side, 'At this number of labels');
  const RB = UI.read(c2r, [{ id: 'labels', label: 'Labels you pay for' }, { id: 'time', label: 'Time to label them' }, { id: 'acc', label: 'Test accuracy (mean of 30 draws)', title: 'Logistic regression C = 10 on the labels, 540 test images' }, { id: 'slope', label: 'Gain from the previous measured count' }, { id: 'all', label: 'All 1,257 labels' }]);

  /* ----- stage: the cost card ----- */
  const costCard = UI.panel(stage, 'What labelling costs'); costCard.firstChild.append(h('span', { class: 'lc-ill', text: 'ILLUSTRATION' }));
  const headline = h('p', { class: 'note callout lc-head', 'aria-live': 'polite' }); costCard.append(headline);
  const barsBox = h('div', { class: 'lc-bars', role: 'list', 'aria-label': 'Hours to label the items, by kind of item' }); costCard.append(barsBox);
  UI.note(costCard, '<b>ILLUSTRATION:</b> the minutes per item are <b>our assumptions</b> (30 seconds for a ticket, 5 minutes for a scan, 30 minutes for a contract), not measured costs of any hospital, law firm or company. It is only arithmetic: hours = items × minutes ÷ 60. Use your own numbers for your own project.').classList.add('lc-small');

  /* ----- stage: the curve ----- */
  const plot = UI.plotCard(stage, 'What a label buys: supervised accuracy against labelled digits', { interactive: true, aspectFn: (w) => (w < 520 ? 1.15 : 1.9), margin: { l: 54, r: 14, t: 16, b: 46 }, label: 'Test accuracy of logistic regression against the number of labelled digit images' },
    '<b>Real data:</b> scikit-learn\'s 1,797 handwritten digits; 1,257 are the pool, 540 the test set, which never trains a model. Each dot is the <b>mean of 30 random draws</b> of the labelled set and the band is ± one standard deviation. The star is the class setup: 5 labels per digit, 50 labels, 4.0% of the pool. The log scale on the bottom axis gives every label count room. Click the plot or press the left and right arrows to choose a label count.');
  plot.plot.canvas.style.touchAction = 'pan-y';
  const verdict = h('p', { class: 'note callout', 'aria-live': 'polite' }); plot.cap.before(verdict);

  /* ----- stage: the grid of images ----- */
  const gridCard = UI.panel(stage, 'What we have in a real project: a few labels, many pictures'); gridCard.classList.add('lc-grid');
  const gridNote = UI.note(gridCard, '');
  const rowsAll = P.f03.labelled.concat(P.f03.shown_unlabelled), tiles = small ? 34 : 44;
  const grid = SSL.digitGrid(gridCard, { size: tiles, gap: small ? 4 : 6, maxRows: 16, label: 'Digit images: the first 50 are labelled, the last 30 are not' });
  SSL.statusLegend(gridCard, { pseudo: false });
  UI.check(gridCard, { label: 'Show what the unlabelled images really are', value: false, help: 'A number with a question mark is the true digit. In a real project nobody tells you: that is the answer you would pay a person for.', onChange(v) { showTruth = v; renderGrid(); } });
  UI.note(gridCard, SSL.NOTE_DIGITS + ' The 50 labelled and 30 unlabelled images are the ones on slide 3 of the deck.').classList.add('lc-small');
  function renderGrid() {
    grid.set(SSL.digitItems(rowsAll, { labelled: P.f03.labelled, showTruth }));
    gridNote.innerHTML = '<b>' + P.f03.labelled.length + ' labelled</b> (star: a person wrote the digit down) and <b>' + P.f03.shown_unlabelled.length + ' of the ' + n0(POOL - P.f03.labelled.length) + ' unlabelled</b> images (grey: we only have the picture). Hover an image to see its row number.';
  }

  /* ----- render ----- */
  const aria = (s, text) => s.input.setAttribute('aria-valuetext', text);
  function renderCost() {
    const own = type === 'own', t = TYPES.find((q) => q.key === type), c = cost(items, minutes, labellers, perDay), what = own ? 'items' : t.plural;
    RC.set('hours', fh(c.hours) + ' hours'); RC.set('days', fd(c.days) + (c.days === 1 ? ' working day' : ' working days') + (labellers > 1 ? ' with ' + labellers + ' labellers' : ' for one labeller'));
    RC.set('weeks', fw(c.weeks) + ' weeks'); RC.set('long', c.years >= 1 ? fw(c.years) + ' years' : c.months >= 1 ? fw(c.months) + ' months' : 'under 1 month');
    const who = labellers === 1 ? 'One labeller' : labellers + ' labellers', verb = labellers === 1 ? 'needs' : 'need';
    headline.innerHTML = '<b>' + n0(items) + ' ' + what + ' × ' + (+minutes.toPrecision(3)) + ' minutes = ' + fh(c.hours) + ' hours.</b> ' + who + ' working ' + hrs(perDay) + ' a day ' + verb + ' <b>' + fd(c.days) + ' working days</b>: ' + fw(c.weeks) + ' weeks' + (c.years >= 1 ? ', or ' + fw(c.years) + ' years' : c.months >= 1 ? ', or ' + fw(c.months) + ' months' : '') + ' of full-time work.';
    const rows = TYPES.map((q, k) => ({ k, name: q.label, minutes: q.minutes, sel: !own && q.key === type })); if (own) rows.push({ k: 3, name: 'Your own', minutes, sel: true });
    rows.forEach((r) => { const cc = cost(items, r.minutes, labellers, perDay); r.hours = cc.hours; r.days = cc.days; });
    const mx = Math.max.apply(null, rows.map((r) => r.hours)); barsBox.textContent = '';
    rows.forEach((r) => {
      const st = UI.cls(r.k), sw = UI.legendSwatch(st.shape, st.color), txt = fh(r.hours) + ' hours · ' + fd(r.days) + ' working days';
      barsBox.append(h('div', { class: 'lc-row' + (r.sel ? ' sel' : ''), role: 'listitem', 'aria-label': r.name + ', ' + (+r.minutes.toPrecision(3)) + ' minutes each: ' + txt },
        h('div', { class: 'top' }, h('span', null, sw, r.name + ' (' + (+r.minutes.toPrecision(3)) + ' min)'), h('b', { text: txt })),
        h('span', { class: 'track', 'aria-hidden': 'true' }, h('i', { style: { width: (100 * r.hours / mx) + '%', background: st.color, opacity: r.sel ? '1' : '0.45' } }))));
    });
  }
  function renderBuy() {
    const r = CURVE[idx], prev = idx > 0 ? CURVE[idx - 1] : null, g = perLabel(idx), secTotal = r.labels * sec, last = idx === CURVE.length - 1;
    RB.set('labels', n0(r.labels) + ' (' + pc(r.labels / POOL) + ' of the ' + n0(POOL) + ' pool images)');
    RB.set('time', span(secTotal) + ' at ' + sec + ' s each');
    RB.set('acc', pc(r.mean) + (r.sd > 0 ? ' (sd ' + pc(r.sd) + ')' : ' (one fit)'));
    RB.set('slope', prev ? '+' + ((r.mean - prev.mean) * 100).toFixed(1) + ' points for ' + n0(r.labels - prev.labels) + ' more labels: ' + (g >= 0.1 ? g.toFixed(2) : g.toFixed(3)) + ' points per label' : 'none: this is the smallest measured count');
    RB.set('all', pc(ALL.mean) + ' after ' + span(POOL * sec));
    const a = afford(budgetH, sec);
    budText.innerHTML = a.n < 1 ? '<b>' + budgetH + (budgetH === 1 ? ' hour' : ' hours') + '</b> at ' + sec + ' s each buys fewer than 1 label.' : '<b>' + budgetH + (budgetH === 1 ? ' hour' : ' hours') + '</b> at ' + sec + ' s each buys <b>' + n0(a.n) + ' labels</b>' + (a.n >= POOL ? ': enough to label the whole pool (' + n0(POOL) + ' images), so the best the class measured is <b>' + pc(ALL.mean) + '</b>.' : a.idx >= 0 ? '. The largest count the class measured that fits is <b>' + n0(CURVE[a.idx].labels) + ' labels: ' + pc(CURVE[a.idx].mean) + '</b>. Between measured counts we do not know the accuracy.' : ', fewer than the smallest measured count (10 labels), so there is no measured accuracy.');
    budBtn.disabled = a.idx < 0;
    verdict.innerHTML = last ? '<b>All ' + n0(POOL) + ' labels: ' + pc(r.mean) + '.</b> That is the ceiling for this model on this data. It costs ' + span(POOL * sec) + ' at ' + sec + ' seconds per digit.'
      : '<b>' + n0(r.labels) + ' labels: ' + pc(r.mean) + ' ± ' + pc(r.sd) + '.</b> ' + (r.labels === 50 ? 'This is the class setup (5 labels per digit). The other ' + n0(POOL - 50) + ' images stay unlabelled.' : 'Going to all ' + n0(POOL) + ' labels reaches ' + pc(ALL.mean) + ', ' + ((ALL.mean - r.mean) * 100).toFixed(1) + ' points more, for ' + n0(POOL - r.labels) + ' more labels.') + (idx > 0 ? ' The last step bought ' + (g >= 0.1 ? g.toFixed(2) : g.toFixed(3)) + ' points per label.' : '');
    aria(lab, n0(r.labels) + ' labels, accuracy ' + pc(r.mean)); lab.set(idx);
    plot.plot.setLabel('Accuracy of logistic regression against labelled digits, mean of 30 draws: ' + CURVE.map((q) => n0(q.labels) + ' labels ' + pc(q.mean)).join(', ') + '. Selected: ' + n0(r.labels) + ' labels, ' + pc(r.mean) + '.');
    plot.plot.redraw();
  }

  /* ----- drawing ----- */
  const lx = (v) => Math.log10(v);
  plot.plot.draw = (p) => {
    const col = p.col, c = p.ctx; p.xlim = [lx(7.5), lx(1700)]; p.ylim = [0.5, 1.0]; p._layout();
    p.axes({ grid: true, xlabel: 'labelled digit images (log scale)', ylabel: 'test accuracy', xticks: CURVE.map((q) => lx(q.labels)), xfmt: (v) => n0(Math.round(Math.pow(10, v))), yticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], yfmt: (v) => Math.round(v * 100) + '%' });
    p.clip(() => { p.seg(p.vx[0], ALL.mean, p.vx[1], ALL.mean, { color: col.muted, w: 1.5, dash: [6, 4] }); });
    p.text(p.vx[0], ALL.mean, ' all 1,257 labels: ' + pc(ALL.mean), { align: 'left', dy: -9, dx: 4, color: col.ink2, size: 12, weight: 600, halo: true });
    const pts = CURVE.map((q) => [lx(q.labels), q.mean, q.sd]), st = UI.cls(0);
    p.poly(pts.map((q) => [q[0], Math.min(1, q[1] + q[2])]).concat(pts.slice().reverse().map((q) => [q[0], q[1] - q[2]])), { fill: st.color, alpha: 0.16 });
    p.line(pts, { color: st.color, w: 2.4 }); pts.forEach((q, i) => p.dot(q[0], q[1], { shape: st.shape, fill: st.color, r: i === idx ? 6.5 : 4, stroke: i === idx ? col.ink : col.surface, lw: i === idx ? 2.2 : 1.5 }));
    const cur = pts[idx]; p.clip(() => p.seg(cur[0], p.vy[0], cur[0], p.vy[1], { color: col.accent, w: 1.6, dash: [3, 3] }));
    p.text(cur[0], cur[1], pc(cur[1]), { dy: cur[1] > 0.93 ? 18 : -15, align: 'center', size: 12.5, weight: 700, halo: true, color: col.ink });
    const s50 = CURVE.find((q) => q.labels === 50); SSL.mark(c, col, 'labelled', 0, p.X(lx(50)), p.Y(s50.mean), { r: 6 });
    if (idx !== 3) p.text(lx(50), s50.mean, 'class: 50 labels, ' + pc(s50.mean), { dx: 12, dy: 22, align: 'left', size: 12, weight: 600, halo: true, color: col.ink2 });
  };
  const nearestIdx = (e) => { let best = 0, bd = Infinity; CURVE.forEach((q, i) => { const d = Math.abs(plot.plot.X(lx(q.labels)) - e.px); if (d < bd) { bd = d; best = i; } }); return best; };
  const choose = (i) => { idx = UI.clamp(i, 0, CURVE.length - 1); lab.set(idx); renderBuy(); };
  plot.plot.on('down', (e) => { choose(nearestIdx(e)); return true; }).on('move', (e) => choose(nearestIdx(e))).on('hover', (e) => {
    const i = nearestIdx(e), q = CURVE[i]; if (Math.abs(plot.plot.X(lx(q.labels)) - e.px) > 24) { UI.tip.hide(); return; }
    UI.tip.show('<b>' + n0(q.labels) + ' labels</b><br>' + pc(q.mean) + (q.sd > 0 ? ' ± ' + pc(q.sd) + ' (30 draws)' : ' (one fit)'), e.cx, e.cy);
  });
  plot.plot.canvas.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' || ev.key === 'ArrowUp' ? 1 : ev.key === 'ArrowLeft' || ev.key === 'ArrowDown' ? -1 : 0; if (!d) return; choose(idx + d); ev.preventDefault(); });
  window.addEventListener('themechange', () => { renderCost(); });

  /* ----- start ----- */
  renderCost(); renderBuy(); renderGrid();
})();
