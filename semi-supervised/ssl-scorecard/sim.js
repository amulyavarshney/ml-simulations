/* The Session 12 scorecard on the digits: supervised only, self-training and label spreading at 10 to 400 labelled images (mean and sd of 30 random draws, scikit-learn 1.9.1), the gain in points,
 * the all-labels line, and how the label-spreading result moves with its settings (measured at 50 labels only). Everything is PINNED: findings12.json through assets/data/pinned12.js, nothing is refitted.
 * HONESTY: the settings (C 10, threshold 0.8, k 7, alpha 0.2) were chosen after looking at sweeps on the test set, so every gain is optimistic. The page says so next to the numbers. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const PER = [1, 2, 3, 5, 10, 20, 40];                     // labelled images per digit
  const METHODS = [
    { key: 'sup', name: 'Supervised only', long: 'Supervised only (logistic regression, C = 10)', k: 0, field: 'supervised' },
    { key: 'st', name: 'Self-training', long: 'Self-training (threshold 0.8, C = 10)', k: 1, field: 'self_training', gain: 'gain_st_points' },
    { key: 'ls', name: 'Label spreading', long: 'Label spreading (kNN, k = 7 counting the image itself, alpha = 0.2)', k: 2, field: 'label_spreading', gain: 'gain_ls_points' },
  ];
  /** the label-spreading settings of the sweep at 50 labels: the class setting first */
  const SETTINGS = [
    { key: 'class', label: 'k = 7, alpha = 0.2 (class)', short: 'class setting', src: 'k=7' },
    { key: 'k5', label: 'k = 5', short: 'k = 5', src: 'k=5' }, { key: 'k10', label: 'k = 10', short: 'k = 10', src: 'k=10' }, { key: 'k15', label: 'k = 15', short: 'k = 15', src: 'k=15' }, { key: 'k30', label: 'k = 30', short: 'k = 30', src: 'k=30' },
    { key: 'a5', label: 'alpha = 0.5', short: 'alpha = 0.5', src: 'alpha=0.5' }, { key: 'a8', label: 'alpha = 0.8', short: 'alpha = 0.8', src: 'alpha=0.8' },
  ];
  let cache = null;
  function data() {
    if (cache) return cache;
    const F = ML.pinned12().findings, rows = F.digits_label_sweep, main = F.digits_main;
    const sweep = SETTINGS.map((s) => ({ key: s.key, label: s.label, short: s.short, mean: F.label_spreading_sweep[s.src].mean, sd: F.label_spreading_sweep[s.src].sd }));
    return (cache = { rows, main, sweep, all: main.all_labels_upper_bound.mean, poolN: F.digits.n_pool, nDraws: main.seeds });
  }
  /** everything the page prints for label step i (0 to 6) */
  function at(i) {
    const D = data(), r = D.rows[i], out = { i, perClass: r.per_class, labels: r.labels, share: r.labels / D.poolN, m: {} };
    METHODS.forEach((m) => { out.m[m.key] = { mean: r[m.field].mean, sd: r[m.field].sd, gain: m.gain ? r[m.gain] : 0 }; });
    out.vsAll = METHODS.reduce((o, m) => { o[m.key] = 100 * (out.m[m.key].mean - D.all); return o; }, {});
    out.wins = r.labels === 50 ? { st: D.main.st_beats_sup_in_seeds, ls: D.main.ls_beats_sup_in_seeds, of: D.main.seeds } : null;
    return out;
  }
  /** the selected setting at 50 labels: its mean, sd and the gain over the supervised model (from the rounded means of the sweep) */
  function settingAt50(key) {
    const D = data(), s = D.sweep.find((q) => q.key === key), sup = D.main.supervised.mean;
    return { mean: s.mean, sd: s.sd, gain: 100 * (s.mean - sup), label: s.label, vsClass: 100 * (s.mean - D.sweep[0].mean) };
  }
  const API = { PER, METHODS, SETTINGS, data, at, settingAt50 };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('semi-supervised/ssl-scorecard');
  const h = UI.h, D = data(), pct = (v) => SSL.pct(v, 1), sgn = (v) => (v > 0.005 ? '+' : '') + SSL.f(v, 1), sdp = (v) => SSL.f(100 * v, 1);
  const st = { i: 3, setting: 'class' };
  const col = (m) => UI.cls(m.k);
  const swatch = (m) => UI.legendSwatch(UI.cls(m.k).shape, UI.cls(m.k).color).outerHTML;
  const named = (m) => '<span class="scd-sw">' + swatch(m) + '<span>' + m.name + '</span></span>';

  document.head.append(h('style', { text: '.scd .scd-sw{display:inline-flex;align-items:center;gap:6px;text-align:left}.scd .scd-sw svg{width:14px;height:14px;flex:none}.scd table.t td small,.scd table.t th small{display:block;color:var(--muted);font-size:11.5px;font-weight:500}.scd .scd-plots{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}.scd .scd-plots>*{min-width:0}.scd .cardnote{margin:8px 6px 0}.scd .scd-warn{margin:6px 6px 8px;border-left:4px solid var(--warn);background:var(--surface);padding:8px 12px;border-radius:0 8px 8px 0;font-size:14px;color:var(--ink2)}.scd .scd-warn b{color:var(--ink)}.scd .btns{margin:6px 6px 2px}.scd .scd-ref td{color:var(--muted)}.scd .scd-ref td:first-child{font-style:italic}.scd .scd-sel td:first-child{box-shadow:inset 4px 0 0 var(--c1)}' }));
  stage.classList.add('scd'); side.classList.add('scd');

  /* ----- side: predict ----- */
  const a10 = at(0), a50 = at(3), a400 = at(6);
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'At 50 labelled images (5 per digit) both self-training and label spreading beat the supervised model. Now you slide the labels <b>down to 10</b>, one per digit. <b>What happens, compared with the supervised model that has the same 10 labels?</b>',
    options: ['Both still gain, a little less', 'Both gain more, because unlabelled data matters most when labels are few', 'Label spreading gains a lot but self-training loses', 'Both lose'], answer: 2, reveal: '',
    onReveal() {
      box.querySelector('.reveal').innerHTML = '<b>Label spreading gains a lot, self-training loses.</b> With 10 labels the supervised model gets ' + pct(a10.m.sup.mean) + ', label spreading ' + pct(a10.m.ls.mean) + ' (' + sgn(a10.m.ls.gain) + ' points) and self-training ' + pct(a10.m.st.mean) + ' (' + sgn(a10.m.st.gain) + ' points). With one label per digit the first model is weak and it learns from its own wrong guesses: in a fresh run of this page\'s code (30 draws, not the class numbers) only 62.4% of its pseudo-labels were right at 10 labels (between 34.6% and 78.9%), against 93.6% at 50 labels. Label spreading has no first model, only a graph. At 50 labels: ' + sgn(a50.m.st.gain) + ' and ' + sgn(a50.m.ls.gain) + '. Slide to see every row.';
    },
  });

  /* ----- stage: controls ----- */
  const ctl = UI.panel(stage, 'Controls');
  const lS = UI.slider(ctl, { label: 'Labelled images per digit', min: 0, max: PER.length - 1, step: 1, value: st.i, fmt: (v) => PER[Math.round(v)] + ' per digit (' + SSL.n(10 * PER[Math.round(v)]) + ' labels)', help: 'Every digit has the same number of labelled images, chosen at random from the 1,257-image pool. The other images stay unlabelled. Seven stops: 1, 2, 3, 5, 10, 20, 40.', onInput(v) { setI(Math.round(v), true); } });
  const BT = UI.buttons(ctl, PER.map((p, i) => ({ id: 'p' + i, label: SSL.n(10 * p) + ' labels', title: p + ' labelled images per digit', onClick() { setI(i); } })));
  const setSeg = UI.seg(ctl, { label: 'Label-spreading settings (measured at 50 labels only)', value: st.setting, options: SETTINGS.map((s) => ({ value: s.key, label: s.short })), help: 'The scorecard rows always use the class setting. Pick another one to see its row at 50 labels. <b>k</b> is the number of neighbours <b>counting the image itself</b> (scikit-learn\'s convention), so k = 7 means 6 other images; <b>alpha</b> is how much of a neighbour\'s score an image takes in each round.', onChange(v) { setSetting(v); } });

  /* ----- stage: the scorecard ----- */
  const tc = UI.panel(stage, 'The scorecard'); const tTitle = h('p', { class: 'note', style: { margin: '2px 6px 6px' } }); tc.append(tTitle);
  const warn = h('p', { class: 'scd-warn', html: '<b>Read the gains as optimistic.</b> We chose the settings (C = 10, threshold 0.8, k = 7, alpha = 0.2) after looking at sweeps on the <b>test set</b>, so each gain here is a little better than you could expect from settings picked fairly. The numbers are for these digits, not a promise for your data.' }); tc.append(warn);
  const tbl = SSL.table(tc, { caption: 'Test accuracy, spread over 30 random draws, and gain in points over the supervised model for three methods at the chosen number of labels' });
  const tNote = UI.note(tc, ''); tNote.classList.add('cardnote'); tNote.setAttribute('aria-live', 'polite');
  UI.note(tc, '<b>Mean</b> and <b>sd</b> (one standard deviation) are over 30 random choices of which images are labelled; the 540 test images are never used for fitting and are the same in every draw. <b>Gain</b> = the method minus the supervised model with the same labels, in points of accuracy. The <b>all-labels</b> line is the supervised model given all 1,257 pool labels: it is a logistic regression, not a ceiling.').classList.add('cardnote');

  /* ----- stage: the plots ----- */
  const plots = h('div', { class: 'scd-plots' }); stage.append(plots);
  const accCard = UI.plotCard(plots, 'Test accuracy against the number of labels', { aspectFn: (w) => (w < 480 ? 1.1 : 1.35), margin: { l: 50, r: 14, t: 18, b: 52 }, interactive: true, label: 'Test accuracy of three methods against the number of labelled images' }, 'Lines are the mean of 30 draws; the band is one sd. Click the plot or use the slider to choose the number of labels.');
  const gainCard = UI.plotCard(plots, 'Gain over the supervised model', { aspectFn: (w) => (w < 480 ? 1.1 : 1.35), margin: { l: 50, r: 14, t: 18, b: 52 }, interactive: true, label: 'Gain in points of two methods over the supervised model against the number of labelled images' }, 'Points of test accuracy above (or below) the supervised model with the same labels. The dotted line is zero.');
  const legend = h('div', { style: { gridColumn: '1 / -1' } }); plots.prepend(legend);
  UI.legend(legend, METHODS.map((m) => ({ label: m.name, color: UI.cls(m.k).color, shape: UI.cls(m.k).shape })).concat([{ label: 'All 1,257 labels (supervised)', color: UI.colors().muted, shape: 'dash' }]));
  [accCard.plot, gainCard.plot].forEach((pl) => { pl.canvas.style.cursor = 'pointer'; pl.on('down', (e) => { setI(Math.max(0, Math.min(PER.length - 1, Math.round(e.x))));  return false; }); });

  /* ----- stage: the settings ----- */
  const sc = UI.panel(stage, 'How much do the label-spreading settings matter? (50 labels, 30 draws)');
  const setNote = UI.note(sc, ''); setNote.classList.add('cardnote'); setNote.setAttribute('aria-live', 'polite');
  const setPlot = UI.plotCard(sc, '', { aspectFn: (w) => (w < 480 ? 0.78 : 2.2), margin: { l: 104, r: 16, t: 12, b: 40 }, interactive: true, label: 'Label spreading accuracy at 50 labels for seven settings' }, 'Dot = mean, whisker = one sd. Click a row to select it. The blue dashed line is the supervised model (85.9%) and the grey dotted line is the all-labels line (96.5%).');
  setPlot.plot.on('down', (e) => { const j = Math.round(SETTINGS.length - 1 - e.y); if (j >= 0 && j < SETTINGS.length) setSetting(SETTINGS[j].key); return false; });
  const lc = UI.panel(stage, 'How good are the labels the two methods give to the pool? (50 labels, mean of 30 draws)');
  const pl = SSL.table(lc, { caption: 'Share of the pool labelled by each method and how many of those labels are right' });
  pl.set(['Method', 'Images that get a label', 'Of those, right'], [
    [{ html: named(METHODS[1]) }, pct(D.main.st_share_pseudo_labelled.mean) + ' of the 1,257 pool images (the rest never pass the threshold)', pct(D.main.st_pseudo_label_accuracy.mean)],
    [{ html: named(METHODS[2]) }, 'all 1,207 unlabelled images (every image gets a label)', pct(D.main.ls_accuracy_on_the_unlabelled_pool.mean)]]);
  UI.note(lc, 'Self-training labels fewer images but more accurately: it only keeps the guesses above the threshold. Label spreading labels everything, including images it is unsure about, so its labels are less accurate even though its test accuracy is higher.').classList.add('cardnote');

  /* ----- side: readouts ----- */
  const rp = UI.panel(side, 'Readouts');
  const RD = UI.read(rp, [{ id: 'lab', label: 'Labelled images' }, { id: 'sup', label: 'Supervised only' }, { id: 'st', label: 'Self-training' }, { id: 'ls', label: 'Label spreading' }, { id: 'gst', label: 'Gain, self-training' }, { id: 'gls', label: 'Gain, label spreading' }, { id: 'win', label: 'Better than supervised in' }, { id: 'all', label: 'All 1,257 labels (supervised)' }, { id: 'set', label: 'Selected setting, 50 labels' }]);
  UI.note(rp, 'Pinned class numbers: scikit-learn 1.9.1, mean of 30 random draws. Nothing on this page is refitted.');

  /* ---------- state changes ---------- */
  function setI(i, fromSlider) { st.i = i; if (!fromSlider) lS.set(i); render(); }
  function setSetting(k) { st.setting = k; setSeg.set(k); render(); }

  /* ---------- drawing ---------- */
  const xfmt = (v) => (Number.isInteger(v) && PER[v] != null ? String(10 * PER[v]) : '');
  const ticks = PER.map((_, i) => i);
  function drawCurves(p, mode) {
    const c = p.col; p.xlim = [-0.35, PER.length - 0.65]; const acc = mode === 'acc';
    let y0 = Infinity, y1 = -Infinity; D.rows.forEach((r) => METHODS.forEach((m) => { const v = r[m.field].mean, s = r[m.field].sd; if (acc) { y0 = Math.min(y0, v - s); y1 = Math.max(y1, v + s); } else if (m.gain) { y0 = Math.min(y0, r[m.gain]); y1 = Math.max(y1, r[m.gain]); } }));
    p.ylim = acc ? [Math.max(0, Math.floor((y0 - 0.02) * 20) / 20), Math.min(1, Math.ceil((Math.max(y1, D.all) + 0.01) * 20) / 20)] : [Math.floor(y0 - 1), Math.ceil(y1 + 1)]; p._layout();
    p.axes({ xlabel: 'labelled images (all ten digits together)', ylabel: acc ? 'test accuracy' : 'gain (points)', xticks: ticks, xfmt, yfmt: acc ? (v) => Math.round(v * 100) + '%' : (v) => (v > 0 ? '+' : '') + SSL.f(v, 0) });
    p.clip(() => {
      if (acc) p.seg(p.vx[0], D.all, p.vx[1], D.all, { color: c.muted, w: 1.6, dash: [6, 4] }); else p.seg(p.vx[0], 0, p.vx[1], 0, { color: c.muted, w: 1.6, dash: [2, 4] });
      p.seg(st.i, p.vy[0], st.i, p.vy[1], { color: c.accent, w: 1.6, dash: [3, 3] });
    });
    if (acc) p.text(p.vx[0], D.all, 'all labels ' + pct(D.all), { align: 'left', dx: 6, dy: -9, size: 12, color: c.ink2, halo: true });
    METHODS.forEach((m) => {
      if (!acc && !m.gain) return; const s = UI.cls(m.k), pts = D.rows.map((r, i) => [i, acc ? r[m.field].mean : r[m.gain], acc ? r[m.field].sd : 0]);
      if (acc) p.poly(pts.map((q) => [q[0], q[1] + q[2]]).concat(pts.slice().reverse().map((q) => [q[0], q[1] - q[2]])), { fill: s.color, alpha: 0.14 });
      p.line(pts, { color: s.color, w: 2.4 }); pts.forEach((q, i) => p.dot(q[0], q[1], { shape: s.shape, fill: s.color, r: i === st.i ? 7 : 4.2, lw: i === st.i ? 2 : 1.5 }));
    });
    const a = at(st.i); p.text(st.i, p.vy[1], SSL.n(a.labels) + ' labels', { align: 'center', dy: 10, size: 12, weight: 700, color: c.ink, halo: true });
  }
  accCard.plot.draw = (p) => drawCurves(p, 'acc'); gainCard.plot.draw = (p) => drawCurves(p, 'gain');
  setPlot.plot.draw = (p) => {
    const c = p.col, n = SETTINGS.length; p.xlim = [0.82, 0.98]; p.ylim = [-0.7, n - 0.3]; p._layout();
    p.axes({ xlabel: 'test accuracy at 50 labels', xticks: [0.84, 0.88, 0.92, 0.96], xfmt: (v) => Math.round(v * 100) + '%', yticks: [], grid: true });
    p.clip(() => { p.seg(D.main.supervised.mean, p.vy[0], D.main.supervised.mean, p.vy[1], { color: UI.cls(0).color, w: 1.8, dash: [6, 4] }); p.seg(D.all, p.vy[0], D.all, p.vy[1], { color: c.muted, w: 1.6, dash: [2, 4] }); });
    D.sweep.forEach((s, j) => {
      const y = n - 1 - j, sel = s.key === st.setting, g = UI.cls(2), lab = j === 0 ? 'class setting' : SETTINGS[j].label;
      if (sel) p.rect(p.vx[0], y - 0.45, p.vx[1], y + 0.45, { fill: c.accent, alpha: 0.12 });
      p.line([[s.mean - s.sd, y], [s.mean + s.sd, y]], { color: g.color, w: sel ? 3.4 : 2.2 });
      p.dot(s.mean, y, { shape: g.shape, fill: g.color, r: sel ? 7.5 : 5, lw: sel ? 2.2 : 1.5 });
      p.text(p.vx[0], y, lab, { px: false, align: 'right', dx: -8, size: 12, weight: sel ? 700 : 500, color: sel ? c.ink : c.ink2 });
      p.text(s.mean, y, pct(s.mean), { dy: -13, align: 'center', size: 11.5, weight: sel ? 700 : 500, color: c.ink, halo: true });
    });
    setPlot.plot.setLabel('Label spreading accuracy at 50 labels: ' + D.sweep.map((s) => s.label + ' ' + pct(s.mean)).join(', ') + '. Selected: ' + settingAt50(st.setting).label + '.');
  };
  window.addEventListener('themechange', () => render());

  /* ---------- the rest of the screen ---------- */
  function render() {
    const a = at(st.i), S = settingAt50(st.setting), isClass = st.setting === 'class', ref = D.all;
    tTitle.innerHTML = '<b>' + SSL.n(a.labels) + ' labelled images</b> (' + a.perClass + ' per digit, ' + SSL.pct(a.share, 1) + ' of the 1,257-image pool); the other ' + SSL.n(D.poolN - a.labels) + ' are unlabelled. ' + SSL.NOTE_DIGITS;
    const row = (m) => { const v = a.m[m.key], isSup = m.key === 'sup', g = v.gain; return [{ html: named(m), strong: true }, { html: pct(v.mean) + '<small>sd ' + sdp(v.sd) + ' points</small>' }, isSup ? { text: 'reference' } : { text: sgn(g) + ' points', cls: g > 0.005 ? 'good' : g < -0.005 ? 'bad' : '' }, { text: SSL.f(a.vsAll[m.key], 1) + ' points', cls: a.vsAll[m.key] >= 0 ? 'good' : '' }]; };
    const rows = METHODS.map(row);
    rows.push([{ text: 'All 1,257 labels (supervised)' }, { html: pct(ref) + '<small>one fit, no draw</small>' }, { text: '' }, { text: '0.0 points' }]);
    if (!isClass) rows.splice(3, 0, [{ html: '<span class="scd-sw">' + swatch(METHODS[2]) + '<span>Label spreading, ' + S.label + '</span></span>', strong: true }, { html: pct(S.mean) + '<small>sd ' + sdp(S.sd) + ' points, 50 labels only</small>' }, { text: sgn(S.gain) + ' points', cls: S.gain > 0.005 ? 'good' : 'bad' }, { text: SSL.f(100 * (S.mean - ref), 1) + ' points', cls: S.mean >= ref ? 'good' : '' }]);
    tbl.set(['Method', { html: 'Test accuracy<small>mean of 30 draws</small>' }, { html: 'Gain over supervised<small>points</small>' }, { html: 'Against the all-labels line<small>points</small>' }], rows);
    Array.from(tbl.el.querySelectorAll('tbody tr')).forEach((tr, i) => { if (i === rows.length - 1) tr.classList.add('scd-ref'); if (!isClass && i === 3) tr.classList.add('scd-sel'); });
    const lsPass = a.m.ls.mean > ref, ls = a.m.ls, st_ = a.m.st;
    tNote.innerHTML = (a.wins ? '<b>Better than the supervised model in ' + a.wins.st + ' of ' + a.wins.of + ' draws (self-training) and ' + a.wins.ls + ' of ' + a.wins.of + ' (label spreading).</b> ' : 'Draw-by-draw win counts were measured at 50 labels only. ')
      + (st_.gain < 0 ? 'Here self-training is <b>below</b> the supervised model (' + sgn(st_.gain) + ' points): with one image per digit the first model is weak. In a fresh run of this page\'s code (30 draws, not the class numbers) only 62.4% of its pseudo-labels were right at 10 labels (between 34.6% and 78.9%), against 93.6% at 50 labels. ' : 'Self-training gains ' + sgn(st_.gain) + ' points. ')
      + 'Label spreading ' + (ls.gain > 0 ? 'gains ' : 'changes ') + sgn(ls.gain) + ' points. The sd of label spreading across draws is ' + sdp(ls.sd) + ' points' + (ls.sd * 100 > Math.abs(st_.gain) ? ', larger than the self-training gain: one draw can hide it.' : '.')
      + (lsPass ? ' <b>Label spreading is above the all-labels line</b> (' + pct(ls.mean) + ' against ' + pct(ref) + '): that line is a logistic regression, and a graph method on the same images is a different model, so the comparison mixes the method with the model.' : '');
    RD.set('lab', SSL.n(a.labels) + ' (' + a.perClass + ' per digit)'); RD.set('sup', pct(a.m.sup.mean) + ' (sd ' + sdp(a.m.sup.sd) + ')'); RD.set('st', pct(st_.mean) + ' (sd ' + sdp(st_.sd) + ')'); RD.set('ls', pct(ls.mean) + ' (sd ' + sdp(ls.sd) + ')');
    RD.set('gst', sgn(st_.gain) + ' points', st_.gain > 0.005 ? 'good' : st_.gain < -0.005 ? 'bad' : ''); RD.set('gls', sgn(ls.gain) + ' points', ls.gain > 0.005 ? 'good' : ls.gain < -0.005 ? 'bad' : '');
    RD.set('win', a.wins ? a.wins.st + ' and ' + a.wins.ls + ' of ' + a.wins.of + ' draws' : 'not counted at this size'); RD.set('all', pct(ref)); RD.set('set', isClass ? 'class setting ' + pct(D.sweep[0].mean) : S.label + ' ' + pct(S.mean));
    const best = D.sweep.reduce((u, v) => (v.mean > u.mean ? v : u)), allBeat = D.sweep.every((q) => q.mean > D.main.supervised.mean);
    setNote.innerHTML = '<b>' + S.label + ':</b> ' + pct(S.mean) + ' (sd ' + sdp(S.sd) + '), which is ' + sgn(S.gain) + ' points over the supervised model' + (isClass ? '' : ' and ' + sgn(S.vsClass) + ' points against the class setting') + '. Across the seven settings the means run from ' + pct(Math.min.apply(null, D.sweep.map((q) => q.mean))) + ' to ' + pct(Math.max.apply(null, D.sweep.map((q) => q.mean))) + (allBeat ? ': every one beats the supervised ' + pct(D.main.supervised.mean) : '') + ', and the best one (' + best.label + ') is ' + SSL.f(Math.abs(100 * (best.mean - D.sweep[0].mean)), 1) + ' points ' + (best.mean >= D.sweep[0].mean ? 'above' : 'below') + ' the class setting. The class setting was <b>picked after looking at the test set</b>, so treat its edge as optimistic.';
    accCard.plot.setLabel('Test accuracy against labels. At ' + a.labels + ' labels: supervised ' + pct(a.m.sup.mean) + ', self-training ' + pct(st_.mean) + ', label spreading ' + pct(ls.mean) + '; all labels ' + pct(ref) + '.');
    gainCard.plot.setLabel('Gain over supervised at ' + a.labels + ' labels: self-training ' + sgn(st_.gain) + ' points, label spreading ' + sgn(ls.gain) + ' points.');
    Object.keys(BT).forEach((k, i) => BT[k].setAttribute('aria-pressed', i === st.i ? 'true' : 'false'));
    accCard.plot.redraw(); gainCard.plot.redraw(); setPlot.plot.redraw();
  }
  render();
})();
