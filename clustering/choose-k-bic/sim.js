/* Choosing K with BIC and AIC on the real customers: four covariance types, the reg_covar collapse trap, the elbow rule,
 * the "frequency = 1 spike" detector, and K-means inertia and silhouette beside them. */
(function () {
  'use strict';
  const { stage, side } = UI.shell('clustering/choose-k-bic');
  const h = UI.h;

  /* DATA-BEGIN: no UI in this block, so the same code can be run in Node to check the claims made in the lesson */
  const TYPES = ['spherical', 'diag', 'tied', 'full'], KALL = 12, FREQ = 1, ELBOW = 0.01, COLLAPSED = 1e-3;
  const NAMES = { spherical: 'Spherical', diag: 'Diagonal', tied: 'Tied', full: 'Full' };
  /** the table printed in class (scikit-learn, 10 starts, seed 1, reg_covar = 0.01), K = 1 to 8 */
  const CLASS_RUN = {
    full: [40134, 37155, 36666, 36249, 34270, 34168, 34159, 34098], diag: [49875, 42917, 39773, 38298, 35654, 35096, 34779, 34522],
    tied: [40134, 39438, 39148, 38599, 38597, 38143, 37759, 37681], spherical: [49857, 43700, 41646, 40739, 39673, 39263, 38536, 38206] };
  const RET = ML.retailLogStd(), Z = RET.Z, N = Z.length, ZMIN = Math.min.apply(null, Z.map((r) => r[FREQ]));
  /** typical number of orders for a standardised log-frequency value z */
  const ordersAt = (z) => Math.expm1(z * RET.sd[FREQ] + RET.mean[FREQ]);
  /** keep only what the page needs from a fitted model (the responsibilities of 5,852 customers are heavy) and add the detectors */
  function summarise(m, reg) {
    const comps = m.means.map((mu, k) => {
      const ev = ML.eigSym(m.covs[k]).values, vf = m.covs[k][FREQ][FREQ];
      return { w: m.weights[k], mf: mu[FREQ], orders: ordersAt(mu[FREQ]), vf, minEig: ev[ev.length - 1],
        spike: Math.abs(mu[FREQ] - ZMIN) < 0.05 && vf <= reg * 1.05 + 1e-9, collapsed: ev[ev.length - 1] < COLLAPSED };
    });
    const lo = comps.reduce((a, c) => (c.minEig < a.minEig ? c : a), comps[0]), minW = Math.min.apply(null, comps.map((c) => c.w));
    return { K: m.K, cov: m.cov, bic: m.bic, aic: m.aic, loglik: m.loglik, meanLL: m.meanLoglik, nParams: m.nParams, comps,
      spikes: comps.filter((c) => c.spike).length, collapsed: comps.filter((c) => c.collapsed).length, minEig: lo.minEig, minEigW: lo.w, minW, nIter: m.nIter };
  }
  /** drop in BIC when going from K - 1 to K, as a fraction of the BIC we had before adding the component (positive = better) */
  const dropFrac = (prev, cur) => (prev - cur) / prev;
  /** "the largest K whose drop from K - 1 is above 1%": bic[k] is the BIC at K = k + 1 (null if missing) */
  function elbowK(bic) { let e = null; for (let k = 1; k < bic.length; k++) { if (bic[k] == null || bic[k - 1] == null) return e; if (dropFrac(bic[k - 1], bic[k]) > ELBOW) e = k + 1; } return e; }
  /* DATA-END */

  /* ---------- state ---------- */
  const on = { spherical: true, diag: true, tied: true, full: true };
  let reg = 1e-2, nInit = 5, seed = 1, kmax = 8, showAIC = false, selType = 'full', selK = 5, cache = {}, km = null, job = null, gen = 0, lastCount = -1, sweepMs = null, sweepFits = 0, t0 = 0;
  const ckey = (t, k) => [reg, nInit, seed, t, k].join('|');
  const fit = (t, k) => { const c = cache[ckey(t, k)]; return c && !c.failed ? c : null; };
  const failed = (t, k) => { const c = cache[ckey(t, k)]; return !!(c && c.failed); };
  const shown = () => TYPES.filter((t) => on[t]);
  const tstyle = (t) => UI.cls(TYPES.indexOf(t));
  const ntxt = (v) => (v < 0 ? '−' : '') + CLU.n(Math.abs(v));
  const regTxt = (v) => (v === 1e-2 ? '0.01' : v === 1e-6 ? '0.000001' : String(v));
  const bicArr = (t) => { const a = []; for (let k = 1; k <= kmax; k++) { const m = fit(t, k); a.push(m ? m.bic : null); } return a; };
  const sel = () => fit(selType, selK);

  /** time-sliced job (same as EVU.job, which is not loaded on this page): the generator yields the fraction done */
  function runJob(g, o) {
    let frac = 0;
    const a = UI.animate((ms) => { const t1 = performance.now(); do { const r = g.next(); if (r.done) { frac = 1; return false; } frac = r.value; } while (performance.now() - t1 < ms); return true; },
      (more) => { if (o.progress) o.progress.set(more ? frac : 1); if (o.frame) o.frame(more, frac); }, { budget: 12, done: o.done });
    a.start(); return a;
  }
  const css = h('style', { text: '.ckb .pick{font:inherit;color:var(--ink);background:none;border:0;padding:2px 4px;cursor:pointer;border-radius:6px;text-align:right;font-variant-numeric:tabular-nums}.ckb .pick:hover{background:var(--mid)}.ckb .pick:focus-visible{outline:3px solid var(--focus)}.ckb tr.cur td{background:var(--mid)}.ckb td small{display:block;color:var(--muted);font-size:11.5px;font-weight:500}.ckb td small.big{color:var(--ink);font-weight:700}.ckb td.best .pick{color:var(--good);font-weight:700}.ckb .alert{border-left:4px solid var(--bad);background:var(--surface);padding:8px 12px;border-radius:0 8px 8px 0;color:var(--ink2)}.ckb .alert b.t{color:var(--bad)}.ckb .okbox{border-left:4px solid var(--good);background:var(--surface);padding:8px 12px;border-radius:0 8px 8px 0}.ckb .tablewrap table{min-width:440px}.ckb details{margin-top:8px;font-size:14px}.ckb summary{cursor:pointer;font-weight:600}' });
  document.head.append(css); stage.classList.add('ckb'); side.classList.add('ckb');

  /* ---------- predict first ---------- */
  const box = UI.predict(side, { title: 'Predict first', q: 'You fit Gaussian mixtures with K = 1 to 8 on the 5,852 customers, with four covariance types, and plot BIC against K. <b>Which type wins, and where does the improvement stop being worth it?</b>',
    options: ['Full covariance; the big gain stops at K = 5', 'Diagonal; the big gain stops at K = 3', 'Spherical; BIC keeps falling, so take K = 8', 'Tied; the big gain stops at K = 2'], answer: 0,
    reveal: 'Press a button to see the answer.',
    onReveal() { selType = 'full'; selK = 5; syncControls(); box.querySelector('.reveal').innerHTML = revealText(); refresh(); } });
  function revealText() {
    const full = bicArr('full'), e = elbowK(full), base = '<b>Full covariance, and the big gain stops at K = 5.</b> The customers\' log-orders and log-spend move together (correlation 0.85), and only a full covariance can draw that tilt. ';
    if (!full.length || full.some((v) => v == null) || kmax < 8) return base + 'The sweep is still running, or K stops below 8; the plot and table fill in as the fits finish.';
    const d = [1, 2, 3, 4, 5, 6, 7].map((k) => dropFrac(full[k - 1], full[k]));
    const wins = []; for (let k = 1; k <= kmax; k++) { const vals = shown().map((t) => ({ t, v: bicArr(t)[k - 1] })).filter((o) => o.v != null).sort((a, b) => a.v - b.v); if (vals.length && vals[0].t === 'full') wins.push(k); }
    return base + 'In this sweep the drop in BIC from K = 4 to 5 is <b>' + CLU.pct(d[3], 1) + '</b> of the BIC before, and then only ' + [4, 5, 6].map((i) => CLU.pct(d[i], 1)).join(', ') + '. The rule "largest K whose drop is above 1%" gives <b>K = ' + e + '</b>. Full is the lowest curve at K = ' + wins.join(', ') + '. But BIC does not stop: read the notes under the plot before you trust "the minimum".';
  }

  /* ---------- controls ---------- */
  const c1 = UI.panel(side, 'Which fits to compute');
  const checks = {}; TYPES.slice().reverse().forEach((t) => { checks[t] = UI.check(c1, { label: NAMES[t] + ' covariance', value: true, onChange(v) { on[t] = v; if (!shown().length) { on.full = true; checks.full.set(true); } if (!on[selType]) { selType = shown()[shown().length - 1]; } syncControls(); recompute(); } }); });
  const regSeg = UI.seg(c1, { label: 'reg_covar (the floor added to every variance)', value: String(reg), options: [{ value: '0.01', label: '0.01 (class)' }, { value: '0.000001', label: '0.000001 (default)' }], onChange(v) { reg = +v; recompute(); } });
  const nS = UI.slider(c1, { label: 'Starts per fit (n_init)', min: 1, max: 10, step: 1, value: nInit, fmt: (v) => String(Math.round(v)), help: 'The best of n_init fits is kept. The class run used 10.', onInput: UI.debounce((v) => { nInit = Math.round(v); recompute(); }, 250) });
  const kmSeg = UI.seg(c1, { label: 'Largest K', value: '8', options: [{ value: '8', label: 'K up to 8' }, { value: '12', label: 'K up to 12' }], onChange(v) { kmax = +v; if (selK > kmax) selK = kmax; syncControls(); recompute(); } });
  UI.check(c1, { label: 'Show AIC (dashed lines)', value: false, onChange(v) { showAIC = v; refresh(); } });
  const bt = UI.buttons(c1, [{ id: 'seed', label: 'Another random start', primary: true, title: 'Re-run every fit from other random starting points', onClick() { seed++; recompute(); } },
    { id: 'collapse', label: 'Show the collapse', title: 'reg_covar 0.000001, K up to 8, full covariance at K = 8', onClick() { reg = 1e-6; regSeg.set('0.000001'); nInit = 5; nS.set(5); kmax = 8; kmSeg.set('8'); selType = 'full'; selK = 8; on.full = true; checks.full.set(true); syncControls(); recompute(); } },
    { id: 'careful', label: 'Back to the class settings', onClick() { reg = 1e-2; regSeg.set('0.01'); nInit = 5; nS.set(5); seed = 1; selType = 'full'; selK = 5; syncControls(); recompute(); } }]);
  const timeNote = UI.note(c1, '');
  const pg = UI.progress(c1);
  const c2 = UI.panel(side, 'The fit you inspect');
  const selSeg = UI.seg(c2, { label: 'Covariance type', value: selType, options: TYPES.slice().reverse().map((t) => ({ value: t, label: NAMES[t] })), onChange(v) { selType = v; if (!on[v]) { on[v] = true; checks[v].set(true); recompute(); } refresh(); } });
  const selKS = UI.slider(c2, { label: 'Number of components K', min: 1, max: KALL, step: 1, value: selK, fmt: (v) => String(Math.round(v)), onInput(v) { selK = Math.min(Math.round(v), kmax); refresh(); } });
  const R = UI.read(c2, [{ id: 'what', label: 'Fit shown' }, { id: 'bic', label: 'BIC' }, { id: 'aic', label: 'AIC' }, { id: 'ml', label: 'Mean log-likelihood per customer' }, { id: 'np', label: 'Free parameters' },
    { id: 'spike', label: 'Components on the frequency = 1 spike', title: 'mean log-orders at the minimum and a variance in that direction at the reg_covar floor' }, { id: 'minv', label: 'Smallest variance (eigenvalue) of any component' }, { id: 'minvw', label: 'Weight of that component' }, { id: 'minw', label: 'Smallest weight of any component' }, { id: 'coll', label: 'Collapsed components (variance below 0.001)' }]);
  function syncControls() { selSeg.set(selType); selKS.set(selK); selKS.setRange(1, kmax); }

  /* ---------- the BIC plot ---------- */
  const P = UI.plotCard(stage, 'BIC against the number of components', { aspectFn: (w) => (w < 520 ? 1.15 : 1.75), margin: { l: 70, r: 14, t: 12, b: 42 }, hover: true, label: 'BIC against the number of components for four covariance types' },
    'Each marker is one fit of K components to the 5,852 customers (log, then standardised: recency, orders and spend). Click a marker to inspect that fit. Lower is better. The vertical dotted line is where the rule "largest K whose drop is above 1%" lands for the type you inspect.');
  const legendBox = h('div'); P.card.append(legendBox);
  const honest = h('p', { class: 'note callout', html: '<b>Read this before you trust the minimum.</b> These are local optima: press <i>Another random start</i> and BIC differences of a few hundred at K = 6 or more move around (the diagonal curve most of all). BIC also keeps falling slowly after the elbow. Over 27% of customers have exactly one order, which is a <b>spike</b> of identical values. A component can sit on that spike and score a very high density. That happens at K = 5 (one spike component) and again at K = 9 (two). So choose the elbow, then check the segments make business sense.' });
  P.card.append(honest);
  P.plot.draw = (p) => {
    const col = p.col, ts = shown(); let lo = Infinity, hi = -Infinity;
    ts.forEach((t) => { for (let k = 1; k <= kmax; k++) { const m = fit(t, k); if (m) { lo = Math.min(lo, m.bic, showAIC ? m.aic : Infinity); hi = Math.max(hi, m.bic, showAIC ? m.aic : -Infinity); } } });
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    const pad = (hi - lo) * 0.08 || 1; p.xlim = [0.5, kmax + 0.5]; p.ylim = [lo - pad, hi + pad]; p._layout();
    p.axes({ xticks: Array.from({ length: kmax }, (_, i) => i + 1), xlabel: 'Number of components K', ylabel: 'BIC', yfmt: (v) => ntxt(v), xfmt: (v) => String(v) });
    const anyCollapsed = (t) => { for (let k = 1; k <= kmax; k++) { const m = fit(t, k); if (m && m.collapsed) return true; } return false; };
    const eb = anyCollapsed(selType) ? null : elbowK(bicArr(selType)); if (eb) { p.seg(eb, p.vy[0], eb, p.vy[1], { color: col.good, w: 2, dash: [2, 5] }); p.text(eb, p.vy[1], 'elbow rule: K = ' + eb, { dy: 12, align: 'center', size: 11.5, weight: 700, color: col.good, halo: true }); }
    ts.forEach((t) => {
      const st = tstyle(t), pts = [], pa = []; for (let k = 1; k <= kmax; k++) { const m = fit(t, k); if (m) { pts.push([k, m.bic]); pa.push([k, m.aic]); } }
      if (showAIC) p.line(pa, { color: st.color, w: 1.6, dash: [6, 5], alpha: 0.75 });
      p.line(pts, { color: st.color, w: t === selType ? 3.2 : 1.8, alpha: t === selType ? 1 : 0.8 });
      pts.forEach((q) => p.dot(q[0], q[1], { fill: st.color, shape: st.shape, r: t === selType ? 6 : 4.5, alpha: 0.95 }));
    });
    const cur = sel(); if (cur && on[selType] && selK <= kmax) p.ring(selK, cur.bic, 11, { color: col.ink, w: 2 });
    p.setLabel('BIC against K for ' + ts.map((t) => NAMES[t].toLowerCase()).join(', ') + ' covariance. Selected: ' + NAMES[selType] + ', K = ' + selK + (cur ? ', BIC ' + ntxt(cur.bic) : '') + (eb ? '. Elbow rule gives K = ' + eb : ''));
  };
  P.plot.on('hover', (e) => {
    const k = Math.round(e.x); if (k < 1 || k > kmax) return UI.tip.hide();
    UI.tip.show('<b>K = ' + k + '</b><br>' + shown().map((t) => { const m = fit(t, k); return NAMES[t] + ': ' + (m ? ntxt(m.bic) + (showAIC ? ' (AIC ' + ntxt(m.aic) + ')' : '') : '…'); }).join('<br>'), e.cx, e.cy);
  });
  P.plot.on('down', (e) => {
    const k = Math.round(e.x); if (k < 1 || k > kmax) return false; let best = null, bd = 1e9;
    shown().forEach((t) => { const m = fit(t, k); if (m) { const d = Math.abs(P.plot.Y(m.bic) - e.py); if (d < bd) { bd = d; best = t; } } });
    selK = k; if (best && bd < 40) selType = best; syncControls(); refresh();
  });
  P.plot.canvas.tabIndex = 0; P.plot.canvas.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0; if (d) { ev.preventDefault(); selK = UI.clamp(selK + d, 1, kmax); syncControls(); refresh(); } });

  /* ---------- the drop table ---------- */
  const D = UI.panel(stage, 'How much does each extra component buy? The drop in BIC');
  const dhead = h('thead'), dbody = h('tbody'), dfoot = h('tfoot');
  D.append(h('div', { class: 'tablewrap' }, h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'BIC for every K and covariance type, with the drop from the previous K as a percentage of the previous BIC' }), dhead, dbody, dfoot)));
  UI.note(D, 'Under each BIC is the <b>drop</b> from the row above, as a percent of the BIC you had before adding the component (a bold percent is above 1%; a + sign means BIC went <i>up</i>). Green is the lowest BIC in that row. The last column counts the components of the type you inspect that sit on the frequency = 1 spike.');
  const dnote = UI.note(D, '', 'callout');

  /* ---------- the selected fit: is it healthy? ---------- */
  const H = UI.panel(stage, 'Is the selected fit healthy? Its components');
  const alertBox = h('div', { role: 'status' }); H.append(alertBox);
  const chead = h('thead'), cbody = h('tbody');
  chead.append(h('tr', null, ['Component', 'Weight', 'Typical orders', 'Variance of log-orders', 'Smallest variance in any direction', 'Note'].map((s) => h('th', { scope: 'col', text: s }))));
  H.append(h('div', { class: 'tablewrap' }, h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'Components of the selected fit' }), chead, cbody)));
  UI.note(H, '"Typical orders" is the number of orders at the component\'s mean (undoing the log and the scaling). Variances are in standardised units, so the floor reg_covar shows up as exactly that number.');

  /* ---------- K-means beside it ---------- */
  const row = h('div', { class: 'row' }); stage.append(row);
  const KI = UI.plotCard(row, 'K-means inertia', { aspectFn: (w) => (w < 400 ? 1.2 : 1.45), margin: { l: 60, r: 12, t: 12, b: 40 }, hover: true, label: 'K-means inertia against K' }, 'Inertia is the within-cluster sum of squares. It only ever goes down as K grows, with no sharp elbow.');
  const KS = UI.plotCard(row, 'K-means silhouette', { aspectFn: (w) => (w < 400 ? 1.2 : 1.45), margin: { l: 50, r: 12, t: 12, b: 40 }, hover: true, label: 'K-means silhouette against K' }, 'Silhouette: higher means tighter and better separated clusters (Session 9 covers it). It peaks at K = 2, which has little to do with the five segments.');
  const kmNote = UI.note(stage, '', 'callout');
  function kmDraw(p, vals, k0, label, fmtY, best) {
    const col = p.col, ks = vals.map((v, i) => i + k0).filter((k, i) => vals[i] != null), vv = vals.filter((v) => v != null);
    if (!vv.length) { p.xlim = [0.5, 8.5]; p.ylim = [0, 1]; p._layout(); p.axes({ xlabel: 'K', ylabel: label }); p.text(4.5, 0.5, 'computing…', { align: 'center', size: 14 }); return; }
    const lo = Math.min.apply(null, vv), hi = Math.max.apply(null, vv), pad = (hi - lo) * 0.1 || 1;
    p.xlim = [0.5, 8.5]; p.ylim = [Math.max(0, lo - pad), hi + pad]; p._layout(); p.axes({ xticks: [1, 2, 3, 4, 5, 6, 7, 8], xlabel: 'Number of clusters K', ylabel: label, yfmt: fmtY, xfmt: (v) => String(v) });
    p.seg(Math.min(selK, 8), p.vy[0], Math.min(selK, 8), p.vy[1], { color: col.axis, w: 1.6, dash: [5, 5] });
    p.line(ks.map((k) => [k, vals[k - k0]]), { color: col.c[4], w: 2.6 });
    ks.forEach((k) => p.dot(k, vals[k - k0], { fill: col.c[4], shape: 'square', r: k === best ? 7 : 4.5, stroke: k === best ? col.ink : col.surface, lw: k === best ? 2 : 1.5 }));
  }
  KI.plot.draw = (p) => { kmDraw(p, km ? km.inertia : [], 1, 'inertia', (v) => ntxt(v), null); p.setLabel('K-means inertia against K: ' + (km ? km.inertia.map((v, i) => 'K ' + (i + 1) + ' ' + ntxt(v)).join(', ') : 'computing')); };
  KS.plot.draw = (p) => { const bi = km ? km.sil.indexOf(Math.max.apply(null, km.sil.filter((v) => v != null))) + 1 : null; kmDraw(p, km ? km.sil : [], 1, 'silhouette', (v) => v.toFixed(2), bi); p.setLabel('K-means silhouette against K: ' + (km ? km.sil.map((v, i) => (v == null ? '' : 'K ' + (i + 1) + ' ' + v.toFixed(3))).filter(Boolean).join(', ') : 'computing')); };
  KI.plot.on('hover', (e) => { const k = Math.round(e.x); if (!km || k < 1 || k > 8) return UI.tip.hide(); UI.tip.show('<b>K = ' + k + '</b><br>inertia ' + ntxt(km.inertia[k - 1]), e.cx, e.cy); });
  KS.plot.on('hover', (e) => { const k = Math.round(e.x); if (!km || k < 2 || k > 8) return UI.tip.hide(); UI.tip.show('<b>K = ' + k + '</b><br>silhouette ' + km.sil[k - 1].toFixed(3), e.cx, e.cy); });

  /* ---------- the class run, for comparison ---------- */
  const det = h('details', null, h('summary', { text: 'Compare with the table printed in class (scikit-learn, 10 starts, reg_covar 0.01)' }));
  const ctb = h('tbody'); const cth = h('thead'); cth.append(h('tr', null, ['Type'].concat([1, 2, 3, 4, 5, 6, 7, 8].map((k) => 'K = ' + k)).map((s) => h('th', { scope: 'col', text: s }))));
  TYPES.slice().reverse().forEach((t) => ctb.append(h('tr', null, h('td', { text: NAMES[t] }), CLASS_RUN[t].map((v) => h('td', { text: ntxt(v) })))));
  det.append(h('div', { class: 'tablewrap' }, h('table', { class: 't compact' }, cth, ctb)), h('p', { class: 'note', html: 'Your fits use another random number generator and other starts, so they land on slightly different local optima: full covariance within a few tens, diagonal sometimes by far more (the class diagonal fit at K = 4 is a poor local optimum; this page usually finds about 36,470). With reg_covar 0.000001 the class run printed 19,956 at K = 4 and 4,383 at K = 8.' }));
  stage.append(det);

  /* ---------- drawing the DOM parts ---------- */
  function refresh() {
    const ts = shown(), cur = sel();
    legendBox.textContent = ''; UI.legend(legendBox, ts.map((t) => ({ label: NAMES[t], color: tstyle(t).color, shape: tstyle(t).shape })).concat([{ label: 'elbow rule', color: UI.colors().good, shape: 'dash' }]).concat(showAIC ? [{ label: 'dashed: AIC', color: UI.colors().ink2, shape: 'dash' }] : []));
    R.set('what', NAMES[selType] + ', K = ' + selK + (reg === 1e-6 ? ', reg_covar 0.000001' : ''));
    if (cur) {
      R.set('bic', ntxt(cur.bic)); R.set('aic', ntxt(cur.aic)); R.set('ml', CLU.f(cur.meanLL, 4)); R.set('np', String(cur.nParams));
      R.set('spike', String(cur.spikes), cur.spikes ? 'warn' : ''); R.set('minv', UI.sci(cur.minEig), cur.minEig < COLLAPSED ? 'bad' : ''); R.set('minvw', CLU.pct(cur.minEigW, 1)); R.set('minw', CLU.pct(cur.minW, 1));
      R.set('coll', String(cur.collapsed), cur.collapsed ? 'bad' : 'good');
    } else { ['bic', 'aic', 'ml', 'np', 'spike', 'minv', 'minvw', 'minw', 'coll'].forEach((id) => R.set(id, failed(selType, selK) ? 'failed' : '…')); }
    drawDrops(); drawComponents(cur); drawKm();
    timeNote.textContent = sweepMs != null ? 'Last sweep: ' + sweepFits + ' new fits in ' + (sweepMs / 1000).toFixed(1) + ' s. Fits you already have are kept.' : 'Fitting… a sweep of 4 types and K up to 8 with 5 starts takes about 4 s.';
    P.plot.redraw(); KI.plot.redraw(); KS.plot.redraw();
  }
  function drawDrops() {
    const ts = shown(); dhead.textContent = ''; dbody.textContent = ''; dfoot.textContent = '';
    dhead.append(h('tr', null, [h('th', { scope: 'col', text: 'K' })].concat(ts.map((t) => h('th', { scope: 'col', text: NAMES[t] }))).concat([h('th', { scope: 'col', text: 'Spike components (' + NAMES[selType].toLowerCase() + ')' })])));
    const arr = {}; ts.forEach((t) => { arr[t] = bicArr(t); });
    for (let k = 1; k <= kmax; k++) {
      const vals = ts.map((t) => arr[t][k - 1]), known = vals.filter((v) => v != null), mn = known.length ? Math.min.apply(null, known) : null, cells = [h('td', null, h('b', { text: String(k) }))];
      ts.forEach((t) => {
        const v = arr[t][k - 1], pv = k > 1 ? arr[t][k - 2] : null, bad = failed(t, k); let small = null;
        if (v != null && pv != null) { const d = dropFrac(pv, v); small = h('small', { class: d > ELBOW ? 'big' : '', text: (d >= 0 ? '−' : '+') + (Math.abs(d) * 100).toFixed(1) + '%' }); }
        const btn = h('button', { class: 'pick', type: 'button', 'aria-label': NAMES[t] + ', K = ' + k + (v != null ? ', BIC ' + ntxt(v) : ''), onclick() { selType = t; selK = k; syncControls(); refresh(); } }, v != null ? ntxt(v) : bad ? 'failed' : '…');
        cells.push(h('td', { class: v != null && mn != null && v - mn < 0.5 ? 'best' : '' }, btn, small));
      });
      const sm = fit(selType, k); cells.push(h('td', { text: sm ? String(sm.spikes) : '…', style: { fontWeight: sm && sm.spikes ? '700' : '500' } }));
      dbody.append(h('tr', { class: k === selK ? 'cur' : '' }, cells));
    }
    const ebs = ts.map((t) => elbowK(arr[t])), mins = ts.map((t) => { let bk = null; arr[t].forEach((v, i) => { if (v != null && (bk == null || v < arr[t][bk - 1])) bk = i + 1; }); return arr[t].some((v) => v == null) ? null : bk; });
    dfoot.append(h('tr', null, [h('th', { scope: 'row', text: 'Elbow rule: largest K with drop above 1%' })].concat(ebs.map((e) => h('td', { text: e ? 'K = ' + e : '…', style: { fontWeight: '700' } }))).concat([h('td')])),
      h('tr', null, [h('th', { scope: 'row', text: 'K with the lowest BIC in this range' })].concat(mins.map((m) => h('td', { text: m ? 'K = ' + m : '…' }))).concat([h('td')])));
    const fi = ts.indexOf('full'), anyColl = ts.some((t) => { for (let k = 1; k <= kmax; k++) { const m = fit(t, k); if (m && m.collapsed) return true; } return false; });
    if (anyColl) dnote.innerHTML = '<b>Some fits have collapsed</b> (reg_covar is ' + regTxt(reg) + '). BIC falls by 45% or even 77% in a single step where a component shrinks onto customers with the same number of orders. The elbow rule and the lowest BIC now point at the wrong K. Switch back to 0.01 and the table returns to normal.';
    else if (fi >= 0 && ebs[fi] && mins[fi]) dnote.innerHTML = 'For full covariance the rule picks <b>K = ' + ebs[fi] + '</b>' + (mins[fi] !== ebs[fi] ? ', but the lowest BIC in K = 1 to ' + kmax + ' is at <b>K = ' + mins[fi] + '</b>' : '') + '. ' + (kmax <= 8 ? 'The drops after K = ' + ebs[fi] + ' are each below 1% of the BIC. Raise "Largest K" to 12 to see what happens next.' : (ebs[fi] > 5 ? 'The rule moved because a second component settled on the spike (the last column goes from 1 to 2). It slices the one-order customers more finely, because a count with many identical values is not Gaussian. Whether that slice is a segment a team can act on is a business question, not a BIC question.' : 'The drops after K = ' + ebs[fi] + ' are each below 1% of the BIC.'));
    else dnote.innerHTML = 'The table fills in as the fits finish.';
  }
  function drawComponents(cur) {
    cbody.textContent = ''; alertBox.textContent = '';
    if (!cur) { alertBox.append(h('p', { class: 'note', text: failed(selType, selK) ? 'Every start of this fit ended with a singular covariance, so there is no model to show. Raise reg_covar or use fewer components.' : 'This fit has not finished yet.' })); return; }
    const order = cur.comps.map((c, i) => i).sort((a, b) => cur.comps[b].w - cur.comps[a].w);
    order.forEach((i, j) => {
      const c = cur.comps[i], note = c.collapsed ? 'collapsed' + (c.spike ? ', on the spike' : '') : c.spike ? 'on the frequency = 1 spike' : '';
      cbody.append(h('tr', { class: c.collapsed ? 'cur' : '' }, h('td', { text: String(j + 1) }), h('td', { text: CLU.pct(c.w, 1) }), h('td', { text: CLU.sig(c.orders) }), h('td', { text: UI.sci(c.vf) }), h('td', { text: UI.sci(c.minEig), style: { fontWeight: c.collapsed ? '700' : '500', color: c.collapsed ? 'var(--bad)' : '' } }), h('td', { text: note, style: { textAlign: 'left', fontWeight: note ? '700' : '500' } })));
    });
    if (cur.collapsed) {
      const ws = cur.comps.filter((c) => c.collapsed).map((c) => CLU.pct(c.w, 1)).join(', ');
      alertBox.append(h('div', { class: 'alert', html: '<b class="t">Collapsed: do not trust this BIC.</b> ' + cur.collapsed + ' component' + (cur.collapsed > 1 ? 's have' : ' has') + ' a variance below 0.001 in some direction (smallest ' + UI.sci(cur.minEig) + '), holding ' + ws + ' of the customers. Those customers share an identical value (exactly one order, or two, or three), so a component can shrink onto them and its density grows without limit. The likelihood explodes and BIC falls to ' + ntxt(cur.bic) + ', far below the careful fits (about 34,000). The model is not better. Use reg_covar 0.01 and always look at the weights and variances.' }));
    } else {
      alertBox.append(h('div', { class: 'okbox', html: '<b>No collapse.</b> Every component has a variance of at least ' + UI.sci(cur.minEig) + ' in every direction' + (cur.spikes ? ', and ' + cur.spikes + ' of them sits on the frequency = 1 spike at the reg_covar floor (' + UI.sci(reg) + '). That is allowed to happen, and it is why BIC drops so much at K = 5; it is the floor that stops it from running away.' : '.') }));
    }
  }
  function drawKm() {
    if (!km) { kmNote.innerHTML = 'Computing K-means…'; return; }
    const bi = km.sil.indexOf(Math.max.apply(null, km.sil.filter((v) => v != null))) + 1;
    kmNote.innerHTML = 'K-means (5 starts per K) on the same features: inertia falls from <b>' + ntxt(km.inertia[0]) + '</b> at K = 1 to <b>' + ntxt(km.inertia[7]) + '</b> at K = 8 with no sharp bend, and the silhouette is highest at <b>K = ' + bi + '</b> (' + km.sil[bi - 1].toFixed(2) + '). Neither curve points at K = 5. BIC does, because it models the shape of the groups.';
  }

  /* ---------- computing ---------- */
  function* kmGen(my) {
    const r = { inertia: [], sil: [null] };
    for (let k = 1; k <= 8; k++) { if (my !== gen) return; const m = ML.kmeans(Z, k, { nInit: 5, seed: 1 }); r.inertia.push(m.inertia); if (k > 1) r.sil.push(ML.silhouette(Z, m.labels)); yield 0.1 * k / 8; }
    km = r;
  }
  function* sweep(my, list) {
    for (let i = 0; i < list.length; i++) {
      const [t, k] = list[i], key = ckey(t, k); let r;
      try { const g = ML.gmmGen(Z, k, { cov: t, regCovar: reg, nInit, seed }); while (!(r = g.next()).done) { if (my !== gen) return; yield 0.1 + 0.9 * (i + r.value) / list.length; } cache[key] = summarise(r.value, reg); }
      catch (e) { if (my !== gen) return; cache[key] = { failed: true, msg: e.message }; }
      yield 0.1 + 0.9 * (i + 1) / list.length;
    }
  }
  function recompute() {
    if (job) job.stop(); const my = ++gen, list = [];
    shown().slice().sort((a, b) => (a === 'full' ? -1 : b === 'full' ? 1 : 0)).forEach((t) => { if (t === selType) list.unshift([t, selK]); });
    const order = shown().slice().sort((a, b) => (a === selType ? -1 : b === selType ? 1 : TYPES.indexOf(b) - TYPES.indexOf(a)));
    order.forEach((t) => { for (let k = 1; k <= kmax; k++) list.push([t, k]); });
    const seen = {}, todo = list.filter((o) => { const id = o[0] + '|' + o[1]; if (seen[id] || cache[ckey(o[0], o[1])]) return false; seen[id] = 1; return true; });
    sweepMs = null; sweepFits = todo.length; t0 = performance.now(); pg.set(0); lastCount = -1; refresh();
    if (!todo.length && km) { pg.set(1); sweepMs = 0; refresh(); return; }
    function* all() { if (!km) yield* kmGen(my); yield* sweep(my, todo); }
    job = runJob(all(), { progress: pg, frame() { const n = Object.keys(cache).length + (km ? 1 : 0); if (n !== lastCount) { lastCount = n; refresh(); } }, done() { if (my === gen) { sweepMs = performance.now() - t0; refresh(); } } });
  }
  window.addEventListener('themechange', refresh);
  syncControls(); recompute();
})();
