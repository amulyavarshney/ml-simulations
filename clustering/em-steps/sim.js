/* The EM algorithm, one step at a time. Mode A: six customers by hand (the class numbers, regCovar 0). Mode B: a 2-D cloud with moving ellipses,
 * a K-means or random start, and ten random starts that show local optima. */
(function () {
  'use strict';

  /* ================= model code (pure; Node loads it too, see the end of this block) ================= */
  const START6 = { mu: [2, 8], sd: [2, 2], pi: [0.5, 0.5] };
  const xsWith = (x6) => [1, 2, 3, x6, 9, 11];
  const col1 = (xs) => xs.map((v) => [v]);
  const model6 = (p) => ML.gmmModel({ weights: p.pi, means: p.mu.map((v) => [v]), covs: p.sd.map((s) => [[s * s]]), cov: 'full', regCovar: 0 });
  /** E-step on the six customers: weights times densities, responsibilities and the log-likelihood of the parameters p */
  function eStep6(xs, p) { const e = ML.gmmEStep(model6(p), col1(xs)); return { resp: e.resp.map((r) => r.slice()), wdens: e.wdens.map((r) => r.slice()), logLik: e.logLik }; }
  /** M-step on the six customers (regCovar 0, as in the by-hand numbers) */
  function mStep6(xs, resp) { const m = ML.gmmMStep(col1(xs), resp, 'full', 0); return { mu: m.means.map((a) => a[0]), sd: m.covs.map((c) => Math.sqrt(c[0][0])), pi: m.weights.slice(), nk: m.nk.slice() }; }
  const ll6 = (xs, p) => ML.gmmLogLik(model6(p), col1(xs));
  const pdf = (x, m, s) => Math.exp(-(x - m) * (x - m) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI));
  const COLLAPSE_SD = 0.02;
  /** run EM on the six customers from p: returns the parameters and log-likelihood after every iteration (until the change is below tol) */
  function run6(xs, p, maxIt, tol) {
    const hist = [{ p, ll: ll6(xs, p) }]; let cur = p, collapsed = false;
    for (let i = 0; i < maxIt; i++) {
      const e = eStep6(xs, cur), n = mStep6(xs, e.resp); cur = { mu: n.mu, sd: n.sd, pi: n.pi };
      if (!cur.sd.every((s) => isFinite(s) && s > COLLAPSE_SD) || !cur.mu.every(isFinite)) { collapsed = true; break; }
      const ll = ll6(xs, cur); hist.push({ p: cur, ll }); if (Math.abs(ll - hist[hist.length - 2].ll) < tol) break;
    }
    return { hist, collapsed };
  }

  /* ---- 2-D mode ---- */
  const REG2 = 1e-6;
  function makeB(kind, seed) { return kind === 'tilted' ? ML.toyCorrelated(150, seed, { k: 3 }).X : ML.toyBlobs(150, seed, { k: 3, sd: 0.65 }).X; }
  /** K distinct random data points as the means, round components of variance 1, equal weights */
  function randomInit(X, K, seed) {
    const r = ML.rng(seed), idx = []; while (idx.length < K) { const i = Math.floor(r() * X.length); if (idx.indexOf(i) < 0) idx.push(i); }
    return { means: idx.map((i) => X[i].slice()), covs: 1, weights: new Array(K).fill(1 / K) };
  }
  function startB(X, K, kind, seed) {
    if (kind === 'kmeans') return ML.gmmInit(X, K, { init: 'kmeans', cov: 'full', regCovar: REG2, seed });
    return ML.gmmInit(X, K, { init: randomInit(X, K, seed), cov: 'full', regCovar: REG2 });
  }
  const top = (r) => { let b = 0; for (let k = 1; k < r.length; k++) if (r[k] > r[b]) b = k; return b; };
  /** ten random starts, each run to convergence; yields the fraction done; returns [{seed, ll, nIter, hist, final}] */
  function* tenStarts(X, K, base, kmeansSeed) {
    const out = [];
    for (let s = 0; s < 10; s++) {
      const g = ML.gmmGen(X, K, { cov: 'full', regCovar: REG2, init: randomInit(X, K, base + s), maxIter: 200, tol: 1e-6 }); let r;
      while (!(r = g.next()).done) yield (s + r.value) / 11;
      out.push({ seed: base + s, ll: r.value.loglik, nIter: r.value.nIter, history: r.value.history, final: r.value });
    }
    const g = ML.gmmGen(X, K, { cov: 'full', regCovar: REG2, init: 'kmeans', maxIter: 200, tol: 1e-6, seed: kmeansSeed }); let r;
    while (!(r = g.next()).done) yield (10 + r.value) / 11;
    return { starts: out, kmeans: { ll: r.value.loglik, nIter: r.value.nIter, final: r.value } };
  }
  const CORE = { START6, xsWith, model6, eStep6, mStep6, ll6, run6, pdf, makeB, randomInit, startB, tenStarts, top, COLLAPSE_SD, REG2 };
  if (typeof document === 'undefined') { module.exports = CORE; return; }

  /* ================= the page ================= */
  const { stage, side } = UI.shell('clustering/em-steps');
  const h = UI.h, f4 = (v) => CLU.f(v, 4), SUB = ['₁', '₂', '₃'];
  let mode = 'A';

  /* ---- shared small helpers ---- */
  /** a time-sliced job for a generator (same idea as EVU.job, without needing eval-ui.js) */
  function job(gen, o) {
    let frac = 0, result;
    const anim = UI.animate((ms) => { const t0 = performance.now(); do { const r = gen.next(); if (r.done) { result = r.value; frac = 1; return false; } frac = r.value; } while (performance.now() - t0 < ms); return true; },
      (more) => { if (o.progress) o.progress.set(more ? frac : 1); }, { budget: 12, done() { if (o.done) o.done(result); } });
    anim.start(); return anim;
  }
  const swatch = (k) => { const st = UI.cls(k), s = UI.legendSwatch(st.shape, st.color); s.style.width = '14px'; s.style.height = '14px'; s.style.verticalAlign = 'middle'; return s; };
  const small = (v) => (v === 0 ? '0' : Math.abs(v) < 1e-4 ? v.toExponential(2) : v.toFixed(5));

  const modeBox = UI.panel(stage, null);
  UI.seg(modeBox, { label: 'Mode', options: [{ value: 'A', label: 'A: six customers by hand' }, { value: 'B', label: 'B: 2-D cloud' }], value: 'A', onChange(v) { setMode(v); } });

  const sideA = h('div', { style: { display: 'flex', flexDirection: 'column', gap: '14px', minWidth: 0 } }), stageA = h('div', { style: { display: 'flex', flexDirection: 'column', gap: '14px', minWidth: 0 } });
  const sideB = h('div', { style: { display: 'none', flexDirection: 'column', gap: '14px', minWidth: 0 } }), stageB = h('div', { style: { display: 'none', flexDirection: 'column', gap: '14px', minWidth: 0 } });
  side.append(sideA, sideB); stage.append(stageA, stageB);
  /* ---- predict (Mode A question) ---- */
  const box = UI.predict(sideA, { title: 'Predict first', q: 'Six customers have typical basket sizes <b>1, 2, 3, 6, 9 and 11</b> items. The two groups start with means <b>2</b> and <b>8</b>, the same spread and equal weights. The customer at <b>6</b> is between the means but closer to 8. <b>What is her responsibility for group 1 (the small baskets)?</b>',
    options: ['0.50', '0.18', '0.02', '0.82'], answer: 1, reveal: 'Press a button to see the answer.',
    onReveal() { if (mode !== 'A') setMode('A'); resetA(true); eStepA(); selCust.set('3'); renderArith(); box.querySelector('.reveal').innerHTML = '<b>0.18.</b> Her squared distance to the mean 2 is 16, and to the mean 8 it is 4. The difference, 12, divided by 2σ² = 8 gives 1.5, and 1 ÷ (1 + e<sup>1.5</sup>) = 0.1824. The page has run the E-step: look at the table and the arithmetic below. Group 2 gets the other 0.8176.'; } });

  /* ================= MODE A: six customers ================= */
  let A = null; // {xs, start, p, next: 'E'|'M', e (last E-step), iter, hist [ll...], status, collapsed, converged}
  let mu1S, mu2S, x6S;

  const aSet = UI.panel(sideA, 'Starting point');
  mu1S = UI.slider(aSet, { label: 'Starting mean of group 1 (μ₁)', min: 0, max: 12, step: 0.1, value: 2, fmt: (v) => v.toFixed(1), onInput() { resetA(); } });
  mu2S = UI.slider(aSet, { label: 'Starting mean of group 2 (μ₂)', min: 0, max: 12, step: 0.1, value: 8, fmt: (v) => v.toFixed(1), onInput() { resetA(); } });
  x6S = UI.slider(aSet, { label: 'Move the customer who sits at 6', min: 0, max: 12, step: 0.1, value: 6, fmt: (v) => 'x = ' + v.toFixed(1), help: 'Watch her responsibility change. Starting spreads stay at 2 and weights at 0.5. Moving a slider restarts EM.', onInput() { resetA(); } });
  const aBtn = UI.panel(sideA, 'Run EM');
  const bA = UI.buttons(aBtn, [{ id: 'e', label: 'E-step', primary: true, title: 'Compute responsibilities from the current parameters', onClick() { eStepA(); } }, { id: 'm', label: 'M-step', title: 'Re-estimate the parameters from the responsibilities', onClick() { mStepA(); } },
    { id: 'one', label: 'Run one iteration', onClick() { oneA(); } }, { id: 'all', label: 'Run to convergence', onClick() { allA(); } }, { id: 'reset', label: 'Reset', onClick() { resetA(); } }]);
  const statusA = UI.note(aBtn, '', 'callout');
  const aRead = UI.panel(sideA, 'Readouts');
  const RA = UI.read(aRead, [{ id: 'it', label: 'Iteration' }, { id: 'll', label: 'Log-likelihood of these parameters' }, { id: 'chg', label: 'Change from the last iteration' }, { id: 'r', label: 'Moving customer: responsibility for group 1' },
    { id: 'mu', label: 'Means (μ₁, μ₂)' }, { id: 'sd', label: 'Standard deviations (σ₁, σ₂)' }, { id: 'pi', label: 'Weights (π₁, π₂)' }, { id: 'nk', label: 'Effective counts (N₁, N₂)' }]);

  const NL = UI.plotCard(stageA, 'Two bell curves and six customers', { aspectFn: (w) => (w < 520 ? 1.5 : 2.4), margin: { l: 50, r: 12, t: 12, b: 40 }, hover: true, label: 'Number line with two weighted bell curves and six customers' },
    'Each curve is the weight π times the bell-curve density of one group. The dashed line is their sum, the mixture. Customers are coloured by their responsibilities from the <b>last E-step</b> (grey before the first one, and out of date after an M-step). The numbers above them are the responsibility for group 1.');
  const nlLegend = h('div'); NL.card.insertBefore(nlLegend, NL.cap);
  const eCard = EVUcard(stageA, 'E-step table: weight × density for every customer');
  const eHead = h('p', { class: 'note' }); eCard.append(eHead); const eTab = h('div', { class: 'tablewrap' }); eCard.append(eTab);
  const arCard = EVUcard(stageA, 'The arithmetic for one customer, so you can redo it on a calculator');
  const selCust = UI.select(arCard, { label: 'Customer', options: [0, 1, 2, 3, 4, 5].map((i) => ({ value: String(i), label: 'customer ' + (i + 1) })), value: '3', onChange() { renderArith(); } });
  const arBody = h('div'); arCard.append(arBody);
  const mCard = EVUcard(stageA, 'M-step table: new parameters from the responsibilities');
  const mHead = h('p', { class: 'note' }); mCard.append(mHead); const mTab = h('div', { class: 'tablewrap' }); mCard.append(mTab); const mBody = h('div'); mCard.append(mBody);
  const LA = UI.plotCard(stageA, 'Log-likelihood after every iteration', { aspectFn: (w) => (w < 520 ? 1.5 : 2.4), margin: { l: 66, r: 14, t: 12, b: 42 }, hover: true, label: 'Log-likelihood against EM iteration' },
    'It never goes down. The first jump is the biggest; after about 5 iterations the curve is flat.');
  const llNote = UI.note(LA.card, '', 'callout');
  function EVUcard(parent, title) { const c = UI.panel(parent, title); return c; }

  function rebuildNlLegend() { nlLegend.textContent = ''; UI.legend(nlLegend, [{ label: 'group 1: π₁ × density', color: UI.colors().c[0], shape: 'line' }, { label: 'group 2: π₂ × density', color: UI.colors().c[1], shape: 'line' }, { label: 'mixture (sum)', color: UI.colors().ink, shape: 'dash' }]); }

  function resetA(silent) {
    const x6 = x6S.get(), p = { mu: [mu1S.get(), mu2S.get()], sd: START6.sd.slice(), pi: START6.pi.slice() };
    if (silent) { mu1S.set(2); mu2S.set(8); x6S.set(6); p.mu = [2, 8]; }
    const xs = xsWith(silent ? 6 : x6);
    A = { xs, start: p, p, next: 'E', e: null, eIter: -1, iter: 0, hist: [ll6(xs, p)], collapsed: false, converged: false, lastN: null, mNext: null };
    renderA();
  }
  function collapseCheck(p) { return !p.sd.every((s) => isFinite(s) && s > COLLAPSE_SD) || !p.mu.every(isFinite); }
  function eStepA() {
    if (A.next !== 'E' || A.collapsed) return;
    const e = eStep6(A.xs, A.p); A.e = e; A.eIter = A.iter; A.eP = A.p; A.next = 'M'; A.mNext = mStep6(A.xs, e.resp); renderA();
  }
  function mStepA() {
    if (A.next !== 'M' || A.collapsed) return;
    const n = A.mNext, p = { mu: n.mu, sd: n.sd, pi: n.pi }; A.lastN = n.nk; A.iter++; A.next = 'E';
    if (collapseCheck(p)) { A.collapsed = true; A.p = p; A.hist.push(NaN); renderA(); return; }
    const ll = ll6(A.xs, p), prev = A.hist[A.hist.length - 1]; A.p = p; A.hist.push(ll); A.converged = Math.abs(ll - prev) < 1e-6; renderA();
  }
  function oneA() { if (A.collapsed) return; if (A.next === 'E') eStepA(); mStepA(); }
  function allA() {
    let guard = 0; while (!A.collapsed && !A.converged && guard++ < 100) { if (A.next === 'E') eStepA(); mStepA(); }
    if (A.next === 'E' && !A.collapsed) eStepA(); // leave the table showing the responsibilities of the final parameters
    renderA();
  }
  function renderA() {
    const p = A.p, last = A.hist.length - 1, ll = A.hist[last], prev = last > 0 ? A.hist[last - 1] : NaN, mv = 3;
    RA.set('it', String(A.iter)); RA.set('ll', A.collapsed ? '–' : f4(ll)); RA.set('chg', last > 0 && isFinite(ll - prev) ? CLU.signed(ll - prev, 4) : '–', last > 0 && isFinite(ll - prev) ? (ll - prev >= 0 ? 'good' : 'bad') : '');
    RA.set('r', A.e ? f4(A.e.resp[mv][0]) + ' (x = ' + A.xs[mv].toFixed(1) + ')' : '–');
    RA.set('mu', p.mu.map((v) => f4(v)).join(' / ')); RA.set('sd', p.sd.map((v) => f4(v)).join(' / ')); RA.set('pi', p.pi.map((v) => f4(v)).join(' / '));
    RA.set('nk', A.lastN ? A.lastN.map((v) => f4(v)).join(' / ') : (A.e ? [0, 1].map((k) => f4(A.e.resp.reduce((a, r) => a + r[k], 0))).join(' / ') : '–'));
    bA.e.disabled = A.next !== 'E' || A.collapsed; bA.m.disabled = A.next !== 'M' || A.collapsed; bA.one.disabled = A.collapsed; bA.all.disabled = A.collapsed || A.converged;
    statusA.innerHTML = A.collapsed ? '<b>A group has collapsed.</b> Its spread went to almost 0 because it fits one customer (or two identical ones) exactly. The likelihood can then grow without limit. This is why scikit-learn adds <code>reg_covar</code>. Press Reset.'
      : A.converged ? '<b>Converged.</b> The log-likelihood changed by less than 0.000001 in the last iteration. More iterations change nothing visible.'
        : A.next === 'E' ? '<b>Next: E-step.</b> Use the current μ, σ and π to find every customer\'s responsibilities.' : '<b>Next: M-step.</b> Use those responsibilities as weights to re-estimate μ, σ and π.';
    renderE(); renderArith(); renderM(); rebuildNlLegend(); NL.plot.redraw(); LA.plot.redraw();
    llNote.innerHTML = 'Log-likelihood by iteration: ' + A.hist.map((v, i) => (isFinite(v) ? f4(v) : '–')).join(', ') + '.';
    NL.plot.setLabel('Six customers on a number line with two bell curves; iteration ' + A.iter + (A.e ? '; the customer at ' + A.xs[mv].toFixed(1) + ' has responsibility ' + f4(A.e.resp[mv][0]) + ' for group 1' : ''));
  }
  function renderE() {
    eTab.textContent = '';
    if (!A.e) { eHead.innerHTML = 'Press <b>E-step</b>. For every customer the table will show π<sub>k</sub> × N(x | μ<sub>k</sub>, σ<sub>k</sub>) for both groups, the row total and the responsibilities.'; return; }
    const P0 = A.eP, e = A.e;
    eHead.innerHTML = 'E-step of iteration <b>' + A.eIter + '</b>' + (A.eIter < A.iter ? ' (<i>out of date: you have run an M-step since</i>)' : '') + ', with μ = ' + P0.mu.map((v) => f4(v)).join(', ') + '; σ = ' + P0.sd.map((v) => f4(v)).join(', ') + '; π = ' + P0.pi.map((v) => f4(v)).join(', ') + '. Log-likelihood = sum of the logs of the row totals = <b>' + f4(e.logLik) + '</b>.';
    const rows = A.xs.map((x, i) => { const w = e.wdens[i], tot = w[0] + w[1], mv = i === 3; return h('tr', { class: mv ? 'em-hi' : null }, h('td', { text: x.toFixed(1).replace('.0', '') + (mv ? ' (moving)' : '') }), h('td', { text: f4(w[0]) }), h('td', { text: f4(w[1]) }), h('td', { text: f4(tot) }), h('td', null, h('b', { text: f4(e.resp[i][0]) })), h('td', { text: f4(e.resp[i][1]) })); });
    eTab.append(h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'E-step table' }), h('thead', null, h('tr', null, ['Customer x', 'π₁ × N₁', 'π₂ × N₂', 'Row total', 'r₁ = π₁N₁ ÷ total', 'r₂ = π₂N₂ ÷ total'].map((t) => h('th', { scope: 'col', text: t })))),
      h('tbody', null, rows, h('tr', null, h('td', null, h('b', { text: 'Sum' })), h('td', { text: '' }), h('td', { text: '' }), h('td', { text: '' }), h('td', null, h('b', { text: f4(e.resp.reduce((a, r) => a + r[0], 0)) + ' = N₁' })), h('td', { text: f4(e.resp.reduce((a, r) => a + r[1], 0)) + ' = N₂' })))));
  }
  function renderArith() {
    arBody.textContent = ''; const i = +selCust.get();
    if (!A.e) { arBody.append(h('p', { class: 'note', html: 'Press <b>E-step</b> first. Then this card redoes one row of the table with ordinary arithmetic.' })); return; }
    const P0 = A.eP, x = A.xs[i], dens = [0, 1].map((k) => pdf(x, P0.mu[k], P0.sd[k])), w = [0, 1].map((k) => P0.pi[k] * dens[k]), tot = w[0] + w[1], r1 = w[0] / tot;
    const lines = [0, 1].map((k) => {
      const d2 = (x - P0.mu[k]) ** 2, var2 = 2 * P0.sd[k] ** 2, c = 1 / (P0.sd[k] * Math.sqrt(2 * Math.PI));
      return h('li', { html: '<b>Group ' + (k + 1) + '.</b> Distance from the mean: ' + x.toFixed(2) + ' − ' + P0.mu[k].toFixed(4) + ' = ' + (x - P0.mu[k]).toFixed(4) + ', squared ' + d2.toFixed(4) + '. Density = 1 ÷ (σ√(2π)) × e<sup>−d² ÷ 2σ²</sup> = ' + c.toFixed(5) + ' × e<sup>−' + d2.toFixed(4) + ' ÷ ' + var2.toFixed(4) + '</sup> = ' + c.toFixed(5) + ' × ' + small(Math.exp(-d2 / var2)) + ' = ' + small(dens[k]) + '. Times the weight: ' + P0.pi[k].toFixed(4) + ' × ' + small(dens[k]) + ' = <b>' + small(w[k]) + '</b>.' });
    });
    const equal = Math.abs(P0.pi[0] - P0.pi[1]) < 1e-12 && Math.abs(P0.sd[0] - P0.sd[1]) < 1e-12; let sig;
    if (equal) { const d1 = (x - P0.mu[0]) ** 2, d2 = (x - P0.mu[1]) ** 2, z = (d1 - d2) / (2 * P0.sd[0] ** 2); sig = '<b>Shortcut</b> (equal weights and equal spreads, so they cancel): r₁ = 1 ÷ (1 + e<sup>(d₁² − d₂²) ÷ 2σ²</sup>) = 1 ÷ (1 + e<sup>(' + d1.toFixed(2) + ' − ' + d2.toFixed(2) + ') ÷ ' + (2 * P0.sd[0] ** 2).toFixed(2) + '</sup>) = 1 ÷ (1 + e<sup>' + z.toFixed(4) + '</sup>) = <b>' + f4(1 / (1 + Math.exp(z))) + '</b>. A sigmoid of the difference of squared distances.'; }
    else { const z = Math.log(P0.pi[0] / P0.pi[1]) - Math.log(P0.sd[0] / P0.sd[1]) - (x - P0.mu[0]) ** 2 / (2 * P0.sd[0] ** 2) + (x - P0.mu[1]) ** 2 / (2 * P0.sd[1] ** 2); sig = '<b>No shortcut now.</b> The weights or the spreads differ, so they no longer cancel. The general form is r₁ = 1 ÷ (1 + e<sup>−z</sup>) with z = ln(π₁ ÷ π₂) − ln(σ₁ ÷ σ₂) − d₁² ÷ 2σ₁² + d₂² ÷ 2σ₂² = ' + z.toFixed(4) + ', which gives <b>' + f4(1 / (1 + Math.exp(-z))) + '</b>. The table above is simpler to follow.'; }
    arBody.append(h('p', { class: 'note', html: 'Customer at <b>x = ' + x.toFixed(1) + '</b>, with the parameters of the E-step of iteration ' + A.eIter + '. A calculator may differ from the page in the last digit.' }), h('ol', { class: 'em-steps-list' }, lines,
      h('li', { html: '<b>Row total</b> = ' + small(w[0]) + ' + ' + small(w[1]) + ' = ' + small(tot) + '.' }),
      h('li', { html: '<b>Responsibility</b> of group 1 = ' + small(w[0]) + ' ÷ ' + small(tot) + ' = <b>' + f4(r1) + '</b>. Group 2 = 1 − ' + f4(r1) + ' = ' + f4(1 - r1) + '. This is Bayes\' rule: prior (weight) × likelihood (density), divided by the total.' }),
      h('li', { html: sig })));
  }
  function renderM() {
    mTab.textContent = ''; mBody.textContent = '';
    if (!A.e) { mHead.innerHTML = 'Press <b>E-step</b>. The table will then show how the responsibilities turn into new means, spreads and weights.'; return; }
    const e = A.e, xs = A.xs, n = xs.length, nk = [0, 1].map((k) => e.resp.reduce((a, r) => a + r[k], 0)), sx = [0, 1].map((k) => e.resp.reduce((a, r, i) => a + r[k] * xs[i], 0)), mu = [0, 1].map((k) => sx[k] / nk[k]);
    const sv = [0, 1].map((k) => e.resp.reduce((a, r, i) => a + r[k] * (xs[i] - mu[k]) ** 2, 0)), sd = [0, 1].map((k) => Math.sqrt(sv[k] / nk[k]));
    mHead.innerHTML = 'Computed from the responsibilities of iteration ' + A.eIter + (A.next === 'M' ? '. These are the numbers <b>M-step</b> will apply.' : ' (already applied).');
    const rows = xs.map((x, i) => h('tr', { class: i === 3 ? 'em-hi' : null }, h('td', { text: x.toFixed(1).replace('.0', '') }), h('td', { text: f4(e.resp[i][0]) }), h('td', { text: f4(e.resp[i][0] * x) }), h('td', { text: f4(e.resp[i][0] * (x - mu[0]) ** 2) }), h('td', { text: f4(e.resp[i][1]) }), h('td', { text: f4(e.resp[i][1] * x) }), h('td', { text: f4(e.resp[i][1] * (x - mu[1]) ** 2) })));
    mTab.append(h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'M-step table' }), h('thead', null, h('tr', null, ['x', 'r₁', 'r₁ × x', 'r₁ × (x − μ₁)²', 'r₂', 'r₂ × x', 'r₂ × (x − μ₂)²'].map((t) => h('th', { scope: 'col', text: t })))),
      h('tbody', null, rows, h('tr', null, h('td', null, h('b', { text: 'Sum' })), h('td', null, h('b', { text: f4(nk[0]) })), h('td', { text: f4(sx[0]) }), h('td', { text: f4(sv[0]) }), h('td', null, h('b', { text: f4(nk[1]) })), h('td', { text: f4(sx[1]) }), h('td', { text: f4(sv[1]) })))));
    mBody.append(h('ol', { class: 'em-steps-list' }, [0, 1].map((k) => h('li', { html: '<b>Group ' + (k + 1) + '.</b> Effective count N' + SUB[k] + ' = Σ r = ' + f4(nk[k]) + '. Mean μ' + SUB[k] + ' = Σ r·x ÷ N = ' + f4(sx[k]) + ' ÷ ' + f4(nk[k]) + ' = <b>' + f4(mu[k]) + '</b>. Spread σ' + SUB[k] + ' = √(Σ r·(x − μ)² ÷ N) = √(' + f4(sv[k]) + ' ÷ ' + f4(nk[k]) + ') = <b>' + f4(sd[k]) + '</b>. Weight π' + SUB[k] + ' = N ÷ ' + n + ' = ' + f4(nk[k]) + ' ÷ ' + n + ' = <b>' + f4(nk[k] / n) + '</b>.' }))));
  }
  document.head.append(h('style', { text: '.em-hi td { background: var(--mid); } .em-steps-list { margin: 6px 2px 0 20px; padding: 0; font-size: 14px; line-height: 1.55; } .em-steps-list li { margin-bottom: 6px; } .em-steps-list code { font-size: 13px; }' }));

  /* ---- number line ---- */
  NL.plot.draw = (p) => {
    const col = p.col, P0 = A.p, xs = A.xs, curves = [0, 1].map((k) => ({ k, pts: [] })); let ymax = 0.3;
    const N = 160, lo = -2, hi = 14;
    curves.forEach((c) => { for (let i = 0; i <= N; i++) { const x = lo + (hi - lo) * i / N, v = P0.pi[c.k] * pdf(x, P0.mu[c.k], P0.sd[c.k]); c.pts.push([x, v]); if (isFinite(v) && v > ymax / 1.2) ymax = v * 1.2; } });
    ymax = Math.min(ymax, 1.6); p.xlim = [lo, hi]; p.ylim = [-0.09 * ymax, ymax]; p._layout();
    p.axes({ xticks: [0, 2, 4, 6, 8, 10, 12, 14], yticks: ML.niceTicks(0, ymax, 4).filter((v) => v >= 0 && v <= ymax), xlabel: 'typical basket size x (items per order)', ylabel: 'weight × density', grid: true, yfmt: (v) => +v.toPrecision(2) + '' });
    p.seg(lo, 0, hi, 0, { color: col.axis, w: 1 });
    curves.forEach((c) => { const st = CLU.cls(c.k); p.clip(() => { p.poly([[lo, 0]].concat(c.pts).concat([[hi, 0]]), { fill: st.color, alpha: 0.13 }); p.line(c.pts, { color: st.color, w: 2.8 }); }); });
    const mix = curves[0].pts.map((q, i) => [q[0], q[1] + curves[1].pts[i][1]]); p.clip(() => p.line(mix, { color: col.ink, w: 1.8, dash: [6, 5], alpha: 0.8 }));
    [0, 1].forEach((k) => { const st = CLU.cls(k), m = P0.mu[k]; p.seg(m, 0, m, ymax * 0.93, { color: st.color, w: 1.6, dash: [3, 4] }); p.dot(m, ymax * 0.93, { shape: 'star', r: 9, fill: st.color, stroke: col.ink, lw: 1.8 }); p.text(m, ymax * 0.93, 'μ' + SUB[k] + ' = ' + (Math.abs(m) < 1000 ? m.toFixed(2) : '–'), { dx: 11, dy: -2, halo: true, weight: 700, size: 12.5, color: col.ink }); });
    const ppu = p.pw / (hi - lo), showLab = ppu >= 22;
    xs.forEach((x, i) => {
      const r = A.e ? A.e.resp[i] : null, t = r ? top(r) : 0, fill = r ? CLU.blend(r) : col.muted, shape = r ? UI.SHAPES[t % 5] : 'circle';
      p.dot(x, 0, { shape, r: 8.5, fill, stroke: i === 3 ? col.ink : col.surface, lw: i === 3 ? 2.6 : 1.4 });
      if (showLab && r) p.text(x, 0, r[0].toFixed(2), { dy: -(16 + (i % 2) * 14), align: 'center', size: 11.5, weight: i === 3 ? 700 : 500, halo: true, color: col.ink });
    });
  };
  NL.plot.on('hover', (e) => { const i = A.xs.reduce((b, x, q) => (Math.abs(x - e.x) < Math.abs(A.xs[b] - e.x) ? q : b), 0); if (Math.abs(A.xs[i] - e.x) > 0.7 || !A.e) return UI.tip.hide(); const r = A.e.resp[i]; UI.tip.show('<b>customer x = ' + A.xs[i].toFixed(1) + '</b><br>responsibility group 1: ' + f4(r[0]) + '<br>group 2: ' + f4(r[1]), e.cx, e.cy); });

  /* ---- log-likelihood plot (Mode A) ---- */
  function drawLL(p, vals, highlight) {
    const col = p.col, ok = vals.filter(isFinite); if (!ok.length) return; let lo = Math.min.apply(null, ok), hi = Math.max.apply(null, ok); const pad = (hi - lo) * 0.15 || 0.5; lo -= pad; hi += pad;
    const nx = Math.max(6, vals.length - 1); p.xlim = [-0.3, nx + 0.3]; p.ylim = [lo, hi]; p._layout();
    p.axes({ xticks: Array.from({ length: nx + 1 }, (_, i) => i).filter((i) => nx <= 12 || i % Math.ceil(nx / 10) === 0), xlabel: 'iteration (0 = the starting parameters)', ylabel: 'log-likelihood', grid: true, yfmt: (v) => (Math.abs(hi - lo) < 5 ? v.toFixed(1) : Math.round(v) + '').replace('-', '−') });
    const pts = vals.map((v, i) => [i, v]).filter((q) => isFinite(q[1])); p.line(pts, { color: col.c[0], w: 2.8 }); pts.forEach((q) => p.dot(q[0], q[1], { fill: col.c[0], r: 5.5, stroke: col.surface, lw: 1.6 }));
    if (highlight != null && vals[highlight] != null && isFinite(vals[highlight])) p.ring(highlight, vals[highlight], 10, { color: col.ink, w: 2 });
    p.text(p.vx[1], vals[vals.length - 1], f4(vals[vals.length - 1]).replace('-', '−'), { align: 'right', dy: -14, halo: true, weight: 700, size: 12.5, color: col.ink });
  }
  LA.plot.draw = (p) => { drawLL(p, A.hist); p.setLabel('Log-likelihood after each EM iteration: ' + A.hist.filter(isFinite).map((v) => f4(v)).join(', ')); };
  LA.plot.on('hover', (e) => { const i = Math.round(e.x); if (i < 0 || i >= A.hist.length || !isFinite(A.hist[i])) return UI.tip.hide(); UI.tip.show('<b>iteration ' + i + '</b><br>log-likelihood ' + f4(A.hist[i]), e.cx, e.cy); });

  /* ================= MODE B: 2-D ================= */
  let B = null; // {X, K, kind, dataSeed, startSeed, dataKind, model, e, next, iter, hist [ll], means [[...]], converged, view}
  let bData = 'blobs', bK = 3, bKind = 'random', dataSeed = 1, startSeed = 1, runTimer = 0, startsRes = null, startsJob = null, lim = null;

  const boxB = UI.predict(sideB, { title: 'Predict first', q: 'EM is run to the end from <b>10 different random starts</b> on the same 150 points (three round blobs, K = 3). <b>How many starts end in the best solution?</b>',
    options: ['All 10, every time', 'Most of them (typically 8 to 10), but not always all', 'About half', 'Only 1 or 2'], answer: 1, reveal: 'Press a button to see the answer.',
    onReveal() { if (!startsRes) runTen(); boxB.querySelector('.reveal').innerHTML = '<b>Most of them, but not always all.</b> For three round blobs and K = 3, typically 8 to 10 of 10 random starts reach the best log-likelihood and the rest stop on a plateau tens of log-likelihood units lower. The page has run the ten starts: read the dot strip below the plot. With K = 2 on the same data the picture is worse (typically 2 to 9 of 10).'; } });
  const bSet = UI.panel(sideB, 'Data and start');
  UI.select(bSet, { label: 'Data', options: [{ value: 'blobs', label: 'Three round blobs' }, { value: 'tilted', label: 'Three tilted groups' }], value: 'blobs', onChange(v) { bData = v; newB(); } });
  UI.seg(bSet, { label: 'Number of components K', options: [{ value: 2, label: '2' }, { value: 3, label: '3' }], value: 3, onChange(v) { bK = +v; resetB(); clearStarts(); } });
  UI.seg(bSet, { label: 'Start from', options: [{ value: 'random', label: 'Random points' }, { value: 'kmeans', label: 'K-means' }], value: 'random', onChange(v) { bKind = v; resetB(); }, help: '' });
  UI.buttons(bSet, [{ id: 'newstart', label: 'New start', onClick() { startSeed++; resetB(); } }, { id: 'newdata', label: 'New data', onClick() { dataSeed++; newB(); } }]);
  UI.note(bSet, '<b>Random points</b>: K random data points become the means, every component is round with variance 1, weights are equal. <b>K-means</b>: one K-means run, then one M-step.');
  const bBtn = UI.panel(sideB, 'Run EM');
  const bB = UI.buttons(bBtn, [{ id: 'e', label: 'E-step', primary: true, onClick() { eStepB(); } }, { id: 'm', label: 'M-step', onClick() { mStepB(); } }, { id: 'one', label: 'Run one iteration', onClick() { oneB(); } }, { id: 'all', label: 'Run to convergence', onClick() { allB(); } }, { id: 'reset', label: 'Reset (same start)', onClick() { resetB(); } }]);
  const statusB = UI.note(bBtn, '', 'callout');
  const bTen = UI.panel(sideB, 'Local optima');
  const bTenBtn = UI.buttons(bTen, [{ id: 'ten', label: '10 random starts', primary: true, title: 'Run EM to the end from ten different random starts', onClick() { runTen(); } }]);
  const pgB = UI.progress(bTen);
  const bRead = UI.panel(sideB, 'Readouts');
  const RB = UI.read(bRead, [{ id: 'it', label: 'Iteration' }, { id: 'll', label: 'Log-likelihood' }, { id: 'mean', label: 'Per point' }, { id: 'chg', label: 'Change from the last iteration' }, { id: 'nk', label: 'Effective counts N_k' }, { id: 'unsure', label: 'Unsure points (largest responsibility below 0.8)' }]);

  const BP = UI.plotCard(stageB, 'Components after every step', { aspectFn: (w) => (w < 520 ? 1.0 : 1.5), margin: { l: 46, r: 12, t: 12, b: 38 }, equal: true, hover: true, label: 'Scatter plot with Gaussian components moving during EM' },
    'Points are grey until the first E-step. After an E-step they are coloured by responsibility (heavy outline = unsure). After an M-step the ellipses (1 and 2 standard deviations) and the stars move, but the colours stay from the last E-step. Dashed paths show where each mean has been.');
  const bLegend = h('div'); BP.card.insertBefore(bLegend, BP.cap);
  const LB = UI.plotCard(stageB, 'Log-likelihood after every iteration', { aspectFn: (w) => (w < 520 ? 1.5 : 2.4), margin: { l: 66, r: 14, t: 12, b: 42 }, hover: true, label: 'Log-likelihood against EM iteration, 2-D mode' }, 'Each EM iteration can only raise it, but a run can stop on a plateau that is not the best one.');
  const SC = UI.plotCard(stageB, 'Final log-likelihood of 10 random starts', { aspect: 3.4, aspectFn: (w) => (w < 520 ? 2.0 : 3.4), margin: { l: 14, r: 14, t: 12, b: 42 }, hover: true, label: 'Final log-likelihood of ten random starts of EM' }, 'Each dot is one start run to the end. Click a dot (or use the list) to load that start into the plot above, at iteration 0, and watch where it goes.');
  const startSel = UI.select(SC.card, { label: 'Load one of the starts into the plot', options: [{ value: '', label: 'press “10 random starts” first' }], value: '', onChange(v) { if (v !== '') loadStart(+v); } });
  const startsNote = UI.note(SC.card, 'Press <b>10 random starts</b> in the left column.', 'callout');
  const bLeg2 = h('div'); SC.card.insertBefore(bLeg2, SC.cap);

  function rebuildBLegend() { bLegend.textContent = ''; CLU.legend(bLegend, B.K, Array.from({ length: B.K }, (_, k) => 'Component ' + (k + 1))); bLeg2.textContent = ''; UI.legend(bLeg2, [{ label: 'within 0.5 of the best', color: UI.colors().c[2], shape: 'circle' }, { label: 'stuck lower', color: UI.colors().c[1], shape: 'triangle' }, { label: 'one K-means start', color: UI.colors().c[0], shape: 'diamond' }]); }
  function newB() { const X = makeB(bData, dataSeed); lim = CLU.limits(X, 0.1); B = { X, K: bK }; clearStarts(); resetB(); }
  function resetB() {
    if (runTimer) { clearTimeout(runTimer); runTimer = 0; }
    const X = B.X; B.K = bK; B.model = startB(X, bK, bKind, bKind === 'kmeans' ? 100 + startSeed : 7 * startSeed + dataSeed); B.e = null; B.next = 'E'; B.iter = 0; B.converged = false; B.hist = [ML.gmmLogLik(B.model, X)]; B.means = [B.model.means.map((m) => m.slice())]; B.startInfo = null; renderB();
  }
  function eStepB() { if (B.next !== 'E') return; B.e = ML.gmmEStep(B.model, B.X); B.eModel = B.model; B.next = 'M'; renderB(); }
  function mStepB() {
    if (B.next !== 'M') return; let m; try { m = ML.gmmMStep(B.X, B.e.resp, 'full', REG2); ML.gmmLogLik(m, B.X); } catch (err) { B.converged = true; statusB.textContent = 'A component collapsed onto a few points. Press Reset.'; return; }
    const ll = ML.gmmLogLik(m, B.X), prev = B.hist[B.hist.length - 1]; B.model = m; B.iter++; B.next = 'E'; B.hist.push(ll); B.means.push(m.means.map((q) => q.slice())); B.converged = Math.abs(ll - prev) < 1e-4; renderB();
  }
  function oneB() { if (B.next === 'E') eStepB(); mStepB(); }
  function allB() {
    if (runTimer) { clearTimeout(runTimer); runTimer = 0; renderB(); return; }
    const stepNow = () => { if (B.converged || B.iter >= 150) { runTimer = 0; if (B.next === 'E') eStepB(); renderB(); return; } oneB(); runTimer = setTimeout(stepNow, UI.reduced ? 0 : 130); bB.all.textContent = 'Pause'; };
    stepNow();
  }
  function renderB() {
    const hist = B.hist, last = hist.length - 1, ll = hist[last], prev = last > 0 ? hist[last - 1] : NaN, n = B.X.length;
    const cur = B.e || null;
    RB.set('it', String(B.iter)); RB.set('ll', CLU.f(ll, 2)); RB.set('mean', CLU.f(ll / n, 4)); RB.set('chg', last > 0 ? CLU.signed(ll - prev, 4) : '–', ll - prev >= 0 ? 'good' : 'bad');
    RB.set('nk', B.model.nk ? B.model.nk.map((v) => CLU.f(v, 1)).join(' / ') : B.model.weights.map((w) => CLU.f(w * n, 1)).join(' / '));
    RB.set('unsure', cur ? CLU.pct(cur.resp.filter((r) => r[top(r)] < 0.8).length / n, 1) : '–');
    bB.e.disabled = B.next !== 'E'; bB.m.disabled = B.next !== 'M'; bB.all.textContent = runTimer ? 'Pause' : 'Run to convergence'; bB.all.disabled = B.converged && !runTimer;
    statusB.innerHTML = B.converged ? '<b>Converged.</b> The log-likelihood changed by less than 0.0001 in the last iteration' + (B.startInfo ? '. ' + B.startInfo : '. Press <b>New start</b>, or <b>10 random starts</b>, to see whether every start ends in the same place.') : B.next === 'E' ? '<b>Next: E-step.</b> Give every point responsibilities under the current components.' + (B.startInfo ? ' ' + B.startInfo : '') : '<b>Next: M-step.</b> Move every component to fit the points it is responsible for.';
    rebuildBLegend(); BP.plot.redraw(); LB.plot.redraw(); SC.plot.redraw();
    BP.plot.setLabel('Two-dimensional EM, iteration ' + B.iter + ', log-likelihood ' + CLU.f(ll, 1));
  }
  BP.plot.draw = (p) => {
    const col = p.col; p.xlim = lim.xlim.slice(); p.ylim = lim.ylim.slice(); p._layout();
    p.axes({ xlabel: 'feature 1', ylabel: 'feature 2', grid: true, xfmt: (v) => +v.toFixed(1) + '', yfmt: (v) => +v.toFixed(1) + '' });
    if (B.e) CLU.softScatter(p, B.X, B.e.resp, { r: 4.4, ambiguous: 0.8 }); else B.X.forEach((q) => p.dot(q[0], q[1], { fill: col.muted, r: 3.6, alpha: 0.7, lw: 0.6 }));
    CLU.trails(p, B.means, { w: 1.6 }); CLU.ellipses(p, B.model, { nStd: [1, 2], fill: 0.1 }); CLU.centres(p, B.model.means, { r: 9, labels: true });
  };
  LB.plot.draw = (p) => { drawLL(p, B.hist); p.setLabel('Log-likelihood after each EM iteration: from ' + CLU.f(B.hist[0], 1) + ' to ' + CLU.f(B.hist[B.hist.length - 1], 1)); };
  LB.plot.on('hover', (e) => { const i = Math.round(e.x); if (i < 0 || i >= B.hist.length) return UI.tip.hide(); UI.tip.show('<b>iteration ' + i + '</b><br>log-likelihood ' + CLU.f(B.hist[i], 2), e.cx, e.cy); });

  /* ---- ten random starts ---- */
  function clearStarts() { startsRes = null; if (startsJob) { startsJob.stop(); startsJob = null; } pgB.set(0); fillStartSel(); startsNote.innerHTML = 'Press <b>10 random starts</b> in the left column.'; if (SC.plot) SC.plot.redraw(); }
  function runTen() {
    if (startsJob) startsJob.stop(); startsRes = null; fillStartSel(); startsNote.textContent = 'Running ten starts…'; const base = 1000 * dataSeed + 17 * startSeed;
    startsJob = job(tenStarts(B.X, B.K, base, 5), { progress: pgB, done(res) { startsRes = res && Object.assign(res, { base }); fillStartSel(); summariseStarts(); SC.plot.redraw(); startsJob = null; } });
  }
  function bestOf(res) { return Math.max.apply(null, res.starts.map((s) => s.ll)); }
  function summariseStarts() {
    if (!startsRes) return; const lls = startsRes.starts.map((s) => s.ll), best = Math.max.apply(null, lls), worst = Math.min.apply(null, lls), good = lls.filter((v) => best - v < 0.5).length;
    startsNote.innerHTML = '<b>' + good + ' of 10</b> starts ended within 0.5 of the best log-likelihood (<b>' + CLU.f(best, 2) + '</b>). The lowest ended at <b>' + CLU.f(worst, 2) + '</b>, which is ' + CLU.f(best - worst, 1) + ' lower. One K-means start ended at <b>' + CLU.f(startsRes.kmeans.ll, 2) + '</b>. The best and the worst use the <i>same</i> algorithm: only the start differs.';
  }
  function fillStartSel() {
    const sel = startSel.el.querySelector('select'); sel.textContent = '';
    if (!startsRes) { sel.append(h('option', { value: '', text: 'press “10 random starts” first' })); sel.value = ''; return; }
    const best = bestOf(startsRes); sel.append(h('option', { value: '', text: 'choose a start…' }));
    startsRes.starts.forEach((s, i) => sel.append(h('option', { value: String(i), text: 'Start ' + (i + 1) + ': ends at ' + CLU.f(s.ll, 2) + (best - s.ll < 0.5 ? ' (best)' : ' (stuck)') }))); sel.value = '';
  }
  function loadStart(i) {
    const s = startsRes.starts[i], init = randomInit(B.X, B.K, s.seed); if (runTimer) { clearTimeout(runTimer); runTimer = 0; }
    B.model = ML.gmmInit(B.X, B.K, { init, cov: 'full', regCovar: REG2 }); B.e = null; B.next = 'E'; B.iter = 0; B.converged = false; B.hist = [ML.gmmLogLik(B.model, B.X)]; B.means = [B.model.means.map((m) => m.slice())];
    B.startInfo = 'You loaded start ' + (i + 1) + ', which ends at ' + CLU.f(s.ll, 2) + (bestOf(startsRes) - s.ll < 0.5 ? ' (one of the best).' : ' (stuck below the best).') + ' Press <b>Run to convergence</b>.'; renderB();
  }
  SC.plot.draw = (p) => {
    const col = p.col;
    if (!startsRes) { p.xlim = [0, 1]; p.ylim = [0, 1]; p._layout(); p.text(0.5, 0.5, 'press “10 random starts”', { align: 'center', size: 14, color: col.muted }); return; }
    const lls = startsRes.starts.map((s) => s.ll).concat([startsRes.kmeans.ll]), lo = Math.min.apply(null, lls), hi = Math.max.apply(null, lls), pad = Math.max((hi - lo) * 0.08, 1);
    p.xlim = [lo - pad, hi + pad]; p.ylim = [0, 3]; p._layout(); const best = bestOf(startsRes);
    p.axes({ xlabel: 'final log-likelihood (higher is better)', yticks: [], grid: true, xfmt: (v) => Math.round(v) + '' });
    p.seg(best, 0, best, 3, { color: col.c[2], w: 1.6, dash: [5, 4] });
    startsRes.starts.forEach((s, i) => { const good = best - s.ll < 0.5, y = 0.6 + ((i * 7) % 10) / 10 * 1.5; p.dot(s.ll, y, { fill: good ? col.c[2] : col.c[1], shape: good ? 'circle' : 'triangle', r: 7, stroke: col.ink, lw: 1.4 }); p.text(s.ll, y, String(i + 1), { dy: -13, align: 'center', size: 11, color: col.ink2, halo: true }); });
    p.dot(startsRes.kmeans.ll, 2.6, { fill: col.c[0], shape: 'diamond', r: 7.5, stroke: col.ink, lw: 1.4 }); p.text(startsRes.kmeans.ll, 2.6, 'K-means start', { dy: -13, align: 'center', size: 11, color: col.ink2, halo: true });
    p.setLabel('Final log-likelihoods of ten random starts: ' + lls.slice(0, 10).map((v) => CLU.f(v, 1)).join(', '));
  };
  SC.plot.on('hover', (e) => { if (!startsRes) return; let bi = -1, bd = 1e9; startsRes.starts.forEach((s, i) => { const d = Math.abs(SC.plot.X(s.ll) - e.px); if (d < bd) { bd = d; bi = i; } }); if (bd > 14) return UI.tip.hide(); const s = startsRes.starts[bi]; UI.tip.show('<b>start ' + (bi + 1) + '</b><br>final log-likelihood ' + CLU.f(s.ll, 2) + '<br>' + s.nIter + ' iterations', e.cx, e.cy); });
  SC.plot.canvas.addEventListener('click', (ev) => { if (!startsRes) return; const r = SC.plot.canvas.getBoundingClientRect(), px = (ev.clientX - r.left) * (SC.plot.W / r.width); let bi = -1, bd = 1e9; startsRes.starts.forEach((s, i) => { const d = Math.abs(SC.plot.X(s.ll) - px); if (d < bd) { bd = d; bi = i; } }); if (bd < 16) { startSel.set(String(bi)); loadStart(bi); } });

  /* ---- mode switch ---- */
  function setMode(m) {
    mode = m; sideA.style.display = m === 'A' ? 'flex' : 'none'; stageA.style.display = m === 'A' ? 'flex' : 'none'; sideB.style.display = m === 'B' ? 'flex' : 'none'; stageB.style.display = m === 'B' ? 'flex' : 'none';
    if (m === 'B' && !B) newB(); [NL, LA, BP, LB, SC].forEach((c) => c.plot.resize());
    const seg = modeBox.querySelectorAll('input[type=radio]'); seg.forEach((i) => { i.checked = i.value === m; });
  }
  window.addEventListener('themechange', () => { if (A) { rebuildNlLegend(); } if (B) rebuildBLegend(); });
  newB(); resetA(true);
})();
