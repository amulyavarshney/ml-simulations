/* Features decide the clusters: K-means on the 5,852 real customers with raw, standardised, logged and logged-then-standardised columns. */
(function () {
  'use strict';
  const { stage, side } = UI.shell('clustering/features-decide');
  const h = UI.h, R0 = ML.retail(), X6 = R0.X6, N = R0.n;
  const RFM = X6.map((r) => [r[0], r[1], r[2]]), RFMI = X6.map((r) => [r[0], r[1], r[2], r[3]]);
  const PLANE = X6.map((r) => [Math.log1p(r[1]), Math.log1p(r[2])]); // where a customer is drawn: log(1 + orders), log(1 + spend), whatever the treatment
  const NINIT = 5, SAMPLE = 1500, SEED0 = 2;
  const TREAT = [{ value: 'raw', label: 'Raw' }, { value: 'std', label: 'Standardised' }, { value: 'log', label: 'Log' }, { value: 'logstd', label: 'Log, then standardised' }];
  const TNAME = { raw: 'raw numbers', std: 'standardised', log: 'log only', logstd: 'log, then standardised' };
  const PIN = { 'raw|4': 'kmeans4_raw', 'std|4': 'kmeans4_std', 'logstd|4': 'kmeans4_log', 'logstd|5': 'kmeans5_log' }; // the scikit-learn fits quoted in class
  const WHY = {
    raw: 'Distance adds days, orders and pounds as they are. One pound counts as much as one day, and spend runs up to £608,822, so spend decides almost everything and the other two columns are ignored.',
    std: 'Each column is shifted to mean 0 and scaled to spread 1, so the three columns now count equally. But each is still very skewed: the biggest customer sits over 41 spreads above the average spend, so a few giants still form clusters of their own.',
    log: 'log(1 + x) pulls the long tails in, so the skew falls to between −0.55 and 1.00 and nothing is off by a factor of thousands any more. The three spreads are still not equal (about 1.6, 0.8 and 1.4), so recency has the biggest say, about half of the squared distance.',
    logstd: 'Log first (cures the skew), then standardise (equal weight for each column). Every column has skew near 0 to 1 and spread 1, so no column and no giant customer dominates the distance. This is the treatment used in class from now on.',
  };
  let treat = 'raw', K = 4, items = false, mode = 'fresh', seed = SEED0, cur = null;

  /* ---------- the data in each treatment ---------- */
  const prepCache = {};
  function prep(t, withItems) {
    const key = t + (withItems ? '+i' : ''); if (prepCache[key]) return prepCache[key];
    const rows = withItems ? RFMI : RFM; let X;
    if (t === 'raw') X = rows; else if (t === 'std') X = ML.logStd(rows, { log: false }).Z; else if (t === 'log') X = rows.map((r) => r.map(Math.log1p)); else X = ML.logStd(rows).Z;
    const d = rows[0].length, stats = [];
    for (let j = 0; j < d; j++) {
      const col = X.map((r) => r[j]); let m = 0; col.forEach((v) => { m += v; }); m /= N; let v2 = 0, mx = -Infinity; col.forEach((v) => { v2 += (v - m) * (v - m); if (v > mx) mx = v; });
      stats.push({ sd: Math.sqrt(v2 / N), var: v2 / N, skew: ML.skewness(col), maxZ: (mx - m) / Math.sqrt(v2 / N) });
    }
    const tot = stats.reduce((s, q) => s + q.var, 0); stats.forEach((q) => { q.share = q.var / tot; });
    return (prepCache[key] = { X, stats });
  }
  /** number the clusters from the highest median spend, empty clusters last, so colours and table rows keep a stable meaning */
  function byValue(labels, k) {
    const g = Array.from({ length: k }, () => []); labels.forEach((l, i) => g[l].push(X6[i][2]));
    const med = g.map((a) => (a.length ? ML.median(a) : -Infinity)), order = med.map((m, i) => i).sort((a, b) => med[b] - med[a] || a - b), map = new Array(k); order.forEach((o, nw) => { map[o] = nw; });
    return labels.map((l) => map[l]);
  }
  const fitCache = new Map();
  function fitFresh(t, withItems, k, sd) {
    const key = [t, withItems ? 1 : 0, k, sd].join('|'); if (fitCache.has(key)) return fitCache.get(key);
    const P = prep(t, withItems), r = ML.kmeans(P.X, k, { nInit: NINIT, seed: sd }), f = { labels: byValue(r.labels, k), inertia: r.inertia, X: P.X, stats: P.stats, key };
    if (fitCache.size > 80) fitCache.delete(fitCache.keys().next().value); fitCache.set(key, f); return f;
  }
  const pinCache = {};
  function fitPinned(t, k) {
    const name = PIN[t + '|' + k]; if (!name) return null; if (pinCache[name]) return pinCache[name];
    const P = prep(t, false), r = ML.kmeansPredict(ML.retailPinned(name), P.X);
    return (pinCache[name] = { labels: byValue(r.labels, k), inertia: r.inertia, X: P.X, stats: P.stats, key: 'class|' + name });
  }
  const fullSil = (f) => { if (f.silAll == null) f.silAll = ML.silhouette(f.X, f.labels); return f.silAll; };

  /* ---------- controls ---------- */
  const pb = UI.predict(side, { title: 'Predict first', q: 'The same 5,852 customers, three columns (days since the last order, number of orders, total spend), K-means with K = 4. Which preparation gives the <b>highest silhouette</b>? (The silhouette is a score from −1 to 1: higher means tighter, better separated clusters.)',
    options: ['Raw numbers', 'Standardised', 'Log, then standardised'], answer: 0, reveal: 'Press a button to see the answer.',
    onReveal() { treat = 'raw'; K = 4; items = false; mode = 'fresh'; tSeg.set('raw'); kS.set(4); itemBox.set(false); fSeg.set('fresh'); update(); pb.querySelector('.reveal').innerHTML = revealText(); } });
  function revealText() {
    const a = fitPinned('raw', 4), b = fitPinned('std', 4), c = fitPinned('logstd', 4), sz = (f) => ML.clusterSizes(f.labels, 4).map(CLU.n).join(' / ');
    return '<b>Raw numbers.</b> In the class run (scikit-learn, all ' + CLU.n(N) + ' customers) the silhouettes are <b>' + UI.f(fullSil(a), 3) + '</b> raw, <b>' + UI.f(fullSil(b), 3) + '</b> standardised and <b>' + UI.f(fullSil(c), 3) + '</b> log then standardised. But the raw clusters hold ' + sz(a) + ' customers: ' + CLU.pct(Math.max.apply(null, ML.clusterSizes(a.labels, 4)) / N, 1) + ' of the customers are in one cluster. The silhouette is an average over customers, and almost all of them sit in one tight cluster far from the giants, so the average is high. It does not ask whether the clusters are useful. Log then standardised scores lowest and gives the four clusters of ' + sz(c) + ' customers. The page now shows raw at K = 4: read the sizes, then the profile.';
  }
  const c1 = UI.panel(side, 'Choose the features');
  UI.note(c1, '<b>What to look at:</b> the cluster sizes and the warning line first, then the profile table, and the silhouette last.');
  const tSeg = UI.seg(c1, { label: 'Treatment of the three columns', options: TREAT, value: treat, onChange(v) { treat = v; update(); } });
  const kS = UI.slider(c1, { label: 'Number of clusters K', min: 2, max: 8, step: 1, value: K, fmt: (v) => String(Math.round(v)), onInput(v) { K = Math.round(v); schedule(); } });
  const itemBox = UI.check(c1, { label: 'Add a fourth column: items', value: items, help: 'Items = how many different products the customer bought. It moves with orders and spend (correlation 0.68 and 0.75 after the log), so it counts the size of the customer again.', onChange(v) { items = v; update(); } });
  const fSeg = UI.seg(c1, { label: 'Which fit to show', options: [{ value: 'fresh', label: 'Fresh fit' }, { value: 'class', label: 'Class run' }], value: mode, onChange(v) { mode = v; update(); } });
  const fitHelp = h('div', { class: 'help' }); fSeg.el.append(fitHelp);
  UI.buttons(c1, [{ id: 'new', label: 'Another random start', primary: true, title: 'Run K-means again from other random starting centres (5 starts, the best is kept)', onClick() { seed++; mode = 'fresh'; fSeg.set('fresh'); update(); } }, { id: 'reset', label: 'Reset', onClick() { treat = 'raw'; K = 4; items = false; mode = 'fresh'; seed = SEED0; tSeg.set('raw'); kS.set(4); itemBox.set(false); fSeg.set('fresh'); update(); } }]);
  UI.note(c1, 'K-means++ starts, 5 starts per fit, seeded. A fresh fit starts from other random centres than the class run (scikit-learn, 10 starts), so it can differ a little: the big clusters by a few dozen customers, the tiny ones by a few.');

  const c2 = UI.panel(side, 'Readouts');
  const RD = UI.read(c2, [
    { id: 'fit', label: 'Showing' }, { id: 'sizes', label: 'Customers per cluster' }, { id: 'largest', label: 'Largest cluster' }, { id: 'smallest', label: 'Smallest cluster' },
    { id: 'sil', label: 'Silhouette (1,500 sample)', title: 'Computed on 1,500 customers chosen at random once (the same ones every time), to keep the page quick.' },
    { id: 'silAll', label: 'Silhouette (all 5,852)', title: 'The exact value on every customer. It appears a moment after you stop changing a control.' },
    { id: 'inertia', label: 'Inertia', title: 'Sum of squared distances to the cluster centres, in the units of the features. It depends on the units, so you cannot compare it between treatments.' },
    { id: 'ariClass', label: 'ARI with the class run', title: 'Adjusted Rand index between this fresh fit and the class fit: 1 means the same clusters, about 0 means no more alike than chance.' },
    { id: 'ariItems', label: 'ARI with and without items', title: 'Adjusted Rand index between the clusters found with items and without it (same seed, same K). 1 means adding items changed nothing. It shows only when the items box is ticked.' },
    { id: 'cls', label: 'Class run at this setting' }]);
  const silNote = UI.note(c2, 'The silhouette is computed on a fixed sample of 1,500 customers, so it can be about 0.01 away from the value on all customers (in tests it was within 0.013 of the exact value, on average 0.005).');

  /* ---------- the stage ---------- */
  const P = UI.plotCard(stage, 'The customers, on log axes', { xlim: [0.5, 6.1], ylim: [1.2, 13.7], aspectFn: (w) => (w < 520 ? 1.12 : 1.55), margin: { l: 56, r: 12, t: 12, b: 44 }, hover: true, label: 'Customers on log orders against log spend' },
    'Each dot is a customer. Both axes are logarithmic (they show log(1 + value)) whatever treatment you chose, because on plain axes nearly all the customers would sit in one corner. The treatment changes which clusters K-means finds, not where a customer is drawn. Recency is not on this plot, so clusters can overlap here. Stars mark the median customer of each cluster. Hover a dot to read the customer.');
  const legendBox = h('div'); P.card.insertBefore(legendBox, P.cap);
  const row = h('div', { class: 'row' }); stage.append(row);
  const bars = CLU.sizeBars(row, { title: 'Customers per cluster' });
  const useNote = UI.note(bars.el, '', 'callout');
  const colCard = UI.panel(row, 'What the distance listens to');
  const colTable = h('tbody'), colTbl = h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'Skew, spread and share of the squared distance of each column in this treatment' }),
    h('thead', null, h('tr', null, ['Column', 'Skew', 'Spread (sd)', 'Share of squared distance', 'Largest value, in spreads above the mean'].map((t) => h('th', { scope: 'col', text: t })))), colTable);
  colCard.append(h('div', { class: 'tablewrap' }, colTbl)); const whyNote = UI.note(colCard, '');
  const prof = h('section', { class: 'card panel' }, h('h3', { text: 'Profile of each cluster, in the original units (medians)' })); stage.append(prof);
  const pt = CLU.profileTable(prof, { sortBy: 2 });
  UI.note(prof, 'Medians, not means: a few giant spenders would drag a mean far away. The numbers are always in days, orders and pounds, whatever treatment made the clusters. A cluster is useful when a team could act on it: ask what each row says about the customers and whether it has enough of them.');

  /* ---------- compute and show ---------- */
  const fmtShare = (x) => (x < 0.0001 ? '<0.01%' : x < 0.01 ? (100 * x).toFixed(2) + '%' : (100 * x).toFixed(1) + '%');
  const fmtInertia = (x) => (x >= 1e7 ? x.toExponential(2).replace('e+', ' × 10^') : CLU.n(x));
  function compute() {
    const pin = fitPinned(treat, K), usePin = mode === 'class' && !items && pin, f = usePin ? pin : fitFresh(treat, items, K, seed);
    const sizes = ML.clusterSizes(f.labels, K), profile = ML.clusterProfile(RFM, f.labels, K), idx = Array.from({ length: K }, () => []);
    f.labels.forEach((l, i) => idx[l].push(i));
    const pts = idx.map((a) => a.map((i) => PLANE[i])), med = idx.map((a) => (a.length ? [ML.median(a.map((i) => PLANE[i][0])), ML.median(a.map((i) => PLANE[i][1]))] : [NaN, NaN]));
    const sil = ML.silhouette(f.X, f.labels, { sample: SAMPLE, seed: 1 });
    cur = { f, usePin: !!usePin, pin, sizes, profile, pts, med, sil, idx };
  }
  function update() {
    compute(); const { f, sizes, profile, pin } = cur, mx = Math.max.apply(null, sizes), mn = Math.min.apply(null, sizes.filter((s) => s > 0));
    // the class run exists only for some settings
    const avail = !!pin && !items; fSeg.el.querySelectorAll('input[value=class]').forEach((i) => { i.disabled = !avail; });
    if (!avail && mode === 'class') { mode = 'fresh'; fSeg.set('fresh'); }
    fitHelp.textContent = avail ? 'The class run is the scikit-learn fit shown in the slides for this setting.' : 'No class run is stored for this setting (it exists for K = 4 raw, standardised, log then standardised, and K = 5 log then standardised, without items).';
    RD.set('fit', cur.usePin ? 'Class run (scikit-learn)' : 'Fresh fit, seed ' + seed);
    RD.set('sizes', sizes.map(CLU.n).join(' / ')); RD.set('largest', CLU.pct(mx / N, 1) + ' (' + CLU.n(mx) + ')', mx / N > 0.8 ? 'bad' : ''); RD.set('smallest', CLU.n(mn) + (mn === 1 ? ' customer' : ' customers'), mn < 30 ? 'bad' : '');
    RD.set('sil', isFinite(cur.sil) ? UI.f(cur.sil, 3) : '–'); RD.set('inertia', fmtInertia(f.inertia));
    RD.set('silAll', f.silAll != null ? UI.f(f.silAll, 3) : '…'); scheduleFull();
    if (!items && !cur.usePin && pin) { const a = ML.ari(f.labels, pin.labels); RD.set('ariClass', UI.f(a, 3)); } else RD.set('ariClass', cur.usePin ? '1.000 (it is the class run)' : '–');
    if (items) { const base = fitFresh(treat, false, K, seed); RD.set('ariItems', UI.f(ML.ari(f.labels, base.labels), 3)); } else RD.set('ariItems', '–');
    RD.set('cls', pin ? ML.clusterSizes(pin.labels, K).map(CLU.n).join(' / ') + (pin.silAll != null ? ', silhouette ' + UI.f(pin.silAll, 3) : ', silhouette …') : 'not stored for this setting');
    bars.set(sizes);
    legendBox.replaceChildren(); CLU.legend(legendBox, K);
    // usefulness line
    const warn = [];
    if (mn < 30) warn.push('the smallest cluster has only ' + CLU.n(mn) + ' customers: too few to run a campaign for');
    if (mx / N > 0.8) warn.push('one cluster holds ' + CLU.pct(mx / N, 1) + ' of the customers: that is hardly a segmentation');
    useNote.innerHTML = '<b>Is it useful?</b> The largest cluster holds <b>' + CLU.pct(mx / N, 1) + '</b> of the customers and the smallest has <b>' + CLU.n(mn) + '</b>. ' +
      (warn.length ? '<b style="color:var(--bad)">Warning: ' + warn.join('; and ') + '.</b> A high silhouette does not repair that.' : '<span style="color:var(--good)"><b>Both checks pass</b></span> (every cluster has at least 30 customers and none holds more than 80%). That is only the minimum: read the profile table to see whether the clusters differ in ways a team can use.');
    // what the distance listens to
    const names = ['Recency', 'Frequency', 'Monetary', 'Items'], st = f.stats; colTable.textContent = '';
    st.forEach((q, j) => colTable.append(h('tr', null, h('td', { text: names[j] }), h('td', { text: UI.f(q.skew, 2).replace('-', '−') }), h('td', { text: CLU.sig(q.sd) }), h('td', { text: fmtShare(q.share) }), h('td', { text: UI.f(q.maxZ, 1) }))));
    whyNote.innerHTML = '<b>' + TNAME[treat].charAt(0).toUpperCase() + TNAME[treat].slice(1) + '.</b> ' + WHY[treat] + (items ? ' Items is a fourth column: the three columns that measure how big the customer is (orders, spend, items) now hold ' + fmtShare(st[1].share + st[2].share + st[3].share) + ' of the squared distance, and recency only ' + fmtShare(st[0].share) + '.' : '');
    pt.set(profile);
    P.plot.setLabel('Customers on log orders against log spend, coloured by cluster, ' + TNAME[treat] + ', K = ' + K + ': cluster sizes ' + sizes.map(CLU.n).join(', '));
    P.plot.redraw();
  }
  const schedule = UI.throttle(update);
  let silTimer = 0;
  /** the exact silhouettes (about 70 ms each) are computed a moment after you stop changing a control, so dragging stays smooth */
  function scheduleFull() {
    clearTimeout(silTimer); const f = cur.f, pin = cur.pin; if (f.silAll != null && (!pin || pin.silAll != null)) return;
    silTimer = setTimeout(() => {
      if (!cur || cur.f !== f) return; const v = fullSil(f); RD.set('silAll', UI.f(v, 3));
      if (pin && cur.pin === pin) { const w = fullSil(pin); RD.set('cls', ML.clusterSizes(pin.labels, K).map(CLU.n).join(' / ') + ', silhouette ' + UI.f(w, 3)); }
    }, 280);
  }

  /* ---------- the plot ---------- */
  const XT = [1, 2, 5, 10, 20, 50, 100, 300], YT = [10, 100, 1000, 10000, 100000];
  const money = (v) => (v >= 1000 ? '£' + v / 1000 + 'k' : '£' + v);
  P.plot.draw = (p) => {
    if (!cur) return; const col = p.col;
    p.axes({ xticks: XT.map(Math.log1p), yticks: YT.map(Math.log1p), xfmt: (v) => CLU.n(Math.expm1(v)), yfmt: (v) => money(Math.round(Math.expm1(v))), xlabel: 'orders (log scale)', ylabel: 'total spend (log scale)' });
    const order = cur.sizes.map((s, k) => k).sort((a, b) => cur.sizes[b] - cur.sizes[a]); // big clusters first, tiny ones on top
    order.forEach((k) => { const n = cur.sizes[k]; if (!n) return; CLU.scatter(p, cur.pts[k], new Array(n).fill(k), { r: n < 60 ? 6.5 : 2.9, alpha: n < 60 ? 0.97 : 0.78 }); });
    CLU.centres(p, cur.med, { r: 7.5 });
  };
  P.plot.on('hover', (e) => {
    if (!cur) return; let best = -1, bd = 14 * 14;
    for (let i = 0; i < N; i++) { const dx = P.plot.X(PLANE[i][0]) - e.px, dy = P.plot.Y(PLANE[i][1]) - e.py, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
    if (best < 0) return UI.tip.hide(); const r = X6[best];
    UI.tip.show('<b>Customer ' + R0.ids[best] + '</b>, cluster ' + (cur.f.labels[best] + 1) + '<br>last order ' + CLU.n(r[0]) + ' days ago<br>' + CLU.n(r[1]) + (r[1] === 1 ? ' order' : ' orders') + ', ' + CLU.money(r[2]) + ' spent', e.cx, e.cy);
  });
  window.addEventListener('themechange', () => { legendBox.replaceChildren(); CLU.legend(legendBox, K); });
  update();
})();
