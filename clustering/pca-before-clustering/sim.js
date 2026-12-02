/* PCA before clustering: cluster the six customer features directly, or only their first few principal components? How many components keep the
 * structure, what each one means (loadings), how close the clusterings are (adjusted Rand index) and how whitening changes the answer. */
(function () {
  'use strict';
  const { stage, side } = UI.shell('clustering/pca-before-clustering');
  const h = UI.h, NI = 5, NSEED = 20, SILN = 1500;
  const FEAT = ['Recency', 'Frequency', 'Monetary', 'Items', 'AOV', 'Tenure'], SHORT = ['Rec.', 'Freq.', 'Mon.', 'Items', 'AOV', 'Ten.'];
  let nc = 3, whiten = false, K = 5, seed = 7, gen = 0, job = null, seedJob = null, scan = null, spread = null;

  /* ---------- data: six logged and standardised features, their PCA, and a cache of K-means runs ---------- */
  const Z6 = ML.retailLogStd('all').Z, Z3 = ML.retailLogStd('rfm').Z, N = Z6.length;
  const full = ML.pcaScores(Z6, 6), PS = full.scores, LOAD = full.loadings, RATIO = full.ratio, CUM = full.cum, VAL = full.values;
  const CORR = ML.corrMatrix(Z6);
  const spaces = {}, cache = new Map();
  const space = (c, w) => spaces[(w ? 'w' : 'p') + c] || (spaces[(w ? 'w' : 'p') + c] = ML.pcaScores(Z6, c, { whiten: w }).scores);
  const flat2 = { p: PS.map((r) => [r[0], r[1]]), w: PS.map((r) => [r[0] / Math.sqrt(VAL[0]), r[1] / Math.sqrt(VAL[1])]) };
  /** number the clusters by the mean of PC1 (small to large) so the colours stay in the same order from one setting to the next */
  function tidy(lab, k) {
    const s = new Array(k).fill(0), n = new Array(k).fill(0); lab.forEach((c, i) => { s[c] += PS[i][0]; n[c]++; });
    const rank = []; s.map((v, i) => [n[i] ? v / n[i] : Infinity, i]).sort((a, b) => a[0] - b[0]).forEach((e, r) => { rank[e[1]] = r; });
    return lab.map((c) => rank[c]);
  }
  /** K-means (K-means++, 5 starts) in one of the spaces: 'six', 'rfm', 'p3' (3 plain components), 'w3' (3 whitened components) */
  function labelsFor(key, k, sd) {
    const ck = key + '|' + k + '|' + sd, hit = cache.get(ck); if (hit) return hit;
    const X = key === 'six' ? Z6 : key === 'rfm' ? Z3 : space(+key.slice(1), key[0] === 'w');
    const l = tidy(ML.kmeans(X, k, { nInit: NI, seed: sd }).labels, k); cache.set(ck, l); return l;
  }
  const fa = (v) => (Math.abs(v) < 0.0005 ? '0.000' : CLU.f(v, 3));
  const pcs = (c, w) => (w ? 'whitened' : 'plain') + ' ' + c + (c === 1 ? ' PC' : ' PCs');

  /* ---------- side column ---------- */
  const box = UI.predict(side, { title: 'Predict first', q: 'You keep only the first few principal components of the six customer features. <b>How many do you need to keep 90% of the variance, and will K-means (K = 5) find different customer groups?</b>',
    options: ['1, and the groups change a lot', '2, and the groups change a little', '3, and the groups hardly change', '5, and the groups are identical'], answer: 2, reveal: 'Press a button to see the answer.',
    onReveal() { nc = 3; whiten = false; K = 5; cS.set(3); kS.set(5); wC.set(false); const t = revealText(); update(); startScan(); box.querySelector('.reveal').innerHTML = t; } });
  function revealText() {
    const a = ML.ari(labelsFor('six', 5, seed), labelsFor('p3', 5, seed));
    return '<b>3 components, and the groups hardly change.</b> PC1, PC2 and PC3 keep ' + CLU.pct(CUM[2], 1) + ' of the variance (two keep ' + CLU.pct(CUM[1], 1) + '). K-means on these 3 columns and K-means on all 6 features give almost the same customer groups: the adjusted Rand index is <b>' + fa(a) + '</b> here (1 means identical groups; the class run gave 0.946). The page has set the controls to 3 plain components and K = 5.';
  }
  const c1 = UI.panel(side, 'Controls');
  const cS = UI.slider(c1, { label: 'Components kept', min: 1, max: 6, step: 1, value: nc, fmt: (v) => String(Math.round(v)), help: 'Six components keep every bit of information: it is the same six features, only rotated.', onInput(v) { nc = Math.round(v); update(); } });
  const wC = UI.check(c1, { label: 'Whiten: give every kept component variance 1', value: whiten, help: 'Whitening divides each component by its standard deviation, so a tiny component counts as much as PC1.', onChange(v) { whiten = v; update(); } });
  const kS = UI.slider(c1, { label: 'Number of clusters K', min: 2, max: 8, step: 1, value: K, fmt: (v) => String(Math.round(v)), onInput(v) { K = Math.round(v); update(); startScan(); } });
  const bt = UI.buttons(c1, [{ id: 'seed', label: 'New random start', onClick() { seed++; update(); startScan(); } }, { id: 'spread', label: 'Repeat with ' + NSEED + ' seeds', primary: true, onClick() { startSeeds(); } }]);
  UI.note(c1, 'K-means starts from random points, so every run can land a little differently. Each K-means fit here uses K-means++ and keeps the best of ' + NI + ' starts, on all 5,852 customers.');
  const c2 = UI.panel(side, 'What this setting gives');
  const R = UI.read(c2, [{ id: 'kept', label: 'Variance kept' }, { id: 'a6', label: 'ARI: six features vs this' }, { id: 'arfm', label: 'ARI: R, F, M only vs this' }, { id: 'a6rfm', label: 'ARI: six features vs R, F, M only' },
    { id: 'sil', label: 'Silhouette in the space clustered' }, { id: 'inertia', label: 'Inertia in the space clustered' }, { id: 'sizes', label: 'Smallest / largest cluster' }, { id: 'seed', label: 'Seed' }]);
  const DT = c2.querySelectorAll('dl.read dt');
  const pg = UI.progress(c2);
  UI.note(c2, '<b>ARI</b> (adjusted Rand index) compares two clusterings of the same customers: 1 means the same groups, about 0 means no more alike than chance. Cluster numbers do not matter. Each ARI above names its exact pair.');

  /* ---------- stage: correlation, scree, loadings, scatter, ARI ---------- */
  stage.classList.add('pbc');
  const st = h('style', { text: '.pbc td.cur { background: var(--mid); font-weight: 700; } @media (max-width: 480px) { .pbc table.t.compact { font-size: 11px; } .pbc table.t.compact th, .pbc table.t.compact td { padding: 4px 1px; } } .pbc .wbar { display: grid; grid-template-columns: 3.2rem minmax(0, 1fr) 7.5rem; gap: 8px; align-items: center; font-size: 13.5px; margin: 6px 0; } .pbc .wbar i { display: block; height: 12px; border-radius: 4px; background: var(--c1); min-width: 2px; } .pbc .wbar .tr { height: 12px; background: var(--grid); border-radius: 4px; overflow: hidden; } .pbc td.tint { color: var(--ink); } .pbc .dim td { opacity: .5; }' }); document.head.append(st);

  const corrCard = EVU.card(stage, '1. Why PCA: the logged features overlap');
  const corrWrap = h('div', { class: 'tablewrap' }); corrCard.append(corrWrap);
  UI.note(corrCard, 'Correlation between the six logged and standardised features. <b>Frequency</b> = orders, <b>Monetary</b> = total spend, <b>Items</b> = distinct products, <b>AOV</b> = average order value (spend per order), <b>Tenure</b> = days since the first order. Orders, spend and items are all "how big is this customer": K-means would count that one idea about three times. PCA gathers it into one component.', 'callout');

  const scree = UI.plotCard(stage, '2. Scree plot: how much variance each component keeps', { xlim: [0.4, 6.6], ylim: [0, 1.1], aspect: 1.9, margin: { l: 52, r: 14, t: 14, b: 44 }, hover: true, label: 'Scree plot' },
    'Bars: the share of the total variance of each component. Line: the running total. Click a bar to keep that many components. Components after PC4 hold under 4% of the variance together.');
  UI.legend(scree.card, [{ label: 'kept component', color: UI.colors().c[0], shape: 'square' }, { label: 'dropped component', color: UI.colors().axis, shape: 'square' }, { label: 'running total', color: UI.colors().c[1], shape: 'diamond' }, { label: '90% line', color: UI.colors().muted, shape: 'dash' }]);

  const loadCard = EVU.card(stage, '3. Loadings: what each component is made of');
  const loadWrap = h('div', { class: 'tablewrap' }); loadCard.append(loadWrap);
  UI.note(loadCard, '<b>Signs are arbitrary.</b> Flip every number in one row and you describe the same direction: the page only makes the largest loading of each row positive. So read the <i>sizes</i>, and which features in the <i>same row</i> pull together (same sign) or against each other (opposite signs). Do not compare signs between rows.', 'callout');
  const wTitle = h('h4', { text: 'How much each kept component counts when K-means measures distance', style: { margin: '14px 0 2px', fontSize: '14px', color: 'var(--ink2)' } }), wBox = h('div'); loadCard.append(wTitle, wBox);
  const wNote = UI.note(loadCard, '', '');

  const row = h('div', { class: 'row' }); stage.append(row);
  const sc = UI.plotCard(row, '4. The customers on PC1 and PC2, coloured by cluster', { xlim: [-6, 5], ylim: [-4, 3], aspect: 1.2, equal: true, margin: { l: 50, r: 12, t: 12, b: 44 }, label: 'Customers on PC1 and PC2' },
    'Colours come from K-means on the kept components, which can use more than the two axes drawn here. With 1 component kept the groups are vertical slices.');
  const legBox = h('div'); sc.card.append(legBox);
  const sizes = CLU.sizeBars(row, { title: 'Cluster sizes on the kept components' });

  const ariCard = UI.plotCard(stage, '5. How close is the clustering on components to the clustering on all six features?', { xlim: [0.6, 6.4], ylim: [-0.08, 1.1], aspect: 1.9, margin: { l: 52, r: 14, t: 14, b: 44 }, label: 'Adjusted Rand index against the number of components kept' },
    'Each dot is one K-means fit at your K and seed, compared with K-means on all six features at the same seed. Plain components rise to 1 because six rotated features are the same data. Whitened components do not come back.');
  UI.legend(ariCard.card, [{ label: 'plain components vs six features', color: UI.colors().c[0], shape: 'circle' }, { label: 'whitened components vs six features', color: UI.colors().c[1], shape: 'triangle' }, { label: 'your setting', color: UI.colors().ink, shape: 'circle' }]);
  const tbl = EVU.table(ariCard.card, ['Components', 'Plain PCs vs six features', 'Whitened PCs vs six features', 'Plain PCs vs whitened PCs', 'Plain PCs vs R, F, M only'], [], { cls: 'compact', caption: 'Adjusted Rand index of each pair of clusterings for 1 to 6 components' });
  const tNote = UI.note(ariCard.card, 'Computing…', 'callout');

  const spCard = UI.plotCard(stage, '6. How much does the answer move with the random start?', { xlim: [0, 1], ylim: [-0.6, 1.6], aspectFn: (w) => (w < 520 ? 1.4 : 2.6), margin: { l: 16, r: 14, t: 10, b: 44 }, label: 'Adjusted Rand index over seeds' },
    'Press "Repeat with ' + NSEED + ' seeds" in the controls. Top row: your setting against the six-feature clustering. Bottom row: K-means on the six features against K-means on the six features with the next seed, so it shows how much the answer moves by chance alone.');
  const pg2 = UI.progress(spCard.card), spNote = UI.note(spCard.card, 'Not run yet.', 'callout');

  const clsCard = EVU.card(stage, '7. The class run (scikit-learn, K = 5, one fit), reproduced from the stored cluster centres');
  const pinSix = ML.kmeansPredict(ML.retailPinned('kmeans5_six'), Z6), pinP3 = ML.kmeansPredict(ML.retailPinned('kmeans5_pc3'), space(3, false)), pinW3 = ML.kmeansPredict(ML.retailPinned('kmeans5_pc3_whitened'), space(3, true));
  EVU.table(clsCard, ['Pair of clusterings', 'ARI', 'Cluster sizes of the second one'], [
    ['Six features vs plain 3 PCs', fa(ML.ari(pinSix.labels, pinP3.labels)), pinP3.counts.map(CLU.n).join(' / ')],
    ['Plain 3 PCs vs whitened 3 PCs', fa(ML.ari(pinP3.labels, pinW3.labels)), pinW3.counts.map(CLU.n).join(' / ')],
    ['Six features vs whitened 3 PCs', fa(ML.ari(pinSix.labels, pinW3.labels)), pinW3.counts.map(CLU.n).join(' / ')]], { cls: 'compact', caption: 'Adjusted Rand index of the class run' });
  UI.note(clsCard, 'These are the numbers on the slides. Your own fits above vary a little with the seed. Whitening all six components gave 0.284 against the six-feature clustering in the class run: set Components kept to 6 and tick Whiten to see about the same.', 'callout');

  /* ---------- drawing ---------- */
  let cur = null;
  /** the two reference clusterings are computed by the scan job after a change of K or seed, so the page answers at once with its own fit */
  const peek = (key, k, sd) => cache.get(key + '|' + k + '|' + sd);
  function update() {
    const key = (whiten ? 'w' : 'p') + nc, X = space(nc, whiten), labs = labelsFor(key, K, seed), six = peek('six', K, seed), rfm = peek('rfm', K, seed);
    const sz = ML.clusterSizes(labs, K), sil = ML.silhouette(X, labs, { sample: SILN, seed: 1 }), inertia = ML.inertia(X, labs);
    cur = { labs, sz, a6: six ? ML.ari(six, labs) : NaN, arfm: rfm ? ML.ari(rfm, labs) : NaN, a6rfm: six && rfm ? ML.ari(six, rfm) : NaN };
    DT[1].textContent = 'ARI: six features vs ' + pcs(nc, whiten); DT[2].textContent = 'ARI: R, F, M only vs ' + pcs(nc, whiten);
    const fb = (v) => (isFinite(v) ? fa(v) : '…');
    R.set('kept', CLU.pct(CUM[nc - 1], 1) + ' (' + nc + ' of 6)'); R.set('a6', fb(cur.a6), cur.a6 >= 0.9 ? 'good' : cur.a6 < 0.6 ? 'bad' : 'warn'); R.set('arfm', fb(cur.arfm)); R.set('a6rfm', fb(cur.a6rfm));
    R.set('sil', fa(sil)); R.set('inertia', CLU.n(inertia)); const mn = Math.min.apply(null, sz), mx = Math.max.apply(null, sz); R.set('sizes', CLU.n(mn) + ' / ' + CLU.n(mx), mn < 30 ? 'warn' : ''); R.set('seed', String(seed));
    sizes.set(sz); legBox.textContent = ''; CLU.legend(legBox, K);
    renderLoadings(); renderWeights(); renderScan();
    scree.plot.redraw(); sc.plot.redraw(); ariCard.plot.redraw(); spCard.plot.redraw();
  }

  function renderCorr() {
    const col = UI.colors(), head = h('tr', null, h('th', { scope: 'col', text: '' }), SHORT.map((f) => h('th', { scope: 'col', text: f })));
    const body = CORR.map((r, i) => h('tr', null, h('th', { scope: 'row', text: FEAT[i], style: { textAlign: 'left', fontWeight: 600, color: 'var(--ink2)' } }), r.map((v, j) => h('td', { class: 'tint', text: i === j ? '1' : CLU.f(v, 2), style: { background: i === j ? 'transparent' : UI.alpha(v > 0 ? col.c[0] : col.c[1], Math.min(0.75, Math.abs(v) * 0.75)), fontWeight: Math.abs(v) >= 0.7 && i !== j ? 700 : 400 } }))));
    corrWrap.textContent = ''; corrWrap.append(h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'Correlation between the six logged and standardised features' }), h('thead', null, head), h('tbody', null, body)));
  }
  const MEAN = ['how big a customer is (orders, spend and items are high together, recency low)', 'how long ago (first order and last order are both old)', 'basket size (average order value)', 'how many different products', 'a small mix of the rest', 'almost nothing (0.05% of the variance)'];
  function renderLoadings() {
    const col = UI.colors(), dim = (j) => (j < nc ? {} : { opacity: 0.45 });
    const head = h('tr', null, h('th', { scope: 'col', text: '' }), LOAD.map((_, j) => h('th', { scope: 'col', text: 'PC' + (j + 1), style: dim(j) })));
    const rows = [h('tr', null, h('th', { scope: 'row', text: 'Variance', style: { textAlign: 'left', fontWeight: 600, color: 'var(--ink2)' } }), RATIO.map((v, j) => h('td', { text: CLU.pct(v, v < 0.01 ? 2 : 1), style: dim(j) }))),
      h('tr', null, h('th', { scope: 'row', text: 'Sum so far', style: { textAlign: 'left', fontWeight: 600, color: 'var(--ink2)' } }), CUM.map((v, j) => h('td', { text: CLU.pct(v, 1), style: dim(j) }))),
      h('tr', null, h('th', { scope: 'row', text: 'Kept?', style: { textAlign: 'left', fontWeight: 600, color: 'var(--ink2)' } }), LOAD.map((_, j) => h('td', { text: j < nc ? 'kept' : 'dropped', style: Object.assign({ fontWeight: j < nc ? 700 : 400 }, dim(j)) })))];
    FEAT.forEach((f, i) => rows.push(h('tr', null, h('th', { scope: 'row', text: f, style: { textAlign: 'left', fontWeight: 600, color: 'var(--ink2)' } }), LOAD.map((r, j) => h('td', { class: 'tint', text: CLU.signed(r[i], 2), style: Object.assign({ background: UI.alpha(r[i] > 0 ? col.c[0] : col.c[1], Math.min(0.8, Math.abs(r[i]) * 0.9)), fontWeight: Math.abs(r[i]) >= 0.4 ? 700 : 400 }, dim(j)) })))));
    loadWrap.textContent = ''; loadWrap.append(h('table', { class: 't compact' }, h('caption', { class: 'sr-only', text: 'Variance and loadings of the six components on the six features' }), h('thead', null, head), h('tbody', null, rows)),
      h('dl', { class: 'ls-vocab pbc-mean', style: { margin: '10px 2px 0', gridTemplateColumns: 'minmax(3rem, 4rem) 1fr', fontSize: '14px' } }, MEAN.map((t, j) => [h('dt', { text: 'PC' + (j + 1) }), h('dd', { text: t })])));
  }
  function renderWeights() {
    const tot = RATIO.slice(0, nc).reduce((a, b) => a + b, 0); wBox.textContent = '';
    for (let j = 0; j < nc; j++) {
      const share = whiten ? 1 / nc : RATIO[j] / tot;
      wBox.append(h('div', { class: 'wbar' }, h('b', { text: 'PC' + (j + 1) }), h('div', { class: 'tr', 'aria-hidden': 'true' }, h('i', { style: { width: (100 * share) + '%', background: CLU.cssVar(j) } })), h('span', { text: CLU.pct(share, 1) })));
    }
    wTitle.textContent = 'How much each kept component counts when K-means measures distance (' + (whiten ? 'whitened' : 'plain') + ')';
    wNote.innerHTML = whiten ? '<b>Whitened:</b> every kept component counts the same, ' + CLU.pct(1 / nc, 1) + ' each, whatever its variance. PC' + nc + ' holds ' + CLU.pct(RATIO[nc - 1], 1) + ' of the variance and PC1 holds ' + CLU.pct(RATIO[0], 1) + ', yet they now count equally.' : '<b>Plain:</b> a component counts in proportion to its variance, so PC1 dominates and small components barely move the distances. This is what you want: the weights follow how much the customers really differ.';
  }

  scree.plot.draw = (p) => {
    const col = p.col; p.axes({ xticks: [1, 2, 3, 4, 5, 6], xfmt: (v) => 'PC' + v, yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: (v) => Math.round(v * 100) + '%', ylabel: 'share of variance' });
    p.seg(0.4, 0.9, 6.6, 0.9, { color: col.muted, w: 1.5, dash: [6, 5] }); p.text(6.55, 0.9, '90%', { align: 'right', dy: -9, size: 12, weight: 600, color: col.muted });
    for (let j = 0; j < 6; j++) p.rect(j + 0.7, 0, j + 1.3, RATIO[j], { fill: j < nc ? col.c[0] : col.axis, alpha: j < nc ? 0.92 : 0.55, stroke: col.surface, w: 1 });
    p.line(CUM.map((v, j) => [j + 1, v]), { color: col.c[1], w: 2.5 });
    CUM.forEach((v, j) => { p.dot(j + 1, v, { fill: col.c[1], shape: 'diamond', r: 5.5, stroke: j === nc - 1 ? col.ink : col.surface, lw: j === nc - 1 ? 2 : 1.5 }); p.text(j + 1, v, CLU.pct(v, 1), { dy: -15, align: 'center', size: 12, weight: 700, color: col.ink, halo: true }); });
    p.setLabel('Scree plot. Variance shares ' + RATIO.map((v) => CLU.pct(v, 1)).join(', ') + '; running totals ' + CUM.map((v) => CLU.pct(v, 1)).join(', ') + '. ' + nc + ' components kept.');
  };
  scree.plot.on('hover', (e) => { const j = Math.round(e.x); if (j < 1 || j > 6 || e.x < 0.4 || e.x > 6.6) return UI.tip.hide(); UI.tip.show('<b>PC' + j + '</b><br>' + CLU.pct(RATIO[j - 1], 1) + ' of the variance<br>' + CLU.pct(CUM[j - 1], 1) + ' with PC1 to PC' + j, e.cx, e.cy); });
  scree.plot.canvas.addEventListener('pointerdown', (ev) => { const r = scree.plot.canvas.getBoundingClientRect(), x = scree.plot.iX((ev.clientX - r.left) * (scree.plot.W / r.width)), j = Math.round(x); if (j >= 1 && j <= 6 && Math.abs(x - j) < 0.5) { nc = j; cS.set(j); update(); } });

  /** the customers, one batched path per cluster, no white outline (5,852 outlined markers would hide each other); colour and marker shape per cluster */
  function drawPoints(p, pts, labs, r) {
    const c = p.ctx; c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip(); c.globalAlpha = 0.6;
    for (let k = 0; k < K; k++) {
      const st = CLU.cls(k); c.beginPath();
      for (let i = 0; i < pts.length; i++) {
        if (labs[i] !== k) continue; const x = p.X(pts[i][0]), y = p.Y(pts[i][1]);
        if (st.shape === 'triangle') { c.moveTo(x, y - r * 1.15); c.lineTo(x + r * 1.05, y + r * 0.8); c.lineTo(x - r * 1.05, y + r * 0.8); c.closePath(); }
        else if (st.shape === 'square') c.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8);
        else if (st.shape === 'diamond') { c.moveTo(x, y - r * 1.2); c.lineTo(x + r * 1.2, y); c.lineTo(x, y + r * 1.2); c.lineTo(x - r * 1.2, y); c.closePath(); }
        else if (st.shape === 'cross') { c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x + r, y - r); c.lineTo(x - r, y + r); }
        else { c.moveTo(x + r, y); c.arc(x, y, r, 0, 2 * Math.PI); }
      }
      if (st.shape === 'cross') { c.strokeStyle = st.color; c.lineWidth = 1.6; c.stroke(); } else { c.fillStyle = st.color; c.fill(); }
    }
    c.restore();
  }
  sc.plot.draw = (p) => {
    const pts = flat2[whiten ? 'w' : 'p'], lim = CLU.limits(pts, 0.05); p.xlim = lim.xlim; p.ylim = lim.ylim; p._layout();
    p.axes({ xlabel: 'PC1 (' + CLU.pct(RATIO[0], 1) + ' of the variance)' + (whiten ? ', whitened' : ''), ylabel: 'PC2 (' + CLU.pct(RATIO[1], 1) + ')' + (whiten ? ', whitened' : ''), zero: true });
    if (cur) drawPoints(p, pts, cur.labs, 3);
    p.setLabel('Scatter of ' + N + ' customers on PC1 and PC2 coloured by ' + K + ' clusters found on ' + pcs(nc, whiten));
  };

  /* ARI against the number of components (the scan) and the table */
  function startScan() {
    if (job) job.stop(); const my = ++gen, s = { K, seed, rows: [] }; scan = s; renderScan(); pg.set(0);
    job = EVU.job(scanGen(s, my), { progress: pg, frame: () => { renderScan(); ariCard.plot.redraw(); } });
  }
  function* scanGen(s, my) {
    const six = labelsFor('six', s.K, s.seed); yield 0.02; if (my !== gen) return; const rfm = labelsFor('rfm', s.K, s.seed); yield 0.04; if (my !== gen) return; update();
    for (let c = 1; c <= 6; c++) {
      if (my !== gen) return; const p = labelsFor('p' + c, s.K, s.seed); yield (c - 0.6) / 6; if (my !== gen) return; const w = labelsFor('w' + c, s.K, s.seed);
      s.rows.push({ c, plain: ML.ari(six, p), white: ML.ari(six, w), pw: ML.ari(p, w), rfm: ML.ari(rfm, p) }); yield c / 6;
    }
  }
  function renderScan() {
    if (!scan) return; const rows = scan.rows;
    tbl.set(rows.map((r) => [{ text: String(r.c), cls: r.c === nc ? 'cur' : '' }, { text: fa(r.plain), cls: r.c === nc && !whiten ? 'cur' : '' }, { text: fa(r.white), cls: r.c === nc && whiten ? 'cur' : '' }, { text: fa(r.pw), cls: r.c === nc ? 'cur' : '' }, { text: fa(r.rfm), cls: r.c === nc && !whiten ? 'cur' : '' }]));
    const r3 = rows[2], r6 = rows[5], r2 = rows[1];
    tNote.innerHTML = rows.length < 6 ? 'Computing the six fits… (K = ' + scan.K + ', seed ' + scan.seed + ')' : 'K = ' + scan.K + ', seed ' + scan.seed + '. Plain components against the six features: <b>' + fa(rows[0].plain) + '</b> with 1, <b>' + fa(r2.plain) + '</b> with 2, <b>' + fa(r3.plain) + '</b> with 3 and <b>' + fa(r6.plain) + '</b> with 6 (the same data, rotated). Whitened components stay far away: <b>' + fa(r3.white) + '</b> with 3 and <b>' + fa(r6.white) + '</b> with 6. The last two columns compare two other pairs: plain against whitened components of the same count, and plain components against K-means on R, F, M only.';
  }
  ariCard.plot.draw = (p) => {
    const col = p.col; p.axes({ xticks: [1, 2, 3, 4, 5, 6], xfmt: (v) => String(v), yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: (v) => v.toFixed(2), xlabel: 'components kept', ylabel: 'adjusted Rand index' });
    p.seg(nc, p.vy[0], nc, p.vy[1], { color: col.ink, w: 1, alpha: 0.35 });
    const rows = scan ? scan.rows : [];
    [['plain', col.c[0], 'circle'], ['white', col.c[1], 'triangle']].forEach(([k, c, sh]) => { p.line(rows.map((r) => [r.c, r[k]]), { color: c, w: 2.4 }); rows.forEach((r) => p.dot(r.c, r[k], { fill: c, shape: sh, r: 5.5 })); });
    const me = rows.find((r) => r.c === nc); if (me) p.ring(nc, whiten ? me.white : me.plain, 11, { color: col.ink, w: 2.2 });
    p.setLabel('Adjusted Rand index of clusterings on 1 to 6 components against the six-feature clustering: ' + rows.map((r) => r.c + ': plain ' + fa(r.plain) + ', whitened ' + fa(r.white)).join('; '));
  };

  /* spread over seeds */
  const sKey = () => nc + '|' + whiten + '|' + K;
  function startSeeds() {
    if (seedJob) seedJob.stop(); const sp = { key: sKey(), nc, whiten, K, a: [], b: [], done: false }; spread = sp; bt.spread.disabled = true; renderSpread();
    seedJob = EVU.job(spreadGen(sp), { progress: pg2, frame: () => { renderSpread(); spCard.plot.redraw(); }, done() { sp.done = true; bt.spread.disabled = false; renderSpread(); spCard.plot.redraw(); } });
  }
  function* spreadGen(sp) {
    for (let s = 1; s <= NSEED; s++) {
      const pc = labelsFor((sp.whiten ? 'w' : 'p') + sp.nc, sp.K, s), sx = labelsFor('six', sp.K, s); yield (s - 0.5) / NSEED;
      sp.a.push(ML.ari(sx, pc)); const nx = labelsFor('six', sp.K, s + 1); sp.b.push(ML.ari(sx, nx)); yield s / NSEED;
    }
  }
  const med = (a) => ML.median(a), rng = (a) => fa(Math.min.apply(null, a)) + ' to ' + fa(Math.max.apply(null, a));
  function renderSpread() {
    const sp = spread; if (!sp) return; const stale = sp.key !== sKey();
    spNote.innerHTML = (sp.a.length ? 'After ' + sp.a.length + ' of ' + NSEED + ' seeds (' + pcs(sp.nc, sp.whiten) + ', K = ' + sp.K + '): <b>' + pcs(sp.nc, sp.whiten) + ' vs six features</b> has a median ARI of <b>' + fa(med(sp.a)) + '</b>, range ' + rng(sp.a) + '. <b>Six features vs six features, next seed</b> has a median of <b>' + fa(med(sp.b)) + '</b>, range ' + rng(sp.b) + '.' : 'Running…') + (stale ? ' <b>These are for the earlier setting (' + pcs(sp.nc, sp.whiten) + ', K = ' + sp.K + ').</b> Press the button again for the new one.' : '');
  }
  spCard.plot.draw = (p) => {
    const col = p.col; p.axes({ yticks: [], xlabel: 'adjusted Rand index', xticks: [0, 0.25, 0.5, 0.75, 1], xfmt: (v) => v.toFixed(2) });
    p.text(0.01, 1.42, 'your setting vs six features (same seed)', { size: 12.5, weight: 600, color: col.ink2 }); p.text(0.01, 0.42, 'six features vs six features (next seed)', { size: 12.5, weight: 600, color: col.ink2 });
    const sp = spread; if (!sp) return; const r = ML.rng(5), stale = sp.key !== sKey();
    [[sp.a, 1, col.c[0], 'circle'], [sp.b, 0, col.c[2], 'diamond']].forEach(([a, y, c, sh]) => { a.forEach((v) => p.dot(v, y + (r() - 0.5) * 0.5, { fill: c, shape: sh, r: 4.6, alpha: stale ? 0.3 : 0.85 })); if (a.length) p.seg(med(a), y - 0.34, med(a), y + 0.34, { color: col.ink, w: 3, alpha: stale ? 0.3 : 1 }); });
    p.setLabel('Adjusted Rand index over ' + (sp.a.length) + ' seeds' + (sp.a.length ? ': your setting median ' + fa(med(sp.a)) + ', six features against the next seed median ' + fa(med(sp.b)) : ''));
  };

  /* every control is read again when the theme changes */
  window.addEventListener('themechange', () => { renderCorr(); renderLoadings(); legBox.textContent = ''; CLU.legend(legBox, K); });
  renderCorr(); update(); startScan();
})();
