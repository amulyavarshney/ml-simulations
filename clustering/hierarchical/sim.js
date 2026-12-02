/* Hierarchical clustering: linkage, the dendrogram, replaying the merges one at a time, and cutting the tree by K or by height. */
(function () {
  'use strict';
  const { stage, side } = UI.shell('clustering/hierarchical');
  const h = UI.h, N_CUSTOMERS = 5852, PX_PER_LEAF = 5, KMAX = 12;
  const LINKS = [{ value: 'single', label: 'Single' }, { value: 'complete', label: 'Complete' }, { value: 'average', label: 'Average' }, { value: 'ward', label: 'Ward' }];
  const LNAME = { single: 'single', complete: 'complete', average: 'average', ward: 'Ward' };
  const DATA = [{ value: 'blobs', label: 'Round blobs' }, { value: 'unequal', label: 'Unequal sizes' }, { value: 'moons', label: 'Two moons' }, { value: 'outliers', label: 'Blobs with outliers' }, { value: 'bridge', label: 'Two blobs and a bridge' }];
  const NATURAL_K = { blobs: 3, unequal: 3, moons: 2, outliers: 3, bridge: 2 };
  const DEF = {
    single: 'Single linkage: the height is the <b>smallest</b> distance between a point of one group and a point of the other. The dashed line shows that closest pair.',
    complete: 'Complete linkage: the height is the <b>largest</b> distance between a point of one group and a point of the other. The dashed line shows that farthest pair.',
    average: 'Average linkage: the height is the <b>mean</b> of all the distances between a point of one group and a point of the other. No single pair gives it, so the dashed line joins the two group centres (diamonds) instead.',
    ward: 'Ward linkage: it picks the merge that adds the <b>least</b> to the total squared distance of the points to their group centres. The height is √(2 × that increase). The dashed line joins the two group centres (diamonds).',
  };
  let ds = 'blobs', link = 'ward', n = 90, nPts = 90, nOut = 6, nBridge = 8, seed = 1, m = 0, D = null, T = null, Ly = null, mem = null, lab = null, dlab = null, info = null, playTimer = 0;

  /* ---------- data ---------- */
  function bridgeData(nn, sd, nb) {
    const r = ML.rng(sd), b = ML.toyBlobs(nn - nb, r, { k: 2, sd: 0.55 }), X = b.X.slice(), y = b.y.slice();
    for (let i = 0; i < nb; i++) { const t = (i + 1) / (nb + 1), x = -2.2 + 4.4 * t + 0.06 * r.normal(); X.push([x, 0.06 * r.normal()]); y.push(x < 0 ? 0 : 1); }
    return { X, y };
  }
  function makeData() {
    if (ds === 'blobs') return ML.toyBlobs(nPts, seed); if (ds === 'unequal') return ML.toyUnequal(nPts, seed); if (ds === 'moons') return ML.toyMoons(nPts, seed);
    if (ds === 'outliers') return ML.toyOutliers(nPts, seed, { nOut }); return bridgeData(nPts, seed, nBridge);
  }
  function build(keepK) {
    const K0 = keepK == null ? NATURAL_K[ds] : keepK; D = makeData(); n = D.X.length; T = ML.hclust(D.X, link); Ly = ML.dendrogramLayout(T);
    mem = new Array(2 * n - 1); for (let i = 0; i < n; i++) mem[i] = [i]; T.merges.forEach((e, i) => { mem[n + i] = mem[e.a].concat(mem[e.b]); });
    m = Math.max(0, Math.min(n - 1, n - K0)); hS.setRange(0, T.maxHeight * 1.05); mS.setRange(0, n - 1);
    dHost.style.width = Math.max(dWrap.clientWidth, n * PX_PER_LEAF) + 'px'; dendro.resize();
  }
  const heightOf = (mm) => (mm <= 0 ? 0 : mm >= n - 1 ? T.maxHeight * 1.025 : (T.merges[mm - 1].height + T.merges[mm].height) / 2);
  const mAtHeight = (v) => { let c = 0; while (c < T.merges.length && T.merges[c].height <= v) c++; return c; };

  /* ---------- controls ---------- */
  const pb = UI.predict(side, { title: 'Predict first', q: 'Two interleaved half circles (the "moons"), cut into 2 clusters. Which <b>linkage</b> separates the two moons?', options: ['Single', 'Complete', 'Average', 'Ward'], answer: 0, reveal: 'Press a button to see the answer.',
    onReveal() { ds = 'moons'; link = 'single'; dSel.set('moons'); lSeg.set('single'); sync(); build(2); fullSync(); render(); pb.querySelector('.reveal').innerHTML = revealText(); } });
  function revealText() {
    const out = LINKS.map((l) => { const t = ML.hclust(D.X, l.value); return l.label + ' ' + ariText(ML.ari(ML.hcutK(t, 2), D.y)); });
    return '<b>Single.</b> On this data set, cut at K = 2, the adjusted Rand index against the true moons is: ' + out.join(', ') + ' (1 = perfect). Single linkage joins the two groups with the <i>closest pair</i> of points, so it follows each curved moon one neighbour at a time. Complete, average and Ward look for compact round groups, so they cut each moon in half. The page now shows the moons with single linkage at K = 2.';
  }
  const c1 = UI.panel(side, 'The data');
  const dSel = UI.select(c1, { label: 'Data set', options: DATA, value: ds, onChange(v) { ds = v; sync(); build(); fullSync(); render(); } });
  const nS = UI.slider(c1, { label: 'Number of points', min: 30, max: 150, step: 10, value: nPts, fmt: (v) => String(Math.round(v)), onInput: UI.debounce((v) => { nPts = Math.round(v); build(n0K()); fullSync(); render(); }, 120) });
  const oS = UI.slider(c1, { label: 'Outliers', min: 0, max: 8, step: 1, value: nOut, fmt: (v) => String(Math.round(v)), onInput: UI.debounce((v) => { nOut = Math.round(v); build(n0K()); fullSync(); render(); }, 120) });
  const bS = UI.slider(c1, { label: 'Bridge points', min: 0, max: 12, step: 1, value: nBridge, fmt: (v) => String(Math.round(v)), help: 'Points placed in a thin line between the two blobs.', onInput: UI.debounce((v) => { nBridge = Math.round(v); build(n0K()); fullSync(); render(); }, 120) });
  const lSeg = UI.seg(c1, { label: 'Linkage', options: LINKS, value: link, onChange(v) { link = v; build(n0K()); fullSync(); render(); } });
  UI.buttons(c1, [{ id: 'new', label: 'New data', onClick() { seed++; build(n0K()); fullSync(); render(); } }]);
  function sync() { oS.el.style.display = ds === 'outliers' ? '' : 'none'; bS.el.style.display = ds === 'bridge' ? '' : 'none'; }
  const n0K = () => (D ? (m === 0 ? Infinity : Math.max(1, D.X.length - m)) : NATURAL_K[ds]); // keep the same K (or the start of the replay) when only the data or the linkage changes

  const c3 = UI.panel(side, 'Readouts');
  const RD = UI.read(c3, [{ id: 'k', label: 'Clusters at the cut (K)' }, { id: 'm', label: 'Merges done' }, { id: 'last', label: 'Height of the last merge' }, { id: 'next', label: 'Height of the next merge' }, { id: 'sizes', label: 'Cluster sizes' },
    { id: 'ari', label: 'ARI against the true groups', title: 'Adjusted Rand index: 1 = the same grouping as the true one, about 0 = no better than chance. Label numbers do not matter.' }, { id: 'dist', label: 'Distances stored for these points' }]);
  const costNote = UI.note(c3, '');

  /* ---------- the two pictures and the replay controls ---------- */
  const row = h('div', { class: 'row' }); stage.append(row);
  const S = UI.plotCard(row, 'The points, coloured by the cut', { xlim: [-5, 5], ylim: [-5, 5], equal: true, aspect: 1.05, margin: { l: 36, r: 10, t: 10, b: 34 }, label: 'Scatter of the points coloured by cluster' },
    'Colour and marker show the cluster at the current cut. The two groups that merged last have a solid ring (first group) and a dashed ring (second group), and a dashed line shows how far apart they were. When there are more than 12 clusters the single points are drawn as small grey crosses.');
  const c2 = UI.panel(row, 'Replay the merges, then cut');
  UI.note(c2, '<b>What to look at:</b> the height of the last merge. It only goes up, and a big jump to the next merge marks a natural place to cut.');
  const mS = UI.slider(c2, { label: 'Merges done', min: 0, max: n - 1, step: 1, value: 0, fmt: (v) => String(Math.round(v)), help: '0 = every point alone. The last merge joins everything into one group.', onInput(v) { stop(); setM(Math.round(v), 'm'); } });
  const btn = UI.buttons(c2, [{ id: 'back', label: '◀ Back', onClick() { stop(); setM(m - 1); } }, { id: 'play', label: '▶ Play', primary: true, onClick() { playing() ? stop() : play(); } }, { id: 'next', label: 'Next merge ▶', onClick() { stop(); setM(m + 1); } }, { id: 'start', label: 'Start over', onClick() { stop(); setM(0); } }]);
  const kS = UI.slider(c2, { label: 'Cut into K clusters', min: 1, max: KMAX, step: 1, value: 3, fmt: (v) => String(Math.round(v)), onInput(v) { stop(); setM(n - Math.round(v), 'k'); } });
  const hS = UI.slider(c2, { label: 'Cut at height', min: 0, max: 10, step: 0.01, value: 0, fmt: (v) => UI.f(v, 2), help: 'Every merge at or below this height is done. The three sliders are one state seen three ways.', onInput(v) { stop(); setM(mAtHeight(v), 'h'); } });

  const lastNote = UI.note(c2, '', 'callout');
  const dWrap = h('div', { style: { overflowX: 'auto', maxWidth: '100%' }, class: 'hd-scroll' }), dHost = h('div'); dWrap.append(dHost);
  const dCard = h('section', { class: 'card plotcard' }, h('h3', { text: 'The dendrogram (the tree of merges)' }), dWrap); stage.append(dCard);
  const dendro = new UI.Plot(dHost, { xlim: [0, 1], ylim: [0, 1], aspectFn: (w) => w / 310, margin: { l: 48, r: 8, t: 10, b: 30 }, hover: true, label: 'Dendrogram' });
  dendro.canvas.style.touchAction = 'pan-x pan-y'; dendro.canvas.tabIndex = 0;
  dCard.append(h('div', { class: 'cap', html: 'Each merge is a ∩ shape; its height is the distance at which the two groups joined. Coloured branches are below the cut (merges done), grey ones are still to come. The heavy ∩ in the text colour is the merge just done. Click or drag on the tree to move the cut, or focus it and press → or ↑ (one merge forward) and ← or ↓ (one merge back). On a phone, scroll the tree sideways and use the sliders.' }));
  const ro = new ResizeObserver(() => { dHost.style.width = Math.max(dWrap.clientWidth, n * PX_PER_LEAF) + 'px'; }); ro.observe(dWrap);

  /* ---------- state changes ---------- */
  function playing() { return playTimer !== 0; }
  function stop() { if (playTimer) { clearTimeout(playTimer); playTimer = 0; } btn.play.textContent = '▶ Play'; }
  function play() {
    if (m >= n - 1) m = 0; btn.play.textContent = '❚❚ Pause'; const delay = Math.max(35, Math.min(260, 7000 / (n - 1)));
    const tick = () => { if (m >= n - 1) { stop(); return; } setM(m + 1); playTimer = setTimeout(tick, UI.reduced ? Math.max(delay, 200) : delay); };
    playTimer = setTimeout(tick, 0);
  }
  function fullSync() { syncControls(); }
  function syncControls(skip) {
    const K = n - m; if (skip !== 'm') mS.set(m); if (skip !== 'k') { kS.set(Math.min(K, KMAX)); kS.el.querySelector('.val').textContent = K > KMAX ? K + ' (above ' + KMAX + ')' : String(K); } if (skip !== 'h') hS.set(heightOf(m));
  }
  function setM(mm, from) { m = Math.max(0, Math.min(n - 1, mm)); syncControls(from); render(); }

  /* ---------- compute and show ---------- */
  const ariText = (a) => (Math.abs(a) < 0.005 ? '0.00' : UI.f(a, 2));
  function render() {
    if (!T) return; const K = n - m; lab = ML.hcutK(T, K); const sizes = ML.clusterSizes(lab, K), sorted = sizes.slice().sort((a, b) => b - a);
    dlab = K > KMAX ? lab.map((l) => (sizes[l] === 1 ? -1 : l)) : lab;
    const scored = D.y.map((v, i) => i).filter((i) => D.y[i] >= 0), ari = ML.ari(scored.map((i) => lab[i]), scored.map((i) => D.y[i])), trueK = new Set(scored.map((i) => D.y[i])).size;
    const last = m > 0 ? T.merges[m - 1] : null, nxt = m < n - 1 ? T.merges[m] : null;
    RD.set('k', String(K)); RD.set('m', m + ' of ' + (n - 1)); RD.set('last', last ? UI.f(last.height, 3) : '–'); RD.set('next', nxt ? UI.f(nxt.height, 3) : '–');
    RD.set('sizes', sorted.slice(0, 6).join(', ') + (sorted.length > 6 ? ', …' : ''));
    RD.set('ari', ariText(ari) + (ds === 'outliers' ? ' (outliers not scored; true groups: 3)' : ' (true groups: ' + trueK + ')'), K === trueK ? (ari > 0.9 ? 'good' : ari < 0.5 ? 'bad' : '') : '');
    RD.set('dist', CLU.n(n * (n - 1) / 2) + ' (n(n−1)/2)');
    const full = N_CUSTOMERS * (N_CUSTOMERS - 1) / 2;
    costNote.innerHTML = 'Hierarchical clustering stores a distance for every pair of points: n(n−1)/2. For the 5,852 customers that is <b>' + CLU.n(full) + '</b> distances, about <b>' + CLU.n(full * 8 / 1e6) + ' MB</b> at 8 bytes each (half of a square matrix), and the work grows as n², so doubling the points makes it about 4 times bigger. That is why this page stops at 150 points and the customers are clustered with K-means or a Gaussian mixture.';
    if (last) {
      const A = mem[last.a], B = mem[last.b]; info = { a: A, b: B, node: Ly.nodes[m - 1] };
      lastNote.innerHTML = '<b>Merge ' + m + ' of ' + (n - 1) + ':</b> a group of <b>' + A.length + '</b> point' + (A.length === 1 ? '' : 's') + ' (solid ring) and a group of <b>' + B.length + '</b> point' + (B.length === 1 ? '' : 's') + ' (dashed ring) join at height <b>' + UI.f(last.height, 3) + '</b>, making a group of ' + last.size + '. ' + DEF[link];
    } else { info = null; lastNote.innerHTML = '<b>No merges yet.</b> Every point is its own cluster (K = ' + n + '). Press <i>Next merge</i> or <i>Play</i>: the two closest groups join, then the next two, and so on. ' + DEF[link]; }
    S.plot.setLabel('Scatter of ' + n + ' points, ' + DATA.find((d) => d.value === ds).label + ', ' + LNAME[link] + ' linkage cut into ' + K + ' clusters; adjusted Rand index ' + ariText(ari));
    dendro.setLabel('Dendrogram of ' + n + ' points, ' + LNAME[link] + ' linkage, ' + m + ' merges done, ' + K + ' clusters, cut height ' + UI.f(heightOf(m), 2));
    S.plot.redraw(); dendro.redraw();
  }

  /* ---------- drawing ---------- */
  S.plot.draw = (p) => {
    if (!D) return; const col = p.col; const lim = CLU.limits(D.X, 0.12); p.xlim = lim.xlim; p.ylim = lim.ylim; p._layout();
    p.axes({ grid: true, xlabel: 'feature 1', ylabel: 'feature 2' });
    CLU.scatter(p, D.X, dlab, { r: dlab.indexOf(-1) >= 0 ? 3.4 : 4.4 });
    if (!info) return; const { a, b } = info, X = D.X, r = 4.4;
    p.clip(() => { a.forEach((i) => p.ring(X[i][0], X[i][1], r + 3, { color: col.ink, w: 2.2 })); b.forEach((i) => p.ring(X[i][0], X[i][1], r + 3, { color: col.ink, w: 2.2, dash: [3, 3] })); });
    let pa, pb2;
    if (link === 'single' || link === 'complete') {
      let best = link === 'single' ? Infinity : -1;
      for (const i of a) for (const j of b) { const d = Math.hypot(X[i][0] - X[j][0], X[i][1] - X[j][1]); if (link === 'single' ? d < best : d > best) { best = d; pa = X[i]; pb2 = X[j]; } }
    } else {
      const ca = [0, 0], cb = [0, 0]; a.forEach((i) => { ca[0] += X[i][0] / a.length; ca[1] += X[i][1] / a.length; }); b.forEach((i) => { cb[0] += X[i][0] / b.length; cb[1] += X[i][1] / b.length; }); pa = ca; pb2 = cb;
      p.dot(ca[0], ca[1], { shape: 'diamond', fill: col.ink, r: 6, stroke: col.surface }); p.dot(cb[0], cb[1], { shape: 'diamond', fill: col.ink, r: 6, stroke: col.surface });
    }
    p.clip(() => p.seg(pa[0], pa[1], pb2[0], pb2[1], { color: col.ink, w: 2, dash: [6, 4] }));
  };
  dendro.draw = (p) => {
    if (!Ly) return; const col = p.col, cutH = m > 0 ? heightOf(m) : null;
    CLU.dendrogram(p, Ly, { labels: dlab, cut: cutH, leaves: n <= 80, xlabel: 'points, in dendrogram order' });
    if (info) {
      const nd = info.node; p.clip(() => { p.seg(nd.xa, nd.ya, nd.xa, nd.y, { color: col.ink, w: 4 }); p.seg(nd.xa, nd.y, nd.xb, nd.y, { color: col.ink, w: 4 }); p.seg(nd.xb, nd.y, nd.xb, nd.yb, { color: col.ink, w: 4 }); });
      p.dot(nd.x, nd.y, { r: 5.5, fill: col.ink, stroke: col.surface }); p.text(nd.x, nd.y, UI.f(nd.y, 2), { dy: -12, align: nd.x > n * 0.85 ? 'right' : nd.x < n * 0.15 ? 'left' : 'center', size: 12, weight: 700, halo: true, color: col.ink });
    }
  };
  const setFromEvent = (e) => { stop(); const v = Math.max(0, Math.min(T.maxHeight * 1.02, e.y)); setM(mAtHeight(v)); };
  dendro.on('down', (e) => { setFromEvent(e); return true; }).on('move', (e) => setFromEvent(e));
  dendro.canvas.addEventListener('keydown', (ev) => {
    const k = ev.key; if (k === 'ArrowLeft') setM(m - 1); else if (k === 'ArrowRight') setM(m + 1); else if (k === 'ArrowUp') setM(m + 1); else if (k === 'ArrowDown') setM(m - 1); else return; stop(); ev.preventDefault();
  });
  window.addEventListener('themechange', () => { S.plot.redraw(); dendro.redraw(); });

  sync(); build(); fullSync(); render();
})();
