/* Session 12, assumptions-lab: the three assumptions that make unlabelled data useful, as three tabs.
 * SMOOTHNESS (real digits): pick any of 30 images, see its 5 nearest pool images and their digits; the class numbers 98.5% against 10.3% (nearest image, 1,257 pool images, true against shuffled labels) come from pinned12.js.
 * CLUSTER (a TOY made by us): one cloud of 240 points whose two classes are the two halves of the cloud; the slider pulls the halves apart and so opens an EMPTY STRIP of width `gap` between them. Two labelled points; the
 *   straight logistic-regression line from just those two points against the cut through the emptiest strip found among the unlabelled points (a plain search over 180 directions; the labels only NAME the two sides).
 *   A fresh run: JavaScript draws its own toy, so the numbers differ from toy to toy (ranges measured over 100 toys are in the notes).
 * MANIFOLD (the 300 moons, a TOY made by us): an epsilon graph joins points closer than epsilon; the page prints the number of pieces, the straight distance and the distance ALONG THE DATA (Dijkstra) of A, B and C. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const PHI = 25 * Math.PI / 180, NV = [Math.cos(PHI), Math.sin(PHI)], TV = [-Math.sin(PHI), Math.cos(PHI)];   // the true boundary of the cloud runs along TV; NV is its normal
  const N_CLOUD = 240, SD_N = 0.8, SD_T = 1.6, MIN_SHARE = 0.15;
  /** one cloud of N points; class 1 = the points with a >= 0 (a = distance across the true boundary), b = position along it; gap 0 = one continuous cloud */
  function makeCloud(seed) {
    const rng = ML.safeRng(seed), a = [], b = []; for (let i = 0; i < N_CLOUD; i++) { a.push(SD_N * rng.normal()); b.push(SD_T * rng.normal()); }
    return { N: N_CLOUD, seed, a, b, y: a.map((v) => (v >= 0 ? 1 : 0)) };
  }
  /** the points when the two halves are pulled apart by `gap` (each half moves gap / 2 away from the boundary: an empty strip of width gap) */
  function positions(cl, gap) { return cl.a.map((v, i) => { const n = v + (v >= 0 ? 1 : -1) * gap / 2, t = cl.b[i]; return [n * NV[0] + t * TV[0], n * NV[1] + t * TV[1]]; }); }
  /** the two labelled points: 'corner' = the class-0 point nearest to (across -0.5, along +2) and the class-1 point nearest to (+0.5, -2), far apart along the boundary (a deliberately bad draw, like the tips of the moons);
   *  'random' = one random point of each class (seeded) */
  function pickPair(cl, mode, seed) {
    if (mode === 'random') {
      const rng = ML.safeRng(1000 + seed), c0 = [], c1 = []; cl.y.forEach((v, i) => (v ? c1 : c0).push(i)); return [c0[Math.floor(rng() * c0.length)], c1[Math.floor(rng() * c1.length)]];
    }
    const near = (k, ta, tb) => { let bi = -1, bd = Infinity; for (let i = 0; i < cl.N; i++) if (cl.y[i] === k) { const d = Math.hypot(cl.a[i] - ta, cl.b[i] - tb); if (d < bd) { bd = d; bi = i; } } return bi; };
    return [near(0, -0.5, 2.0), near(1, 0.5, -2.0)];
  }
  /** the emptiest strip: over 180 directions, the widest empty stretch between two neighbouring projections that leaves at least MIN_SHARE of the points on each side */
  function gapCut(X) {
    const N = X.length, m = Math.max(2, Math.floor(MIN_SHARE * N)); let best = { w: -1 };
    for (let deg = 0; deg < 180; deg++) {
      const th = deg * Math.PI / 180, c = Math.cos(th), s = Math.sin(th), pr = X.map((p, i) => [p[0] * c + p[1] * s, i]).sort((u, v) => u[0] - v[0]);
      for (let q = m - 1; q < N - m; q++) { const w = pr[q + 1][0] - pr[q][0]; if (w > best.w) best = { w, deg, c, s, lo: pr[q][0], hi: pr[q + 1][0], thr: (pr[q][0] + pr[q + 1][0]) / 2 }; }
    }
    return best;
  }
  /** both methods on one toy state: the straight line from the two labels, and the cut. Accuracy is over the points that are NOT labelled. */
  function evaluate(cl, gap, pair) {
    const X = positions(cl, gap), N = cl.N, unl = []; for (let i = 0; i < N; i++) if (i !== pair[0] && i !== pair[1]) unl.push(i);
    const lr = ML.lrFit(X, cl.y, { C: 10, rows: pair }), pl = lr.predict(X, unl); let ok1 = 0; unl.forEach((i, t) => { if (pl[t] === cl.y[i]) ok1++; });
    const cut = gapCut(X), side = (i) => (X[i][0] * cut.c + X[i][1] * cut.s > cut.thr ? 1 : 0), sl = pair.map(side); let name, ambiguous = false;
    if (sl[0] !== sl[1]) { name = []; name[sl[0]] = cl.y[pair[0]]; name[sl[1]] = cl.y[pair[1]]; }
    else {                                           // both labels on the same side: name the sides by which labelled point is nearer to each side's centre
      ambiguous = true; const cen = [[0, 0, 0], [0, 0, 0]]; for (let i = 0; i < N; i++) { const s = side(i); cen[s][0] += X[i][0]; cen[s][1] += X[i][1]; cen[s][2]++; }
      const dist = (s, j) => (cen[s][2] ? Math.hypot(cen[s][0] / cen[s][2] - X[pair[j]][0], cen[s][1] / cen[s][2] - X[pair[j]][1]) : Infinity), near0 = dist(0, 0) <= dist(0, 1) ? 0 : 1, near1 = dist(1, 0) <= dist(1, 1) ? 0 : 1;
      if (near0 !== near1) name = [cl.y[pair[near0]], cl.y[pair[near1]]]; else { const s0 = dist(0, near0) <= dist(1, near0) ? 0 : 1; name = []; name[s0] = cl.y[pair[near0]]; name[1 - s0] = 1 - cl.y[pair[near0]]; }
    }
    let ok2 = 0; unl.forEach((i) => { if (name[side(i)] === cl.y[i]) ok2++; });
    return { X, unl, lr, supAcc: ok1 / unl.length, cut, cutAcc: ok2 / unl.length, name, ambiguous, side };
  }
  /** the epsilon graph of the moons, its pieces, and the two distances of a pair (rows of the moons) */
  function moonGraph(X, eps) { const g = ML.epsGraph(X, eps), cc = ML.connectedComponents(g); return { g, cc, eps }; }
  function pairInfo(X, MG, a, b) { const r = ML.alongData(X, MG.eps, a, b, { graph: MG.g }); return { straight: r.straight, along: r.along, reachable: isFinite(r.along), path: r.path, hops: r.path ? r.path.length - 1 : 0 }; }
  /** the smallest distance between two points of different moons, and how many graph edges join the two moons at epsilon */
  function moonGap(X, y) { let best = Infinity; for (let i = 0; i < X.length; i++) for (let j = i + 1; j < X.length; j++) if (y[i] !== y[j]) { const d = Math.hypot(X[i][0] - X[j][0], X[i][1] - X[j][1]); if (d < best) best = d; } return best; }
  function bridgeEdges(MG, y) { let n = 0; for (let i = 0; i < MG.g.n; i++) for (const j of MG.g.adj[i]) if (j > i && y[i] !== y[j]) n++; return n; }
  const API = { N_CLOUD, makeCloud, positions, pickPair, gapCut, evaluate, moonGraph, pairInfo, moonGap, bridgeEdges };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('semi-supervised/assumptions-lab'), h = UI.h;
  const P = ML.pinned12(), POOL = ML.digitsSplit().pool, KNN = ML.poolKnn7(), SHUF = P.smooth.shuffled_pool_labels, SM = P.figures.smooth_digits, MOONS = ML.moons12(), MX = MOONS.X, MY = MOONS.y;
  const n0 = SSL.n, pc = (x, d) => SSL.pct(x, d), f2 = (x) => SSL.f(x, 2), f3 = (x) => SSL.f(x, 3), small = innerWidth < 560;
  const PICKS = P.f03.shown_unlabelled;                                         // the 30 images of slide 3 that have no label
  const NAME_AB = ['upper moon', 'lower moon'];
  let tab = 'manifold', revealed = false;
  let pick = 0, hard = -1, shuffle = false;                                                 // smoothness
  let gap = 2, seed = 12, pairMode = 'corner', pairSeed = 1, hideTruth = false, CL = makeCloud(seed), PAIR = pickPair(CL, pairMode, pairSeed), EV = null;   // cluster
  let eps = 0.2, active = 'A', M = { A: MOONS.A, B: MOONS.B, C: MOONS.C }, MG = moonGraph(MX, eps);                                                        // manifold
  const MOON_GAP = moonGap(MX, MY);

  document.head.append(h('style', { text: '.al-tabs{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 2px}.al-tab{border:1px solid var(--line);background:var(--card);color:var(--ink2);border-radius:999px;padding:7px 16px;font:inherit;font-size:14.5px;font-weight:700;cursor:pointer}.al-tab:hover{border-color:var(--axis)}.al-tab[aria-selected=true]{background:var(--accent);color:var(--accent-ink);border-color:transparent}.al-tab:focus-visible{outline:3px solid var(--focus);outline-offset:2px}.al-def{margin:0}.al-pane[hidden]{display:none}.al-pane{display:flex;flex-direction:column;gap:14px;min-width:0}.al-verdict{margin:0}.al-verdict b{color:var(--ink)}.al-side .ctl label.check{justify-content:flex-start}.al-side dl.read{grid-template-columns:minmax(0,1fr);gap:0}.al-side dl.read dt{margin-top:9px;font-size:13px;color:var(--muted)}.al-side dl.read dt:first-child{margin-top:0}.al-side dl.read dd{text-align:left}.al-bars{display:grid;gap:10px;margin:4px 6px 2px}.al-bar .top{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:14px;color:var(--ink2);flex-wrap:wrap}.al-bar .top span:first-child{display:inline-flex;align-items:center;gap:6px}.al-bar .top svg{width:16px;height:16px;flex:none}.al-bar .top b{color:var(--ink);font-variant-numeric:tabular-nums}.al-bar .track{display:block;height:12px;background:var(--surface);border-radius:4px;overflow:hidden;margin-top:4px}.al-bar .track i{display:block;height:100%;border-radius:4px;min-width:2px}.al-bar.sel .top{color:var(--ink);font-weight:700}.al-cap{margin:6px 6px 0}' }));
  side.classList.add('al-side');

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'Two toy moons, 300 points. A graph joins every pair of points closer than <b>0.2</b>. A and C are only <b>0.845</b> apart in a straight line, A and B are <b>1.749</b> apart. Walking only along the graph, which pair is closer?',
    options: ['A to C', 'A to B', 'They are the same'], answer: 1, reveal: '',
    onReveal() { revealed = true; tab = 'manifold'; eps = 0.2; active = 'A'; M = { A: MOONS.A, B: MOONS.B, C: MOONS.C }; MG = moonGraph(MX, eps); syncAll(); box.querySelector('.reveal').innerHTML = revealText(); },
  });
  function revealText() {
    const ab = pairInfo(MX, MG, M.A, M.B), ac = pairInfo(MX, MG, M.A, M.C);
    return '<b>A to B.</b> Along the data A reaches B in ' + f3(ab.along) + ' (' + ab.hops + ' hops). A cannot reach C at all: the graph has <b>' + MG.cc.count + ' pieces</b>, one per moon, because the closest points of the two moons are <b>' + f3(MOON_GAP) + '</b> apart and that is more than 0.2. A straight line goes through the empty gap, but a walk along the data cannot. Now raise epsilon from 0.2 to 0.3 and watch C become reachable.';
  }

  /* ----- controls: smoothness ----- */
  const cS = UI.panel(side, 'Smoothness: pick an image');
  UI.buttons(cS, [{ id: 'prev', label: '◀ Previous image', onClick() { setPick(pick + PICKS.length - 1); } }, { id: 'next', label: 'Next image ▶', onClick() { setPick(pick + 1); } }, { id: 'hard', label: 'Show an image whose neighbours disagree', title: 'Cycles through the pool images that have 2 or fewer of their 5 nearest images with the same true digit', onClick() { hard = (hard + 1) % HARD.length; refreshS(); } }]);
  const shufCk = UI.check(cS, { label: 'Shuffle the labels', value: shuffle, help: 'Every image keeps its pixels but gets another image\'s digit as its label. The pictures that look alike stay the same. Do the labels still agree?', onChange(v) { shuffle = v; refreshS(); } });
  const cSR = UI.panel(side, 'At this image');
  const RS = UI.read(cSR, [{ id: 'img', label: 'Picked image' }, { id: 'dig', label: 'Its label' }, { id: 'same', label: 'Of its 5 nearest other images, same label' }, { id: 'dist', label: 'Distance to the nearest image', title: 'Euclidean distance between the 64 pixel values (each divided by 16)' },
    { id: 'nn', label: 'Whole pool: nearest image has the same label', title: 'Class number: 1,257 pool images, nearest other image by pixel distance' }, { id: 'nn5', label: 'Whole pool: 5 nearest other images, share with the same label', title: 'Computed by this page from the 5 nearest images of each pool image' }, { id: 'all5', label: 'Whole pool: images whose 5 nearest all have the same label', title: 'Computed by this page' }]);

  /* ----- controls: cluster ----- */
  const cC = UI.panel(side, 'Cluster: the gap between the classes');
  const gapS = UI.slider(cC, { label: 'Gap (empty strip between the classes)', min: 0, max: 4, step: 0.1, value: gap, fmt: (v) => (+v).toFixed(1), onInput(v) { gap = Math.round(v * 10) / 10; refreshC(); }, help: 'Gap 0 is one continuous cloud cut in two halves. Gap 4 pulls the halves 4 apart.' });
  UI.buttons(cC, [{ id: 'g0', label: 'Gap 0', onClick() { gap = 0; gapS.set(0); refreshC(); } }, { id: 'g2', label: 'Gap 2', onClick() { gap = 2; gapS.set(2); refreshC(); } }]);
  const pairSeg = UI.seg(cC, { label: 'The two labelled points', value: pairMode, options: [{ value: 'corner', label: 'Far corners' }, { value: 'random', label: 'Random pair' }], onChange(v) { pairMode = v; if (v === 'random') pairSeed++; PAIR = pickPair(CL, pairMode, pairSeed); refreshC(); },
    help: 'Far corners are a deliberately bad draw, like the two tips of the moons on slide 4. A random pair is typical.' });
  UI.buttons(cC, [{ id: 'again', label: 'Another random pair', onClick() { pairMode = 'random'; pairSeed++; pairSeg.set('random'); PAIR = pickPair(CL, pairMode, pairSeed); refreshC(); } }, { id: 'toy', label: 'New toy', onClick() { seed++; CL = makeCloud(seed); PAIR = pickPair(CL, pairMode, pairSeed); refreshC(); } }]);
  const hideCk = UI.check(cC, { label: 'Hide the true classes (what a model sees)', value: hideTruth, onChange(v) { hideTruth = v; refreshC(); } });
  const cCR = UI.panel(side, 'At this gap');
  const RC = UI.read(cCR, [{ id: 'gap', label: 'Gap you set' }, { id: 'sup', label: 'Straight line from the 2 labels: right' }, { id: 'cut', label: 'Cut through the emptiest strip: right' }, { id: 'w', label: 'Widest empty strip the search found' }, { id: 'pair', label: 'The two labelled points' }]);

  /* ----- controls: manifold ----- */
  const cM = UI.panel(side, 'Manifold: the graph and the points');
  const epsS = UI.slider(cM, { label: 'Epsilon (join points closer than this)', min: 0.05, max: 0.6, step: 0.01, value: eps, fmt: (v) => (+v).toFixed(2), onInput(v) { eps = Math.round(v * 100) / 100; refreshM(); } });
  UI.buttons(cM, [{ id: 'e2', label: 'ε 0.2 (class)', onClick() { eps = 0.2; epsS.set(eps); refreshM(); } }, { id: 'e26', label: 'ε 0.26', onClick() { eps = 0.26; epsS.set(eps); refreshM(); } }, { id: 'e3', label: 'ε 0.3', onClick() { eps = 0.3; epsS.set(eps); refreshM(); } }]);
  const actSeg = UI.seg(cM, { label: 'Point to move (drag it, or press the arrow keys on the plot)', value: active, options: [{ value: 'A', label: 'A' }, { value: 'B', label: 'B' }, { value: 'C', label: 'C' }], onChange(v) { active = v; refreshM(); } });
  UI.buttons(cM, [{ id: 'reset', label: 'Put A, B, C back', onClick() { M = { A: MOONS.A, B: MOONS.B, C: MOONS.C }; refreshM(); } }]);
  const cMR = UI.panel(side, 'At this epsilon');
  const RM = UI.read(cMR, [{ id: 'eps', label: 'Epsilon' }, { id: 'edges', label: 'Edges in the graph' }, { id: 'comp', label: 'Pieces of the graph (components)' }, { id: 'bridge', label: 'Edges that join the two moons' }, { id: 'gap', label: 'Closest points of different moons', title: 'The smallest distance between a point of the upper moon and a point of the lower moon' }]);

  /* ----- tabs and panes ----- */
  const TABS = [{ key: 'smooth', label: 'Smoothness', groups: [cS, cSR] }, { key: 'cluster', label: 'Cluster', groups: [cC, cCR] }, { key: 'manifold', label: 'Manifold', groups: [cM, cMR] }];
  const tabBar = h('div', { class: 'al-tabs', role: 'tablist', 'aria-label': 'Assumption' }); stage.append(tabBar);
  const panes = {}; TABS.forEach((t) => { panes[t.key] = h('div', { class: 'al-pane', role: 'tabpanel', id: 'al-pane-' + t.key, 'aria-labelledby': 'al-tab-' + t.key }); stage.append(panes[t.key]); });
  const tabBtn = {};
  TABS.forEach((t, i) => {
    const b = h('button', { class: 'al-tab', type: 'button', role: 'tab', id: 'al-tab-' + t.key, 'aria-controls': 'al-pane-' + t.key, text: t.label }); tabBtn[t.key] = b; tabBar.append(b);
    b.addEventListener('click', () => { tab = t.key; syncAll(); });
    b.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0; if (!d) return; const nx = TABS[(i + d + TABS.length) % TABS.length]; tab = nx.key; syncAll(); tabBtn[nx.key].focus(); ev.preventDefault(); });
  });

  /* ===== smoothness pane ===== */
  UI.note(panes.smooth, '<b>Smoothness:</b> points that are close to each other usually share a label. If that is true, a label on one image tells you something about the images around it, labelled or not.', 'callout').classList.add('al-def');
  const pickCard = UI.panel(panes.smooth, 'Pick an image: 30 of the 1,257 pool images, with no label shown');
  const pickGrid = SSL.digitGrid(pickCard, { size: small ? 40 : 48, gap: small ? 4 : 6, maxRows: 8, label: 'Thirty digit images to pick from', onSelect(i) { setPick(i); } });
  pickGrid.canvas.tabIndex = 0;
  pickGrid.canvas.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' || ev.key === 'ArrowDown' ? 1 : ev.key === 'ArrowLeft' || ev.key === 'ArrowUp' ? -1 : 0; if (!d) return; setPick(pick + d + PICKS.length); ev.preventDefault(); });
  UI.note(pickCard, 'Click an image, or press Previous image or Next image in the controls, or focus the grid and press the arrow keys.').classList.add('al-cap');
  const nbCard = UI.panel(panes.smooth, 'The picked image and its 5 nearest images');
  const nbGrid = SSL.digitGrid(nbCard, { size: small ? 46 : 62, gap: 8, maxRows: 3, label: 'The picked image and its five nearest pool images' });
  UI.note(nbCard, 'The star is the picked image. A dashed frame means the same label as the picked image. A red frame with a cross means a different label. The small number in the corner is the label. The picked image is not counted among its own neighbours.').classList.add('al-cap');
  const verdictS = UI.note(nbCard, '', 'callout'); verdictS.classList.add('al-verdict'); verdictS.setAttribute('aria-live', 'polite'); verdictS.style.marginTop = '8px';
  const wholeCard = UI.panel(panes.smooth, 'The whole pool: does the nearest image share the label?');
  const barsS = h('div', { class: 'al-bars', role: 'list', 'aria-label': 'Share of pool images whose nearest image has the same label' }); wholeCard.append(barsS);
  UI.note(wholeCard, '<b>Class numbers</b> (scikit-learn, 1,257 pool images, the nearest other image by pixel distance; an image is never its own neighbour). With shuffled labels the digits still look alike but the labels no longer follow: about 1 in 10 is what chance gives for 10 digits. ' + SSL.NOTE_DIGITS).classList.add('al-cap');
  const d5 = (() => { const sh = (lab) => { let ok = 0, tot = 0; for (let i = 0; i < POOL.n; i++) { let c = 0; for (let t = 0; t < 7 && c < 5; t++) { const j = KNN.nbr[i * 7 + t]; if (j === i) continue; c++; tot++; if (lab(j) === lab(i)) ok++; } } return ok / tot; }; return { real: sh((r) => POOL.y[r]), shuf: sh((r) => SHUF[r]) }; })();
  const lab = (r) => (shuffle ? SHUF[r] : POOL.y[r]);
  const sameOf = (row, lb) => { let c = 0, k = 0; for (let t = 0; t < 7 && k < 5; t++) { const j = KNN.nbr[row * 7 + t]; if (j === row) continue; k++; if (lb(j) === lb(row)) c++; } return c; };
  const HARD = []; let all5Real = 0, all5Shuf = 0;
  for (let i = 0; i < POOL.n; i++) { const c = sameOf(i, (r) => POOL.y[r]); if (c === 5) all5Real++; if (c <= 2) HARD.push([c, i]); if (sameOf(i, (r) => SHUF[r]) === 5) all5Shuf++; }
  HARD.sort((u, v) => u[0] - v[0] || u[1] - v[1]); HARD.forEach((q, i) => { HARD[i] = q[1]; });
  function nbOf(row) { const out = []; for (let t = 0; t < 7 && out.length < 5; t++) { const j = KNN.nbr[row * 7 + t]; if (j !== row) out.push({ row: j, dist: KNN.dist[row * 7 + t] }); } return out; }
  function setPick(i) { hard = -1; pick = ((i % PICKS.length) + PICKS.length) % PICKS.length; refreshS(); }
  function refreshS() {
    const row = hard >= 0 ? HARD[hard] : PICKS[pick], nb = nbOf(row), L = lab(row), same = nb.filter((o) => lab(o.row) === L).length, items = PICKS.map((r) => ({ row: r, pixels: ML.digitPixels(r), label: -1, status: 'unlabelled', tip: 'pool image ' + r + ': click to pick it' }));
    pickGrid.set(items); pickGrid.select(hard >= 0 ? -1 : pick);
    const nbItems = [{ row, pixels: ML.digitPixels(row), label: L, status: 'labelled', tip: '<b>the picked image</b><br>pool image ' + row + '<br>label ' + L + (shuffle ? ' (shuffled)' : '') }].concat(nb.map((o, q) => ({ row: o.row, pixels: ML.digitPixels(o.row), label: lab(o.row), status: lab(o.row) === L ? 'pseudo' : 'wrong', tip: '<b>nearest image ' + (q + 1) + '</b><br>pool image ' + o.row + '<br>distance ' + f2(o.dist) + '<br>label ' + lab(o.row) + (lab(o.row) === L ? ' (same as the picked image)' : ' (different)') })));
    nbGrid.set(nbItems);
    RS.set('img', 'pool image ' + row + (hard >= 0 ? ' (neighbours disagree: ' + (hard + 1) + ' of ' + HARD.length + ')' : ' (' + (pick + 1) + ' of 30)')); RS.set('dig', L + (shuffle ? ' (shuffled label)' : ' (true digit)')); RS.set('same', same + ' of 5', same === 5 ? 'good' : same <= 2 ? 'bad' : 'warn'); RS.set('dist', f2(nb[0].dist));
    RS.set('nn', shuffle ? pc(SM.shuffled_labels) + ' (shuffled; true labels: ' + pc(SM.nearest_neighbour_same_digit) + ')' : pc(SM.nearest_neighbour_same_digit) + ' (shuffled labels: ' + pc(SM.shuffled_labels) + ')'); RS.set('all5', shuffle ? pc(all5Shuf / POOL.n) + ' (true labels: ' + pc(all5Real / POOL.n) + ')' : pc(all5Real / POOL.n) + ' (' + n0(all5Real) + ' of ' + n0(POOL.n) + '; shuffled labels: ' + pc(all5Shuf / POOL.n) + ')'); RS.set('nn5', shuffle ? pc(d5.shuf) + ' (true labels: ' + pc(d5.real) + ')' : pc(d5.real) + ' (shuffled labels: ' + pc(d5.shuf) + ')');
    verdictS.innerHTML = shuffle ? '<b>' + same + ' of the 5 nearest images have the label ' + L + '.</b> The pictures look just as alike as before (the nearest is ' + f2(nb[0].dist) + ' away), but the labels were shuffled, so a nearest image tells you almost nothing about the label. With smoothness broken, unlabelled data cannot help.'
      : '<b>' + same + ' of the 5 nearest images show the digit ' + L + '.</b> ' + (same === 5 ? 'Close images share the digit: that is smoothness. A label on any one of them would label the other four.' : same >= 3 ? 'Most close images share the digit, but not all: smoothness is a tendency, not a law. Near a class boundary labels change.' : 'This image sits among images of other digits, so a label from a neighbour would mislead. It is not typical: ' + n0(POOL.n - all5Real) + ' of the ' + n0(POOL.n) + ' pool images (' + pc((POOL.n - all5Real) / POOL.n) + ') have at least one different digit among their 5 nearest images.');
    barsS.textContent = '';
    [{ k: 0, name: 'True labels', v: SM.nearest_neighbour_same_digit, sel: !shuffle }, { k: 1, name: 'Shuffled labels', v: SM.shuffled_labels, sel: shuffle }].forEach((r) => {
      const st = UI.cls(r.k), sw = UI.legendSwatch(st.shape, st.color);
      barsS.append(h('div', { class: 'al-bar' + (r.sel ? ' sel' : ''), role: 'listitem', 'aria-label': r.name + ': ' + pc(r.v) }, h('div', { class: 'top' }, h('span', null, sw, r.name), h('b', { text: pc(r.v) + ' (' + n0(Math.round(r.v * SM.pool)) + ' of ' + n0(SM.pool) + ')' })), h('span', { class: 'track', 'aria-hidden': 'true' }, h('i', { style: { width: (100 * r.v) + '%', background: st.color, opacity: r.sel ? '1' : '0.45' } }))));
    });
  }

  /* ===== cluster pane ===== */
  UI.note(panes.cluster, '<b>Cluster:</b> points in the same cluster usually share a label. Said the other way: the boundary between classes should run through an <b>empty strip</b>, not through the middle of a crowd.', 'callout').classList.add('al-def');
  const cp = UI.plotCard(panes.cluster, 'Two labelled points, two ways to cut', { interactive: false, equal: true, aspectFn: (w) => (w < 520 ? 1.05 : 1.5), margin: { l: 14, r: 14, t: 12, b: 12 }, label: 'Scatter plot of a toy cloud of 240 points in two classes with two labelled points, a straight line and a cut' },
    '<b>' + SSL.NOTE_TOY + '</b> <b>Fresh run:</b> each toy is a new random draw (JavaScript random numbers), so numbers differ from toy to toy. Accuracy is counted over the 238 points that are not labelled. Measured over 100 toys of this recipe: at gap 0 the straight line from the far-corner labels is right for 54% (range 45 to 60) and the cut for 50% (range 37 to 65), a coin flip; at gap 2 the line is right for 77% (71 to 84) and the cut for 100%, and the cut is right for 100% at each of the gaps 0.3, 0.5, 1, 3 and 4 that we also tried. A random pair of labels does better for the line: 62% at gap 0 (49 to 92), 89% at gap 2 (66 to 100). This toy is the best case for the cluster assumption: the strip is exactly empty. Real data rarely has one, and the 15% rule of the search was our choice.');
  cp.plot.canvas.style.touchAction = 'pan-y';
  const legC = h('div'); cp.card.insertBefore(legC, cp.cap);
  const verdictC = UI.note(panes.cluster, '', 'callout'); verdictC.classList.add('al-verdict'); verdictC.setAttribute('aria-live', 'polite');
  function refreshC() {
    EV = evaluate(CL, gap, PAIR); const e = EV, cut = e.cut, nm = ['class A', 'class B'];
    RC.set('gap', f2(gap)); RC.set('sup', pc(e.supAcc), e.supAcc >= 0.9 ? 'good' : e.supAcc < 0.7 ? 'bad' : 'warn'); RC.set('cut', pc(e.cutAcc) + (e.ambiguous ? ' (labels on one side: guessed)' : ''), e.cutAcc >= 0.9 ? 'good' : e.cutAcc < 0.7 ? 'bad' : 'warn');
    RC.set('w', f2(cut.w) + (gap > 0 ? ' (true gap ' + f2(gap) + ')' : ' (true gap 0)')); RC.set('pair', pairMode === 'corner' ? 'far corners (a bad draw)' : 'random pair ' + pairSeed);
    const found = e.cutAcc >= 0.95;
    verdictC.innerHTML = gap < 0.05 ? '<b>No gap, so the cluster assumption is false here.</b> The classes are two halves of one continuous cloud. The emptiest strip the search can find is only ' + f2(cut.w) + ' wide: no wider than the spaces between neighbouring points inside the cloud. It is a different cut from the class boundary, so the cut is right for ' + pc(e.cutAcc) + ' of the points, about a coin flip (the straight line: ' + pc(e.supAcc) + '). Unlabelled points have nothing to add.'
      : found ? '<b>The cut found the empty strip</b> (' + f2(cut.w) + ' wide, the true gap is ' + f2(gap) + '). The two labels only had to <b>name</b> the two sides, so the cut is right for ' + pc(e.cutAcc) + ' of the unlabelled points. The straight line from the same two labels is right for ' + pc(e.supAcc) + (e.supAcc > 0.95 ? ': with a gap this wide even the straight line works.' : '.')
      : '<b>The cut did not find the true gap.</b> The true gap (' + f2(gap) + ') is about as narrow as the spaces between neighbouring points inside the cloud, so the widest strip found (' + f2(cut.w) + ') is somewhere else. The cut is right for ' + pc(e.cutAcc) + ' of the points; the straight line: ' + pc(e.supAcc) + '.';
    cp.plot.setLabel('Toy cloud, gap ' + f2(gap) + ': the straight line from the two labels is right for ' + pc(e.supAcc) + ' of the unlabelled points, the cut through the emptiest strip for ' + pc(e.cutAcc));
    cp.plot.redraw(); renderLegendC();
  }
  let legSigC = '';
  function renderLegendC() {
    const sig = UI.themeMode() + (document.documentElement.getAttribute('data-theme') || '') + hideTruth; if (sig === legSigC && legC.firstChild) return; legSigC = sig; legC.textContent = ''; const col = UI.colors();
    SSL.statusLegend(legC, { pseudo: false });
    if (!hideTruth) SSL.classLegend(legC, 2, ['true class A', 'true class B']);
    UI.legend(legC, [{ label: 'straight line from the 2 labels', color: col.ink, shape: 'dash' }, { label: 'cut through the emptiest strip (shaded)', color: col.c[6], shape: 'line' }]);
  }
  cp.plot.draw = (p) => {
    if (!EV) return; const e = EV, col = p.col, c = p.ctx, X = e.X, status = new Array(X.length).fill(0), label = new Array(X.length).fill(-1); PAIR.forEach((i) => { status[i] = 1; label[i] = CL.y[i]; });
    p.xlim = [-5.8, 5.8]; p.ylim = [-5.0, 5.0]; p._layout(); p.axes({ grid: true, xticks: [], yticks: [] });
    const cut = e.cut, u = [cut.c, cut.s], v = [-cut.s, cut.c], L = 40, strip = [[u[0] * cut.lo - v[0] * L, u[1] * cut.lo - v[1] * L], [u[0] * cut.lo + v[0] * L, u[1] * cut.lo + v[1] * L], [u[0] * cut.hi + v[0] * L, u[1] * cut.hi + v[1] * L], [u[0] * cut.hi - v[0] * L, u[1] * cut.hi - v[1] * L]];
    p.clip(() => p.poly(strip, { fill: col.c[6], alpha: 0.2 }));
    const m = e.lr; p.abline(m.coef[0], m.coef[1], m.intercept[0], { color: col.ink, w: 2.4, dash: [8, 5] });
    p.abline(u[0], u[1], -cut.thr, { color: col.c[6], w: 2.8 });
    SSL.scatter(p, X, { status, label, truth: CL.y, showTruth: !hideTruth, xlim: p.xlim, ylim: p.ylim, axes: false, r: 4 });
    c.save(); c.font = '600 12.5px ' + getComputedStyle(document.body).fontFamily; c.fillStyle = col.ink2; c.textAlign = 'left'; c.textBaseline = 'top'; c.fillText('gap ' + f2(gap) + ' · line ' + pc(e.supAcc, 0) + ' · cut ' + pc(e.cutAcc, 0), p.m.l + 8, p.m.t + 6); c.restore();
  };

  /* ===== manifold pane ===== */
  UI.note(panes.manifold, '<b>Manifold:</b> the data lies along a thin curved path, so distance should be measured <b>along the data</b>, not straight through the gap. A graph joins points that are closer than epsilon, and a walk may only follow its edges.', 'callout').classList.add('al-def');
  const mp = UI.plotCard(panes.manifold, 'The 300 moons, the epsilon graph and three points', { interactive: true, equal: true, aspectFn: (w) => (w < 520 ? 1.6 : 2.0), margin: { l: 12, r: 12, t: 12, b: 12 }, label: 'The 300 moons with an epsilon graph and the points A, B and C' },
    '<b>' + SSL.NOTE_TOY + '</b> 300 points, noise 0.07 (the pinned class moons). Thin lines are graph edges. Thick lines are the shortest walks along the graph from A to B and from A to C; dashed lines are the straight lines. The larger diamond with a thick ring is the point you move: drag any of A, B, C (it snaps to the nearest data point), or focus the plot, press the keys a, b or c to choose the point and the arrow keys to move it.');
  mp.plot.canvas.style.touchAction = 'pan-y';
  const legM = h('div'); mp.card.insertBefore(legM, mp.cap);
  const verdictM = UI.note(panes.manifold, '', 'callout'); verdictM.classList.add('al-verdict'); verdictM.setAttribute('aria-live', 'polite');
  const tableCard = UI.panel(panes.manifold, 'Straight distance and distance along the data');
  const table = SSL.table(tableCard, { caption: 'Straight distance and distance along the graph for the pairs of A, B and C' });
  UI.note(tableCard, 'Epsilon is not learned from the data: you choose it. Too small and the graph breaks into many pieces. Too big and edges bridge the gap between the moons, so a label could leak from one moon to the other.').classList.add('al-cap');
  const PAIRS = [['A', 'B'], ['A', 'C'], ['B', 'C']];
  let INFO = null;
  function refreshM() {
    MG = moonGraph(MX, eps); const cc = MG.cc, edges = MG.g.nEdges, br = bridgeEdges(MG, MY); INFO = {}; PAIRS.forEach(([a, b]) => { INFO[a + b] = pairInfo(MX, MG, M[a], M[b]); });
    RM.set('eps', f2(eps)); RM.set('edges', n0(edges)); RM.set('comp', n0(cc.count) + (cc.count <= 3 ? ' (sizes ' + cc.sizes.slice().sort((x, y) => y - x).join(' + ') + ')' : ''), cc.count === 1 ? 'warn' : ''); RM.set('bridge', n0(br), br > 0 ? 'warn' : ''); RM.set('gap', f3(MOON_GAP));
    const cell = (i) => (i.reachable ? { text: f3(i.along), strong: true } : { text: 'unreachable', cls: 'bad', strong: true });
    table.set(['Pair', 'Straight', 'Along the data', 'Along ÷ straight', 'Hops'], PAIRS.map(([a, b]) => { const i = INFO[a + b]; return [{ text: a + ' to ' + b, strong: true }, f3(i.straight), cell(i), i.reachable && i.straight > 0 ? f2(i.along / i.straight) + ' ×' : 'n/a', i.reachable ? String(i.hops) : 'n/a']; }));
    const ab = INFO.AB, ac = INFO.AC;
    verdictM.innerHTML = (cc.count === 1 ? '<b>One piece.</b> ' + (eps > MOON_GAP ? 'Epsilon ' + f2(eps) + ' is bigger than ' + f3(MOON_GAP) + ', the gap between the moons, so ' + n0(br) + ' edges join them. ' : '') : '<b>' + n0(cc.count) + ' pieces' + (cc.count === 2 ? ', one per moon.</b> ' : '.</b> ') + (cc.count === 2 && eps < MOON_GAP ? 'Epsilon ' + f2(eps) + ' is smaller than ' + f3(MOON_GAP) + ', the closest distance between the moons, so no edge joins them. ' : '')) +
      'A to B: ' + f3(ab.straight) + ' straight, ' + (ab.reachable ? f3(ab.along) + ' along the data.' : 'unreachable along the data.') + ' A to C: ' + f3(ac.straight) + ' straight, ' + (ac.reachable ? f3(ac.along) + ' along the data (' + f2(ac.along / ac.straight) + ' times the straight line).' : '<b>unreachable</b>: there is no walk from A to C.');
    mp.plot.setLabel('The moons with epsilon ' + f2(eps) + ': ' + cc.count + ' pieces. A to B: ' + (ab.reachable ? f3(ab.along) : 'unreachable') + ' along the data, ' + f3(ab.straight) + ' straight. A to C: ' + (ac.reachable ? f3(ac.along) : 'unreachable') + ' along the data, ' + f3(ac.straight) + ' straight.');
    syncSlidersM(); mp.plot.redraw(); renderLegendM();
  }
  function syncSlidersM() { epsS.set(eps); actSeg.set(active); }
  let legSigM = '';
  function renderLegendM() {
    const sig = UI.themeMode() + (document.documentElement.getAttribute('data-theme') || ''); if (sig === legSigM && legM.firstChild) return; legSigM = sig; legM.textContent = ''; const col = UI.colors();
    SSL.classLegend(legM, 2, NAME_AB);
    UI.legend(legM, [{ label: 'graph edge', color: col.muted, shape: 'line' }, { label: 'edge that joins the two moons', color: col.c[2], shape: 'line' }, { label: 'shortest walk A to B', color: col.ink, shape: 'line' }, { label: 'shortest walk A to C', color: col.c[6], shape: 'line' }, { label: 'straight line (dashed)', color: col.ink2, shape: 'dash' }]);
  }
  mp.plot.draw = (p) => {
    const col = p.col, c = p.ctx, g = MG.g; p.xlim = [-1.3, 2.4]; p.ylim = [-0.78, 1.24]; p._layout(); p.axes({ grid: true, xticks: [], yticks: [] });
    c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip(); c.lineWidth = 1; c.strokeStyle = col.muted; c.globalAlpha = g.nEdges > 4000 ? 0.16 : 0.3; c.beginPath(); const bridges = [];
    for (let i = 0; i < g.n; i++) for (const j of g.adj[i]) if (j > i) { if (MY[i] !== MY[j]) { bridges.push([i, j]); continue; } c.moveTo(p.X(MX[i][0]), p.Y(MX[i][1])); c.lineTo(p.X(MX[j][0]), p.Y(MX[j][1])); }
    c.stroke(); c.globalAlpha = 0.95; c.strokeStyle = col.c[2]; c.lineWidth = 2; c.beginPath(); for (const [i, j] of bridges) { c.moveTo(p.X(MX[i][0]), p.Y(MX[i][1])); c.lineTo(p.X(MX[j][0]), p.Y(MX[j][1])); } c.stroke(); c.restore();
    SSL.scatter(p, MX, { truth: MY, showTruth: true, xlim: p.xlim, ylim: p.ylim, axes: false, r: 4.2 });
    const ab = INFO.AB, ac = INFO.AC, pt = (r) => [MX[r][0], MX[r][1]];
    p.seg(MX[M.A][0], MX[M.A][1], MX[M.B][0], MX[M.B][1], { color: col.ink2, w: 1.6, dash: [5, 5] }); p.seg(MX[M.A][0], MX[M.A][1], MX[M.C][0], MX[M.C][1], { color: col.ink2, w: 1.6, dash: [5, 5] });
    if (ab.reachable) SSL.path(p, MX, ab.path, { color: col.ink, w: 3.6, dots: false }); if (ac.reachable) SSL.path(p, MX, ac.path, { color: col.c[6], w: 3.6, dots: false });
    ['A', 'B', 'C'].forEach((k) => {
      const q = pt(M[k]), x = p.X(q[0]), y = p.Y(q[1]), on = active === k; UI.markerPath(c, 'diamond', x, y, on ? 14 : 11); c.fillStyle = col.surface; c.fill(); c.lineWidth = on ? 4 : 2; c.strokeStyle = on ? col.accent : col.ink; c.stroke();
      c.font = '800 13px ' + getComputedStyle(document.body).fontFamily; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillStyle = col.ink; c.fillText(k, x, y + 0.5);
    });
    p.text(p.m.l + 8, p.m.t + 12, 'Point you move: ' + active + ' · epsilon ' + f2(eps) + ' · ' + MG.cc.count + (MG.cc.count === 1 ? ' piece' : ' pieces'), { px: true, size: 12.5, weight: 600, color: col.ink2, halo: true });
  };
  /* drag: pick the nearest of A, B, C, then follow the pointer to the nearest data point */
  const rows300 = MX.map((_, i) => i);
  let dragging = null;
  const nearestMarker = (e) => { let best = null, bd = 22 * 22; ['A', 'B', 'C'].forEach((k) => { const dx = mp.plot.X(MX[M[k]][0]) - e.px, dy = mp.plot.Y(MX[M[k]][1]) - e.py, d = dx * dx + dy * dy; if (d <= bd) { bd = d; best = k; } }); return best; };
  mp.plot.on('down', (e) => { const k = nearestMarker(e); if (!k) return false; active = k; dragging = k; refreshM(); mp.plot.canvas.style.cursor = 'grabbing'; return true; });
  mp.plot.on('move', (e) => { if (!dragging) return; const r = SSL.nearest(mp.plot, MX, rows300, e.px, e.py, 60); if (r >= 0 && r !== M[dragging]) { M[dragging] = r; refreshM(); } });
  mp.plot.on('up', () => { dragging = null; mp.plot.canvas.style.cursor = ''; });
  mp.plot.on('hover', (e) => { mp.plot.canvas.style.cursor = nearestMarker(e) ? 'grab' : ''; });
  /** the data point nearest to `row` in the direction (dx, dy): inside a cone of 60 degrees first, then any point ahead */
  function stepTo(row, dx, dy) {
    let best = -1, bd = Infinity, any = -1, ad = Infinity;
    for (let j = 0; j < MX.length; j++) { if (j === row) continue; const vx = MX[j][0] - MX[row][0], vy = MX[j][1] - MX[row][1], d = Math.hypot(vx, vy), dot = (vx * dx + vy * dy) / d; if (dot <= 0) continue; if (dot >= 0.5 && d < bd) { bd = d; best = j; } if (d < ad) { ad = d; any = j; } }
    return best >= 0 ? best : any >= 0 ? any : row;
  }
  mp.plot.canvas.addEventListener('keydown', (ev) => {
    const k = ev.key; if (k === 'a' || k === 'b' || k === 'c') { active = k.toUpperCase(); refreshM(); ev.preventDefault(); return; }
    const d = k === 'ArrowRight' ? [1, 0] : k === 'ArrowLeft' ? [-1, 0] : k === 'ArrowUp' ? [0, 1] : k === 'ArrowDown' ? [0, -1] : null; if (!d) return;
    M[active] = stepTo(M[active], d[0], d[1]); refreshM(); ev.preventDefault();
  });

  /* ----- state sync ----- */
  function syncAll() {
    TABS.forEach((t) => { const on = tab === t.key; panes[t.key].hidden = !on; t.groups.forEach((g) => { g.hidden = !on; }); tabBtn[t.key].setAttribute('aria-selected', on ? 'true' : 'false'); tabBtn[t.key].tabIndex = on ? 0 : -1; });
    gapS.set(gap); shufCk.set(shuffle); hideCk.set(hideTruth); pairSeg.set(pairMode);
    if (tab === 'smooth') refreshS(); else if (tab === 'cluster') refreshC(); else refreshM();
    requestAnimationFrame(() => { cp.plot.resize(); mp.plot.resize(); });
  }
  window.addEventListener('themechange', () => { legSigC = ''; legSigM = ''; if (tab === 'cluster') renderLegendC(); else if (tab === 'manifold') renderLegendM(); else refreshS(); });

  /* ----- start ----- */
  syncAll();
})();
