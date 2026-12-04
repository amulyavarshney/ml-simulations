/* Comparing four methods on the 5,852 real customers: K-means, a Gaussian mixture, Ward and HDBSCAN scored with the silhouette (all points and non-noise points),
 * Davies-Bouldin, Calinski-Harabasz and stability, the noise share beside every score, a profile of the selected method and a "what each score would choose" row.
 * The class rows come from the pinned scikit-learn labels (ML.pinnedLabels), so every number is recomputed here and equals the Session 9 table. */
(function () {
  'use strict';
  const { stage, side } = UI.shell('clustering-density/customer-scorecard');
  const h = UI.h;

  /* DATA-BEGIN: no UI in this block, so the same code can be run in Node to check every number on the page */
  const CUST = ML.retailLogStd(), Z = CUST.Z, RAW = CUST.raw, N = Z.length;
  /** the rows of the class table. stab = the class run (scikit-learn, 20 random 80% subsamples of all customers, mean ARI with lowest and highest pair); subNoise = noise share inside those subsamples */
  const CLASS_ROWS = [
    { key: 'kmeans', short: 'K-means', label: 'K-means, K = 5', pin: 'retail_K-means_K5', stab: { mean: 0.920, min: 0.770, max: 0.992 }, subNoise: 0, names: true },
    { key: 'gmm', short: 'GMM', label: 'Gaussian mixture, K = 5', pin: 'retail_GMM_K5', stab: { mean: 0.900, min: 0.805, max: 0.978 }, subNoise: 0, names: true },
    { key: 'ward', short: 'Ward', label: 'Ward, K = 5', pin: 'retail_Ward_K5', stab: { mean: 0.506, min: 0.355, max: 0.744 }, subNoise: 0, names: true },
    { key: 'hdb100', short: 'HDBSCAN 100', label: 'HDBSCAN, min_cluster_size 100', pin: 'retail_HDBSCAN_min_cluster_size100', mcs: 100, stab: { mean: 0.952, min: 0.935, max: 0.967 }, subNoise: 0.341, subClusters: 2, names: false },
    { key: 'hdb300', short: 'HDBSCAN 300', label: 'HDBSCAN, min_cluster_size 300', pin: 'retail_HDBSCAN_min_cluster_size300', mcs: 300, stab: { mean: 1.000, min: 1.000, max: 1.000 }, subNoise: 1, subClusters: 0, names: false },
  ];
  const clusterCount = (lab) => { const s = new Set(); for (let i = 0; i < lab.length; i++) if (lab[i] >= 0) s.add(lab[i]); return s.size; };
  /** the scores of one labeling of the customers, as a generator (yields the fraction done): silhouette on all points (noise is one extra cluster) and on non-noise points, Davies-Bouldin and Calinski-Harabasz on the non-noise points (the class table)
   *  and with the noise as one cluster. A score that needs two groups is NaN when there are fewer. */
  function* scoreGen(lab) {
    const k = clusterCount(lab); let nz = 0; for (let i = 0; i < lab.length; i++) if (lab[i] < 0) nz++;
    const noise = nz / lab.length, groups = k + (nz ? 1 : 0), sizes = []; for (let c = 0; c < k; c++) sizes.push(0); for (let i = 0; i < lab.length; i++) if (lab[i] >= 0) sizes[lab[i]]++;
    const r = { k, noise, nNoise: nz, n: lab.length, sizes: sizes.sort((a, b) => b - a) };
    r.silAll = groups >= 2 ? ML.silhouette(Z, lab) : NaN; yield 0.3;
    r.silClean = k < 2 ? NaN : nz ? ML.silhouette(Z, lab, { ignoreNoise: true }) : r.silAll; yield 0.6;
    r.db = ML.daviesBouldin(Z, lab, { ignoreNoise: true }); r.ch = ML.calinskiHarabasz(Z, lab, { ignoreNoise: true });
    r.dbAll = nz ? ML.daviesBouldin(Z, lab) : r.db; r.chAll = nz ? ML.calinskiHarabasz(Z, lab) : r.ch; yield 1;
    return r;
  }
  const COLS = [
    { id: 'silAll', head: 'Silhouette, all points', dir: 1, get: (r) => r.sc.silAll },
    { id: 'silClean', head: 'Silhouette, non-noise points', dir: 1, get: (r) => r.sc.silClean },
    { id: 'db', head: 'Davies-Bouldin', dir: -1, get: (r, m) => (m === 'all' ? r.sc.dbAll : r.sc.db) },
    { id: 'ch', head: 'Calinski-Harabasz', dir: 1, get: (r, m) => (m === 'all' ? r.sc.chAll : r.sc.ch) },
    { id: 'stab', head: 'Stability', dir: 1, get: (r) => (r.stab ? r.stab.mean : NaN) },
  ];
  /** the index of the best row for every column (the first one wins a tie; rows without the score are skipped) */
  function winners(rows, mode) {
    const w = {}; COLS.forEach((c) => { let best = -1, bv = NaN; rows.forEach((r, i) => { if (!r.sc) return; const v = c.get(r, mode); if (!Number.isFinite(v)) return; if (best < 0 || (c.dir > 0 ? v > bv : v < bv)) { best = i; bv = v; } }); w[c.id] = best; }); return w;
  }
  /** profile of one labeling: per cluster the size, the medians of recency, orders and spend (original units) and the share of the revenue; clusters ordered by median spend (highest first); noise last */
  function profileOf(lab) {
    const K = Math.max.apply(null, lab) + 1, tot = RAW.reduce((a, r) => a + r[2], 0), idx = Array.from({ length: K + 1 }, () => []);
    for (let i = 0; i < lab.length; i++) idx[lab[i] < 0 ? K : lab[i]].push(i);
    const one = (rows, k) => { const m = [0, 1, 2].map((j) => (rows.length ? ML.median(rows.map((i) => RAW[i][j])) : NaN)); return { k, n: rows.length, share: rows.length / lab.length, med: m, rev: rows.reduce((a, i) => a + RAW[i][2], 0) / tot }; };
    const cl = []; for (let k = 0; k < K; k++) if (idx[k].length) cl.push(one(idx[k], k));
    cl.sort((a, b) => b.med[2] - a.med[2]); cl.forEach((c, r) => { c.rank = r; });
    return { clusters: cl, noise: idx[K].length ? one(idx[K], -1) : null };
  }
  const money = (v) => '£' + Math.round(v).toLocaleString('en-US');
  /** the first draft of the one-paragraph recommendation for a row, from its numbers: the facts are filled in, the judgement is left as blanks (____) for the learner */
  function draft(row, prof, names, mode) {
    const s = row.sc, pc = (v) => (100 * v).toFixed(1) + '%', f = (v, d) => (Number.isFinite(v) ? v.toFixed(d == null ? 3 : d) : 'n/a'), db = mode === 'all' ? s.dbAll : s.db, plural = (v, w) => v + ' ' + w + (v === 1 ? '' : 's');
    const lines = prof.clusters.map((c, i) => '- Cluster ' + (i + 1) + (names ? ' (' + names[i] + ')' : '') + ': ' + c.n.toLocaleString('en-US') + ' customers (' + pc(c.share) + '), last order ' + plural(Math.round(c.med[0]), 'day') + ' ago, ' + plural(+c.med[1].toFixed(1), 'order') + ', median spend ' + money(c.med[2]) + ', ' + pc(c.rev) + ' of the revenue');
    if (prof.noise) lines.push('- Noise: ' + prof.noise.n.toLocaleString('en-US') + ' customers (' + pc(prof.noise.share) + ') get no segment, and they hold ' + pc(prof.noise.rev) + ' of the revenue');
    return 'I would use ____ (name the method) for the next campaign.\n\nThe numbers for ' + row.label + ': ' + pc(1 - s.noise) + ' of the customers get a segment (noise ' + pc(s.noise) + '). Silhouette on all points ' + f(s.silAll) + ', Davies-Bouldin ' + f(db) + ', stability over random 80% samples ' + (row.stab ? f(row.stab.mean) : 'not measured here') + '.\n\nWhat the clusters look like (medians):\n' + lines.join('\n') + '\n\nMy worry: ____.\nBefore the team uses it I would check: ____.';
  }
  const CHECKS = [
    { label: 'names a method (first blank filled)', ok: (t) => !/I would use\s*_{3,}/.test(t) && /I would use\s+\S/.test(t) },
    { label: 'still gives the noise share', ok: (t) => /noise/i.test(t) && /\d+(\.\d+)?%/.test(t) },
    { label: 'uses at least two different scores', ok: (t) => [/silhouette/i, /davies/i, /calinski/i, /stabilit|\bARI\b/i].filter((r) => r.test(t)).length >= 2 },
    { label: 'still describes the customers with medians, sizes or spend', ok: (t) => /median|spend|£|orders|recency|customers \(/i.test(t) },
    { label: 'says what worries you (second blank filled)', ok: (t) => /My worry:\s*(?!_{3})\S/.test(t) },
    { label: 'says what you would check first (third blank filled)', ok: (t) => /would check:\s*(?!_{3})\S/.test(t) },
  ];
  /* DATA-END */

  /* ---------- state ---------- */
  const state = { mcs: 50, mode: 'clean', show: 'kmeans', live: null, liveBusy: false };
  const rows = CLASS_ROWS.map((r) => Object.assign({}, r, { lab: ML.pinnedLabels(r.pin), sc: null }));
  const liveCache = {}; let liveJob = null, liveId = 0, baseJob = null, text = null;
  const css = h('style', { text: '.csc .tablewrap table{min-width:640px}.csc table.t td small,.csc table.t th small{display:block;color:var(--muted);font-size:11.5px;font-weight:500}.csc table.t th small{font-weight:500}.csc tr.cur td{background:var(--mid)}.csc tr.live td:first-child{border-left:4px solid var(--c1)}.csc tfoot th,.csc tfoot td{border-top:2px solid var(--axis);font-weight:700;vertical-align:top}.csc tfoot td small{font-weight:500}.csc td.dim{color:var(--muted)}.csc .rsel{display:flex;gap:8px;align-items:flex-start;text-align:left}.csc .rsel input{margin-top:3px;flex:none;width:16px;height:16px;accent-color:var(--c1)}.csc .rsel label{font-weight:600;cursor:pointer}.csc .alert{border-left:4px solid var(--warn);background:var(--surface);padding:9px 13px;border-radius:0 8px 8px 0}.csc .alert b.hd{display:block;color:var(--ink);margin-bottom:3px}.csc .asks{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px 16px;margin:8px 6px 0;font-size:13.5px;color:var(--ink2)}.csc .asks b{color:var(--ink)}.csc textarea{width:100%;min-height:15rem;padding:9px 11px;border-radius:8px;border:1px solid var(--line);background:var(--surface);color:var(--ink);font:inherit;font-size:14px;line-height:1.45;resize:vertical}.csc .chk>div{display:grid;grid-template-columns:3.2rem minmax(0,1fr);gap:8px;margin:5px 0;font-size:14px}.csc .chk b.ok{color:var(--good)}.csc .chk b.no{color:var(--warn)}.csc .swipe{display:none}@media(max-width:700px){.csc .swipe{display:block;margin:4px 6px 6px}.csc .tablewrap table{min-width:560px}.csc .rsel label{font-size:13px}}.csc .sw{display:inline-flex;align-items:center;gap:6px}.csc .sw svg{width:14px;height:14px;flex:none}' });
  document.head.append(css); stage.classList.add('csc'); side.classList.add('csc');

  /* ---------- side column ---------- */
  const box = UI.predict(side, { title: 'Predict first', q: 'Five clusterings of the same 5,852 customers: K-means, a Gaussian mixture, Ward, and HDBSCAN with min_cluster_size 100 and 300. <b>Which one does the silhouette (all points) pick, and which one does Davies-Bouldin (lower is better) pick?</b>',
    options: ['Both pick K-means: it is the method everyone uses', 'The silhouette picks K-means; Davies-Bouldin picks HDBSCAN 300, which makes 77% of the customers noise', 'The silhouette picks the Gaussian mixture; Davies-Bouldin picks Ward', 'Both pick HDBSCAN 100'], answer: 1, reveal: 'Press a button to see the answer.',
    onReveal() { box.querySelector('.reveal').innerHTML = revealText(); } });
  function revealText() {
    const all = rows.filter((r) => r.sc); if (all.length < 5) return 'The scores are still being computed. Look at the table in a moment.';
    const w = winners(rows.slice(0, 5), 'clean'), fx = (id) => rows[w[id]].short + ' (' + (id === 'ch' ? CLU.n(COLS.find((c) => c.id === id).get(rows[w[id]], 'clean')) : DEN.score(COLS.find((c) => c.id === id).get(rows[w[id]], 'clean'))) + ')';
    return '<b>The silhouette picks K-means (' + DEN.score(rows[0].sc.silAll) + '). Davies-Bouldin picks HDBSCAN 300 (' + DEN.score(rows[4].sc.db) + '), a clustering that leaves 77.0% of the customers as noise.</b> The silhouette on the non-noise customers would pick HDBSCAN 300 too (' + DEN.score(rows[4].sc.silClean) + ') and Calinski-Harabasz picks ' + fx('ch').split(' (')[0] + '. A score computed after throwing most customers away looks good. Read the Noise column before any score.';
  }
  const c1 = UI.panel(side, 'HDBSCAN: your min_cluster_size');
  const mS = UI.slider(c1, { label: 'min_cluster_size', min: 30, max: 300, step: 10, value: state.mcs, fmt: (v) => String(Math.round(v)), help: 'The smallest group HDBSCAN may call a cluster, counted in customers. 100 and 300 are the class settings (instant); the others are a fresh fit of about 0.9 s.', onInput(v) { state.mcs = Math.round(v); setLive(); } });
  UI.buttons(c1, [{ id: 'c100', label: 'Class setting 100', onClick() { mS.set(100); state.mcs = 100; setLive(); } }, { id: 'c300', label: 'Class setting 300', onClick() { mS.set(300); state.mcs = 300; setLive(); } }]);
  const pg = UI.progress(c1), liveNote = UI.note(c1, '');
  const c2 = UI.panel(side, 'How noise is scored');
  UI.seg(c2, { label: 'Davies-Bouldin and Calinski-Harabasz on', value: state.mode, options: [{ value: 'clean', label: 'Non-noise points' }, { value: 'all', label: 'All points' }], help: 'The class table scores the non-noise points only. "All points" puts the noise into one extra cluster, as scikit-learn does for the silhouette.', onChange(v) { state.mode = v; renderTable(); renderNotes(); loadDraft(false); } });
  const c3 = UI.panel(side, 'Profile and scatter of');
  const showSel = UI.select(c3, { label: 'Method', value: state.show, options: rows.map((r) => ({ value: r.key, label: r.label })).concat([{ value: 'live', label: 'HDBSCAN, your min_cluster_size' }]), onChange(v) { state.show = v; renderTable(); renderProfile(); } });
  const c4 = UI.panel(side, 'The selected method');
  const R = UI.read(c4, [{ id: 'm', label: 'Method' }, { id: 'src', label: 'Labels from' }, { id: 'k', label: 'Clusters' }, { id: 'noise', label: 'Noise share' }, { id: 'cov', label: 'Customers in a cluster' }, { id: 'big', label: 'Largest cluster' }, { id: 'small', label: 'Smallest cluster' }]);

  /* ---------- the scorecard ---------- */
  const tc = EVU.card(stage, 'The scorecard: five clusterings of the same 5,852 customers');
  const thead = h('thead'), tbody = h('tbody'), tfoot = h('tfoot');
  tc.append(h('p', { class: 'note swipe', text: 'Swipe the table sideways to see every column.' }));
  tc.append(h('div', { class: 'tablewrap' }, h('table', { class: 't compact', id: 'scorecard' }, h('caption', { class: 'sr-only', text: 'Scorecard of the clusterings: clusters, noise share, four scores and stability' }), thead, tbody, tfoot)));
  const progBase = UI.progress(tc), progBox = tc.lastElementChild, tNote = UI.note(tc, '', 'callout');
  UI.note(tc, 'Class rows use the labels of the class run (scikit-learn 1.9.1), and every score is recomputed here from those labels, so the table equals the one on the slides. The last row is a fresh HDBSCAN fit on this page. <b>Stability</b> is the mean ARI of 20 random 80% subsamples of all customers in the class run (lowest and highest pair in brackets): see the <a href="../cluster-stability/">stability page</a>. The silhouette, Davies-Bouldin and Calinski-Harabasz use the log, standardised recency, orders and spend.');
  const asks = h('div', { class: 'asks' }, [['Silhouette', 'Is a customer closer to its own cluster than to the next one? From −1 to 1, higher is better.'], ['Davies-Bouldin', 'How big is each cluster compared with the gap to its nearest neighbour? 0 and up, lower is better.'], ['Calinski-Harabasz', 'Spread between cluster centres divided by spread inside clusters, scaled by (n − k) ÷ (k − 1). Higher is better. It has no penalty for K, so compare it only at equal K.'], ['Stability', 'Do other random samples give the same clusters? Mean ARI, 1 means always.']].map((a) => h('div', null, h('b', { text: a[0] + ': ' }), a[1])));
  tc.append(asks);

  const rowFor = (key) => (key === 'live' ? liveRow() : rows.find((r) => r.key === key));
  function liveRow() {
    const m = state.mcs, cls = rows.find((r) => r.mcs === m);
    if (cls) return { key: 'live', short: 'HDBSCAN ' + m, label: 'HDBSCAN, your min_cluster_size ' + m, mcs: m, same: cls, lab: cls.lab, sc: cls.sc, stab: cls.stab, subNoise: cls.subNoise, subClusters: cls.subClusters, names: false };
    const c = liveCache[m]; return { key: 'live', short: 'HDBSCAN (yours, ' + m + ')', label: 'HDBSCAN, your min_cluster_size ' + m, mcs: m, lab: c ? c.lab : null, sc: c ? c.sc : null, stab: null, names: false, ms: c ? c.ms : null };
  }
  const rankRows = () => { const lr = liveRow(); return rows.concat(lr.same ? [] : [lr]); };
  const fmtScore = (v, d) => (Number.isFinite(v) ? CLU.f(v, d == null ? 3 : d) : 'n/a');
  function renderTable() {
    const all = rankRows(), w = winners(all, state.mode), lr = liveRow(); thead.textContent = ''; tbody.textContent = ''; tfoot.textContent = '';
    const th = (a, b) => h('th', { scope: 'col' }, a, b ? h('small', { text: b }) : null);
    thead.append(h('tr', null, th('Method'), th('Clusters'), th('Noise', 'share of customers'), th('Silhouette', 'all points, higher is better'), th('Silhouette', 'non-noise points'), th('Davies-Bouldin', (state.mode === 'clean' ? 'non-noise points' : 'all points') + ', lower is better'), th('Calinski-Harabasz', (state.mode === 'clean' ? 'non-noise points' : 'all points') + ', higher is better'), th('Stability', 'class run, higher is better')));
    const mk = (r, isLive) => {
      const sc = r.sc, id = r.key, ready = !!sc, win = (c) => ready && all[w[c]] && (all[w[c]] === r || (isLive && r.same && all[w[c]] === r.same)) ? 'good' : '';
      const noiseCls = ready && sc.noise >= 0.5 ? 'bad' : ready && sc.noise >= 0.2 ? 'warn' : '';
      const radio = h('input', { type: 'radio', name: 'show', id: 'show-' + id, checked: state.show === id, onchange() { state.show = id; showSel.set(id); renderTable(); renderProfile(); } });
      const first = h('td', null, h('div', { class: 'rsel' }, radio, h('label', { for: 'show-' + id }, r.label, isLive && r.same ? h('small', { text: 'same as the class row above' }) : null, isLive && !r.same && r.ms != null ? h('small', { text: 'fresh fit, ' + (r.ms / 1000).toFixed(1) + ' s' }) : null)));
      const stabCell = r.stab ? h('td', { class: win('stab') }, CLU.f(r.stab.mean, 3) + ' (' + CLU.f(r.stab.min, 2) + ' to ' + CLU.f(r.stab.max, 2) + ')', r.subNoise > 0.01 ? h('small', { text: r.subClusters === 0 ? 'no cluster found in 20 of 20 subsamples (100% noise)' : r.subClusters + ' clusters in every subsample, noise ' + CLU.pct(r.subNoise, 0) }) : null) : h('td', { class: 'dim', text: isLive ? 'not measured here' : '–' });
      return h('tr', { class: (state.show === id ? 'cur ' : '') + (isLive ? 'live' : '') }, first,
        h('td', { text: ready ? String(sc.k) : '…' }), h('td', { class: noiseCls, text: ready ? CLU.pct(sc.noise, 1) : '…' }),
        h('td', { class: win('silAll'), text: ready ? fmtScore(sc.silAll) : '…' }), h('td', { class: win('silClean'), text: ready ? fmtScore(sc.silClean) : '…' }),
        h('td', { class: win('db'), text: ready ? fmtScore(state.mode === 'all' ? sc.dbAll : sc.db) : '…' }), h('td', { class: win('ch'), text: ready ? (Number.isFinite(state.mode === 'all' ? sc.chAll : sc.ch) ? CLU.n(state.mode === 'all' ? sc.chAll : sc.ch) : 'n/a') : '…' }), stabCell);
    };
    rows.forEach((r) => tbody.append(mk(r, false))); tbody.append(mk(lr, true));
    const nm = (c) => { const r = all[w[c.id]]; return r ? h('td', null, r.short, h('small', { text: 'noise ' + CLU.pct(r.sc.noise, 0) })) : h('td', { text: '…' }); };
    tfoot.append(h('tr', null, h('th', { scope: 'row', text: 'Would choose' }), h('td', { text: '' }), h('td', { text: '' }), COLS.map(nm)));
  }
  function renderNotes() {
    const all = rankRows().filter((r) => r.sc); if (all.length < 5) { tNote.textContent = 'Computing the scores…'; return; }
    const w = winners(rankRows(), state.mode), rr = rankRows(), pick = (c) => rr[w[c]], names = {};
    COLS.forEach((c) => { const r = pick(c.id); if (r) names[c.id] = r; });
    const uniq = new Set(Object.values(names).map((r) => r.short)).size, nz = (r) => CLU.pct(r.sc.noise, 0), who = (id) => '<b>' + names[id].short + '</b> (noise ' + nz(names[id]) + ')';
    tNote.innerHTML = '<b>The scores pick ' + uniq + ' different method' + (uniq === 1 ? '' : 's') + '.</b> Silhouette on all points: ' + who('silAll') + '. Silhouette on non-noise points: ' + who('silClean') + '. Davies-Bouldin: ' + who('db') + '. Calinski-Harabasz: ' + who('ch') + '. Stability: ' + who('stab') + (names.stab.key === 'hdb300' ? ', but in the class run HDBSCAN found no cluster at all in any of its 20 subsamples, so its 1.000 is the stability of an empty answer' : '') + '. A score is only as honest as the noise share beside it.';
  }

  /* ---------- profile ---------- */
  const pcard = EVU.card(stage, 'Profile of the selected method: medians in original units'); const pHead = h('p', { class: 'note' }); pcard.append(pHead);
  const ptb = h('tbody'), pth = h('thead'); pcard.append(h('div', { class: 'tablewrap' }, h('table', { class: 't compact', id: 'profile' }, h('caption', { class: 'sr-only', text: 'Size and median recency, orders and spend of every cluster of the selected method' }), pth, ptb)));
  const pNote = UI.note(pcard, '', 'callout');
  const SC = UI.plotCard(stage, 'The customers on log scales, coloured by the selected method', { aspectFn: (w) => (w < 520 ? 1.15 : 1.6), margin: { l: 66, r: 12, t: 12, b: 44 }, label: 'Scatter of orders against spend for every customer, coloured by cluster' }, 'Each marker is one customer. Colour and shape show the cluster; grey crosses are noise. The vertical stripes are customers with the same number of orders (27.6% have exactly one).');
  const legBox = h('div'); SC.card.append(legBox);
  const tickSet = { orders: [1, 2, 5, 10, 20, 50, 100, 300], spend: [10, 100, 1000, 10000, 100000] };
  const zOf = (v, j) => (Math.log1p(v) - CUST.mean[j]) / CUST.sd[j];
  let profCache = null;
  function current() { const r = rowFor(state.show); return r && r.lab ? r : null; }
  function profFor(r) { if (!profCache || profCache.lab !== r.lab) { const p = profileOf(r.lab); let names = null; if (r.names && p.clusters.length === 5) names = ML.nameSegments(p.clusters.map((c) => c.med)); profCache = { lab: r.lab, p, names, rank: new Map(p.clusters.map((c) => [c.k, c.rank])) }; } return profCache; }
  function renderProfile() {
    const r = current(); pth.textContent = ''; ptb.textContent = ''; legBox.textContent = '';
    if (!r || !r.sc) { pHead.textContent = state.show === 'live' ? 'The fit for this min_cluster_size is still running…' : 'Computing…'; pNote.textContent = ''; SC.plot.redraw(); renderReadouts(); return; }
    const pf = profFor(r), P = pf.p, names = pf.names, tot = N;
    pHead.innerHTML = '<b>' + r.label + '</b>: ' + P.clusters.length + ' cluster' + (P.clusters.length === 1 ? '' : 's') + (P.noise ? ' and ' + CLU.pct(P.noise.share, 1) + ' noise' : '') + '. Clusters are ordered by median spend, highest first.';
    pth.append(h('tr', null, ['Cluster', 'Customers', 'Share', 'Median recency (days)', 'Median orders', 'Median spend', 'Share of revenue'].map((t) => h('th', { scope: 'col', text: t }))));
    const line = (c, label, st) => { const sw = UI.legendSwatch(st.shape, st.color); sw.style.width = '14px'; sw.style.height = '14px'; sw.style.flex = 'none'; return h('tr', null, h('td', null, h('span', { class: 'sw' }, sw, h('b', { text: label }))), h('td', { text: CLU.n(c.n) }), h('td', { text: CLU.pct(c.share, 1) }), h('td', { text: CLU.sig(c.med[0]) }), h('td', { text: CLU.sig(c.med[1]) }), h('td', { text: CLU.money(c.med[2]) }), h('td', { text: CLU.pct(c.rev, 1) })); };
    P.clusters.forEach((c, i) => ptb.append(line(c, (i + 1) + '. ' + (names ? names[i] : 'Cluster ' + (i + 1)), UI.cls(c.rank))));
    if (P.noise) ptb.append(line(P.noise, 'Noise (no cluster)', { shape: 'cross', color: UI.colors().muted }));
    const all = [0, 1, 2].map((j) => ML.median(RAW.map((q) => q[j]))); ptb.append(h('tr', { style: { color: 'var(--muted)' } }, h('td', { text: 'All customers' }), h('td', { text: CLU.n(tot) }), h('td', { text: '100%' }), h('td', { text: CLU.sig(all[0]) }), h('td', { text: CLU.sig(all[1]) }), h('td', { text: CLU.money(all[2]) }), h('td', { text: '100%' })));
    const legItems = P.clusters.map((c, i) => ({ label: (names ? names[i] : 'Cluster ' + (i + 1)), color: UI.cls(c.rank).color, shape: UI.cls(c.rank).shape })); if (P.noise) legItems.push({ label: 'Noise', color: UI.colors().muted, shape: 'cross' }); UI.legend(legBox, legItems);
    if (names) { const cnt = {}; names.forEach((x) => { cnt[x] = (cnt[x] || 0) + 1; }); const rep = Object.keys(cnt).filter((x) => cnt[x] > 1);
      pNote.innerHTML = rep.length ? '<b>Names repeat:</b> ' + rep.map((x) => '"' + x + '" is used ' + cnt[x] + ' times').join(', ') + '. The naming rule has only five names and cuts on medians (spend above £10,000: Champions; recency above 300 days: Lost one-timers or Slipping repeaters; at most 2.5 orders: Recent newcomers; the rest: Loyal regulars), so it cannot tell neighbouring clusters apart' + (r.key === 'kmeans' ? ', and the top K-means cluster has a median spend of ' + CLU.money(P.clusters[0].med[2]) + ', just under the £10,000 line, so there is no Champions row' : '') + '. Read the medians, not the names.' : 'The rule gives five different names here, one per cluster.';
    } else pNote.innerHTML = '<b>No names here.</b> The naming rule was written for five clusters of the Gaussian mixture. ' + (P.clusters.length < 5 ? 'This method has ' + P.clusters.length + ' cluster' + (P.clusters.length === 1 ? '' : 's') + (P.noise ? ' and a noise group of ' + CLU.n(P.noise.n) + ' customers' : '') + ', so read the medians.' : 'Read the medians.');
    SC.plot.redraw(); renderReadouts(); loadDraft(false);
  }
  SC.plot.draw = (p) => {
    p.xlim = [-1.4, 5.7]; p.ylim = [-4.3, 5.1]; p._layout(); const xt = tickSet.orders.map((v) => zOf(v, 1)), yt = tickSet.spend.map((v) => zOf(v, 2));
    p.axes({ xticks: xt, yticks: yt, xfmt: (v) => String(tickSet.orders[xt.findIndex((q) => Math.abs(q - v) < 1e-9)] || ''), yfmt: (v) => { const t = tickSet.spend[yt.findIndex((q) => Math.abs(q - v) < 1e-9)]; return t == null ? '' : '£' + CLU.n(t); }, xlabel: 'orders (log scale)', ylabel: 'total spend (log scale)' });
    const r = current(); if (!r || !r.sc) { p.text(2, 0.5, 'computing…', { align: 'center', size: 14 }); return; }
    const pf = profFor(r), c = p.ctx, col = p.col, groups = new Map(); for (let i = 0; i < N; i++) { const k = r.lab[i] < 0 ? -1 : pf.rank.get(r.lab[i]); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(i); }
    c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip();
    Array.from(groups.keys()).sort((a, b) => (b < 0) - (a < 0) || a - b).forEach((k) => {
      const st = CLU.cls(k), rr = k < 0 ? 2.2 : 2.9; c.beginPath(); c.globalAlpha = k < 0 ? 0.75 : 0.7;
      groups.get(k).forEach((i) => { const x = p.X(Z[i][1]), y = p.Y(Z[i][2]); switch (st.shape) {
        case 'triangle': c.moveTo(x, y - rr * 1.15); c.lineTo(x + rr * 1.05, y + rr * 0.8); c.lineTo(x - rr * 1.05, y + rr * 0.8); c.closePath(); break;
        case 'square': c.rect(x - rr * 0.9, y - rr * 0.9, rr * 1.8, rr * 1.8); break;
        case 'diamond': c.moveTo(x, y - rr * 1.2); c.lineTo(x + rr * 1.2, y); c.lineTo(x, y + rr * 1.2); c.lineTo(x - rr * 1.2, y); c.closePath(); break;
        case 'cross': c.moveTo(x - rr, y - rr); c.lineTo(x + rr, y + rr); c.moveTo(x + rr, y - rr); c.lineTo(x - rr, y + rr); break;
        default: c.moveTo(x + rr, y); c.arc(x, y, rr, 0, 2 * Math.PI); } });
      if (st.shape === 'cross') { c.strokeStyle = k < 0 ? col.muted : st.color; c.lineWidth = 1.5; c.lineCap = 'round'; c.stroke(); } else { c.fillStyle = st.color; c.fill(); }
    });
    c.restore(); p.setLabel('Scatter of ' + CLU.n(N) + ' customers, orders against spend, coloured by ' + r.label + (r.sc.noise > 0 ? ', noise ' + CLU.pct(r.sc.noise, 1) : ''));
  };
  function renderReadouts() {
    const r = current(); if (!r || !r.sc) { ['m', 'src', 'k', 'noise', 'cov', 'big', 'small'].forEach((id) => R.set(id, '…')); R.set('m', rowFor(state.show).label); return; }
    R.set('m', r.label); R.set('src', r.key === 'live' && !r.same ? 'a fresh fit on this page' : 'the class run (scikit-learn)'); R.set('k', String(r.sc.k)); R.set('noise', CLU.pct(r.sc.noise, 1), r.sc.noise >= 0.5 ? 'bad' : r.sc.noise >= 0.2 ? 'warn' : 'good'); R.set('cov', CLU.pct(1 - r.sc.noise, 1) + ' (' + CLU.n(N - r.sc.nNoise) + ')');
    R.set('big', r.sc.sizes.length ? CLU.n(r.sc.sizes[0]) + ' (' + CLU.pct(r.sc.sizes[0] / N, 1) + ')' : '–'); R.set('small', r.sc.sizes.length ? CLU.n(r.sc.sizes[r.sc.sizes.length - 1]) + ' (' + CLU.pct(r.sc.sizes[r.sc.sizes.length - 1] / N, 1) + ')' : '–');
  }

  /* ---------- the recommendation ---------- */
  const rc = EVU.card(stage, 'Write the recommendation'); UI.note(rc, 'A scorecard is not a decision. In four or five sentences say which method you would use, what the clusters look like, and what worries you. The box starts with a draft for the selected method, made from its numbers: fill in the blanks and change anything.');
  const ta = h('textarea', { id: 'reco', 'aria-label': 'Your recommendation', spellcheck: 'true' }); rc.append(ta);
  const chk = h('div', { class: 'chk', role: 'status', 'aria-live': 'polite' }); rc.append(h('p', { class: 'note', html: '<b>Self-check</b> (the page only looks for words, it cannot judge your reasoning):' }), chk);
  const rbtn = UI.buttons(rc, [{ id: 'reset', label: 'Start from the draft for the selected method', onClick() { loadDraft(true); } }]);
  function loadDraft(force) { const r = current(); if (!r || !r.sc) return; if (force) text = null; if (text != null) return; const pf = profFor(r); ta.value = draft(r, pf.p, pf.names, state.mode); renderChecks(); }
  function renderChecks() { chk.textContent = ''; const t = ta.value; CHECKS.forEach((c) => { const ok = c.ok(t); chk.append(h('div', null, h('b', { class: ok ? 'ok' : 'no', text: ok ? 'Yes' : 'Not yet' }), h('span', { text: 'The paragraph ' + c.label }))); }); }
  ta.addEventListener('input', () => { text = ta.value; renderChecks(); });

  /* ---------- computing ---------- */
  function setLive() {
    const m = state.mcs, cls = rows.find((r) => r.mcs === m); if (liveJob) { liveJob.stop(); liveJob = null; } liveId++;
    if (cls || liveCache[m]) { pg.set(1); liveNote.textContent = cls ? 'Class setting: the labels of the class run (scikit-learn), instant.' : 'Fresh fit for min_cluster_size ' + m + ', kept from before.'; afterLive(); return; }
    const id = liveId; pg.set(0); liveNote.textContent = 'Fitting HDBSCAN on 5,852 customers (about 0.9 s)…'; afterLive();
    function* g() {
      const t0 = performance.now(), gen = ML.hdbscanGen(Z, { minClusterSize: m, maxN: 6000 }); let r; while (!(r = gen.next()).done) { if (id !== liveId) return; yield 0.8 * Math.min(1, r.value); }
      const lab = r.value.labels, sg = scoreGen(lab); let s; while (!(s = sg.next()).done) { if (id !== liveId) return; yield 0.8 + 0.2 * s.value; }
      liveCache[m] = { lab, sc: s.value, ms: performance.now() - t0 };
    }
    liveJob = EVU.job(g(), { progress: pg, done() { if (id !== liveId) return; liveJob = null; liveNote.textContent = 'Fresh fit for min_cluster_size ' + m + ' in ' + (liveCache[m].ms / 1000).toFixed(1) + ' s (it can differ from a scikit-learn run in a few customers, see the notes).'; afterLive(); } });
  }
  function afterLive() { renderTable(); renderNotes(); profCache = null; renderProfile(); }
  function startBase() {
    function* g() {
      for (let i = 0; i < rows.length; i++) { const sg = scoreGen(rows[i].lab); let s; while (!(s = sg.next()).done) yield (i + s.value) / rows.length; rows[i].sc = s.value; renderTable(); renderNotes(); }
    }
    baseJob = EVU.job(g(), { progress: progBase, done() { baseJob = null; progBox.style.display = 'none'; renderTable(); renderNotes(); renderProfile(); loadDraft(false); setLive(); } });
  }
  window.addEventListener('themechange', () => { renderProfile(); });
  renderTable(); renderNotes(); renderProfile(); renderChecks(); startBase();
})();
