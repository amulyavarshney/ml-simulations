/* DBSCAN step by step: core, border and noise points, eps and min_samples, a replayable log, and the per-point neighbour table. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const RUNS = ML.dbscanDemo().runs; // the six runs of the Session 9 spine, in order
  const SETS = {
    twelve: { label: '12 points A to L (by hand)', named: true, eps: 1.1, ms: 3, epsMin: 0.5, epsMax: 4, epsStep: 0.1, msMax: 6, make: () => { const d = ML.dbscanDemo(); return { X: d.X, names: d.names }; } },
    order: { label: '7 points: one border point between two clusters', named: true, eps: 1.0, ms: 4, epsMin: 0.5, epsMax: 4, epsStep: 0.1, msMax: 6, make: () => ({ X: [[0, 0], [1, 0], [0.5, 0.75], [2, 0], [3, 0], [3.5, 0.75], [4, 0]], names: 'ABCDEFG'.split('') }) },
    moons: { label: '300 toy points: two moons + 5% noise', named: false, eps: 0.3, ms: 5, epsMin: 0.1, epsMax: 1.2, epsStep: 0.05, msMax: 10, make: (seed) => ML.toyNoisyMoons(300, seed, { noiseShare: 0.05 }) },
    blobs: { label: '300 toy points: two blobs + 5% noise', named: false, eps: 0.5, ms: 5, epsMin: 0.1, epsMax: 1.2, epsStep: 0.05, msMax: 10, make: (seed) => ML.toyBlobsNoise(300, seed, { k: 2, noiseShare: 0.05 }) },
  };
  const cleanEps = (v) => Math.round(v * 1000) / 1000; // 2.3 * 10 / 10 noise from slider arithmetic must not change a distance test
  const fe = (v) => { const r = Math.round(v * 100) / 100; return Math.abs(r * 10 - Math.round(r * 10)) < 1e-9 ? r.toFixed(1) : r.toFixed(2); }; // 1 -> '1.0', 1.1 -> '1.1', 0.35 -> '0.35'

  /** the working data: rows in visiting order (reversed when asked); names follow the rows */
  function makeData(key, seed, reverse) {
    const S = SETS[key], d = S.make(seed), X = d.X.map((r) => r.slice()), names = S.named ? d.names.slice() : X.map((_, i) => '#' + (i + 1));
    if (reverse) { X.reverse(); names.reverse(); }
    return { X, names, named: S.named, key };
  }
  const nameList = (names, idx) => { const a = idx.map((i) => names[i]); return a.length <= 1 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]; };

  /** Group the events of ML.dbscanTrace into steps (a visit and the event it leads to are one step), write a true sentence for every step and keep a snapshot of the state after each step.
   *  snaps[k] = state after k steps: {label, visited, core, queue}. */
  function buildReplay(D, T, eps, ms) {
    const n = D.X.length, nbr = T.neighbours, ev = T.events, named = D.named, nm = (i) => D.names[i], E = fe(eps);
    const where = (i) => (named ? ' (' + nameList(D.names, nbr[i]) + ')' : '');
    const label = new Int16Array(n).fill(-1), visited = new Uint8Array(n), core = new Uint8Array(n), steps = [], snaps = [];
    let stamp = new Set(), queue = [];
    const snap = () => snaps.push({ label: label.slice(), visited: visited.slice(), core: core.slice(), queue: queue.slice() });
    snap();
    const enqueue = (p) => { const added = []; for (const q of nbr[p]) if (!stamp.has(q)) { stamp.add(q); queue.push(q); added.push(q); } return added; };
    const takeHead = (p) => { if (queue[0] !== p) throw new Error('replay: the queue head is ' + queue[0] + ', the event is about ' + p); queue.shift(); };
    const queueText = () => (queue.length ? ' Queue now: ' + (named || queue.length <= 6 ? nameList(D.names, queue) : queue.length + ' points') + '.' : ' The queue is empty.');
    const plural = (c) => (c === 1 ? '1 point' : c + ' points');
    let i = 0;
    while (i < ev.length) {
      const e = ev[i]; let text = '', kind = e.type, focus = e.point == null ? null : e.point, from = e.from == null ? null : e.from, cluster = e.cluster == null ? null : e.cluster, take = 1;
      if (e.type === 'visit') {
        const a = ev[i + 1], p = e.point, c = e.count; take = 2; visited[p] = 1; core[p] = e.core ? 1 : 0;
        if (a.type === 'noise') {
          kind = 'seedNoise'; label[p] = -1;
          text = 'Take <b>' + nm(p) + '</b>, the next point that has not been visited. Within ' + E + ' of it there ' + (c === 1 ? 'is 1 point (itself)' : 'are ' + c + ' points' + where(p)) + '. min_samples is ' + ms + ' (a point counts itself), so ' + nm(p) + ' is <b>not core</b>. ' + (c === 1 ? 'No other point is within ' + E + ', so no cluster can ever reach it: it is <b>noise</b>.' : 'It is marked <b>noise for now</b>: a cluster may still reach it later and make it a border point.');
        } else if (a.type === 'start') {
          kind = 'seedStart'; cluster = a.cluster; label[p] = a.cluster; stamp = new Set([p]); queue = []; const added = enqueue(p);
          text = 'Take <b>' + nm(p) + '</b>, the next point that has not been visited. Within ' + E + ' of it there are ' + c + ' points' + where(p) + ', and min_samples is ' + ms + ', so ' + nm(p) + ' is <b>core</b>. It starts <b>cluster ' + a.cluster + '</b>. The ' + (added.length === 1 ? 'other point' : added.length + ' other points') + ' within ' + E + ' go into the queue.';
        } else {
          kind = 'add'; cluster = a.cluster; from = a.from; takeHead(p); label[p] = a.cluster;
          if (a.role === 'core') {
            const added = enqueue(p);
            text = 'Take <b>' + nm(p) + '</b> from the queue (reached from core ' + nm(a.from) + '). Within ' + E + ' of it there are ' + c + ' points' + where(p) + ', at least min_samples ' + ms + ', so ' + nm(p) + ' is <b>core</b> and joins cluster ' + a.cluster + '. ' + (added.length ? 'Its neighbours that were not queued yet join the queue: ' + (named || added.length <= 6 ? nameList(D.names, added) : added.length + ' points') + '.' : 'All its neighbours are queued already.');
          } else {
            text = 'Take <b>' + nm(p) + '</b> from the queue (reached from core ' + nm(a.from) + '). Within ' + E + ' of it there ' + (c === 1 ? 'is 1 point' : 'are ' + c + ' points') + where(p) + ', fewer than min_samples ' + ms + ', so ' + nm(p) + ' is <b>border</b>: it joins cluster ' + a.cluster + ' because core ' + nm(a.from) + ' is within ' + E + ', but it is not core, so its neighbours are <b>not</b> added to the queue.';
          }
        }
      } else if (e.type === 'promote') {
        takeHead(e.point); label[e.point] = e.cluster;
        text = 'Take <b>' + nm(e.point) + '</b> from the queue (reached from core ' + nm(e.from) + '). It was marked noise earlier: it has only ' + plural(nbr[e.point].length) + ' within ' + E + ', fewer than min_samples ' + ms + '. But core ' + nm(e.from) + ' is within ' + E + ' of it, so ' + nm(e.point) + ' joins cluster ' + e.cluster + ' as a <b>border</b> point. Its own neighbours are not added to the queue.';
      } else if (e.type === 'skip') {
        takeHead(e.point);
        text = 'Take <b>' + nm(e.point) + '</b> from the queue (reached from core ' + nm(e.from) + '). It already belongs to cluster ' + e.cluster + ', which reached it first, so it stays there. A border point goes to the first cluster that reaches it, so the visiting order can decide which cluster it joins.';
      } else if (e.type === 'endCluster') {
        let nc = 0, nb = 0; for (let j = 0; j < n; j++) if (label[j] === e.cluster) { if (core[j]) nc++; else nb++; }
        stamp = new Set(); queue = []; focus = null;
        text = 'The queue is empty, so <b>cluster ' + e.cluster + ' is complete</b>: ' + plural(e.size) + ' (' + nc + ' core, ' + nb + ' border).';
      }
      i += take; steps.push({ kind, focus, from, cluster, text: text + (e.type === 'endCluster' ? '' : (kind === 'seedNoise' ? '' : queueText())), upto: i }); snap();
    }
    return { steps, snaps };
  }

  /** an honest sentence about one point of the final result */
  function explainPoint(D, T, i, eps, ms) {
    const E = fe(eps), c = T.neighbourCounts[i], nbs = T.neighbours[i].filter((j) => j !== i), cores = nbs.filter((j) => T.isCore[j]), nm = (j) => D.names[j];
    let t = '<b>' + nm(i) + '</b>' + (D.named ? ' (' + D.X[i].join(', ') + ')' : '') + ': <b>' + c + '</b> point' + (c === 1 ? '' : 's') + ' within ' + E + ' (itself included' + (D.named && c > 1 ? ': ' + nameList(D.names, T.neighbours[i]) : '') + '). ';
    if (T.isCore[i]) return t + c + ' is at least min_samples ' + ms + ', so ' + nm(i) + ' is <b>core</b>, and it is in cluster ' + T.labels[i] + '.';
    t += c + ' is fewer than min_samples ' + ms + ', so ' + nm(i) + ' is <b>not core</b>. ';
    if (cores.length) {
      const cls = Array.from(new Set(cores.map((j) => T.labels[j]))).sort((a, b) => a - b);
      return t + 'Core ' + nameList(D.names, cores) + (cores.length > 1 ? ' are' : ' is') + ' within ' + E + ', so ' + nm(i) + ' is a <b>border</b> point of cluster ' + T.labels[i] + (cls.length > 1 ? ' (it touches core points of clusters ' + cls.join(' and ') + ' and went to the cluster that reached it first)' : '') + '.';
    }
    if (nbs.length) { const one = nbs.length === 1; return t + (D.named ? nameList(D.names, nbs) : nbs.length + ' other point' + (one ? '' : 's')) + (one ? ' is' : ' are') + ' within ' + E + ', but ' + (one ? 'it is not core' : 'none of them is core') + ', so ' + (one ? 'it cannot' : 'none of them can') + ' pass a cluster on: ' + nm(i) + ' is <b>noise</b>.'; }
    return t + 'No other point is within ' + E + ': ' + nm(i) + ' is <b>noise</b>.';
  }

  /** what to look at in each of the six runs of the spine (only on the 12 points) */
  const RUN_NOTES = [
    'Two clusters. <b>E</b> has only 2 points within 1.1 (itself and D), so it is not core, but core D reaches it: E is a border point. F and H are border points of G. I, J, K and L have no neighbour: noise.',
    'Raising eps to 1.5 makes <b>E</b> core: the diagonal to B is √2 = 1.41, which is within 1.5, so E now has 3 points. F and H stay border points of G.',
    'At eps 2.0 every point from A to H is core and nothing is a border point. I, J, K and L are still noise, and the two groups are still apart.',
    'At eps 2.3 <b>K</b> (5, 3) becomes core: E, F and I are each 2.236 away from it. K links the two groups, so there is ONE cluster: this is <b>chaining</b>. I joins as a border point. J and L stay noise.',
    'With min_samples 4 only <b>D</b> is core. B, C and E are border points of D. <b>A is noise</b> although B and C are within 1.1 of it: B and C are not core, and a border point cannot pass the cluster on. F, G and H are noise too.',
    'With min_samples 2 a point is core as soon as it has one neighbour. No border points exist, and there are two clusters. Only I, J, K and L, with no neighbour, are noise.',
  ];
  const API = { RUNS, SETS, RUN_NOTES, makeData, buildReplay, explainPoint, cleanEps, fe, nameList };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('clustering-density/dbscan-steps');
  const h = UI.h;
  let key = 'twelve', seed = 1, eps = 1.1, ms = 3, reverse = false, sel = 4, pos = null, playTimer = 0;
  let D = null, T = null, R = null, lims = null;

  /* ----- scoped style ----- */
  document.head.append(h('style', { text: '.ds-log{max-height:300px;overflow:auto;margin:8px 0 0;padding:0 0 0 22px;font-size:14px;color:var(--ink2)}.ds-log li{margin:0 0 7px}.ds-log li.cur{color:var(--ink);font-weight:500}.ds-log li b{color:var(--ink)}.ds-scroll{max-height:340px;overflow:auto;border:1px solid var(--line);border-radius:8px}.ds-table tr.sel td{background:var(--surface);font-weight:700}.ds-table td.nb{text-align:left;color:var(--ink2);max-width:14rem}.ds-table button.pt{all:unset;cursor:pointer;color:var(--ink);font-weight:700;padding:1px 4px;border-radius:4px}.ds-table button.pt:focus-visible{outline:3px solid var(--focus)}.ds-sw{display:inline-flex;align-items:center;gap:6px}.ds-hint{margin:6px 6px 0}.ds-story{margin:8px 6px 0;min-height:5.4em}' }));

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'The page shows twelve points (A to L). With <b>eps = 1.1</b> and <b>min_samples = 3</b>, is the point <b>E</b> at (3, 2) core, border or noise?',
    options: ['Core', 'Border', 'Noise'], answer: 1, reveal: '',
    onReveal() {
      key = 'twelve'; reverse = false; eps = 1.1; ms = 3; dsSel.set(key); revCk.set(false); build(); sel = D.names.indexOf('E'); pos = null; syncControls(); render();
      box.querySelector('.reveal').innerHTML = '<b>Border.</b> Within 1.1 of E are only E itself and D, so E has 2 points, fewer than min_samples 3: E is not core. But D is core (it has 4 points within 1.1) and E is within 1.1 of D, so E joins D\'s cluster as a border point. Noise would need <i>no</i> core point within 1.1. The page now shows this run with E selected: read the line under <i>Selected point</i>.';
    },
  });

  /* ----- controls ----- */
  const c1 = UI.panel(side, 'Data and the two settings');
  const dsSel = UI.select(c1, { label: 'Data', value: key, options: Object.keys(SETS).map((k) => ({ value: k, label: SETS[k].label })), onChange(v) { key = v; eps = SETS[v].eps; ms = SETS[v].ms; sel = 0; build(); syncControls(); render(); } });
  const mkEps = (cfg) => UI.slider(c1, { label: 'eps (radius of the circle)', min: cfg.epsMin, max: cfg.epsMax, step: cfg.epsStep, value: cfg.eps, fmt: (v) => fe(v), onInput(v) { eps = cleanEps(v); changed(); } });
  const mkMs = (hi) => UI.slider(c1, { label: 'min_samples (the point counts itself)', min: 2, max: hi, step: 1, value: 3, fmt: (v) => String(Math.round(v)), onInput(v) { ms = Math.round(v); changed(); } });
  const epsA = mkEps(SETS.twelve), epsB = mkEps(SETS.moons), msA = mkMs(6), msB = mkMs(10);
  const runSel = UI.select(c1, { label: 'The six runs from the notes (12 points only)', value: 'custom', options: [{ value: 'custom', label: 'your own values' }].concat(RUNS.map((r, i) => ({ value: String(i), label: 'Run ' + (i + 1) + ': eps ' + fe(r.eps) + ', min_samples ' + r.minSamples }))), onChange(v) { if (v === 'custom') return; const r = RUNS[+v]; eps = r.eps; ms = r.minSamples; changed(); } });
  const revCk = UI.check(c1, { label: 'Visit the points in reverse order', value: false, onChange(v) { reverse = v; build(); syncControls(); render(); }, help: 'DBSCAN takes the points in the order of the data. Reverse the order to see which results depend on it.' });
  const newBtn = UI.buttons(c1, [{ id: 'new', label: 'New toy points', title: 'Same kind of data, new random points', onClick() { seed++; build(); render(); } }]).new;
  UI.note(c1, 'Move eps and min_samples and watch every point change role. Then press <b>Step</b> to replay what DBSCAN does, one point at a time.');

  const c2 = UI.panel(side, 'Result for these settings');
  const RD = UI.read(c2, [{ id: 'n', label: 'Points' }, { id: 'core', label: 'Core points' }, { id: 'border', label: 'Border points' }, { id: 'noise', label: 'Noise points' }, { id: 'clusters', label: 'Clusters' }, { id: 'steps', label: 'Steps in the replay' }]);
  const c3 = UI.panel(side, 'Selected point');
  const selS = UI.slider(c3, { label: 'Point (or click one on the plot)', min: 0, max: 11, step: 1, value: sel, fmt: (v) => (D ? D.names[Math.round(v)] || '' : ''), onInput(v) { selectPoint(Math.round(v)); } });
  const selNote = UI.note(c3, '', 'callout'); selNote.setAttribute('aria-live', 'polite');

  /* ----- stage: the plot ----- */
  const plot = UI.plotCard(stage, 'The points, the circle and the replay', { equal: true, hover: true, aspectFn: (w) => (w < 520 ? 1.05 : 1.9), margin: { l: 40, r: 12, t: 12, b: 38 }, label: 'Scatter plot of the points with the eps circle' },
    'Filled marker = core, ring = border, grey cross = noise. Colour and shape give the cluster. The dashed circle has radius eps around the point in focus, and thin lines join it to every point inside. Click a point, or focus the plot and press the arrow keys, to select one.');
  const legendBox = h('div'), story = h('p', { class: 'note callout ds-story', 'aria-live': 'polite' }); plot.cap.before(story, legendBox);
  const runNote = UI.note(plot.card, '', 'callout'); runNote.classList.add('ds-hint');

  /* ----- stage: the replay (the buttons sit above the plot, so you see the plot while you press them) ----- */
  const B = UI.buttons(plot.card, [{ id: 'back', label: '◀ Back', onClick() { stopPlay(); go(pos - 1); } }, { id: 'step', label: 'Step ▶', primary: true, onClick() { stopPlay(); go(pos == null ? 1 : pos + 1); } }, { id: 'play', label: '▶ Play', onClick() { playing() ? stopPlay() : play(); } }, { id: 'end', label: 'Show final result', onClick() { stopPlay(); pos = null; render(); } }, { id: 'start', label: 'Start over', onClick() { stopPlay(); go(0); } }]);
  const bar = B.step.parentNode; bar.style.margin = '4px 6px 8px'; plot.host.before(bar);
  const rep = UI.panel(stage, 'Replay the algorithm');
  UI.note(rep, 'DBSCAN takes the first point it has not visited and counts the points within eps. A core point starts a cluster and puts its neighbours in a <b>queue</b>. Each queued point joins the cluster. Only <b>core</b> points add their own neighbours to the queue, so a cluster grows through core points and stops at border points. The steps so far are listed here, newest last.');
  const posS = UI.slider(rep, { label: 'Steps replayed', min: 0, max: 15, step: 1, value: 0, fmt: (v) => String(Math.round(v)) + (R && Math.round(v) >= R.steps.length ? ' (finished)' : ''), onInput(v) { stopPlay(); go(Math.round(v)); } });
  const log = h('ol', { class: 'ds-log', 'aria-label': 'Log of the steps so far' }); rep.append(log);

  /* ----- stage: the table ----- */
  const tcard = h('section', { class: 'card panel' }, h('h3', { text: 'Every point: neighbours within eps and its role' })); stage.append(tcard);
  const tnote = UI.note(tcard, 'The count includes the point itself. A point is core when its count is at least min_samples. The table is in visiting order. Click a point name to select it.');
  const thead = h('thead'), tbody = h('tbody'), table = h('table', { class: 't compact ds-table' }, h('caption', { class: 'sr-only', text: 'For every point: number of points within eps, role and cluster' }), thead, tbody);
  tcard.append(h('div', { class: 'ds-scroll' }, table));

  /* ----- state changes ----- */
  function activeSliders() { const toy = !SETS[key].named; return { eps: toy ? epsB : epsA, ms: toy ? msB : msA }; }
  function syncControls() {
    const S = SETS[key], toy = !S.named; epsA.el.style.display = toy ? 'none' : ''; msA.el.style.display = toy ? 'none' : ''; epsB.el.style.display = toy ? '' : 'none'; msB.el.style.display = toy ? '' : 'none';
    const a = activeSliders(); a.eps.set(eps); a.ms.set(ms); runSel.el.style.display = key === 'twelve' ? '' : 'none'; newBtn.style.display = toy ? '' : 'none';
    const m = key === 'twelve' ? RUNS.findIndex((r) => r.eps === eps && r.minSamples === ms) : -1; runSel.set(m >= 0 ? String(m) : 'custom');
    selS.setRange(0, D.X.length - 1); selS.set(sel); dsSel.set(key); revCk.set(reverse);
  }
  function build() {
    stopPlay(); D = makeData(key, seed, reverse); lims = CLU.limits(D.X, D.named ? 0.14 : 0.06); plot.plot.xlim = lims.xlim.slice(); plot.plot.ylim = lims.ylim.slice(); sel = Math.min(sel, D.X.length - 1); pos = null; compute();
  }
  function compute() {
    T = ML.dbscanTrace(D.X, { eps, minSamples: ms }); R = buildReplay(D, T, eps, ms); posS.setRange(0, R.steps.length); if (pos != null) pos = Math.min(pos, R.steps.length);
  }
  function changed() { pos = null; stopPlay(); compute(); syncControls(); render(); }
  function selectPoint(i) { if (i < 0 || i >= D.X.length) return; sel = i; pos = null; stopPlay(); selS.set(i); render(); }
  function go(k) { pos = Math.max(0, Math.min(R.steps.length, k)); render(); }
  const playing = () => playTimer !== 0;
  function stopPlay() { if (playTimer) { clearTimeout(playTimer); playTimer = 0; } B.play.textContent = '▶ Play'; }
  function play() {
    if (pos == null || pos >= R.steps.length) pos = 0; B.play.textContent = '❚❚ Pause'; const delay = D.X.length <= 20 ? 900 : Math.max(25, Math.min(120, 9000 / R.steps.length));
    const tick = () => { if (pos >= R.steps.length) { stopPlay(); render(); return; } pos++; render(); playTimer = setTimeout(tick, UI.reduced ? Math.max(delay, 250) : delay); };
    playTimer = setTimeout(tick, 0);
  }

  /* ----- what is on screen now ----- */
  function view() {
    if (pos == null) return { label: T.labels, core: T.isCore, visited: null, queue: [], focus: sel, replay: false };
    const s = R.snaps[pos], st = pos > 0 ? R.steps[pos - 1] : null;
    return { label: Array.from(s.label), core: Array.from(s.core), visited: s.visited, queue: s.queue, focus: st ? st.focus : null, replay: true, step: st };
  }
  function render() {
    const v = view(), S = SETS[key], n = D.X.length; let nCore = 0, nBorder = 0, nNoise = 0;
    for (let i = 0; i < n; i++) { if (T.labels[i] < 0) nNoise++; else if (T.isCore[i]) nCore++; else nBorder++; }
    const hide = pos === 0; RD.set('n', String(n)); RD.set('core', hide ? '–' : String(nCore)); RD.set('border', hide ? '–' : String(nBorder)); RD.set('noise', hide ? '–' : nNoise + ' (' + CLU.pct(nNoise / n, 1) + ')'); RD.set('clusters', hide ? '–' : String(T.nClusters)); RD.set('steps', String(R.steps.length));
    selNote.innerHTML = pos == null ? explainPoint(D, T, sel, eps, ms) + '<br><i>(This is the final result, not the replay.)</i>' : pos === 0 ? 'Nothing has been decided yet. Press <b>Step</b> to start the replay, or <b>Show final result</b>. You can also move eps or min_samples.' : 'The replay is running: the log and the table show what has happened so far. Press <b>Show final result</b> to read the role of the selected point.';
    // replay controls
    const N = R.steps.length; B.back.disabled = pos == null || pos <= 0; B.step.disabled = pos != null && pos >= N; B.start.disabled = pos === 0; B.end.disabled = pos == null; posS.set(pos == null ? N : pos);
    // story and log
    log.textContent = '';
    if (pos == null) { story.innerHTML = '<b>Final result.</b> ' + T.nClusters + ' cluster' + (T.nClusters === 1 ? '' : 's') + ', ' + nCore + ' core, ' + nBorder + ' border and ' + nNoise + ' noise point' + (nNoise === 1 ? '' : 's') + '. Press <b>Step</b> to watch how DBSCAN gets there.'; }
    else if (pos === 0) story.innerHTML = '<b>Start.</b> No point has been visited (small grey rings). Press <b>Step</b>: DBSCAN takes the first point in the list.';
    else {
      const st = R.steps[pos - 1]; story.innerHTML = '<b>Step ' + pos + ' of ' + N + '.</b> ' + st.text + (pos === N ? ' <b>Every point has been visited.</b> ' + T.nClusters + ' cluster' + (T.nClusters === 1 ? '' : 's') + ', ' + nNoise + ' noise point' + (nNoise === 1 ? '' : 's') + '.' : '');
      for (let k = 0; k < pos; k++) log.append(h('li', { class: k === pos - 1 ? 'cur' : '', html: R.steps[k].text }));
      log.scrollTop = log.scrollHeight;
    }
    runNote.innerHTML = '<b>' + (key === 'twelve' && runIdx() >= 0 ? 'What to see in this run:</b> ' + RUN_NOTES[runIdx()] : '') + noteFor();
    renderTable(v); renderLegend(T.nClusters);
    plot.plot.setLabel('Scatter of ' + n + ' points, eps ' + fe(eps) + ', min_samples ' + ms + ': ' + nCore + ' core, ' + nBorder + ' border, ' + nNoise + ' noise, ' + T.nClusters + ' clusters' + (pos == null ? '' : '. Replay at step ' + pos + ' of ' + N));
    plot.plot.redraw();
  }
  const runIdx = () => (key === 'twelve' ? RUNS.findIndex((r) => r.eps === eps && r.minSamples === ms) : -1);
  function noteFor() {
    if (key === 'twelve') return runIdx() >= 0 ? '' : 'What to see:</b> your own settings. Compare with the six runs in the list under <i>Data</i>: for example eps 1.1 with min_samples 3, eps 2.3 with min_samples 3 (chaining) and eps 1.1 with min_samples 4 (A becomes noise).';
    if (key === 'order') return eps === 1 && ms === 4 ? 'What to see:</b> two groups, A B C on the left and E F G on the right, with <b>D</b> between them. Only <b>B</b> and <b>E</b> are core. D is within 1.0 of both, but it has only 3 points within eps, so it is a border point. It goes to the cluster that reaches it first. Press <b>Step</b> to watch that, then tick <i>Visit the points in reverse order</i> and compare.' : 'What to see:</b> this data set is built for eps 1.0 and min_samples 4. Set them to see D, a border point that touches the cores of two clusters.';
    if (key === 'moons') return 'What to see:</b> two moons plus 5% uniform noise (15 points). With min_samples 5, eps 0.3 typically finds the two moons (2 or 3 clusters, 1% to 4% noise over 20 seeds), eps 0.15 breaks them into 16 to 26 small clusters, and eps 0.5 often merges the two moons (1 cluster for 7 of the first 20 seeds).';
    return 'What to see:</b> two round blobs plus 5% uniform noise (15 points). With min_samples 5, eps 0.5 finds exactly 2 clusters (3% to 7% noise over 20 seeds), eps 0.2 splits the blobs into 3 to 9 pieces with 23% to 38% noise, and eps 0.1 leaves 79% to 100% of the points as noise.';
  }
  function roleOf(v, i) {
    if (v.visited && !v.visited[i]) return 'not visited yet';
    const l = v.label[i]; if (l < 0) return v.replay ? 'noise (for now)' : 'noise'; return v.core[i] ? 'core' : 'border';
  }
  function renderTable(v) {
    const named = D.named, n = D.X.length, focus = v.focus, tab = n <= 20 ? '0' : '-1';
    thead.textContent = ''; thead.append(h('tr', null, ['Point', 'Within eps (count)'].concat(named ? ['Which points'] : []).concat(['Role', 'Cluster']).map((t) => h('th', { scope: 'col', text: t }))));
    tbody.textContent = '';
    for (let i = 0; i < n; i++) {
      const role = roleOf(v, i), l = v.label[i], cells = [h('td', null, h('button', { class: 'pt', type: 'button', tabindex: tab, text: D.names[i], 'aria-label': 'Select point ' + D.names[i], onclick: () => selectPoint(i) })), h('td', { text: String(T.neighbourCounts[i]) })];
      if (named) cells.push(h('td', { class: 'nb', text: nameList(D.names, T.neighbours[i]) }));
      cells.push(h('td', { text: role }));
      if (l < 0 || (v.visited && !v.visited[i])) cells.push(h('td', { text: '–' })); else { const st = UI.cls(l), sw = UI.legendSwatch(st.shape, st.color); sw.style.width = '14px'; sw.style.height = '14px'; cells.push(h('td', null, h('span', { class: 'ds-sw' }, sw, String(l)))); }
      const tr = h('tr', { class: i === focus ? 'sel' : '' }, cells); tr.dataset.i = i; tbody.append(tr);
    }
    const row = tbody.querySelector('tr.sel'); if (row) { const box = row.closest('.ds-scroll'), rb = row.getBoundingClientRect(), bb = box.getBoundingClientRect(); if (rb.top < bb.top + 34) box.scrollTop -= bb.top + 34 - rb.top; else if (rb.bottom > bb.bottom) box.scrollTop += rb.bottom - bb.bottom + 4; }
  }
  let legendSig = '';
  function renderLegend(K) {
    const sig = K + UI.themeMode() + (pos == null ? 'r' : 'p'); if (sig === legendSig) return; legendSig = sig; legendBox.textContent = '';
    DEN.rolesLegend(legendBox); const extra = h('div', { class: 'legend' }); legendBox.append(extra);
    if (K) CLU.legend(legendBox, K, Array.from({ length: K }, (_, k) => 'Cluster ' + k));
    if (pos != null) { const sv = (inner) => { const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); s.setAttribute('viewBox', '0 0 14 14'); s.setAttribute('aria-hidden', 'true'); s.innerHTML = inner; return s; };
      extra.append(h('span', null, sv('<circle cx="7" cy="7" r="3.4" fill="var(--surface)" stroke="var(--muted)" stroke-width="1.5"/>'), 'not visited yet'), h('span', null, sv('<circle cx="7" cy="7" r="5" fill="none" stroke="var(--ink)" stroke-width="1.6" stroke-dasharray="2 2"/>'), 'waiting in the queue')); }
  }
  window.addEventListener('themechange', () => { legendSig = ''; render(); });

  /* ----- drawing ----- */
  plot.plot.draw = (p) => {
    if (!D) return; const v = view(), col = p.col, X = D.X, named = D.named, r = named ? 6.5 : 3.6, f = v.focus;
    p.axes({ xlabel: named ? 'x' : 'feature 1', ylabel: named ? 'y' : 'feature 2', grid: true });
    if (f != null && X[f]) { DEN.epsCircle(p, X[f], eps, { color: col.ink, fill: 0.07, w: 2 }); DEN.links(p, X, f, T.neighbours[f], { color: col.ink2, w: 1.4, alpha: 0.75 }); }
    const vis = []; for (let i = 0; i < X.length; i++) { if (v.visited && !v.visited[i]) p.dot(X[i][0], X[i][1], { r: named ? 4.2 : 2.6, fill: col.surface, stroke: col.muted, lw: 1.6 }); else vis.push(i); }
    DEN.roles(p, vis.map((i) => X[i]), vis.map((i) => v.label[i]), vis.map((i) => v.core[i]), { r, crossR: r * 0.8 });
    if (v.queue.length) p.clip(() => { for (const q of v.queue) p.ring(X[q][0], X[q][1], r + 4.5, { color: col.ink, w: 1.8, dash: [3, 3] }); });
    if (f != null && X[f]) p.ring(X[f][0], X[f][1], r + 7.5, { color: col.ink, w: 2.6 });
    if (named) X.forEach((q, i) => p.text(q[0], q[1], D.names[i], { dx: r + 4, dy: -r - 3, size: 13, weight: 700, halo: true, color: col.ink }));
  };
  plot.plot.canvas.tabIndex = 0; // keyboard: arrow keys select the previous or next point (hover: true keeps touch scrolling alive on the plot)
  plot.plot.on('down', (e) => { const i = DEN.nearest(plot.plot, D.X, e.px, e.py, 18); if (i >= 0) selectPoint(i); return false; });
  plot.plot.canvas.addEventListener('keydown', (ev) => {
    const d = ev.key === 'ArrowRight' || ev.key === 'ArrowDown' ? 1 : ev.key === 'ArrowLeft' || ev.key === 'ArrowUp' ? -1 : 0; if (!d) return;
    selectPoint((sel + d + D.X.length) % D.X.length); ev.preventDefault();
  });

  build(); pos = 0; syncControls(); render();
})();
