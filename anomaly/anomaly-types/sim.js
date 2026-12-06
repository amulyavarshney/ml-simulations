/* Point, contextual and collective anomalies on the SYNTHETIC used-car listings (Session 10). Three tabs.
 * Point: the price of a listing against all prices, with the z-score rule. Contextual: age against km, a test listing, the z-score of its km next to the share of same-age listings
 * that are this extreme. Collective: a made-up daily count of look-alike ads with one burst; every ad is ordinary, the group is not. */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const RARE = 0.01;                               // a value is called rare for its age when under 1% of the same-age listings are at least as extreme
  const DAYS = 60, BURST_DAY = 40;
  /* made-up daily counts of look-alike ads (illustration only: the 10,000 listings carry no dates); day 40 is replaced by the burst */
  const DAILY = [2, 0, 1, 0, 2, 1, 1, 0, 1, 2, 0, 0, 2, 1, 3, 3, 1, 2, 1, 2, 2, 3, 2, 0, 3, 1, 4, 2, 1, 2, 0, 1, 2, 0, 0, 1, 3, 2, 2, 3, 2, 2, 0, 1, 2, 3, 1, 1, 1, 2, 2, 3, 2, 1, 2, 2, 1, 4, 3, 2];
  const AD = { age: 5, km: 50, price: 4.2 };       // the made-up look-alike ad: an ordinary car in every column
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const sdPop = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) * (v - m), 0) / a.length); };
  const ub = (a, v) => { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] <= v) lo = m + 1; else hi = m; } return lo; };   // how many entries are <= v
  const lb = (a, v) => { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < v) lo = m + 1; else hi = m; } return lo; };    // how many entries are < v
  const EPS = 1e-9;
  let cache = null;
  function base() {
    if (cache) return cache;
    const L = ML.listings(), ctx = ML.listingContext(), byAge = Array.from({ length: 13 }, () => []);
    for (let i = 0; i < L.n; i++) byAge[L.age[i]].push(L.km_k[i]);
    byAge.forEach((a) => a.sort((p, q) => p - q));
    const kmAll = L.km_k.slice().sort((p, q) => p - q);
    const luxury = L.segment.map((s) => s === 4), kmpy = L.km_k.map((v, i) => v / L.age[i]).sort((p, q) => p - q);
    return (cache = { L, n: L.n, kmMean: mean(L.km_k), kmSd: sdPop(L.km_k), priceMean: mean(L.price), priceSd: sdPop(L.price), ageMean: mean(L.age), ageSd: sdPop(L.age), ctxMean: ctx.mean[1], ctxSd: ctx.sd[1], byAge, kmAll, luxury, medianKmPerYear: (kmpy[L.n / 2 - 1] + kmpy[L.n / 2]) / 2 });
  }
  /** the contextual picture of a test listing: z-score of km among all listings next to the share of the same-age listings that are this extreme */
  function ctxAnalyse(age, km) {
    const B = base(), arr = B.byAge[age], N = arr.length, le = ub(arr, km + EPS), ge = N - lb(arr, km - EPS), tail = Math.min(le, ge) / N;
    const side = le <= ge ? 'low' : 'high', zKm = (km - B.kmMean) / B.kmSd, zCtx = (Math.log(km * 1000 / age) - B.ctxMean) / B.ctxSd;
    const allLe = ub(B.kmAll, km + EPS), allGe = B.n - lb(B.kmAll, km - EPS);
    const med = N % 2 ? arr[(N - 1) / 2] : (arr[N / 2 - 1] + arr[N / 2]) / 2;
    const tailByAge = []; for (let a = 1; a <= 12; a++) { const r = B.byAge[a], l = ub(r, km + EPS), g = r.length - lb(r, km - EPS); tailByAge.push({ age: a, n: r.length, le: l, ge: g, tail: Math.min(l, g) / r.length }); }
    const kind = Math.abs(zKm) > 3 ? 'point' : tail < RARE ? 'contextual' : 'ordinary';
    return { age, km, N, le, ge, tail, side, count: side === 'low' ? le : ge, zKm, zCtx, kmPerYear: km / age, medianKmPerYear: B.medianKmPerYear, allLe, allGe, allCount: side === 'low' ? allLe : allGe, median: med, tailByAge, kind, minZ: (0 - B.kmMean) / B.kmSd };
  }
  /** the point picture of a test price: z-score of price among all listings and who sits beyond the z = 3 line */
  function pointAnalyse(price) {
    const B = base(), L = B.L, z = (price - B.priceMean) / B.priceSd, line = B.priceMean + 3 * B.priceSd;
    let atLeast = 0, beyond = 0, lux = 0; const kindsBeyond = [0, 0, 0, 0, 0], kindsAtLeast = [0, 0, 0, 0, 0];
    for (let i = 0; i < L.n; i++) { if (L.price[i] >= price - EPS) { atLeast++; kindsAtLeast[L.kind[i]]++; } if ((L.price[i] - B.priceMean) / B.priceSd > 3) { beyond++; kindsBeyond[L.kind[i]]++; if (B.luxury[i]) lux++; } }
    return { price, z, line, atLeast, beyond, lux, kindsBeyond, kindsAtLeast, flagged: z > 3 };
  }
  /** the made-up daily series with `burst` look-alike ads on the burst day, and the z-score of every day (population sd, as in the class) */
  function collective(burst) {
    const counts = DAILY.slice(); counts[BURST_DAY - 1] = burst; const m = mean(counts), sd = sdPop(counts), z = counts.map((v) => (sd > 0 ? (v - m) / sd : 0));
    const others = counts.filter((_, i) => i !== BURST_DAY - 1), flagged = z.map((v, i) => (v > 3 ? i + 1 : 0)).filter((d) => d);
    return { counts, mean: m, sd, z, zBurst: z[BURST_DAY - 1], othersMean: mean(others), flagged, bound: Math.sqrt(counts.length - 1), line: m + 3 * sd };
  }
  /** the three made-up look-alike ads: the same car, the km 100 apart and the price within 1%, with z-scores of age, km and price against all 10,000 listings */
  function ads() {
    const B = base(), rows = [[AD.age, AD.km, AD.price], [AD.age, AD.km + 0.1, +(AD.price * 1.005).toFixed(2)], [AD.age, AD.km - 0.1, +(AD.price * 0.995).toFixed(2)]];
    return rows.map(([age, km, price]) => ({ age, km, price, zAge: (age - B.ageMean) / B.ageSd, zKm: (km - B.kmMean) / B.kmSd, zPrice: (price - B.priceMean) / B.priceSd }));
  }
  const API = { RARE, DAYS, BURST_DAY, DAILY, AD, base, ctxAnalyse, pointAnalyse, collective, ads };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const { stage, side } = UI.shell('anomaly/anomaly-types'), h = UI.h; side.classList.add('at-side');
  const fz = (v, d) => ANO.f(v, d == null ? 2 : d), hv = (c) => (c === 1 ? 'has' : 'have');
  const pc = (x) => (x === 0 ? '0%' : x < 0.01 ? ANO.pct(x, 2) : ANO.pct(x, 1));
  const n0 = ANO.n, kmT = (v) => ANO.f(v, 1) + 'k km';
  let tab = 'ctx', age = 8, km = 6, price = 60, burst = 30, truth = false, revealed = false;
  const L = ML.listings(), SMP = ANO.sample(), B = base();

  document.head.append(h('style', { text: '.at-tabs{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 2px}.at-tab{border:1px solid var(--line);background:var(--card);color:var(--ink2);border-radius:999px;padding:7px 16px;font:inherit;font-size:14.5px;font-weight:700;cursor:pointer}.at-tab:hover{border-color:var(--axis)}.at-tab[aria-selected=true]{background:var(--accent);color:var(--accent-ink);border-color:transparent}.at-tab:focus-visible{outline:3px solid var(--focus);outline-offset:2px}.at-def{margin:0}.at-pane[hidden]{display:none}.at-pane{display:flex;flex-direction:column;gap:14px;min-width:0}.at-verdict{margin:0}.at-verdict b{color:var(--ink)}.at-side .ctl label.check{justify-content:flex-start}.at-side dl.read{grid-template-columns:minmax(0,1fr);gap:0}.at-side dl.read dt{margin-top:9px;font-size:13px;color:var(--muted)}.at-side dl.read dt:first-child{margin-top:0}.at-side dl.read dd{text-align:left}' }));

  /* ----- predict ----- */
  const box = UI.predict(side, {
    title: 'Predict first',
    q: 'A listing is <b>8 years old</b> and has driven <b>6 thousand km</b>. Its z-score for km, among all 10,000 listings, is <b>−1.19</b>: inside the usual limits of ±3. Is it an anomaly?',
    options: ['No: |z| is below 3, so it is ordinary', 'Yes, for its age: very few 8-year-old cars have so few km', 'Cannot say without its price'], answer: 1, reveal: '',
    onReveal() { revealed = true; tab = 'ctx'; age = 8; km = 6; truth = true; truthCk.set(true); syncAll(); box.querySelector('.reveal').innerHTML = revealText(); },
  });
  function revealText() {
    const a = ctxAnalyse(8, 6);
    return '<b>Yes, for its age.</b> By the z-score it is ordinary (z = ' + fz(a.zKm) + '). But only <b>' + a.count + ' of the ' + n0(a.N) + '</b> listings aged 8 ' + hv(a.count) + ' 6.0k km or fewer (' + pc(a.tail) + '). The z-score cannot even see low km: a listing with 0 km would still have z = ' + fz(a.minZ) + '. The page turned on <i>Show the planted listings</i>: the orange triangles are odometer rollbacks, cars whose km we wound back when we made the data.';
  }

  /* ----- controls ----- */
  const c0 = UI.panel(side, 'Look at');
  const truthCk = UI.check(c0, { label: 'Show the planted listings', value: truth, help: 'We planted 150 suspicious listings, so we know the truth. A detector never sees it. Colour and shape show the kind.', onChange(v) { truth = v; refresh(); } });
  const cC = UI.panel(side, 'The test listing');
  const ageS = UI.slider(cC, { label: 'Age of the test listing (years)', min: 1, max: 12, step: 1, value: age, fmt: (v) => String(Math.round(v)), onInput(v) { age = Math.round(v); refresh(); } });
  const kmS = UI.slider(cC, { label: 'Km driven (thousand)', min: 1, max: 250, step: 1, value: km, fmt: (v) => String(Math.round(v)), onInput(v) { km = Math.round(v); refresh(); } });
  UI.buttons(cC, [{ id: 'd', label: 'Age 8, 6 thousand km', title: 'The default listing', onClick() { age = 8; km = 6; syncSliders(); refresh(); } }, { id: 'y', label: 'Same km at age 1', onClick() { age = 1; syncSliders(); refresh(); } }]);
  const cCR = UI.panel(side, 'At this test listing');
  const RC = UI.read(cCR, [{ id: 'test', label: 'Test listing' }, { id: 'z', label: 'z-score of km (all listings)', title: 'Population mean and standard deviation of the km of all 10,000 listings' }, { id: 'same', label: 'Listings of the same age' },
    { id: 'few', label: 'Same age and this extreme', title: 'Listings of the same age with at most (or at least) this many km, whichever side is smaller' }, { id: 'med', label: 'Median km at this age' }, { id: 'all', label: 'Same km at any age' },
    { id: 'zctx', label: 'z-score of km per year', title: 'The context feature of Session 10: ln(km per year), standardised with the mean 9.3257 and sd 0.4233 of all listings' }]);
  const cP = UI.panel(side, 'The test price');
  const priceS = UI.slider(cP, { label: 'Asking price of the test listing (lakh)', min: 1, max: 120, step: 1, value: price, fmt: (v) => String(Math.round(v)), onInput(v) { price = Math.round(v); refresh(); } });
  UI.buttons(cP, [{ id: 'p', label: 'Price 60', onClick() { price = 60; syncSliders(); refresh(); } }, { id: 'q', label: 'Price 20', onClick() { price = 20; syncSliders(); refresh(); } }]);
  const cPR = UI.panel(side, 'At this test price');
  const RP = UI.read(cPR, [{ id: 'z', label: 'z-score of the price' }, { id: 'line', label: 'The z = 3 line' }, { id: 'atleast', label: 'Listings at least this expensive' }, { id: 'beyond', label: 'Listings beyond the z = 3 line' }, { id: 'lux', label: 'of those, Luxury cars', title: 'Luxury is the segment with a list price of 38 lakh' }, { id: 'truth', label: 'of those, planted' }]);
  const cK = UI.panel(side, 'The burst');
  const burstS = UI.slider(cK, { label: 'Look-alike ads on day 40', min: 0, max: 60, step: 1, value: burst, fmt: (v) => String(Math.round(v)), help: 'The other 59 days stay as they are.', onInput(v) { burst = Math.round(v); refresh(); } });
  UI.buttons(cK, [{ id: 'b', label: 'Burst of 30', onClick() { burst = 30; syncSliders(); refresh(); } }, { id: 'e', label: 'Burst of 4', onClick() { burst = 4; syncSliders(); refresh(); } }]);
  const cKR = UI.panel(side, 'At this burst');
  const RK = UI.read(cKR, [{ id: 'day', label: 'Ads on day 40' }, { id: 'mean', label: 'Other 59 days: mean per day' }, { id: 'z', label: 'z-score of day 40 (all 60 days)' }, { id: 'flag', label: 'Days with z above 3' }, { id: 'ad', label: 'Largest |z| of one ad' }, { id: 'bound', label: 'Largest z any day could reach', title: 'sqrt(n - 1) for n = 60 days (population sd)' }]);
  function syncSliders() { ageS.set(age); kmS.set(km); priceS.set(price); burstS.set(burst); }

  /* ----- tabs and panes ----- */
  const TABS = [{ key: 'point', label: 'Point', groups: [cP, cPR] }, { key: 'ctx', label: 'Contextual', groups: [cC, cCR] }, { key: 'coll', label: 'Collective', groups: [cK, cKR] }];
  const tabBar = h('div', { class: 'at-tabs', role: 'tablist', 'aria-label': 'Kind of anomaly' }); stage.append(tabBar);
  const panes = {}; TABS.forEach((t) => { panes[t.key] = h('div', { class: 'at-pane', role: 'tabpanel', id: 'at-pane-' + t.key, 'aria-labelledby': 'at-tab-' + t.key }); stage.append(panes[t.key]); });
  const tabBtn = {};
  TABS.forEach((t, i) => {
    const b = h('button', { class: 'at-tab', type: 'button', role: 'tab', id: 'at-tab-' + t.key, 'aria-controls': 'at-pane-' + t.key, text: t.label + ' anomaly' }); tabBtn[t.key] = b; tabBar.append(b);
    b.addEventListener('click', () => { tab = t.key; syncAll(); });
    b.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0; if (!d) return; const nx = TABS[(i + d + TABS.length) % TABS.length]; tab = nx.key; syncAll(); tabBtn[nx.key].focus(); ev.preventDefault(); });
  });

  const CAP = ' <b>Synthetic listings:</b> made up by us, and the suspicious ones are planted. The dots are a sample of 1,500 genuine listings; every count and z-score uses all 10,000.';

  /* contextual pane */
  UI.note(panes.ctx, '<b>Contextual anomaly:</b> a value that is ordinary overall but odd for its <b>context</b>. Here the context is the age of the car. 6 thousand km is a lot for a new car and almost nothing for an old one.', 'callout').classList.add('at-def');
  const cp = UI.plotCard(panes.ctx, 'Age against km driven', { interactive: true, hover: true, aspectFn: (w) => (w < 520 ? 1.15 : 1.75), margin: { l: 58, r: 14, t: 14, b: 44 }, label: 'Scatter plot of age against km driven for 1,500 genuine listings and a test listing' },
    'The <b>black star</b> (white in dark mode) is your test listing; the pale band holds the listings of the same age and the dashed line is its km. Click or drag on the plot, press the arrow keys (Shift for steps of 10), or use the sliders.' + CAP);
  cp.plot.canvas.style.touchAction = 'pan-y';
  const legCtx = h('div'); cp.card.insertBefore(legCtx, cp.cap);
  const verdictC = UI.note(panes.ctx, '', 'callout'); verdictC.classList.add('at-verdict');
  const rp = UI.plotCard(panes.ctx, 'How rare is this km at each age?', { aspectFn: (w) => (w < 520 ? 1.5 : 2.6), margin: { l: 58, r: 14, t: 16, b: 44 }, label: 'Bar chart: share of the listings of each age that have at most, or at least, the test km' },
    'For every age: the share of its listings that have this few km or fewer (or this many or more, when that side is smaller). A short bar means <b>rare for that age</b>. The dark bar is the age of your test listing, the dashed line is 1%.');

  /* point pane */
  UI.note(panes.point, '<b>Point anomaly:</b> a single value that is far from all other values of a column. You can spot it in one column, without knowing anything else about the listing.', 'callout').classList.add('at-def');
  const pp = UI.plotCard(panes.point, 'The price of every listing', { interactive: true, aspectFn: (w) => (w < 520 ? 1.5 : 2.5), margin: { l: 14, r: 14, t: 14, b: 44 }, label: 'Strip plot of asking prices with a test price and the z equals 3 line' },
    'One dot per listing, spread up and down only so that dots do not hide each other. The <b>thick line with the star</b> is your test price; the shaded part is beyond the <b>z = 3 line</b>. Click on the plot or use the slider.' + CAP);
  pp.plot.canvas.style.touchAction = 'pan-y';
  const legPt = h('div'); pp.card.insertBefore(legPt, pp.cap);
  const verdictP = UI.note(panes.point, '', 'callout'); verdictP.classList.add('at-verdict');
  const noteP = UI.note(panes.point, '');

  /* collective pane */
  UI.note(panes.coll, '<b>Collective anomaly:</b> every member is ordinary on its own, but the <b>group</b> is odd. A burst of look-alike ads is the example: each ad looks like a normal listing, thirty on one day do not.', 'callout').classList.add('at-def');
  const kp = UI.plotCard(panes.coll, 'Look-alike ads per day (made up for illustration)', { aspectFn: (w) => (w < 520 ? 1.3 : 2.4), margin: { l: 44, r: 14, t: 16, b: 44 }, label: 'Bar chart of look-alike ads per day for 60 days with a burst on day 40' },
    'One bar per day: the number of ads that are near-identical to another ad of the same day (same car, km within 100, price within 1%). <b>This series is made up</b>; the 10,000 listings have no dates. The dashed line is mean + 3 standard deviations of the 60 days.');
  const adCard = h('section', { class: 'card panel' }, h('h3', { text: 'Three of the ads in the burst' })); panes.coll.append(adCard);
  const adTable = ANO.table(adCard, { caption: 'Three look-alike ads and their z-scores' });
  UI.note(adCard, 'The z-scores compare each column with all 10,000 synthetic listings. Every |z| is below 0.3: each ad passes the one-column z-score check.');
  const verdictK = UI.note(panes.coll, '', 'callout'); verdictK.classList.add('at-verdict');

  /* ----- state sync ----- */
  function syncAll() {
    TABS.forEach((t) => { const on = tab === t.key; panes[t.key].hidden = !on; t.groups.forEach((g) => { g.hidden = !on; }); tabBtn[t.key].setAttribute('aria-selected', on ? 'true' : 'false'); tabBtn[t.key].tabIndex = on ? 0 : -1; });
    c0.hidden = tab === 'coll'; syncSliders(); refresh();
    requestAnimationFrame(() => { cp.plot.resize(); rp.plot.resize(); pp.plot.resize(); kp.plot.resize(); });
  }
  function refresh() {
    if (tab === 'ctx') refreshCtx(); else if (tab === 'point') refreshPoint(); else refreshColl();
    legCtx.textContent = ''; legPt.textContent = ''; if (truth) { ANO.kindLegend(legCtx); ANO.kindLegend(legPt, { kinds: [0, 1, 2, 3] }); }
  }
  function refreshCtx() {
    const a = ctxAnalyse(age, km), word = a.side === 'low' ? 'fewer' : 'more';
    RC.set('test', age + (age === 1 ? ' year, ' : ' years, ') + kmT(km));
    RC.set('z', fz(a.zKm) + (Math.abs(a.zKm) > 3 ? ' (outside ±3)' : ' (inside ±3)'), Math.abs(a.zKm) > 3 ? 'bad' : '');
    RC.set('same', n0(a.N)); RC.set('few', a.count + ' of ' + n0(a.N) + ' (' + pc(a.tail) + ') ' + hv(a.count) + ' ' + kmT(km) + ' or ' + word, a.tail < RARE ? 'bad' : '');
    RC.set('med', kmT(a.median)); RC.set('all', n0(a.allCount) + ' of ' + n0(L.n) + ' (' + pc(a.allCount / L.n) + ') ' + hv(a.allCount) + ' ' + kmT(km) + ' or ' + word);
    RC.set('zctx', fz(a.zCtx) + (Math.abs(a.zCtx) > 3 ? ' (outside ±3)' : ' (inside ±3)'), Math.abs(a.zCtx) > 3 ? 'bad' : '');
    const same = a.count + ' of the ' + n0(a.N) + ' listings aged ' + age + ' ' + hv(a.count) + ' ' + kmT(km) + ' or ' + word + ' (' + pc(a.tail) + ')';
    if (a.kind === 'point') verdictC.innerHTML = '<b>A point anomaly.</b> The km is far from the km of all other listings: |z| = ' + fz(Math.abs(a.zKm)) + ', above 3. You do not need the age to see it. For its age: ' + same + '.';
    else if (a.kind === 'contextual') verdictC.innerHTML = '<b>Ordinary by the z-score, odd for its age: a contextual anomaly.</b> |z| = ' + fz(Math.abs(a.zKm)) + ' is below 3. But ' + same + '. The age, the context, makes it odd.';
    else verdictC.innerHTML = '<b>Ordinary, also for its age.</b> |z| = ' + fz(Math.abs(a.zKm)) + ' is below 3, and ' + same + '. Nothing stands out.';
    cp.plot.setLabel('Age against km driven. Test listing: ' + age + ' years, ' + kmT(km) + '. ' + same + '.'); rp.plot.setLabel('Share of the listings of each age with ' + kmT(km) + ' or ' + word + '; age ' + age + ' has ' + pc(a.tail));
    cp.plot.redraw(); rp.plot.redraw();
  }
  function refreshPoint() {
    const a = pointAnalyse(price), perCent = (x) => pc(x / L.n);
    RP.set('z', fz(a.z) + (a.flagged ? ' (above 3: flagged)' : ' (not above 3)'), a.flagged ? 'bad' : '');
    RP.set('line', ANO.lakh(a.line, 1) + ' (mean ' + ANO.f(B.priceMean, 2) + ', sd ' + ANO.f(B.priceSd, 2) + ')');
    RP.set('atleast', n0(a.atLeast) + ' of ' + n0(L.n) + ' (' + perCent(a.atLeast) + ')');
    RP.set('beyond', n0(a.beyond) + ' of ' + n0(L.n) + ' (' + perCent(a.beyond) + ')');
    RP.set('lux', n0(a.lux) + ' of ' + n0(a.beyond));
    RP.set('truth', truth ? (a.kindsBeyond[0] + a.kindsBeyond[1] + a.kindsBeyond[2] + a.kindsBeyond[3]) + ' of ' + n0(a.beyond) + ' (' + a.kindsBeyond[2] + ' price typos, ' + a.kindsBeyond[3] + ' km typos)' : 'hidden: tick Show the planted listings');
    const rows = a.atLeast;
    verdictP.innerHTML = a.flagged ? '<b>A point anomaly by the z-score.</b> ' + ANO.lakh(price, 0) + ' is ' + fz(a.z, 1) + ' standard deviations above the mean price, far from the other prices. ' + (rows === 0 ? 'No listing asks this much.' : 'Only ' + n0(rows) + ' of 10,000 listings ask this much or more.') : '<b>Not a point anomaly.</b> ' + ANO.lakh(price, 0) + ' is ' + fz(a.z, 1) + ' standard deviations from the mean price, inside the ±3 limits.';
    noteP.innerHTML = 'Before you trust the line: <b>' + n0(a.beyond) + ' listings</b> lie beyond it, and <b>' + n0(a.lux) + ' of them are Luxury cars</b>, whose prices are normal for a Luxury car. A point anomaly means "unusual among all prices", not "wrong". To tell a 40 lakh Luxury listing from a 40 lakh hatchback you need the context, which is the next tab.';
    pp.plot.setLabel('Prices of the listings. Test price ' + price + ' lakh, z-score ' + fz(a.z) + '; ' + a.beyond + ' listings beyond the z = 3 line at ' + fz(a.line, 1) + ' lakh');
    pp.plot.redraw();
  }
  function refreshColl() {
    const c = collective(burst), A = ads(), worstAd = Math.max.apply(null, A.map((r) => Math.max(Math.abs(r.zAge), Math.abs(r.zKm), Math.abs(r.zPrice))));
    RK.set('day', burst + (burst === 1 ? ' ad' : ' ads')); RK.set('mean', fz(c.othersMean)); RK.set('z', fz(c.zBurst) + (c.zBurst > 3 ? ' (above 3)' : ' (not above 3)'), c.zBurst > 3 ? 'bad' : '');
    RK.set('flag', c.flagged.length + ' of ' + c.counts.length + (c.flagged.length ? ' (day ' + c.flagged.join(', ') + ')' : '')); RK.set('ad', fz(worstAd) + ' (below 3)'); RK.set('bound', fz(c.bound));
    verdictK.innerHTML = c.zBurst > 3 ? '<b>A collective anomaly.</b> Each ad alone is ordinary: its largest |z| in any column is ' + fz(worstAd) + '. But ' + burst + ' look-alike ads in one day, when a normal day has about ' + fz(c.othersMean, 1) + ', gives z = ' + fz(c.zBurst) + '. The oddity is in the group, so you have to count the group to see it.' : '<b>Not odd at this size.</b> ' + burst + (burst === 1 ? ' ad' : ' ads') + ' on day 40 is within the usual range of daily counts (z = ' + fz(c.zBurst) + ', not above 3). Make the burst bigger.';
    adTable.set(['Ad', 'Age (years)', 'Km (thousand)', 'Price (lakh)', 'z of age', 'z of km', 'z of price'], A.map((r, i) => ['Ad ' + (i + 1), r.age, ANO.f(r.km, 1), ANO.f(r.price, 2), fz(r.zAge), fz(r.zKm), fz(r.zPrice)]));
    kp.plot.setLabel('Look-alike ads per day for 60 days; day 40 has ' + burst + ' ads, z-score ' + fz(c.zBurst));
    kp.plot.redraw();
  }

  /* ----- drawing ----- */
  const hash01 = (i) => { let a = (i * 2654435761) >>> 0; a ^= a >>> 15; a = Math.imul(a, 2246822519) >>> 0; a ^= a >>> 13; return (a >>> 0) / 4294967296; };
  cp.plot.draw = (p) => {
    const col = p.col; ANO.listingPlot(p, { view: 'age-km', kinds: truth ? [0, 1, 2, 3] : [] });
    p.clip(() => {
      p.rect(age - 0.5, p.vy[0], age + 0.5, p.vy[1], { fill: col.c[0], alpha: 0.12 });
      p.seg(p.vx[0], km, p.vx[1], km, { color: col.ink2, w: 1.5, dash: [6, 4] });
    });
    p.dot(age, Math.min(km, p.vy[1]), { shape: 'star', r: 9.5, fill: col.ink, stroke: col.surface, lw: 2 });
    const right = age >= 9; p.text(age, km, 'test listing', { dx: right ? -14 : 14, dy: km > 20 ? -14 : -16, align: right ? 'right' : 'left', size: 12.5, weight: 700, halo: true, color: col.ink });
  };
  cp.plot.on('down', (e) => { setCtx(e); return true; }).on('move', (e) => setCtx(e)).on('hover', (e) => {
    const rows = truth ? SMP.genuine.concat(SMP.planted) : SMP.genuine, i = ANO.nearestListing(cp.plot, 'age-km', rows, e.px, e.py, 9);
    if (i < 0) { UI.tip.hide(); return; } UI.tip.show('Listing ' + L.id[i] + ': ' + L.age[i] + ' years, ' + kmT(L.km_k[i]) + ', ' + ANO.lakh(L.price[i]) + (truth ? '<br><b>' + ANO.KINDS[L.kind[i]].label + '</b>' : ''), e.cx, e.cy);
  });
  function setCtx(e) { age = UI.clamp(Math.round(e.x), 1, 12); km = UI.clamp(Math.round(e.y), 1, 250); syncSliders(); refresh(); }
  cp.plot.canvas.addEventListener('keydown', (ev) => {
    const big = ev.shiftKey ? 10 : 1; let d = null;
    if (ev.key === 'ArrowRight') d = [1, 0]; else if (ev.key === 'ArrowLeft') d = [-1, 0]; else if (ev.key === 'ArrowUp') d = [0, big]; else if (ev.key === 'ArrowDown') d = [0, -big]; else return;
    age = UI.clamp(age + d[0], 1, 12); km = UI.clamp(km + d[1], 1, 250); syncSliders(); refresh(); ev.preventDefault();
  });
  rp.plot.draw = (p) => {
    const col = p.col, a = ctxAnalyse(age, km), mx = Math.max(0.02, Math.max.apply(null, a.tailByAge.map((r) => r.tail)) * 1.2), top = mx;
    p.xlim = [0.3, 12.7]; p.ylim = [0, top]; p._layout();
    const step = top <= 0.03 ? 0.005 : top <= 0.1 ? 0.01 : top <= 0.3 ? 0.05 : 0.1, yt = []; for (let v = 0; v <= top + 1e-9; v += step) yt.push(v);
    p.axes({ grid: true, xlabel: 'age of the listing (years)', ylabel: 'share this extreme', xticks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], yticks: yt, yfmt: (v) => Math.round(v * 1000) / 10 + '%' });
    p.seg(0.3, RARE, 12.7, RARE, { color: col.ink2, w: 1.4, dash: [6, 4] }); if (RARE < top) p.text(12.6, RARE, '1%', { align: 'right', dy: -9, size: 12, weight: 700, halo: true, color: col.ink2 });
    a.tailByAge.forEach((r) => {
      const sel = r.age === age; if (r.tail > 0) p.rect(r.age - 0.34, 0, r.age + 0.34, r.tail, { fill: sel ? col.ink : col.c[0], alpha: sel ? 0.9 : 0.75, stroke: col.surface, w: 1 });
      p.text(r.age, r.tail, r.tail === 0 ? '0' : ANO.f(100 * r.tail, r.tail < 0.1 ? 1 : 0), { align: 'center', dy: -10, size: 11.5, weight: sel ? 700 : 500, halo: true, color: sel ? col.ink : col.ink2 });
    });
  };
  pp.plot.draw = (p) => {
    const col = p.col, a = pointAnalyse(price); p.xlim = [0, 125]; p.ylim = [0, 1]; p._layout();
    p.axes({ grid: true, xlabel: 'asking price (lakh)', xticks: [0, 20, 40, 60, 80, 100, 120], yticks: [] });
    p.clip(() => { p.rect(a.line, 0, 125, 1, { fill: col.muted, alpha: 0.14 }); });
    p.seg(a.line, 0, a.line, 1, { color: col.ink2, w: 1.5, dash: [6, 4] }); p.text(a.line, 0.97, ' z = 3 line: ' + fz(a.line, 1) + ' lakh', { dx: 6, size: 12, weight: 700, halo: true, color: col.ink2 });
    p.seg(B.priceMean, 0, B.priceMean, 1, { color: col.muted, w: 1.2, dash: [3, 4] });
    const c = p.ctx; c.save(); c.beginPath(); c.rect(p.m.l, p.m.t, p.pw, p.ph); c.clip();
    c.globalAlpha = 0.5; c.fillStyle = col.muted; c.beginPath(); for (const i of SMP.genuine) { const x = p.X(L.price[i]), y = p.Y(0.06 + 0.8 * hash01(i + 1)); c.moveTo(x + 2.4, y); c.arc(x, y, 2.4, 0, 2 * Math.PI); } c.fill(); c.globalAlpha = 1;
    if (truth) for (const i of SMP.planted) { const st = ANO.kindStyle(L.kind[i]), x = p.X(Math.min(L.price[i], 124.5)), y = p.Y(0.06 + 0.8 * hash01(i + 1)); UI.markerPath(c, st.shape, x, y, 4.6); c.fillStyle = st.color; c.fill(); c.lineWidth = 1.2; c.strokeStyle = col.surface; c.stroke(); }
    c.restore();
    p.seg(price, 0, price, 1, { color: col.ink, w: 2.5 }); p.dot(price, 0.5, { shape: 'star', r: 9.5, fill: col.ink, stroke: col.surface, lw: 2 });
    const right = price > 85; p.text(price, 0.5, 'test price ' + price, { dx: right ? -14 : 14, dy: -18, align: right ? 'right' : 'left', size: 12.5, weight: 700, halo: true, color: col.ink });
  };
  pp.plot.on('down', (e) => { setPrice(e); return true; }).on('move', (e) => setPrice(e));
  function setPrice(e) { price = UI.clamp(Math.round(e.x), 1, 120); syncSliders(); refresh(); }
  pp.plot.canvas.addEventListener('keydown', (ev) => { const d = ev.key === 'ArrowRight' || ev.key === 'ArrowUp' ? 1 : ev.key === 'ArrowLeft' || ev.key === 'ArrowDown' ? -1 : 0; if (!d) return; price = UI.clamp(price + d * (ev.shiftKey ? 10 : 1), 1, 120); syncSliders(); refresh(); ev.preventDefault(); });
  kp.plot.draw = (p) => {
    const col = p.col, c = collective(burst), top = Math.max(8, Math.ceil(Math.max.apply(null, c.counts) * 1.12 / 5) * 5, Math.ceil(c.line * 1.1));
    p.xlim = [0, DAYS + 1]; p.ylim = [0, top]; p._layout();
    const yt = []; const st = top <= 10 ? 2 : top <= 40 ? 5 : 10; for (let v = 0; v <= top; v += st) yt.push(v);
    p.axes({ grid: true, xlabel: 'day', ylabel: 'look-alike ads that day', xticks: [1, 10, 20, 30, 40, 50, 60], yticks: yt });
    c.counts.forEach((v, i) => { const burstDay = i === BURST_DAY - 1; if (v > 0) p.rect(i + 1 - 0.38, 0, i + 1 + 0.38, v, { fill: burstDay ? col.c[1] : col.c[0], alpha: burstDay ? 1 : 0.75, stroke: col.surface, w: 1 }); });
    p.seg(0, c.mean, DAYS + 1, c.mean, { color: col.muted, w: 1.4, dash: [3, 4] }); p.text(DAYS + 0.6, c.mean, 'mean of the 60 days: ' + fz(c.mean, 1), { align: 'right', dy: -28, size: 12, weight: 700, halo: true, color: col.ink2 });
    p.seg(0, c.line, DAYS + 1, c.line, { color: col.ink2, w: 1.5, dash: [6, 4] }); p.text(0.4, c.line, 'mean + 3 sd = ' + fz(c.line, 1), { dy: -10, size: 12, weight: 700, halo: true, color: col.ink2 });
    p.text(BURST_DAY, burst, burst + ' ads', { dx: -10, align: 'right', dy: -2, size: 12.5, weight: 700, halo: true, color: col.ink });
  };
  window.addEventListener('themechange', refresh);

  /* ----- start ----- */
  syncAll();
})();
