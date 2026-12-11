/* Weak and noisy labels (Session 12). Left: WEAK SUPERVISION on ten made-up support tickets (TOY made by us): keyword rules vote, the label with the most votes wins, equal top votes are a tie, no vote is "no rule".
 * Right: NOISY LABELS. The digits numbers are the class numbers (pinned: mean of 10 runs, scikit-learn 1.9.1: logistic regression and random forest on all 1,257 pool images, a share of the labels flipped to a
 * random other digit, accuracy on the 540 clean test images). The LIVE TOY (made by us, two blobs) is a fresh run in the browser: 200 training points, a share of their labels flipped, three models, 800 clean test points.
 * NESTED, EXACT FLIPS: every training point has ONE random number u; the round(share * 200) points with the smallest u are flipped, so 20% means exactly 40 points and dragging the slider only adds or
 * removes flips (the same rule as ML.flipLabels(..., {exact: true}) for 2 classes, whose random numbers are drawn again on every call). */
(function () {
  'use strict';

  /* ---------- logic without the page (Node loads this part to check the numbers) ---------- */
  const LABELS = ['billing', 'account', 'bug', 'other'];
  const TOY = { per: 100, te: 400, cx: 2, sd: 1.2, C: 10 };
  const SHARES = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4];
  const MODELS = ['lr', 'knn15', 'knn1'];
  const MNAME = { lr: 'Logistic regression', knn15: '15 nearest neighbours', knn1: '1 nearest neighbour' };
  const MSHORT = { lr: 'Logistic regression', knn15: '15-NN', knn1: '1-NN' };
  const TOY_SEED = 18;
  const DECK = () => ML.weakSupervision(ML.tickets12(), ML.defaultRules()).totals;

  /* --- weak supervision --- */
  /** keywords typed as text: separated by commas, semicolons or line breaks; spaces around a keyword are dropped (the library trims and lower-cases again) */
  function parseKeywords(text) { return String(text == null ? '' : text).split(/[,;\n]/).map((s) => s.trim()).filter((s) => s.length); }
  /** the rules of the page (state) as the rules ML.weakSupervision wants */
  function toRules(list) { return list.map((r, i) => ({ name: 'Rule ' + (i + 1), keywords: parseKeywords(r.text), label: r.label })); }
  function applyRules(tickets, list) { return ML.weakSupervision(tickets, toRules(list)); }
  /** where a keyword sits in a ticket text (case does not matter; the first place): [start, end) or null */
  function findKeyword(text, kw) { const k = String(kw).trim().toLowerCase(); if (!k) return null; const i = String(text).toLowerCase().indexOf(k); return i < 0 ? null : [i, i + k.length]; }
  /** the highlighted pieces of a ticket: [{text, rule: index of the rule (0 based) or -1}] from the votes of one row (a piece covered by two keywords belongs to the first rule) */
  function pieces(text, votes, ruleIndexOf) {
    const spans = []; votes.forEach((v) => { const s = findKeyword(text, v.keyword); if (s) spans.push({ s: s[0], e: s[1], rule: ruleIndexOf(v.rule) }); }); spans.sort((a, b) => a.s - b.s || a.e - b.e);
    const out = []; let at = 0; for (const sp of spans) { if (sp.e <= at) continue; const s = Math.max(sp.s, at); if (s > at) out.push({ text: text.slice(at, s), rule: -1 }); out.push({ text: text.slice(s, sp.e), rule: sp.rule }); at = sp.e; }
    if (at < text.length) out.push({ text: text.slice(at), rule: -1 }); return out;
  }
  const same = (a, b) => a.status === b.status && a.majority === b.majority;

  /* --- the noisy toy --- */
  /** a toy: 200 training points (two blobs), 800 clean test points, one random number u per training point (the flip rule) */
  function makeToy(seed) {
    const rng = ML.safeRng(seed), rt = ML.safeRng(seed + 7919), ru = ML.safeRng(seed + 31);
    const gen = (r, per) => { const X = [], y = []; for (let k = 0; k < 2; k++) for (let i = 0; i < per; i++) { X.push([TOY.cx * (k ? 1 : -1) + TOY.sd * r.normal(), TOY.sd * r.normal()]); y.push(k); } return { X, y }; };
    const tr = gen(rng, TOY.per), te = gen(rt, TOY.te), u = tr.y.map(() => ru()), order = u.map((_, i) => i).sort((a, b) => u[a] - u[b] || a - b);
    return { seed, X: tr.X, y: tr.y, u, order, test: te, Xte: te.X };
  }
  /** the labels the model is trained on: the round(share * n) points with the smallest u are flipped (the others keep their true label) */
  function noisyLabels(toy, share) { const y = toy.y.slice(), k = Math.round(share * y.length), flipped = toy.order.slice(0, k).sort((a, b) => a - b); flipped.forEach((i) => { y[i] = 1 - y[i]; }); return { y, flipped }; }
  /** share of the k nearest training points (ties: lower row first) that carry label 1, for every query point (Float32Array) */
  function knnProb1(X, y, Q, k) {
    const r = ML.knnSearch(X, Q, k), out = new Float32Array(Q.length); for (let i = 0; i < Q.length; i++) { let s = 0; for (let t = 0; t < k; t++) s += y[r.nbr[i * k + t]]; out[i] = s / k; } return out;
  }
  /** a fitted model: prob1(Q) -> Float32Array of the probability (or vote share) of class 1 for each query; the class with probability above 0.5 is predicted (with k nearest neighbours k is odd, so no ties) */
  function fit(kind, X, y) {
    if (kind === 'lr') { const m = ML.lrFit(X, y, { C: TOY.C }); return { kind, prob1(Q) { const P = m.predictProba(Q), out = new Float32Array(Q.length); for (let i = 0; i < Q.length; i++) out[i] = P[2 * i + 1]; return out; }, model: m }; }
    const k = kind === 'knn15' ? 15 : 1; return { kind, prob1: (Q) => knnProb1(X, y, Q, k), k };
  }
  function accuracyOf(f, Xte, yte) { const p = f.prob1(Xte); let ok = 0; for (let i = 0; i < yte.length; i++) if ((p[i] > 0.5 ? 1 : 0) === yte[i]) ok++; return ok / yte.length; }
  /** test accuracy of the three models at one share of flipped labels */
  function accuracies(toy, share) {
    const nl = noisyLabels(toy, share), out = { flipped: nl.flipped.length };
    MODELS.forEach((m) => { out[m] = accuracyOf(fit(m, toy.X, nl.y), toy.Xte, toy.test.y); }); return out;
  }
  /** the accuracy of the three models for every share of SHARES on this toy */
  function curves(toy) { const res = SHARES.map((s) => accuracies(toy, s)), out = {}; MODELS.forEach((m) => { out[m] = res.map((r) => r[m]); }); out.flipped = res.map((r) => r.flipped); return out; }
  /** mean, sd (of the toys), minimum, maximum and median of a list of accuracies */
  function statsOf(a) { const n = a.length, m = a.reduce((x, v) => x + v, 0) / n, sd = Math.sqrt(a.reduce((x, v) => x + (v - m) * (v - m), 0) / n), b = a.slice().sort((x, y) => x - y); return { mean: m, sd, min: b[0], max: b[n - 1], median: b[n >> 1] }; }
  /** the summary of many toys at one share. A = {lr: [..], knn15: [..], knn1: [..]} accuracies with flipped labels, A0 the same with clean labels (optional) */
  function summariseRace(A, A0, share) {
    const res = { n: A.lr.length, share, clean: {} }; MODELS.forEach((m) => { res[m] = statsOf(A[m]); if (A0) res.clean[m] = statsOf(A0[m]).mean; });
    res.lrBeats1 = A.lr.filter((v, i) => v > A.knn1[i] + 1e-12).length; res.knn15Beats1 = A.knn15.filter((v, i) => v > A.knn1[i] + 1e-12).length; res.lrBelow60 = A.lr.filter((v) => v < 0.6).length; return res;
  }
  /** many toys (one per seed) at one share */
  function race(seeds, share) {
    const A = { lr: [], knn15: [], knn1: [] }, A0 = { lr: [], knn15: [], knn1: [] };
    seeds.forEach((s) => { const t = makeToy(s), r = accuracies(t, share), r0 = accuracies(t, 0); MODELS.forEach((m) => { A[m].push(r[m]); A0[m].push(r0[m]); }); });
    return summariseRace(A, A0, share);
  }
  /* --- the pinned digits numbers --- */
  const NOISE = () => ML.pinned12().findings.noisy_labels;
  const PIN_SHARES = [0, 0.1, 0.2, 0.3, 0.4];
  /** pinned means and sds of logistic regression and random forest at a share that is a multiple of 10% (null when no run was made at that share) */
  function pinned(share) { const key = (Math.round(share * 10) / 10).toFixed(1), q = NOISE().by_share_flipped[key]; if (!q || Math.abs(Math.round(share * 10) / 10 - share) > 1e-9) return null; return { lr: q.logistic_regression, rf: q.random_forest }; }
  const API = { LABELS, TOY, SHARES, MODELS, MNAME, MSHORT, TOY_SEED, DECK, parseKeywords, toRules, applyRules, findKeyword, pieces, same, makeToy, noisyLabels, knnProb1, fit, accuracyOf, accuracies, curves, statsOf, summariseRace, race, pinned, PIN_SHARES };
  if (typeof UI === 'undefined') { if (typeof module === 'object') module.exports = API; return; }

  /* ---------- the page ---------- */
  const shell = UI.shell('semi-supervised/weak-and-noisy'), stage = shell.stage, h = UI.h;
  UI.wide(shell); stage.classList.add('wn');
  document.head.append(h('style', { text: '.wn .wn-grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));align-items:start}.wn .wn-grid>*{min-width:0}.wn .subh{font-size:14px;font-weight:700;margin:14px 4px 4px;color:var(--ink)}.wn p.note{margin:8px 4px 0}.wn dl.read{margin:10px 4px 4px}.wn .btns{margin:4px 2px 8px}.wn .ctlrow{margin:6px 2px 8px}.wn .sw{display:inline-flex;align-items:center;gap:6px;text-align:left}.wn .sw svg{width:14px;height:14px;flex:none}.wn .progwrap{margin:8px 4px 0}.wn .legend{margin:6px 4px 0}.wn .tablewrap{margin:6px 2px 0}.wn .wn-small{font-size:13px;color:var(--muted)}.wn .ctl label.check{justify-content:flex-start}.wn .panel>.ctl{margin-top:10px}'
    + '.wn .wn-rule{border:1px solid var(--line);border-radius:10px;padding:8px 10px;margin:8px 2px;background:var(--surface)}.wn .wn-rh{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}.wn .wn-rule input[type=text]{width:100%;box-sizing:border-box;padding:7px 9px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);font:inherit}.wn .wn-rr{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px;margin-top:6px}.wn .wn-rule select{padding:6px 8px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);font:inherit}.wn .wn-ri{font-size:13px;color:var(--muted)}.wn .wn-rule .btn{padding:4px 10px;font-size:13px}'
    + '.wn .wn-strip{display:flex;flex-wrap:wrap;gap:4px;margin:8px 2px 4px}.wn .wn-strip span{display:inline-flex;align-items:center;gap:3px;min-width:34px;justify-content:center;padding:3px 6px;border:1px solid var(--line);border-radius:6px;font-size:12.5px;font-weight:700;background:var(--surface)}.wn .st-label.ok{color:var(--good)}.wn .st-label.bad{color:var(--bad)}.wn .st-tie{color:var(--warn)}.wn .st-none{color:var(--muted)}'
    + '.wn ol.wn-tix{list-style:none;margin:8px 2px 0;padding:0}.wn ol.wn-tix>li{border-top:1px solid var(--line);padding:8px 2px}.wn .wn-tt{font-size:14.5px;line-height:1.45}.wn .wn-tn{display:inline-block;min-width:28px;font-weight:700;color:var(--muted)}.wn mark.wn-hit{color:inherit;padding:0 1px;border-bottom:2px solid;border-radius:2px}.wn sup.wn-rn{font-size:10px;font-weight:700;margin-left:1px}.wn .wn-tr{display:flex;flex-wrap:wrap;gap:4px 14px;margin:4px 0 0 28px;font-size:13px;color:var(--ink2)}.wn .wn-tr b{font-weight:700;color:var(--muted);font-size:12px}.wn .wn-chip{display:inline-flex;align-items:center;gap:5px}.wn .wn-chip svg{width:13px;height:13px;flex:none}.wn .wn-was{color:var(--muted);font-style:italic}'
    + '@media(max-width:560px){.wn .seg span{padding:7px 7px;font-size:13px}.wn dl.read{grid-template-columns:minmax(0,1fr);gap:0}.wn dl.read dt{margin-top:8px;font-size:13px;color:var(--muted)}.wn dl.read dd{text-align:left}.wn .wn-tr{margin-left:0}}' }));
  const col0 = () => UI.colors();
  const pc1 = (x) => SSL.pct(x, 1), pts1 = (x) => (x >= 0 ? '+' : '−') + Math.abs(x * 100).toFixed(1), sd1 = (x) => (x * 100).toFixed(1);
  const lcol = (l) => UI.cls(Math.max(0, LABELS.indexOf(l)));
  const chip = (l, extra) => { const st = lcol(l); return h('span', { class: 'wn-chip' }, UI.legendSwatch(st.shape, st.color), h('span', { text: extra ? l + extra : l })); };
  /** model style: colour AND shape (the digits plot uses logistic regression and random forest with the same style) */
  const MSTY = { lr: { ci: 5, shape: 'square' }, knn15: { ci: 3, shape: 'diamond' }, knn1: { ci: 4, shape: 'cross' }, rf: { ci: 6, shape: 'triangle' } };
  const mColor = (m) => col0().c[MSTY[m].ci];
  const DNAME = { lr: 'Logistic regression', rf: 'Random forest' };
  const swHtml = (m, label) => '<span class="sw">' + UI.legendSwatch(MSTY[m].shape, mColor(m)).outerHTML + '<span>' + (label || MNAME[m] || DNAME[m]) + '</span></span>';
  const TICKETS = ML.tickets12(), DECKRES = ML.weakSupervision(TICKETS, ML.defaultRules()), DECKT = DECKRES.totals;
  const deckRules = () => ML.defaultRules().map((r) => ({ text: r.keywords.join(', '), label: r.label }));
  const S = { rules: deckRules(), share: 0.2, seed: TOY_SEED, model: 'lr', showFlip: true, toy: null, nl: null, cur: null, fits: {}, fields: {}, race: null, raceRuns: 0, raceDone: null, newToys: 0 };
  const weakNow = () => applyRules(TICKETS, S.rules);
  const MAXRULES = 8;

  /* ===== the two cards ===== */
  const grid = h('div', { class: 'wn-grid' }); stage.append(grid);
  const wCard = h('section', { class: 'card panel' }, h('h3', { text: 'Weak labels: keyword rules vote on ten tickets' })), nCard = h('section', { class: 'card panel' }, h('h3', { text: 'Noisy labels: flip a share of the labels' }));
  grid.append(wCard, nCard);

  /* ===== WEAK SUPERVISION ===== */
  const boxW = UI.predict(wCard, {
    title: 'Predict first',
    q: 'The three rules below give a label to 8 of the 10 tickets, and 7 of those 8 labels are right. You <b>delete the first rule</b> (refund or charged: billing). What happens to the <b>share of the given labels that are right</b>?',
    options: ['It goes down: fewer rules, worse labels', 'It stays about the same (7 of 8 today)', 'It goes up: every label that is left is right'], answer: 2, reveal: '',
    onReveal() { boxW.querySelector('.reveal').innerHTML = revealWeak(); },
  });
  function revealWeak() {
    const t = applyRules(TICKETS, deckRules().slice(1)).totals;
    return '<b>It goes up.</b> Without the billing rule, ' + t.labelled + ' tickets still have a label and all ' + t.right + ' are right (before: ' + DECKT.right + ' of ' + DECKT.labelled + '). But ' + t.none + ' tickets now have no label at all, so the rules cover ' + t.labelled + ' tickets instead of ' + DECKT.labelled + '. The one wrong label (ticket 9, "Please do not refund me ...") and the tie (ticket 3) both came from the billing rule. <b>Fewer rules: fewer mistakes, and fewer labels.</b> Press <b>Delete</b> on Rule 1 to see it.';
  }
  UI.note(wCard, '<b>TOY made by us</b>: ten made-up support tickets. We know the true topic of each (billing, account, bug or other); the rules do not. A <b>rule</b> is a list of keywords and one label. If a ticket contains <b>any</b> keyword, the rule <b>votes</b> for its label. The label with the most votes wins. Equal top votes are a <b>tie</b>; no vote at all is <b>no rule</b>.');
  const rulesHost = h('div', { class: 'wn-rules' }); wCard.append(rulesHost);
  const wbtn = UI.buttons(wCard, [
    { id: 'add', label: 'Add a rule', title: 'A new empty rule (it votes for "other" until you change it)', onClick() { addRule(); } },
    { id: 'reset', label: 'Reset to the deck rules', title: 'The three rules of the slide', onClick() { S.rules = deckRules(); buildRules(); renderWeak(); } },
    { id: 'app', label: 'Try: add "app" to billing', title: 'Adds the keyword app to the billing rule', onClick() { tryKeyword('app'); } },
    { id: 'email', label: 'Try: add "email" to billing', title: 'Adds the keyword email to the billing rule', onClick() { tryKeyword('email'); } }]);
  const wLeg = h('div'); wCard.append(wLeg);
  UI.note(wCard, '<b>How matching works.</b> Keywords are plain text, not regular expressions (the deck writes the first rule as <code>refund|charged</code>; here it is the list "refund, charged"). Capital letters do not matter and spaces around a keyword are ignored. A keyword matches <b>anywhere</b> in the ticket, even <b>inside a longer word</b>: "charge" matches "Charged" and "refund" matches "refunded". It does not work the other way round: the keyword "refunded" does not match the word "refund". A rule with no keywords never votes.');
  const RW = UI.read(wCard, [{ id: 'lab', label: 'Tickets with a label', title: 'one label wins the vote' }, { id: 'right', label: 'Right (label = true topic)' }, { id: 'wrong', label: 'Wrong' }, { id: 'tie', label: 'Tie (equal top votes: no label)' }, { id: 'none', label: 'No rule fired (no label)' }, { id: 'prec', label: 'Share of the given labels that are right', title: 'right divided by the tickets with a label' }]);
  const strip = h('div', { class: 'wn-strip', role: 'img' }); wCard.append(strip);
  const wCall = UI.note(wCard, '', 'callout');
  const wTable = SSL.table(wCard, { caption: 'The deck rules against your rules: tickets with a label, right, wrong, tie and no rule' });
  wCard.append(h('p', { class: 'subh', text: 'The ten tickets, one by one' }));
  const tixHost = h('div'); wCard.append(tixHost);
  UI.note(wCard, '<b>What to take from it.</b> Rules cost almost nothing, because nobody labels anything by hand, but they are wrong sometimes: a rule reads words, not meaning ("Please do not refund me" is not a billing question). More keywords label more tickets, and also add more wrong votes and more ties. A tie and a ticket with no rule are not mistakes, they are <b>missing labels</b>. With only ten tickets one ticket moves the share right by 10 to 14 points, so do not read these percentages as a measure of how good rules are.');

  /* the rules editor (rebuilt only when a rule is added or deleted: typing must not lose the cursor) */
  const ruleInfo = [];
  function buildRules(focusIdx) {
    rulesHost.textContent = ''; ruleInfo.length = 0; let focusEl = null;
    S.rules.forEach((r, i) => {
      const inp = h('input', { type: 'text', value: r.text, 'aria-label': 'Keywords of rule ' + (i + 1) + ', separated by commas', placeholder: 'keywords, separated by commas', spellcheck: 'false', autocomplete: 'off', oninput() { r.text = inp.value; renderWeak(); } });
      const sel = h('select', { 'aria-label': 'Label that rule ' + (i + 1) + ' votes for', onchange() { r.label = sel.value; renderWeak(); } }, LABELS.map((l) => h('option', { value: l, text: l, selected: l === r.label })));
      const info = h('span', { class: 'wn-ri' }); ruleInfo.push(info);
      const del = h('button', { class: 'btn', type: 'button', text: 'Delete', 'aria-label': 'Delete rule ' + (i + 1), title: 'Delete this rule', onclick() { S.rules.splice(i, 1); buildRules(); renderWeak(); wbtn.add.focus(); } });
      rulesHost.append(h('div', { class: 'wn-rule' }, h('div', { class: 'wn-rh' }, h('b', { text: 'Rule ' + (i + 1) }), del), inp, h('div', { class: 'wn-rr' }, h('label', { class: 'wn-small' }, 'votes for ', sel), info)));
      if (i === focusIdx) focusEl = inp;
    });
    if (!S.rules.length) rulesHost.append(h('p', { class: 'note wn-small', text: 'No rules: nothing gets a label. Press "Add a rule" or "Reset to the deck rules".' }));
    wbtn.add.disabled = S.rules.length >= MAXRULES; wbtn.add.title = S.rules.length >= MAXRULES ? MAXRULES + ' rules at most' : 'A new empty rule (it votes for "other" until you change it)';
    if (focusEl) focusEl.focus();
  }
  function addRule() { if (S.rules.length >= MAXRULES) return; S.rules.push({ text: '', label: 'other' }); buildRules(S.rules.length - 1); renderWeak(); }
  function tryKeyword(kw) {
    let r = S.rules.find((q) => q.label === 'billing'); if (!r) { r = { text: '', label: 'billing' }; if (S.rules.length >= MAXRULES) return; S.rules.push(r); }
    if (!parseKeywords(r.text).some((k) => k.toLowerCase() === kw)) r.text = parseKeywords(r.text).concat([kw]).join(', ');
    buildRules(); renderWeak();
  }
  const describe = (row) => (row.status === 'label' ? row.majority + (row.correct ? ' (right)' : ' (wrong)') : row.status === 'tie' ? 'tie' : 'no rule');
  const tn = (l) => (l.length ? l.join(', ') : 'none');
  function renderWeak() {
    const res = weakNow(), T = res.totals, rows = res.rows;
    S.rules.forEach((r, i) => { const idx = []; rows.forEach((row, j) => { if (row.votes.some((v) => v.rule === 'Rule ' + (i + 1))) idx.push(j + 1); }); const none = !parseKeywords(r.text).length; ruleInfo[i].textContent = none ? 'No keywords: this rule never votes.' : idx.length ? 'Votes on ' + idx.length + ' ticket' + (idx.length > 1 ? 's' : '') + ': ' + idx.join(', ') : 'Matches no ticket.'; });
    wLeg.textContent = ''; UI.legend(wLeg, LABELS.map((l) => ({ label: l, color: lcol(l).color, shape: lcol(l).shape })));
    RW.set('lab', T.labelled + ' of ' + T.n + ' (' + Math.round(100 * T.labelled / T.n) + '%)'); RW.set('right', String(T.right), T.right ? 'good' : ''); RW.set('wrong', String(T.wrong), T.wrong ? 'bad' : ''); RW.set('tie', String(T.tie), T.tie ? 'warn' : ''); RW.set('none', String(T.none), T.none ? 'warn' : '');
    RW.set('prec', T.labelled ? SSL.pct(T.right / T.labelled, 1) + ' (' + T.right + ' of ' + T.labelled + ')' : 'n/a (no ticket has a label)');
    strip.textContent = ''; strip.setAttribute('aria-label', 'Result per ticket: ' + rows.map((r, i) => 'ticket ' + (i + 1) + ' ' + (r.status === 'label' ? (r.correct ? 'right' : 'wrong') : r.status === 'tie' ? 'tie' : 'no rule')).join(', '));
    rows.forEach((r, i) => { const g = r.status === 'label' ? (r.correct ? '✓' : '✗') : r.status === 'tie' ? '=' : '-', cl = r.status === 'label' ? 'st-label ' + (r.correct ? 'ok' : 'bad') : r.status === 'tie' ? 'st-tie' : 'st-none'; strip.append(h('span', { class: cl, title: 'Ticket ' + (i + 1) + ': ' + describe(r) }, (i + 1) + ' ' + g)); });
    const wrongL = rows.map((r, i) => (r.correct === false ? i + 1 : 0)).filter(Boolean), tieL = rows.map((r, i) => (r.status === 'tie' ? i + 1 : 0)).filter(Boolean), noneL = rows.map((r, i) => (r.status === 'none' ? i + 1 : 0)).filter(Boolean);
    const edited = JSON.stringify(S.rules) !== JSON.stringify(deckRules()), tk = (l) => 'ticket' + (l.length === 1 ? ' ' : 's ') + l.join(', ');
    let msg;
    if (T.labelled + T.tie === 0) msg = '<b>No rule votes on any ticket</b>, so no ticket has a label. Add a keyword to a rule.';
    else { msg = '<b>' + (edited ? 'Your rules label ' : 'The deck rules label ') + T.labelled + ' of ' + T.n + ' tickets.</b> ' + (T.labelled ? T.right + ' ' + (T.right === 1 ? 'is' : 'are') + ' right and ' + T.wrong + ' ' + (T.wrong === 1 ? 'is' : 'are') + ' wrong' + (wrongL.length ? ' (' + tk(wrongL) + ')' : '') + '. ' : '') + (tieL.length ? 'Tie: ' + tk(tieL) + '. ' : 'No ties. ') + (noneL.length ? 'No rule: ' + tk(noneL) + '.' : 'Every ticket has at least one vote.');
      if (T.labelled && T.wrong === 0) msg += ' <b>Every given label is right, but only ' + T.labelled + ' of ' + T.n + ' tickets have one</b>: precision is high, coverage is low.'; }
    if (edited) { const ch = rows.map((r, i) => (same(r, DECKRES.rows[i]) ? 0 : i + 1)).filter(Boolean); msg += ch.length ? ' <b>Compared with the deck rules, ' + ch.length + ' ticket' + (ch.length > 1 ? 's' : '') + ' changed:</b> ' + ch.map((i) => i + ' (' + describe(DECKRES.rows[i - 1]) + ' to ' + describe(rows[i - 1]) + ')').join('; ') + '.' : ' <b>No ticket changed.</b> A new keyword only changes a ticket that it matches and that does not already get that rule\'s vote.'; }
    wCall.innerHTML = msg;
    const trow = (nm, k, goodUp) => { const d = T[k] - DECKT[k]; return [{ text: nm, strong: true }, String(DECKT[k]), String(T[k]), { text: d === 0 ? '0' : (d > 0 ? '+' : '−') + Math.abs(d), cls: d === 0 ? '' : (goodUp ? d > 0 : d < 0) ? 'good' : 'bad' }]; };
    wTable.set(['Out of 10 tickets', 'Deck rules', 'Your rules', 'Change'], [trow('Tickets with a label', 'labelled', true), trow('Right', 'right', true), trow('Wrong', 'wrong', false), trow('Tie', 'tie', false), trow('No rule fired', 'none', false)]);
    tixHost.textContent = '';
    const ol = h('ol', { class: 'wn-tix' }); tixHost.append(ol);
    rows.forEach((r, i) => {
      const parts = pieces(r.text, r.votes, (name) => parseInt(String(name).slice(5), 10) - 1), line = h('div', { class: 'wn-tt' }, h('span', { class: 'wn-tn', text: (i + 1) + '.' }));
      parts.forEach((q) => { if (q.rule < 0) line.append(q.text); else { const lab = S.rules[q.rule] ? S.rules[q.rule].label : 'other', st = lcol(lab); line.append(h('mark', { class: 'wn-hit', style: { background: UI.alpha(st.color, 0.22), borderBottomColor: st.color }, title: 'Rule ' + (q.rule + 1) + ' matched this word and votes ' + lab }, q.text), h('sup', { class: 'wn-rn', text: String(q.rule + 1) })); } });
      const info = h('div', { class: 'wn-tr' });
      info.append(h('span', null, h('b', { text: 'VOTES ' }), r.votes.length ? r.votes.map((v, j) => h('span', { class: 'wn-chip', style: { marginRight: '8px' } }, 'R' + v.rule.slice(5) + ' "' + v.keyword + '" →', chip(v.label))) : 'none'));
      info.append(h('span', { class: 'wn-chip' }, h('b', { text: 'RESULT ' }), r.status === 'label' ? chip(r.majority) : h('span', { class: r.status === 'tie' ? 'st-tie' : 'st-none', text: r.status === 'tie' ? '= tie (' + Object.keys(r.counts).map((l) => l + ' ' + r.counts[l]).join(', ') + ')' : 'no rule fired' })));
      info.append(h('span', { class: 'wn-chip' }, h('b', { text: 'TRUE ' }), chip(r.truth)));
      info.append(h('span', { class: r.status !== 'label' ? 'st-none' : r.correct ? 'st-label ok' : 'st-label bad', text: r.status !== 'label' ? 'no label' : r.correct ? '✓ right' : '✗ wrong' }));
      if (!same(r, DECKRES.rows[i])) info.append(h('span', { class: 'wn-was', text: '(deck rules: ' + describe(DECKRES.rows[i]) + ')' }));
      ol.append(h('li', null, line, info));
    });
  }

  /* ===== NOISY LABELS ===== */
  const boxN = UI.predict(nCard, {
    title: 'Predict first',
    q: 'On the digits, <b>1 training label in 5 (20%) is flipped</b> to a wrong digit. A logistic regression and a random forest are trained on all 1,257 noisy images and tested on 540 images with clean labels. With clean labels they score 96.5% and 98.7%. Which model <b>loses more accuracy</b>?',
    options: ['Logistic regression loses more', 'Random forest loses more', 'About the same'], answer: 0, reveal: '',
    onReveal() { boxN.querySelector('.reveal').innerHTML = revealNoise(); },
  });
  function revealNoise() {
    const a = pinned(0), b = pinned(0.2), c = pinned(0.4);
    return '<b>Logistic regression loses more.</b> At 20% flipped it drops from ' + pc1(a.lr.mean) + ' to ' + pc1(b.lr.mean) + ' (' + ((a.lr.mean - b.lr.mean) * 100).toFixed(1) + ' points); the random forest drops from ' + pc1(a.rf.mean) + ' to ' + pc1(b.rf.mean) + ' (' + ((a.rf.mean - b.rf.mean) * 100).toFixed(1) + ' points). At 40% flipped: ' + pc1(c.lr.mean) + ' and ' + pc1(c.rf.mean) + '. Mean of 10 runs, class numbers. <b>On this data</b>; the toy below shows that the ranking of models is not a law. Move the slider.';
  }
  const nrow = h('div', { class: 'ctlrow' }); nCard.append(nrow);
  const shareS = UI.slider(nrow, { label: 'Share of the training labels that are flipped', min: 0, max: 40, step: 5, value: S.share * 100, fmt: (v) => Math.round(v) + '%', help: 'Each label is flipped with this chance (to another digit, or to the other class in the toy). The test labels stay clean. It drives both parts below.', onInput(v) { S.share = Math.round(v) / 100; renderNoise(); } });
  /* --- digits (pinned) --- */
  nCard.append(h('p', { class: 'subh', text: 'Real digits (class numbers)' }));
  UI.note(nCard, '<b>Real data</b>: scikit-learn\'s digits (8 by 8 pixels). Train on all 1,257 pool images, test on 540 images with clean labels. Each training label is flipped with the chosen chance to one of the 9 other digits, chosen at random. Logistic regression (C = 10) and a random forest (200 trees). <b>These are the class numbers: the mean of 10 runs</b> with 10 different noise draws (scikit-learn 1.9.1). The slider moves the line; the runs exist at 0, 10, 20, 30 and 40% only.');
  const dLeg = h('div'); nCard.append(dLeg);
  const dg = { host: h('div') }; nCard.append(dg.host); dg.plot = new UI.Plot(dg.host, { aspectFn: (w) => (w < 520 ? 1.3 : 1.9), margin: { l: 48, r: 14, t: 16, b: 42 }, label: 'Digits test accuracy against the share of flipped labels' });
  const dCall = UI.note(nCard, '', 'callout');
  const dTable = SSL.table(nCard, { caption: 'Digits test accuracy of logistic regression and random forest at 0, 10, 20, 30 and 40% flipped labels' });
  UI.note(nCard, '<b>Read with care.</b> The ± is the sd of the 10 runs (at 0% nothing is random, so it is 0). The flips here are <b>random</b> and do not depend on the image; real label mistakes are often systematic (people mix up the same two digits), and that is usually harder. One data set and one random forest setting: say "on this data".');
  /* --- the toy (fresh) --- */
  nCard.append(h('p', { class: 'subh', text: 'Live toy (a fresh run in your browser)' }));
  UI.note(nCard, '<b>TOY made by us</b>: two blobs of 100 points (feature 1 around −2 and +2, spread 1.2), so we know every true class. The same slider flips the labels of the 200 <b>training</b> points (class A becomes B and the other way round). The 800 test points are clean. <b>Dragging the slider only adds or removes flips</b>: the points stay the same.');
  const mSeg = UI.seg(nCard, { label: 'Show the boundary of', value: S.model, options: MODELS.map((m) => ({ value: m, label: MSHORT[m] })), onChange(v) { S.model = v; renderToy(); } });
  UI.check(nCard, { label: 'Mark the flipped labels (red cross)', value: true, help: 'The model does not know which labels are wrong: switch it off to see what the model sees.', onChange(v) { S.showFlip = v; renderToy(); } });
  const tbtn = UI.buttons(nCard, [{ id: 'new', label: 'New toy', title: 'New random points and new flips', onClick() { newToy(S.seed + 1); } }, { id: 'race', label: 'Measure on 100 new toys', title: 'A fresh run: 100 new toys at the chosen share, the three models, about 1 second', onClick() { startRace(); } }]);
  const tLeg = h('div'); nCard.append(tLeg);
  const sc = { host: h('div') }; nCard.append(sc.host); sc.plot = new UI.Plot(sc.host, { aspectFn: (w) => (w < 520 ? 1.3 : 1.7), margin: { l: 40, r: 12, t: 12, b: 38 }, label: 'Toy training points, labels flipped and the model boundary' });
  const tCall = UI.note(nCard, '', 'callout');
  const tTable = SSL.table(nCard, { caption: 'Test accuracy of three models on this toy with clean labels and with the chosen share of flipped labels' });
  const cv = { host: h('div') }; nCard.append(cv.host); cv.plot = new UI.Plot(cv.host, { aspectFn: (w) => (w < 520 ? 1.3 : 1.9), margin: { l: 48, r: 14, t: 16, b: 42 }, label: 'Toy test accuracy of three models against the share of flipped labels' });
  const cLeg = h('div'); nCard.append(cLeg);
  nCard.append(h('p', { class: 'subh', text: 'Is this toy typical? Measure on 100 new toys' }));
  const raceProg = h('div', { class: 'progwrap' }); nCard.append(raceProg); const prog = UI.progress(raceProg); raceProg.style.display = 'none';
  const raceTable = SSL.table(nCard, { caption: 'Test accuracy of three models on 100 new toys at the chosen share of flipped labels' });
  const raceNote = UI.note(nCard, 'Press <b>Measure on 100 new toys</b>. Each press uses 100 new toys at the share of the slider (a fresh run: the numbers change from press to press).');
  UI.note(nCard, '<b>Measured before (200 toys, seeds 0 to 199):</b> with clean labels the three models averaged 95.0%, 94.9% and 92.8%. At 20% flipped, logistic regression averaged 94.2% (lowest toy 90.8, highest 96.8), 15-NN 93.9% (88.1 to 96.5) and 1-NN 75.8% (69.0 to 81.4). At 40%, logistic regression averaged 86.9% but ranged from 53.5 to 96.1, 15-NN 75.0% (59.4 to 86.6) and 1-NN 58.7% (51.1 to 65.6).');
  UI.note(nCard, '<b>Models that copy and models that average.</b> A 1-nearest-neighbour model copies the label of the closest point, so every wrong label makes a small island of the wrong class around itself. 15-NN averages 15 labels and logistic regression fits one straight line, so a few wrong labels are outvoted. <b>This toy does not copy the digits ranking</b>: here logistic regression (3 weights) is the most robust, while on the digits (650 weights) it lost more than the random forest. A model with many weights has room to fit wrong labels (a likely reason, not tested here). So which model suffers most depends on the model and the data, not on a rule.');

  /* ----- toy logic ----- */
  const GX = { nx: 96, ny: 60, xlim: [-6.5, 6.5], ylim: [-3.8, 3.8] };
  GX.xs = Array.from({ length: GX.nx }, (_, i) => GX.xlim[0] + (i + 0.5) / GX.nx * (GX.xlim[1] - GX.xlim[0]));
  GX.ys = Array.from({ length: GX.ny }, (_, j) => GX.ylim[1] - (j + 0.5) / GX.ny * (GX.ylim[1] - GX.ylim[0]));
  GX.Q = []; for (let j = 0; j < GX.ny; j++) for (let i = 0; i < GX.nx; i++) GX.Q.push([GX.xs[i], GX.ys[j]]);
  function newToy(seed) {
    stopRace(); S.seed = seed; S.toy = makeToy(seed); S.cur = curves(S.toy); S.fits = {}; S.fields = {}; S.nl = noisyLabels(S.toy, S.share);
    let ok = 0; S.toy.Xte.forEach((q, i) => { if ((q[0] > 0 ? 1 : 0) === S.toy.test.y[i]) ok++; }); S.toy.best = ok / S.toy.Xte.length; renderToy();
  }
  const fitFor = (m) => { const key = m + '|' + S.share + '|' + S.seed; return S.fits[key] || (S.fits[key] = fit(m, S.toy.X, S.nl.y)); };
  function fieldFor(m) { const key = m + '|' + S.share + '|' + S.seed; return S.fields[key] || (S.fields[key] = fitFor(m).prob1(GX.Q)); }
  const shareIdx = () => Math.round(S.share / 0.05);

  /* ----- the race on many toys ----- */
  function stopRace() { if (S.race && S.race.job) S.race.job.stop(); S.race = null; raceProg.style.display = 'none'; tbtn.race.disabled = false; tbtn.race.textContent = 'Measure on 100 new toys'; }
  function startRace() {
    if (S.race) return; const N = 100, base = 1000 + 100 * S.raceRuns++, R = { share: S.share, i: 0, N, base, A: { lr: [], knn15: [], knn1: [] }, A0: { lr: [], knn15: [], knn1: [] } };
    S.race = R; raceProg.style.display = ''; prog.set(0); tbtn.race.disabled = true; tbtn.race.textContent = 'Measuring ...';
    R.job = UI.animate((ms) => { const t0 = performance.now(); do { const t = makeToy(R.base + R.i), r = accuracies(t, R.share), r0 = accuracies(t, 0); MODELS.forEach((m) => { R.A[m].push(r[m]); R.A0[m].push(r0[m]); }); R.i++; } while (R.i < R.N && performance.now() - t0 < ms); prog.set(R.i / R.N); return R.i < R.N; },
      () => {}, { budget: 20, done() { if (S.race !== R) return; S.raceDone = Object.assign(summariseRace(R.A, R.A0, R.share), { base: R.base }); S.race = null; raceProg.style.display = 'none'; tbtn.race.disabled = false; tbtn.race.textContent = 'Measure on 100 new toys'; renderRace(); } });
    R.job.start();
  }
  function renderRace() {
    const r = S.raceDone; if (!r) { raceTable.wrap.style.display = 'none'; return; } raceTable.wrap.style.display = '';
    const rows = MODELS.map((m) => [{ html: swHtml(m, MSHORT[m]), strong: true }, pc1(r.clean[m]), { text: pc1(r[m].mean) + ' ± ' + sd1(r[m].sd), cls: '' }, pc1(r[m].min) + ' to ' + pc1(r[m].max), { text: ((r[m].mean - r.clean[m]) * 100).toFixed(1).replace('-', '−') + ' points', cls: r.clean[m] - r[m].mean > 0.05 ? 'bad' : '' }]);
    raceTable.set(['Model', { text: 'Clean labels (mean)', title: 'the same 100 toys with no flipped labels' }, { text: 'At ' + Math.round(r.share * 100) + '% flipped: mean ± sd', title: 'sd = spread over the 100 toys' }, 'Lowest to highest toy', 'Change'], rows);
    raceNote.innerHTML = '<b>100 new toys at ' + Math.round(r.share * 100) + '% flipped (a fresh run).</b> ' + (r.share === 0 ? 'With clean labels the models differ little (1-NN is a little lower: it copies the natural overlap of the blobs). ' : 'Logistic regression beat 1-NN on ' + r.lrBeats1 + ' of ' + r.n + ' toys and 15-NN beat 1-NN on ' + r.knn15Beats1 + '. ') + (r.lrBelow60 ? 'On ' + r.lrBelow60 + ' toys logistic regression fell below 60%: with so many wrong labels a straight line can even point the wrong way. ' : '') + 'Press again for another 100 toys: the means move by a few tenths of a point, the lowest and highest toys move more.';
  }

  /* ----- drawing: the digits plot ----- */
  const NP = PIN_SHARES.map((s) => pinned(s)), XP = PIN_SHARES.map((s) => s * 100);
  dg.plot.draw = (p) => {
    const col = p.col, x = S.share * 100;
    p.xlim = [0, 40]; p.ylim = [0.82, 1]; p._layout();
    p.axes({ xlabel: 'training labels flipped (%)', ylabel: 'test accuracy', xticks: [0, 10, 20, 30, 40], yfmt: (v) => Math.round(v * 100) + '%' });
    p.clip(() => p.seg(x, p.vy[0], x, p.vy[1], { color: col.accent, w: 1.8, dash: [3, 3] }));
    ['lr', 'rf'].forEach((m) => { const c = mColor(m), up = XP.map((q, i) => [q, NP[i][m].mean + NP[i][m].sd]), dn = XP.map((q, i) => [q, NP[i][m].mean - NP[i][m].sd]).reverse(); p.clip(() => p.poly(up.concat(dn), { fill: c, alpha: 0.16 })); });
    ['rf', 'lr'].forEach((m) => { const c = mColor(m), pts = XP.map((q, i) => [q, NP[i][m].mean]); p.line(pts, { color: c, w: 2.6, dash: m === 'rf' ? [7, 4] : undefined }); pts.forEach((q) => p.dot(q[0], q[1], { shape: MSTY[m].shape, fill: c, r: 4.2 })); const k = Math.round(x / 10); if (Math.abs(x - 10 * k) < 1e-9) p.dot(XP[k], NP[k][m].mean, { shape: 'circle', fill: 'rgba(0,0,0,0)', stroke: c, r: 9, lw: 2.2 }); });
    p.setLabel('Digits test accuracy against the share of flipped training labels, mean of 10 runs. Logistic regression: ' + NP.map((q, i) => XP[i] + '% ' + pc1(q.lr.mean)).join(', ') + '. Random forest: ' + NP.map((q, i) => XP[i] + '% ' + pc1(q.rf.mean)).join(', ') + '.');
  };
  /* ----- drawing: the toy points ----- */
  sc.plot.draw = (p) => {
    const T = S.toy, nl = S.nl, col = p.col, m = S.model, vals = fieldFor(m);
    p.xlim = GX.xlim.slice(); p.ylim = GX.ylim.slice(); p._layout(); p.axes({ xlabel: 'feature 1', ylabel: 'feature 2' });
    const f = { nx: GX.nx, ny: GX.ny, vals, xs: GX.xs, ys: GX.ys };
    p.heat(f, (v) => { const c = UI.rgb(col.c[v > 0.5 ? 1 : 0]), q = Math.min(1, Math.abs(v - 0.5) * 2); return [c[0], c[1], c[2], Math.round(255 * 0.3 * (0.25 + 0.75 * q))]; }); p.contour(f, 0.5, { color: col.ink, w: 2.2 });
    const c = p.ctx; p.clip(() => {
      T.X.forEach((q, i) => { const st = UI.cls(nl.y[i]); UI.markerPath(c, st.shape, p.X(q[0]), p.Y(q[1]), 4.2); c.fillStyle = st.color; c.fill(); c.lineWidth = 1; c.strokeStyle = col.surface; c.stroke(); });
      if (S.showFlip) nl.flipped.forEach((i) => { const x = p.X(T.X[i][0]), y = p.Y(T.X[i][1]), r = 4.6; c.beginPath(); c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x + r, y - r); c.lineTo(x - r, y + r); c.lineWidth = 2.3; c.strokeStyle = col.bad || col.ink; c.stroke(); });
    });
    p.setLabel('Toy training points coloured by the label they carry, ' + nl.flipped.length + ' of ' + T.X.length + ' labels flipped. Solid line: the boundary of ' + MNAME[m] + '.');
  };
  /* ----- drawing: the toy accuracy curves ----- */
  cv.plot.draw = (p) => {
    const T = S.toy, col = p.col, C = S.cur, xs = SHARES.map((s) => s * 100);
    let lo = 1; MODELS.forEach((m) => C[m].forEach((v) => { lo = Math.min(lo, v); }));
    p.xlim = [0, 40]; p.ylim = [Math.max(0.3, Math.floor((lo - 0.03) * 20) / 20), 1]; p._layout();
    p.axes({ xlabel: 'training labels flipped (%)', ylabel: 'test accuracy', xticks: [0, 10, 20, 30, 40], yfmt: (v) => Math.round(v * 100) + '%' });
    p.clip(() => { p.seg(0, T.best, 40, T.best, { color: col.muted, w: 1.5, dash: [2, 4] }); p.seg(S.share * 100, p.vy[0], S.share * 100, p.vy[1], { color: col.accent, w: 1.8, dash: [3, 3] }); });
    p.text(40, T.best, 'best possible ' + pc1(T.best), { align: 'right', dy: -9, size: 12, color: col.ink2, halo: true });
    MODELS.slice().reverse().forEach((m) => { const c = mColor(m), pts = xs.map((x, i) => [x, C[m][i]]); p.line(pts, { color: c, w: m === S.model ? 3 : 1.8, dash: m === 'knn1' ? [7, 4] : m === 'knn15' ? [2, 3] : undefined }); pts.forEach((q) => p.dot(q[0], q[1], { shape: MSTY[m].shape, fill: c, r: m === S.model ? 4.4 : 3.2 })); const k = shareIdx(); p.dot(xs[k], C[m][k], { shape: 'circle', fill: 'rgba(0,0,0,0)', stroke: c, r: 9, lw: 2.2 }); });
    p.setLabel('Toy test accuracy against the share of flipped labels. At ' + Math.round(S.share * 100) + '%: ' + MODELS.map((m) => MSHORT[m] + ' ' + pc1(C[m][shareIdx()])).join(', ') + '.');
  };

  /* ----- rendering ----- */
  function drawLegends() {
    dLeg.textContent = ''; UI.legend(dLeg, [{ label: 'Logistic regression', color: mColor('lr'), shape: MSTY.lr.shape }, { label: 'Random forest', color: mColor('rf'), shape: MSTY.rf.shape }]);
    tLeg.textContent = ''; SSL.classLegend(tLeg, 2, ['class A (label given)', 'class B (label given)']);
    tLeg.lastElementChild.after(h('p', { class: 'note wn-small', style: { margin: '4px 4px 0' }, html: 'Each point carries the label shown by its colour AND shape. ' + (S.showFlip ? '<b>Red cross: the label was flipped</b> (it is wrong). ' : '') + 'Background: what the model predicts; solid line: its boundary. The model is trained on the 200 points and tested on 800 clean points that are not drawn.' }));
    cLeg.textContent = ''; UI.legend(cLeg, MODELS.map((m) => ({ label: MNAME[m], color: mColor(m), shape: MSTY[m].shape })).concat([{ label: 'best possible (the rule "feature 1 above 0")', color: col0().muted, shape: 'dash' }]));
  }
  function renderNoise() { S.nl = noisyLabels(S.toy, S.share); renderDigits(); renderToy(); }
  function renderDigits() {
    const x = S.share, pct = Math.round(x * 100), q = pinned(x), c0 = NP[0];
    drawLegends();
    if (q) dCall.innerHTML = '<b>At ' + pct + '% flipped (mean of 10 runs):</b> logistic regression ' + pc1(q.lr.mean) + ' (' + ((c0.lr.mean - q.lr.mean) * 100).toFixed(1) + ' points below its ' + pc1(c0.lr.mean) + ' with clean labels), random forest ' + pc1(q.rf.mean) + ' (' + ((c0.rf.mean - q.rf.mean) * 100).toFixed(1) + ' points below its ' + pc1(c0.rf.mean) + '). ' + (pct === 0 ? 'Clean labels: the starting point.' : 'Move the slider to see how fast each model falls.');
    else { const a = Math.floor(x * 10 + 1e-9) / 10, b = a + 0.1, qa = pinned(a), qb = pinned(b); dCall.innerHTML = '<b>No run was made at ' + pct + '%.</b> The class ran ' + Math.round(a * 100) + '% (logistic regression ' + pc1(qa.lr.mean) + ', random forest ' + pc1(qa.rf.mean) + ') and ' + Math.round(b * 100) + '% (' + pc1(qb.lr.mean) + ', ' + pc1(qb.rf.mean) + '). Use a multiple of 10 to read the pinned numbers; the toy below works at every step.'; }
    dTable.set(['Flipped', { text: 'Logistic regression', title: 'mean ± sd of 10 runs' }, { text: 'Random forest', title: 'mean ± sd of 10 runs' }, 'Points lost (LR / RF)'], PIN_SHARES.map((s, i) => { const r = NP[i]; return [{ text: Math.round(s * 100) + '%', strong: true }, pc1(r.lr.mean) + ' ± ' + sd1(r.lr.sd), pc1(r.rf.mean) + ' ± ' + sd1(r.rf.sd), i === 0 ? 'baseline' : ((c0.lr.mean - r.lr.mean) * 100).toFixed(1) + ' / ' + ((c0.rf.mean - r.rf.mean) * 100).toFixed(1)]; }), { highlight: q ? PIN_SHARES.findIndex((s) => Math.abs(s - x) < 1e-9) : undefined });
    dg.plot.redraw();
  }
  const lossTxt = (d) => (d >= 0.0005 ? 'lost ' + (d * 100).toFixed(1) + ' points' : d <= -0.0005 ? 'gained ' + (-d * 100).toFixed(1) + ' points (by chance)' : 'did not change');
  function renderToy() {
    const T = S.toy, nl = S.nl, k = shareIdx(), C = S.cur, pct = Math.round(S.share * 100);
    drawLegends();
    tCall.innerHTML = '<b>' + nl.flipped.length + ' of ' + T.X.length + ' training labels are flipped</b> (exactly ' + pct + '%, the points with the smallest random numbers). Test accuracy: ' + MODELS.map((m) => MSHORT[m] + ' <b>' + pc1(C[m][k]) + '</b>').join(', ') + '. ' + (pct === 0 ? 'Clean labels: all three models are close to the best possible ' + pc1(T.best) + '.' : 'Against clean labels, 1-NN ' + lossTxt(C.knn1[0] - C.knn1[k]) + ', 15-NN ' + lossTxt(C.knn15[0] - C.knn15[k]) + ' and logistic regression ' + lossTxt(C.lr[0] - C.lr[k]) + '. <b>This is one toy</b>; the measurement below shows the spread.');
    tTable.set(['Model', 'Clean labels', 'At ' + pct + '% flipped', 'Change'], MODELS.map((m) => { const d = (C[m][k] - C[m][0]) * 100; return [{ html: swHtml(m, MSHORT[m]), strong: true }, pc1(C[m][0]), { text: pc1(C[m][k]), strong: true }, { text: (d >= 0 ? '+' : '−') + Math.abs(d).toFixed(1) + ' points', cls: d < -5 ? 'bad' : '' }]; }), { highlight: MODELS.indexOf(S.model) });
    sc.plot.redraw(); cv.plot.redraw();
  }
  window.addEventListener('themechange', () => { renderWeak(); renderDigits(); renderToy(); renderRace(); });
  buildRules(); renderWeak(); newToy(TOY_SEED); renderDigits(); renderRace();
})();
