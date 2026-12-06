// Lesson for anomaly/alert-budget: precision@k and recall@k under an alert budget, the ceiling, why ROC AUC flatters when positives are rare, and how to estimate recall with few labels.
module.exports = {
  idea: 'An analyst can read only <b>k</b> alerts a day. <b>Precision@k</b> is the share of those k that are really suspicious. <b>Recall@k</b> is the share of all suspicious listings that you found. Judge a detector at the k you really have.',
  why: 'A detector ranks every listing, but a person reads only the top. A score over the whole ranking, such as ROC AUC, can look excellent while the top 100 is half genuine: two detectors here both have ROC AUC 0.950, yet their top 100 hold 48 and 86 suspicious listings. The listings are synthetic and the 150 suspicious ones are planted by us, so we know the truth.',
  analogy: 'A guard can open 100 of 10,000 parcels a day. A scanner ranks the parcels by how odd they look, and the guard opens from the top. Precision is the share of the opened parcels that held something bad. Recall is the share of all bad parcels that you caught. Open more parcels and you catch more bad ones, but more of the guard\'s time goes on good parcels.',
  vocab: [
    ['Alert budget (k)', 'How many listings the analysts can review: here 100 a day, which is 1% of 10,000. The top k listings of a detector are its alerts.'],
    ['Hit', 'A suspicious listing among the alerts. Hits can never be more than k, and never more than the 150 suspicious listings.'],
    ['Precision@k', 'Hits divided by k. "Of the k listings I read, how many were right?"'],
    ['Recall@k', 'Hits divided by all 150 suspicious listings. "Of all the suspicious ones, how many did I find?"'],
    ['Ceiling', 'The best any detector can do at this k: precision min(1, 150 ÷ k) and recall min(1, k ÷ 150). At k = 100 the best recall is 0.667.'],
    ['ROC AUC', 'The chance that a random suspicious listing scores higher than a random genuine one. It looks at the whole ranking, not at the top k.'],
    ['Average precision', 'Precision@k taken at each place where a suspicious listing appears, then averaged. It rewards putting suspicious listings early.'],
    ['Synthetic and planted', 'The listings are made up by us and we planted the 150 suspicious ones, so we know the truth. A real analyst learns the truth only by reading each alert.']],
  steps: [
    { h: 'The setting', p: 'You have 10,000 listings. 150 of them (1.5%) are suspicious, but you do not know which. A detector gives every listing a score, and you sort from the highest score down. The analysts can read 100 listings a day, so the first 100 of the list, the <b>top k</b> with k = 100, are the only ones anybody looks at. The listings are synthetic and the 150 are planted by us, so here we can check the answers.' },
    { h: 'Precision@k: how many of what you read were right', p: 'Count the <b>hits</b>, the suspicious listings among the k you read. <span class="eq">precision@k = hits ÷ k</span>. LOF with k = 75 puts 100 suspicious listings in its top 100: 100 ÷ 100 = 1.00. The Isolation Forest puts 48: 48 ÷ 100 = 0.48. A random list has 150 ÷ 10,000 = 0.015.' },
    { h: 'Recall@k: how many of the suspicious ones you found', p: '<span class="eq">recall@k = hits ÷ 150</span>. LOF: 100 ÷ 150 = 0.667. Isolation Forest: 48 ÷ 150 = 0.320. Recall needs the number 150, which in real life you do not have (step 7).' },
    { h: 'The ceiling: what a perfect detector would score', p: 'A perfect detector puts the 150 suspicious listings first. At k = 100 all 100 alerts are hits, so its precision is 1.00, but its recall is only 100 ÷ 150 = <b>0.667</b>: you cannot find more than you read. So LOF at 1.00 and 0.667 is full marks at k = 100. Compare with the ceiling before you call a number low.' },
    { h: 'Move k: precision falls, recall rises', p: 'A bigger k adds listings to the bottom of the list. Hits grow only when a new listing is suspicious, so hits ÷ 150 never falls, but hits ÷ k falls whenever the new listings are mostly genuine. At <b>k = 150</b> both fractions divide by 150, so precision equals recall: for LOF both are 141 ÷ 150 = 0.94. Past 150 even a perfect detector has precision 150 ÷ k.' },
    { h: 'Why ROC AUC is not enough', p: 'ROC AUC is the share of (suspicious, genuine) pairs that are in the right order. There are 150 × 9,850 = 1,477,500 pairs. The Isolation Forest has AUC 0.950, so about 74,500 pairs are wrong: only 5%, yet 52 genuine listings fill its top 100. The one-class SVM has the same AUC but 86 suspicious listings in its top 100. The analysts read the top k, so quote precision@k at your budget.' },
    { h: 'Recall needs a labelled random sample', p: 'Precision@k you get by having analysts read the alerts. Recall needs the total number of suspicious listings, so label a <b>random</b> sample of the listings. In a random sample of 2,000, 26 were suspicious and 20 of those were in LOF\'s top 100: estimated recall 20 ÷ 26 = <b>0.769</b>. With only 26 positives the exact 95% interval is wide: 0.564 to 0.910. The true recall is 0.667.' },
    { h: 'Which kinds does a detector find?', p: 'Precision hides what you find. At k = 100 robust z has precision 0.22 and finds no bait and no rollback: it finds only the loud kinds (11 price typos, 11 km typos). LOF finds all four kinds (28, 30, 35 and 7). The kinds are the planted truth, which no detector sees: in real life analysts learn them by reading alerts. Each detector has a blind spot, so look at the kinds as well as at precision.' }],
  example: {
    title: 'ten listings, four suspicious: precision and recall by hand',
    setup: 'A detector ranks ten listings. The truth in rank order (1 = suspicious, 0 = genuine) is 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, so four listings are suspicious. Every number below was checked in Python.',
    table: { head: ['k (listings read)', 'Hits in the top k', 'Precision@k = hits ÷ k', 'Recall@k = hits ÷ 4'], rows: [
      ['2', '2', '2 ÷ 2 = 1.000', '2 ÷ 4 = 0.500'],
      ['4', '3', '3 ÷ 4 = 0.750', '3 ÷ 4 = 0.750'],
      ['7', '4', '4 ÷ 7 = 0.571', '4 ÷ 4 = 1.000'],
      ['10', '4', '4 ÷ 10 = 0.400', '4 ÷ 4 = 1.000']] },
    walk: [
      'At k = 2 the first two listings are both suspicious: 2 hits. Precision is 2 ÷ 2 = 1.000. Recall is 2 ÷ 4 = 0.500, because two suspicious listings are still unread. Even a perfect detector would have recall 0.500 here: you cannot find more than you read.',
      'At k = 4 the number of listings read equals the number of suspicious ones. There are 3 hits, so precision 3 ÷ 4 and recall 3 ÷ 4 are the same number. This is the effect you see at k = 150 on the page.',
      'At k = 7 the fourth suspicious listing is read (it has rank 7). Recall reaches 1.000, and precision is 4 ÷ 7 = 0.571.',
      'At k = 10 you have read everything. Recall stays 1.000 and precision falls to 4 ÷ 10 = 0.400, the share of suspicious listings in the whole table.',
      'ROC AUC of this ranking is 0.833: 20 of the 24 (suspicious, genuine) pairs are in the right order. Average precision is 0.830: the average of the precisions at the four hits, (1 + 1 + 0.75 + 0.571) ÷ 4.'],
    result: 'As k grows, precision falls and recall rises, and the two meet when k equals the number of suspicious listings. A detector is judged at the k you can afford.' },
  read: [
    ['Table: Four detectors at your budget', 'One row per detector. The selected row (bold, blue outline) drives the readouts and the bars; click a row to select it. Each cell shows the value with the fraction it comes from below it. <b>Green</b> means as good as a perfect detector can be at this k.'],
    ['Columns Precision@k and Recall@k', 'Hits ÷ k and hits ÷ 150. At k = 150 the two fractions have the same denominator.'],
    ['Column Suspicious found', 'The hits: how many of the 150 suspicious listings are in the top k.'],
    ['Columns ROC AUC and Average precision', 'Computed on the whole ranking of 10,000 listings, so they never change when you move k.'],
    ['Last two rows of the table', 'A perfect detector (the ceiling) and a random list on average (precision 0.015, which is 150 ÷ 10,000).'],
    ['Plots: Precision@k and Recall@k as the budget grows', 'The x axis is the budget k. Each coloured line is one detector (colour and marker shape match the table). The dotted line is a perfect detector. The dashed vertical line is your k, the large marker is the selected detector, and the thin dotted vertical line is k = 150. Drag along a plot to move k.'],
    ['Table: Which kinds of suspicious listing does each detector find', 'How many of each planted kind the top k holds: bait price (45 in all), odometer rollback (40), price typo (35), km typo (30), and genuine listings (false alarms). A red 0 is a kind that detector misses completely; green is every listing of that kind found.'],
    ['Bars under that table', 'The same counts for the selected detector: found out of the total for each kind. The grey bar is the share of the list that is genuine.'],
    ['Card: ROC AUC and precision@k can disagree', 'Puts the Isolation Forest and the one-class SVM side by side at your k. The button selects the Isolation Forest at k = 100.'],
    ['Card: How would you know the recall in real life?', 'A fixed example. The blue dot is the recall estimated from a random labelled sample (0.769), the blue bar is its 95% interval (0.564 to 0.910), the orange diamond is the true recall (0.667, known only because we planted the listings).'],
    ['Slider Alert budget k and the buttons', 'k runs from 10 to 500. The buttons set k = 100 (the analysts\' day), 150 (the number of suspicious listings) and 300.'],
    ['Readouts', 'The numbers of the selected detector, with the arithmetic written out under them.']],
  experiments: [
    { do: 'Press an answer in <b>Predict first</b>. Then, with <i>LOF k=75</i> selected, drag <b>Alert budget k</b> from 100 to 300 (or press the <b>k = 100</b> and <b>k = 300</b> buttons).', see: 'LOF precision goes from 1.00 to 0.497 and recall from 0.667 to 0.993. For the one-class SVM precision goes 0.86 to 0.397 and recall 0.573 to 0.793, for the Isolation Forest 0.48 to 0.297 and 0.320 to 0.593, for robust z 0.22 to 0.103 and 0.147 to 0.207.', why: 'The 200 extra listings are mostly genuine, so precision falls. Hits can only grow, so recall rises. LOF already held 100 of the 150 at k = 100, so it gains only 49 more.' },
    { do: 'Press <b>k = 150</b> and read all four rows.', see: 'In every row precision and recall are the same number: LOF 0.94 and 0.940 (141 ÷ 150), the one-class SVM 0.653 (98 ÷ 150), the Isolation Forest 0.447 (67 ÷ 150), robust z 0.16 (24 ÷ 150). The blue note under the table says so.', why: 'Precision is hits ÷ k and recall is hits ÷ 150. When k = 150 the two divide by the same number.' },
    { do: 'Press <b>k = 100</b> and read the row <i>A perfect detector (the ceiling)</i> and the green cells. Then set <b>Alert budget k</b> to 10.', see: 'At k = 100 the ceiling is precision 1.00 and recall 0.667, and LOF has both (green). At k = 10 LOF, the one-class SVM and robust z all have precision 1.00 and recall 0.067 (10 ÷ 150). The Isolation Forest has 0.50 and 0.033.', why: 'With a tiny budget the most extreme listings are really odd, so most detectors look perfect on precision, and recall is small because you read few listings. The detectors separate as k grows: at k = 100 robust z has fallen to 0.22.' },
    { do: 'Set k = 100. Click each detector\'s row in turn and read the table of kinds and the bars.', see: 'Robust z finds 0 bait, 0 rollbacks, 11 price typos, 11 km typos and 78 genuine listings. LOF: 28, 30, 35, 7 and 0. Isolation Forest: 2, 27, 16, 3 and 52. One-class SVM: 9, 25, 35, 17 and 14.', why: 'Robust z checks one column at a time, and a bait price or a rollback is ordinary in every single column. The detectors that use the context features can see them. Every detector finds some kinds much better than others.' },
    { do: 'Press <b>Show the Isolation Forest at k = 100</b> and read the card <i>ROC AUC and precision@k can disagree</i>.', see: 'The Isolation Forest and the one-class SVM both have ROC AUC 0.950. At k = 100 their precision is 0.48 and 0.86, and their average precision is 0.318 and 0.715. A random list has ROC AUC 0.500 and precision 0.015.', why: 'ROC AUC looks at all 10,000 positions. Both detectors put most suspicious listings above most genuine ones, but the Isolation Forest also lets 52 genuine listings into its top 100. The analysts read only the top 100.' },
    { do: 'Drag along the recall plot to k = 500 and compare LOF with the dotted line.', see: 'LOF has 149 of the 150 suspicious listings: recall 0.993 against 1 for a perfect detector, and precision 0.298 against 0.30 (150 ÷ 500). The Isolation Forest has 103 hits: recall 0.687 and precision 0.206.', why: 'Past k = 150 even a perfect detector has precision 150 ÷ k. LOF sits almost on that ceiling, so it is nearly perfect. The Isolation Forest needs to read many more listings to find the same suspicious ones.' }],
  remember: [
    { tag: 'Formula in words', text: '<b>Precision: of what I read, how much was right. Recall: of what exists, how much did I find.</b> Same top k, two denominators: k and 150.' },
    { tag: 'Rule of thumb', text: 'Set k from the analysts\' day, not from the detector. Quote precision@k at that k, and put the ceiling next to every recall.' },
    { tag: 'Trick', text: 'When k equals the number of suspicious listings, precision and recall are the same number. If you see them equal, check whether k is 150.' },
    { tag: 'Sanity check', text: 'Compare with a random list: precision 0.015. Robust z at 0.22 is about 15 times better than random, and still wrong 78 times in 100.' },
    { tag: 'Picture', text: 'A guard opens parcels from the top of a ranked pile. Precision is how many opened parcels were bad. Recall is how many of all the bad parcels you opened.' },
    { tag: 'Link to code', text: '<code>top = np.argsort(-score, kind="stable")[:k]</code>, then <code>y[top].mean()</code> is precision@k and <code>y[top].sum() / y.sum()</code> is recall@k.' }],
  mistakes: [
    { wrong: '"A high ROC AUC means the top of the list is good."', right: 'The Isolation Forest has ROC AUC 0.950 and only 48 suspicious listings in its top 100. AUC looks at all 10,000 positions, and the analysts read 100.' },
    { wrong: '"Recall 0.667 at k = 100 is poor."', right: 'At k = 100 nobody can find more than 100 of the 150, so 0.667 is the ceiling. LOF reaches it. Compare with the ceiling first.' },
    { wrong: '"Precision and recall move together."', right: 'As k grows, precision falls and recall rises. At k = 300 LOF has precision 0.497 and recall 0.993.' },
    { wrong: '"I can compute recall from the alerts the analysts read."', right: 'Reading alerts gives precision. Recall needs the number of all suspicious listings, which needs a labelled random sample (26 suspicious in 2,000 here), and the estimate is wide: 0.564 to 0.910.' },
    { wrong: '"LOF is the best detector and the Isolation Forest is bad."', right: 'On this synthetic table, with these features and these planted kinds, LOF k=75 wins. LOF with scikit-learn\'s default k = 20 has precision@100 0.62, and the Isolation Forest gives 0.38 to 0.50 over ten seeds. Other data can reorder them.' }],
  code: [
    {
      title: 'Precision@k and recall@k of ten listings, by hand',
      py: `import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

y = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0])   # the truth of ten listings, already in the detector's rank order
for k in [2, 4, 7, 10]:
    hits = int(y[:k].sum())                      # suspicious listings among the first k
    print(f"k={k:2d} hits={hits} precision={hits / k:.3f} recall={hits / y.sum():.3f}")
score = np.arange(10, 0, -1)                     # a score that falls with the rank: 10, 9, ..., 1
print(f"ROC AUC {roc_auc_score(y, score):.3f}  average precision {average_precision_score(y, score):.3f}")`,
      out: `k= 2 hits=2 precision=1.000 recall=0.500
k= 4 hits=3 precision=0.750 recall=0.750
k= 7 hits=4 precision=0.571 recall=1.000
k=10 hits=4 precision=0.400 recall=1.000
ROC AUC 0.833  average precision 0.830`,
      walk: [
        ['y = np.array([1, 1, 0, 1, …])', 'The truth for ten listings. The order is the order of the detector\'s ranking, so <code>y[:k]</code> is exactly its top k. 1 means suspicious.'],
        ['hits = int(y[:k].sum())', 'Slicing <code>y[:k]</code> takes the first k entries. Adding 1s and 0s counts the suspicious ones. These are the hits.'],
        ['hits / k and hits / y.sum()', 'Precision divides by k, the listings you read. Recall divides by <code>y.sum()</code>, all suspicious listings (4). At k = 4 both are 3 ÷ 4.'],
        ['f"k={k:2d} … {…:.3f}"', 'An f-string. <code>:2d</code> pads the integer to width 2 so the columns line up, and <code>:.3f</code> prints three decimals.'],
        ['score = np.arange(10, 0, -1)', 'Any score that falls as the rank number grows. The metric functions only use the order of the scores, so this stands in for a real detector.'],
        ['roc_auc_score(y, score), average_precision_score(y, score)', 'Metrics over the whole ranking: AUC 0.833 (20 of 24 pairs in the right order) and average precision 0.830. They take the truth first and the score second.']],
      tip: 'In real code you get the order from the scores: <code>top = np.argsort(-score, kind="stable")[:k]</code>. The <code>kind="stable"</code> makes ties break by row number, so the same scores always give the same top k.'
    },
    {
      title: 'Two toy detectors with the same ROC AUC and different precision@100',
      py: `import numpy as np
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
n, p = 10_000, 150
y = np.r_[np.ones(p), np.zeros(n - p)]
a = np.where(y == 1, rng.normal(2.4, 1, n), rng.normal(0, 1, n))                       # every suspicious listing is a little odd
b = np.where(y == 1, np.where(rng.random(n) < 0.953, 8.0, -8.0), rng.normal(0, 1, n))  # most are very odd, a few look normal
for name, s in [("A: a little odd", a), ("B: very odd or hidden", b)]:
    top = np.argsort(-s, kind="stable")[:100]
    print(f"{name:22s} ROC AUC={roc_auc_score(y, s):.3f}  precision@100={y[top].mean():.2f}  recall@100={y[top].sum() / p:.3f}")`,
      out: `A: a little odd        ROC AUC=0.961  precision@100=0.65  recall@100=0.433
B: very odd or hidden  ROC AUC=0.960  precision@100=1.00  recall@100=0.667`,
      walk: [
        ['n, p = 10_000, 150', '10,000 toy listings and 150 suspicious ones, as on the page. The underscore in <code>10_000</code> is only for reading.'],
        ['y = np.r_[np.ones(p), np.zeros(n - p)]', 'The truth: 150 ones first, then 9,850 zeros. <code>np.r_</code> joins arrays end to end.'],
        ['a = np.where(y == 1, normal(2.4, 1), normal(0, 1))', 'Detector A: suspicious listings score about 2.4 higher than genuine ones, on average, with a lot of overlap. They are all a little odd.'],
        ['b = … np.where(rng.random(n) < 0.953, 8.0, -8.0)', 'Detector B: 95.3% of the suspicious listings get a very high score (8) and the rest a very low one (−8), so a few are invisible.'],
        ['top = np.argsort(-s, kind="stable")[:100]', 'The 100 highest scores. The minus sign sorts from the highest down.'],
        ['The output', 'The AUCs are the same to two decimals (0.961 and 0.960). A has precision 0.65 and B has 1.00. These are made-up scores, not the listings: they show that one AUC fits many rankings of the top.']],
      tip: 'Never compare detectors by AUC alone when positives are rare and the analysts read a fixed number of alerts. Compute precision@k at the real k.'
    },
    {
      title: 'Estimating recall from a random labelled sample',
      py: `import numpy as np
from scipy.stats import binomtest

ci = binomtest(20, 26).proportion_ci(confidence_level=0.95, method="exact")
print(f"class sample: estimate {20 / 26:.3f}, 95% interval {ci.low:.3f} to {ci.high:.3f}")
rng = np.random.default_rng(1)
y = np.zeros(10_000, int); y[:150] = 1                  # 150 suspicious listings; the detector's top 100 are listings 0 to 99
for s in range(4):
    idx = rng.choice(10_000, 2000, replace=False); pos = idx[y[idx] == 1]
    print(f"sample {s}: {len(pos)} suspicious, caught {int((pos < 100).sum())}, estimate {(pos < 100).mean():.3f}")`,
      out: `class sample: estimate 0.769, 95% interval 0.564 to 0.910
sample 0: 21 suspicious, caught 14, estimate 0.667
sample 1: 30 suspicious, caught 20, estimate 0.667
sample 2: 19 suspicious, caught 11, estimate 0.579
sample 3: 21 suspicious, caught 17, estimate 0.810`,
      walk: [
        ['binomtest(20, 26).proportion_ci(…, method="exact")', 'In the sample, 20 of the 26 suspicious listings were in the detector\'s top 100. This gives the exact (Clopper-Pearson) 95% interval for that share: 0.564 to 0.910, as on the page.'],
        ['y[:150] = 1', 'A toy table in which the first 150 listings are suspicious and the detector\'s top 100 are listings 0 to 99, so the true recall is 100 ÷ 150 = 0.667.'],
        ['idx = rng.choice(10_000, 2000, replace=False)', 'A random sample of 2,000 listings, with no listing twice. Random is the point: only a random sample gives an unbiased estimate of the recall.'],
        ['pos = idx[y[idx] == 1]', 'Keep the suspicious listings in the sample. In a real project the analysts label the whole sample, and these are the ones they mark.'],
        ['(pos < 100).mean()', 'The share of the sampled suspicious listings that are in the top 100: the estimated recall.'],
        ['The output', 'Four samples give four estimates: 0.579 to 0.810, around the true 0.667, because each sample holds only 19 to 30 suspicious listings.']],
      tip: 'The more rare the suspicious listings, the more labelled listings you need for a narrow interval. With 26 positives the interval is almost 0.35 wide.'
    }],
  check: [
    { q: 'A detector has ROC AUC 0.950 and precision@100 of 0.48. What can you say?', options: ['Its top 100 holds 48 suspicious listings, and the AUC alone does not tell you that', 'Its top 100 holds about 95 suspicious listings, because AUC is 0.950', 'Its precision@100 must be wrong, since AUC 0.950 means precision 0.95', 'It beats every detector with a lower ROC AUC at k = 100'], answer: 0, why: 'Precision@100 is hits ÷ 100 = 48 ÷ 100. ROC AUC looks at all 10,000 positions, so it cannot tell you what the top 100 holds. The one-class SVM has the same AUC 0.950 and 86 suspicious listings in its top 100.' },
    { q: 'There are 150 suspicious listings. At k = 150 a detector finds 120 of them. What are its precision@150 and recall@150?', options: ['Both 0.80', 'Precision 0.80 and recall 0.667', 'Precision 1.00 and recall 0.80', 'Precision 0.80 and recall 1.00'], answer: 0, why: 'Precision = 120 ÷ 150 = 0.80. Recall = 120 ÷ 150 = 0.80. When k equals the number of suspicious listings, both divide by 150.' },
    { q: 'The team grows and the analysts can now read 300 listings a day instead of 100. For a perfect detector, what happens to precision@k and recall@k?', options: ['Precision falls from 1.00 to 0.50 and recall rises from 0.667 to 1.00', 'Precision stays 1.00 and recall rises from 0.667 to 1.00', 'Both rise to 1.00', 'Both stay the same'], answer: 0, why: 'At k = 300 a perfect detector has all 150 suspicious listings and 150 genuine ones: precision 150 ÷ 300 = 0.50. Recall is 150 ÷ 150 = 1.00 (it was 100 ÷ 150 = 0.667 at k = 100).' }],
  teachback: { prompt: 'In two sentences, explain to a friend why you would quote precision@100 and not ROC AUC when analysts read 100 listings a day.', model: 'The analysts read only the top 100, and precision@100 counts how many of those 100 are really suspicious. ROC AUC scores the whole ranking of 10,000 listings, so two detectors with the same AUC of 0.950 can have 48 and 86 suspicious listings in their top 100.' },
  cheat: 'Precision@k = hits ÷ k. Recall@k = hits ÷ 150. A perfect detector at k = 100 has recall 100 ÷ 150 = 0.667: compare with that ceiling. Raising k lowers precision and raises recall, and they are equal at k = 150. ROC AUC looks at all 10,000 positions, so quote precision@k at your real budget. Recall needs a labelled random sample.'
};
