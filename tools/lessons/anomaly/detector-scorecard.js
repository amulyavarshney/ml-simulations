// Lesson for anomaly/detector-scorecard: compare detectors by kind of suspicious listing at an alert budget (precision, recall, AP, ROC AUC, kinds found), blind spots, averaging, features, and the settings sweeps (LOF k, nu and gamma, Isolation Forest seeds and max_samples).
module.exports = {
  idea: `A scorecard puts every detector in one table at the alert budget you can afford: precision, recall, and how many listings of each kind it found. No row leads every column, so you read the table by kind, and features and settings change the rows.`,
  why: `One number hides what a detector misses. On 10,000 synthetic listings with a budget of 100 alerts, LOF k = 75 has precision 1.00 but finds only 7 of 30 km typos, and the residual model finds all 45 baits but only 2 of 40 rollbacks. ROC AUC makes the Isolation Forest look strong (0.950) while 52 of its 100 alerts are genuine.`,
  analogy: `A security team has four jobs: guard the door, watch the cameras, check receipts, spot forged IDs. You test candidates on all four jobs and write the marks in a table. One candidate has the best overall mark but cannot spot forged IDs. Averaging everyone's marks into one team score can be worse than your best candidate alone, because weak marks pull it down. So you read the table job by job.`,
  vocab: [
    ['Alert budget k', 'How many listings the analysts can read in a day. Here 100, which is 1% of 10,000. A detector ranks all listings, and the top k become the alerts.'],
    ['Precision@k', 'The share of the top k that are suspicious: (k − genuine in the top k) ÷ k. Higher is better, up to 1.00. A random list has 0.015 here.'],
    ['Recall@k', 'Suspicious listings in the top k ÷ all 150 planted ones. With k = 100 even a perfect detector reaches only 100 ÷ 150 = 0.667.'],
    ['Average precision (AP)', 'Walk down the ranked list. At each suspicious listing, note the precision so far. Average these numbers. 1.0 means every suspicious listing comes first.'],
    ['ROC AUC', 'The chance that a random suspicious listing scores higher than a random genuine one. 0.5 is a coin flip. It looks at the whole ranking, so with few positives it can stay high while the top 100 is poor.'],
    ['Kinds found, blind spot', 'The count of each planted kind (bait, rollback, price typo, km typo) in the top k. A kind that a detector finds 10% or fewer of is its blind spot: a red cell on the page.'],
    ['Rank average', 'Replace each detector\'s scores by ranks (0 to 1), then average the ranks of several detectors. One way to combine detectors.'],
    ['Context features, raw columns', 'Context features (age, km per year, price as a share of the list price) say what a listing should look like for its age. Raw columns (age, log km, log price, log list price) do not.']],
  steps: [
    { h: 'Fix the budget first', p: `Compare detectors at one budget k, the number of alerts analysts can read. Here k = 100 of 10,000 listings. Only 150 listings are planted, so a perfect detector has precision 1.00 and recall 100 ÷ 150 = 0.667 at k = 100. At k = 150 precision and recall are the same number, and past 150 the best possible precision falls (150 ÷ k). Every row of the table is the top k of one detector.` },
    { h: 'Read by column, not only by row', p: `Look at the row "Best in column". At k = 100 precision is highest for the residual model and LOF k = 75 (1.00). Baits are found best by the residual model (45 of 45), rollbacks by the rank average (33 of 40), price typos by three rows (35 of 35), km typos by the residual model (18 of 30). Four different rows lead. No row leads every column.` },
    { h: 'Find the blind spots', p: `A kind cell is red when a detector finds 10% or fewer of that kind. The z-score, robust z and IQR rows find 0 baits and 0 rollbacks: both kinds look ordinary in every single column. Logs rescue rollbacks (19 of 40) but not baits (3 of 45). The Isolation Forest finds 2 of 45 baits. LOF k = 75 finds 7 of 30 km typos. The residual model finds 2 of 40 rollbacks.` },
    { h: 'Averaging can hurt', p: `The rank average of LOF k = 75, the Isolation Forest and the one-class SVM has precision 0.75, below LOF alone (1.00): 25 of its 100 alerts are genuine. It does find the most rollbacks (33 of 40), so it helps one kind. A weak detector pulls a strong one down. Average detectors only when each one is good at your budget.` },
    { h: 'ROC AUC flatters', p: `ROC AUC scores the whole ranking of 10,000 listings. The Isolation Forest has AUC 0.950, but only 48 of its top 100 are suspicious (precision 0.48, AP 0.318). A random list has precision 0.015. With 1.5% positives the analysts read only the top of the list, so judge a detector by precision@k at your budget.` },
    { h: 'Features decide what a detector can see', p: `Give the same three detectors the raw columns instead of the context features. LOF k = 75 stays at 1.00 and the one-class SVM goes from 0.86 to 0.82, but the Isolation Forest falls from 0.48 to 0.07: 77 of its 100 alerts are Luxury listings, a segment that is 8.0% of the table. The list-price column has five values, so the forest cuts the rare segment off first. Without that column it reaches 0.25 (mean of 5 seeds).` },
    { h: 'Settings change the row', p: `LOF k = 5, 20, 75 gives precision@100 0.19, 0.62, 1.00. Label-free rule: raise k until the top-100 lists of neighbouring k share at least 90 listings. 75 and 100 share 91, so pick 75. The one-class SVM gives 0.55, 0.62, 0.86, 0.96, 0.98 for nu 0.005 to 0.1. The Isolation Forest gives 0.38 to 0.50 over 10 seeds, and 0.052, 0.458, 0.778, 0.890 for 64, 256 (default), 1,024 and 10,000 points per tree.` },
    { h: 'What the table does not say', p: `The listings are synthetic and we planted the 150 suspicious ones, so the ranking holds for this table, these features and these kinds. On other data the order can change. In real life nobody gives you the kind: you get precision@k by reviewing the alerts, and recall needs a labelled random sample.` }],
  example: {
    title: 'reading the scorecard at k = 100',
    setup: 'Eight rows of the scorecard (context features, class run on the synthetic listings). Each row is the top 100 of 10,000 listings, and the five counts add up to 100. Work out precision and recall yourself, then find the leader of each kind.',
    table: { head: ['Detector', 'Precision@100', 'Bait (of 45)', 'Rollback (of 40)', 'Price typo (of 35)', 'Km typo (of 30)', 'Genuine'], rows: [
      ['z-score', '0.26', '0', '0', '12', '14', '74'],
      ['z-score on logs', '0.52', '3', '19', '22', '8', '48'],
      ['Price residual, robust z', '1.00', '45', '2', '35', '18', '0'],
      ['LOF k = 20', '0.62', '37', '2', '20', '3', '38'],
      ['LOF k = 75', '1.00', '28', '30', '35', '7', '0'],
      ['Isolation Forest', '0.48', '2', '27', '16', '3', '52'],
      ['One-class SVM', '0.86', '9', '25', '35', '17', '14'],
      ['Rank average', '0.75', '3', '33', '31', '8', '25']] },
    walk: [
      'Precision is (100 − genuine) ÷ 100. LOF k = 20: 100 − 38 = 62 suspicious, so precision 0.62. Recall is 62 ÷ 150 = 0.413.',
      'Check that a row adds to 100. LOF k = 75: 28 + 30 + 35 + 7 + 0 = 100. The Isolation Forest: 2 + 27 + 16 + 3 + 52 = 100, so 48 suspicious, precision 0.48 and recall 48 ÷ 150 = 0.320.',
      'Leader of each kind: bait, the residual model with 45; rollback, the rank average with 33 (LOF k = 75 has 30, the Isolation Forest 27); price typo, three rows tie at 35; km typo, the residual model with 18 (the SVM has 17, LOF k = 75 only 7).',
      'Red cells (10% or fewer of a kind): the z-score has 0 of 45 baits and 0 of 40 rollbacks. LOF k = 20 has 2 of 40 rollbacks and 3 of 30 km typos. The Isolation Forest has 2 of 45 baits and 3 of 30 km typos.',
      'The rank average: 3 + 33 + 31 + 8 = 75 suspicious, so precision 0.75 and recall 75 ÷ 150 = 0.500. That is below LOF k = 75 (1.00). Averaging only LOF k = 75 and the SVM (computed from the same class scores, not on the page) gives 0.94, so the weak Isolation Forest cost the most.',
      'Now give the Isolation Forest the raw columns: 0 + 3 + 2 + 2 = 7 suspicious and 93 genuine, so precision 0.07.'],
    result: 'No row is best in every column, and the best precision (1.00, shared by two rows) hides different blind spots: the residual model finds only 2 of 40 rollbacks, LOF k = 75 finds only 7 of 30 km typos. A statement you can defend: <i>"On this synthetic table I would start with LOF k = 75 (precision 1.00, 28 baits, 30 rollbacks, 35 price typos, 7 km typos in 100 alerts). I would watch km typos, which the residual model finds better (18 of 30), and I would not average LOF with the Isolation Forest, which gave 0.75. This ranking holds for these features and these planted kinds only."</i>' },
  read: [
    ['Slider "Alert budget k" and the buttons 25, 50, 100 (class), 150, 300', 'The number of alerts. Every row is the top k of one detector. The line under the table title says what a perfect list would score at this k.'],
    ['Switch "Features of LOF, Isolation Forest and one-class SVM"', 'Context features (the class run) or raw columns. Only the LOF k = 75, Isolation Forest, one-class SVM and rank average rows change. The other rows keep their own inputs.'],
    ['Table rows and grey group headings', 'Statistical baselines on raw columns, the same on logs, a model of the price given the context, then the model-based detectors. The small text under each name says what the detector sees.'],
    ['Columns Precision@k, Recall@k, AP, ROC AUC', 'Green is the best value in that column (ties are all green). In raw mode a small "context: 0.48" under a number is the value on the context features.'],
    ['Kind columns Bait, Rollback, Price typo, Km typo', 'How many listings of that kind are in the top k. Colour depth is the share of that kind found. Red: 10% or fewer. Amber: 25% or fewer. Underlined: the best row for that kind. In raw mode "was 28" is the old count.'],
    ['Column "Genuine, false alarms"', 'Genuine listings in the top k. Precision = (k − this number) ÷ k. Green when it is the smallest.'],
    ['Row "Best in column"', 'Which row leads each column, with its value. Several names mean a tie.'],
    ['Four notes under the table', 'Written from the numbers of the table: who leads, the blind spots, rank average against its best member, ROC AUC against precision. In raw mode a fifth note says what the Isolation Forest flags.'],
    ['Round buttons, panel "The selected detector" and the kinds bars', 'Choose one row. The panel gives its alerts, planted listings found, false alarms, precision and recall. The bars show each kind found out of its total.'],
    ['Scatter "Where the selected detector\'s alerts sit"', 'Grey dots are a sample of genuine listings (plus any genuine listing the detector flags). Coloured markers are all 150 planted listings. A ring is an alert. A marker with no ring is a miss.'],
    ['Card "Settings sweeps"', 'Four tabs: LOF k (with the overlap table and a threshold slider), one-class SVM nu and gamma, Isolation Forest seeds with the raw-column explanation, and Isolation Forest max_samples. They show class numbers, not fresh fits.']],
  experiments: [
    { do: 'Open the page and read the row "Best in column" and the blue note under the table.', see: 'Precision@100: the residual model and LOF k = 75 (1.00). Bait: the residual model (45 of 45). Rollback: the rank average (33 of 40). Price typo: the residual model, LOF k = 75 and the one-class SVM (35 of 35). Km typo: the residual model (18 of 30). The note says 4 different rows lead at least one of the five columns.', why: 'Each kind has a different best detector. A table with one column would hide this.' },
    { do: 'Press <i>Raw columns</i> under "Features of LOF, Isolation Forest and one-class SVM".', see: 'The Isolation Forest falls from 0.48 to 0.07 (93 genuine listings, 0 baits). LOF k = 75 stays at 1.00 (kinds 21, 34, 35, 10, 0). The one-class SVM goes from 0.86 to 0.82. The rank average falls from 0.75 to 0.49. LOF k = 20 shows dashes: the class run has no raw-column version. A new note says 77 of the forest\'s top 100 are Luxury listings, 8.0% of the table.', why: 'The raw columns include the list price, which has five values. The forest cuts the rare Luxury segment off first, so its alerts are mostly Luxury cars, not suspicious ones. The features decide what a detector can see.' },
    { do: 'Press the budget buttons 25, 50, 150 and 300 in turn (and back to 100).', see: 'LOF k = 75: precision 1.00 at 25 and at 50, 0.94 at 150, 0.50 at 300; recall 0.167, 0.333, 0.940, 0.993. At 150 every row has the same number for precision and recall (LOF k = 75: 0.94 and 0.940).', why: 'With 150 alerts and 150 planted listings, precision and recall are the same fraction. Past 150 the best possible precision falls below 1.00, because there are no more suspicious listings to add.' },
    { do: 'Click the round button of the Isolation Forest, look at the scatter and the bars, then do the same for LOF, k = 75.', see: 'Isolation Forest: 48 of 150 planted listings among its alerts, 52 false alarms; bars 2 of 45 baits, 27 of 40 rollbacks, 16 of 35 price typos, 3 of 30 km typos. LOF k = 75: 100 planted listings and 0 false alarms; bars 28, 30, 35 and 7.', why: 'The ring pattern shows where a detector looks. A coloured marker with no ring is a blind spot you can see: the forest leaves almost every bait (blue circle) unringed.' },
    { do: 'In "Settings sweeps" open <i>LOF: k</i>. Drag the k slider from 5 up to 75. Then move "Stop when two neighbouring k share at least" to 85 and to 95.', see: 'Precision@100 rises 0.19, 0.33, 0.62, 0.85, 0.98, 1.00. With the threshold at 90 the rule picks k = 75 (75 and 100 share 91). At 85 it picks k = 35 (35 and 50 share 85, precision 0.85). At 95 no pair qualifies: it says keep raising k beyond 200.', why: 'The overlap rule needs no labels, but its threshold is a judgement call. The overlaps do not rise in order: 50 and 75 share only 73.' },
    { do: 'Open <i>Isolation Forest: max_samples</i> and move the slider through 64, 256, 1,024 and 10,000. Then open <i>Isolation Forest: seeds and raw columns</i> and drag the seed slider.', see: 'Precision@100, mean of 5 seeds: 0.052, 0.458, 0.778, 0.890. The scorecard\'s forest (seed 0, 256 points) has 0.48. Over seeds 0 to 9: 0.38 to 0.50, mean 0.44 (seeds 2 and 5 give 0.38, seed 4 gives 0.50).', why: 'The class value 0.48 belongs to the default of 256 points per tree and to seed 0. A bigger subsample makes the forest competitive on this table, at the price of speed. It is still a result for this table and these features.' }],
  remember: [
    { tag: 'Picture', text: 'A table with one colour per kind. Read each column from top to bottom: a <b>red cell is a blind spot</b>, an underline is the best row for that kind.' },
    { tag: 'Formula in words', text: '<b>precision@k</b> = (k − genuine in the top k) ÷ k. <b>recall@k</b> = suspicious found ÷ 150. The ceiling is precision min(1, 150 ÷ k) and recall min(1, k ÷ 150).' },
    { tag: 'Rule of thumb', text: 'Fix the budget before you compare. Use precision@k at that budget for what the analysts read, and ROC AUC only for the whole ranking.' },
    { tag: 'Sanity check', text: 'The five kind counts in a row add up to k, and the genuine count equals k × (1 − precision). If not, you read the wrong row.' },
    { tag: 'Trick', text: 'Change one thing at a time (budget, features, a setting) and watch which cells move. The page prints the old value under the new one.' },
    { tag: 'Rule of thumb', text: 'Average detectors only if each one is good at your budget. A weak member pulls a strong one down: 0.75 against 1.00 here.' },
    { tag: 'Link to code', text: '<code>np.argsort(-s, kind="stable")[:k]</code> is the top k (ties by row number). <code>np.bincount(kind[top], minlength=4)</code> counts the kinds in it.' }],
  mistakes: [
    { wrong: '"LOF k = 75 has precision 1.00, so LOF is the best detector."', right: 'It is the best on this synthetic table, with these features and these planted kinds. It still finds only 7 of 30 km typos, and the residual model finds more baits (45 against 28). Other data can reorder the rows.' },
    { wrong: '"The Isolation Forest is a bad detector: it only gets 0.48."', right: '0.48 is one forest with the default 256 points per tree. With 1,024 points it averages 0.778, and on the raw columns its 0.07 comes mostly from the rare Luxury segment. It is a result for these features and settings, not a verdict on the method.' },
    { wrong: '"ROC AUC 0.950 means 95% of its alerts are suspicious."', right: 'AUC is about the whole ranking. The Isolation Forest has AUC 0.950 and only 48 suspicious listings in its top 100.' },
    { wrong: '"Averaging three detectors is safer than choosing one."', right: 'Here the rank average of LOF k = 75, Isolation Forest and one-class SVM has precision 0.75, below LOF alone (1.00). Averaging helps only when every member is good at your budget.' },
    { wrong: '"LOF only works when k is larger than the size of a group of anomalies."', right: 'The test did not support this. With k = 20 LOF still finds 37 of the 45 baits. Small k gives noisy densities (38 genuine listings in its top 100), which is a different problem.' }],
  code: [
    {
      title: 'Count the kinds in each detector\'s top list',
      py: `import numpy as np
from sklearn.neighbors import LocalOutlierFactor as LOF
from sklearn.ensemble import IsolationForest as IF
from sklearn.svm import OneClassSVM as OCSVM
rng = np.random.RandomState(0); n = 1500; age = rng.normal(size=n)
X = np.c_[age, -0.9 * age + 0.44 * rng.normal(size=n), rng.normal(size=n)]    # age, price share, km per year
kind = np.zeros(n, int); X[:20, 1] -= 1.6; kind[:20] = 1; X[20:40, 2] -= 2.4; kind[20:40] = 2; X[40:60, 1] += 5; kind[40:60] = 3
S = {"z-score": np.abs((X - X.mean(0)) / X.std(0)).max(1), "LOF k=75": -LOF(75).fit(X).negative_outlier_factor_,
     "Isolation Forest": -IF(random_state=0).fit(X).score_samples(X), "One-class SVM": -OCSVM(nu=0.04).fit(X).decision_function(X)}
for name, s in S.items():
    top = np.argsort(-s, kind="stable")[:60]                                  # the 60 alerts of one day
    print(f"{name:16s} precision {np.mean(kind[top] > 0):.2f}  bait {np.sum(kind[top] == 1)}, rollback {np.sum(kind[top] == 2)}, typo {np.sum(kind[top] == 3)}")`,
      out: `z-score          precision 0.52  bait 3, rollback 9, typo 19
LOF k=75         precision 0.62  bait 8, rollback 9, typo 20
Isolation Forest precision 0.48  bait 3, rollback 7, typo 19
One-class SVM    precision 0.47  bait 7, rollback 8, typo 13`,
      walk: [
        ['from sklearn.neighbors import LocalOutlierFactor as LOF', 'Imports a class under a short name. The same is done for IsolationForest (IF) and OneClassSVM (OCSVM).'],
        ['X = np.c_[age, -0.9 * age + 0.44 * rng.normal(size=n), rng.normal(size=n)]', 'Three columns side by side: age, price share and km per year. The −0.9 makes the price share fall with age, so an ordinary listing has a price that fits its age.'],
        ['X[:20, 1] -= 1.6; kind[:20] = 1', 'Plants 20 baits: the price share is 1.6 too low for the age. Rows 20 to 39 are rollbacks (km per year 2.4 too low) and rows 40 to 59 are typos (price share 5 too high, a loud kind). The array <code>kind</code> keeps the truth, and the detectors never see it.'],
        ['np.abs((X - X.mean(0)) / X.std(0)).max(1)', 'The z-score of every column, then the largest |z| of each row: the baseline of the class. <code>mean(0)</code> averages down the rows, one mean per column.'],
        ['-LOF(75).fit(X).negative_outlier_factor_', 'scikit-learn stores the negative LOF. The minus sign makes higher mean more anomalous, as on the page. The same is done with <code>-score_samples</code> and <code>-decision_function</code>.'],
        ['np.argsort(-s, kind="stable")[:60]', 'Row numbers from the highest score down, ties by row number. The first 60 are the alerts.'],
        ['np.sum(kind[top] == 1)', 'How many alerts are baits. Codes 2 and 3 give rollbacks and typos. The rest of the 60 are genuine.']],
      tip: 'In this toy LOF k = 75 leads or ties every kind, unlike the listings, where the residual model finds more baits and km typos. A toy shows how to read the table, not who wins.'
    },
    {
      title: 'The same forest on raw columns and on context features',
      py: `import numpy as np
from sklearn.ensemble import IsolationForest
rng = np.random.RandomState(1); n = 4000; seg = rng.choice(4, n, p=[0.5, 0.3, 0.17, 0.03]); lp = np.array([6.5, 10.5, 19.0, 38.0])[seg]
age = rng.randint(1, 13, n); km = age * rng.lognormal(np.log(12000), 0.35, n); price = lp * np.exp(-0.17 * age) * rng.lognormal(0, 0.12, n)
bait = np.arange(n) < 60; price[bait] *= 0.45                                  # 60 planted baits, 55% off
raw = np.c_[age, np.log(km), np.log(price), np.log(lp)]; ctx = np.c_[age, np.log(km / age), np.log(price / lp)]
for name, X in [("raw columns", raw), ("context features", ctx)]:
    s = -IsolationForest(random_state=0).fit(X).score_samples(X); top = np.argsort(-s, kind="stable")[:60]
    print(f"{name:16s} precision {bait[top].mean():.2f}  alerts in the rare segment {np.sum(seg[top] == 3)} of 60")`,
      out: `raw columns      precision 0.00  alerts in the rare segment 58 of 60
context features precision 0.33  alerts in the rare segment 1 of 60`,
      walk: [
        ['seg = rng.choice(4, n, p=[0.5, 0.3, 0.17, 0.03])', 'A segment for each listing. The last one is rare (3%, like Luxury, which is 8% of the real table). <code>lp</code> is its list price: only four different values.'],
        ['price = lp * np.exp(-0.17 * age) * rng.lognormal(0, 0.12, n)', 'A price that falls with age as a share of the list price, with noise. Then <code>price[bait] *= 0.45</code> puts 60 listings at 55% off.'],
        ['raw = np.c_[age, np.log(km), np.log(price), np.log(lp)]', 'The raw columns, with logs for the skewed ones. Here the list price is a column, so the rare segment is far away in that column.'],
        ['ctx = np.c_[age, np.log(km / age), np.log(price / lp)]', 'The context features: km per year and price as a share of the list price. Each is a ratio that says what is normal for this listing.'],
        ['IsolationForest(random_state=0).fit(X).score_samples(X)', 'Builds random trees of cuts and scores every row. <code>random_state=0</code> fixes the random cuts, so the output is the same each run.'],
        ['np.sum(seg[top] == 3)', 'How many alerts are in the rare segment: 58 of 60 on the raw columns, 1 on the context features.']],
      tip: 'On the raw columns the forest flags the rare segment, not the baits. This copies what happened on the listings (77 Luxury listings among 100 alerts). The context features still give only 0.33 here, so look at the next snippet too.'
    },
    {
      title: 'max_samples: how many rows each tree sees',
      py: `import numpy as np
from sklearn.ensemble import IsolationForest
rng = np.random.RandomState(1); n = 4000; seg = rng.choice(4, n, p=[0.5, 0.3, 0.17, 0.03]); lp = np.array([6.5, 10.5, 19.0, 38.0])[seg]
age = rng.randint(1, 13, n); km = age * rng.lognormal(np.log(12000), 0.35, n); price = lp * np.exp(-0.17 * age) * rng.lognormal(0, 0.12, n)
bait = np.arange(n) < 60; price[bait] *= 0.45; ctx = np.c_[age, np.log(km / age), np.log(price / lp)]
for m in (64, 256, 1024, 4000):
    p = [bait[np.argsort(-(-IsolationForest(max_samples=m, random_state=s).fit(ctx).score_samples(ctx)), kind="stable")[:60]].mean() for s in range(5)]
    print(f"max_samples {m:4d}  precision@60, mean of 5 seeds {np.mean(p):.2f}  (lowest {min(p):.2f}, highest {max(p):.2f})")`,
      out: `max_samples   64  precision@60, mean of 5 seeds 0.10  (lowest 0.03, highest 0.13)
max_samples  256  precision@60, mean of 5 seeds 0.34  (lowest 0.28, highest 0.37)
max_samples 1024  precision@60, mean of 5 seeds 0.46  (lowest 0.42, highest 0.50)
max_samples 4000  precision@60, mean of 5 seeds 0.45  (lowest 0.42, highest 0.48)`,
      walk: [
        ['max_samples=m', 'The number of rows drawn for each tree. scikit-learn uses 256 by default. A bigger sample costs more time and memory.'],
        ['for s in range(5)', 'Five seeds, because one forest is one random draw. <code>random_state=s</code> changes the random cuts.'],
        ['-(-IsolationForest(...).score_samples(ctx))', '<code>score_samples</code> is negative for anomalies, so the first minus gives "higher is more anomalous". The outer minus sign before <code>np.argsort</code> sorts from the highest score down.'],
        ['bait[...[:60]].mean()', '<code>bait</code> is True for the 60 planted listings, so the mean over the 60 alerts is precision@60.'],
        ['np.mean(p), min(p), max(p)', 'Report the mean and the range over seeds, not one number.']],
      tip: 'Same shape as the class numbers on the listings (0.052, 0.458, 0.778, 0.890 for 64, 256, 1,024 and 10,000): more rows per tree helps here, then it flattens. The exact numbers belong to each table.'
    }],
  check: [
    { q: 'The Isolation Forest has ROC AUC 0.950 on the 10,000 listings and precision@100 of 0.48. What does the pair tell you?', options: ['The whole ranking separates suspicious from genuine listings well, but only 48 of the top 100 are suspicious, so the analysts would still read 52 false alarms', 'Ninety-five percent of its alerts are correct, so 0.48 must be a typing mistake', 'It finds 48% of all suspicious listings and 95% of the genuine ones', 'ROC AUC and precision@100 always agree, so one of them was computed wrongly'], answer: 0, why: 'ROC AUC looks at the whole ranking. With only 1.5% suspicious listings, a high AUC can sit beside a mediocre top 100. The analysts read the top 100, so precision@100 is the number that counts.' },
    { q: 'LOF with k = 20 has 38 genuine listings in its top 100. How many of the 150 planted listings does it find, and what are its precision and recall?', options: ['62 found, precision 0.62, recall 0.413', '62 found, precision 0.62, recall 0.620', '38 found, precision 0.38, recall 0.253', '62 found, precision 0.413, recall 0.62'], answer: 0, why: '100 − 38 = 62 suspicious listings. Precision is 62 ÷ 100 = 0.62. Recall divides by all 150 planted listings: 62 ÷ 150 = 0.413.' },
    { q: 'You raise the budget from 100 to 150 and look at LOF k = 75, which now has 141 suspicious listings among its 150 alerts. What happens to precision and recall?', options: ['Precision falls from 1.00 to 0.94 and recall rises from 0.667 to 0.940, so the two are equal', 'Precision stays at 1.00 and recall rises to 1.00', 'Precision rises above 1.00 because there are more alerts', 'Both fall, because more alerts include more genuine listings'], answer: 0, why: 'Precision is 141 ÷ 150 = 0.94. Recall is 141 ÷ 150 = 0.940 too, because the number of alerts equals the number of planted listings (150). Recall rises because you find more of the 150.' }],
  teachback: { prompt: 'In two sentences, explain to an analyst lead why you would not pick a detector by its ROC AUC or by averaging three detectors.', model: 'ROC AUC scores the whole ranking, but the analysts read only the top 100, and the Isolation Forest has an AUC of 0.950 with only 48 suspicious listings among its 100 alerts. Averaging LOF, the forest and the SVM gave precision 0.75, below LOF alone at 1.00, so I compare detectors by precision at the budget and by which kinds each one finds (on this synthetic table, with these features).' },
  cheat: 'Scorecard: fix the budget k, then compare precision@k, recall@k (at most k ÷ 150), AP, ROC AUC and the kinds found. No row leads every column: the residual model misses rollbacks, LOF k = 75 misses km typos, the Isolation Forest misses baits. The rank average (0.75) is below LOF k = 75 (1.00). ROC AUC flatters. Features and settings change rows. Synthetic table only.'
};
