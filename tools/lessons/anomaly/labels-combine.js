// Lesson for anomaly/labels-combine: a supervised forest trained on a history with a hidden trick, an unsupervised detector, and a quota of the alert budget for the detector.
module.exports = {
  idea: 'A supervised model knows only the kinds of fraud that were <b>labelled</b> before. An unsupervised detector uses no labels, so it can flag a new kind. Give the detector a <b>quota</b> of the daily alerts, and count which kinds you find, not only the precision.',
  why: 'The forest looked excellent: 47 of its top 50 alerts were right. But 23 odometer rollbacks in its history were labelled genuine, because nobody had spotted them, so it catches 0 of this month\'s 17. Precision cannot show this, since every alert it gives is right. Without a quota for a detector, a new trick can run unseen. The listings are synthetic and the suspicious ones are planted by us.',
  analogy: 'A security guard trained only on the tricks that caught thieves last year. He is very good at them. A new thief uses a trick nobody has seen, and walks past him. A second guard with no list of tricks stops anything that looks odd: he catches the new thief, and stops a few honest people too. Give the second guard some of each day\'s checks.',
  vocab: [
    ['Supervised model', 'Learns from labelled examples. Here a random forest of 300 trees, trained on listings 1 to 5,000 with the labels the analysts gave them.'],
    ['Unsupervised detector', 'Uses no labels. LOF with k = 75 scores how much sparser a listing\'s neighbourhood is than the neighbourhoods of its nearest listings.'],
    ['Label', 'The verdict the analysts wrote for a listing in the past. A label can be wrong: a rollback that nobody spotted is labelled genuine.'],
    ['Quota', 'The number of the 50 alerts reserved for the detector. The rest come from the forest. The detector gives its best listings that the forest has not chosen already.'],
    ['Kinds found', 'How many alerts belong to each planted kind (bait price, odometer rollback, price typo, km typo). The models never see the kind; we use it to check them.'],
    ['Rank average', 'Give every listing the average of its rank percentile in the two lists and take the top 50. It is the other way to combine two lists.'],
    ['Label bias', 'Analysts label only what they read, and they read what a detector shows. So the labels you collect lean towards what the detector already finds.'],
    ['Best possible', 'This month has 75 suspicious listings and 50 alerts, so precision@50 can reach 1.00 but recall only 50 ÷ 75 = 0.667.']],
  steps: [
    { h: 'The setting', p: 'The history is listings 1 to 5,000. The analysts labelled 52 of them suspicious: 22 bait, 17 price typos, 13 km typos. They never spotted the <b>23 odometer rollbacks</b> (old cars with very few km), so those listings sit in the training data labelled genuine. This month brings listings 5,001 to 10,000, with 75 suspicious ones and 17 rollbacks among them. You can read 50 alerts.' },
    { h: 'The forest: very precise, blind to the new kind', p: 'A random forest learns from the history. Its top 50 this month: 15 bait, 17 price typos, 15 km typos and 3 genuine. Precision@50 is 47 ÷ 50 = <b>0.94</b> and recall is 47 ÷ 75 = 0.627. It catches <b>0 of the 17 rollbacks</b>: it ranks them from 100th to 2,154th of 5,000, because in its training data such listings were labelled genuine.' },
    { h: 'Precision hides the blind spot', p: 'Every alert the forest gives is a good one, so precision looks fine. Add the scores of LOF, Isolation Forest and one-class SVM to the forest as extra features and its precision is 1.00 (50 ÷ 50), but it still catches <b>0 rollbacks</b>: the training labels still say that rollbacks are genuine. A better score does not repair a wrong label. Count the kinds you find.' },
    { h: 'The detector has no labels', p: 'LOF with k = 75 scores each listing without looking at any label. Its top 50: 15 bait, 12 rollbacks, 18 price typos and 5 km typos. Precision is 1.00 and it catches <b>12 rollbacks</b>. It spends alerts on whatever is odd, so it finds only 5 km typos where the forest found 15. Neither list is better in everything: they find different kinds.' },
    { h: 'The quota: share the budget', p: 'Take 40 alerts from the forest, then the best 10 of LOF that are not already chosen. The result: 15 bait, <b>5 rollbacks</b>, 18 price typos, 12 km typos and 0 genuine. Precision is 1.00 and recall 0.667. Compared with the forest alone you gain 5 rollbacks and 1 price typo, and lose 3 km typos and 3 false alarms. With the one-class SVM as the detector: 0.98 and 3 rollbacks. With the Isolation Forest: 0.90 and 4.' },
    { h: 'Averaging ranks drowns the detector', p: 'The other way to combine is to average the two rank percentiles. For the forest and LOF it gives precision 1.00 and <b>0 rollbacks</b>. LOF ranks the 17 rollbacks between 19th and 57th, but the forest ranks them from 100th to 2,154th, so their average is middling and never reaches the top 50. A quota keeps the detector\'s best listings. An average dilutes them.' },
    { h: 'Labels lean towards what you show', p: 'Analysts label the alerts they read. A kind that no alert list ever showed gets no labels, so next month\'s forest will not know it either. With a quota, the rollbacks that LOF flags are read, and they can be labelled. The quota is how a new kind gets its first labels.' },
    { h: 'Be honest about the size of the result', p: 'This is one month of synthetic listings with 75 planted suspicious ones, so 5 or 12 rollbacks are what happened here, not constants. The forest and the detectors are scored on the same 5,000 listings. The detector scores come from a fit on all 10,000 listings, with no labels. The best possible precision@50 is 1.0 and the best recall is 50 ÷ 75 = 0.667.' }],
  example: {
    title: 'one month, 50 alerts, five ways to fill them',
    setup: 'This month has 75 suspicious listings (23 bait, 17 rollbacks, 18 price typos, 17 km typos) and a budget of 50 alerts. The counts come from the saved class scores (scikit-learn 1.9.1). The detector is LOF with k = 75.',
    table: { head: ['Recipe', 'Bait', 'Rollback', 'Price typo', 'Km typo', 'Genuine', 'Precision@50', 'Recall@50'], rows: [
      ['Forest alone (quota 0)', '15', '0', '17', '15', '3', '47 ÷ 50 = 0.94', '47 ÷ 75 = 0.627'],
      ['40 forest + 10 LOF (quota 10)', '15', '5', '18', '12', '0', '50 ÷ 50 = 1.00', '50 ÷ 75 = 0.667'],
      ['LOF alone (quota 50)', '15', '12', '18', '5', '0', '50 ÷ 50 = 1.00', '50 ÷ 75 = 0.667'],
      ['Average of the two ranks', '18', '0', '18', '14', '0', '50 ÷ 50 = 1.00', '50 ÷ 75 = 0.667'],
      ['Forest with the three scores as features', '19', '0', '17', '14', '0', '50 ÷ 50 = 1.00', '50 ÷ 75 = 0.667']] },
    walk: [
      'Forest alone: the hits are 15 + 0 + 17 + 15 = 47, so precision is 47 ÷ 50 = 0.94 and recall is 47 ÷ 75 = 0.627. Three alerts are genuine, and no rollback is found.',
      'Quota 10: the first 40 alerts are the forest\'s best. LOF adds its 10 best listings that are not among them. The hits are 15 + 5 + 18 + 12 = 50, so precision is 1.00. Five rollbacks appear.',
      'From the first row to the second, the kinds change by: rollbacks +5, price typos +1, km typos −3, genuine −3, bait 0. Ten places changed hands, and the net result is all gain in precision and recall.',
      'LOF alone: all 50 alerts from LOF give 12 rollbacks but only 5 km typos, where the forest had 15. Its precision is also 1.00.',
      'Average of the two ranks and forest with the scores as features: both have precision 1.00 and 0 rollbacks. So precision 1.00 does not tell the four recipes apart. Only the kinds do.'],
    result: 'Four recipes reach the best possible precision@50 (1.00) and recall@50 (0.667), yet they find 5, 12, 0 and 0 of the 17 rollbacks. Precision cannot tell them apart. The kinds can.' },
  read: [
    ['Card: The setup', 'The history (listings 1 to 5,000) with the labels the analysts gave, where the 23 rollbacks are labelled genuine (the orange number), and this month (listings 5,001 to 10,000) with the planted truth that the models never see.'],
    ['Four tiles in Your 50 alerts', 'Precision@50 and recall@50 (each with its best possible value), the rollbacks caught out of 17 (outlined in orange, because it is the point of the page), and the genuine listings among your 50 alerts.'],
    ['Bars under the tiles', 'For each planted kind, found out of the total among your 50 alerts. The grey bar is the share of the 50 that are genuine (false alarms).'],
    ['Blue note under the bars', 'What changed compared with the forest alone (quota 0): kinds gained and lost.'],
    ['Stacked columns: The 50 alerts, kind by kind', 'Each of the 51 columns is one quota, from 0 to 50, and shows its 50 alerts stacked by kind from the bottom: rollbacks (orange), bait (blue), price typos (green), km typos (amber) and genuine (grey, on top). The outlined column is your quota. Drag along the plot to move it.'],
    ['Table: Same 50 alerts, different recipes', 'The forest alone, your split, the detector alone, the average of the two ranks, and the other forest alone. A red cell is a kind (or the rollbacks) that the recipe misses completely. Green rollbacks mean 10 or more of the 17.'],
    ['Slider Quota', 'How many of the 50 alerts come from the detector. 0 is the forest alone and 50 is the detector alone.'],
    ['Selects Supervised model and Detector', 'The forest on the listing features (default) or the forest with the three anomaly scores added as features. The detector is LOF k=75 (default), the one-class SVM or the Isolation Forest.'],
    ['Readouts', 'Alerts from the forest and from the detector, precision@50, recall@50, rollbacks caught, false alarms and the best possible values, with the arithmetic written under them.'],
    ['Card: What to take from this', 'Five points, written with the numbers of the forest and the detector you have chosen.']],
  experiments: [
    { do: 'Press an answer in <b>Predict first</b>. Then press <b>0: forest alone</b>, <b>10</b> and <b>50: detector alone</b> (forest on the listing features, LOF k=75).', see: 'Quota 0: precision 0.94, 0 of 17 rollbacks, 3 genuine alerts. Quota 10: precision 1.00, 5 rollbacks, 0 genuine. Quota 50: precision 1.00, 12 rollbacks.', why: 'The forest never saw a rollback labelled suspicious, so it ranks them low. LOF used no labels and ranks them high because they are odd. Ten alerts from LOF are enough to catch five.' },
    { do: 'Drag <b>Quota</b> slowly from 0 to 12 and watch the tiles.', see: 'Rollbacks caught: 0 at quotas 0 to 2, 1 at quota 3, 2 at quotas 4 to 7, 3 at quota 8, 4 at quota 9, 5 at quota 10. Precision is 0.94 at quotas 0 and 1, 0.96 at quota 2, 0.98 at quotas 3 to 7 and 1.00 from quota 8.', why: 'The forest\'s weakest alerts are its last few: 3 genuine listings. The first LOF alerts push those out, so precision rises while the first rollbacks arrive.' },
    { do: 'Read the stacked columns from left to right.', see: 'The rollback band (orange) grows from 0 to 12, the km typo band (amber) shrinks from 15 to 5, and the genuine band (grey) is gone from quota 8. The bait band stays at 15 or 16 and the price typo band at 17 or 18.', why: 'The 50 places are fixed, so every rollback that enters pushes something out. LOF\'s top listings are rollbacks and price typos and bait, but not many km typos, so km typos are what leaves.' },
    { do: 'Set <b>Quota</b> to 10 and change <b>Detector</b> to the one-class SVM, then to the Isolation Forest. Then set the quota to 50 for each.', see: 'At quota 10: one-class SVM precision 0.98 and 3 rollbacks, Isolation Forest 0.90 and 4. At quota 50: one-class SVM 0.82 and 9, Isolation Forest 0.44 and 10.', why: 'A quota helps only as much as the detector\'s own top is precise. LOF alone has precision 1.00, so its quota costs nothing. The Isolation Forest alone has 0.44, so its quota brings 5 false alarms and lowers precision to 0.90.' },
    { do: 'Set <b>Supervised model</b> to <i>Random forest with the three anomaly scores added as features</i>, press <b>0: forest alone</b>, then <b>10</b>.', see: 'Quota 0: precision 1.00 and 0 rollbacks (19 bait, 17 price typos, 14 km typos). Quota 10 with LOF: precision 1.00 and 5 rollbacks.', why: 'The scores make the forest more precise, but its labels still say that rollbacks are genuine. Only the quota brings them in.' },
    { do: 'With the plain forest selected, read the row <i>Average of the two ranks</i> for each detector in turn.', see: 'LOF: precision 1.00 and 0 rollbacks. One-class SVM: 0.86 and 1. Isolation Forest: 0.66 and 5. At quota 10 the same detectors give 5, 3 and 4 rollbacks, with precision 1.00, 0.98 and 0.90.', why: 'An average gives a listing a high place only if it is high in both lists. A rollback is high in the detector and low in the forest, so it lands in the middle. The quota does not need the forest to agree.' }],
  remember: [
    { tag: 'Rule of thumb', text: '<b>Precision tells you that the alerts you read were right. It cannot tell you about the kinds you never read.</b> Always list the kinds found.' },
    { tag: 'Picture', text: 'Two guards share the day. One knows last year\'s tricks. The other watches for anything odd.' },
    { tag: 'Formula in words', text: '<b>Alerts = the top (50 − q) of the forest, plus the best q of the detector that are not already chosen.</b>' },
    { tag: 'Trick', text: 'Judge a quota by the detector\'s own precision. LOF alone is 1.00 here and the Isolation Forest alone is 0.44, so a quota of 10 costs nothing with LOF and costs precision with the Isolation Forest.' },
    { tag: 'Sanity check', text: 'After any change in the labels or the detector, count the alerts by kind. A kind at 0 for a model that has never seen it is the warning sign.' },
    { tag: 'Link to code', text: '<code>first = list(order(primary)[:a])</code>, then <code>[i for i in order(second) if i not in first][:b]</code>. The rank average is <code>(rank1 + rank2) / 2</code> with percentile ranks.' }],
  mistakes: [
    { wrong: '"Precision 1.00 means the alert list is perfect."', right: 'Four recipes here have precision 1.00 and recall 0.667, yet they find 5, 12, 0 and 0 of the 17 rollbacks. Look at the kinds.' },
    { wrong: '"Add the anomaly scores as features and the supervised model will find new kinds."', right: 'The forest with the three scores still catches 0 rollbacks. Its labels say they are genuine, and no feature can change a label.' },
    { wrong: '"Average the two rankings and you get the best of both."', right: 'The average of the forest and LOF ranks catches 0 rollbacks, where a quota of 10 catches 5 and LOF alone 12.' },
    { wrong: '"A quota always costs precision."', right: 'It depends on the detector\'s own precision. LOF at quota 10 raises precision from 0.94 to 1.00. The Isolation Forest lowers it to 0.90.' },
    { wrong: '"Next month\'s labels will fix the forest by themselves."', right: 'Labels come from the alerts the analysts read, so they lean towards what the detector already shows. Without a quota nobody reads a rollback alert, so nobody labels one.' }],
  code: [
    {
      title: 'The quota rule on eight listings',
      py: `import numpy as np

forest   = np.array([.90, .80, .70, .60, .05, .04, .03, .02])   # 8 listings: the forest likes listings 0 to 3
detector = np.array([.99, .20, .30, .25, .10, .15, .97, .98])   # the detector finds listings 0, 7 and 6 odd
rank = lambda s: np.argsort(-s, kind="stable")                   # listing numbers, highest score first
def quota(primary, second, a, b):
    first = [int(i) for i in rank(primary)[:a]]                  # a alerts from the first list
    return first + [int(i) for i in rank(second) if i not in first][:b]   # then the best b of the second list not yet chosen
print("quota 0:", quota(forest, detector, 4, 0))
print("quota 2:", quota(forest, detector, 2, 2))
print("quota 4:", quota(forest, detector, 0, 4))`,
      out: `quota 0: [0, 1, 2, 3]
quota 2: [0, 1, 7, 6]
quota 4: [0, 7, 6, 2]`,
      walk: [
        ['rank = lambda s: np.argsort(-s, kind="stable")', 'A short function that returns the listing numbers from the highest score to the lowest. The minus sign reverses the order, and <code>kind="stable"</code> breaks ties by listing number.'],
        ['first = [int(i) for i in rank(primary)[:a]]', 'The top <code>a</code> listings of the first list (the forest). <code>int(i)</code> turns numpy numbers into plain ones so the printout is clean.'],
        ['[int(i) for i in rank(second) if i not in first][:b]', 'Walk down the second list (the detector) from its best listing, skip any listing that is already in <code>first</code>, and keep the first <code>b</code> that remain.'],
        ['quota(forest, detector, 2, 2)', 'Two alerts from the forest (listings 0 and 1), then two from the detector. The detector\'s best, listing 0, is already chosen, so it takes listings 7 and 6.'],
        ['quota(forest, detector, 0, 4)', 'The detector alone: 0, 7, 6 and 2. With <code>a = 0</code> the first list adds nothing.']],
      tip: 'The two numbers always add up to the budget: a = budget − quota and b = quota. The page does exactly this with 50 alerts.'
    },
    {
      title: 'A toy month: a forest that never saw kind 2, and LOF',
      py: `import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
rng = np.random.default_rng(0)
def month():                     # 1,000 listings: 10 of kind 1 (far right), 10 of kind 2 (far left), the rest genuine
    x = rng.normal(0, 1, 1000); x[:10] += 6; x[10:20] -= 6; kind = np.r_[np.ones(10), np.full(10, 2), np.zeros(980)].astype(int)
    p = rng.permutation(1000); return x[p, None], kind[p]
(Xh, kh), (Xn, kn) = month(), month()                                  # the history, then this month
f = RandomForestClassifier(200, min_samples_leaf=3, random_state=0).fit(Xh, kh == 1).predict_proba(Xn)[:, 1]   # kind 2 is labelled genuine
d = -LocalOutlierFactor(n_neighbors=20).fit(Xn).negative_outlier_factor_                                       # no labels at all
rank = lambda s: np.argsort(-s, kind="stable")
for q in [0, 5, 10, 20]:                                               # 20 alerts: 20 - q from the forest, then the best q of LOF
    pick = [int(i) for i in rank(f)[:20 - q]]; pick += [int(i) for i in rank(d) if i not in pick][:q]
    print("quota", q, "kinds (genuine, 1, 2):", np.bincount(kn[pick], minlength=3).tolist())`,
      out: `quota 0 kinds (genuine, 1, 2): [10, 10, 0]
quota 5 kinds (genuine, 1, 2): [5, 10, 5]
quota 10 kinds (genuine, 1, 2): [0, 10, 10]
quota 20 kinds (genuine, 1, 2): [0, 10, 10]`,
      walk: [
        ['x[:10] += 6; x[10:20] -= 6', 'One feature. Ten listings are moved far to the right (kind 1) and ten far to the left (kind 2). The rest are ordinary. Rows are shuffled afterwards so the order does not help any model.'],
        ['.fit(Xh, kh == 1)', 'The forest is trained on the history with the label "is kind 1". Kind 2 is also in the history, but it is labelled 0 (genuine): nobody has spotted it yet.'],
        ['.predict_proba(Xn)[:, 1]', 'The forest\'s probability of "suspicious" for each listing of this month. Column 1 is the probability of the label True.'],
        ['-LocalOutlierFactor(n_neighbors=20).fit(Xn).negative_outlier_factor_', 'LOF sees only this month\'s features, no labels. scikit-learn stores the negative of LOF, so the minus gives "higher is more odd".'],
        ['for q in [0, 5, 10, 20]', 'The quota. With 20 alerts, <code>20 - q</code> come from the forest and q from LOF. Quota 0 is the forest alone, quota 20 is LOF alone.'],
        ['The output', 'Forest alone: all 10 of kind 1, none of kind 2, and 10 false alarms. Quota 5: five of kind 2 and five false alarms. Quota 10: both kinds found, no false alarm.']],
      tip: 'This is a toy with one feature and a clean gap, so the numbers are cleaner than on the page. The lesson carries over: the labels decide what the forest can find, and the quota lets the detector find the rest.'
    }],
  check: [
    { q: 'The forest has precision@50 of 0.94 this month. Why can it still miss a whole new kind of suspicious listing?', options: ['It learned from labels in which that kind was marked genuine, so it ranks it low', 'Precision@50 is measured on too few listings to be trusted', 'A random forest cannot rank listings by probability', 'A new kind is always rarer than 1% of the listings'], answer: 0, why: 'A supervised model learns what its labels say. In the history the 23 rollbacks were labelled genuine, so the forest ranks rollbacks from 100th to 2,154th and catches 0 of 17. Precision says nothing about the kinds that were never in its alerts.' },
    { q: 'This month has 75 suspicious listings and you read 50 alerts. All 50 alerts are suspicious. What are precision@50 and recall@50?', options: ['Precision 1.00 and recall 0.667', 'Precision 1.00 and recall 1.00', 'Precision 0.667 and recall 1.00', 'Precision 0.667 and recall 0.667'], answer: 0, why: 'Precision = 50 ÷ 50 = 1.00. Recall = 50 ÷ 75 = 0.667. With more suspicious listings than alerts, recall cannot reach 1, so 0.667 is the best possible.' },
    { q: 'You replace the quota of 10 from LOF by an average of the forest\'s and LOF\'s rank percentiles. What happens to the number of rollbacks found?', options: ['It falls to 0, because a rollback is high in LOF and low in the forest, so its average is middling', 'It rises above 12, because two lists agree more', 'It stays at 5, because the same listings are used', 'It rises to 17, because the average uses all the information'], answer: 0, why: 'LOF ranks the rollbacks 19th to 57th and the forest ranks them from 100th to 2,154th. The average rank of a rollback never reaches the top 50, so 0 are found. The quota keeps the detector\'s best listings and finds 5.' }],
  teachback: { prompt: 'In two sentences, explain to a friend why you reserve part of the alert budget for an unsupervised detector even when the supervised model has precision 0.94.', model: 'The supervised model knows only the kinds that were labelled before, so a new trick can get through while its precision on the old kinds stays high. A quota of 10 alerts for LOF caught 5 of this month\'s 17 rollbacks at no loss of precision, and it shows the analysts the new kind so that it can be labelled.' },
  cheat: 'Supervised models find kinds already labelled; detectors can flag new ones. Fill the budget with a quota: the top (50 − q) of the model, then the best q of the detector not already chosen. Here q = 10 gives precision 1.00 and 5 of 17 rollbacks (forest alone: 0). Count kinds, not only precision. Averaging ranks dilutes the detector. Labels lean towards what you show.'
};
