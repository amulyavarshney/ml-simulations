// Lesson for semi-supervised/ssl-scorecard: how to read a table of supervised, self-training and label-spreading results honestly: mean and sd over random draws, gain over the supervised model, the all-labels line, the settings, and the optimism of settings picked on the test set.
module.exports = {
  idea: 'A <b>scorecard</b> compares methods fairly: the same labelled images for every method, the mean and sd over many random draws, and the <b>gain</b> in points over the supervised model. Read the gain, the spread, and how the settings were chosen, not only the best number.',
  why: 'The labelled images are random, so one run can show +5 or −3 points by luck. A fair table gives the mean, the spread and the gain over the supervised model with the same labels. It also says how the settings were chosen: ours were picked after looking at the test set, so every gain here is optimistic.',
  analogy: 'You judge a bowler by his average over many matches and by how much it varies, not by one over. You compare him with the other bowler on the same pitches. And if a selector chose his best format after seeing all the scores, his average there looks better than it will be next season. Draws are matches, the supervised model is the other bowler, the selector is the test set.',
  vocab: [
    ['Draw', 'One random choice of which images are labelled, the same number per digit. The page uses 30 draws; the 540 test images are the same in every draw and are never used for fitting.'],
    ['Mean and sd', 'The average accuracy over the draws, and its standard deviation (the usual size of the draw-to-draw difference, dividing by the number of draws as numpy does). At 50 labels supervised is 85.9% with sd 2.5 points.'],
    ['Gain', 'A method\'s accuracy minus the supervised model\'s with the same labels, in points of accuracy (percentage points, not percent). Label spreading at 50 labels: 93.9% − 85.9% = +8.0.'],
    ['All-labels line', 'A logistic regression fitted on all 1,257 pool labels: 96.5%. A reference, not a ceiling: a different model can score above it.'],
    ['Better in n of N draws', 'A count that does not depend on the mean: at 50 labels both methods beat the supervised model in 30 of 30 draws.'],
    ['Optimism', 'A reported number that is better than you should expect on new data, because the settings were chosen after looking at the test set.'],
    ['k and alpha', 'Settings of label spreading. <b>k</b> is the number of neighbours <b>counting the image itself</b>, so k = 7 means 6 other images (scikit-learn). <b>alpha</b> is how much of its neighbours\' scores an image takes in each round.']],
  steps: [
    { h: 'The setting', p: 'The data are scikit-learn\'s digits: 1,797 images of 8 by 8 pixels. 1,257 form the pool and 540 the test set. A <b>draw</b> labels the same number of pool images for every digit, chosen at random: 5 per digit is 50 labels (4.0% of the pool). Three methods get the same labels: the supervised model alone, self-training (C = 10, threshold 0.80) and label spreading (kNN, k = 7, alpha 0.2).' },
    { h: 'One draw is not a result', p: 'Which 50 images are labelled is random, and it matters: the supervised model gets 85.9% on average, with an sd of <b>2.5 points</b> from draw to draw. So the table shows the mean of 30 draws and the sd. A difference smaller than the sd, from one draw, may be luck. On the 400-label row the sd is 0.7 to 1.0 points.' },
    { h: 'The gain: the same labels, the difference', p: 'For each draw, subtract the supervised accuracy from the method\'s accuracy, then average. At 50 labels: self-training 90.7% (+4.8), label spreading 93.9% (+8.0). Comparing with the same labels removes the luck of the draw from the comparison. Better in 30 of 30 draws, for both methods, is stronger evidence than the mean alone.' },
    { h: 'Fewer labels, bigger gain, but not for everyone', p: 'Label spreading gains +12.1 at 10 labels, +13.6 at 20, +9.3, +8.0, +5.7, +3.9 and +2.7 at 400. Unlabelled data helps most when labels are few. Self-training goes −4.1, +7.2, +6.0, +4.8, +2.3, +0.9, +0.5: with one image per digit its first model is weak. In a fresh run of this page\'s code only 62.4% of its pseudo-labels were right at 10 labels, against 93.6% at 50.' },
    { h: 'The all-labels line', p: 'A logistic regression on all 1,257 labels scores 96.5%. At 50 labels label spreading is 2.6 points below it, at 100 labels 0.7 below. At 200 and 400 labels it is <b>above</b> the line (97.0% and 97.9%). The line is a reference, not a ceiling: label spreading is a different model on the same images, so the comparison mixes the method with the model.' },
    { h: 'Compare the gain with the sd', p: 'At 400 labels self-training gains +0.5 points and its sd is 0.9: in one draw you could not tell it from nothing. Label spreading gains +2.7 with sd 0.7, so it is clearer. At 50 labels the gains are +4.8 and +8.0 against sds of 1.9 and 2.0. Always put the gain next to the sd.' },
    { h: 'Do the settings matter?', p: 'Seven label-spreading settings at 50 labels give means from 92.0% (k = 5 and k = 30) to 94.2% (k = 10): a 2.2-point range, all above the supervised 85.9%. The class setting (k = 7, alpha 0.2) gives 93.9%. A setting changes the gain by up to 2 points, so a gain of +2 is within what tuning moves.' },
    { h: 'Optimism: choosing after looking', p: 'We picked C = 10, threshold 0.80, k = 7 and alpha 0.2 after looking at sweeps on the test set. The class setting is not the best of the seven (k = 10 is 0.3 points higher), but we cannot say how much optimism is in it. A simulation: seven settings that are exactly equally good (true accuracy 0.900), each scored on 540 test images, and the best one kept, looks about 1.7 points better than it is.' }],
  example: {
    title: 'five draws at 50 labels: mean, sd, gain',
    setup: 'Digits, 50 labelled images (5 per digit), 540 test images. Five draws (numpy seeds 0 to 4). Supervised: logistic regression C = 10. Spreading: kNN k = 7, alpha 0.2. All numbers were printed by scikit-learn 1.9.1.',
    table: { head: ['Draw', 'Supervised: right of 540', 'Label spreading: right of 540', 'Gain in points'], rows: [
      ['0', '490', '514', '+4.44'],
      ['1', '462', '488', '+4.81'],
      ['2', '463', '521', '+10.74'],
      ['3', '433', '522', '+16.48'],
      ['4', '457', '515', '+10.74']] },
    walk: [
      'Mean of supervised: (490 + 462 + 463 + 433 + 457) ÷ 5 = 461 images, and 461 ÷ 540 = <b>85.4%</b>. Mean of label spreading: (514 + 488 + 521 + 522 + 515) ÷ 5 = 512, and 512 ÷ 540 = <b>94.8%</b>.',
      'Gain: each draw\'s difference ÷ 540. Draw 0: (514 − 490) ÷ 540 = 4.44 points. The mean of the five gains is 9.44 points, which is also 94.8% − 85.4%.',
      'Sd of supervised: the deviations from 461 are +29, +1, +2, −28, −4. Their squares are 841, 1, 4, 784, 16 and sum to 1,646; ÷ 5 = 329.2; the root is 18.1 images, which is 18.1 ÷ 540 = <b>3.4 points</b>. For label spreading: deviations +2, −24, +9, +10, +3; squares sum to 770; ÷ 5 = 154; root 12.4 images, <b>2.3 points</b>.',
      'Better in 5 of 5 draws. But the gain varies from 4.4 to 16.5 points between draws: draw 3 is unlucky for the supervised model (433 right), so a single draw can make the gain look twice as large.',
      'The page\'s 30 draws give 85.9%, 93.9% and +8.0. Five draws gave +9.4: a small sample moves the mean by more than a point. This is why the page uses 30 draws and shows the sd.'],
    result: 'Report the mean, the sd, the gain over the supervised model with the same labels, and how many draws it won. Five draws are not enough to quote a gain to a tenth of a point.' },
  read: [
    ['Slider Labelled images per digit and the buttons 10 labels to 400 labels', 'Seven stops: 1, 2, 3, 5, 10, 20 and 40 labelled images per digit (10 to 400 labels). The buttons jump to a stop; clicking a plot above a label count does too.'],
    ['Buttons Label-spreading settings: class setting, k = 5 to 30, alpha = 0.5, alpha = 0.8', 'Choose one of the seven label-spreading settings measured at 50 labels. It adds a row to the scorecard at 50 labels only. k counts the image itself (k = 7 means 6 other images).'],
    ['Table The scorecard: Test accuracy', 'Mean of 30 draws, with the sd under it. Marker and colour: blue circle supervised, orange triangle self-training, green square label spreading.'],
    ['Column Gain over supervised', 'The method minus the supervised model with the same labels, in points. Green is a gain, red a loss.'],
    ['Column Against the all-labels line', 'The method minus 96.5%. Green means above the line, which is possible: it is a reference, not a ceiling.'],
    ['Sentence under the table', 'In how many of 30 draws each method beat the supervised model (counted at 50 labels only), the gains, and the sd of label spreading, with a warning when the sd is larger than the gain.'],
    ['Plot Test accuracy against the number of labels', 'Lines are the mean of 30 draws; the band is one sd. The dashed horizontal line is the all-labels line. The vertical line and the large markers are your label count.'],
    ['Plot Gain over the supervised model', 'The gains of self-training and label spreading against the number of labels; the dotted line is zero. A point below it is a loss.'],
    ['Plot How much do the label-spreading settings matter?', 'Dot = mean at 50 labels, whisker = one sd, one row per setting. The blue dashed line is the supervised model, the grey dotted line the all-labels line. Click a row to select it.'],
    ['Table How good are the labels the two methods give to the pool?', 'At 50 labels: the share of the pool each method labels, and how many of those labels are right.'],
    ['Readouts', 'The numbers of the chosen label count and setting, including "Better than supervised in" and the all-labels line.']],
  experiments: [
    { do: 'Answer <b>Predict first</b>. Then press the button <b>10 labels</b> and read the table.', see: 'Supervised 63.8% (sd 7.5), self-training 59.7% (sd 9.6), label spreading 75.9% (sd 8.4). Gains: self-training −4.1 points, label spreading +12.1. The sentence under the table says self-training is below the supervised model and gives the fresh-run share of right pseudo-labels (62.4%).', why: 'With one labelled image per digit the first model is weak and learns from its own guesses. Label spreading uses the similarity graph of the images and has no first model. The sd of 7 to 10 points shows how much a single draw can mislead.' },
    { do: 'Press <b>20 labels</b>, then <b>50 labels</b>, then <b>400 labels</b>. At each stop read the three gains.', see: '20 labels: supervised 74.4%, self-training 81.5% (+7.2), label spreading 88.0% (+13.6). 50 labels: 85.9%, 90.7% (+4.8), 93.9% (+8.0), both better in 30 of 30 draws. 400 labels: 95.2%, 95.6% (+0.5), 97.9% (+2.7).', why: 'The gain of label spreading is largest at 20 labels and shrinks as labels are added: the supervised model needs the unlabelled images less and less. At 400 labels the self-training gain (+0.5) is smaller than its sd (0.9).' },
    { do: 'At 400 labels read the column <b>Against the all-labels line</b> and the sentence under the table.', see: 'Label spreading is +1.4 points above the all-labels line (97.9% against 96.5%); the supervised model is 1.3 below it and self-training 0.9 below. At 200 labels label spreading is +0.6 above (97.0%).', why: 'The all-labels line is a logistic regression on all 1,257 labels. Label spreading is a different model on the same images, so it can pass the line: the line is a reference, not a ceiling.' },
    { do: 'Press <b>50 labels</b>, then in <b>Label-spreading settings</b> press <b>k = 30</b>, then <b>k = 10</b>.', see: 'k = 30: 92.0% (sd 1.4), +6.1 points, 4.4 below the all-labels line. k = 10: 94.2%, +8.2 points, +0.3 above the class setting. The class setting is 93.9% (+8.0).', why: 'All seven settings beat the supervised 85.9% (they run from 92.0% to 94.2%), so the gain is not a fluke of one setting. But the choice moves the gain by up to 2.2 points, and the class setting was chosen after looking at the test set.' },
    { do: 'Click the <b>Test accuracy against the number of labels</b> plot just above the tick <b>100</b>, then above <b>200</b>.', see: 'The label count jumps to 100 and then to 200 and the readouts follow. At 100: 90.1% supervised, 92.4% self-training (+2.3), 95.8% label spreading (+5.7). At 200: 93.2%, 94.0% (+0.9), 97.0% (+3.9).', why: 'The plots are another way to set the slider. Look at the shape: both gains fall as labels grow, and the self-training line approaches the supervised line.' },
    { do: 'Read the table <b>How good are the labels the two methods give to the pool?</b> (it always shows 50 labels).', see: 'Self-training labels 88.6% of the 1,257 pool images and 93.7% of those labels are right. Label spreading labels all 1,207 unlabelled images and 91.4% are right.', why: 'Label spreading gives less accurate labels to more images, yet its test accuracy is higher (93.9% against 90.7%). Accuracy of the pseudo-labels is not the same as accuracy on new images.' }],
  remember: [
    { tag: 'Formula in words', text: '<b>Gain = method − supervised, same labels, in points.</b> Report it with the sd and the number of draws won.' },
    { tag: 'Rule of thumb', text: 'If the gain is smaller than the sd, one draw cannot show it. Use many draws, or do not claim it.' },
    { tag: 'Sanity check', text: 'The supervised row must be there with the same labels and the same model family. Without it a number like 93.9% means nothing.' },
    { tag: 'Rule of thumb', text: 'Settings picked after looking at the test set make every gain optimistic. Say so, or pick on a separate validation set.' },
    { tag: 'Picture', text: 'Unlabelled data is a bonus that shrinks as labels grow: +12.1 at 10 labels, +2.7 at 400 (label spreading).' },
    { tag: 'Link to code', text: '<code>LabelSpreading(kernel="knn", n_neighbors=7)</code>: the 7 includes the image itself, so each image has 6 real neighbours.' }],
  mistakes: [
    { wrong: '"Self-training helps most when labels are fewest."', right: 'At 10 labels self-training is 4.1 points worse than the supervised model, while label spreading gains 12.1. Self-training needs a first model good enough to label well.' },
    { wrong: '"A gain of +0.5 points is a result."', right: 'At 400 labels the self-training gain is +0.5 and its sd across draws is 0.9. One draw cannot tell it from zero.' },
    { wrong: '"Nothing can beat the all-labels line."', right: 'Label spreading at 200 and 400 labels scores 97.0% and 97.9% against 96.5%. The line is one model (logistic regression) on all labels.' },
    { wrong: '"The settings were chosen fairly, so the gains are what I will get."', right: 'We picked them after looking at sweeps on the test set. The gains are optimistic by an amount we cannot measure from this table.' },
    { wrong: '"k = 7 means seven other neighbours."', right: 'In scikit-learn k counts the image itself, so k = 7 gives 6 other images. Check the graph before you compare k with another library.' }],
  code: [
    {
      title: 'A small scorecard: three label counts, five draws each',
      py: `import numpy as np; from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import LabelSpreading
X, y = load_digits(return_X_y=True)
Xp, Xt, yp, yt = train_test_split(X / 16, y, test_size=0.3, stratify=y, random_state=12)
def draw(per, seed):                                              # \`per\` random labelled images per digit
    rng = np.random.default_rng(seed); lab = np.concatenate([rng.choice(np.where(yp == k)[0], per, replace=False) for k in range(10)]); part = np.full(len(yp), -1); part[lab] = yp[lab]
    return LogisticRegression(C=10, max_iter=3000).fit(Xp[lab], yp[lab]).score(Xt, yt), LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2).fit(Xp, part).score(Xt, yt)
for per in [1, 5, 20]:
    r = np.array([draw(per, s) for s in range(5)]); g = 100 * (r[:, 1] - r[:, 0])
    print(f"{10 * per:3d} labels: supervised {r[:, 0].mean():.3f} (sd {r[:, 0].std():.3f}), spreading {r[:, 1].mean():.3f} (sd {r[:, 1].std():.3f}), gain {g.mean():+.1f} points, better in {int((g > 0).sum())} of 5")`,
      out: ` 10 labels: supervised 0.616 (sd 0.079), spreading 0.778 (sd 0.083), gain +16.2 points, better in 5 of 5
 50 labels: supervised 0.854 (sd 0.034), spreading 0.948 (sd 0.023), gain +9.4 points, better in 5 of 5
200 labels: supervised 0.937 (sd 0.009), spreading 0.970 (sd 0.008), gain +3.3 points, better in 5 of 5`,
      walk: [
        ['train_test_split(X / 16, y, test_size=0.3, stratify=y, random_state=12)', 'The class split: 1,257 pool images and 540 test images. The test images are only ever scored, never fitted.'],
        ['def draw(per, seed):', 'One draw: label <code>per</code> random pool images of every digit, with a random generator that depends on <code>seed</code>, then fit both models on the same labels.'],
        ['part = np.full(len(yp), -1); part[lab] = yp[lab]', 'Label spreading takes the whole pool; −1 marks the images without a label.'],
        ['LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2)', 'The graph method of the page. <code>n_neighbors=7</code> counts the image itself. It uses all 1,257 images and the labels of the few.'],
        ['r = np.array([draw(per, s) for s in range(5)])', 'A 5 by 2 table: one row per draw, column 0 supervised accuracy, column 1 label spreading accuracy.'],
        ['g = 100 * (r[:, 1] - r[:, 0])', 'The gain per draw in points, with the same labels in both models. <code>g.mean()</code> is the gain; <code>(g &gt; 0).sum()</code> counts the draws won.'],
        ['r[:, 0].std()', 'The sd across draws, dividing by 5 (numpy\'s default), as the class numbers do. At 10 labels it is 0.079: 7.9 points.']],
      tip: 'Five draws, not 30, so the numbers differ from the page: at 50 labels +9.4 here and +8.0 on the page. At 10 labels you may see a RuntimeWarning: some images are reached by no label. Run with <code>python -W ignore</code> to hide it.'
    },
    {
      title: 'k counts the image itself',
      py: `from sklearn.datasets import load_digits
from sklearn.neighbors import NearestNeighbors
X = load_digits().data / 16
g = NearestNeighbors(n_neighbors=7).fit(X).kneighbors_graph(X)      # the graph LabelSpreading(kernel="knn", n_neighbors=7) starts from
print("neighbours listed per image:", int(g.sum(axis=1).min()), "to", int(g.sum(axis=1).max()))
print("share of images that list themselves:", (g.diagonal() == 1).mean())
g.setdiag(0); g.eliminate_zeros()                                  # LabelSpreading also zeroes the diagonal
print("real neighbours per image:", int(g.sum(axis=1).min()))`,
      out: `neighbours listed per image: 7 to 7
share of images that list themselves: 1.0
real neighbours per image: 6`,
      walk: [
        ['NearestNeighbors(n_neighbors=7).fit(X)', 'Prepares a search for the 7 nearest images of any query. The training images are the 1,797 digits.'],
        ['.kneighbors_graph(X)', 'Asks for the 7 nearest images of every image <b>in X itself</b>, and returns a sparse matrix with a 1 where image j is a neighbour of image i. Each image is its own nearest neighbour, at distance 0.'],
        ['g.sum(axis=1)', 'The row sums: how many neighbours each image lists. Always 7.'],
        ['(g.diagonal() == 1).mean()', 'The share of images that list themselves: 1.0, every one.'],
        ['g.setdiag(0); g.eliminate_zeros()', 'Remove the self-links, as scikit-learn\'s label spreading does when it builds the normalised graph. What is left is 6 other images per image.']],
      tip: 'When you compare "k = 7" with another library, check whether it counts the point itself. Here k = 7 means 6 real neighbours.'
    },
    {
      title: 'Why a best-of-seven setting looks too good',
      py: `import numpy as np
rng = np.random.default_rng(0)
n_test, true_acc, n_settings = 540, 0.90, 7                      # seven settings that are all exactly as good as each other
scores = rng.binomial(n_test, true_acc, size=(10_000, n_settings)) / n_test    # each setting scored once on 540 test images
best = scores.max(axis=1)                                        # you keep the best-looking setting
print(f"true accuracy of every setting: {true_acc:.3f}")
print(f"one setting, scored on the test set: {scores[:, 0].mean():.3f}")
print(f"best of {n_settings}, scored on the test set: {best.mean():.3f}  (optimism +{100 * (best.mean() - true_acc):.1f} points)")
print(f"sd of one score: {100 * scores[:, 0].std():.2f} points")`,
      out: `true accuracy of every setting: 0.900
one setting, scored on the test set: 0.900
best of 7, scored on the test set: 0.917  (optimism +1.7 points)
sd of one score: 1.28 points`,
      walk: [
        ['n_test, true_acc, n_settings = 540, 0.90, 7', 'A made-up world where every setting is truly 90% accurate. A test set of 540 images gives each a noisy score.'],
        ['rng.binomial(n_test, true_acc, size=(10_000, n_settings))', 'The number of test images each setting gets right: 540 coin flips with a 90% chance each. 10,000 repeats of the whole experiment, 7 settings each.'],
        ['best = scores.max(axis=1)', 'In every repeat keep the best of the seven scores, as if you looked at the test set and chose.'],
        ['The output', 'One setting scored on the test set averages 0.900, as it should. The best of seven averages 0.917: 1.7 points of luck, because the maximum of noisy numbers is above their mean. The sd of one score is 1.28 points.']],
      tip: 'This is a toy of statistics, not a measurement of the page. The page\'s settings are not equally good and share the same test images, so the real optimism is smaller, but the direction is the same and we cannot measure it from the table.'
    }],
  check: [
    { q: 'Why does the scorecard show the mean and sd of 30 draws instead of one run?', options: ['Which images are labelled is random and changes the accuracy; the mean and sd show the typical result and the spread', 'One run is always wrong', 'Thirty draws make the test set larger', 'The sd is needed to compute the gain'], answer: 0, why: 'The labelled images are a random sample. At 50 labels the supervised model varies by about 2.5 points between draws, so one run could be a lucky or an unlucky draw. The mean and sd summarise 30 of them.' },
    { q: 'At 50 labels the supervised model scores 85.9%, label spreading 93.9% and the all-labels line is 96.5%. What are the gain of label spreading and its gap to the line?', options: ['Gain +8.0 points, 2.6 points below the line', 'Gain +8.0 points, 2.6 points above the line', 'Gain +10.6 points, 2.6 points below the line', 'Gain +2.6 points, 8.0 points below the line'], answer: 0, why: 'Gain = 93.9 − 85.9 = 8.0 points. Gap to the line = 93.9 − 96.5 = −2.6, that is 2.6 points below it.' },
    { q: 'You try 20 settings of label spreading, score all 20 on the test set and report the best one. What should you expect on new images?', options: ['Slightly worse than the reported number, because the best of many noisy scores is optimistic', 'Exactly the reported number', 'Better than the reported number', 'The same as the supervised model'], answer: 0, why: 'The maximum of several noisy scores is above the true accuracy on average (seven equally good settings: +1.7 points in the toy). Choose settings on a validation split and look at the test set once.' }],
  teachback: { prompt: 'In two sentences, explain how to read a row of the scorecard and why the gains on the page are optimistic.', model: 'A row gives the mean accuracy over 30 random draws of the labelled images with its sd, and the gain is the method minus the supervised model with the same labels, so I compare the gain with the sd and with how many draws it won. The settings were picked after looking at the test set, so the real gain on new data is probably smaller.' },
  cheat: 'Scorecard: mean and sd over 30 draws, same labels for every method, gain = method − supervised in points, plus draws won. At 50 labels: 85.9, self-training 90.7 (+4.8), label spreading 93.9 (+8.0), all labels 96.5. Gains shrink with more labels; self-training loses at 10 (−4.1), spreading gains +12.1. Settings were picked on the test set, so gains are optimistic.'
};
