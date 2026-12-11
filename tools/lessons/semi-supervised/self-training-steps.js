// Lesson for semi-supervised/self-training-steps: self-training as a loop (fit, predict, keep the sure guesses, add, repeat), what the threshold and the base model's C change, and how it behaves on the digits.
module.exports = {
  idea: 'In <b>self-training</b> a model labels data for itself. Fit on the few labelled points, predict the unlabelled ones, keep the guesses the model is more than a <b>threshold</b> sure about as <b>pseudo-labels</b>, add them, and fit again. Stop when a round adds nothing.',
  why: 'Labels cost time and money; unlabelled data is cheap. Self-training is the simplest way to use it: no new model, only a loop. It also shows the risk early. A pseudo-label is a guess, and the model then learns from its own guesses. On the digits, 50 labels give 85.7% and self-training with the class settings gives 90.7%, but other settings lose accuracy.',
  analogy: 'A student has the answer key for 6 of 150 practice questions. She solves the rest and writes into a notebook only the answers she is more than 80% sure of. Then she studies from the notebook and solves the rest again. If the first notes are right she improves. If a wrong answer gets in, she studies from it. The notebook is the set of pseudo-labels.',
  vocab: [
    ['Labelled / unlabelled', 'A labelled point has its class from a person. An unlabelled point has only its features. On the toy 6 of 150 points are labelled; on the digits 50 of 1,257.'],
    ['Pseudo-label', 'A label the model gave itself. It is a guess, not a fact. The page shows it as a ring around the class marker, and a red cross when the page knows it is wrong.'],
    ['Confidence', 'The probability the model gives to its best class for a point. Two classes: the larger of P and 1 − P, so it is always at least 0.5.'],
    ['Threshold', 'The confidence a guess must beat to become a pseudo-label. The test is "strictly more than": 0.80 does not accept a point at exactly 0.80.'],
    ['Round', 'One pass of the loop: fit, predict the unlabelled points, keep the sure ones, add them. Pseudo-labels are never taken back in later rounds.'],
    ['Base model', 'The classifier that does the labelling: here a logistic regression. Its strength is <b>C</b>: a small C keeps probabilities near 0.5, a large C lets them go near 0 or 1.'],
    ['Stop', 'The loop ends when a round adds nothing, when every point has a label, or at a round limit (scikit-learn\'s default is 10).']],
  steps: [
    { h: 'The setting', p: 'The toy has 150 points in two groups, A and B. You label 6 of them by hand, 3 in each group. The other 144 have no label. The page also knows every true class, because we made the toy (<b>TOY made by us</b>), but the model never sees them. They are used only to count how many pseudo-labels are right.' },
    { h: 'Round 1: fit, predict, keep the sure ones', p: 'Fit a logistic regression on the 6 labelled points. For every unlabelled point it gives a probability for each class. Keep the points whose best class has probability <b>more than 0.80</b>. With C = 1 that is <b>102 of the 144</b>, and all 102 are right. They are the points far from the boundary. The 42 points near the boundary are not sure enough and stay unlabelled.' },
    { h: 'Round 2 and 3: the new labels move the model', p: 'Fit again on 6 + 102 labelled points. The boundary moves a little, and some points that were near it are now sure: <b>22</b> new pseudo-labels in round 2 (19 right, 3 wrong) and <b>2</b> in round 3 (1 right, 1 wrong). Round 4 adds <b>0</b>, so the loop stops. The count grows, then stalls: the points left are the ones the model is never sure about.' },
    { h: 'What the threshold does', p: 'A low threshold labels more and sooner, but more are wrong. At 0.50 every one of the 144 points gets a label in <b>one</b> round, and 11 are wrong (92.4% right). At 0.80: 126 labelled, 4 wrong (96.8% right). At 0.99 only 12 get a label, none wrong, and 132 points stay unlabelled. A higher threshold buys purer pseudo-labels with fewer of them.' },
    { h: 'What the base model does', p: 'The model must be sure before it can label, so its C matters. With C = 0.1 it labels 94 points and the model gets <b>worse</b>: 88.7% on all 150 points against 92.0% with the 6 labels alone. With C = 100 it labels 143 points, 10 wrong. A confident model labels more, and more of its labels are wrong. Choose C and the threshold together.' },
    { h: 'Why the toy accuracy does not move', p: 'On this toy self-training starts at 92.7% and ends at 92.7%, although it added 126 labels. The 6 labels already placed the boundary well, and the pseudo-labels are the points that boundary already classifies. Self-training adds labels, not information, unless the new labels move the boundary somewhere better. Count accuracy, not labels.' },
    { h: 'The digits', p: 'In the class run the labelled set is 5 images per digit (50 labels), C = 10, threshold 0.80 (scikit-learn 1.9.1). Round 1 labels 674 images, round 2 283 more, then 74, 28, 26, 16, 12, 3, 1 and 0. Of 1,257 pool images, 1,117 (88.9%) get a pseudo-label and 92.0% of those are right. Test accuracy goes from 85.7% to 90.7%.' },
    { h: 'How far to trust the gain', p: 'That +5.0 is one draw. Over 30 draws of 50 labels the mean is 85.9% to 90.7% (+4.8), better in 30 of 30. But we chose C = 10 and 0.80 after looking at test-set sweeps, so the gain is <b>optimistic</b>. With C = 1 the same threshold gives −7.9 points. The next page, confirmation bias, shows why.' }],
  example: {
    title: 'two rounds on six points, by calculator',
    setup: 'One feature x. Four labelled points: x = −2 and −1 are class 0, x = 1 and 2 are class 1. Six unlabelled points: x = −3, −1.5, −0.5, 0.2, 0.9, 2.5. Logistic regression with C = 1 and threshold 0.80. Every number was computed in Python (scikit-learn).',
    table: { head: ['x (unlabelled)', 'Round 1: P(class 1)', 'Best class and confidence', 'Pseudo-label?', 'Round 2: P(class 1)'], rows: [
      ['−3', '0.047', 'class 0, 0.953', 'yes: class 0', ''],
      ['−1.5', '0.181', 'class 0, 0.819', 'yes: class 0', ''],
      ['−0.5', '0.377', 'class 0, 0.623', 'no', '0.316 (class 0, 0.684)'],
      ['0.2', '0.550', 'class 1, 0.550', 'no', '0.516 (class 1, 0.516)'],
      ['0.9', '0.712', 'class 1, 0.712', 'no', '0.712 (class 1, 0.712)'],
      ['2.5', '0.925', 'class 1, 0.925', 'yes: class 1', '']] },
    walk: [
      'Round 1. The model fitted on the four labelled points is P(class 1) = 1 ÷ (1 + e<sup>−z</sup>) with z = 1.007·x + 0.000. For x = −3: z = −3.020, e<sup>3.020</sup> = 20.5, P = 1 ÷ 21.5 = 0.047. So the model says class 0 with confidence 1 − 0.047 = 0.953.',
      'The test "confidence above 0.80" means |z| above ln 4 = 1.386, that is |x| above 1.386 ÷ 1.007 = 1.377. So −3, −1.5 and 2.5 are kept (3 pseudo-labels) and −0.5, 0.2 and 0.9 are not.',
      'Round 2. Fit again on seven points (the four plus −3 and −1.5 as class 0 and 2.5 as class 1). Now z = 1.197·x − 0.174. The boundary (z = 0) moved from x = 0 to x = 0.145, because the new labels added two points to class 0 and one to class 1.',
      'For x = −0.5: z = −0.773, P(class 1) = 0.316, confidence 0.684. For x = 0.2: z = 0.065, confidence 0.516. For x = 0.9: z = 0.903, confidence 0.712. All three are below 0.80, so round 2 adds nothing and the loop stops.',
      'The three points in the middle never get a label. That is how the loop behaves: it labels what is already clear and leaves the hard points alone.'],
    result: 'Three pseudo-labels in one round, none in the next, and three points left unlabelled. The boundary moved because of the pseudo-labels, not because of any new human label.' },
  read: [
    ['Tab What to run: Toy: 2-D points / Class run: digits', 'The toy is the 150-point toy made by us. The class run is the digits: a replay of the class draw (scikit-learn numbers) and a button to run it live.'],
    ['Slider Confidence threshold (0.50 to 0.99)', 'A point gets a pseudo-label only if the best class has a probability above this. Changing it starts the run again from round 0.'],
    ['Buttons Base model C (0.1, 1, 10, 100)', 'The strength of the logistic regression. Changing it also starts the run again.'],
    ['Buttons Step, Run to the end, Reset, New toy, Slide 8 setting', 'One round, all rounds with a pause between them, back to round 0, a fresh toy of the same recipe (3 new labels per group), and the deck toy with C = 10 and threshold 0.90.'],
    ['Star with a dark outline', 'A point labelled by hand. The class shows in the colour and the small shape inside.'],
    ['Class marker with a ring', 'A pseudo-label. A red cross on it means the label is wrong (the page knows the truth, the model does not). A yellow halo marks the points added in the latest round.'],
    ['Small dot, in the colour of the current guess', 'An unlabelled point. Colour and shape show the class the model would give it now, but nobody has committed to it.'],
    ['Dashed line and the two dotted lines', 'The dashed line is the model\'s boundary (probability 0.5). The dotted lines are where the probability equals the threshold and 1 minus the threshold: a point outside them is sure enough to get a pseudo-label.'],
    ['Table Round by round', 'Per round: new pseudo-labels (and how many in A and B), how many right and wrong, the total so far, the share of those that are right, and the accuracy of the model on all 150 points.'],
    ['Readouts: the toy', 'Round, labelled by hand, pseudo-labelled so far (right and wrong), still unlabelled, pseudo-label accuracy, model accuracy and the supervised accuracy with the 6 labels alone.'],
    ['Class run: Pseudo-labels per digit so far, Images that got a pseudo-label in this round, curve', 'Bars of pseudo-labels by the digit the model gave, out of the images of that digit in the pool; the digit images of the round (red = wrong); test accuracy after each round.'],
    ['Button Run it live with these settings', 'A fresh run on the same 50 images with the slider and C you have set. It takes about a second. The result says "fresh run": it can differ from the class numbers by tenths of a point.']],
  experiments: [
    { do: 'Answer <b>Predict first</b>. With the toy at its defaults (C = 1, threshold 0.80) press <b>Step</b> four times and watch the table.', see: 'Round 1 adds 102 pseudo-labels (all right), round 2 adds 22 (19 right, 3 wrong), round 3 adds 2 (1 right, 1 wrong), round 4 adds 0 and the page says it stopped because a round added nothing. In all 126 pseudo-labels, 4 wrong (96.8% right). Model accuracy stays 92.7%.', why: 'Round 1 takes the points far from the boundary. The new labels move the boundary a little, so a few more points become sure, then none. The accuracy does not change because the 6 labels already placed the boundary well.' },
    { do: 'Set the slider <b>Confidence threshold</b> to 0.50 and press <b>Run to the end</b>. Then set it to 0.99 and run again.', see: 'At 0.50 the run takes one round: 144 pseudo-labels, 133 right and 11 wrong (92.4%), every point labelled. At 0.99 it takes four rounds (7, 3, 2, 0): 12 pseudo-labels, none wrong, 132 points still unlabelled.', why: 'At 0.50 the model labels everything it can guess, including the points near the boundary, and some guesses are wrong. At 0.99 only points almost on top of the labelled ones pass, so little is added.' },
    { do: 'Set the threshold back to 0.80. Press the C button <b>0.1</b> and <b>Run to the end</b>. Then <b>100</b> and run again.', see: 'With C = 0.1: 94 pseudo-labels (90 right, 4 wrong), run ends in round 8, and the model accuracy is 88.7% against 92.0% for the supervised model. With C = 100: 143 pseudo-labels (133 right, 10 wrong), accuracy 92.7%.', why: 'A small C keeps the model unsure and the boundary soft, so it labels fewer points and the boundary it learns from them is worse. A large C is confident everywhere, so it labels almost all of them, wrong ones included.' },
    { do: 'Press <b>Slide 8 setting</b> and then <b>Run to the end</b>.', see: 'C = 10 and threshold 0.90 on the deck toy. Rounds add 113, 12, 1, 1, 1 and 0: 128 pseudo-labels (123 right, 5 wrong), 134 points labelled with the 6 by hand. Slide 8 shows 119 and 131 labelled after rounds 1 and 2, as here.', why: 'The page fits the logistic regression exactly. scikit-learn stops its optimiser early, so after round 4 the counts differ by one (132 on the slide, 133 here; the hint under the buttons shows both).' },
    { do: 'Choose the tab <b>Class run: digits</b> and press <b>Step</b> three times. Then press <b>Run to the end</b>.', see: 'Round 1: 674 pseudo-labels (663 right, 11 wrong), test accuracy 86.5%. Round 2: 957 in all, 89.6%. Round 3: 1,031 in all, 90.7%. At the end of 10 rounds: 1,117 pseudo-labels (1,028 right, 89 wrong), test accuracy 90.7% against 85.7% with the 50 labels.', why: 'Most of the gain comes in the first three rounds, when the pseudo-labels are 76% to 98% right. In rounds 6 and 7 only 56% and 42% are right, which is why more rounds are not better.' },
    { do: 'Still on the class tab, press <b>Run it live with these settings</b> with C = 1 and threshold 0.80. Then press the C button <b>10</b> and run it live again.', see: 'C = 1: 885 pseudo-labels, test accuracy 79.6% against 85.6% for the labels alone, and the digits 8 and 9 get no pseudo-label at all. C = 10: 1,113 pseudo-labels, 91.5% against 85.7%.', why: 'The same 50 images and the same threshold give a loss or a gain depending on C. This is a fresh run in this page\'s code, so it differs from the class run by tenths of a point.' }],
  remember: [
    { tag: 'Picture', text: 'A loop with four verbs: <b>fit, predict, keep the sure ones, add</b>. The only things you choose are the model, its C and the threshold.' },
    { tag: 'Rule of thumb', text: 'A pseudo-label is a guess. Ask two questions of every run: how many were added, and how many of them are right?' },
    { tag: 'Trick', text: 'Check the stop. A run that ends because a round added nothing has left the hard points unlabelled; a run that ends at the round limit may have been cut short.' },
    { tag: 'Sanity check', text: 'Fit the model on the labels alone first, with the same C. If self-training does not beat that number, the unlabelled data did not help.' },
    { tag: 'Formula in words', text: 'Pseudo-label when <b>max probability &gt; threshold</b> (strictly). For two classes: P &gt; 0.80 or P &lt; 0.20.' },
    { tag: 'Link to code', text: '<code>SelfTrainingClassifier(LogisticRegression(C=10), threshold=0.8).fit(X, y_part)</code> with <code>y_part = -1</code> for unlabelled; afterwards <code>labeled_iter_</code> holds the round of every point.' }],
  mistakes: [
    { wrong: '"Pseudo-labels are as good as real labels."', right: 'They are guesses. On the toy 4 of 126 are wrong at threshold 0.80 and 11 of 144 at 0.50; on the digits 89 of 1,117 are wrong, and in round 7 only 5 of 12 are right.' },
    { wrong: '"More labels added means higher accuracy."', right: 'The toy gets 126 pseudo-labels and its accuracy stays 92.7%. With C = 0.1 it gets 94 and the accuracy falls to 88.7%. Measure accuracy on held-out data.' },
    { wrong: '"A higher threshold is always safer."', right: 'At 0.99 the toy adds only 12 labels, so nothing is learned. On the digits with C = 10 the class mean is +4.8 points at 0.80 but only +2.0 at 0.95.' },
    { wrong: '"The loop ends when every point is labelled."', right: 'It also ends when a round adds nothing. On the toy, 18 points never get a label. scikit-learn also stops after 10 rounds, and the digits run used all 10.' },
    { wrong: '"The +4.8 points of the class run is what you will get on your data."', right: 'We chose C = 10 and the threshold after looking at test-set sweeps, so it is optimistic, and with C = 1 the same threshold loses 7.9 points.' }],
  code: [
    {
      title: 'The loop by hand on six points',
      py: `import numpy as np
from sklearn.linear_model import LogisticRegression

xl = np.array([-2., -1., 1., 2.]); yl = np.array([0, 0, 1, 1])   # 4 labelled points
xu = np.array([-3., -1.5, -0.5, 0.2, 0.9, 2.5])                  # 6 unlabelled points
for r in range(1, 5):
    m = LogisticRegression(C=1).fit(xl.reshape(-1, 1), yl)       # fit on everything labelled so far
    p = m.predict_proba(xu.reshape(-1, 1))
    sure = p.max(axis=1) > 0.8                                   # strictly above the threshold
    print(r, "P(class 1):", np.round(p[:, 1], 2), "new:", int(sure.sum()))
    if not sure.any(): break
    xl = np.r_[xl, xu[sure]]; yl = np.r_[yl, p[sure].argmax(axis=1)]; xu = xu[~sure]`,
      out: `1 P(class 1): [0.05 0.18 0.38 0.55 0.71 0.93] new: 3
2 P(class 1): [0.32 0.52 0.71] new: 0`,
      walk: [
        ['xl, yl', 'The labelled points and their classes. <code>reshape(-1, 1)</code> turns the 1-D array into a column, because scikit-learn wants a 2-D feature matrix (rows = points, columns = features).'],
        ['LogisticRegression(C=1).fit(…)', 'Round step 1: fit on everything labelled so far. <code>C</code> is the strength setting; 1 is the scikit-learn default.'],
        ['p = m.predict_proba(xu…)', 'One row per unlabelled point, one column per class. <code>p[:, 1]</code> is P(class 1).'],
        ['sure = p.max(axis=1) > 0.8', 'The best class\'s probability for each point, compared with the threshold. <code>True</code> means a pseudo-label. Strictly greater, as in <code>SelfTrainingClassifier</code>.'],
        ['if not sure.any(): break', 'Stop when a round adds nothing. This is round 2 here.'],
        ['xl = np.r_[xl, xu[sure]]; yl = np.r_[yl, p[sure].argmax(axis=1)]', 'Add the sure points to the labelled set with the class the model gave (<code>argmax</code> of the row). <code>np.r_</code> joins arrays end to end.'],
        ['xu = xu[~sure]', 'Keep only the points that are still unlabelled. <code>~</code> flips True and False.']],
      tip: 'The first line of output matches the worked example: the three points with 0.05, 0.18 and 0.93 are the ones at x = −3, −1.5 and 2.5.'
    },
    {
      title: 'SelfTrainingClassifier at three thresholds',
      py: `import numpy as np
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier

X, y = make_blobs(150, centers=[[-1.8, 0], [1.8, 0]], cluster_std=1.1, random_state=0)
lab = np.r_[np.where(y == 0)[0][:3], np.where(y == 1)[0][:3]]        # 3 labelled points per blob
part = np.full(150, -1); part[lab] = y[lab]                          # -1 means: no label
for th in [0.5, 0.8, 0.99]:
    st = SelfTrainingClassifier(LogisticRegression(C=1), threshold=th).fit(X, part)
    new = st.labeled_iter_ > 0                                       # got a pseudo-label
    print(th, "pseudo-labels", int(new.sum()), "wrong", int((st.transduction_[new] != y[new]).sum()), "per round", np.bincount(st.labeled_iter_[new])[1:].tolist())`,
      out: `0.5 pseudo-labels 144 wrong 9 per round [144]
0.8 pseudo-labels 133 wrong 5 per round [96, 27, 7, 1, 1, 1]
0.99 pseudo-labels 5 wrong 0 per round [4, 1]`,
      walk: [
        ['make_blobs(150, centers=[…], cluster_std=1.1, random_state=0)', 'Two round clouds of 75 points each, centred at (−1.8, 0) and (1.8, 0). Same recipe as the page toy, but a different random draw, so the counts differ from the page.'],
        ['lab = np.r_[… [:3], … [:3]]', 'The row numbers of 3 points of each class: the points a person labelled.'],
        ['part = np.full(150, -1); part[lab] = y[lab]', '<code>-1</code> is scikit-learn\'s mark for "unlabelled". Only the 6 labelled rows keep their class.'],
        ['SelfTrainingClassifier(base, threshold=th)', 'Wraps any classifier that can give probabilities and runs the loop for you. It stops when a round adds nothing or after <code>max_iter=10</code> rounds.'],
        ['st.labeled_iter_', 'For each point, the round in which it got a label: 0 = labelled by hand, 1, 2, … = pseudo-labelled in that round, −1 = never labelled. <code>&gt; 0</code> picks the pseudo-labelled ones.'],
        ['st.transduction_', 'The labels after the run (the hand labels and the pseudo-labels). Compared with the true <code>y</code> it counts the wrong pseudo-labels.'],
        ['np.bincount(…)[1:]', 'Counts the points per round; <code>[1:]</code> drops the zero in the first slot.']],
      tip: 'Same pattern as the page: 0.50 labels nearly everything at once and some are wrong; 0.99 labels almost nothing.'
    },
    {
      title: 'The class run on the digits (draw 27)',
      py: `import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier
X, y = load_digits(return_X_y=True)
Xp, Xt, yp, yt = train_test_split(X / 16, y, test_size=0.3, stratify=y, random_state=12)
rng = np.random.default_rng(27)                                  # 5 labelled images per digit
lab = np.concatenate([rng.choice(np.where(yp == k)[0], 5, replace=False) for k in range(10)])
part = np.full(len(yp), -1); part[lab] = yp[lab]
lr = LogisticRegression(C=10, max_iter=3000); st = SelfTrainingClassifier(lr, threshold=0.8).fit(Xp, part); new = st.labeled_iter_ > 0
print(f"supervised {lr.fit(Xp[lab], yp[lab]).score(Xt, yt):.3f}  self-training {st.score(Xt, yt):.3f}  pseudo-labelled {new.mean():.1%}  right {(st.transduction_[new] == yp[new]).mean():.1%}")`,
      out: `supervised 0.857  self-training 0.907  pseudo-labelled 88.9%  right 92.0%`,
      walk: [
        ['train_test_split(X / 16, y, test_size=0.3, stratify=y, random_state=12)', 'Pixels are 0 to 16, so dividing by 16 scales them to 0 to 1. 30% of the images (540) are the test set; the other 1,257 are the pool. <code>stratify=y</code> keeps every digit in the same share.'],
        ['rng.choice(np.where(yp == k)[0], 5, replace=False)', '5 random pool images of digit k, none twice. Done for every digit, so 50 labelled images.'],
        ['part[lab] = yp[lab]', 'Only the 50 labelled images keep a label; the other 1,207 are −1.'],
        ['LogisticRegression(C=10, max_iter=3000)', 'The labeller. <code>max_iter=3000</code> gives the optimiser room to finish.'],
        ['st.score(Xt, yt)', 'Accuracy on the 540 test images, which were never used to fit.'],
        ['lr.fit(Xp[lab], yp[lab])', 'The supervised baseline: the same model on the 50 labels alone. <code>SelfTrainingClassifier</code> works on a copy, so <code>lr</code> itself is still unfitted until this line.'],
        ['{new.mean():.1%}', '<code>new</code> is True for pseudo-labelled images; its mean is the share of the pool. <code>:.1%</code> prints it as a percentage with one decimal.']],
      tip: 'These are the numbers on the slide and on the page\'s class run: 85.7%, 90.7%, 88.9% and 92.0%. It is one draw of the 50 labelled images.'
    }],
  check: [
    { q: 'The threshold is 0.80. The model gives a point probability 0.80 for class A and 0.20 for class B. What happens to it?', options: ['It does not get a pseudo-label, because the probability must be strictly more than 0.80', 'It gets the pseudo-label A', 'It gets the pseudo-label B', 'It is labelled by hand'], answer: 0, why: 'The rule is "best probability strictly above the threshold". 0.80 is not above 0.80, so the point stays unlabelled for this round. Its probability may change after the next fit.' },
    { q: 'On the toy, rounds 1, 2 and 3 add 102, 22 and 2 pseudo-labels. There are 144 unlabelled points at the start. How many are still unlabelled after round 3?', options: ['18', '22', '42', '126'], answer: 0, why: '102 + 22 + 2 = 126 pseudo-labels, so 144 − 126 = 18 points are still unlabelled. (126 is the number labelled, 42 is what was left after round 1.)' },
    { q: 'You run the toy again with the threshold at 0.99 instead of 0.80. What do you expect?', options: ['Far fewer pseudo-labels (12 instead of 126), almost none wrong, and the model hardly changes', 'More pseudo-labels, because the model is more careful', 'The same pseudo-labels in fewer rounds', 'The model accuracy rises to 100%'], answer: 0, why: 'A higher threshold keeps only points the model is almost certain about, which are very close to the labelled points. The toy adds 12 pseudo-labels, none wrong, in rounds of 7, 3, 2 and 0, and the accuracy stays 92.7%.' }],
  teachback: { prompt: 'In two sentences, explain to a friend how self-training uses unlabelled data and what the threshold controls.', model: 'The model is fitted on the few labelled points, guesses the unlabelled ones, and keeps the guesses it is more than the threshold sure about as pseudo-labels, then it is fitted again on all of them, round after round. A higher threshold keeps fewer, surer guesses, a lower one keeps more guesses and more of them are wrong.' },
  cheat: 'Self-training: fit on the labelled points, predict the rest, keep guesses with top probability &gt; threshold as pseudo-labels, add them, repeat until a round adds nothing. Low threshold: many labels, more wrong. High threshold: few, surer labels. C changes how sure the model dares to be. Always compare with the supervised model on the same labels.'
};
