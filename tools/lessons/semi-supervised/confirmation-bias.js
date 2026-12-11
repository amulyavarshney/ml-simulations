// Lesson for semi-supervised/confirmation-bias: why self-training can make a model worse although most pseudo-labels are right, the role of C and the threshold, the per-class view, and the three habits.
module.exports = {
  idea: '<b>Confirmation bias</b>: self-training adds the labels the model is surest about, and those come from the classes it already knows. A class it is never sure about gets almost no pseudo-labels and is forgotten. Most pseudo-labels can be right, yet it gets worse.',
  why: 'With scikit-learn\'s default C = 1 and threshold 0.80, the digits model labels 63% of the pool and 93.6% of those labels are right, yet its test accuracy falls from 86.0% to 78.1%. A team that checks only "are the pseudo-labels right?" would ship a worse model. Counting pseudo-labels per class, and comparing with the supervised model, catches it.',
  analogy: 'A new doctor has 50 confirmed cases, mostly common illnesses. She sees many patients and writes into her notes only the diagnoses she is more than 80% sure of, so the notes fill with the illnesses she already knows well. A rare illness never feels certain, so it never enters the notes. A year later she studies from her own notes, and the rare illness is gone from her head.',
  vocab: [
    ['Confirmation bias', 'Believing more and more what you already believe. Here: the model labels the points it already classifies confidently, learns from them, and becomes more sure of the same classes.'],
    ['Pseudo-label share', 'The part of the pool that got a pseudo-label. A share that is high overall can hide a class that got almost none.'],
    ['Pseudo-label accuracy', 'The share of pseudo-labels that are right. It is known only because the page knows the true classes; a real project cannot compute it.'],
    ['Per-class recall', 'Of the test images of one class, the share the model gets right. Digit 8: 72.8% before self-training and 31.5% after (C = 1, threshold 0.80).'],
    ['Supervised baseline', 'The same model fitted on the labelled points alone, with the same C. Self-training must beat it, or the unlabelled data did not help.'],
    ['Held-out data', 'Labelled points that were not used to fit. Use some of them to choose the threshold. The test set is for one final look.'],
    ['Better / worse (of 30)', 'In how many of 30 random draws of the 50 labelled images self-training beat the supervised model, and in how many it lost. The rest are ties.']],
  steps: [
    { h: 'The surprise', p: 'On the digits, 50 labelled images, scikit-learn\'s default <b>C = 1</b>, threshold <b>0.80</b>: self-training reaches 78.1%, the supervised model 86.0%, a loss of <b>7.9 points</b>. It pseudo-labels 62.6% of the pool (787 images) and 93.6% of those labels are right. Self-training was better in 0 of 30 draws and worse in 29. Numbers are the mean of 30 draws (scikit-learn 1.9.1).' },
    { h: 'Right is not the same as useful', p: 'If 93.6% of the labels are right, where does the loss come from? Not from the 6.4% that are wrong. It comes from <b>which</b> images get labelled. The model labels what it is sure about, and it is sure about the digits it already reads well. Look at the labels per digit, not in total.' },
    { h: 'Count the pseudo-labels per digit', p: 'With C = 1 at 0.80, a run gives the label 0 to 114.3 images (the pool has 124 zeros), 6 to 114.3, 7 to 115.3 and 2 to 105.4. It gives the label 1 to 52.0 images (of 127), 3 to 65.3 (of 128), 9 to <b>19.3</b> (of 126) and 8 to <b>1.1</b> (of 122). The digit 8 is almost never sure enough.' },
    { h: 'What happens to the neglected digits', p: 'Test accuracy per digit, before to after: digit 8 from 72.8% to <b>31.5%</b>, digit 9 from 84.3% to 49.6%, digit 1 from 70.4% to 52.2%, digit 3 from 85.9% to 76.8%. The digits that got many labels gain: digit 5 from 82.7% to 92.7%, digit 2 from 86.9% to 93.0%. Five digits gain and five lose; the losses are larger.' },
    { h: 'The mechanism, on a toy where the truth is known', p: 'Three blobs; the middle one (C) overlaps the other two (TOY made by us). Each round the model adds labels for A and B, which it finds easy, and almost none for C. Fitted on many A and B points, its boundaries move into blob C, so C\'s own points are called A or B. The digits files give counts, not where the 8s went; the toy shows the movement.' },
    { h: 'What the toy measures', p: 'Over 100 fresh draws at C = 1 and threshold 0.80, held-out accuracy changes by <b>−10.2 points</b> on average (middle 80% of draws: −18.9 to −2.0), worse in 94 draws and better in 5. Recall of blob C falls from 67% to 22%, blob C gets 12.1 of about 140 pseudo-labels on average and <b>none at all in 30 of the 100 draws</b>. A fresh run: your draw will differ.' },
    { h: 'C and the threshold: no simple rule', p: 'On the digits with C = 10 the same threshold gives <b>+4.8</b> points (89% of the pool labelled, better in 30 of 30). With C = 1, thresholds 0.5, 0.6, 0.7, 0.8, 0.9, 0.95 give +3.2, +2.6, −2.0, −7.9, −1.1 and 0.0. At 0.90 only 25 images get a label, 99.1% of them right, and it is still 1.1 points worse. On the toy C = 10 does <b>not</b> rescue the run (−1.1 on average): a toy is not the digits.' },
    { h: 'Three habits', p: '<b>1. Count the pseudo-labels per class.</b> A class with almost none is being forgotten. <b>2. Choose the threshold on held-out labelled data</b>, not on the test set. The class values (C = 10, 0.80) were picked after looking at test sweeps, so +4.8 is optimistic. <b>3. Beat the supervised baseline or drop self-training.</b> Fit the same model on the labels alone and compare, on the same held-out points.' }],
  example: {
    title: 'one draw of the three-blob toy: counting per class',
    setup: 'Page toy, draw 1, C = 1, threshold 0.80 (a fresh run in this page\'s JavaScript). 180 points, 60 per blob, 3 labelled in each blob (9 labelled), 171 unlabelled. 150 held-out points per blob score the model. Every number is printed by the page.',
    table: { head: ['Blob', 'Pseudo-labels given (right / wrong)', 'Held-out recall, 9 labels only', 'Held-out recall, after self-training'], rows: [
      ['A (left)', '70 (57 / 13)', '89%', '99%'],
      ['B (right)', '74 (55 / 19)', '89%', '97%'],
      ['C (middle)', '4 (4 / 0)', '67%', '17%']] },
    walk: [
      'The run stops after 8 rounds. Pseudo-labels in all: 70 + 74 + 4 = 148 of the 171 unlabelled points. Right: 57 + 55 + 4 = 116, so pseudo-label accuracy is 116 ÷ 148 = <b>78.4%</b>. Blob C has the best score (4 of 4) and the fewest labels.',
      'The label A was given 70 times although blob A has only 60 points in the pool: 13 of those 70 labels are wrong, and they sit on points of blobs B and C.',
      'Recall per blob = held-out points called correctly ÷ 150. Blob C: 101 ÷ 150 = 67% with 9 labels, 25 ÷ 150 = 17% after self-training. The other 125 of C\'s held-out points are now called A (44) or B (81); before they were called A 8 times and B 41 times.',
      'Accuracy is the mean of the three recalls because the blobs have equal size: (88.7 + 88.7 + 67.3) ÷ 3 = 81.6% before and (99.3 + 97.3 + 16.7) ÷ 3 = 71.1% after (the table rounds each recall). Self-training is worse by <b>10.4 points</b> although A and B improved.',
      'This is one draw. Draw 2 gives 57, 90 and 0 pseudo-labels and a loss of 19.1 points; draw 6 gives 39, 45 and 42 and a gain of 3.1 points. That is why the page quotes the range over 100 draws.'],
    result: 'The only blob with a perfect pseudo-label record, C, is the one the model forgot. Pseudo-label accuracy told us nothing about it; counting the pseudo-labels per blob did.' },
  read: [
    ['Buttons Base model C: C = 1 (scikit-learn default), C = 10', 'The strength of the logistic regression. It drives the digits panels and the toy. Changing it restarts the toy.'],
    ['Buttons Confidence threshold: 0.50 to 0.95', 'A point gets a pseudo-label only if the model is more sure than this. Clicking a point on the two top plots sets C and the threshold too.'],
    ['Plot Change in test accuracy', 'Points of test accuracy against the supervised model with the same 50 labels, for C = 1 (blue circles) and C = 10 (orange triangles), against the threshold. Below the dotted zero line self-training loses. The large marker is your setting.'],
    ['Plot Share of the pool pseudo-labelled', 'The part of the 1,257 pool images that got a pseudo-label. A high share is not the same as a good result: compare the two plots.'],
    ['Table in Digits: threshold by base model', 'The rows for the C you chose: supervised and self-training accuracy, the change, the share labelled, how many pseudo-labels are right, better / worse in 30 draws, and the mean number of rounds (scikit-learn\'s limit is 10). Click a row to choose the threshold.'],
    ['Plot Test accuracy of each digit, before and after', 'Circle = the 50 labels alone, triangle = after self-training (C = 1, 0.80, class numbers). A red line means the digit got worse, a green line better; the number on the right is the change in points.'],
    ['Table Per digit', 'Images of the digit in the pool, pseudo-labels the model <b>gave</b> as that digit per run (with a bar), accuracy before and after. Click a row or a point on the plot to select a digit.'],
    ['Plot Self-training on 180 points (TOY made by us)', 'Three blobs. A star is a labelled point, a ring a pseudo-label, a red cross a wrong one. The shading is the model\'s guess, paler where it is less sure. The dotted line is where its top probability equals the threshold.'],
    ['Bars Pseudo-labels per blob so far', 'Pseudo-labels by the class the model gave, out of the 60 pool points of that blob. A bar can say "70 of 60": the model also gave the label A to points of other blobs.'],
    ['Table Per blob and the sentence under it', 'Pseudo-labels (right / wrong), held-out recall before and after, and the measured range over 100 draws for your C and threshold.'],
    ['Readouts: the digits / the toy', 'The numbers of your setting; for the toy the draw, the round, the pseudo-labels per blob, the accuracy now and with the 9 labels alone, and the recall of blob C.']],
  experiments: [
    { do: 'Answer <b>Predict first</b>. Read the readouts at the start: <b>C = 1</b>, threshold <b>0.80</b>.', see: 'Supervised only 86.0%, self-training 78.1%, change −7.9 points, 62.6% of the pool (787 images) pseudo-labelled, 93.6% of the labels right, 0 better and 29 worse in 30 draws (1 tied).', why: 'Most labels are right and the model still gets worse. The loss comes from which images are labelled, not from how many labels are wrong.' },
    { do: 'Click <b>C = 10</b> (threshold stays 0.80).', see: 'Self-training 90.7% against 85.9%: +4.8 points, 88.6% of the pool labelled (1,114 images), 93.7% of the labels right, 30 better and 0 worse. The sentence in Controls says that C = 1 gives −7.9.', why: 'A larger C lets the model be sure about more digits, so more digits get pseudo-labels. These settings were picked after looking at test-set sweeps, so +4.8 is optimistic.' },
    { do: 'Click C = 1 again and then the thresholds <b>0.50</b>, <b>0.70</b>, <b>0.90</b> and <b>0.95</b> in turn. Read the readouts each time.', see: '0.50: +3.2 points, 93.2% labelled. 0.70: −2.0, 82.0%. 0.90: −1.1, only 2.0% labelled (25 images), 99.1% of them right. 0.95: 0.0, nothing labelled, so self-training equals the supervised model.', why: 'The result is not a smooth function of the threshold. At 0.90 almost every label is right and the model is still worse. You cannot choose the threshold from "how clean the labels look".' },
    { do: 'Set C = 1 and threshold 0.80 and look at <b>Which digits pay for it?</b>. Click the rows for the digits 8, 9, 5 and 0 in the table.', see: 'Digit 8: 1.1 pseudo-labels per run of 122 images (0.9%), accuracy 72.8% to 31.5%, −41.3 points. Digit 9: 19.3 labels (15%), 84.3% to 49.6%. Digit 5: 98.5 labels (78%), 82.7% to 92.7%, +10.0. Digit 0: 114.3 labels (92%), 99.1% to 100.0%.', why: 'The digits that get many pseudo-labels improve and the ones that get almost none lose accuracy: five digits gain and five lose. This panel always shows C = 1 at 0.80, because the class files hold per-digit numbers for that setting only.' },
    { do: 'In <b>Live toy</b> (C = 1, threshold 0.80, draw 1) press <b>Run to the end</b>. Read the bars and the table. Then press <b>New draw</b> and <b>Run to the end</b> twice more.', see: 'Draw 1: pseudo-labels 70, 74 and 4, accuracy 81.6% to 71.1% (−10.4), recall of blob C 67% to 17%. Draw 2: 57, 90 and 0, 83.1% to 64.0%, blob C recall 66% to 0%. Draw 3: 57, 71 and 6, 83.6% to 72.4%, 77% to 22%.', why: 'The model finds A and B easy and gets almost no pseudo-label for C, then its boundaries move into blob C. The sentence under the table gives the range over 100 draws: −10.2 points on average, worse in 94.' },
    { do: 'On the toy click <b>C = 10</b> and run draw 1 to the end. Then click the threshold <b>0.95</b> and run it again.', see: 'C = 10 at 0.80: pseudo-labels 54, 59 and 43, accuracy 84.2% to 84.2% (0.0), blob C recall 77% to 71%. At 0.95: 51, 43 and 0, accuracy 84.2% to 82.9% (−1.3), blob C recall 77% to 59%.', why: 'A larger C lets the model label some of blob C, so the harm is small; at a high threshold blob C gets none again. The toy shows the mechanism, not the digits\' +4.8: here C = 10 does not produce a gain (−1.1 points on average over 100 draws).' }],
  remember: [
    { tag: 'Picture', text: 'The model gives itself homework on what it already knows. Easy classes get many labels, the hard class gets none, and the next fit leans away from it.' },
    { tag: 'Rule of thumb', text: 'Print the pseudo-labels <b>per class</b> every time. One class near zero is a warning sign, whatever the overall share.' },
    { tag: 'Trick', text: 'Do not read "93.6% of the pseudo-labels are right" as success. Compare accuracy with the supervised model on the same held-out data.' },
    { tag: 'Sanity check', text: 'Set the threshold to 0.95. If almost nothing is added and accuracy still moves, the few labels are all from the easy classes.' },
    { tag: 'Rule of thumb', text: 'Choose C and the threshold on labelled data that is not the test set. A small sweep on the test set makes the final gain look better than it is.' },
    { tag: 'Link to code', text: '<code>np.bincount(st.transduction_[st.labeled_iter_ &gt; 0], minlength=K)</code> counts the pseudo-labels per class; <code>(pred[y == k] == k).mean()</code> is the recall of class k.' }],
  mistakes: [
    { wrong: '"If most pseudo-labels are right, self-training cannot hurt."', right: 'At C = 1 and 0.80 the pseudo-labels are 93.6% right and accuracy falls 7.9 points. At 0.90 they are 99.1% right and it still falls 1.1 points.' },
    { wrong: '"A high pseudo-label share means the model learned the whole data set."', right: '62.6% of the pool is labelled, but digit 8 gets 1.1 labels of 122 and digit 9 gets 19.3 of 126.' },
    { wrong: '"A higher threshold is the cure."', right: 'On the toy (C = 1) 0.95 is still 5.2 points worse on average, and blob C gets no pseudo-label in 79 of 100 draws. A high threshold keeps the labels surer but makes them even more one-sided.' },
    { wrong: '"C = 10 fixes it, so use C = 10."', right: 'C = 10 helps on the digits (+4.8 at 0.80) but on the toy it does not (−1.1). Test C on held-out data for your own problem.' },
    { wrong: '"The +4.8 is what I will get."', right: 'C = 10 and the threshold 0.80 were chosen after looking at sweeps on the test set. The gain is optimistic, and at 0.95 the same model gains only +2.0.' }],
  code: [
    {
      title: 'Count the pseudo-labels per class, and the recall of each class',
      py: `import numpy as np
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier
C3 = [[-2.5, 0], [2.5, 0], [0, 0.4]]                                       # the middle blob overlaps both sides
X, y = make_blobs(180, centers=C3, cluster_std=1.0, random_state=0)
Xh, yh = make_blobs(450, centers=C3, cluster_std=1.0, random_state=100)    # held-out points, never used to fit
lab = np.concatenate([np.where(y == k)[0][:3] for k in range(3)]); part = np.full(180, -1); part[lab] = y[lab]   # 3 labelled per blob
base = LogisticRegression(C=1); st = SelfTrainingClassifier(base, threshold=0.8).fit(X, part)
print("pseudo-labels per class:", np.bincount(st.transduction_[st.labeled_iter_ > 0], minlength=3).tolist())
recall = lambda p: np.round([(p[yh == k] == k).mean() for k in range(3)], 2).tolist()        # share of each blob found
print("recall per blob: before", recall(base.fit(X[lab], y[lab]).predict(Xh)), "after", recall(st.predict(Xh)))`,
      out: `pseudo-labels per class: [81, 58, 2]
recall per blob: before [0.97, 0.79, 0.55] after [1.0, 0.95, 0.13]`,
      walk: [
        ['make_blobs(180, centers=C3, cluster_std=1.0, random_state=0)', 'Three round clouds, 60 points each, centred at (−2.5, 0), (2.5, 0) and (0, 0.4). The middle one overlaps both neighbours. The numbers differ from the page (another random generator).'],
        ['Xh, yh = make_blobs(450, …, random_state=100)', 'A second draw of the same recipe: 150 held-out points per blob. They are used only to score the models.'],
        ['lab = np.concatenate([np.where(y == k)[0][:3] …])', 'The first 3 points of each blob are "labelled by a person". <code>part</code> gets their class; every other entry is −1 (unlabelled).'],
        ['st.labeled_iter_ > 0', 'True for points that got a pseudo-label (0 = labelled by hand, −1 = never labelled).'],
        ['np.bincount(st.transduction_[…], minlength=3)', 'Counts how many pseudo-labels each class got. <code>minlength=3</code> keeps a zero count for a class that got none. Here class 2 (the middle blob) got 2.'],
        ['recall = lambda p: …(p[yh == k] == k).mean()', 'For each blob k: of its held-out points (<code>yh == k</code>) the share predicted as k. That is the recall of the blob.'],
        ['base.fit(X[lab], y[lab])', 'The supervised baseline: the same model on the 9 labels alone, fitted after <code>st</code> so that <code>st</code> is not affected.']],
      tip: 'Blob C: recall 0.55 with 9 labels, 0.13 after self-training, and 2 of 140 pseudo-labels. Overall the model looks busy and confident.'
    },
    {
      title: 'The digits at C = 1 and C = 10: where do the 8s go?',
      py: `import numpy as np; from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split; from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier
X, y = load_digits(return_X_y=True)
Xp, Xt, yp, yt = train_test_split(X / 16, y, test_size=0.3, stratify=y, random_state=12)
rng = np.random.default_rng(27)                                       # the class draw: 5 labelled images per digit
lab = np.concatenate([rng.choice(np.where(yp == k)[0], 5, replace=False) for k in range(10)])
part = np.full(len(yp), -1); part[lab] = yp[lab]
for C in [1, 10]:
    lr = LogisticRegression(C=C, max_iter=3000); st = SelfTrainingClassifier(lr, threshold=0.8).fit(Xp, part); new = st.labeled_iter_ > 0
    r = lambda m: (m.predict(Xt)[yt == 8] == 8).mean()                 # recall of digit 8 on the test images
    print(f"C={C}: labelled {new.mean():.1%}, given the label 8: {int((st.transduction_[new] == 8).sum())}, digit-8 recall {r(lr.fit(Xp[lab], yp[lab])):.2f} -> {r(st):.2f}, accuracy {lr.score(Xt, yt):.3f} -> {st.score(Xt, yt):.3f}")`,
      out: `C=1: labelled 70.4%, given the label 8: 0, digit-8 recall 0.71 -> 0.37, accuracy 0.856 -> 0.794
C=10: labelled 88.9%, given the label 8: 80, digit-8 recall 0.67 -> 0.83, accuracy 0.857 -> 0.907`,
      walk: [
        ['load_digits … train_test_split(… random_state=12)', 'The class split: 1,257 pool images and 540 test images. Pixels divided by 16 to run from 0 to 1.'],
        ['rng.choice(np.where(yp == k)[0], 5, replace=False)', 'The class draw 27: 5 random pool images of every digit are labelled (50 in all).'],
        ['for C in [1, 10]:', 'The same loop twice with the two base models. <code>SelfTrainingClassifier</code> copies <code>lr</code>, so <code>lr</code> stays unfitted until the baseline line.'],
        ['int((st.transduction_[new] == 8).sum())', 'Among the pseudo-labelled images, how many were given the label 8. With C = 1 the answer is 0: no image of the whole pool looked like an 8 with confidence 0.8.'],
        ['r = lambda m: (m.predict(Xt)[yt == 8] == 8).mean()', 'Recall of digit 8: among test images of an 8, the share the model calls 8. Used for <code>lr</code> (the baseline) and for <code>st</code>.'],
        ['The output', 'C = 1: 70.4% labelled, digit-8 recall 0.71 to 0.37, accuracy 0.856 to 0.794. C = 10: 88.9% labelled, 80 images labelled 8, recall 0.67 to 0.83, accuracy 0.857 to 0.907.']],
      tip: 'This is one draw. The class means over 30 draws (on the page) are 1.1 pseudo-labels for the 8 at C = 1, recall 72.8% to 31.5%, and a loss of 7.9 points.'
    },
    {
      title: 'Compare with the supervised baseline over 20 draws, at three thresholds',
      py: `import numpy as np
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier
C3 = [[-2.5, 0], [2.5, 0], [0, 0.4]]
def change(seed, th):
    X, y = make_blobs(180, centers=C3, cluster_std=1.0, random_state=seed); Xh, yh = make_blobs(450, centers=C3, cluster_std=1.0, random_state=100 + seed)
    lab = np.concatenate([np.where(y == k)[0][:3] for k in range(3)]); part = np.full(180, -1); part[lab] = y[lab]
    base = LogisticRegression(C=1); st = SelfTrainingClassifier(base, threshold=th).fit(X, part)
    return 100 * (st.score(Xh, yh) - base.fit(X[lab], y[lab]).score(Xh, yh))       # points above the supervised baseline
for th in [0.5, 0.8, 0.95]:
    d = np.array([change(s, th) for s in range(20)]); print(th, "mean change", round(d.mean(), 1), "points, worse in", int((d < 0).sum()), "of 20 draws")`,
      out: `0.5 mean change -0.6 points, worse in 9 of 20 draws
0.8 mean change -12.0 points, worse in 20 of 20 draws
0.95 mean change -4.1 points, worse in 18 of 20 draws`,
      walk: [
        ['def change(seed, th):', 'One experiment: draw a toy with this seed, run self-training at threshold <code>th</code>, return how many points of held-out accuracy it gained over the supervised model.'],
        ['random_state=100 + seed', 'The held-out points use another seed, so they are independent of the training points.'],
        ['st.score(Xh, yh) - base.fit(X[lab], y[lab]).score(Xh, yh)', 'Accuracy of self-training minus accuracy of the baseline, on the same held-out points. The baseline is the "drop it" test of habit 3.'],
        ['for th in [0.5, 0.8, 0.95]:', 'A tiny threshold sweep. In a real project you would run it on a validation set that is not the test set (habit 2). Here the 450 held-out points play that part.'],
        ['(d < 0).sum()', 'In how many of the 20 draws self-training was worse than the baseline.'],
        ['The output', 'In 20 draws with scikit-learn the loss is −12.0 points at 0.80, worse in all 20; the page\'s own 100 draws give −10.2 and 94. The two random generators differ, so the numbers do too.']],
      tip: 'Twenty draws is a small sample. The point is the direction: at 0.50 the average is close to zero, at 0.80 it is a large loss, and a single draw could have fooled you either way.'
    }],
  check: [
    { q: 'At C = 1 and threshold 0.80 on the digits, 93.6% of the pseudo-labels are right, and accuracy falls from 86.0% to 78.1%. What is the best explanation?', options: ['The labels come mostly from digits the model already knows; hard digits such as 8 get almost none and are forgotten', 'The 6.4% wrong pseudo-labels destroy the model', 'The model needs more rounds, and then it recovers', 'The test set is too small to trust the result'], answer: 0, why: 'The pseudo-label accuracy is high, so wrong labels are not the cause. Per digit, the label 8 was given 1.1 times per run of 122 images and the accuracy on 8 falls from 72.8% to 31.5%. The run already uses the full 10 rounds, and the result is the mean of 30 draws.' },
    { q: 'The digit 8 has 122 images in the pool and gets 1.1 pseudo-labels per run (C = 1, threshold 0.80). What share of its pool images is that?', options: ['0.9%', '9%', '11%', '1.1%'], answer: 0, why: '1.1 ÷ 122 = 0.009, which is 0.9%. (1.1 is the number of labels, not a percentage.)' },
    { q: 'On the three-blob toy at C = 1 you raise the threshold from 0.80 to 0.95. What do you expect?', options: ['Fewer pseudo-labels, blob C still gets almost none, and self-training is still worse than the baseline on average', 'Blob C now gets most of the pseudo-labels', 'Self-training now always beats the supervised model', 'No pseudo-labels at all, so nothing changes'], answer: 0, why: 'On the page the average change over 100 draws is −5.2 points at 0.95 (−10.2 at 0.80) and blob C gets no pseudo-label in 79 of the 100 draws. Fewer labels are added, but they are even more one-sided.' }],
  teachback: { prompt: 'In two sentences, explain why self-training can lower accuracy even when most of its pseudo-labels are right, and what you would check first.', model: 'The model labels the points it is already sure about, so easy classes get many pseudo-labels and a hard class gets almost none, and the next fit leans away from the hard class. I would count the pseudo-labels per class and compare accuracy with the supervised baseline on held-out data.' },
  cheat: 'Confirmation bias: self-training labels what it is surest about, so easy classes grow and a hard class is forgotten. At C = 1, 0.80 on the digits: 62.6% labelled, 93.6% right, yet −7.9 points; digit 8 gets 1.1 labels, 72.8% to 31.5%. Habits: count pseudo-labels per class; choose the threshold on held-out data; beat the supervised baseline or drop it.'
};
