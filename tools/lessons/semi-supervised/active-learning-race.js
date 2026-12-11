// Lesson for semi-supervised/active-learning-race: active learning with uncertainty strategies against random labelling; the live toy (fair baseline, ranges over many toys) and the pinned digits curves (labels needed for a target accuracy).
module.exports = {
  idea: '<b>Active learning</b> lets the model choose which example a person labels next: the one it is least sure about. On the digits, margin sampling reached 90% accuracy with 80 labels; random labelling needed 110. The saving is real here, not a law.',
  why: 'A label costs a person\'s time, so the question is how few labels you can get away with. Examples near the model\'s boundary teach it most, so asking about them can save labels. But the model must already be roughly right to know what it is unsure about, and a clever-sounding rule can lose: on the digits entropy needed 120 labels, random 110.',
  analogy: 'A student has a pile of practice questions and a tutor who answers each question once. Asking about questions the student already gets right wastes the tutor. Asking about the ones the student is unsure about teaches the most. But if the student is lost on everything, the question you pick matters little, and the first few questions can even be a poor choice.',
  vocab: [
    ['Oracle', 'The person (or process) who gives the true label when asked. On the page it is a button that gives the true class of the point.'],
    ['Pool', 'The unlabelled examples the model may ask about: 150 points on the toy, 1,257 images on the digits.'],
    ['Round and batch', 'One round fits the model, asks for a batch of labels and fits again. The toy asks 1 label at a time; the digits loop asks 10 per round for 15 rounds.'],
    ['Least confidence', '1 minus the top probability. The example with the biggest value is asked.'],
    ['Margin', 'Top probability minus the second probability. The example with the smallest gap is asked.'],
    ['Entropy', 'A number that is high when the probabilities are flat: minus the sum of p times log p. The example with the highest entropy is asked.'],
    ['Learning curve', 'Test accuracy plotted against the number of labels used. Higher and further left is better.'],
    ['Labels needed', 'The first label count on the grid 10, 20, ..., 160 at which the mean curve reaches the target accuracy.']],
  steps: [
    { h: 'The loop', p: 'Start with a few labelled examples: <b>one per class</b>, chosen at random (2 points on the toy, 10 images on the digits). This start set is the first batch, and it is the same for every strategy. Fit logistic regression, score every unlabelled example, ask the oracle about the best-scoring one, add the answer, fit again, repeat. The toy asks one label at a time. The digits loop asks 10 per round for 15 rounds: 10 to 160 labels.' },
    { h: 'Three ways to be unsure', p: 'For one probability row, <b>least confidence</b> is 1 − top probability, <b>margin</b> is the top minus the second probability (small is unsure), and <b>entropy</b> is high when the probabilities are flat. With 2 classes all three depend only on how close the top probability is to 0.5, so they ask about the same point. With 3 or more classes they can disagree (worked example). If two examples tie, the lower row number is asked first.' },
    { h: 'A fair baseline: random labelling', p: 'A strategy must beat <b>random labelling</b> on the same pool, from the same start labels. One random order is lucky or unlucky, so the page averages <b>20 random orders</b> (the grey line, band ± 1 sd). Accuracy is measured on 600 fresh points the model never sees. Without these two rules a strategy can look good by chance.' },
    { h: 'The live toy: one toy, one result', p: 'The toy (made by us) has two long lanes of points. The default toy starts at 57.8% test accuracy. After 4 questions margin has 90.8% against 87.0% for random; after 10 questions 97.2% against 93.7% (sd 3.4); after 30, 96.8% against 95.4%. The best possible, the rule that knows the recipe, is 96.8%. The first question was worse than random (63.7% against 69.2%): one toy shows a story, not a rate.' },
    { h: 'How often is it ahead?', p: '<b>Race on 100 new toys</b> compares the strategy with one random order on 100 new toys. First press: at 10 labels margin was ahead on 65 toys, level on 5, behind on 30, a mean gap of +3.6 points. Over 3,000 toys the mean gap at 10 labels was +3.1 points, but a set of 100 toys ranged from +1.9 to +4.7, and the strategy was behind random on 17 to 38 toys of each 100. It is a gain on average, not on every toy.' },
    { h: 'It can go the other way', p: 'With 3 classes the strategies were <b>behind</b> random at 6 labels (margin by 1.5 points, least confidence and entropy by 4.2) and about level at 10 labels. They were ahead by 1.4 to 1.8 points at 20 and 30 labels. With few labels the model is too poor for its own doubt to guide it. Asking 5 at once is also worse than one at a time: 93.0% against 96.9% at 12 labels, because the 5 best points are neighbours.' },
    { h: 'The digits: labels needed for a target', p: 'The digits curves are the class numbers: logistic regression, mean of 20 runs. To reach 85% margin needed <b>50</b> labels, least confidence 60, random 70, entropy 80. To reach 90% it needed <b>80</b>, 100, 110 and 120. At 110 labels random is at 90.3% and margin at 93.2%. All 1,257 labels give 96.5%. At 60 labels entropy (80.3%) is behind random (84.9%).' },
    { h: 'What the page does not prove', p: 'One data set, one model (logistic regression, C = 10), 20 runs, 10 labels per round. Another model, data set or batch size can reorder the strategies. A gap smaller than the sd of 1 to 4 points is not reliable. The labels needed are read on a grid of 10. And a real oracle can be wrong or slow, so a label is not always worth the same: that is the next page, on weak and noisy labels.' }],
  example: {
    title: 'three images, three strategies, three different questions',
    setup: 'A model with 4 classes gives these probabilities for three unlabelled images. Which one does each strategy ask about? Every number was checked in Python (first snippet below).',
    table: { head: ['Image', 'Probabilities', 'Least confidence (1 − top)', 'Margin gap (top − second)', 'Entropy'], rows: [
      ['A', '0.45, 0.45, 0.05, 0.05', '0.55', '0.00', '1.018'],
      ['B', '0.40, 0.20, 0.20, 0.20', '0.60', '0.20', '1.332'],
      ['C', '0.36, 0.34, 0.15, 0.15', '0.64', '0.02', '1.304']] },
    walk: [
      'Least confidence asks about the image with the biggest 1 − top: C, with 0.64. The top probability of C (0.36) is the lowest of the three.',
      'Margin asks about the smallest gap between the top two: A, with 0.45 − 0.45 = 0.00. The model cannot choose between two classes, so the answer tells it a lot.',
      'Entropy asks about the flattest row: B, with 1.332. Four classes are nearly equal there, but the top two are far apart (0.40 against 0.20).',
      'Three strategies, three different images. If two images had the same score, the lower row number would be asked first (<code>np.argmax</code> takes the first).',
      'With only 2 classes the rows are (p, 1 − p) and all three scores depend on |p − 0.5| only, so they always ask about the same point. On the digits (10 classes) they differ, and so do their results.'],
    result: 'The choice of measure changes which label you buy. Margin was the best on these digits, entropy the worst: the measure is part of the method.' },
  read: [
    ['Predict-first box and the callouts', 'The box asks which strategy needs the fewest labels for 90% on the digits; its reveal gives the class numbers. The blue callouts under each panel give the number you need.'],
    ['Toy plot: points, stars, rings', 'The colour AND shape of a small point is its true class (the model does not see it). A star is a labelled point. The thick ring is the point the strategy would ask next, the thin ring the point asked last. The background is the model\'s prediction and the solid line its boundary.'],
    ['Strategy and Classes controls', 'Four strategies (random, least confidence, margin, entropy). Changing the strategy resets the toy to the same points and the same start labels. 3 classes gives a harder toy.'],
    ['Buttons Ask the oracle (1), Ask 5, Run to the end, Reset, New toy', 'Ask one question, ask 5 at once from the same model, ask one at a time to the budget of 30, go back to the start labels, or make a new random toy.'],
    ['Readouts: labels used, next question, last question', 'Labels used (start + asked), the point the strategy would ask next with the model\'s top probability, and the last answer with whether the model had guessed it before.'],
    ['Readouts: test accuracy, random labelling, gap, best possible', 'The accuracy of this run on 600 fresh points; the average of 20 random orders (± sd); this run minus random; and the rule that knows the recipe (a model can sit a little above it by luck of the test points).'],
    ['Accuracy curve of the toy', 'The coloured line is this run; the grey dashed line is the average of the 20 random orders and the grey band is ± 1 sd; the dotted line is the best possible.'],
    ['Race table', 'Rows are label counts (6 to 30). Columns: the strategy, random, the mean gap in points ± 1 standard error, and the number of toys where the strategy was ahead, level or behind. Each press is a fresh run on 100 new toys.'],
    ['Digits plot', 'Four lines (colour and marker shape per strategy), bands ± 1 sd over 20 runs for random and the compared strategy, a dotted line for the target and one for all 1,257 labels (96.5%). Open rings mark where each curve first reaches the target. Drag along the plot or press the arrow keys to move the vertical line.'],
    ['Digits table and callouts', 'Labels needed for 85%, 90% and the slider target, and accuracy ± sd at the label count of the vertical line. "Compare with random" sets which strategy is shown against random.'],
    ['Add a fresh run', 'Runs the loop in your browser from one random start (about 1 second) and draws it as thin dotted lines. It is one run: it can sit above or below the class mean.']],
  experiments: [
    { do: 'Press an answer in <b>Predict first</b>. Then read the digits panel at the default <b>90.0%</b> target.', see: 'Margin needs <b>80</b> labels, random 110: margin saves 30 labels (27%). In the table least confidence needs 100 and entropy 120. At 110 labels random is at 90.3% ± 1.5 and margin at 93.2% ± 1.1.', why: 'Margin picks the images the model cannot separate, so each answer moves the boundary. Entropy needed more labels than random on these digits: a measure that sounds clever can lose.' },
    { do: 'Press <b>Target 85%</b>, then <b>60 labels</b>. Under <i>Compare with random</i> choose <b>Entropy</b>.', see: '85%: margin 50 labels, least confidence 60, random 70, entropy 80. At 60 labels random is at 84.9% ± 2.4, margin 88.7% ± 2.2 and <b>entropy 80.3% ± 4.2, behind random by 4.7 points</b>.', why: 'The best strategy is not the same everywhere. The curve of entropy starts below random and crosses it only later.' },
    { do: 'On the toy (2 classes, margin) press <b>Ask the oracle (1)</b> once, then three more times. Press <b>Reset</b> and ask 10 times.', see: 'After the first question: 63.7% against random 69.2% (−5.5 points). After 4: 90.8% against 87.0% (+3.8). After 10 (12 labels): 97.2% against 93.7% ± 3.4 (+3.5), above the best possible 96.8% by luck of the test points. <b>Run to the end</b>: 96.8% against 95.4% at 32 labels.', why: 'The first question can be a poor one: the model is still guessing. The gap opens after a few answers, and then shrinks because random catches up when both have enough labels.' },
    { do: 'Press <b>Race on 100 new toys</b> (the first press after loading, 2 classes, margin).', see: 'At 6 labels +4.0 points (ahead 65, level 1, behind 34), at 10 labels +3.6 ± 0.7 (65 / 5 / 30), at 15 +1.7, at 20 +1.3, at 30 +0.7. Press again: the numbers change; over 3,000 toys the mean gap at 10 labels was +3.1.', why: 'Margin is ahead on average, and by a shrinking amount, but about 3 toys in 10 are behind random. One random order is only one draw.' },
    { do: '<b>Reload the page</b>, switch <b>Classes</b> to 3 classes and press <b>Race on 100 new toys</b> (the first press after loading). Then press <b>Run to the end</b> on the default 3-class toy.', see: 'Race: −4.4 ± 1.6 at 6 labels (ahead 39, behind 61), −2.6 at 10, −1.8 at 15, +0.8 at 20, +1.4 ± 0.5 at 30 (75 / 4 / 21). The default 3-class toy: 93.3% against 89.6% at 33 labels (+3.8), best possible 94.3%.', why: 'With 3 classes the model starts worse (51.3% on the default toy) and its first doubts are poor guides. One toy (here ahead from the start) does not show the average.' },
    { do: 'On the digits panel press <b>110 labels</b>, then <b>Add a fresh run</b> and wait 1 second.', see: 'The first fresh run (margin against random, the same start) reaches 92.8% for margin and 89.6% for random at 160 labels. The class means at 160 labels are 94.6% and 91.6%.', why: 'A fresh run is one run in the browser: it differs from the mean of 20 by a few points. The margin line is above the random line in both, which is the point.' }],
  remember: [
    { tag: 'Formula in words', text: '<b>Least confidence: 1 − top. Margin: top − second (small is unsure). Entropy: high when flat.</b> Ask the example with the most doubt.' },
    { tag: 'Rule of thumb', text: 'Compare with random labelling from the same start, averaged over several random orders, and measure on fresh test points.' },
    { tag: 'Sanity check', text: 'With 2 classes the three measures ask the same point. If they differ on a 2-class problem, look for a bug.' },
    { tag: 'Trick', text: 'Ask a few random labels first: the model must be roughly right before its doubts are a good guide. With 3 classes the strategies were behind random at 6 labels.' },
    { tag: 'Picture', text: 'Margin sampling asks about the points on the line between two classes. A good answer there moves the boundary more than an answer far from it.' },
    { tag: 'Link to code', text: '<code>P = np.sort(model.predict_proba(X), axis=1); gap = P[:, -1] - P[:, -2]; ask = np.argsort(gap, kind="stable")[:10]</code> asks the 10 smallest margins, ties by row number.' }],
  mistakes: [
    { wrong: '"Active learning always needs fewer labels than random labelling."', right: 'On these digits entropy needed 120 labels and random 110. With 3 toy classes the strategies were behind random at 6 labels. It depends on the strategy, the model and the number of labels.' },
    { wrong: '"One run of the toy shows how good a strategy is."', right: 'The toy ahead by 3.5 points at 12 labels is one toy. Over 3,000 toys the mean gap at 10 labels was +3.1, a set of 100 toys ranged from +1.9 to +4.7, and 17 to 38 toys in each 100 were behind random.' },
    { wrong: '"Asking 5 labels at once is as good as asking one at a time."', right: 'The 5 most uncertain points are often neighbours and teach the same thing. At 12 labels margin one at a time reached 96.9%, margin 5 at once 93.0% and random labelling 94.5% (1,000 toys). Real people label in batches, so the digits loop asks 10.' },
    { wrong: '"Margin is the best strategy."', right: 'Margin was the best on these digits with logistic regression and batches of 10. On other data or models the order can change. Say "on this data".' },
    { wrong: '"A gap of 1 point between two curves is a real difference."', right: 'The sd over the 20 runs is 1 to 4 points. At 60 labels least confidence (85.1%) and random (84.9%) are 0.2 points apart with sd 2.4: no difference worth reporting.' }],
  code: [
    {
      title: 'Three uncertainty scores and the image each one asks about',
      py: `import numpy as np
P = np.array([[0.45, 0.45, 0.05, 0.05],    # image A: two classes tie for the top
              [0.40, 0.20, 0.20, 0.20],    # image B: spread over four classes
              [0.36, 0.34, 0.15, 0.15]])   # image C: a close top two
top2 = np.sort(P, axis=1)[:, -2:]            # the two largest probabilities of every row: [second, top]
score = {"least confidence": 1 - top2[:, 1],                  # 1 - top probability
         "margin": 1 - (top2[:, 1] - top2[:, 0]),             # 1 - (top - second): a small gap gives a big score
         "entropy": -(P * np.log(P)).sum(axis=1)}             # high when the probabilities are flat
for name, s in score.items():                                 # a bigger score means more unsure
    print(f"{name:16s} scores {np.round(s, 3)}  asks image {'ABC'[int(np.argmax(s))]}")   # a tie goes to the first row`,
      out: `least confidence scores [0.55 0.6  0.64]  asks image C
margin           scores [1.   0.8  0.98]  asks image A
entropy          scores [1.018 1.332 1.304]  asks image B`,
      walk: [
        ['P = np.array([[0.45, ...], ...])', 'One row per unlabelled image, one column per class: the model\'s probabilities. Each row adds up to 1.'],
        ['top2 = np.sort(P, axis=1)[:, -2:]', 'Sort each row from small to large and keep the last two columns: the second-largest and the largest probability.'],
        ['1 - top2[:, 1]', 'Least confidence: 1 minus the top probability. C has the lowest top (0.36), so its score 0.64 is the biggest.'],
        ['1 - (top2[:, 1] - top2[:, 0])', 'Margin written so that a bigger score means more unsure. A has a gap of 0, so its score is 1.'],
        ['-(P * np.log(P)).sum(axis=1)', 'Entropy of each row, in nats. B is the flattest row (1.332).'],
        ['int(np.argmax(s))', 'The position of the biggest score. If two scores are equal <code>argmax</code> returns the first, which is the lower row number.']],
      tip: 'Several libraries return the most uncertain examples with a function such as <code>uncertainty_sampling</code>; underneath they compute these same three numbers.'
    },
    {
      title: 'Margin sampling against random labelling on a 2-D toy',
      py: `import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(1)
def lanes(n): return np.c_[rng.normal(0, 3, 2 * n), np.r_[rng.normal(-1, .5, n), rng.normal(1, .5, n)]], np.r_[np.zeros(n), np.ones(n)]
X, y = lanes(75); Xt, yt = lanes(300)                          # 150 pool points, 600 fresh test points
start = [int(rng.integers(75)), 75 + int(rng.integers(75))]     # one random start label per lane
def run(pick, asks=10):
    lab = list(start)
    for _ in range(asks):
        m = LogisticRegression(C=10).fit(X[lab], y[lab]); pool = [i for i in range(150) if i not in lab]; lab.append(pick(m, pool))
    return LogisticRegression(C=10).fit(X[lab], y[lab]).score(Xt, yt)
margin = lambda m, pool: pool[int(np.argmin(np.abs(m.predict_proba(X[pool])[:, 1] - 0.5)))]   # closest to 0.5
rand = lambda m, pool: pool[int(rng.integers(len(pool)))]
print(f"12 labels: margin {run(margin):.3f}, random (mean of 20 orders) {np.mean([run(rand) for _ in range(20)]):.3f}")`,
      out: `12 labels: margin 0.970, random (mean of 20 orders) 0.956`,
      walk: [
        ['def lanes(n)', 'Two long lanes of n points each: wide in feature 1 (sd 3), thin in feature 2 (sd 0.5), at heights −1 and +1. This is the page recipe, with numpy random numbers, so the numbers differ from the page.'],
        ['X, y = lanes(75); Xt, yt = lanes(300)', 'A pool of 150 points that the model may ask about, and 600 fresh test points it never sees.'],
        ['start = [...]', 'One random labelled point per lane: the first batch. Both strategies use the same start.'],
        ['pool = [i for i in range(150) if i not in lab]', 'The points not yet labelled. Each loop fits the model on the labelled points and asks one more.'],
        ['np.argmin(np.abs(p - 0.5))', 'With 2 classes the margin is smallest where the probability is closest to 0.5. That is the point the margin strategy asks about.'],
        ['The output', 'After 10 questions (12 labels) margin has 0.970 and the average of 20 random orders 0.956. This is one toy and one draw: the page races 100 toys because one toy can mislead.']],
      tip: 'Random is the mean of 20 orders so one lucky order does not decide the comparison. On the page the sd of those orders at 12 labels is 3.4 points.'
    },
    {
      title: 'The digits loop: margin against random in one run',
      py: `import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
X, y = load_digits(return_X_y=True); X = X / 16
Xp, Xt, yp, yt = train_test_split(X, y, test_size=0.3, stratify=y, random_state=12)
g = np.random.default_rng(2000); start = [int(g.choice(np.where(yp == d)[0])) for d in range(10)]   # one image per digit
for name in ["margin", "random"]:
    lab, h = list(start), np.random.default_rng(1)
    for r in range(11):
        m = LogisticRegression(C=10, max_iter=3000).fit(Xp[lab], yp[lab])
        if len(lab) in (60, 110): print(f"{name:7s} {len(lab):3d} labels: test accuracy {m.score(Xt, yt):.3f}")
        P = np.sort(m.predict_proba(Xp), axis=1); gap = P[:, -1] - P[:, -2]; gap[lab] = np.inf            # a labelled image is never asked again
        lab += list(np.argsort(gap, kind="stable")[:10]) if name == "margin" else list(h.permutation(np.setdiff1d(np.arange(len(yp)), lab))[:10])`,
      out: `margin   60 labels: test accuracy 0.883
margin  110 labels: test accuracy 0.913
random   60 labels: test accuracy 0.883
random  110 labels: test accuracy 0.907`,
      walk: [
        ['train_test_split(..., random_state=12)', 'The class split: 1,257 pool images to ask about and 540 test images that are never used for asking.'],
        ['start = [... for d in range(10)]', 'One random image per digit: the first batch of 10 labels. Both strategies start from it.'],
        ['LogisticRegression(C=10, max_iter=3000).fit(Xp[lab], yp[lab])', 'Fit on the labelled images only. <code>lab</code> grows by 10 each round, so the loop prints at 60 and 110 labels.'],
        ['gap = P[:, -1] - P[:, -2]; gap[lab] = np.inf', 'The margin gap of every pool image; labelled images get infinity so they are never chosen again.'],
        ['np.argsort(gap, kind="stable")[:10]', 'The 10 smallest gaps: the 10 images the model is most torn about. <code>stable</code> breaks ties by row number.'],
        ['The output', 'In this one run margin and random tie at 60 labels (0.883) and margin is ahead at 110 (0.913 against 0.907). The class mean of 20 runs is 0.887 against 0.849 at 60 and 0.932 against 0.903 at 110. One run is noisy: the sd is 2.4 points at 60 labels.']],
      tip: 'The class loop is plain scikit-learn like this one: the 20 runs share their start sets across the four strategies, which keeps the comparison fair.'
    }],
  check: [
    { q: 'A model with 3 classes gives image X the probabilities (0.34, 0.33, 0.33) and image Y (0.60, 0.39, 0.01). Which image does margin sampling ask about first?', options: ['X, because the gap between its top two probabilities is 0.01 and Y has 0.21', 'Y, because its top probability 0.60 is the highest', 'Y, because 0.01 is the smallest probability, so the model is unsure about it', 'Both are the same, because each row adds up to 1'], answer: 0, why: 'Margin = top − second. X: 0.34 − 0.33 = 0.01. Y: 0.60 − 0.39 = 0.21. The smallest gap is asked first, so X. (Least confidence also picks X: 1 − 0.34 = 0.66 against 0.40.)' },
    { q: 'On the digits at 60 labels the mean accuracy of random labelling is 84.9% (sd 2.4) and that of entropy is 80.3% (sd 4.2). What is the best conclusion?', options: ['On this data, at 60 labels entropy is behind random: the best strategy depends on the number of labels', 'Entropy is always worse than random labelling on every data set', 'The difference of 4.7 points is smaller than the sd, so it can be ignored', 'Random labelling must use a different test set, because entropy cannot be behind it'], answer: 0, why: 'The same 540 test images are used for every strategy. The gap (4.7 points) is larger than the sd of random (2.4) and about the sd of entropy (4.2), and it is shown in the mean of 20 runs. But it holds for this data and model: say "on this data". At 90% entropy also needed more labels (120 against 110).' },
    { q: 'The toy shows margin sampling ahead of random by 3.5 points at 12 labels. You race it on 100 new toys at 10 labels and find it ahead on 65 toys and behind on 30. What do you conclude?', options: ['It is ahead on average (+3.6 points) but not on every toy, so one toy cannot show how good it is', 'The strategy is broken, because it should be ahead on every toy', 'The 30 toys that are behind prove that random labelling is better', 'The race is unfair, because random labelling uses the labels of the test set'], answer: 0, why: 'Over 3,000 toys the mean gap at 10 labels was +3.1 points and 17 to 38 toys in each 100 were behind. Random labelling uses the same pool and start labels and is scored on fresh test points, so the race is fair. A positive mean with some losses is the normal picture.' }],
  teachback: { prompt: 'In two sentences, explain to a friend why you would compare active learning with random labelling on many toys, not on one.', model: 'One toy can be lucky: the default toy had margin 3.5 points ahead, but over 3,000 toys a set of 100 ranged from +1.9 to +4.7 points and about 3 toys in 10 were behind random. So the honest answer is the average gap and how often the strategy loses, not the gap on one toy.' },
  cheat: 'Active learning: fit, ask about the example you are least sure of, add the label, fit again. Least confidence = 1 − top; margin = top − second (small is unsure); entropy is high when flat. Compare with random labelling from the same start, averaged over orders. Digits, mean of 20 runs, for 90%: margin 80 labels, least confidence 100, random 110, entropy 120.'
};
