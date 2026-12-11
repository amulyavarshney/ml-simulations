// Lesson for semi-supervised/uncertainty-sampling. Every number comes from numpy or scikit-learn 1.9, from the class numbers in pinned12.js, or from the page (checked in a browser).
// The three probability rows A, B, C are a TOY made by us. The digits are real data (scikit-learn's 8 by 8 digits).
module.exports = {
  idea: 'When a person can label only a few items, ask about the ones the model is least sure of. Three measures turn a row of class probabilities into one "unsureness" number: <b>least confidence</b>, <b>margin</b> and <b>entropy</b>. They can pick different items.',
  why: 'Every label costs someone\'s time. Asking about an item the model already gets right teaches it almost nothing. Asking about an item it is torn on tells it something new. But the three measures disagree: on the same three items, two of them ask about B and one asks about C.',
  analogy: 'A teacher can check only one exam script before the bell. She can pick the script where the best answer looks shakiest (least confidence), where two answers are neck and neck (margin), or where the answers are spread over many options (entropy). Each rule is sensible. Each can pick a different script.',
  vocab: [
    ['Oracle', 'The person (or process) that gives the true label when you ask. Every question costs time or money.'],
    ['Class probabilities', 'The row of numbers a model gives for one item: one per class, adding up to 1. For three classes, for example (0.40, 0.35, 0.25).'],
    ['Least confidence', '<span class="eq">1 − (highest probability)</span>. A big value means unsure. It looks only at the top class.'],
    ['Margin', '<span class="eq">highest − second highest probability</span>. A <b>small</b> value means unsure: the top two are close. It looks at the top two classes.'],
    ['Entropy', '<span class="eq">−Σ p ln p</span>, in nats (natural-log units). It is 0 for a sure row and ln 3 = 1.099 for three equal classes. It looks at every class.'],
    ['Torn', 'A prediction whose top two classes have almost the same probability: a margin near 0.'],
    ['Uncertainty sampling', 'Choose the next item to label with one of the three measures: the item with the highest least confidence, the smallest margin or the highest entropy.'],
    ['Active learning', 'The loop: train, score the unlabelled items, ask the oracle about the most unsure ones, add those labels, train again.']],
  steps: [
    { h: 'The problem', p: 'You have 1,257 unlabelled handwritten digit images and only enough money for a few labels. A model trained on 10 labelled images, one per digit, gets <b>52.6%</b> of the test images right. Which image should the oracle label next? A random pick often lands on an image the model already gets right.' },
    { h: 'A model that gives probabilities', p: 'A logistic regression gives each image a row of probabilities, one per class. Take three made-up rows over three classes (a <b>TOY made by us</b>): <b>A</b> = (0.90, 0.05, 0.05) is almost sure. <b>B</b> = (0.40, 0.35, 0.25) is unsure, with three classes in play. <b>C</b> = (0.50, 0.49, 0.01) is a tie between two classes.' },
    { h: 'Least confidence: look at the top', p: 'Take 1 minus the highest probability. A: 1 − 0.90 = <b>0.10</b>. B: 1 − 0.40 = <b>0.60</b>. C: 1 − 0.50 = <b>0.50</b>. The biggest value is the most unsure, so least confidence asks about <b>B</b>.' },
    { h: 'Margin: look at the top two', p: 'Take the highest minus the second highest. A: 0.90 − 0.05 = <b>0.85</b>. B: 0.40 − 0.35 = <b>0.05</b>. C: 0.50 − 0.49 = <b>0.01</b>. Here the <b>smallest</b> value is the most unsure, so margin asks about <b>C</b>: it is almost a coin toss between class 1 and class 2.' },
    { h: 'Entropy: look at every class', p: 'Entropy is <span class="eq">−Σ p ln p</span>. It is large when the probability is spread over many classes. A: <b>0.394</b>. B: <b>1.081</b>. C: <b>0.742</b>. The biggest value wins, so entropy asks about <b>B</b>. For three classes the largest possible value is ln 3 = 1.099 (all three equal).' },
    { h: 'Why they disagree', p: 'Each measure reads a different part of the row. Least confidence reads only the top number, so it cannot see how close the second class is. Raise C\'s second class from 0.49 to 0.50 and its margin goes to 0.00, but its least confidence stays 0.50. On the real digits the three measures also send different images: among each measure\'s top 20, least confidence and margin share 5, least confidence and entropy 13, margin and entropy 1.' },
    { h: 'Use it in a loop, and know its limits', p: 'Active learning repeats: ask, get the labels, retrain. Class numbers on these digits (mean of 20 runs, start from 10 labels, add 10 per round): to reach 90% test accuracy margin needed <b>80</b> labels, least confidence 100, random labelling 110 and entropy 120. So no measure always wins: at 20 labels least confidence (63.7%) was behind random labelling (69.9%). The measures also trust the model\'s probabilities. A model that is confidently wrong is never asked about its mistakes.' }],
  example: {
    title: 'three items, three measures, by hand',
    setup: 'A model gives these class probabilities for three unlabelled items (a <b>TOY made by us</b>): A = (0.90, 0.05, 0.05), B = (0.40, 0.35, 0.25), C = (0.50, 0.49, 0.01). You can ask the oracle about one item.',
    table: { head: ['Item', 'Probabilities', 'Least confidence', 'Margin', 'Entropy'], rows: [
      ['A', '0.90, 0.05, 0.05', '0.10', '0.85', '0.394'],
      ['B', '0.40, 0.35, 0.25', '0.60', '0.05', '1.081'],
      ['C', '0.50, 0.49, 0.01', '0.50', '0.01', '0.742']] },
    walk: [
      'Least confidence is 1 − highest: A 0.10, B 0.60, C 0.50. The largest is B.',
      'Margin is highest − second highest: A 0.90 − 0.05 = 0.85, B 0.40 − 0.35 = 0.05, C 0.50 − 0.49 = 0.01. The smallest is C.',
      'Entropy of A: <span class="eq">0.90 ln 0.90</span> gives 0.0948 and each 0.05 gives 0.1498, so 0.0948 + 0.1498 + 0.1498 = <b>0.394</b> (the signs are flipped so that the sum is positive).',
      'Entropy of B: 0.3665 + 0.3674 + 0.3466 = <b>1.081</b>. Entropy of C: 0.3466 + 0.3495 + 0.0461 = <b>0.742</b>. The largest is B, so entropy agrees with least confidence.',
      'Who asks about what: least confidence B, margin C, entropy B. Two measures say B and one says C.',
      'Now move C\'s second class from 0.49 up to 0.50, so its third class becomes 0.00. Least confidence of C stays <b>0.50</b>, the margin falls to <b>0.00</b> and the entropy becomes 0.693 = ln 2. Margin has noticed the tie, least confidence has not.'],
    result: 'Same three rows, two different answers: B by least confidence and entropy, C by margin. Neither is wrong. Asking about C settles a tie between two classes. Asking about B chooses among three. Which question helps the model more depends on the model and the data, so compare the measures, do not assume one.' },
  read: [
    ['Three cards, A, B and C', 'The model\'s probabilities for three classes. The bars show each probability. The tags "1st" and "2nd" mark the highest and the second highest. Move the sliders for class 1 and class 2: class 3 takes what is left, so each card adds up to 1.00.'],
    ['Line "least conf. … margin … entropy …" on a card', 'The three numbers of that item. A diamond ◆ after a number means this item is the one that measure asks about.'],
    ['Table "The three measures for the three items"', 'The same numbers for all three items. The cell with ◆ (bold and green) is the item that measure asks about.'],
    ['Sentences "Least confidence asks about …"', 'The same answer in words. "A tie between A and C" appears when two items have the same value.'],
    ['Probability triangle', 'One point per item. The bottom left corner is "sure of class 1", the bottom right is "sure of class 2", the top is "sure of class 3". The middle is a three-way tie. Drag a point, or click the plot and press arrow keys (keys A, B and C choose the item).'],
    ['Shade the triangle by …', 'Darker means that measure says "ask first". Least confidence and entropy are darkest in the middle. Margin is darkest along the dashed lines.'],
    ['Dashed lines in the triangle', 'Where the two highest classes tie, so the margin is 0. They run from the middle to the middle of each side.'],
    ['Black ring', 'The item that the measure you chose to shade by asks about.'],
    ['Panel "Who asks about what"', 'The same three answers, plus whether the measures agree, and the numbers of the selected item.'],
    ['Torn and Sure images', 'Real digits from the class figure: the model trained on 10 labelled images, one per digit. Under each image: its true digit, its two best guesses with their probabilities, and its margin.'],
    ['Three lists "Ask the model yourself"', 'This page fits the same model again and scores all 1,247 other images. Each list shows the 5 images that one measure would send to the oracle. A thick outline marks an image that is in the class figure.']],
  experiments: [
    { do: 'Change nothing. Read the three cards, the table and the three sentences. Then answer the predict-first question.', see: 'Least confidence: A 0.10, B 0.60, C 0.50, so it asks about <b>B</b>. Margin: 0.85, 0.05, 0.01, so it asks about <b>C</b>. Entropy: 0.394, 1.081, 0.742, so it asks about <b>B</b>. The panel "Who asks about what" says "least confidence and entropy agree, margin differs".', why: 'Least confidence and entropy are large for B, whose probability is spread over three classes. Margin is small for C, whose top two classes are almost equal.' },
    { do: 'Click the slider "C, class 2" and press the right arrow key once, so it moves from 0.49 to 0.50.', see: 'Card C reads 0.50 / 0.50 / 0.00. Its margin goes to <b>0.00</b>, its least confidence stays <b>0.50</b>, and its entropy becomes 0.693. Margin still asks about C.', why: 'The top probability did not change, so least confidence cannot see that class 2 caught up. Margin is the gap between the top two, so it drops to 0.' },
    { do: 'Press "Back to the class rows A, B, C". Set "A, class 1" to 0.34 and "A, class 2" to 0.33.', see: 'A becomes 0.34 / 0.33 / 0.33. Least confidence now asks about <b>A</b> (0.66), entropy asks about <b>A</b> (1.099), and margin says "a tie between A and C" (both 0.01).', why: 'A is nearly a three-way tie, the most unsure row for least confidence (it is close to 2/3) and for entropy (it is close to ln 3 = 1.099). Its margin is 0.34 − 0.33 = 0.01, the same as C, so the page reports a tie.' },
    { do: 'Press "Back to the class rows A, B, C". Set "B, class 1" to 0.40 and "B, class 2" to 0.40.', see: 'B becomes 0.40 / 0.40 / 0.20. Margin of B is <b>0.00</b>, which is smaller than C\'s 0.01, so margin now asks about <b>B</b>. All three measures agree on B (least confidence 0.60, entropy 1.055).', why: 'B now has a tie for the top. Margin always asks about the item whose top two are closest, so the answer moves from C to B. The measures can agree or split depending on the rows.' },
    { do: 'Under "Shade the triangle by" click <b>Least confidence</b>, then <b>Margin</b>, then <b>Entropy</b>. Watch the black ring.', see: 'With least confidence and entropy the shade is darkest in the middle and the ring is on B. With margin the shade is darkest along the three dashed lines and the ring is on C.', why: 'Least confidence is largest at the three-way tie. Entropy is largest there too. Margin is 0 along the dashed lines, wherever the top two classes tie, even with a small third class.' },
    { do: 'Scroll to "Real digits". Look at the three torn images and the three sure images. Then read the note under the three lists in "Ask the model yourself".', see: 'The torn images are all true 5s. Their two best guesses are 0 and 7 (0.296 and 0.296), 5 and 0 (0.190 and 0.189), and 0 and 7 (0.265 and 0.265). The sure images have a top probability of 0.907, 0.889 and 0.895. Among the top 20 of each list, least confidence and margin share <b>5</b>, least confidence and entropy <b>13</b>, margin and entropy <b>1</b>. The three torn 5s are number 2, 8 and 1 in the margin list, but 302, 17 and 202 for least confidence.', why: 'The model has seen only one 5, so it splits its guess for these 5s between two other digits. Margin finds these ties first. Least confidence and entropy rank high the images that are spread over many digits, such as the 8s in their lists.' }],
  remember: [
    { tag: 'Picture', text: 'Least confidence asks "how shaky is the winner?", margin asks "how close is the runner-up?", entropy asks "how many classes are in play?".' },
    { tag: 'Trick', text: '<b>Margin is the one that flips.</b> Ask about the biggest least confidence, the biggest entropy, but the <b>smallest</b> margin.' },
    { tag: 'Sanity check', text: 'A sure row (1, 0, 0) gives least confidence 0, margin 1, entropy 0. A three-way tie gives 0.667, 0 and 1.099 (= ln 3). Every real row lies between these two.' },
    { tag: 'Rule of thumb', text: 'Two classes only? The three measures always pick the same item. They split when there are three or more classes.' },
    { tag: 'Rule of thumb', text: 'Compare the measures on your own data, with random labelling as the baseline. On these digits margin needed 80 labels to reach 90%, random 110, but entropy 120.' },
    { tag: 'Link to code', text: '<code>np.sort(P, axis=1)</code> puts each row in order, so the last column is the highest and the one before is the second highest. <code>np.argsort(-score)</code> lists the items from the most unsure.' }],
  mistakes: [
    { wrong: '"A small margin means the model is confident."', right: 'The opposite: a small margin means the top two classes are close, so the model is torn. Margin is the one measure where small means unsure.' },
    { wrong: '"The three measures always choose the same item."', right: 'On rows A, B and C they split two to one. On the digits, the top 20 lists share 5, 13 and 1 images.' },
    { wrong: '"Margin always wins."', right: 'On these digits margin reached 90% with 80 labels, but entropy needed 120, more than random labelling (110). With another model or data set the order can change.' },
    { wrong: '"If the model is sure, it is right."', right: 'Confidence is informative but not a guarantee. With 10 labels, the 100 images the model is most sure of were 90% right, and the 100 it is least sure of only 25% right. The 10 wrong ones among the sure 100 are never asked about.' }],
  code: [
    {
      title: 'The three measures for rows A, B and C',
      py: 'import numpy as np\n\nP = np.array([[0.90, 0.05, 0.05], [0.40, 0.35, 0.25], [0.50, 0.49, 0.01]])   # rows A, B, C\ntop2 = np.sort(P, axis=1)[:, ::-1][:, :2]            # the two biggest probabilities per row\nleast_conf = 1 - top2[:, 0]\nmargin = top2[:, 0] - top2[:, 1]\nentropy = -(P * np.log(P)).sum(axis=1)\nfor name, row in zip("ABC", np.c_[least_conf, margin, entropy]):\n    print(name, np.round(row, 3))\nprint("asks about:", "ABC"[least_conf.argmax()], "ABC"[margin.argmin()], "ABC"[entropy.argmax()])',
      out: 'A [0.1   0.85  0.394]\nB [0.6   0.05  1.081]\nC [0.5   0.01  0.742]\nasks about: B C B',
      walk: [
        ['np.sort(P, axis=1)', 'Sorts each row from small to large. <code>axis=1</code> means "along the columns", so every row is sorted on its own.'],
        ['[:, ::-1][:, :2]', '<code>::-1</code> reverses each row, so the biggest comes first. <code>:2</code> keeps the first two columns: the highest and the second highest.'],
        ['-(P * np.log(P)).sum(axis=1)', '<code>np.log</code> is the natural logarithm. Multiply by p, add along each row, and flip the sign to get entropy in nats.'],
        ['np.c_[least_conf, margin, entropy]', 'Glues the three vectors side by side as columns, so each row of the result holds the three numbers of one item.'],
        ['argmax() and argmin()', 'The position of the largest (or the smallest) value. Entropy and least confidence use <code>argmax</code>, margin uses <code>argmin</code>.']],
      tip: 'If a probability is exactly 0, <code>np.log(0)</code> gives −inf and the entropy becomes nan. Add a tiny number such as 1e-12 inside the log when you score real model output.'
    },
    {
      title: 'A model trained on 10 labelled digit images',
      py: 'import numpy as np\nfrom sklearn.datasets import load_digits\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LogisticRegression\nX, y = load_digits(return_X_y=True)\nXp, Xt, yp, yt = train_test_split(X / 16.0, y, test_size=0.3, stratify=y, random_state=12)\nstart = [290, 638, 378, 767, 307, 61, 582, 672, 575, 705]    # one pool image per digit 0 to 9\nm = LogisticRegression(C=10, max_iter=3000).fit(Xp[start], yp[start])\nprint("test accuracy", round(m.score(Xt, yt), 4))\np = m.predict_proba(Xp)\nfor r in [580, 853]:                     # a torn image and a sure one\n    t = np.argsort(p[r])[::-1][:2]; print(r, "true", yp[r], "guesses", t, np.round(p[r][t], 3))',
      out: 'test accuracy 0.5259\n580 true 5 guesses [0 7] [0.296 0.296]\n853 true 6 guesses [6 4] [0.907 0.025]',
      walk: [
        ['load_digits(return_X_y=True)', 'The 1,797 handwritten digits as 64 pixel numbers (0 to 16) per image, and the true digit of each. Real data.'],
        ['train_test_split(..., test_size=0.3, stratify=y, random_state=12)', 'Splits into a pool of 1,257 images and a test set of 540. <code>stratify=y</code> keeps the digits in the same shares in both. <code>X / 16.0</code> scales the pixels to 0 to 1.'],
        ['start = [290, 638, ...]', 'The row numbers of the 10 pool images we label: one image of each digit. They are the class figure\'s start set.'],
        ['LogisticRegression(C=10, max_iter=3000).fit(Xp[start], yp[start])', 'Trains on those 10 images only. <code>C=10</code> is weaker regularisation than the default 1.'],
        ['m.predict_proba(Xp)', 'One row of 10 probabilities per image, adding up to 1. <code>np.argsort(p[r])[::-1][:2]</code> turns a row into its two best guesses.'],
        ['Image 580', 'The model\'s top two guesses are a tie: 0 and 7 at 0.296 each. The image is really a 5. Image 853 is a 6 and the model gives it 0.907.']],
      tip: 'Image 580 has a margin of about 0.0006: it is the first image the margin measure would ask about. This page and scikit-learn can order the next ones slightly differently, because scikit-learn stops its solver early.'
    },
    {
      title: 'Does "unsure" mean "wrong more often"?',
      py: 'import numpy as np\nfrom sklearn.datasets import load_digits\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LogisticRegression\nX, y = load_digits(return_X_y=True)\nXp, Xt, yp, yt = train_test_split(X / 16.0, y, test_size=0.3, stratify=y, random_state=12)\nstart = [290, 638, 378, 767, 307, 61, 582, 672, 575, 705]\nm = LogisticRegression(C=10, max_iter=3000).fit(Xp[start], yp[start])\nleft = np.delete(np.arange(len(Xp)), start)              # the 1,247 unlabelled images\np = m.predict_proba(Xp[left]); order = np.argsort(-p.max(axis=1))   # most sure first\nright = p.argmax(axis=1) == yp[left]\nprint("100 most sure, share right:", right[order[:100]].mean(), " 100 least sure:", right[order[-100:]].mean())',
      out: '100 most sure, share right: 0.9  100 least sure: 0.25',
      walk: [
        ['np.delete(np.arange(len(Xp)), start)', 'The row numbers of all pool images except the 10 we labelled: the images the oracle could still be asked about.'],
        ['p.max(axis=1)', 'The highest probability of each image: how sure the model is. <code>np.argsort(-...)</code> sorts from the most sure to the least sure (the minus sign reverses the order).'],
        ['p.argmax(axis=1) == yp[left]', 'The model\'s guess is the class with the highest probability. Compare it with the true digit (kept hidden from the model): True where right.'],
        ['right[order[:100]].mean()', 'Takes the 100 most sure images and averages the True/False values: the share that is right. <code>order[-100:]</code> takes the 100 least sure.']],
      tip: 'This check only works because you have the true digits. In real use you do not, which is why you ask the oracle.'
    }],
  check: [
    { q: 'A model gives an item the probabilities (0.60, 0.30, 0.10). What are its least confidence and its margin?', options: ['0.40 and 0.30', '0.60 and 0.30', '0.40 and 0.60', '0.30 and 0.40'], answer: 0, why: 'Least confidence = 1 − 0.60 = 0.40. Margin = 0.60 − 0.30 = 0.30. The margin uses the second highest probability (0.30), not the lowest.' },
    { q: 'Which item does <b>margin sampling</b> ask about: A = (0.55, 0.40, 0.05), B = (0.45, 0.45, 0.10), C = (0.70, 0.20, 0.10)?', options: ['Item A', 'Item B', 'Item C', 'No item: the margins are all equal'], answer: 1, why: 'The margins are A 0.55 − 0.40 = 0.15, B 0.45 − 0.45 = 0.00, C 0.70 − 0.20 = 0.50. The smallest margin, 0.00, belongs to B.' },
    { q: 'You raise the second class of an item from 0.49 to 0.50 and lower its third class from 0.01 to 0.00. The first class stays 0.50. What happens to its least confidence and its margin?', options: ['Least confidence stays 0.50, margin falls to 0.00', 'Both stay the same', 'Least confidence falls to 0.00, margin stays 0.01', 'Both fall to 0.00'], answer: 0, why: 'Least confidence is 1 − highest = 1 − 0.50 = 0.50, and the highest did not change. The margin is 0.50 − 0.50 = 0.00. Margin sees the tie, least confidence does not.' }],
  teachback: { prompt: 'In two sentences, explain to a friend why least confidence and margin can ask about different items, and name one reason not to trust a single measure blindly.', model: 'Least confidence only looks at the highest probability, while margin looks at the gap between the top two, so an item that is a coin toss between two classes has a small margin but a normal least confidence. No measure always wins: on the digits margin needed 80 labels to reach 90% while entropy needed 120, more than random labelling, so you should compare them on your own data.' },
  cheat: 'Uncertainty sampling asks the oracle about the most unsure unlabelled item. Least confidence = 1 − top probability (largest asks). Margin = top − second (smallest asks). Entropy = −Σ p ln p (largest asks). They can disagree: rows A, B, C give B, C, B. On the digits margin needed 80 labels for 90%, random 110, entropy 120.'
};
