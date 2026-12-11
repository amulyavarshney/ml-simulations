// Lesson for semi-supervised/weak-and-noisy: keyword rules as cheap, imperfect labels (votes, ties, no rule; precision against coverage) and label noise (how a flipped share of the labels hurts logistic regression, a random forest and, on a toy, neighbour models differently).
module.exports = {
  idea: 'Labels need not come from a person. A <b>rule</b> can vote for a label cheaply, but it is sometimes wrong, and real labels are <b>noisy</b> too. Here 7 of 8 rule labels are right, and 20% flipped labels cost logistic regression 5.5 points.',
  why: 'A person labelling thousands of examples is slow and costly, so teams write quick rules, use old databases or ask a crowd. Those labels are cheaper and contain mistakes. You need to know how many mistakes a rule makes, how many examples it leaves unlabelled, and how much wrong labels hurt your model. The tickets and blobs are made up by us; the digits are real.',
  analogy: 'A sorting robot reads the post and puts each letter in a tray by looking for words: "invoice" goes to billing, "password" to accounts. It never gets tired and it labels everything in a second, but it cannot read meaning: a letter that says "do not refund me" still goes to billing. Some letters match two trays, and some match none. That is weak supervision.',
  vocab: [
    ['Weak label', 'A label made cheaply and imperfectly, for example by a keyword rule. It is not checked by a person, so some are wrong.'],
    ['Rule (labelling function)', 'A list of keywords and one label. If a ticket contains any keyword, the rule <b>votes</b> for its label. A rule that finds nothing says nothing.'],
    ['Vote, tie, no rule', 'The label with the most votes wins. Equal top votes are a tie. No vote at all is "no rule fired". A tie and a ticket with no rule have no label: they are missing, not wrong.'],
    ['Precision of the rules', 'Right labels divided by labels given: 7 ÷ 8 = 87.5%. It ignores the tickets that got no label.'],
    ['Coverage', 'Tickets that got a label divided by all tickets: 8 ÷ 10 = 80%. Raising coverage with more keywords usually lowers precision.'],
    ['Label noise', 'A training label that is wrong. Here a share of the labels is flipped at random to another class. The test labels stay clean.'],
    ['Flipped share', 'The chance that a training label is changed: 0%, 10%, 20%, 30% or 40% on the digits. At 40% only 3 labels in 5 are still right.'],
    ['Copying and averaging', 'A 1-nearest-neighbour model copies the label of one point, so it copies mistakes. 15 neighbours, or a forest of trees, average many labels and outvote a few mistakes.']],
  steps: [
    { h: 'Rules are labels you do not have to pay for', p: 'You have ten support tickets and want to know the topic of each: billing, account, bug or other. We know the true topic, the rules do not. A <b>rule</b> is a list of keywords and one label. "refund" or "charged" means billing. Writing the three rules takes a minute, and they label every ticket at once. The price is that a rule reads words, not meaning.' },
    { h: 'Votes, ties and tickets with no rule', p: 'Each rule that finds one of its keywords in a ticket gives one <b>vote</b> for its label. The label with the most votes wins. If the two highest vote counts are equal, it is a <b>tie</b> and the ticket has no label. If no rule fires, the ticket has no label either. Ticket 3 ("The app crashes when I open the refund page") gets one vote for billing and one for bug: a tie.' },
    { h: 'The default numbers', p: 'The three deck rules label <b>8 of 10</b> tickets. 7 labels are right and 1 is wrong: ticket 9 ("Please do not refund me ...") contains "refund", but its true topic is other. One ticket is a tie and one (ticket 10, "Great app, thank you") has no rule. <b>Precision</b> is 7 ÷ 8 = 87.5%. <b>Coverage</b> is 8 ÷ 10 = 80%. Ten tickets is far too few to trust these percentages: one ticket moves precision by about 12 points.' },
    { h: 'Edit a rule and watch both numbers', p: 'Delete the billing rule: 5 tickets are labelled, all 5 right, 0 wrong, 5 have no rule. Precision rises to 100%, but coverage falls to 50%. Add the keyword "app" to billing: ticket 10 now gets a wrong billing label (9 labelled, 7 right, 2 wrong). Add "email": two good account labels become ties (6 labelled, 5 right, 1 wrong, 3 ties). The keyword "please" changes nothing, because both tickets with "please" already vote billing.' },
    { h: 'How the match works', p: 'Keywords are plain text, not regular expressions (the deck writes <code>refund|charged</code>; here it is the list "refund, charged"). Capital letters do not matter and spaces around a keyword are ignored. A keyword matches anywhere in the ticket, <b>even inside a longer word</b>: "charge" matches "Charged". The other way round fails: the keyword "refunded" does not match the word "refund". With only "charge" in the billing rule: 6 labelled, 6 right, 4 with no rule.' },
    { h: 'Noisy labels: a share of the labels is wrong', p: 'Wrong labels come from tired annotators, old databases and rules. We copy this: each training label is flipped with a chosen chance to another class, and the model is tested on clean labels. On the digits you train on all 1,257 images. The numbers are the class numbers, the mean of 10 runs: logistic regression 96.5%, 93.1%, 91.0%, 88.3%, 85.2% and a random forest 98.7%, 98.6%, 97.8%, 96.6%, 94.4% at 0, 10, 20, 30 and 40% flipped.' },
    { h: 'Different models suffer differently', p: 'At 20% flipped, logistic regression loses 5.5 points (96.5 to 91.0) and the random forest only 0.9 (98.7 to 97.8). At 40% they lose 11.2 and 4.3. A forest averages many trees, so a few wrong labels are outvoted. This is one data set and random flips: real mistakes are often systematic (the same two digits mixed up), which is harder. Say "on this data".' },
    { h: 'The live toy: copying against averaging', p: 'The toy has two blobs and 200 training points. 1-nearest-neighbour copies single labels, so every flipped label makes a small wrong island. On 200 toys at 20% flipped, 1-NN averaged 75.8% (lowest toy 69.0, highest 81.4), 15-NN 93.9% (88.1 to 96.5) and logistic regression 94.2% (90.8 to 96.8). Here logistic regression is the most robust: the ranking of the digits did not carry over. Which model suffers depends on the model and the data.' }],
  example: {
    title: 'four tickets and three rules, votes by hand',
    setup: 'Rules: <b>billing</b> = refund or charged, <b>account</b> = password, login or email, <b>bug</b> = crash or slow. Four of the ten tickets, with the true topic that only we know. Every row was checked in Python (first snippet below).',
    table: { head: ['Ticket', 'Votes', 'Result', 'True topic', 'Verdict'], rows: [
      ['Charged twice this month, please fix', 'billing', 'billing', 'billing', 'right'],
      ['The app crashes when I open the refund page', 'billing + bug', 'tie', 'bug', 'no label'],
      ['Please do not refund me, I want my old plan back', 'billing', 'billing', 'other', 'wrong'],
      ['Great app, thank you', 'none', 'no rule', 'other', 'no label']] },
    walk: [
      'Ticket 1 contains "charged": one vote for billing, nothing else fires, so the result is billing. The true topic is billing: right.',
      'Ticket 2 contains "crash" (bug) and "refund" (billing). One vote each, equal, so it is a tie. The ticket has no label, although "bug" was the truth. A tie is a missing label, not a wrong one.',
      'Ticket 3 contains "refund", so the rule votes billing. The customer does not want a refund and the true topic is other: the label is wrong. A rule reads the word, not the meaning.',
      'Ticket 4 contains none of the seven keywords, so no rule fires. It has no label. More keywords could label it, but a keyword such as "app" would label it billing, which is wrong.',
      'Across these four: 2 tickets labelled, 1 right and 1 wrong, 1 tie, 1 no rule. On all ten tickets the numbers are 8 labelled, 7 right, 1 wrong, 1 tie and 1 no rule.'],
    result: 'Precision (right ÷ labelled) and coverage (labelled ÷ all) tell different stories. Deleting the billing rule gives precision 100% and coverage 50%: always read both.' },
  read: [
    ['Rule cards (Rule 1, Rule 2, ...)', 'Each rule has a text box for its keywords (separate them with commas), a menu for the label it votes for, and a Delete button. Under the menu the page says on which tickets the rule votes. The cards are numbered again when you delete one.'],
    ['Buttons under the rules', '<b>Add a rule</b> (up to 8), <b>Reset to the deck rules</b>, and two tries that add the keyword "app" or "email" to the billing rule.'],
    ['Legend: billing, account, bug, other', 'A label has a colour and a shape: billing is a blue circle, account an orange triangle, bug a green square, other a yellow diamond.'],
    ['Readouts and the strip of ten boxes', 'Tickets with a label, right, wrong, tie, no rule and the share of given labels that are right. The strip shows each ticket: ✓ right, ✗ wrong, = tie, - no rule.'],
    ['Table: deck rules against your rules', 'Five counts for the deck rules and for yours, and the change. Green is a change in the good direction, red in the bad one.'],
    ['The ten tickets, one by one', 'The words that matched are highlighted, in the colour of the label they vote for, with the rule number as a small raised number. VOTES lists each vote, RESULT the winning label (or tie, or no rule), TRUE the true topic, and a tick or cross says right or wrong. "(deck rules: ...)" shows what the deck rules gave for a ticket you have changed.'],
    ['Slider: share of the training labels that are flipped', '0 to 40% in steps of 5. It moves the line on the digits plot and flips labels in the toy below. The pinned digits runs exist at 0, 10, 20, 30 and 40% only; at 25% the page says so and shows the two neighbours.'],
    ['Plot and table: Real digits', 'Green squares: logistic regression. Purple triangles (dashed line): random forest. The bands are ± 1 sd of the 10 runs. The vertical dashed line is the slider. The table lists the five measured shares and the points each model loses.'],
    ['Toy plot: points and boundary', 'Each point has the colour and shape of the label it carries (blue circle: class A, orange triangle: class B). A red cross marks a flipped label. The background is what the chosen model predicts and the solid line is its boundary. The seg above the plot chooses the model; the check box hides the red crosses.'],
    ['Toy table and curves', 'Test accuracy of logistic regression, 15-NN and 1-NN with clean labels and at the chosen share, and the curve of each model over all shares for this toy. The dotted line is the rule that knows the recipe (feature 1 above 0).'],
    ['Measure on 100 new toys', 'A fresh run: 100 new toys at the chosen share, the three models, with the mean ± sd, the lowest and highest toy and the loss against clean labels. The first press after loading the page always gives the same numbers.']],
  experiments: [
    { do: 'Press an answer in <b>Predict first</b> (the rules). Then press <b>Delete</b> on Rule 1.', see: 'The readouts change from 8, 7, 1, 1, 1 to <b>5 labelled, 5 right, 0 wrong, 0 tie, 5 no rule</b>, and the share right goes to 100.0% (5 of 5). The no-rule tickets are 1, 4, 7, 9 and 10. Ticket 3 is now a bug label (right): without the billing vote it is no longer a tie.', why: 'The billing rule caused the only wrong label (ticket 9) and the tie (ticket 3), but it also labelled tickets 1, 4 and 7 correctly. Dropping it raises precision and halves coverage.' },
    { do: 'Press <b>Reset to the deck rules</b>, then <b>Try: add "app" to billing</b>. Reset again and press <b>Try: add "email" to billing</b>.', see: '"app": 9 labelled, 7 right, 2 wrong, 1 tie, 0 no rule, 77.8% (7 of 9); ticket 10 "Great app, thank you" is now labelled billing (wrong). "email": 6 labelled, 5 right, 1 wrong, 3 ties, 1 no rule; tickets 2, 3 and 5 are ties.', why: 'A wrong vote can add a wrong label ("app" on a ticket that had none) or cancel a right one ("email" gives the account tickets 2 and 5 a billing vote, so billing and account tie).' },
    { do: 'Reset. In Rule 1, type <b>, please</b> after the keywords. Then replace Rule 1 by <b>charge</b>.', see: 'With "please": nothing changes and the page says "No ticket changed". With only "charge" (a part of the word "Charged"): 6 labelled, 6 right, 0 wrong, 0 tie, 4 no rule. Tickets 1, 3, 7 and 9 lose their billing vote.', why: '"please" is already matched by the vote of "refund" or "charged" in both tickets that contain it. "charge" matches "Charged" because a keyword is found inside a longer word, but it no longer matches "refund".' },
    { do: 'Set the slider to <b>20%</b> (the default) and read the digits callout and the toy callout. Then set it to <b>40%</b>.', see: 'Digits at 20%: logistic regression 91.0% (5.5 points below 96.5%), random forest 97.8% (0.9 below 98.7%). At 40%: 85.2% and 94.4%. Toy at 20% (40 of 200 labels flipped): logistic regression 93.4%, 15-NN 92.6%, 1-NN 75.6%. At 40% (80 flipped): 78.6%, 73.1% and 59.5%.', why: 'The digits and the toy disagree about who is robust: the logistic regression on the digits has 650 weights to fit, the toy one has 3. 1-NN copies every wrong label, so it loses most in the toy.' },
    { do: 'Set the slider back to 20%, choose <b>1 nearest neighbour</b> under <i>Show the boundary of</i>, and switch <b>Mark the flipped labels</b> off and on.', see: 'The boundary is torn into small islands around single points. Most islands sit on a red cross, a flipped label. With logistic regression chosen the boundary is one straight line.', why: '1-NN predicts the label of the closest training point, so a flipped label turns the space around it to the wrong class. A straight line cannot make islands.' },
    { do: 'Press <b>Measure on 100 new toys</b> at 20% (the first press after loading the page).', see: 'Logistic regression 94.3% ± 1.3 (lowest toy 87.1, highest 96.6), 15-NN 94.1% ± 1.4 (89.0 to 96.6), 1-NN 75.6% ± 2.3 (69.5 to 80.6). With clean labels they were 95.1%, 95.1% and 93.0%. Logistic regression beat 1-NN on 100 of 100 toys.', why: 'One toy can mislead (at 40% the default toy gave logistic regression 78.6%). Over many toys the gap between 1-NN and the other two is large and steady, and the spread of the toys shows how far one toy can sit from the mean.' }],
  remember: [
    { tag: 'Formula in words', text: '<b>Precision: right labels ÷ labels given. Coverage: labels given ÷ all examples.</b> A rule can raise one by lowering the other.' },
    { tag: 'Rule of thumb', text: 'A tie and "no rule" are missing labels, not mistakes. Count wrong labels, ties and gaps separately.' },
    { tag: 'Sanity check', text: 'Quote the denominator. "7 right" means little: 7 of 8 labelled, 8 of 10 tickets. With ten tickets one ticket moves precision by about 12 points.' },
    { tag: 'Trick', text: 'Before you trust a keyword, read the tickets it matches. "app" matches "Great app, thank you"; "email" matches two account tickets.' },
    { tag: 'Picture', text: 'A model that <b>copies</b> (1-NN) makes an island around every wrong label. A model that <b>averages</b> (15-NN, a forest) outvotes a few mistakes.' },
    { tag: 'Link to code', text: '<code>flip = rng.random(n) &lt; 0.2</code> picks the labels to change; <code>(y[flip] + rng.integers(1, 10, flip.sum())) % 10</code> moves each to a different digit. Fit on the noisy labels, score on the clean test set.' }],
  mistakes: [
    { wrong: '"A tie means the rules got the ticket wrong."', right: 'A tie has no label at all. Ticket 3 is a tie between billing and bug; its true topic is bug, but the rules gave no label, so it counts as missing, not wrong.' },
    { wrong: '"Precision 100% means the rules are good."', right: 'After deleting the billing rule, 5 of 5 labels are right, but 5 of the 10 tickets have no label. Always read coverage next to precision.' },
    { wrong: '"More keywords always label more tickets correctly."', right: 'Adding "app" labels ticket 10 and is wrong (2 wrong labels). Adding "email" turns two right labels into ties. Each new keyword can add a wrong vote.' },
    { wrong: '"Label noise hurts every model the same."', right: 'On the digits at 20% flipped logistic regression loses 5.5 points and the random forest 0.9. On the toy 1-NN loses about 17 points and logistic regression about 1.' },
    { wrong: '"The toy proves logistic regression is robust to noise."', right: 'The toy has 3 weights and symmetric flips. The digits version has 650 weights and the same model lost 11.2 points at 40%. Which model is robust depends on the data and the model.' }],
  code: [
    {
      title: 'Votes, ties and no rule with regular expressions',
      py: `import re
rules = {"billing": r"refund|charged", "account": r"password|login|email", "bug": r"crash|slow"}
tickets = [("Charged twice this month, please fix", "billing"), ("The app crashes when I open the refund page", "bug"),
           ("Please do not refund me, I want my old plan back", "other"), ("Great app, thank you", "other")]
for text, truth in tickets:
    votes = [lab for lab, pat in rules.items() if re.search(pat, text, re.I)]   # one vote for every rule that matches
    result = votes[0] if len(votes) == 1 else ("tie" if votes else "no rule")
    print(f"{result:8s} truth={truth:8s} votes={votes}")`,
      out: `billing  truth=billing  votes=['billing']
tie      truth=bug      votes=['billing', 'bug']
billing  truth=other    votes=['billing']
no rule  truth=other    votes=[]`,
      walk: [
        ['rules = {"billing": r"refund|charged", ...}', 'One regular expression per label. <code>refund|charged</code> means "refund or charged". The <code>r</code> before the quote marks a raw string.'],
        ['re.search(pat, text, re.I)', 'Finds the pattern anywhere in the text, even inside a longer word. <code>re.I</code> ignores capital letters. This is the same rule as the page, with keywords written as a pattern.'],
        ['votes = [lab for lab, pat in rules.items() if ...]', 'A list of the labels whose rule matched: one vote for each such rule.'],
        ['result = votes[0] if len(votes) == 1 else (...)', 'One vote: that label wins. No votes: "no rule". Two or more votes: "tie" (here each label has only one rule, so two votes are always a tie).'],
        ['The output', 'Row 1 is right. Row 2 is a tie, so no label. Row 3 is a wrong label (truth is other). Row 4 has no rule. This is the table of the worked example.']],
      tip: 'The deck code uses regular expressions; the page uses a plain list of words. For simple words they give the same labels.'
    },
    {
      title: 'Flip 20% of the digit labels and fit two models',
      py: `import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
X, y = load_digits(return_X_y=True); X = X / 16
Xp, Xt, yp, yt = train_test_split(X, y, test_size=0.3, stratify=y, random_state=12)
rng = np.random.default_rng(3000); flip = rng.random(len(yp)) < 0.2        # about 1 label in 5 is flipped
yn = yp.copy(); yn[flip] = (yn[flip] + rng.integers(1, 10, flip.sum())) % 10   # to one of the 9 other digits
for name, make in [("logistic regression", lambda: LogisticRegression(C=10, max_iter=1000)), ("random forest", lambda: RandomForestClassifier(200, random_state=0))]:
    print(f"{name:20s} clean {make().fit(Xp, yp).score(Xt, yt):.3f}  with {flip.sum()} flipped {make().fit(Xp, yn).score(Xt, yt):.3f}")`,
      out: `logistic regression  clean 0.965  with 248 flipped 0.893
random forest        clean 0.987  with 248 flipped 0.978`,
      walk: [
        ['train_test_split(..., random_state=12)', 'The same split as the class: 1,257 training images and 540 test images, with every digit in both.'],
        ['flip = rng.random(len(yp)) < 0.2', 'For every training label, a random number from 0 to 1. Where it is below 0.2 the label is flipped: 248 of 1,257 here, about 20%.'],
        ['(yn[flip] + rng.integers(1, 10, flip.sum())) % 10', 'Add 1 to 9 to the digit and wrap round at 10: a different digit, never the same one. The test labels <code>yt</code> are not touched.'],
        ['make().fit(Xp, yn).score(Xt, yt)', 'Train on the noisy labels, score on the clean test images. <code>make()</code> builds a new model each time.'],
        ['The output', 'This is one run (the first of the class\'s 10). Logistic regression falls from 0.965 to 0.893, the forest from 0.987 to 0.978. The class mean at 20% is 0.910 and 0.978: one run can sit about one sd away.']],
      tip: 'The page shows the mean of 10 runs, because one noise draw is not enough: the sd of logistic regression at 20% is 1.7 points.'
    },
    {
      title: 'Copying against averaging on a toy',
      py: `import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
rng = np.random.default_rng(18)
def blobs(n):                                   # two blobs of n points, centres (-2, 0) and (2, 0), spread 1.2
    return np.r_[rng.normal([-2, 0], 1.2, (n, 2)), rng.normal([2, 0], 1.2, (n, 2))], np.r_[np.zeros(n), np.ones(n)]
X, y = blobs(100); Xt, yt = blobs(400)           # 200 training points, 800 clean test points
order = rng.permutation(200)                     # the first 40 of this order are flipped at 20%, the first 80 at 40%
for share in [0.0, 0.2, 0.4]:
    yn = y.copy(); k = int(share * 200); yn[order[:k]] = 1 - yn[order[:k]]
    acc = [m.fit(X, yn).score(Xt, yt) for m in (LogisticRegression(C=10), KNeighborsClassifier(15), KNeighborsClassifier(1))]
    print(f"{share:.0%} flipped ({k:2d} labels): LR {acc[0]:.3f}  15-NN {acc[1]:.3f}  1-NN {acc[2]:.3f}")`,
      out: `0% flipped ( 0 labels): LR 0.953  15-NN 0.955  1-NN 0.925
20% flipped (40 labels): LR 0.959  15-NN 0.920  1-NN 0.725
40% flipped (80 labels): LR 0.945  15-NN 0.781  1-NN 0.580`,
      walk: [
        ['def blobs(n)', 'Two blobs of n points: centres (−2, 0) and (2, 0), spread 1.2. The labels are 0 and 1. The recipe is the page\'s, but numpy draws other random numbers, so the numbers differ from the page.'],
        ['order = rng.permutation(200)', 'A random order of the 200 training points. The first 40 are flipped at 20%, and the first 80 (including those 40) at 40%: more noise only adds flips.'],
        ['yn[order[:k]] = 1 - yn[order[:k]]', 'Flip the label of the chosen points: 0 becomes 1 and 1 becomes 0. The test labels stay clean.'],
        ['KNeighborsClassifier(15), KNeighborsClassifier(1)', 'Predict by the majority label of the 15 nearest training points, or copy the label of the single nearest one.'],
        ['The output', '1-NN falls from 0.925 to 0.725 to 0.580: it copies the flips. 15-NN holds at 20% (0.920) and falls at 40% (0.781). Logistic regression stays near 0.95 on this draw. Other draws differ: on the page logistic regression ranges from 53.5% to 96.1% at 40% over 200 toys.']],
      tip: 'The same recipe on 200 toys with the page code gave, at 40% flipped, means of 86.9% (logistic regression), 75.0% (15-NN) and 58.7% (1-NN). One draw is a story; many draws are a result.'
    }],
  check: [
    { q: 'The rules label 8 of 10 tickets: 7 right, 1 wrong. One more ticket is a tie and one has no rule. Which statement is correct?', options: ['One label is wrong; the tie and the ticket with no rule are missing labels, not wrong ones', 'Three tickets have a wrong label: the wrong one, the tie and the one with no rule', 'The rules are 70% accurate because 7 of the 10 tickets are right, and precision is not defined', 'The tie counts as right when one of the two tied labels is the true topic'], answer: 0, why: 'A tie and "no rule" give no label, so they are gaps. Precision = right ÷ labelled = 7 ÷ 8 = 87.5%, and coverage = 8 ÷ 10 = 80%. Ticket 9 is the only wrong label.' },
    { q: 'On the digits, 20% of the training labels are flipped. Clean accuracy was 96.5% (logistic regression) and 98.7% (random forest); at 20% they are 91.0% and 97.8%. Which statement is true?', options: ['Logistic regression lost 5.5 points and the random forest 0.9 points: on this data the forest is more robust', 'Both models lost about the same, because the labels are wrong for both', 'The random forest lost more, because its accuracy was higher to begin with', 'The 20% flip made the test labels wrong, which is why logistic regression fell'], answer: 0, why: '96.5 − 91.0 = 5.5 and 98.7 − 97.8 = 0.9. Only the training labels are flipped; the 540 test labels are clean. The result is for this data and these two models.' },
    { q: 'On the toy with 20% of the training labels flipped, the 1-nearest-neighbour model fell to about 76% while logistic regression stayed near 94%. What is the best explanation?', options: ['1-NN copies the label of the single closest point, so every wrong label makes a small wrong island', 'Logistic regression always ignores noisy labels, so it never loses accuracy', '1-NN has too few training points to compute a distance', 'The flipped labels were all in the test set, which hurts 1-NN most'], answer: 0, why: 'With one neighbour the wrong label of a point decides the prediction around it. Logistic regression fits one smooth line and outvotes a few wrong labels. It is not noise-proof: at 40% it ranged from 53.5% to 96.1% over 200 toys, and on the digits it lost more than the forest.' }],
  teachback: { prompt: 'In two sentences, explain to a friend why a set of rules that labels only 5 of 10 tickets, all 5 right, is not automatically better than rules that label 8 tickets with 7 right.', model: 'Precision (5 of 5 = 100%) says the labels given are right, but half of the tickets still have no label, so coverage is only 50%. The other rules label 8 tickets and are wrong once, so you get more labels for a small cost: which is better depends on how many labels you need and how much a wrong label hurts.' },
  cheat: 'Rules vote: most votes wins, equal top votes tie, no vote is no rule. Ties and gaps are missing labels, not wrong ones. Precision = right ÷ labelled; coverage = labelled ÷ all. Deck rules: 8 of 10 labelled, 7 right. Flipped training labels cost logistic regression 5.5 points at 20% and the forest 0.9 (digits, mean of 10 runs). Copying models (1-NN) lose most; check on your data.'
};
