// Lesson for semi-supervised/propagation-by-hand: label propagation and label spreading on a six-node graph (a toy made by us).
module.exports = {
  idea: `Label propagation passes labels along the edges of a graph. In every round, each unlabelled node takes the weighted average of its neighbours' scores, while the labelled nodes keep +1 and −1. Then the sign of a score is the predicted class.`,
  why: `A similarity graph links every example to its neighbours, labelled or not. Propagation is how 2 labels can reach thousands of unlabelled points without fitting a model. Doing it by hand on six nodes lets you see every number, and see what the bridge weight and alpha do, before a library hides the loop.`,
  analogy: `Two villages joined by a narrow bridge. One person in the first village says "yes" (+1), one in the second says "no" (−1). Each evening everybody else asks their neighbours and takes the average opinion, counting close friends fully and the bridge only a little. Soon each village leans the right way, although most people never met the two who know. A wider bridge makes the villages pull on each other, so nobody is as sure.`,
  vocab: [
    [`Node and edge weight`, `A node is one example. An edge joins two nodes, and its weight says how alike they are: 1 for close friends, 0.2 for a weak link, 0 for no link.`],
    [`Score`, `One number per node, between −1 and +1. A positive score means group A, a negative score group B, and 0 means "no idea yet". Its size says how sure the graph is.`],
    [`Round`, `One update of all free nodes at once. Round 0 is the start, round 1 uses the scores of round 0, and so on.`],
    [`Labelled node, clamped`, `A node whose label is known (here a1 = +1 and b3 = −1). Clamped means it keeps that value in every round.`],
    [`Bridge`, `The edge that joins the two groups, here between a3 and b1. Its weight is the slider on the page, 0.2 at the start.`],
    [`Label propagation`, `The rule of the page: free node = weighted average of its neighbours' scores, labelled nodes clamped.`],
    [`Label spreading (alpha)`, `A softer rule: a node mixes its neighbours' scores (share alpha) with its own start value (share 1 − alpha). Even a labelled node may change.`],
    [`Converged`, `The scores no longer change. On this page: the largest change in one round is below 0.000000001 (1e-9).`]],
  steps: [
    { h: `The problem: two labels, six nodes`, p: `The graph is a <b>toy made by us</b>. Two triangles, a1 a2 a3 and b1 b2 b3, with every edge of weight 1, are joined by a bridge a3 to b1 of weight 0.2. Only a1 is labelled, +1 (group A), and b3, −1 (group B). The other four nodes have no label. We want a sign for every node, using only the edges.` },
    { h: `The start: unknown means 0`, p: `Round 0 gives a1 = +1, b3 = −1 and every other node 0. A 0 is not a vote for anybody: it means "no idea yet". That is why a node with a score of exactly 0 is drawn as a faint circle and its predicted class is a question mark.` },
    { h: `The rule: average your neighbours`, p: `<span class="eq">f<sub>i</sub> = Σ<sub>j</sub> W<sub>ij</sub> f<sub>j</sub> ÷ Σ<sub>j</sub> W<sub>ij</sub></span>. For each free node i, multiply the score of each neighbour j by the weight of the edge, add them up, and divide by the sum of the weights. The sum of weights is the number of "votes" the node has. A labelled node is not updated: it keeps +1 or −1.` },
    { h: `Round 1 by hand`, p: `a2 has neighbours a1 (score 1) and a3 (score 0): <span class="eq">(1×1 + 1×0) ÷ 2 = 0.5</span>. a3 has a1, a2 and b1 across the bridge: <span class="eq">(1×1 + 1×0 + 0.2×0) ÷ (1 + 1 + 0.2) = 1 ÷ 2.2 = 0.4545</span>. On the other side b2 = −0.5 and b1 = −0.4545. All four free nodes already have the right sign after one round.` },
    { h: `Later rounds`, p: `Each round uses the scores of the round before. Round 2: <span class="eq">a2 = (1 + 0.4545) ÷ 2 = 0.7273</span> and <span class="eq">a3 = (1 + 0.5 + 0.2×(−0.4545)) ÷ 2.2 = 0.6405</span>. Round 10: 0.8945 and 0.7893. The scores grow, but slower each round, towards 0.8947 and 0.7895.` },
    { h: `Converged: the exact answer`, p: `The page stops when no score changes by more than 1e-9: round 27. The limits are exact fractions: a2 = 17/19 = 0.8947 and a3 = 15/19 = 0.7895. You can check: a3 = (1 + a2 − 0.2·a3) ÷ 2.2 and a2 = (1 + a3) ÷ 2 give a3 = 1.5 ÷ 1.9 = 15/19. The signs were final from round 1: later rounds only change how sure each node is.` },
    { h: `The bridge weight`, p: `Change the bridge from 0.2 to 1 and the converged scores fall: a2 = 0.7143 (5/7) and a3 = 0.4286 (3/7), at round 37. With a strong bridge, a3 hears b1 (−0.4286) as loudly as a2, so its average drops. With a weak bridge, 0.05, they rise: 0.9687 and 0.9375. The signs stay right in all three cases. A weak bridge keeps the groups apart, a strong one makes them lean on each other.` },
    { h: `Spreading and the real libraries`, p: `Label spreading uses <span class="eq">f ← α S f + (1 − α) y<sub>0</sub></span>, where S divides each edge weight by √(d<sub>i</sub> d<sub>j</sub>) (d is the sum of a node's weights). With α = 0.2 it converges at round 11 to a1 0.8171, a2 0.0898, a3 0.0849: small sizes, same signs, and a1 is no longer exactly +1. scikit-learn keeps two columns and divides each row by its sum, so its numbers differ in size; the signs agree.` }],
  example: {
    title: `six nodes, bridge 0.2: the scores round by round`,
    setup: `a1 = +1 and b3 = −1 are labelled. Every edge has weight 1 except a3 to b1, which has weight 0.2. The graph is symmetric, so b1 is −a3 and b2 is −a2 at every round. All numbers come from the page's rule (clamped propagation) and match the class numbers.`,
    table: { head: [`Round`, `a1`, `a2`, `a3`, `b1`, `b2`, `b3`], rows: [
      [`0`, `1.0000`, `0.0000`, `0.0000`, `0.0000`, `0.0000`, `−1.0000`],
      [`1`, `1.0000`, `0.5000`, `0.4545`, `−0.4545`, `−0.5000`, `−1.0000`],
      [`2`, `1.0000`, `0.7273`, `0.6405`, `−0.6405`, `−0.7273`, `−1.0000`],
      [`3`, `1.0000`, `0.8202`, `0.7269`, `−0.7269`, `−0.8202`, `−1.0000`],
      [`5`, `1.0000`, `0.8807`, `0.7778`, `−0.7778`, `−0.8807`, `−1.0000`],
      [`10`, `1.0000`, `0.8945`, `0.7893`, `−0.7893`, `−0.8945`, `−1.0000`],
      [`27 (converged)`, `1.0000`, `0.8947`, `0.7895`, `−0.7895`, `−0.8947`, `−1.0000`]] },
    walk: [
      `Round 1, node a3: its neighbours are a1 (weight 1, score 1), a2 (weight 1, score 0) and b1 (weight 0.2, score 0). The sum of weights is 2.2 and the sum of weight × score is 1. So <span class="eq">1 ÷ 2.2 = 0.4545</span>.`,
      `Round 2, node a3: the scores now come from round 1, a1 = 1, a2 = 0.5 and b1 = −0.4545. Sum of weight × score: <span class="eq">1 + 0.5 + 0.2×(−0.4545) = 1.4091</span>. Divide by 2.2: <b>0.6405</b>.`,
      `Round 2, node a2: neighbours a1 (1) and a3 (0.4545 from round 1): <span class="eq">(1 + 0.4545) ÷ 2 = 0.7273</span>.`,
      `Every free node is computed from the previous round's scores, not from scores already updated in the same round. That is why the table can be filled one row at a time.`,
      `The sign of every free node is right from round 1 (a2, a3 positive; b1, b2 negative). Rounds 2 to 27 make the scores bigger, from 0.5 and 0.4545 to 0.8947 and 0.7895.`],
    result: `After round 1 all six signs are right. After round 27 the scores stop changing: a2 = 0.8947 and a3 = 0.7895 (17/19 and 15/19). The bridge is the reason a3 is less sure than a2.` },
  read: [
    [`Predict first`, `Pick one answer before you press anything. The right one is: lower, around 0.43.`],
    [`Rule: Clamped (propagation) / Spreading (alpha)`, `Clamped: the labelled nodes keep +1 and −1. Spreading: they are pulled back to ±1 with strength 1 − alpha but may change. The slider Alpha (spreading only) appears only in this mode.`],
    [`Weight of the bridge a3 to b1`, `The weight of the one edge that joins the groups, from 0.05 to 1. The buttons Bridge 0.2 and Bridge 1 are shortcuts.`],
    [`Step, Run 10, Run to convergence, Reset`, `One round, ten rounds, rounds until no score changes by more than 1e-9, and back to round 0. If you changed the bridge or alpha after Run to convergence, the page runs to the new converged state.`],
    [`Picture of the six nodes`, `Circle and blue: a positive score (group A). Triangle and orange: a negative score (group B). A darker fill means a bigger score. A star marks a labelled node. A faint circle is a score of exactly 0. The number on an edge is its weight (no number: weight 1).`],
    [`Node whose arithmetic you see`, `Choose a node here or click it in the picture (or focus the picture and press the arrow keys). The edges of that node are drawn in the accent colour (dark blue in light mode) and their weights are written on them.`],
    [`Card "The arithmetic"`, `The neighbours of the picked node, their weights and scores of the round before, and the sum written out. In spreading mode it shows weight ÷ √(d × d), alpha and the node's own start value.`],
    [`Readouts`, `Round; a2 and a3 now; Signs that match the groups (a1, a2, a3 positive, b1, b2, b3 negative); Converged a2 and a3 (this setting) with the round; Signs are final from round; Bridge weight a3 to b1.`],
    [`Line chart "a2 and a3, round by round"`, `The two scores against the round. The dashed horizontal lines are the converged values and the dotted vertical line is the round you are at. b1 and b2 are the mirror images.`],
    [`Table "Scores by round"`, `A row appears when you reach rounds 0, 1, 2, 3, 5 or 10, or the round you are at, or the converged round. ● blue is positive, ▲ orange is negative, ○ is exactly 0.`]],
  experiments: [
    { do: `Press <i>Step</i> once. Look at <i>The arithmetic for a3</i> and at the readouts.`, see: `Round 1. <i>a2 and a3 now</i> 0.5000 and 0.4545. <i>Signs that match the groups</i> 6 of 6. The arithmetic reads <b>a3 = (1.0000 + 0.0000 + 0.2 × 0.0000) / (1 + 1 + 0.2) = 1.0000 / 2.2 = 0.4545</b>. The table has rows for round 0 and round 1.`, why: `a3 hears a1 (+1), a2 (0) and, through the weak bridge, b1 (0). The 0.2 only adds to the weight total, so a3 gets 1 ÷ 2.2. The signs are already right.` },
    { do: `Press <i>Reset</i>, then <i>Run 10</i>, then <i>Run to convergence</i>.`, see: `After Run 10: round 10, <i>a2 and a3 now</i> 0.8945 and 0.7893. After Run to convergence: round 27 (converged), 0.8947 and 0.7895, and the message says Converged at round 27. The table now has rows for rounds 0, 1, 2, 3, 5, 10 and "converged (round 27)". <i>Signs are final from round</i> reads 1.`, why: `The scores approach their limits (17/19 and 15/19) a little more slowly every round. The signs never change after round 1, so for classification the later rounds add confidence, not a different answer.` },
    { do: `With the page converged, press <i>Bridge 1</i>.`, see: `The page runs again to round 37 (converged): <i>a2 and a3 now</i> 0.7143 and 0.4286. The arithmetic for a3 reads <b>(1.0000 + 0.7143 − 0.4286) / (1 + 1 + 1) = 1.2857 / 3 = 0.4286</b>. The signs are still 6 of 6.`, why: `A bridge of weight 1 gives b1 (score −0.4286) the same say as a2. The average falls from 0.7895 to 0.4286. This answers the predict box. The groups talk more, so each is less sure.` },
    { do: `Press <i>Bridge 0.2</i>, then set <i>Weight of the bridge a3 to b1</i> to 0.05.`, see: `The page converges at round 29 with <i>a2 and a3 now</i> 0.9687 and 0.9375. The signs are 6 of 6.`, why: `With a bridge of 0.05, b1 counts 0.05 against 2.05 in total weight, so a3 is almost a copy of its own group. Weaker bridge, higher scores.` },
    { do: `Press <i>Bridge 0.2</i> and <i>Reset</i>. Choose <i>Spreading (alpha)</i> (alpha is 0.20), press <i>Run 10</i>, and choose node a1 in <i>Node whose arithmetic you see</i>.`, see: `Round 10, <i>a2 and a3 now</i> 0.0898 and 0.0849, <i>Signs that match the groups</i> 6 of 6, converged at round 11. The arithmetic for a1 reads <b>a1 = 0.20 × 0.0854 + 0.80 × 1 = 0.0171 + 0.8000 = 0.8171</b>. Set Alpha to 0.99 and press Run to convergence: round 238, a2 and a3 are 0.0486 and 0.0450 and a1 is 0.0553.`, why: `Labelled nodes are not clamped in spreading: a1 is pulled back to +1 with weight 0.80 but is also pulled by its neighbours. With alpha near 1 the start values count for 1 − alpha = 0.01 and all scores become small. Compare the signs, not the sizes.` },
    { do: `Choose <i>Clamped (propagation)</i> and <i>Reset</i>. Click the node a1 in the picture.`, see: `The card says "a1 is labelled. In clamped propagation a labelled node does not average anything: it keeps its label +1 in every round." No table of neighbours is shown.`, why: `Clamping is what makes the labels flow outwards. If a1 averaged its neighbours too, the +1 would drain away, which is what happens in spreading.` }],
  remember: [
    { tag: `Formula in words`, text: `New score of a free node = (sum of weight × neighbour's score) ÷ (sum of weights). Labelled nodes are not updated.` },
    { tag: `Picture`, text: `Heat on a metal rod: one end held at +1, the other at −1. Every point settles at the average of its neighbours. That is what the converged scores are.` },
    { tag: `Sanity check`, text: `Every free score must stay between the two labels, here between −1 and +1. If you get 1.3, you forgot to divide by the sum of weights.` },
    { tag: `Rule of thumb`, text: `Read the signs first and the sizes second. The sign is the class and was final from round 1. The size says how sure the graph is, and it depends on the bridge and on alpha.` },
    { tag: `Trick`, text: `A weak bridge keeps the groups apart (scores near ±1 inside each group). A strong bridge pulls the scores next to it towards 0. Watch a3 and b1: they feel the bridge first.` },
    { tag: `Link to code`, text: `In the code below, <code>W @ f / W.sum(axis=1)</code> is one round for all six nodes at once, and <code>f[[0, 5]] = [1.0, -1.0]</code> is the clamping.` }],
  mistakes: [
    { wrong: `"A score of 0 means the node is in class B."`, right: `0 means "no idea yet", no vote. It happens at round 0 for four nodes. The page shows a question mark for the predicted class of a score of exactly 0.` },
    { wrong: `"After convergence every score should be +1 or −1."`, right: `Only the clamped labelled nodes are exactly ±1. Free nodes settle in between, a2 at 0.8947 and a3 at 0.7895. The sign is the class, the size is how sure.` },
    { wrong: `"A stronger bridge passes labels better, so the scores go up."`, right: `The converged a3 goes down from 0.7895 (bridge 0.2) to 0.4286 (bridge 1), because group B now pulls against group A with equal weight. With a bridge of 0.05 it goes up to 0.9375.` },
    { wrong: `"scikit-learn's LabelPropagation prints the same table as the page."`, right: `It keeps two columns and divides each row by its sum after every round. In round 1 a2 gets 1.0, not 0.5. At convergence its probability for group A is (1 + score) ÷ 2, so 0.9474 for a2. The signs agree.` },
    { wrong: `"A labelled node never changes in any label-passing method."`, right: `In clamped propagation it does not. In label spreading it can: with alpha 0.2 a1 settles at 0.8171, with alpha 0.99 at 0.0553.` }],
  code: [
    { title: `Propagation by hand with NumPy`, py: `import numpy as np
W = np.zeros((6, 6))
for i, j, w in [(0, 1, 1), (0, 2, 1), (1, 2, 1), (3, 4, 1), (3, 5, 1), (4, 5, 1), (2, 3, 0.2)]:
    W[i, j] = W[j, i] = w
f = np.array([1.0, 0, 0, 0, 0, -1.0])
for r in range(1, 28):
    f = W @ f / W.sum(axis=1)
    f[[0, 5]] = [1.0, -1.0]
    if r in (1, 2, 10, 27): print(r, np.round(f, 4))`, out: `1 [ 1.      0.5     0.4545 -0.4545 -0.5    -1.    ]
2 [ 1.      0.7273  0.6405 -0.6405 -0.7273 -1.    ]
10 [ 1.      0.8945  0.7893 -0.7893 -0.8945 -1.    ]
27 [ 1.      0.8947  0.7895 -0.7895 -0.8947 -1.    ]`, walk: [
      [`W[i, j] = W[j, i] = w`, `Fills the weight matrix. Row i, column j holds the weight of the edge between nodes i and j. Writing both places makes the matrix symmetric. Nodes 0 to 5 are a1, a2, a3, b1, b2, b3. The bridge is (2, 3, 0.2).`],
      [`f = np.array([1.0, 0, 0, 0, 0, -1.0])`, `Round 0: a1 = +1, b3 = −1, the rest 0.`],
      [`W @ f`, `A matrix times a vector. Entry i is the sum over j of W[i, j] × f[j]: the weighted sum of node i's neighbours' scores.`],
      [`/ W.sum(axis=1)`, `Divides each entry by its row sum, the total weight of that node's edges (for a3: 1 + 1 + 0.2 = 2.2). Together with the line above, this is the whole rule.`],
      [`f[[0, 5]] = [1.0, -1.0]`, `Clamping. A list of indices assigns several entries at once: nodes 0 and 5 are put back to +1 and −1 after every round.`],
      [`np.round(f, 4)`, `Rounds to 4 decimals so the printout is stable. The four lines are the rows of the page's table at rounds 1, 2, 10 and 27.`]],
      tip: `All six nodes update at once, from the previous f. That is what the page does at every round.` },
    { title: `The same graph in scikit-learn`, py: `import numpy as np
from sklearn.semi_supervised import LabelPropagation
W = np.zeros((6, 6))
for i, j, w in [(0, 1, 1), (0, 2, 1), (1, 2, 1), (3, 4, 1), (3, 5, 1), (4, 5, 1), (2, 3, 0.2)]:
    W[i, j] = W[j, i] = w
X, y = np.arange(6).reshape(-1, 1), np.array([0, -1, -1, -1, -1, 1])
model = LabelPropagation(kernel=lambda a, b: W.copy(), max_iter=1000, tol=1e-9).fit(X, y)
print(model.transduction_, np.round(model.label_distributions_[:, 0], 4))`, out: `[0 0 0 1 1 1] [1.     0.9474 0.8947 0.1053 0.0526 0.    ]`, walk: [
      [`np.array([0, -1, -1, -1, -1, 1])`, `The labels: class 0 for a1, class 1 for b3, and −1 for "unlabelled", which is the scikit-learn convention.`],
      [`kernel=lambda a, b: W.copy()`, `A callable kernel: scikit-learn asks it for the affinity matrix of the points, and we return our weights. We hand over a copy because scikit-learn divides the matrix in place.`],
      [`.fit(X, y)`, `X only gives the points a number (0 to 5); the graph comes from W. The fit runs the two-column version of the rule until the change is below <code>tol</code>.`],
      [`model.transduction_`, `The predicted class of every node: 0 for a1, a2, a3 and 1 for b1, b2, b3. The same signs as the page.`],
      [`model.label_distributions_[:, 0]`, `The probability of class 0 for each node. For a2 it is 0.9474 and for a3 0.8947, which equals (1 + score) ÷ 2 with the scores 0.8947 and 0.7895 of the page.`]],
      tip: `The page's numbers and scikit-learn's probabilities are the same answer on two scales: probability = (1 + score) ÷ 2.` },
    { title: `Label spreading with alpha 0.2 by hand`, py: `import numpy as np
W = np.zeros((6, 6))
for i, j, w in [(0, 1, 1), (0, 2, 1), (1, 2, 1), (3, 4, 1), (3, 5, 1), (4, 5, 1), (2, 3, 0.2)]:
    W[i, j] = W[j, i] = w
d, y0 = W.sum(axis=1), np.array([1.0, 0, 0, 0, 0, -1.0])
S, f = W / np.sqrt(np.outer(d, d)), y0.copy()
for r in range(1, 12): f = 0.2 * S @ f + 0.8 * y0
print(np.round(f, 4))`, out: `[ 0.8171  0.0898  0.0849 -0.0849 -0.0898 -0.8171]`, walk: [
      [`d = W.sum(axis=1)`, `The total weight of each node: 2 for a1, a2, b2, b3; 2.2 for a3 and b1.`],
      [`W / np.sqrt(np.outer(d, d))`, `The matrix S. <code>np.outer(d, d)</code> has d<sub>i</sub> × d<sub>j</sub> at row i and column j; dividing the weights by its square root gives <span class="eq">W<sub>ij</sub> ÷ √(d<sub>i</sub> d<sub>j</sub>)</span>.`],
      [`0.2 * S @ f + 0.8 * y0`, `One round of spreading: alpha = 0.2 of the neighbours' mix plus 1 − alpha = 0.8 of the start values. Nothing is clamped.`],
      [`range(1, 12)`, `Eleven rounds, which is where the page converges for alpha 0.2.`],
      [`np.round(f, 4)`, `a1 is 0.8171, not 1: a labelled node can change. The signs match the page and the clamped rule; the sizes are small.`]],
      tip: `Change 0.2 and 0.8 to 0.99 and 0.01 and use 238 rounds: you get a1 = 0.0553, as the page says.` }],
  check: [
    { q: `After round 1 the page shows a2 = 0.5 and a3 = 0.4545. Why is a3 smaller than a2?`, options: [`a3 divides by 2.2, because the weak bridge adds 0.2 to its total weight, and b1 has no score yet to add`, `a3 is further from the labelled node a1`, `a3 is a labelled node with a negative score`], answer: 0, why: `a3 = (1×1 + 1×0 + 0.2×0) ÷ (1 + 1 + 0.2) = 1 ÷ 2.2 = 0.4545. a2 = (1×1 + 1×0) ÷ 2 = 0.5. a3 is next to a1 just like a2. The extra 0.2 of weight dilutes its average.` },
    { q: `Bridge weight 1. a1 = 1, a2 = 0.7143 and b1 = −0.4286. What does the rule give for a3?`, options: [`0.4286`, `0.6429`, `1.2857`], answer: 0, why: `Sum of weight × score = 1 + 0.7143 − 0.4286 = 1.2857. Sum of weights = 1 + 1 + 1 = 3. 1.2857 ÷ 3 = 0.4286. 1.2857 is the sum before dividing, and 0.6429 divides by 2 instead of 3.` },
    { q: `You make the bridge weaker: 0.05 instead of 0.2. What happens to the converged score of a3?`, options: [`It rises to 0.9375, because group B has less say`, `It falls, because the two groups talk less`, `It becomes 0, because the groups are almost cut apart`], answer: 0, why: `With bridge 0.05 the page converges to a2 = 0.9687 and a3 = 0.9375. Less weight on b1 means a3 is closer to a copy of its own group. It does not become 0: a3 is still tied to a1 and a2 with weight 1 each.` }],
  teachback: { prompt: `In two sentences, explain what happens to an unlabelled node in one round of label propagation, and what the bridge weight changes.`, model: `In each round an unlabelled node takes the weighted average of its neighbours' scores (sum of weight × score divided by the sum of weights), while the labelled nodes stay at +1 and −1, and after the first round the sign of the score already gives the class. A smaller bridge weight lets the other group matter less, so the scores next to the bridge stay larger; a bigger one pulls them towards 0, but the signs stay right.` },
  cheat: `Label propagation: free node = (sum of weight × neighbour score) ÷ (sum of weights); labelled nodes stay ±1. On the six-node toy with bridge 0.2: round 1 gives a2 0.5, a3 0.4545; converged 0.8947 and 0.7895 (round 27). Signs are right from round 1. Bridge 1 gives 0.7143 and 0.4286. Spreading adds alpha and does not clamp: same signs, smaller sizes.`
};
