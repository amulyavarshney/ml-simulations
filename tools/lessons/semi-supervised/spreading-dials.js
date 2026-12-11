// Lesson for semi-supervised/spreading-dials. Every number comes from scikit-learn 1.9 or from the page (checked in a browser).
// The data are the 300 two moons and the overlapping blobs of the page: TOYS made by us.
module.exports = {
  idea: 'Label spreading links each point to its close neighbours, then lets the few known labels flow along the links, a little at each round. <b>Alpha</b> says how far a label may travel. When the classes are separate shapes, two labels can be enough.',
  why: 'Labels cost money, but unlabelled points are free. A model trained on only two labelled points draws one straight line and gets <b>65.1%</b> of the two moons right. Label spreading also uses the shape of all 300 points and gets <b>99.0%</b>. It can fail too: one wrong label, or classes that overlap, can take the gain away.',
  analogy: 'Drop blue dye at one end of a market and orange dye at the other. The dye flows along the lanes between shops. Each shop mixes what its neighbours pass on with a little of its own starting colour: <b>alpha</b> is how much it copies its neighbours. If the two moons are two lane systems with a gap between them, blue stays in one and orange in the other. If a lane crosses the gap, the colours mix.',
  vocab: [
    ['Graph', 'The points are the nodes. A link between two points has a <b>weight</b>: big for points that are close, near 0 for points that are far apart.'],
    ['rbf kernel', 'A way to set the link weights: <span class="eq">w = exp(−γ d²)</span>, where d is the distance between two points. Every pair is linked, but far pairs get a weight close to 0.'],
    ['gamma (γ)', 'The rbf dial. A big gamma makes the weight fall fast with distance, so only very close points are strongly linked. The class setting on the moons is 20.'],
    ['knn kernel', 'Another way to build the links: each point is linked to its k nearest points. In scikit-learn the point itself counts as one of the k, so <b>k = 7 means 6 other neighbours</b>.'],
    ['alpha (α)', 'The share of a point\'s new score that comes from its neighbours. The rest, 1 − α, comes from its own starting label. It is between 0 and 1.'],
    ['Round', 'One pass in which every point updates its scores from its neighbours. The run stops when the scores stop changing (change below 0.001) or at <code>max_iter</code> rounds. scikit-learn\'s default <code>max_iter</code> is 30.'],
    ['Class score', 'Each point holds one number per class. The predicted class is the one with the largest score. A point that no label has reached gets class 0.'],
    ['Supervised baseline', 'An ordinary classifier (here logistic regression, C = 1) trained only on the labelled points. It never looks at the unlabelled points.']],
  steps: [
    { h: 'Start with two labels', p: 'The page has 300 points in two moons. Only two have a label: the far tip of each moon. The other 298 have none. A logistic regression trained on the two labels draws one straight line, and it gets <b>65.1%</b> of the 298 right. A straight line cannot follow a curved shape.' },
    { h: 'Link the points that are close', p: 'Give every pair of points a weight that says how similar they are. With the rbf kernel the weight is <span class="eq">exp(−γ d²)</span>. At gamma 20, two points 0.1 apart get weight <b>0.82</b>, and two points 0.5 apart get <b>0.0067</b>. Close points are linked strongly. Far points hardly at all.' },
    { h: 'Write the labels as a table', p: 'Make one row per point and one column per class. A labelled point gets a 1 in its own class column. Every other entry is 0. Call this table <b>Y</b>, the starting labels. Call the running scores <b>F</b>. At the start, F = Y.' },
    { h: 'Pass the scores along the links', p: 'In each round, every point takes a weighted average of its neighbours\' scores (written S F) and mixes it with its own starting row: <span class="eq">F ← α S F + (1 − α) Y</span>. S is the weight table scaled so that a point with many links does not dominate. After one round a labelled point has told its neighbours. After two rounds, the neighbours\' neighbours.' },
    { h: 'Alpha sets how far a label goes', p: 'With α close to 1 a point trusts its neighbours, so the labels keep travelling. With α small a point trusts its own starting row, so the scores stop changing after a few rounds. A tip needs about 16 steps along the links to reach the far end of its moon. At α = 0.2 the run settles after <b>4 rounds</b> and spreading gets 71.1%. At α = 0.99 it takes <b>160 rounds</b> and gets 99.0%.' },
    { h: 'Give it enough rounds', p: 'The run stops when the scores change by less than 0.001 in a round, or at <code>max_iter</code> rounds. scikit-learn\'s default is 30. At α = 0.99 the labels are still on their way after 30 rounds: <b>87.6%</b>. With 5 rounds allowed you get 73.2%, and with 5,000 rounds allowed the run settles at round 160 and gets 99.0%. If a run ends at its round limit, its answer is not final.' },
    { h: 'The gap between the moons does the work', p: 'Each point gets the class with the largest score. This works because the moons are separated by a gap: labels flow along each moon and hardly across. At gamma 20 the weight between neighbours 0.036 apart is 0.97, and across the closest gap it is only 0.26. At gamma 5 the weight across the gap is 0.72, labels leak, and the accuracy falls to <b>80.5%</b>.' },
    { h: 'Where it breaks', p: 'A wrong label is spread like a right one. Label the point in the middle of the upper moon as the lower moon and spreading falls from 99.0% to <b>66.0%</b>. On the overlapping blobs there is no gap to follow: with 10 labels spreading is behind the supervised model in most draws (class numbers: 62.9% against 70.1%, mean of 100 draws).' }],
  example: {
    title: 'two moons, two labels: what the gamma and alpha dials do',
    setup: 'The 300 moons of the page (a <b>TOY made by us</b>), the two labelled tips, the rbf kernel with gamma 20. All the numbers below come from running scikit-learn on exactly these points.',
    table: { head: ['alpha', 'Rounds until the scores settle', 'Accuracy on the 298 unlabelled points'], rows: [
      ['0.20', '4', '71.1%'],
      ['0.50', '7', '75.5%'],
      ['0.80', '18', '81.9%'],
      ['0.95', '54', '93.6%'],
      ['0.99', '160', '99.0%']] },
    walk: [
      'The link weight is <span class="eq">w = exp(−γ d²)</span>. Two neighbours on the same moon are typically 0.036 apart (the median over all points). At gamma 20: d² = 0.0013, γ d² = 0.026, and <b>w = exp(−0.026) = 0.97</b>.',
      'The closest pair of points on different moons is 0.258 apart: d² = 0.0666, γ d² = 1.33, and <b>w = exp(−1.33) = 0.26</b>. Links inside a moon are strong (0.97). The strongest link across the gap is much weaker (0.26).',
      'With gamma 5 the same pair across the gap gets exp(−5 × 0.0666) = exp(−0.33) = <b>0.72</b>. The gap no longer holds the labels back, and the accuracy falls to 80.5%.',
      'Count one step for each link between two points closer than 0.22 (weight above 0.37 at gamma 20). From a tip, the farthest point of the same moon is <b>16 steps</b> away, and no chain of such links reaches the other moon.',
      'A label moves about one link per round. With alpha 0.2 the run settles after 4 rounds, so a label has covered about a quarter of the way along its moon. With alpha 0.99 the run lasts 160 rounds, far more than the 16 steps needed.',
      'At alpha 0.99, 295 of the 298 unlabelled points are right: 3 are wrong, 295 / 298 = 0.9899.'],
    result: 'Alpha controls how many rounds the run lasts, so how far a label travels: 71.1% at alpha 0.2 and 99.0% at 0.99. Gamma controls whether labels also cross the gap. Gamma 20 and alpha 0.99 were picked after looking at results on this toy, so 99.0% shows what is possible with two clean shapes, not what you get on any data.' },
  read: [
    ['Blue circles and orange triangles', 'The two classes. Each point is drawn in the class that the model predicts for it. The left plot is label spreading, the right plot is the supervised logistic regression.'],
    ['Stars with a thick outline', 'The labelled points, the only ones the models were told the answer for. Click an unlabelled point to label it. Click a star to remove its label.'],
    ['Red crosses', 'A wrong prediction, or a wrong label (a cross on a star).'],
    ['Black line and shaded background (right plot)', 'The straight boundary of the supervised model, and the region it calls class 0 (blue) or class 1 (orange).'],
    ['Tiles: Label spreading, Supervised, Spreading minus supervised', 'Accuracy on the unlabelled points (on 2,000 new points for the blobs) and the gap in percentage points. The words in brackets, such as "class 99.0%", are the class numbers for the same setting.'],
    ['Readout: Rounds run', 'How many rounds were used, for example "160 of 5000 (scores settled)". "30 of 30 (round limit)" means the run was cut off and the answer is not final.'],
    ['Readout: Points no label reaches', 'Unlabelled points whose score is still 0 when the run ends. scikit-learn calls them class 0. Look at it when you use the knn kernel with a small k.'],
    ['Check box "Draw the similarity graph"', 'Draws the links on the left plot: knn links, or rbf links with weight above 0.37. If many lines cross the gap, labels will leak.'],
    ['Curve "Accuracy as alpha changes"', 'Label spreading at 12 values of alpha with the other dials as you set them. The diamonds are the class numbers for the two tips at gamma 20.'],
    ['Box "Run 100 fresh draws"', 'Repeats the experiment with 100 random label choices, in your browser. It shows the mean, the sd and the range, next to the class numbers. This is a fresh run: its numbers differ from the class numbers by the draw.']],
  experiments: [
    { do: 'Open the page and change nothing. Read the three tiles and the two plots.', see: 'Label spreading <b>99.0%</b>, supervised <b>65.1%</b>, and <b>+33.9 pts</b> in favour of spreading. The left plot has 3 red crosses. The right plot has a straight black line and 104 red crosses.', why: 'The straight line cannot follow the curved moons, while spreading passes the two labels along each moon. The three wrong points on the left are among the five points (of 300) that lie closest to the other moon.' },
    { do: 'Drag the <b>alpha</b> slider from 0.99 down to 0.20 (or answer the predict-first question). Watch the first tile and the readout "Rounds run".', see: 'Label spreading falls to <b>71.1%</b>, and "Rounds run" falls from 160 to <b>4</b>. On the way: alpha 0.5 gives 75.5%, 0.8 gives 81.9%, 0.95 gives 93.6%.', why: 'A small alpha makes every point trust its own starting row, so the scores settle after a few rounds, while the labels have gone only a few links from the tips.' },
    { do: 'Put alpha back to 0.99. Under "Rounds allowed (max_iter)" click <b>30 (scikit-learn default)</b>, then <b>5</b>, then <b>5000</b>.', see: '30 rounds: <b>87.6%</b>, and the readout says "30 of 30 (round limit)". 5 rounds: <b>73.2%</b>. 5000 rounds: back to <b>99.0%</b>, settled at round 160.', why: 'The labels need 160 rounds to settle at alpha 0.99. The scikit-learn default stops them on the way, so the same dials give a weaker answer.' },
    { do: 'Press <b>Add one wrong label</b>.', see: 'Label spreading falls from 99.0% to <b>66.0%</b> and the supervised model from 65.1% to <b>58.9%</b>. "Labelled points" reads "3 (1 + 2, 1 wrong)". Most of the upper moon (about two thirds) is now red crosses.', why: 'The wrong label sits in the middle of the upper moon and is spread exactly like a right label, so its wrong class flows to the points around it. Press "Back to the two tips" to undo.' },
    { do: 'Click <b>knn</b> under Kernel. Move the <b>k</b> slider to 3, then 7, then 10.', see: 'k = 3: <b>51.7%</b>, and "Points no label reaches" says 293 of 298. k = 7: <b>95.6%</b>, nothing unreached. k = 10: <b>77.2%</b>.', why: 'k counts the point itself, so k = 3 links each point to only 2 others and the graph falls into 29 pieces (computed with scikit-learn): a label cannot leave its piece. At k = 7 the graph is one piece with 1 link of 1,800 crossing between the moons. At k = 10 two links of 2,700 cross, and a few cross links are enough to leak labels.' },
    { do: 'Click <b>Overlapping blobs</b>, then press <b>Run 100 draws</b>. Wait a few seconds.', see: 'The first picture gives spreading <b>63.1%</b> against supervised <b>70.7%</b>. After 100 fresh draws (your run, JavaScript random numbers): spreading mean 63.1% (sd 6.2), supervised mean 71.2% (sd 4.5), and spreading is ahead in only 5 of the 100 draws. Class numbers: 62.9% and 70.1%, ahead in 7 of 100.', why: 'The blobs overlap, so there is no gap for the labels to follow. Spreading can pass a label across the overlap as easily as along a blob. With only 10 labels the straight line is the better guess.' }],
  remember: [
    { tag: 'Picture', text: 'Dye flowing along lanes. <b>Gaps stop it, crossing lanes let it leak.</b> Draw the similarity graph and look for links across the gap.' },
    { tag: 'Formula in words', text: '<span class="eq">F ← α S F + (1 − α) Y</span>: new score = α × (what my neighbours say) + (1 − α) × (my own starting label).' },
    { tag: 'Rule of thumb', text: 'Alpha near 1 lets labels travel far, so it needs many rounds. If "Rounds run" ends at the round limit, the run was cut off.' },
    { tag: 'Trick', text: '<b>k counts the point itself.</b> In scikit-learn\'s knn kernel, k = 7 gives 6 other neighbours. A small k can break the graph into pieces.' },
    { tag: 'Sanity check', text: 'Before you trust a gain, count the wrong labels. A wrong label spreads exactly like a right one.' },
    { tag: 'Rule of thumb', text: 'Spreading needs classes that are separate shapes with gaps. If they overlap (the blobs), the supervised model may win. Compare with it, always.' },
    { tag: 'Link to code', text: '<code>LabelSpreading(kernel="rbf", gamma=20, alpha=0.99, max_iter=5000)</code>, with <code>-1</code> marking an unlabelled point in <code>y</code>.' }],
  mistakes: [
    { wrong: '"Alpha is a learning rate."', right: 'There is no learning here. Alpha is the share of a point\'s score that comes from its neighbours. The rest, 1 − alpha, comes from its own starting label.' },
    { wrong: '"The default settings are good enough."', right: 'scikit-learn stops after 30 rounds. On the moons at alpha 0.99 that gives 87.6%, not 99.0%. Check the number of rounds, or raise <code>max_iter</code>.' },
    { wrong: '"One wrong label is one wrong point."', right: 'It is spread like a right label. On the moons, one wrong label took spreading from 99.0% to 66.0%. Check labels before you spread them.' },
    { wrong: '"Label spreading always beats the supervised model."', right: 'Only when the classes form separate shapes. On the overlapping blobs with 10 labels it was ahead in only 7 of 100 draws (class numbers).' }],
  code: [
    {
      title: 'Label spreading versus a supervised line, on two labels',
      py: 'import numpy as np\nfrom sklearn.datasets import make_moons\nfrom sklearn.semi_supervised import LabelSpreading\nfrom sklearn.linear_model import LogisticRegression\n\nX, y = make_moons(300, noise=0.07, random_state=12)          # 300 points, two moons\ntips = [np.argmin(np.where(y == 0, X[:, 0], 9)), np.argmax(np.where(y == 1, X[:, 0], -9))]\nlabels = np.full(300, -1); labels[tips] = y[tips]            # -1 means "no label"\nrest = labels == -1                                          # the 298 unlabelled points\nls = LabelSpreading(kernel="rbf", gamma=20, alpha=0.99, max_iter=5000).fit(X, labels)\nlr = LogisticRegression().fit(X[tips], y[tips])\nprint("spreading", round(ls.score(X[rest], y[rest]), 3), " supervised", round(lr.score(X[rest], y[rest]), 3))',
      out: 'spreading 0.99  supervised 0.651',
      walk: [
        ['make_moons(300, noise=0.07, random_state=12)', 'Makes the toy: 300 points in two moons with a little noise. <code>random_state</code> fixes the random numbers, so you get the same points every time.'],
        ['np.argmin(np.where(y == 0, X[:, 0], 9))', 'The row of the class 0 point with the smallest x: the far left tip. <code>np.where</code> puts 9 in every other row so that they cannot win the minimum. The second tip is built the same way with <code>argmax</code>.'],
        ['labels = np.full(300, -1)', 'One entry per point. <b>-1 means "unlabelled"</b>: scikit-learn needs this exact value, not 0 and not None.'],
        ['LabelSpreading(kernel="rbf", gamma=20, alpha=0.99, max_iter=5000)', 'The three dials of the page. <code>max_iter=5000</code> lets the run go on until it settles. The default is 30.'],
        ['.fit(X, labels)', 'Gets all 300 points, labelled or not. The unlabelled points shape the graph, and that is the whole point of the method.'],
        ['LogisticRegression().fit(X[tips], y[tips])', 'The supervised baseline sees only the two labelled rows.'],
        ['ls.score(X[rest], y[rest])', 'Accuracy on the 298 unlabelled points. For label spreading <code>score</code> uses <code>predict</code>, the same rule as the page.']],
      tip: 'Accuracy on points whose labels you hid is the fair test. Scoring the two labelled points would count them as right for free.'
    },
    {
      title: 'Move alpha: how many rounds, and what accuracy',
      py: 'import numpy as np\nfrom sklearn.datasets import make_moons\nfrom sklearn.semi_supervised import LabelSpreading\n\nX, y = make_moons(300, noise=0.07, random_state=12)\ntips = [np.argmin(np.where(y == 0, X[:, 0], 9)), np.argmax(np.where(y == 1, X[:, 0], -9))]\nlabels = np.full(300, -1); labels[tips] = y[tips]\nfor alpha in [0.2, 0.5, 0.8, 0.95, 0.99]:\n    ls = LabelSpreading(kernel="rbf", gamma=20, alpha=alpha, max_iter=5000).fit(X, labels)\n    acc = ls.score(X[labels == -1], y[labels == -1])\n    print(alpha, ls.n_iter_, round(acc, 3))',
      out: '0.2 4 0.711\n0.5 7 0.755\n0.8 18 0.819\n0.95 54 0.936\n0.99 160 0.99',
      walk: [
        ['for alpha in [0.2, 0.5, 0.8, 0.95, 0.99]', 'Refit once per alpha. Nothing else changes between the fits.'],
        ['ls.n_iter_', 'The number of rounds the run used. The attribute ends with an underscore because it is a result of fitting. It is the "Rounds run" readout of the page.'],
        ['labels == -1', 'A True/False array that picks the unlabelled rows. Using it as an index keeps only those rows.'],
        ['round(acc, 3)', 'Rounds to 3 decimals, so 0.9899 prints as 0.99.']],
      tip: 'The default <code>max_iter</code> is 30. Add <code>max_iter=30</code> to the call above and the last row falls from 0.99 to 0.876, because 160 rounds are needed.'
    },
    {
      title: 'k counts the point itself (the knn kernel)',
      py: 'import numpy as np\nfrom sklearn.datasets import make_moons\nfrom sklearn.neighbors import NearestNeighbors\n\nX, y = make_moons(300, noise=0.07, random_state=12)\nG = NearestNeighbors(n_neighbors=7).fit(X).kneighbors_graph(X, mode="connectivity")\nprint("links per point, k = 7:", G.sum(axis=1).min(), G.sum(axis=1).max())\nprint("points linked to themselves:", int(G.diagonal().sum()))\nG.setdiag(0)                                  # LabelSpreading drops the diagonal\nprint("links per point after that:", G.sum(axis=1).min())',
      out: 'links per point, k = 7: 7.0 7.0\npoints linked to themselves: 300\nlinks per point after that: 6.0',
      walk: [
        ['NearestNeighbors(n_neighbors=7).fit(X)', 'Prepares a search for the 7 nearest points of any point. This is what the knn kernel of <code>LabelSpreading</code> uses inside.'],
        ['.kneighbors_graph(X, mode="connectivity")', 'Asks for the neighbours of the training points themselves. Each point is then its own nearest neighbour, at distance 0. The result is a sparse table with a 1 for every link.'],
        ['G.sum(axis=1)', 'Adds each row: the number of links of each point. Every point has 7.'],
        ['G.diagonal().sum()', 'The diagonal holds the link of a point to itself: 300 of them.'],
        ['G.setdiag(0)', 'A point does not pass its score to itself in the update (the 1 − alpha part handles that). So 6 real neighbours remain.']],
      tip: 'This is why the page says "k = 7 means 6 other neighbours". Ask yourself whether a k you read in a paper counts the point itself.'
    }],
  check: [
    { q: 'In label spreading, what does <b>alpha = 0.99</b> mean?', options: ['A point trusts its neighbours\' scores almost completely, so labels travel far', 'A point keeps almost only its own starting label', '99% of the points are labelled', 'The run stops after 99 rounds'], answer: 0, why: 'The update is F ← α S F + (1 − α) Y. With α = 0.99 the neighbours part has weight 0.99 and the own-label part only 0.01, so labels keep travelling (160 rounds on the moons).' },
    { q: 'Two points are 0.1 apart. The rbf weight is <span class="eq">exp(−γ d²)</span> and gamma is 20. What is the weight?', options: ['0.98', '0.82', '0.14', '0.02'], answer: 1, why: 'γ d² = 20 × 0.1 × 0.1 = 0.2, and exp(−0.2) = 0.82. At gamma 20 a distance of 0.1 still gives a strong link, while 0.5 gives only 0.0067.' },
    { q: 'You run <code>LabelSpreading(kernel="rbf", gamma=20, alpha=0.99)</code> on the two moons with two labels and leave <code>max_iter</code> at its default. What do you expect?', options: ['A weaker answer than 99.0% (87.6% on the page), because 30 rounds are not enough', 'The same 99.0%', 'An error, because the default is too small', 'Exactly 50%'], answer: 0, why: 'At alpha 0.99 the scores need 160 rounds to settle. The default stops at 30, so the labels have not reached the far parts of the moons: 87.6% on the unlabelled points.' }],
  teachback: { prompt: 'In two sentences, explain to a friend why label spreading beat a logistic regression on the moons, and one case where it would not.', model: 'Label spreading builds a graph from all 300 points and passes the two labels along the links, so each label follows the shape of its moon, while a straight line cannot bend (99.0% against 65.1%). It does not help when the classes overlap, because there is no gap to follow, and a wrong label spreads as far as a right one.' },
  cheat: 'Label spreading: build a graph (rbf weight exp(−γd²), or k nearest neighbours where k counts the point itself), start with the labels as 1s, then repeat F ← αSF + (1 − α)Y until the scores settle. Alpha near 1 lets labels travel far, and the default 30 rounds may stop early. It needs separate shapes: overlap and wrong labels hurt.'
};
