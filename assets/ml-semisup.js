/* ml-semisup.js: semi-supervised learning and learning with few labels for Session 12. Multinomial logistic regression (L-BFGS, scikit-learn's objective), similarity graphs (kNN, rbf, epsilon),
 * label spreading and label propagation exactly as scikit-learn defines them (with a step trace), the "average of the neighbours" rule of the by-hand page, self-training (threshold) with a step trace,
 * the three uncertainty measures and an active-learning loop with a step API, Dijkstra and connected components on an epsilon graph, label-noise injection, accuracy and per-class accuracy, and a keyword
 * weak-supervision engine. Checked against scikit-learn 1.9.1 in tests/test-semisup.js (reference values in tests/reference_semisup.json, made by tests/make-semisup-reference.py).
 *
 * DATA. The digits are scikit-learn's load_digits (assets/data/digits.js, MLDATA.digits: checked equal pixel by pixel and label by label). The toys (two moons, overlapping blobs, the 150-point self-training
 * blobs, the six-node graph, the ten tickets) are MADE BY US (assets/data/toys12.js): every page that shows one says "TOY made by us". The class numbers are pinned (assets/data/pinned12.js, findings12.json inside).
 *
 * DEPENDENCIES. Needs ml-core.js (random numbers). Browser: load core, 'digits', this file, then ui.js and semisup-ui.js; tools/make-pages.js adds 'digits' for 'semisup' and 'semisup' for 'semisupui'. Page libs:
 * ['semisup', 'semisupui', 'toys12', 'pinned12'] as needed. In Node: global.self = global; require('./ml-semisup.js') returns the same ML object (core + this file); the data files are required on demand.
 *
 * GOTCHAS (read these before writing a page)
 *  1. SEEDS. ML.rng(0) equals ML.rng(1) (core: seed || 1). Every `seed` option and ML.safeRng(seed) of this file maps seed s to ML.rng(s + 2), so seeds 0, 1, 2, ... all give different streams. JS random numbers are
 *     NOT numpy's: a fresh JS draw is another random draw. A page that draws its own labelled sets or toys says "fresh run" and quotes ranges measured over seeds, not the class means. Fixed draws of the class
 *     (draw 27, the toys) come from assets/data/pinned12.js and toys12.js (numpy / scikit-learn made them), so the JS reproduces the SAME points.
 *  2. LOGISTIC REGRESSION CONVERGES TIGHTLY, scikit-learn's DOES NOT. ML.lrFit minimises exactly scikit-learn's objective C * sum(log-loss) + 1/2 |W|^2 (intercept not penalised; K > 2 classes: softmax with K weight
 *     vectors; K = 2: ONE weight vector and the sigmoid, as scikit-learn does) with L-BFGS until the largest gradient entry, scaled like scikit-learn's (divided by C * n), is below tol (default 1e-9; scikit-learn's
 *     default is 1e-4). On a problem of 50 images that is a real difference: scikit-learn's default stops after 50 iterations (183 at tol 1e-12; this file needs 80), its probabilities are off by up to 1.2e-2, and a
 *     self-training run that thresholds at 0.8 then labels other images. The tests compare with scikit-learn at tol 1e-12 (agreement 6e-7 in probability on the 50 images, 6e-8 on small problems) and print the
 *     default-tol difference. Class draw 27 (50 labelled digits, C 10, threshold 0.8): scikit-learn at its default tol gives test accuracy 0.9074 with 88.9% of the pool pseudo-labelled and 92.0% of those right (the
 *     pinned class numbers); the exact optimum, which this JS gives, gives 0.9148, 88.5% and 93.8%, new pseudo-labels per round 672, 282, 74, 41, 25, 10, 5, 1, 2, 1 (pinned: 674, 283, 74, 28, 26, 16, 12, 3, 1, 0).
 *     Over the 30 draws of the class the mean test accuracy is 90.70% at the default tol (the class number 0.907) and 90.88% at the exact optimum, yet 28 of the 30 draws differ individually, by up to 1.7 points. The same
 *     holds for the 150-point toy (the deck table 6, 119, 131, 132 labelled; exact: 134) and for the active-learning means (up to 0.56 points: margin at 160 labels 0.9512 against the class 0.9456). Quote the pinned
 *     numbers for the class draw and the class means (pinned12.js); say "fresh run" for a live one. Warm start (w0) only starts nearer: it is not guaranteed to need fewer iterations.
 *  3. LABELS. Unlabelled rows have label -1 (scikit-learn's convention) in every function that takes y. classes = the sorted distinct labels that are not -1. Unlabelled points that no label reaches (no path in
 *     the graph) keep a zero score row; scikit-learn then gives them the FIRST class (argmax of zeros); here transduction does the same and result.reached[i] tells you the row is empty.
 *  4. kNN SEMANTICS. ML.knnGraph(X, k) with includeSelf true (the default) is scikit-learn's kneighbors_graph(X, k) as LabelSpreading uses it: each point's k nearest INCLUDING ITSELF (so k = 7 means 6 other
 *     neighbours). includeSelf false is kneighbors_graph(X = None). Ties in distance: the LOWER row number first. scikit-learn's brute force picks one of the tied points by argpartition, which is not the
 *     lower row. Ties DO occur among the digits (pixels are whole numbers of 1/16, squared distances are exact): in 23 of the 1,257 pool images the 7th and 8th neighbour are at exactly the same distance, in 5 of them
 *     (pool rows 181, 183, 1110, 1134, 1151) scikit-learn takes the other one. The effect on the class draw 27 (knn 7, alpha 0.2): the same test accuracy 0.9333, but 3 of the 1,257 labels differ and the share of
 *     the unlabelled pool that is right is 90.72% instead of the pinned 90.47%; label propagation (1,000 rounds) is more sensitive (41 labels differ, test accuracy 0.8963 instead of 0.8704). A page that must show
 *     the class numbers digit for digit uses ML.poolKnn7() (scikit-learn's own lists, from assets/data/pinned12.js); a page with a live k uses knnGraph and says "fresh run".
 *  5. LABEL SPREADING (scikit-learn's LabelSpreading): affinity A (knn: 1 for each listed neighbour; rbf: exp(-gamma |x - x'|^2) for every pair), S = D^-1/2 A D^-1/2 with D the COLUMN sums of A without the
 *     diagonal (scipy's normed Laplacian of a directed graph: the in-degree; a column that sums to 0 uses 1) and a zero diagonal. F0 = Y (one-hot rows of the labelled points, 0 for the others), then
 *     F <- alpha S F + (1 - alpha) Y. Before each round: stop if sum |F - F_previous| < tol (checked BEFORE the update, F_previous = 0 at the start). nIter = number of updates done (max_iter if never
 *     stopped). Finally every row is divided by its sum (a zero sum counts as 1). scikit-learn's defaults: kernel rbf, gamma 20, n_neighbors 7, alpha 0.2, max_iter 30, tol 1e-3.
 *     LABEL PROPAGATION: P = A / row sums of A (DIAGONAL INCLUDED), F <- P F, every row divided by its sum (a zero sum counts as 1; scikit-learn would give nan for an all-zero row of A), labelled rows reset to
 *     their one-hot labels (hard clamping). Defaults: max_iter 1000, tol 1e-3. alpha is clamped by scikit-learn to (0, 1); this file throws for alpha <= 0 or >= 1 as scikit-learn does. alpha very near 1 (0.9999)
 *     works but needs many rounds (the contraction is alpha): with tol 1e-3 it can stop long before the fixed point, and with max_iter 30 it stops after 30 rounds.
 *     The deck's moons numbers (alpha 0.99: 0.9899 on the 298 unlabelled points) are the converged ones: they need maxIter 5000 (160 rounds are used); with the default 30 the same call stops early and
 *     gives 0.8767 over all 300 points (transduction_). A page that shows converged numbers must pass maxIter.
 *  6. THE BY-HAND RULE IS NOT scikit-learn's. ML.avgPropagation (page propagation-by-hand): every free node becomes the weighted average of its neighbours' scores, labelled nodes keep +1 or -1, scores are signed
 *     numbers (one column), no row normalisation. After round r its scores are 0.5 and 0.4545 for a2 and a3 on the six-node toy (round 1), 0.8945 and 0.7893 (round 10), 0.8947 and 0.7895 (converged), the
 *     numbers of findings12.json. scikit-learn's LabelPropagation keeps TWO columns and divides each row by its sum after every round, so in round 1 a2 gets (1, 0) = score 1.0, not 0.5; both converge to the same
 *     scores (the harmonic solution) and give the same signs from round 1 on. ML.signedSpreading is LabelSpreading's recursion with one signed column (alpha S f + (1 - alpha) y); its sign equals the winning
 *     column of scikit-learn's two-column run, its size does not (scikit-learn divides by the row sum).
 *  7. SELF-TRAINING (SelfTrainingClassifier(LogisticRegression, criterion 'threshold')): each round: fit on the labelled points (originals + pseudo-labels so far), predict the unlabelled, a point gets a pseudo-label
 *     when its top probability is STRICTLY above the threshold (">"), pseudo-labels are never revised; stop when a round adds nothing, when all are labelled, or after maxIter rounds (scikit-learn's default
 *     max_iter = 10 and threshold = 0.75). A final fit on everything labelled gives the model. n_iter counts rounds including the last empty one; with the default max_iter the class draw uses all 10 rounds
 *     (round 10 adds nothing) and scikit-learn reports termination 'max_iter'. A labelled set with ONE class only: scikit-learn raises ValueError ("This solver needs samples of at least 2 classes in the data, but
 *     the data contains only one class: c"); ML.lrFit throws an Error with the same text, so selfTrainer.step() and activeLearner throw too (guard it on the page; a class that has no labelled point can never
 *     get a pseudo-label). Zero new pseudo-labels in a round is normal and ends the run (reason 'no_change'). Warm start: each fit starts from the previous one (the same optimum).
 *  8. ACTIVE LEARNING. Pool = all rows that are not yet labelled, in ascending row order. A strategy scores every pool row (higher = ask first): least confidence 1 - p_max, margin -(p_1 - p_2) (the SMALLEST
 *     margin first), entropy -sum p ln p (0 ln 0 = 0, natural log), random = a seeded shuffle. The `batch` best scores are asked; TIES go to the LOWER row number (numpy: argsort(-score, kind = 'stable')).
 *     The class loop (findings12.py) used numpy's default quicksort, whose ties are arbitrary, and entropy with log(p + 1e-12); no tie occurs among the 1,247 digits at 4 decimals and the 1e-12 changes a score by
 *     less than 1e-10, so the picks agree (tests compare the JS loop with a Python loop that uses the stable rule and the exact entropy). The FIRST BATCH is the start set: opts.start (row numbers) or
 *     startPerClass (default 1) random rows per class drawn with ML.safeRng(seed) (a class with no row is skipped); the class start sets (default_rng(2000)) are in pinned12 (uncertain.start, active_run.start_chunk).
 *     'random' needs opts.randomOrder (a permutation of the rows) only for tests: the first `batch` unlabelled rows of that order are asked.
 *  9. TIMINGS are for a laptop (Apple silicon, Node 18; tests/test-semisup.js prints them): see the TIMINGS block at the end of the header.
 *
 * ---------------------------------------------------------------- CONVENTIONS
 *  X is an array of rows (arrays or Float64Arrays) OR a flat matrix {A: Float64Array (n * d, row-major), n, d} (ML.toFlat(X) makes one; the digits come flat). y: array of labels (integers; -1 = unlabelled).
 *  Everything returned is a plain Array unless the name says Float64Array / Int32Array. Randomness from opts.seed (a number) or opts.rng (a function from ML.rng).
 *
 * ---------------------------------------------------------------- SMALL HELPERS
 *  ML.safeRng(seed) -> ML.rng(seed + 2)    ML.toFlat(X) -> {A, n, d}    ML.accuracyOf(yTrue, yPred) -> share equal (NaN for none)
 *  ML.perClassAccuracy(yTrue, yPred, K) -> {acc [K] (recall of each class, NaN if the class is absent), n [K] (true count), correct [K]}   classes 0..K-1
 *  ML.setProbability(p, i, v) -> new array: p with entry i set to v (clamped to 0..1) and the others scaled to keep the sum 1 (equal split if the others were all 0). For the rows of uncertainty-sampling.
 *
 * ---------------------------------------------------------------- LOGISTIC REGRESSION
 *  ML.lrFit(X, y, {C = 1, maxIter = 3000, tol = 1e-9, rows, w0, oneClass = 'throw', m = min(100, parameters)}) -> model        sklearn LogisticRegression(C, max_iter) (see gotcha 2)
 *      y[i] is the label of row i of X; EVERY distinct value of y on the training rows is a class, so a partial label vector with -1 for unlabelled rows would get -1 as a class: leave those rows out with
 *      rows (optional array of row numbers; trains on those rows only, y stays indexed by the row of X). (selfTrainer and spreader take -1 = unlabelled themselves.) w0 = a previous model (warm start, used when it has the same classes).
 *      oneClass 'constant': a single-class training set returns a model that gives that class probability 1 (default: throw the scikit-learn error).
 *      model = {classes, K (number of classes), binary (K = 2: one weight vector), d, C, coef (Float64Array K x d row-major, or 1 x d when binary), intercept (Float64Array), nIter, nEval, converged,
 *               gradMax (largest scaled gradient entry), objective (C sum log-loss + 1/2 |W|^2), ms,
 *               predictProba(X, rows?) -> Float64Array (nRows x K, columns in the order of classes), predict(X, rows?) -> [labels], score(X, y, rows?) -> accuracy,
 *               proba(x) -> [K] for one vector, decision(x) -> [K] logits (binary: [z] one number, the log-odds of the second class)}
 *      Cost: about 1.6 M multiply-adds per function and gradient evaluation for 1,257 x 64 and 10 classes.
 *
 * ---------------------------------------------------------------- SIMILARITY GRAPHS
 *  ML.knnGraph(X, k, {includeSelf = true}) -> {kind 'knn', n, k, includeSelf, nbr (Int32Array n x k, nearest first), dist (Float64Array n x k, Euclidean)}   ML.knnSearch(Xtrain, Xquery, k) -> {nbr, dist}
 *      the k nearest TRAIN rows of every query row (no self exclusion: scikit-learn's predict_proba of a new point). Brute force O(n m d). 1,257 digits (k = 7): see TIMINGS.
 *  ML.poolKnn7() -> the same kind of graph for the 1,257 pool images and k = 7 with scikit-learn's own neighbour lists (pinned12.js knn7_pool; fields as above plus source 'scikit-learn', tieRows [23 rows]); cached.
 *  ML.rbfGraph(X, gamma) -> {kind 'rbf', n, gamma, K (Float64Array n x n), diagonal 1}   exp(-gamma |x - x'|^2), as sklearn rbf_kernel.
 *  ML.matrixGraph(W) -> {kind 'matrix', n, K}   a ready weight matrix (array of rows or flat Float64Array n x n): scikit-learn's callable kernel. The diagonal is used as it is.
 *  ML.epsGraph(X, eps) -> {kind 'eps', n, eps, adj (Int32Array per node, ascending), w (Float64Array per node: the distances), nEdges}   an edge between two points at distance <= eps (radius_neighbors_graph(mode = 'distance'),
 *      no self loops), the weight is the Euclidean distance.
 *  ML.connectedComponents(g) -> {count, label (Int32Array), sizes []}      g = {n, adj}   ML.dijkstra(g, source) -> {dist (Float64Array, Infinity = unreachable), prev (Int32Array, -1 = none)}
 *  ML.pathTo(prev, target) -> [nodes from the source to target] or []      ML.alongData(X, eps, a, b, {graph}) -> {straight, along (Infinity if no path), sameComponent, path (row numbers), components, eps}
 *      a and b are row numbers of X or coordinate arrays [x, y] (a coordinate point is joined to every data point within eps; the path then has -1 (a) and -2 (b) for the two ends). straight = Euclidean distance.
 *
 * ---------------------------------------------------------------- LABEL SPREADING AND LABEL PROPAGATION (scikit-learn 1.9.1 semantics, gotchas 3 to 6)
 *  ML.spreader(variant, X, y, {kernel = 'rbf' | 'knn', gamma = 20, nNeighbors = 7, alpha = 0.2, maxIter (30 spreading, 1000 propagation), tol = 1e-3, graph, W, history = false}) -> sp   variant 'spreading' | 'propagation'
 *      graph = a graph made by knnGraph / rbfGraph / matrixGraph (reuse it for sliders: the knn search is the slow part); W = a weight matrix (kernel = callable); otherwise the graph is built from X.
 *      sp = {variant, n, K, classes, alpha, tol, maxIter, round (updates done), change (sum |F - F_previous| of the last update; Infinity before the first), done, converged (stopped by tol), F (Float64Array n x K, the
 *            current raw scores), Y, labelled (Uint8Array), history (array of Float64Array copies of F: [0] = the start, [r] = after round r; only when history is true),
 *            step() -> false when finished (tol reached or maxIter updates done), true after one more update,   run(maxRounds = Infinity) -> sp (steps until finished or maxRounds more rounds),
 *            scores() -> Float64Array n x K: F with every row divided by its sum (what label_distributions_ is),  transduction() -> [labels] (argmax of scores; zero rows get classes[0]),
 *            reached(i) -> true if row i of F is not all zero,  result() -> {classes, F (normalised), transduction, nIter, converged, change, reached (Uint8Array), predictProba(Xnew), predict(Xnew)}}
 *      predictProba(Xnew) is scikit-learn's inductive rule: knn: sum the rows of F of the k nearest TRAIN points of the new point; rbf: sum_j exp(-gamma |x - x_j|^2) F_j; then divide by the row sum (an all-zero row stays zero).
 *      Errors: no labelled point (scikit-learn: argmax of an empty sequence), alpha outside (0, 1), kernel 'matrix' with predict.
 *  ML.labelSpreading(X, y, opts) = ML.spreader('spreading', X, y, opts).run().result()      ML.labelPropagation(X, y, opts) = ML.spreader('propagation', ...).run().result()
 *  ML.spreadingOperator(graph, variant) -> {n, indptr, idx, val}   the matrix S (spreading) or P (propagation) as CSR, for pages that draw the edges or show one row.
 *  THE BY-HAND RULE (gotcha 6; W = weight matrix of the six-node graph, array of rows or flat n x n; fixed = array with the value of a labelled node (+1 / -1) and null (or NaN) for a free node):
 *  ML.avgPropagation(W, fixed, {rounds = 200, tol = 0, init = 0}) -> {history (array of Float64Array: [r] = scores after r rounds, [0] = the start), rounds (done), converged (max change < tol), final, change}
 *      each round every free node with a positive weight sum becomes sum_j W[i][j] f[j] / sum_j W[i][j] (all values of the previous round at once); labelled nodes keep their value. tol > 0 stops when the largest change < tol.
 *  ML.avgPropagationStep(W, fixed, f) -> the next score vector      ML.avgPropagationExplain(W, f, i) -> {i, terms [{j, w, score, product}], sumW, sumProduct, value (= sumProduct / sumW)} the arithmetic of one node.
 *  ML.signedSpreading(W, fixed, {alpha = 0.2, rounds = 200, tol = 0}) -> {history, rounds, converged, final}   f <- alpha S f + (1 - alpha) y0 with S = D^-1/2 W D^-1/2 (D = row sums, W symmetric) and y0 = the fixed values (0 for free).
 *  ML.graphToyW(bridge = 0.2) -> the 6 x 6 weight matrix (array of rows) of the six-node toy: a1 a2 a3 and b1 b2 b3 are triangles of weight 1, the bridge a3-b1 has weight `bridge`; ML.GRAPH_TOY_FIXED = [1, null, null, null, null, -1].
 *
 * ---------------------------------------------------------------- SELF-TRAINING (gotcha 7)
 *  ML.selfTrainer(X, y, {C = 10, threshold = 0.75, maxIter = 10 (Infinity = no limit), truth, evalX, evalY, lr: {tol, maxIter}, oneClass}) -> tr      y: -1 = unlabelled. truth (labels of ALL rows, never used to fit) gives the
 *      pseudo-label accuracy; evalX / evalY (default: X and truth, if truth is given) give the accuracy of the model after every round.
 *      tr = {n, K, classes (of the labelled start), round (rounds done), done, reason (null | 'no_change' | 'max_iter' | 'all_labeled' once finished), label (Int32Array: transduction_ so far), labeledIter (Int32Array: -1 never, 0 the
 *            originals, r the round that labelled it), model (the last fit), rounds [records], accuracy [] (accuracy[r] = accuracy of the model fitted on the labelled set after r rounds: [0] = supervised only),
 *            step() -> record or null (null when done), finish() -> tr (the final fit, reason), run() -> tr, nLabelled(), nPseudo(), pseudoAccuracy() -> {n, correct, accuracy} over all pseudo-labels so far}
 *      record = {round, nLabelledBefore, nUnlabelledBefore, modelAccuracy (of the model that labelled in this round), selected (Int32Array of row numbers), nSelected, maxProba (Float64Array aligned with selected),
 *                perClass [K] (new pseudo-labels per class, in the order of classes), correct (new pseudo-labels that are right, NaN without truth), pseudoAccuracy (correct / nSelected, NaN if none),
 *                cumPseudo, cumCorrect, cumAccuracy, nLabelledAfter, lrIter, ms}
 *  ML.selfTraining(X, y, opts) = ML.selfTrainer(X, y, opts).run()        ML.selfTrainingGen(X, y, opts) -> generator: yields each record, returns the finished trainer (use it to time-slice a long run).
 *
 * ---------------------------------------------------------------- UNCERTAINTY AND ACTIVE LEARNING (gotcha 8)
 *  ML.leastConfidence(p) = 1 - max p      ML.top2Margin(p) = p_1 - p_2 (small = torn; 0 for one class)      ML.entropy(p) = -sum p ln p (nats)       ML.uncertaintyScore(p, strategy) -> number, higher = ask first
 *  ML.STRATEGIES = ['random', 'least confidence', 'margin', 'entropy']; aliases accepted: 'least_confidence', 'leastConfidence', 'lc', 'least'.
 *  ML.queryOrder(P, K, strategy, {exclude}) -> pool positions ordered best first (ties: lower position first). P = Float64Array (m x K) of probabilities of m pool rows.
 *  ML.activeLearner(X, y, {strategy = 'margin', batch = 10, C = 10, start, startPerClass = 1, seed = 2, evalX, evalY, randomOrder, lr: {tol, maxIter}}) -> al      y = the true labels (the oracle's answers)
 *      al = {n, labelled (array of rows in the order they were labelled), pool() -> unlabelled rows ascending, model, history [{labels, accuracy, picked}] (history[0] = the start set, accuracy = on evalX / evalY, NaN
 *            without them), strategy, batch, round,
 *            step(nAsk = batch) -> {picked (rows, best first), scores (their scores), labels (n labelled after), accuracy},  run(rounds) -> al,  queryScores() -> Float64Array (pool order) the strategy's score of every
 *            pool row now (not for 'random'),  setStrategy(name)}
 *      Accuracy after a step is of the model refitted on all labels so far.
 *
 * ---------------------------------------------------------------- NOISE, TOYS, DATA
 *  ML.flipLabels(y, share, {seed, nClasses, exact = false}) -> {y (a copy with flips), flipped (rows), share}   independent flips with probability share (findings12.py), each to a uniformly random OTHER class
 *      (y + 1 + randint(K - 1)) mod K; exact true flips round(share n) rows chosen without replacement.
 *  ML.labelledDraw(y, perClass, {seed, classes}) -> rows (perClass random rows of every class without replacement, class by class)     ML.partialLabels(y, rows) -> y with -1 except at rows
 *  ML.makeBlobs({n: [75, 75], centres: [[x, y], ...], sd = 1, seed}) -> {X, y}      ML.overlapBlobs(n = 600, {sd = 1.5, centres = [-1, 1], seed}) -> {X, y}   (two classes, the toy of slide 17; first half class 0)
 *  ML.makeMoons(n = 300, noise = 0.07, {seed, shuffle = true}) -> {X, y}   sklearn make_moons construction with JS random numbers (the pinned 300 moons are ML.moons12())
 *  ML.digits12() -> {n 1797, d 64, A (Float64Array pixels / 16), raw (Uint8Array 0..16), y (Int8Array)}      cached. ML.digitsSplit() -> {pool, test} each {n, d, A (pixels / 16), y (Int8Array), rows (Int32Array: the row of
 *      load_digits), raw (Uint8Array 0..16)}: the class split (train_test_split, stratified, random_state 12): pool 1,257, test 540.   ML.digitPixels(poolRow) -> [64 values 0..16] of a pool row.
 *  ML.toys12() -> toys12.js (TOYS12)      ML.pinned12() -> pinned12.js (PINNED12)      ML.moons12() -> {X [[x, y]], y, tip0, tip1, wrongPoint, A, B, C, eps}      ML.classDraw() -> pinned12.class_draw
 *  ML.weakSupervision(tickets, rules) -> {rows [{text, truth, votes [{rule, label, keyword}], counts {label: n}, majority (label or null), status ('label' | 'tie' | 'none'), correct (true | false | null)}],
 *      totals {n, labelled, right, wrong, tie, none}}   tickets [{text, truth}], rules [{name, keywords [..], label}]. A rule votes once for a ticket if ANY keyword occurs in the text (case-insensitive substring, as
 *      the regular expression "refund|charged" of the deck code does); the label with the most votes wins; the two highest vote counts equal = 'tie'; no vote = 'none'. Empty keywords are ignored.
 *      ML.tickets12() and ML.defaultRules() give fresh copies of the ten tickets and the three rules of the deck (from toys12.js; edit the copies, not the data).
 *
 * ---------------------------------------------------------------- TIMINGS (tests/test-semisup.js prints the Node column; the Chrome column was measured once on the same machine, headless Chrome, in a make-pages page)
 *  Node v18.18.2 / headless Chrome (two runs, or one where one number is given); the numbers move by tens of percent from run to run.
 *    lrFit, 50 labelled digits (C 10, tol 1e-9, 80 iterations) ......................... 46 ms (first call, includes JIT) / 10 ms
 *    lrFit, all 1,257 pool images (C 10, 206 iterations) ................................ 318 ms / 287 to 336 ms
 *    knnGraph, 1,257 x 64, k 7 .......................................................... 173 ms / 67 to 76 ms
 *    label spreading, 300 moons, rbf gamma 20, alpha 0.99, 160 rounds, graph built inside ... 17 ms / 7 to 20 ms (the pinned 300-point case of the target: under 50 ms)
 *    label spreading, 1,257 digits, knn 7, graph reused, 6 rounds ....................... 10 ms / 4 to 5 ms (ML.poolKnn7() is a shipped graph, not computed)
 *    label spreading, 1,257 digits, knn 7 with its own graph (a first click) ............ 180 ms / 66 ms
 *    self-training, class draw 27, 10 rounds = 11 fits of 50 to 1,257 labels ............ 1,198 ms / 1,111 to 1,178 ms in all
 *        by the generator (selfTrainingGen) or step(): the first round takes about 15 ms, later rounds 70 to 135 ms each (L-BFGS iterations per fit 80, 86, 92, 100, 99, 100, 94, 93, 90, 80);
 *        a page runs it slice by slice (one step per animation frame, a progress bar) and nothing blocks longer than about 140 ms. The whole run is NOT instant: about 1.2 s.
 *    active learning, 15 rounds of 10 (16 fits, 10 to 160 labels), margin ................. 464 ms / 438 ms
 *    epsGraph of the 300 moons at 0.2 ................................................... 0.3 ms in the test, 3.5 to 6 ms in three cold calls; connectedComponents and one Dijkstra: under 1 ms each (Node)
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) { const base = require('./ml-core.js'); module.exports = Object.assign(base, factory(base)); }
  else root.ML = Object.assign(root.ML || {}, factory(root.ML));
})(typeof self !== 'undefined' ? self : this, function (ML) {
  'use strict';
  if (!ML || !ML.rng) throw new Error('ml-semisup.js needs ml-core.js to be loaded first');
  const out = {};
  const EPS = 2.220446049250313e-16;
  const globalObj = () => (typeof self !== 'undefined' ? self : globalThis);
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

  /* ================= small helpers ================= */
  out.safeRng = (seed) => ML.rng((seed >>> 0) + 2);
  const rngOf = (o, dflt) => (o && typeof o.rng === 'function' ? o.rng : out.safeRng(o && o.seed != null ? o.seed : dflt));
  /** rows or a flat matrix -> {A, n, d}; every value must be finite */
  function flat(X, who) {
    if (X && X.A && X.n != null) return X;
    if (!X || !X.length) throw new Error((who || 'toFlat') + ': empty data');
    const n = X.length, d = X[0].length, A = new Float64Array(n * d);
    for (let i = 0; i < n; i++) { const r = X[i]; if (!r || r.length !== d) throw new Error((who || 'toFlat') + ': all rows must have the same length (row ' + i + ')'); for (let j = 0; j < d; j++) { const v = r[j]; if (!isFinite(v)) throw new Error((who || 'toFlat') + ': row ' + i + ' has a value that is not finite'); A[i * d + j] = v; } }
    return { A, n, d };
  }
  out.toFlat = (X) => flat(X, 'toFlat');
  out.accuracyOf = function (yTrue, yPred) { const n = yTrue.length; if (!n) return NaN; let c = 0; for (let i = 0; i < n; i++) if (yTrue[i] === yPred[i]) c++; return c / n; };
  out.perClassAccuracy = function (yTrue, yPred, K) {
    const n = new Array(K).fill(0), correct = new Array(K).fill(0);
    for (let i = 0; i < yTrue.length; i++) { const t = yTrue[i]; if (t >= 0 && t < K) { n[t]++; if (yPred[i] === t) correct[t]++; } }
    return { acc: n.map((c, k) => (c ? correct[k] / c : NaN)), n, correct };
  };
  out.setProbability = function (p, i, v) {
    v = Math.min(1, Math.max(0, v)); const q = new Array(p.length); let rest = 0; for (let j = 0; j < p.length; j++) if (j !== i) rest += p[j];
    for (let j = 0; j < p.length; j++) q[j] = j === i ? v : rest > 0 ? p[j] * (1 - v) / rest : p.length > 1 ? (1 - v) / (p.length - 1) : 0;
    return q;
  };
  const argmaxFirst = (a, off, K) => { let b = 0, bv = a[off]; for (let k = 1; k < K; k++) if (a[off + k] > bv) { bv = a[off + k]; b = k; } return b; };

  /* ================= L-BFGS (strong Wolfe line search) ================= */
  const dotv = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const maxAbs = (a) => { let m = 0; for (let i = 0; i < a.length; i++) { const v = Math.abs(a[i]); if (v > m) m = v; } return m; };
  function cubicMin(a1, f1, g1, a2, f2, g2) {
    const d1 = g1 + g2 - 3 * (f1 - f2) / (a1 - a2), s = d1 * d1 - g1 * g2; if (!(s >= 0)) return NaN;
    const d2 = (a2 > a1 ? 1 : -1) * Math.sqrt(s); return a2 - (a2 - a1) * (g2 + d2 - d1) / (g2 - g1 + 2 * d2);
  }
  /** fg(x, g) fills g with the gradient and returns f. Minimises until max |g| <= gtol. Returns {x, f, g, iter, nEval, converged, gmax}. */
  function lbfgs(fg, x0, o) {
    const n = x0.length, m = o.m || 10, maxIter = o.maxIter, gtol = o.gtol, C1 = 1e-4, C2 = 0.9;
    const x = Float64Array.from(x0), g = new Float64Array(n); let f = fg(x, g), nEval = 1, iter = 0, converged = false;
    const S = [], Y = [], RHO = [], xn = new Float64Array(n), gn = new Float64Array(n), xb = new Float64Array(n), gb = new Float64Array(n), d = new Float64Array(n), q = new Float64Array(n), al = new Float64Array(m);
    let fn = 0, gdn = 0, fb = Infinity, ab = 0;
    for (; iter < maxIter; iter++) {
      if (maxAbs(g) <= gtol) { converged = true; break; }
      const k = S.length; q.set(g);
      for (let i = k - 1; i >= 0; i--) { const a = RHO[i] * dotv(S[i], q); al[i] = a; const y = Y[i]; for (let t = 0; t < n; t++) q[t] -= a * y[t]; }
      const gamma = k ? dotv(S[k - 1], Y[k - 1]) / dotv(Y[k - 1], Y[k - 1]) : 1; for (let t = 0; t < n; t++) q[t] *= gamma;
      for (let i = 0; i < k; i++) { const b = RHO[i] * dotv(Y[i], q), s = S[i], c = al[i] - b; for (let t = 0; t < n; t++) q[t] += c * s[t]; }
      for (let t = 0; t < n; t++) d[t] = -q[t];
      let gd = dotv(g, d); if (!(gd < 0)) { S.length = 0; Y.length = 0; RHO.length = 0; for (let t = 0; t < n; t++) d[t] = -g[t]; gd = -dotv(g, g); }
      const a0 = S.length ? 1 : Math.min(1, 1 / Math.sqrt(dotv(g, g)));
      const noise = 8 * EPS * Math.max(1, Math.abs(f)); fb = Infinity; ab = 0;
      const evalAt = (a) => {
        for (let t = 0; t < n; t++) xn[t] = x[t] + a * d[t]; fn = fg(xn, gn); nEval++; gdn = dotv(gn, d);
        if (fn < fb) { fb = fn; ab = a; xb.set(xn); gb.set(gn); }
        return fn;
      };
      let got = false;
      const zoom = (lo, flo, glo, hi, fhi, ghi) => {
        for (let j = 0; j < 30; j++) {
          const w = Math.abs(hi - lo); let aj = cubicMin(lo, flo, glo, hi, fhi, ghi); const mn = Math.min(lo, hi) + 0.1 * w, mx = Math.max(lo, hi) - 0.1 * w;
          if (!isFinite(aj) || aj < mn || aj > mx) aj = (lo + hi) / 2;
          if (w < 1e-16 * Math.max(1, Math.abs(lo))) return false;
          const fj = evalAt(aj);
          if (fj > f + C1 * aj * gd + noise || fj >= flo) { hi = aj; fhi = fj; ghi = gdn; }
          else { if (Math.abs(gdn) <= -C2 * gd) return true; if (gdn * (hi - lo) >= 0) { hi = lo; fhi = flo; ghi = glo; } lo = aj; flo = fj; glo = gdn; }
        }
        return false;
      };
      let aPrev = 0, fPrev = f, gPrev = gd, a = a0;
      for (let i = 0; i < 30 && !got; i++) {
        const fa = evalAt(a);
        if (fa > f + C1 * a * gd + noise || (i > 0 && fa >= fPrev)) { got = zoom(aPrev, fPrev, gPrev, a, fa, gdn); break; }
        if (Math.abs(gdn) <= -C2 * gd) { got = true; break; }
        if (gdn >= 0) { got = zoom(a, fa, gdn, aPrev, fPrev, gPrev); break; }
        aPrev = a; fPrev = fa; gPrev = gdn; a *= 2.5;
      }
      if (!got) {                                                            // the line search failed: take the best point seen if it is lower, else restart from steepest descent once, else stop
        if (fb < f) { xn.set(xb); gn.set(gb); fn = fb; got = true; }
        else if (S.length) { S.length = 0; Y.length = 0; RHO.length = 0; iter--; continue; }
        else break;
      }
      const s = new Float64Array(n), y = new Float64Array(n); for (let t = 0; t < n; t++) { s[t] = xn[t] - x[t]; y[t] = gn[t] - g[t]; }
      const sy = dotv(s, y); if (sy > 1e-14 * Math.sqrt(dotv(s, s) * dotv(y, y))) { S.push(s); Y.push(y); RHO.push(1 / sy); if (S.length > m) { S.shift(); Y.shift(); RHO.shift(); } }
      x.set(xn); g.set(gn); f = fn;
    }
    return { x, f, g, iter, nEval, converged: converged || maxAbs(g) <= gtol, gmax: maxAbs(g) };
  }

  /* ================= logistic regression ================= */
  out.lrFit = function (X, y, o) {
    o = o || {}; const M = flat(X, 'lrFit'), d = M.d, A = M.A, C = o.C == null ? 1 : o.C, t0 = now();
    const rows = o.rows ? Int32Array.from(o.rows) : Int32Array.from({ length: M.n }, (_, i) => i), N = rows.length; if (!N) throw new Error('lrFit: no training rows');
    const set = new Set(); for (let r = 0; r < N; r++) set.add(y[rows[r]]); const classes = Array.from(set).sort((a, b) => a - b), K = classes.length;
    if (K < 2) {
      if (o.oneClass === 'constant') return constantModel(classes[0], d, C);
      throw new Error('This solver needs samples of at least 2 classes in the data, but the data contains only one class: ' + classes[0]);
    }
    const cidx = new Map(classes.map((c, i) => [c, i])), yi = new Int32Array(N); for (let r = 0; r < N; r++) yi[r] = cidx.get(y[rows[r]]);
    const bin = K === 2, P = bin ? d + 1 : K * (d + 1), Z = new Float64Array(K), E = new Float64Array(K);
    const fg = bin ? function (p, g) {
      g.fill(0); let f = 0;
      for (let r = 0; r < N; r++) {
        const off = rows[r] * d; let z = p[d]; for (let j = 0; j < d; j++) z += p[j] * A[off + j];
        const t = yi[r], e = Math.exp(-Math.abs(z)), sp = (z > 0 ? z : 0) + Math.log1p(e), sg = z >= 0 ? 1 / (1 + e) : e / (1 + e);
        f += C * (sp - (t ? z : 0)); const c = C * (sg - t); g[d] += c; for (let j = 0; j < d; j++) g[j] += c * A[off + j];
      }
      for (let j = 0; j < d; j++) { f += 0.5 * p[j] * p[j]; g[j] += p[j]; } return f;
    } : function (p, g) {
      g.fill(0); let f = 0; const kd = K * d;
      for (let r = 0; r < N; r++) {
        const off = rows[r] * d; let mx = -Infinity;
        for (let k = 0; k < K; k++) { let z = p[kd + k]; const wo = k * d; for (let j = 0; j < d; j++) z += p[wo + j] * A[off + j]; Z[k] = z; if (z > mx) mx = z; }
        let s = 0; for (let k = 0; k < K; k++) { const e = Math.exp(Z[k] - mx); E[k] = e; s += e; }
        const t = yi[r]; f += C * (mx + Math.log(s) - Z[t]);
        for (let k = 0; k < K; k++) { const c = C * (E[k] / s - (k === t ? 1 : 0)), wo = k * d; g[kd + k] += c; for (let j = 0; j < d; j++) g[wo + j] += c * A[off + j]; }
      }
      for (let t = 0; t < kd; t++) { f += 0.5 * p[t] * p[t]; g[t] += p[t]; } return f;
    };
    let w0 = new Float64Array(P);
    if (o.w0 && o.w0.classes && o.w0.classes.length === K && o.w0.classes.every((c, i) => c === classes[i]) && o.w0.d === d) { w0.set(o.w0.coef); w0.set(o.w0.intercept, o.w0.coef.length); }
    const res = lbfgs(fg, w0, { maxIter: o.maxIter == null ? 3000 : o.maxIter, gtol: (o.tol == null ? 1e-9 : o.tol) * C * N, m: o.m || Math.min(100, P) });
    const nc = bin ? 1 : K, coef = res.x.slice(0, nc * d), intercept = res.x.slice(nc * d, nc * d + nc);
    return makeModel({ classes, K, binary: bin, d, C, coef, intercept, nIter: res.iter, nEval: res.nEval, converged: res.converged, gradMax: res.gmax / (C * N), objective: res.f, ms: now() - t0 });
  };
  function constantModel(c, d, C) {
    return makeModel({ classes: [c], K: 1, binary: false, d, C, coef: new Float64Array(d), intercept: new Float64Array(1), nIter: 0, nEval: 0, converged: true, gradMax: 0, objective: 0, ms: 0 });
  }
  function makeModel(m) {
    const { classes, K, binary, d, coef, intercept } = m;
    const logits = (A, off, z) => { if (binary) { let s = intercept[0]; for (let j = 0; j < d; j++) s += coef[j] * A[off + j]; z[0] = s; return 1; } for (let k = 0; k < K; k++) { let s = intercept[k]; const wo = k * d; for (let j = 0; j < d; j++) s += coef[wo + j] * A[off + j]; z[k] = s; } return K; };
    const prob = (A, off, z, P, po) => {
      if (K === 1) { P[po] = 1; return; }
      if (binary) { logits(A, off, z); const zz = z[0], e = Math.exp(-Math.abs(zz)), p1 = zz >= 0 ? 1 / (1 + e) : e / (1 + e); P[po] = 1 - p1; P[po + 1] = p1; return; }
      logits(A, off, z); let mx = -Infinity; for (let k = 0; k < K; k++) if (z[k] > mx) mx = z[k]; let s = 0; for (let k = 0; k < K; k++) { z[k] = Math.exp(z[k] - mx); s += z[k]; } for (let k = 0; k < K; k++) P[po + k] = z[k] / s;
    };
    m.predictProba = function (X, rows) {
      const M = flat(X, 'predictProba'); if (M.d !== d) throw new Error('predictProba: the model has ' + d + ' features, X has ' + M.d);
      const R = rows || null, nr = R ? R.length : M.n, P = new Float64Array(nr * K), z = new Float64Array(Math.max(K, 1));
      for (let r = 0; r < nr; r++) prob(M.A, (R ? R[r] : r) * d, z, P, r * K); return P;
    };
    m.predict = function (X, rows) { const P = m.predictProba(X, rows), nr = P.length / K, lab = new Array(nr); for (let r = 0; r < nr; r++) lab[r] = classes[argmaxFirst(P, r * K, K)]; return lab; };
    m.score = function (X, y, rows) { const pr = m.predict(X, rows); let c = 0; for (let r = 0; r < pr.length; r++) if (pr[r] === y[rows ? rows[r] : r]) c++; return pr.length ? c / pr.length : NaN; };
    m.proba = function (x) { const P = new Float64Array(K), z = new Float64Array(Math.max(K, 1)); prob(Float64Array.from(x), 0, z, P, 0); return Array.from(P); };
    m.decision = function (x) { const z = new Float64Array(Math.max(K, 1)), n = logits(Float64Array.from(x), 0, z); return Array.from(z.subarray(0, n)); };
    return m;
  }

  /* ================= similarity graphs ================= */
  /** the k nearest rows of T for every row of Q. self = true: row i of Q IS row i of T (it competes with distance 0 unless excludeSelf). Ties: lower T row first. */
  function nearest(Q, T, k, excludeSelf) {
    const d = T.d, nq = Q.n, nt = T.n, nbr = new Int32Array(nq * k), dist = new Float64Array(nq * k), bd = new Float64Array(k), bi = new Int32Array(k);
    for (let i = 0; i < nq; i++) {
      let cnt = 0; const qo = i * d;
      for (let j = 0; j < nt; j++) {
        if (excludeSelf && j === i) continue;
        const to = j * d; let s = 0; for (let c = 0; c < d; c++) { const t = Q.A[qo + c] - T.A[to + c]; s += t * t; }
        if (cnt === k && !(s < bd[k - 1])) continue;
        let p = cnt < k ? cnt : k - 1; while (p > 0 && bd[p - 1] > s) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; } bd[p] = s; bi[p] = j; if (cnt < k) cnt++;
      }
      for (let t = 0; t < k; t++) { nbr[i * k + t] = bi[t]; dist[i * k + t] = Math.sqrt(bd[t]); }
    }
    return { nbr, dist };
  }
  out.knnGraph = function (X, k, o) {
    const M = flat(X, 'knnGraph'), self = !(o && o.includeSelf === false), avail = M.n - (self ? 0 : 1);
    if (!(k >= 1) || k > avail) throw new Error('knnGraph: k must be between 1 and ' + avail + ' (n = ' + M.n + ')');
    const r = nearest(M, M, k, !self); return { kind: 'knn', n: M.n, k, includeSelf: self, nbr: r.nbr, dist: r.dist };
  };
  let poolKnnCache = null;
  out.poolKnn7 = function () {
    if (poolKnnCache) return poolKnnCache;
    const T = out.pinned12().knn7_pool, P = out.digitsSplit().pool, k = T.k, n = P.n, d = P.d, nbr = Int32Array.from(T.nbr), dist = new Float64Array(n * k);
    for (let i = 0; i < n; i++) for (let t = 0; t < k; t++) { const j = nbr[i * k + t]; let s = 0; for (let c = 0; c < d; c++) { const v = P.A[i * d + c] - P.A[j * d + c]; s += v * v; } dist[i * k + t] = Math.sqrt(s); }
    return (poolKnnCache = { kind: 'knn', n, k, includeSelf: true, nbr, dist, source: 'scikit-learn', tieRows: T.boundary_tie_rows.slice() });
  };
  out.knnSearch = function (Xtrain, Xquery, k) {
    const T = flat(Xtrain, 'knnSearch'), Q = flat(Xquery, 'knnSearch'); if (T.d !== Q.d) throw new Error('knnSearch: different numbers of features'); if (k > T.n) throw new Error('knnSearch: k > n');
    return nearest(Q, T, k, false);
  };
  out.rbfGraph = function (X, gamma) {
    const M = flat(X, 'rbfGraph'), n = M.n, d = M.d, K = new Float64Array(n * n);
    for (let i = 0; i < n; i++) { K[i * n + i] = 1; for (let j = i + 1; j < n; j++) { let s = 0; for (let c = 0; c < d; c++) { const t = M.A[i * d + c] - M.A[j * d + c]; s += t * t; } const v = Math.exp(-gamma * s); K[i * n + j] = v; K[j * n + i] = v; } }
    return { kind: 'rbf', n, gamma, K };
  };
  out.matrixGraph = function (W) {
    let K, n; if (W instanceof Float64Array) { n = Math.round(Math.sqrt(W.length)); K = W; } else { n = W.length; K = new Float64Array(n * n); for (let i = 0; i < n; i++) { if (W[i].length !== n) throw new Error('matrixGraph: W must be square'); for (let j = 0; j < n; j++) K[i * n + j] = W[i][j]; } }
    return { kind: 'matrix', n, K };
  };
  out.epsGraph = function (X, eps) {
    const M = flat(X, 'epsGraph'), n = M.n, d = M.d, adjL = Array.from({ length: n }, () => []), wL = Array.from({ length: n }, () => []), e2 = eps * eps; let nEdges = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      let s = 0; for (let c = 0; c < d; c++) { const t = M.A[i * d + c] - M.A[j * d + c]; s += t * t; }
      if (s <= e2) { const w = Math.sqrt(s); adjL[i].push(j); wL[i].push(w); adjL[j].push(i); wL[j].push(w); nEdges++; }
    }
    const adj = adjL.map((a) => Int32Array.from(a)), w = wL.map((a) => Float64Array.from(a));
    // each list is ascending in the other node: i < j pairs are pushed in order of j for i, and for j in order of i
    return { kind: 'eps', n, eps, adj, w, nEdges };
  };
  out.connectedComponents = function (g) {
    const n = g.n, label = new Int32Array(n).fill(-1), sizes = []; let count = 0; const stack = [];
    for (let s = 0; s < n; s++) {
      if (label[s] >= 0) continue; label[s] = count; stack.push(s); let sz = 0;
      while (stack.length) { const u = stack.pop(); sz++; const nb = g.adj[u]; for (let t = 0; t < nb.length; t++) { const v = nb[t]; if (label[v] < 0) { label[v] = count; stack.push(v); } } }
      sizes.push(sz); count++;
    }
    return { count, label, sizes };
  };
  /** Dijkstra with a binary heap. g = {n, adj, w}; source = a node or [{j, d}] start links (the multi-source form used for a point that is not in the graph). */
  out.dijkstra = function (g, source) {
    const n = g.n, dist = new Float64Array(n).fill(Infinity), prev = new Int32Array(n).fill(-1), done = new Uint8Array(n), hv = [], hn = [];
    const push = (v, u) => { let i = hv.length; hv.push(v); hn.push(u); while (i > 0) { const p = (i - 1) >> 1; if (hv[p] <= hv[i]) break; [hv[p], hv[i]] = [hv[i], hv[p]]; [hn[p], hn[i]] = [hn[i], hn[p]]; i = p; } };
    const pop = () => { const v = hv[0], u = hn[0], lv = hv.pop(), ln = hn.pop(); if (hv.length) { hv[0] = lv; hn[0] = ln; let i = 0; for (;;) { let l = 2 * i + 1, r = l + 1, m = i; if (l < hv.length && hv[l] < hv[m]) m = l; if (r < hv.length && hv[r] < hv[m]) m = r; if (m === i) break; [hv[m], hv[i]] = [hv[i], hv[m]]; [hn[m], hn[i]] = [hn[i], hn[m]]; i = m; } } return [v, u]; };
    if (typeof source === 'number') { dist[source] = 0; push(0, source); } else for (const s of source) if (s.d < dist[s.j]) { dist[s.j] = s.d; push(s.d, s.j); }
    while (hv.length) {
      const [dv, u] = pop(); if (done[u]) continue; done[u] = 1; const nb = g.adj[u], wt = g.w[u];
      for (let t = 0; t < nb.length; t++) { const v = nb[t], nd = dv + wt[t]; if (nd < dist[v]) { dist[v] = nd; prev[v] = u; push(nd, v); } }
    }
    return { dist, prev };
  };
  out.pathTo = function (prev, target) { const p = []; for (let u = target; u >= 0; u = prev[u]) { p.push(u); if (p.length > prev.length + 2) return []; } return p.reverse(); };
  out.alongData = function (X, eps, a, b, o) {
    const M = flat(X, 'alongData'), d = M.d, g = (o && o.graph) || out.epsGraph(M, eps), cc = out.connectedComponents(g);
    const pt = (v) => (typeof v === 'number' ? Array.from(M.A.subarray(v * d, v * d + d)) : Array.from(v));
    const pa = pt(a), pb = pt(b), euc = Math.sqrt(pa.reduce((s, v, i) => s + (v - pb[i]) * (v - pb[i]), 0));
    const links = (v, p) => { if (typeof v === 'number') return [{ j: v, d: 0 }]; const L = []; for (let j = 0; j < M.n; j++) { let s = 0; for (let c = 0; c < d; c++) { const t = p[c] - M.A[j * d + c]; s += t * t; } if (s <= eps * eps) L.push({ j, d: Math.sqrt(s) }); } return L; };
    const la = links(a, pa), lb = links(b, pb); let best = Infinity, bi = -1, bj = -1, prevA = null;
    if (la.length && lb.length) {
      const r = out.dijkstra(g, la); prevA = r.prev;
      for (const q of lb) { const dd = r.dist[q.j] + q.d; if (dd < best) { best = dd; bj = q.j; } }
    }
    let path = [];
    if (isFinite(best)) { path = out.pathTo(prevA, bj); if (typeof a !== 'number') path.unshift(-1); if (typeof b !== 'number') path.push(-2); }
    return { straight: euc, along: best, sameComponent: isFinite(best), path, components: cc.count, eps };
  };

  /* ================= label spreading and propagation ================= */
  function affinityCSR(g) {
    const n = g.n;
    if (g.kind === 'knn') { const k = g.k, indptr = new Int32Array(n + 1), val = new Float64Array(n * k).fill(1); for (let i = 0; i <= n; i++) indptr[i] = i * k; return { n, indptr, idx: g.nbr, val }; }
    if (g.kind === 'rbf' || g.kind === 'matrix') {
      const K = g.K; let nnz = 0; for (let t = 0; t < K.length; t++) if (K[t] !== 0) nnz++;
      const indptr = new Int32Array(n + 1), idx = new Int32Array(nnz), val = new Float64Array(nnz); let p = 0;
      for (let i = 0; i < n; i++) { indptr[i] = p; for (let j = 0; j < n; j++) { const v = K[i * n + j]; if (v !== 0) { idx[p] = j; val[p] = v; p++; } } } indptr[n] = p; return { n, indptr, idx, val };
    }
    throw new Error('label spreading needs a knn, rbf or matrix graph (got ' + g.kind + ')');
  }
  out.spreadingOperator = function (g, variant) {
    const A = affinityCSR(g), n = A.n, val = new Float64Array(A.val.length);
    if (variant === 'propagation') {
      for (let i = 0; i < n; i++) { let s = 0; for (let p = A.indptr[i]; p < A.indptr[i + 1]; p++) s += A.val[p]; for (let p = A.indptr[i]; p < A.indptr[i + 1]; p++) val[p] = s !== 0 ? A.val[p] / s : 0; }
      return { n, indptr: A.indptr, idx: A.idx, val };
    }
    const w = new Float64Array(n), diag = new Float64Array(n);                       // column sums without the diagonal (scipy: in-degree)
    for (let i = 0; i < n; i++) for (let p = A.indptr[i]; p < A.indptr[i + 1]; p++) { const j = A.idx[p]; if (j === i) diag[i] += A.val[p]; w[j] += A.val[p]; }
    const sq = new Float64Array(n); for (let j = 0; j < n; j++) { const s = w[j] - diag[j]; sq[j] = s === 0 ? 1 : Math.sqrt(s); }
    for (let i = 0; i < n; i++) for (let p = A.indptr[i]; p < A.indptr[i + 1]; p++) { const j = A.idx[p]; val[p] = j === i ? 0 : A.val[p] / (sq[i] * sq[j]); }
    return { n, indptr: A.indptr, idx: A.idx, val };
  };
  out.spreader = function (variant, X, y, o) {
    o = o || {}; const prop = variant === 'propagation'; if (!prop && variant !== 'spreading') throw new Error('spreader: variant must be "spreading" or "propagation"');
    const alpha = prop ? null : o.alpha == null ? 0.2 : o.alpha; if (!prop && !(alpha > 0 && alpha < 1)) throw new Error('alpha must be strictly between 0 and 1 (got ' + alpha + ')');
    const tol = o.tol == null ? 1e-3 : o.tol, maxIter = o.maxIter == null ? (prop ? 1000 : 30) : o.maxIter, kernel = o.kernel || (o.W ? 'matrix' : o.graph ? o.graph.kind : 'rbf');
    let g = o.graph, Xf = null;
    if (!g) {
      if (o.W) g = out.matrixGraph(o.W); else { Xf = flat(X, 'spreader'); g = kernel === 'knn' ? out.knnGraph(Xf, o.nNeighbors == null ? 7 : o.nNeighbors) : out.rbfGraph(Xf, o.gamma == null ? 20 : o.gamma); }
    } else if (X && (X.A || X.length)) Xf = flat(X, 'spreader');
    const n = g.n; if (y.length !== n) throw new Error('spreader: y has ' + y.length + ' entries, the graph has ' + n + ' nodes');
    const set = new Set(); for (let i = 0; i < n; i++) if (y[i] !== -1) set.add(y[i]); const classes = Array.from(set).sort((a, b) => a - b), K = classes.length;
    if (!K) throw new Error('no labelled point: label spreading needs at least one label (scikit-learn fails with "attempt to get argmax of an empty sequence")');
    const cidx = new Map(classes.map((c, i) => [c, i])), op = out.spreadingOperator(g, variant), Y = new Float64Array(n * K), lab = new Uint8Array(n);
    for (let i = 0; i < n; i++) if (y[i] !== -1) { Y[i * K + cidx.get(y[i])] = 1; lab[i] = 1; }
    let F = Float64Array.from(Y), Fprev = new Float64Array(n * K), Fnew = new Float64Array(n * K);
    const sp = { variant, n, K, classes, alpha, tol, maxIter, round: 0, change: Infinity, done: false, converged: false, F, Y, labelled: lab, graph: g, op, history: o.history ? [Float64Array.from(F)] : null };
    sp.change = 0; for (let t = 0; t < F.length; t++) sp.change += Math.abs(F[t]);       // |F - F_previous| with F_previous = 0, as scikit-learn's first check
    sp.step = function () {
      if (sp.done) return false;
      if (sp.round >= maxIter) { sp.done = true; return false; }                     // scikit-learn's loop ends after max_iter updates without a last check
      if (sp.change < tol) { sp.done = true; sp.converged = true; return false; }
      Fprev.set(F);
      for (let i = 0; i < n; i++) {
        const o0 = i * K, p1 = op.indptr[i + 1], idx = op.idx, val = op.val;
        if (K === 2) { let a0 = 0, a1 = 0; for (let p = op.indptr[i]; p < p1; p++) { const w = val[p], jo = idx[p] * 2; a0 += w * F[jo]; a1 += w * F[jo + 1]; } Fnew[o0] = a0; Fnew[o0 + 1] = a1; }   // the two-class case (moons, blobs): the same sums, no inner loop
        else { for (let c = 0; c < K; c++) Fnew[o0 + c] = 0; for (let p = op.indptr[i]; p < p1; p++) { const w = val[p], jo = idx[p] * K; for (let c = 0; c < K; c++) Fnew[o0 + c] += w * F[jo + c]; } }
        if (prop) {
          let s = 0; for (let c = 0; c < K; c++) s += Fnew[o0 + c]; if (s === 0) s = 1; for (let c = 0; c < K; c++) Fnew[o0 + c] = lab[i] ? Y[o0 + c] : Fnew[o0 + c] / s;
        } else for (let c = 0; c < K; c++) Fnew[o0 + c] = alpha * Fnew[o0 + c] + (1 - alpha) * Y[o0 + c];
      }
      let ch = 0; for (let t = 0; t < Fnew.length; t++) ch += Math.abs(Fnew[t] - Fprev[t]); sp.change = ch;
      const t = F; F = Fnew; Fnew = t; sp.F = F; sp.round++; if (sp.history) sp.history.push(Float64Array.from(F));
      return true;
    };
    sp.run = function (maxRounds) { let r = maxRounds == null ? Infinity : maxRounds; while (r-- > 0 && sp.step()); return sp; };
    sp.scores = function () { const S = Float64Array.from(sp.F); for (let i = 0; i < n; i++) { let s = 0; for (let c = 0; c < K; c++) s += S[i * K + c]; if (s === 0) s = 1; for (let c = 0; c < K; c++) S[i * K + c] /= s; } return S; };
    sp.reached = (i) => { for (let c = 0; c < K; c++) if (sp.F[i * K + c] !== 0) return true; return false; };
    sp.transduction = function () { const S = sp.scores(), t = new Array(n); for (let i = 0; i < n; i++) t[i] = classes[argmaxFirst(S, i * K, K)]; return t; };
    sp.result = function () {
      if (!sp.done) { // sklearn's loop would still run: finish it first
        sp.run();
      }
      const S = sp.scores(), reached = new Uint8Array(n); for (let i = 0; i < n; i++) reached[i] = sp.reached(i) ? 1 : 0;
      const res = { classes, K, n, variant, alpha, F: S, transduction: sp.transduction(), nIter: sp.round, converged: sp.converged, change: sp.change, reached };
      res.predictProba = function (Xnew) {
        if (!Xf) throw new Error('predictProba needs the training rows X'); if (g.kind !== 'knn' && g.kind !== 'rbf') throw new Error('predictProba works for the knn and rbf kernels only');
        const Q = flat(Xnew, 'predictProba'), P = new Float64Array(Q.n * K);
        if (g.kind === 'knn') { const r = nearest(Q, Xf, g.k, false); for (let i = 0; i < Q.n; i++) for (let t = 0; t < g.k; t++) { const jo = r.nbr[i * g.k + t] * K; for (let c = 0; c < K; c++) P[i * K + c] += S[jo + c]; } }
        else for (let i = 0; i < Q.n; i++) for (let j = 0; j < n; j++) { let s = 0; for (let c = 0; c < Xf.d; c++) { const t = Q.A[i * Xf.d + c] - Xf.A[j * Xf.d + c]; s += t * t; } const w = Math.exp(-g.gamma * s); for (let c = 0; c < K; c++) P[i * K + c] += w * S[j * K + c]; }
        for (let i = 0; i < Q.n; i++) { let s = 0; for (let c = 0; c < K; c++) s += P[i * K + c]; if (s === 0) s = 1; for (let c = 0; c < K; c++) P[i * K + c] /= s; }
        return P;
      };
      res.predict = function (Xnew) { const P = res.predictProba(Xnew), m = P.length / K, l = new Array(m); for (let i = 0; i < m; i++) l[i] = classes[argmaxFirst(P, i * K, K)]; return l; };
      return res;
    };
    return sp;
  };
  out.labelSpreading = (X, y, o) => out.spreader('spreading', X, y, o).run().result();
  out.labelPropagation = (X, y, o) => out.spreader('propagation', X, y, o).run().result();

  /* ----- the by-hand rule ----- */
  const wFlat = (W) => { if (W instanceof Float64Array) return { K: W, n: Math.round(Math.sqrt(W.length)) }; const g = out.matrixGraph(W); return { K: g.K, n: g.n }; };
  const isFixed = (v) => v != null && !Number.isNaN(v);
  out.avgPropagationStep = function (W, fixed, f) {
    const { K, n } = wFlat(W), g = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      if (isFixed(fixed[i])) { g[i] = fixed[i]; continue; }
      let sw = 0, s = 0; for (let j = 0; j < n; j++) { const w = K[i * n + j]; sw += w; s += w * f[j]; } g[i] = sw > 0 ? s / sw : f[i];
    }
    return g;
  };
  out.avgPropagation = function (W, fixed, o) {
    o = o || {}; const rounds = o.rounds == null ? 200 : o.rounds, tol = o.tol || 0, n = wFlat(W).n; let f = new Float64Array(n);
    for (let i = 0; i < n; i++) f[i] = isFixed(fixed[i]) ? fixed[i] : o.init || 0;
    const history = [Float64Array.from(f)]; let converged = false, change = Infinity, r = 0;
    for (; r < rounds; r++) {
      const g = out.avgPropagationStep(W, fixed, f); change = 0; for (let i = 0; i < n; i++) change = Math.max(change, Math.abs(g[i] - f[i])); f = g; history.push(Float64Array.from(f));
      if (tol > 0 && change < tol) { converged = true; r++; break; }
    }
    return { history, rounds: r, converged, final: Float64Array.from(f), change };
  };
  out.avgPropagationExplain = function (W, f, i) {
    const { K, n } = wFlat(W), terms = []; let sw = 0, sp = 0;
    for (let j = 0; j < n; j++) { const w = K[i * n + j]; if (w > 0) { terms.push({ j, w, score: f[j], product: w * f[j] }); sw += w; sp += w * f[j]; } }
    return { i, terms, sumW: sw, sumProduct: sp, value: sw > 0 ? sp / sw : f[i] };
  };
  out.signedSpreading = function (W, fixed, o) {
    o = o || {}; const alpha = o.alpha == null ? 0.2 : o.alpha, rounds = o.rounds == null ? 200 : o.rounds, tol = o.tol || 0, { K, n } = wFlat(W);
    const deg = new Float64Array(n); for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) if (j !== i) s += K[j * n + i]; deg[i] = s === 0 ? 1 : Math.sqrt(s); }
    const y0 = new Float64Array(n); for (let i = 0; i < n; i++) y0[i] = isFixed(fixed[i]) ? fixed[i] : 0;
    let f = Float64Array.from(y0); const history = [Float64Array.from(f)]; let converged = false, r = 0;
    for (; r < rounds; r++) {
      const g = new Float64Array(n); let ch = 0;
      for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) if (j !== i) s += K[i * n + j] / (deg[i] * deg[j]) * f[j]; g[i] = alpha * s + (1 - alpha) * y0[i]; ch = Math.max(ch, Math.abs(g[i] - f[i])); }
      f = g; history.push(Float64Array.from(f)); if (tol > 0 && ch < tol) { converged = true; r++; break; }
    }
    return { history, rounds: r, converged, final: Float64Array.from(f) };
  };
  out.graphToyW = function (bridge) {
    const b = bridge == null ? 0.2 : bridge, W = Array.from({ length: 6 }, () => new Array(6).fill(0)), e = (i, j, w) => { W[i][j] = w; W[j][i] = w; };
    e(0, 1, 1); e(0, 2, 1); e(1, 2, 1); e(3, 4, 1); e(3, 5, 1); e(4, 5, 1); e(2, 3, b); return W;
  };
  out.GRAPH_TOY_FIXED = [1, null, null, null, null, -1];

  /* ================= self-training ================= */
  out.selfTrainer = function (X, y, o) {
    o = o || {}; const M = flat(X, 'selfTrainer'), n = M.n; if (y.length !== n) throw new Error('selfTrainer: y has ' + y.length + ' entries, X has ' + n + ' rows');
    const threshold = o.threshold == null ? 0.75 : o.threshold, maxIter = o.maxIter == null ? 10 : o.maxIter, C = o.C == null ? 10 : o.C, truth = o.truth || null;
    const label = Int32Array.from(y), has = new Uint8Array(n), labeledIter = new Int32Array(n).fill(-1); for (let i = 0; i < n; i++) if (label[i] !== -1) { has[i] = 1; labeledIter[i] = 0; }
    let evalM = null, evalY = null; if (o.evalX) { evalM = flat(o.evalX, 'selfTrainer evalX'); evalY = o.evalY; } else if (truth) { evalM = M; evalY = truth; }
    const lrOpts = Object.assign({ C }, o.lr || {}, o.oneClass ? { oneClass: o.oneClass } : {});
    const tr = { n, threshold, maxIter, C, round: 0, done: false, reason: null, label, labeledIter, model: null, rounds: [], accuracy: [], truth };
    let fitted = false;        // is tr.model fitted on the CURRENT labelled set?
    const labelledRows = () => { const r = []; for (let i = 0; i < n; i++) if (has[i]) r.push(i); return r; };
    const fit = () => { const rows = labelledRows(); tr.model = out.lrFit(M, label, Object.assign({ rows, w0: tr.model }, lrOpts)); fitted = true; return tr.model; };
    const evalAcc = (mdl) => (evalM ? mdl.score(evalM, evalY) : NaN);
    tr.nLabelled = () => { let c = 0; for (let i = 0; i < n; i++) c += has[i]; return c; };
    tr.nPseudo = () => { let c = 0; for (let i = 0; i < n; i++) if (labeledIter[i] > 0) c++; return c; };
    tr.pseudoAccuracy = function () { let c = 0, ok = 0; for (let i = 0; i < n; i++) if (labeledIter[i] > 0) { c++; if (truth && label[i] === truth[i]) ok++; } return { n: c, correct: truth ? ok : NaN, accuracy: truth && c ? ok / c : NaN }; };
    tr.step = function () {
      if (tr.done) return null;
      let nl = tr.nLabelled(); if (nl === n) { tr.done = true; return null; }
      if (tr.round >= maxIter) { tr.done = true; return null; }
      tr.round++; const t0 = now(), nlBefore = nl, mdl = fit(), K = mdl.classes.length, accBefore = evalAcc(mdl); tr.accuracy.push(accBefore);
      const un = []; for (let i = 0; i < n; i++) if (!has[i]) un.push(i);
      const P = mdl.predictProba(M, un), sel = [], maxp = [], perClass = new Array(K).fill(0); let correct = truth ? 0 : NaN;
      for (let r = 0; r < un.length; r++) {
        const c = argmaxFirst(P, r * K, K), p = P[r * K + c];
        if (p > threshold) { const i = un[r]; sel.push(i); maxp.push(p); label[i] = mdl.classes[c]; has[i] = 1; labeledIter[i] = tr.round; perClass[c]++; if (truth && label[i] === truth[i]) correct++; }
      }
      fitted = sel.length === 0;                                              // nothing changed: the model of this round is already the final one
      let cum = 0, cumOk = truth ? 0 : NaN; for (let i = 0; i < n; i++) if (labeledIter[i] > 0) { cum++; if (truth && label[i] === truth[i]) cumOk++; }
      const rec = { round: tr.round, nLabelledBefore: nlBefore, nUnlabelledBefore: un.length, modelAccuracy: accBefore, selected: Int32Array.from(sel), nSelected: sel.length, maxProba: Float64Array.from(maxp), perClass, correct,
        pseudoAccuracy: truth && sel.length ? correct / sel.length : NaN, cumPseudo: cum, cumCorrect: cumOk, cumAccuracy: truth && cum ? cumOk / cum : NaN, nLabelledAfter: nlBefore + sel.length, lrIter: mdl.nIter, ms: now() - t0 };
      tr.rounds.push(rec); if (!sel.length || nlBefore + sel.length === n || tr.round >= maxIter) tr.done = true;
      return rec;
    };
    tr.finish = function () {
      if (!tr.model || !fitted) { const mdl = fit(); tr.accuracy.push(evalAcc(mdl)); }
      else if (tr.accuracy.length === tr.round) tr.accuracy.push(tr.accuracy[tr.accuracy.length - 1]);        // an empty last round: the model of that round is the final one
      let reason = null; if (tr.round === maxIter) reason = 'max_iter'; if (tr.nLabelled() === n) reason = 'all_labeled'; if (reason == null) reason = 'no_change';
      tr.reason = reason; tr.done = true; return tr;
    };
    tr.run = function () { while (tr.step()); return tr.finish(); };
    return tr;
  };
  out.selfTraining = (X, y, o) => out.selfTrainer(X, y, o).run();
  out.selfTrainingGen = function* (X, y, o) { const tr = out.selfTrainer(X, y, o); let rec; while ((rec = tr.step())) yield rec; return tr.finish(); };

  /* ================= uncertainty and active learning ================= */
  out.leastConfidence = (p) => { let m = -Infinity; for (let i = 0; i < p.length; i++) if (p[i] > m) m = p[i]; return 1 - m; };
  out.top2Margin = (p) => { let a = -Infinity, b = -Infinity; for (let i = 0; i < p.length; i++) { const v = p[i]; if (v > a) { b = a; a = v; } else if (v > b) b = v; } return b === -Infinity ? a : a - b; };
  out.entropy = (p) => { let s = 0; for (let i = 0; i < p.length; i++) if (p[i] > 0) s -= p[i] * Math.log(p[i]); return s; };
  out.STRATEGIES = ['random', 'least confidence', 'margin', 'entropy'];
  const STRAT_KEYS = { leastconfidence: 'least confidence', lc: 'least confidence', least: 'least confidence', margin: 'margin', entropy: 'entropy', random: 'random' };
  const stratName = (s) => { const m = STRAT_KEYS[String(s == null ? 'margin' : s).toLowerCase().replace(/[\s_-]/g, '')]; if (!m) throw new Error('unknown strategy "' + s + '" (use ' + out.STRATEGIES.join(', ') + ')'); return m; };
  out.uncertaintyScore = function (p, strategy) { const s = stratName(strategy); return s === 'least confidence' ? out.leastConfidence(p) : s === 'margin' ? -out.top2Margin(p) : s === 'entropy' ? out.entropy(p) : 0; };
  out.queryOrder = function (P, K, strategy, o) {
    const m = P.length / K, s = stratName(strategy), sc = new Float64Array(m), p = new Array(K);
    for (let i = 0; i < m; i++) { for (let c = 0; c < K; c++) p[c] = P[i * K + c]; sc[i] = out.uncertaintyScore(p, s); }
    const idx = Array.from({ length: m }, (_, i) => i); idx.sort((a, b) => (sc[b] - sc[a]) || (a - b)); return idx;
  };
  out.activeLearner = function (X, y, o) {
    o = o || {}; const M = flat(X, 'activeLearner'), n = M.n; let strategy = stratName(o.strategy); const batch = o.batch == null ? 10 : o.batch, C = o.C == null ? 10 : o.C, rng = rngOf(o, 2);
    let evalM = null, evalY = null; if (o.evalX) { evalM = flat(o.evalX, 'activeLearner evalX'); evalY = o.evalY; }
    const lrOpts = Object.assign({ C }, o.lr || {}), isLab = new Uint8Array(n); let labelled = [];
    if (o.start) labelled = Array.from(o.start); else {
      const cls = Array.from(new Set(Array.from(y))).sort((a, b) => a - b), per = o.startPerClass == null ? 1 : o.startPerClass;
      for (const c of cls) { const rows = []; for (let i = 0; i < n; i++) if (y[i] === c) rows.push(i); for (let t = 0; t < per && rows.length; t++) { const j = Math.floor(rng() * rows.length); labelled.push(rows[j]); rows.splice(j, 1); } }
    }
    for (const i of labelled) isLab[i] = 1;
    const al = { n, labelled, strategy, batch, round: 0, model: null, history: [], randomOrder: o.randomOrder || null };
    const pool = () => { const p = []; for (let i = 0; i < n; i++) if (!isLab[i]) p.push(i); return p; };
    const fit = () => { al.model = out.lrFit(M, y, Object.assign({ rows: al.labelled }, lrOpts)); return al.model; };
    const acc = () => (evalM ? al.model.score(evalM, evalY) : NaN);
    al.pool = pool; al.setStrategy = (s) => { strategy = stratName(s); al.strategy = strategy; };
    fit(); al.history.push({ labels: labelled.length, accuracy: acc(), picked: [] });
    al.queryScores = function () {
      const pl = pool(), P = al.model.predictProba(M, pl), K = al.model.classes.length, sc = new Float64Array(pl.length), p = new Array(K);
      for (let i = 0; i < pl.length; i++) { for (let c = 0; c < K; c++) p[c] = P[i * K + c]; sc[i] = out.uncertaintyScore(p, strategy); } return sc;
    };
    al.step = function (nAsk) {
      const k = nAsk == null ? batch : nAsk, pl = pool(); if (!pl.length) return { picked: [], scores: [], labels: al.labelled.length, accuracy: acc() };
      let picked = [], scores = [];
      if (strategy === 'random') {
        if (al.randomOrder) { for (const i of al.randomOrder) { if (picked.length >= k) break; if (!isLab[i]) picked.push(i); } }
        else { const a = pl.slice(); for (let i = 0; i < Math.min(k, a.length); i++) { const j = i + Math.floor(rng() * (a.length - i)); const t = a[i]; a[i] = a[j]; a[j] = t; picked.push(a[i]); } }
        scores = picked.map(() => 0);
      } else {
        const P = al.model.predictProba(M, pl), K = al.model.classes.length, ord = out.queryOrder(P, K, strategy), p = new Array(K);
        for (let t = 0; t < Math.min(k, ord.length); t++) { const pos = ord[t]; picked.push(pl[pos]); for (let c = 0; c < K; c++) p[c] = P[pos * K + c]; scores.push(out.uncertaintyScore(p, strategy)); }
      }
      for (const i of picked) { isLab[i] = 1; al.labelled.push(i); }
      al.round++; fit(); const rec = { labels: al.labelled.length, accuracy: acc(), picked: picked.slice() }; al.history.push(rec);
      return { picked, scores, labels: rec.labels, accuracy: rec.accuracy };
    };
    al.run = function (rounds) { for (let r = 0; r < rounds; r++) { if (!pool().length) break; al.step(); } return al; };
    return al;
  };

  /* ================= noise and toys ================= */
  out.flipLabels = function (y, share, o) {
    o = o || {}; const rng = rngOf(o, 2), n = y.length, res = Array.from(y), flipped = [];
    let K = o.nClasses; if (K == null) { let mx = 0; for (const v of y) if (v > mx) mx = v; K = mx + 1; } if (K < 2) throw new Error('flipLabels needs at least 2 classes');
    const flipOne = (i) => { res[i] = (res[i] + 1 + Math.floor(rng() * (K - 1))) % K; flipped.push(i); };
    if (o.exact) { const k = Math.round(share * n), idx = Array.from({ length: n }, (_, i) => i); for (let i = 0; i < k; i++) { const j = i + Math.floor(rng() * (n - i)); const t = idx[i]; idx[i] = idx[j]; idx[j] = t; flipOne(idx[i]); } flipped.sort((a, b) => a - b); }
    else for (let i = 0; i < n; i++) if (rng() < share) flipOne(i);
    return { y: res, flipped, share: n ? flipped.length / n : 0 };
  };
  out.labelledDraw = function (y, perClass, o) {
    const rng = rngOf(o, 2), classes = (o && o.classes) || Array.from(new Set(Array.from(y))).sort((a, b) => a - b), rows = [];
    for (const c of classes) { const pool = []; for (let i = 0; i < y.length; i++) if (y[i] === c) pool.push(i); const m = Math.min(perClass, pool.length); for (let t = 0; t < m; t++) { const j = t + Math.floor(rng() * (pool.length - t)); const tmp = pool[t]; pool[t] = pool[j]; pool[j] = tmp; rows.push(pool[t]); } }
    return rows;
  };
  out.partialLabels = function (y, rows) { const r = new Array(y.length).fill(-1); for (const i of rows) r[i] = y[i]; return r; };
  out.makeBlobs = function (o) {
    const rng = rngOf(o, 2), counts = o.n, centres = o.centres, sd = o.sd == null ? 1 : o.sd, X = [], y = [];
    centres.forEach((c, k) => { for (let i = 0; i < counts[k]; i++) { X.push(c.map((v) => v + sd * rng.normal())); y.push(k); } }); return { X, y };
  };
  out.overlapBlobs = function (n, o) {
    o = o || {}; const sd = o.sd == null ? 1.5 : o.sd, cs = o.centres || [-1, 1], m = n == null ? 600 : n;
    return out.makeBlobs({ n: [m >> 1, m - (m >> 1)], centres: [[cs[0], 0], [cs[1], 0]], sd, seed: o.seed, rng: o.rng });
  };
  out.makeMoons = function (n, noise, o) {
    o = o || {}; const rng = rngOf(o, 2), nn = n == null ? 300 : n, sd = noise == null ? 0.07 : noise, nOut = nn >> 1, nIn = nn - nOut, X = [], y = [];
    for (let i = 0; i < nOut; i++) { const t = Math.PI * (nOut > 1 ? i / (nOut - 1) : 0); X.push([Math.cos(t) + sd * rng.normal(), Math.sin(t) + sd * rng.normal()]); y.push(0); }
    for (let i = 0; i < nIn; i++) { const t = Math.PI * (nIn > 1 ? i / (nIn - 1) : 0); X.push([1 - Math.cos(t) + sd * rng.normal(), 1 - Math.sin(t) - 0.5 + sd * rng.normal()]); y.push(1); }
    if (o.shuffle !== false) { const idx = rng.shuffle(Array.from({ length: nn }, (_, i) => i)); return { X: idx.map((i) => X[i]), y: idx.map((i) => y[i]) }; }
    return { X, y };
  };

  /* ================= data ================= */
  let digCache = null, splitCache = null, toyCache = null, pinCache = null;
  function dataGlobal(name, file) {
    const g = globalObj(); let v = g[name]; if (!v && typeof module === 'object' && typeof require === 'function') v = require('./data/' + file);
    if (!v) throw new Error('ML: assets/data/' + file + ' is not loaded (add the "' + file.replace(/\.js$/, '') + '" lib to the page)'); return v;
  }
  out.digits12 = function () {
    if (digCache) return digCache; const g = globalObj(); let D = g.MLDATA && g.MLDATA.digits; if (!D && typeof module === 'object' && typeof require === 'function') { require('./data/digits.js'); D = globalObj().MLDATA.digits; }
    if (!D) throw new Error('ML.digits12(): assets/data/digits.js is not loaded (add "digits" to the page libs)');
    const n = D.n, d = D.d, raw = new Uint8Array(n * d), A = new Float64Array(n * d), y = new Int8Array(n);
    for (let i = 0; i < n * d; i++) { const v = parseInt(D.pixels[i], 17); raw[i] = v; A[i] = v / 16; } for (let i = 0; i < n; i++) y[i] = +D.target[i];
    return (digCache = { n, d, A, raw, y });
  };
  out.pinned12 = () => pinCache || (pinCache = dataGlobal('PINNED12', 'pinned12.js'));
  out.toys12 = () => toyCache || (toyCache = dataGlobal('TOYS12', 'toys12.js'));
  out.digitsSplit = function () {
    if (splitCache) return splitCache; const D = out.digits12(), S = out.pinned12().split, d = D.d;
    const sub = (rows) => { const n = rows.length, A = new Float64Array(n * d), raw = new Uint8Array(n * d), y = new Int8Array(n); for (let r = 0; r < n; r++) { const i = rows[r]; A.set(D.A.subarray(i * d, i * d + d), r * d); raw.set(D.raw.subarray(i * d, i * d + d), r * d); y[r] = D.y[i]; } return { n, d, A, raw, y, rows: Int32Array.from(rows) }; };
    return (splitCache = { pool: sub(S.pool_idx), test: sub(S.test_idx) });
  };
  out.digitPixels = function (poolRow) { const P = out.digitsSplit().pool; return Array.from(P.raw.subarray(poolRow * P.d, (poolRow + 1) * P.d)); };
  out.moons12 = function () {
    const T = out.toys12().moons, mf = T.manifold; return { X: T.X, y: T.y, tip0: T.tip0, tip1: T.tip1, wrongPoint: T.wrong_label_point, A: mf.A, B: mf.B, C: mf.C, eps: mf.eps, noise: T.noise };
  };
  out.classDraw = () => out.pinned12().class_draw;
  const clone = (v) => JSON.parse(JSON.stringify(v));
  out.tickets12 = () => clone(out.toys12().weak.tickets); out.defaultRules = () => clone(out.toys12().weak.rules);
  out.weakSupervision = function (tickets, rules) {
    const totals = { n: tickets.length, labelled: 0, right: 0, wrong: 0, tie: 0, none: 0 }, rows = [];
    for (const t of tickets) {
      const text = String(t.text).toLowerCase(), votes = [], counts = {};
      for (const r of rules) {
        const kw = (r.keywords || []).map((k) => String(k).trim().toLowerCase()).filter((k) => k.length), hit = kw.find((k) => text.indexOf(k) >= 0);
        if (hit !== undefined) { votes.push({ rule: r.name, label: r.label, keyword: hit }); counts[r.label] = (counts[r.label] || 0) + 1; }
      }
      const top = Object.keys(counts).map((l) => [l, counts[l]]).sort((a, b) => b[1] - a[1]);
      let status = 'label', majority = null;
      if (!top.length) status = 'none'; else if (top.length > 1 && top[0][1] === top[1][1]) status = 'tie'; else majority = top[0][0];
      const correct = majority == null ? null : majority === t.truth;
      totals[status === 'label' ? 'labelled' : status]++; if (correct === true) totals.right++; if (correct === false) totals.wrong++;
      rows.push({ text: t.text, truth: t.truth, votes, counts, majority, status, correct });
    }
    return { rows, totals };
  };
  return out;
});
