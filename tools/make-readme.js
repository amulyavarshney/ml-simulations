// node tools/make-readme.js : regenerates README.md (the catalogue table comes from assets/sims.js)
const fs = require('fs'), path = require('path');
global.window = {}; require('../assets/sims.js'); const S = window.SIMS;
const strip = (h) => h.replace(/<[^>]+>/g, '');
let table = '';
for (const cat of S.categories) {
  table += `\n### ${cat.name}\n\n${cat.blurb}\n\n| Simulation | What it shows |\n|---|---|\n`;
  for (const it of S.items.filter((x) => x.cat === cat.id)) table += `| [${it.title}](${it.cat}/${it.slug}/) | ${strip(it.blurb)} |\n`;
}
const md = `# Interactive machine learning simulations

${S.items.length} interactive, in-browser simulations covering PCA, t-SNE and UMAP, support vector machines, kernels, support vector regression, the one-class SVM, model evaluation (validation, leakage and tuning, calibration, decisions from costs and comparing models), clustering in practice (K-means, hierarchical clustering, Gaussian mixture models, EM and BIC), density-based clustering with cluster evaluation (DBSCAN, HDBSCAN, silhouette, Davies-Bouldin, stability), anomaly detection (z-scores and masking, Local Outlier Factor, Isolation Forest, the one-class SVM and precision at k under an alert budget), and semi-supervised learning with few labels (self-training, label spreading and propagation, uncertainty sampling, weak labels and noisy labels).

**Live site:** https://amulyavarshney.github.io/ml-simulations/

Each page is one idea, taught end to end: drag points, move sliders and read the numbers, then work through the lesson around the widget. Every page has the idea in plain words, an everyday picture, a step-by-step build-up, a worked example with real numbers, a guide to reading the picture, guided experiments (do, see, why), tips and tricks to remember it, common mistakes, tiny annotated Python snippets (each one is executed and its output checked), a three-question self-check, a "teach it back" prompt and a revision card. The [revision sheet](revision/) collects every revision card, memory tip and key snippet on one printable page. Some simulations also start with a "predict first" question.

## Catalogue
${table}
## How it is built

- **Plain static files.** HTML, CSS and vanilla JavaScript with canvas. No framework, no build step, no dependencies, and no network requests, so it also works offline: open \`index.html\` in a browser or serve the folder.
- **The algorithms are real.** \`assets/ml-core.js\` (PCA, SVD, trustworthiness, cross-validation folds), \`assets/ml-svm.js\` (a libsvm-style SMO solver behind SVC, epsilon-SVR and one-class SVM, plus logistic regression and TF-IDF) \`assets/ml-embed.js\` (t-SNE and UMAP) \`assets/ml-eval.js\` (fold schemes, AUC, feature selection, nested cross-validation, a compact TPE sampler and the data generators for the evaluation pages) and \`assets/ml-decide.js\` (reliability bins, Platt scaling, isotonic regression, Gaussian naive Bayes, profit against a threshold, McNemar and bootstrap tests, Student-t and chi-square distributions, the corrected resampled t-test and the made-up loan tables) are small and readable.
- **Colour and accessibility.** Series colours come from a palette checked for colour-blind separation in light and dark mode; classes also differ by marker shape. Every page works on a phone, respects the system dark-mode and reduced-motion settings, and has keyboard-operable controls.

## How the numbers are checked

\`tests/\` compares the JavaScript against scikit-learn on stored reference values:

\`\`\`sh
./tests/run-all.sh        # needs only Node.js
\`\`\`

- **PCA, SVD, trustworthiness, stratified folds:** agree with scikit-learn to rounding error (wine: 99.81% of variance on PC1 unscaled and 36.20% standardised; digits: 29 components for 95%).
- **SVC, SVR, one-class SVM:** same number of support vectors and decision values within about 4e-4 of scikit-learn at the same tolerance.
- **Logistic regression:** coefficients agree to 1e-8; the wine cross-validation curve agrees to within one validation sample.
- **Model evaluation:** the fold assignments of K-fold, stratified K-fold, group K-fold and the time-series split are identical to scikit-learn on stored inputs; the rank-based AUC and the ROC curve equal \`roc_auc_score\` and \`roc_curve\`; the F statistics and selected columns equal \`f_classif\` and \`SelectKBest\`; nearest centroid and k-nearest neighbours give the same predictions as scikit-learn. Property tests check that selection inside the folds stays near 50% on noise, that nested CV is below the best CV score on noise, and that the compact TPE beats random search on a smooth test function.
- **Model evaluation II:** the Brier score, log-loss and the reliability bins (with their counts) equal \`brier_score_loss\`, \`log_loss\` and \`calibration_curve\`; the isotonic regression thresholds and predictions equal \`IsotonicRegression\`; Platt scaling equals an unregularised \`LogisticRegression\` of the label on the score; Gaussian naive Bayes and the k-nearest-neighbour vote profile equal \`GaussianNB\` and \`KNeighborsClassifier\`; the exact McNemar p-value equals \`scipy.stats.binomtest\`, and the chi-square, Student-t and incomplete-beta functions, the paired t-test and the confusion counts by group equal SciPy and scikit-learn. Property tests check that calibration maps never decrease, that Platt scaling and isotonic regression lower the Brier score of an over-confident model, that the best threshold sits near loss / (gain + loss) for calibrated probabilities, that the naive paired t-test over cross-validation folds raises more false alarms than the corrected one, and that the bootstrap interval covers the true difference about 95% of the time.
- **Clustering:** K-means (from fixed starting centres), hierarchical merge heights and cuts for all four linkages (SciPy), Gaussian mixtures fitted by EM for all four covariance types (means, covariances, weights, log-likelihood, BIC and AIC against scikit-learn from the same start), silhouette, adjusted Rand index and PCA agree with scikit-learn to rounding error; the six-customer EM example and the real-customer BIC of the class model are checked as well.
- **Density clustering:** DBSCAN labels, core flags and neighbour counts (euclidean and exact haversine, on all 20,640 California block groups at four radii), HDBSCAN labels, probabilities, trees and stabilities against scikit-learn run with a stable sort, k-distance and Kneedle, Davies-Bouldin and Calinski-Harabasz, and the customer scorecard from the pinned class labels.
- **Anomaly detection:** the z-score, robust z and IQR baselines and the masking toy by hand, Local Outlier Factor (the textbook definition with ties; equal to scikit-learn on the eight-point toy, on 300 listings and for new points, and on all 10,000 listings with scikit-learn's tie rule), c(n) of the Isolation Forest, the one-class SVM (decision values within 1e-3 of scikit-learn, the support-vector count within 2, and the nu property outlier share <= nu <= support-vector share), average precision, ROC AUC and precision and recall at k, and every number of the class run reproduced from the stored per-listing scores. The Isolation Forest cannot reproduce scikit-learn's random numbers, so a fresh forest is compared with scikit-learn's expectation over 20 seeds and with the exact expected path length of a 1-D toy.
- **Semi-supervised learning:** the multinomial logistic regression (L-BFGS, scikit-learn's objective) against scikit-learn at tol 1e-12 (the library converges tightly; scikit-learn's default tol 1e-4 stops early, and the difference is measured and written in the file), the kNN and rbf similarity graphs and the matrices S and P of label spreading and label propagation, label spreading and propagation round by round on the six-node graph and to convergence, on 300 moons and on the 1,257 digits (the same scores, rounds and labels as scikit-learn on the same graph; scikit-learn breaks exact distance ties between digits differently from the lower row number, so a table of its own neighbour lists is shipped), the plain average-of-neighbours rule of the by-hand page against the deck, self-training (threshold) round by round, the three uncertainty measures and the active-learning loop (every pick equal to a scikit-learn loop with the same tie rule), Dijkstra and connected components on an epsilon graph against SciPy, per-class accuracy, label-noise injection and the keyword weak-supervision engine.
- **t-SNE:** the affinity matrix matches scikit-learn to 1e-10 and the first iterations follow its update rule. t-SNE is chaotic, so beyond a few iterations only quality (final KL divergence, trustworthiness) can be compared, not exact positions.
- **UMAP** is a compact re-implementation of the published recipe (smooth-kNN graph, fuzzy union, spectral start, edge-sampled SGD, transform of new points), **not** the \`umap-learn\` package, and is not bit-identical to it. Its curve parameters match SciPy's curve fit, and its graph and layout are checked by property tests.

To regenerate the reference values (needs Python with numpy, scipy, scikit-learn): \`python3 tests/make_reference_core.py\`, \`make_reference_svm.py\`, \`make_reference_embed.py\`, \`make_reference_eval.py\`, \`make_reference_decide.py\`, \`make_reference_cluster.py\` \`make-anomaly-reference.py\` and \`make-semisup-reference.py\`. The customer table of the clustering pages is rebuilt from the UCI download by \`tests/build_retail_customers.py\` and \`tests/make_retail_data.py\`.

## Run it locally

\`\`\`sh
python3 -m http.server 8000      # then open http://localhost:8000/
\`\`\`

## Deploy to GitHub Pages

The site is deployed by GitHub Actions (\`.github/workflows/pages.yml\`). On every push to \`main\` it runs the numerical checks in \`tests/\` and, if they pass, publishes the site. The tests and tooling are left out of the published files. You can also start it by hand from the **Actions** tab (**Run workflow**).

One-time setup in the repository on GitHub: **Settings → Pages → Build and deployment → Source: GitHub Actions**. The site is then served at \`https://<user>.github.io/<repository>/\`. All links are relative, so it works from any path, including after a rename.

## Adding a simulation

1. Add an entry to \`assets/sims.js\` (category, slug, title, text, the extra libraries it needs).
2. Create \`<category>/<slug>/sim.js\`; copy a similar page for the pattern (\`UI.shell(id)\` builds the page, \`UI.Plot\` draws).
3. Write its lesson in \`tools/lessons/<category>/<slug>.js\` (the field list and the style rules are in \`tools/LESSONS.md\`; copy \`tools/lessons/svm-margin/max-margin.js\`).
4. Run \`node tools/make-lessons.js\` (validates and builds the lesson), \`PY=python3 node tools/check-lesson-code.js\` (runs every snippet and compares its output with what the page shows; needs numpy, scipy and scikit-learn), \`node tools/make-pages.js\` (writes the page's \`index.html\`), \`node tools/make-revision.js\` and \`node tools/make-readme.js\`.

## Data and credits

- UCI **Online Retail II** (Chen, 2019, https://doi.org/10.24432/C5CG6D, CC BY 4.0): the clustering pages use a table of 5,852 customers (recency, orders, spend, distinct products, average order value, tenure) built from its invoices (cleaning rules in \`tests/build_retail_customers.py\`).
- **California block groups** (Pace and Barry, 1997; 1990 US census, as distributed with scikit-learn from StatLib): 20,640 locations with households and population, used by the density-clustering pages (rebuilt by \`tests/make_density_data.py\`).
- **Used-car listings** of the anomaly pages: 10,000 **synthetic** listings (Indian market, prices in rupees lakh) made up by us from a documented recipe, with 150 suspicious listings (1.5%) planted in four kinds so that the truth is known. They are not real data; the detector rankings hold for this table only (rebuilt by \`tests/make_anomaly_data.py\`).
- **Toys of the semi-supervised pages** (two moons, overlapping blobs, a 150-point self-training blob, a six-node graph and ten support tickets) are made by us and said so on every page; the class numbers are pinned from scikit-learn runs (\`assets/data/toys12.js\` and \`pinned12.js\`, rebuilt by \`tests/make_semisup_data.py\`).
- UCI **Wine** recognition data (Forina et al., 1991) and UCI **Optical Recognition of Handwritten Digits** (Alpaydin & Kaynak), both CC BY 4.0, loaded through scikit-learn and embedded in \`assets/data/\`.
- The customer-message corpus in the text simulation, the churn table and customer data in the evaluation pages, and the loan tables in the calibration, decision and model-comparison pages, are made up (generated in your browser).
- Some of the SVM pages point to StatQuest (Josh Starmer) videos on support vector machines as background viewing. The videos are cited, not reproduced; the examples and code here are original.

## Licence

The code, the page text and the made-up message corpus are released under the [MIT licence](LICENSE). The embedded datasets keep their own licences (CC BY 4.0, see above).
`;
fs.writeFileSync(path.join(__dirname, '..', 'README.md'), md); console.log('README.md written,', md.length, 'chars');
