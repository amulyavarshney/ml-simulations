# Interactive machine learning simulations

79 interactive, in-browser simulations covering PCA, t-SNE and UMAP, support vector machines, kernels, support vector regression, the one-class SVM, model evaluation (validation, leakage and tuning, calibration, decisions from costs and comparing models), clustering in practice (K-means, hierarchical clustering, Gaussian mixture models, EM and BIC), density-based clustering with cluster evaluation (DBSCAN, HDBSCAN, silhouette, Davies-Bouldin, stability), anomaly detection (z-scores and masking, Local Outlier Factor, Isolation Forest, the one-class SVM and precision at k under an alert budget), and semi-supervised learning with few labels (self-training, label spreading and propagation, uncertainty sampling, weak labels and noisy labels).

**Live site:** https://amulyavarshney.github.io/ml-simulations/

Each page is one idea, taught end to end: drag points, move sliders and read the numbers, then work through the lesson around the widget. Every page has the idea in plain words, an everyday picture, a step-by-step build-up, a worked example with real numbers, a guide to reading the picture, guided experiments (do, see, why), tips and tricks to remember it, common mistakes, tiny annotated Python snippets (each one is executed and its output checked), a three-question self-check, a "teach it back" prompt and a revision card. The [revision sheet](revision/) collects every revision card, memory tip and key snippet on one printable page. Some simulations also start with a "predict first" question.

## Catalogue

### PCA in practice

Variance, scaling, choosing the number of components, reconstruction, denoising and PCA inside a cross-validated pipeline.

| Simulation | What it shows |
|---|---|
| [Find the direction of maximum variance](pca/directions/) | Spin a line through a cloud of points. The direction that keeps the most variance is also the one that loses the least when you project, and it is exactly the first principal component. |
| [Scaling decides what PCA sees (wine)](pca/scaling/) | PCA maximises variance, and variance depends on units. On the raw wine data one feature measured in the hundreds takes over PC1. Standardise, or change a unit, and the picture changes. |
| [Scree plot, cumulative variance and choosing k (digits)](pca/choosing-k/) | Sixty-four pixel features, but digits live near a much smaller space. Slide k and watch reconstructions sharpen, then set a variance target and see how many components it asks for. |
| [Reconstruct and denoise digits](pca/denoising/) | Noise spreads over all 64 directions while a digit's shape lives in the top few. Keep only the leading components and much of the noise drops out. |
| [Tune k by cross-validation, inside the pipeline (wine)](pca/pipeline-cv/) | Scale, then PCA, then logistic regression, each step fitted on the training folds only. Sweep k, read the accuracy curve with its spread, and compare with the leaky shortcut. |

### Nonlinear embeddings: t-SNE and UMAP

Why linear maps miss curved structure, what perplexity and n_neighbors do, and how to read these plots without fooling yourself.

| Simulation | What it shows |
|---|---|
| [A linear map cannot unroll a curved sheet](embeddings/swiss-roll/) | A Swiss roll is a flat sheet rolled up in 3-D. PCA can only take a straight-line shadow of it, so parts that are far apart on the sheet land on top of each other. t-SNE and UMAP keep neighbours together and unroll it. Drag the roll to view it from any side. |
| [t-SNE: perplexity sets each point's neighbourhood](embeddings/tsne-perplexity/) | Every point gets its own Gaussian, widened until about “perplexity” neighbours carry real weight. Click a point to see its neighbourhood, then watch how perplexity reshapes a t-SNE map of the digits. |
| [t-SNE: same data, different seeds](embeddings/tsne-seeds/) | Run t-SNE three times on the same digits with the same settings. Neighbourhoods come out the same; where the clusters sit relative to each other does not. |
| [Reading plots honestly: sizes, gaps and structure from nothing](embeddings/misreading/) | Two experiments on what a 2-D map does and does not tell you: one dataset with a loose and a tight cluster, and pure noise that is made to look like clusters. |
| [UMAP: n_neighbors and min_dist](embeddings/umap-settings/) | n_neighbors sets how large a neighbourhood UMAP looks at; min_dist sets how tightly points may pack in the map. Change them, switch on the neighbour graph, and see what each one controls. |
| [UMAP places new points; t-SNE cannot](embeddings/new-points/) | UMAP learns a mapping, so unseen digits can be placed on an existing map. t-SNE has no such step: to add points you refit, and the old points move. |

### SVM I: maximum margin

The widest street, support vectors, the soft margin and C, hinge loss against log-loss, scaling, and a linear SVM on text.

| Simulation | What it shows |
|---|---|
| [The widest street on a number line](svm-margin/number-line/) | Twelve sensor readings, healthy on the left and failing on the right. Many thresholds separate them, but one leaves the widest street. Drag the readings and the threshold to find it. |
| [Hard-margin SVM in two features](svm-margin/max-margin/) | Many lines separate two groups of points. The maximum-margin line is the one with the widest empty street, and only the points touching the street matter. |
| [Soft margin: what C does](svm-margin/soft-margin/) | C sets the price of a point inside the street or on the wrong side. Small C buys a wide street and tolerates mistakes; large C buys few mistakes and a narrow street. Sweep it and watch cross-validated accuracy. |
| [Hinge loss against log-loss](svm-margin/hinge-vs-log/) | Both losses punish points on the wrong side. The hinge loss is exactly zero once a point is safely outside the street; the log-loss never quite reaches zero. Fit both to the same points and compare. |
| [Why SVMs need scaled features](svm-margin/scaling/) | The margin is measured in raw feature units, so the units you pick change the answer. Put the informative feature in tiny units and an unscaled SVM stops using it; standardise first and the answer no longer depends on units. |
| [A linear SVM on text (TF-IDF)](svm-margin/text/) | Turn sentences into TF-IDF vectors, fit a linear SVM, and see which words push a message towards billing or technical support. Type your own sentence to see the score broken down word by word. |

### SVM II: kernels

Lifting to higher dimensions, the kernel trick, polynomial and RBF kernels, the weighted-vote view, and tuning C with gamma.

| Simulation | What it shows |
|---|---|
| [Lift the number line into a plane](svm-kernels/lift/) | No single threshold separates these readings: the failing ones sit on both sides of the healthy ones. Lift each reading z to the point (z, z²) and a straight line in the plane does the job. |
| [Kernels are dot products in a lifted space](svm-kernels/kernel-identities/) | Three checks you can run yourself: the polynomial kernel equals a dot product of lifted points, an SVM solves XOR with exact weights of 1/8, and the RBF kernel is an infinite stack of polynomial kernels. |
| [Kernel playground: C, γ and who gets a vote](svm-kernels/playground/) | Draw your own data, pick a kernel, and tune C and γ. Switch on the probe to see how the RBF score is a weighted vote of support vectors. |
| [The RBF score as a weighted vote](svm-kernels/rbf-vote/) | On a number line the RBF score is easy to see: each support vector adds a bump of height α·y, the bumps add up, and the offset b shifts the total. Drag the probe and read every vote. |
| [Tune C and γ together](svm-kernels/c-gamma-grid/) | Every cell of the grid is an RBF SVM trained with one (C, γ) pair and scored on held-out points. Click a cell to see its boundary. The good region is a band, not a point. |

### SVM II: regression, anomalies and cost

Support vector regression and the epsilon-tube, the one-class SVM, and what training costs as data grows.

| Simulation | What it shows |
|---|---|
| [Support vector regression: the ε-tube](svm-beyond/svr-tube/) | SVR fits a curve with a tube of half-width ε around it. Points inside the tube cost nothing; only points on or outside it pull on the fit and become support vectors. |
| [One-class SVM and ν](svm-beyond/one-class/) | Fit a boundary around normal data only, with no labels. The parameter ν says how much of the training data may fall outside, and it also bounds the number of support vectors. |
| [Training cost grows roughly with n² (and what to use instead)](svm-beyond/cost-and-choice/) | Time an RBF SVM as the data grows and fit the exponent, then compare it with a linear model and a decision tree on the same data. Measured in your browser, so absolute times differ from scikit-learn. |

### Model evaluation I: validation, leakage and tuning

Why one split is a lottery, choosing folds that match the data, leakage through preprocessing and through features, tuning without fooling yourself, and reading learning and validation curves.

| Simulation | What it shows |
|---|---|
| [One test set is one draw of the lottery](evaluation/split-lottery/) | The same data and the same model, scored by 200 different random splits, by 5-fold cross-validation and by repeated 5-fold. A single hold-out number can be far off when the data is small; averaging over folds steadies it. |
| [Choose the folds that match the data](evaluation/split-schemes/) | K-fold, stratified, group and time-series splits drawn row by row. Pick the kind of data and see what each scheme gets wrong: the class share in each test fold, groups on both sides, and test rows from before the training rows. |
| [Random folds vs the real world](evaluation/random-vs-real/) | Two ways a random split flatters a model: customers with several rows each, and a relationship that drifts over time. Compare random folds with honest folds and with what you really get on new customers or on the future. |
| [Noise can score 90%: selecting features before cross-validation](evaluation/preprocessing-leak/) | The labels are coin flips and every feature is noise, yet choosing features on all the rows before cross-validation scores far above 50%. Choose them inside each training fold and the score falls back to 50%. |
| [The churn model with 0.99 AUC that falls to 0.7 in use](evaluation/target-leak/) | A made-up churn table in which three columns are written by the churn event itself. Scored on the table they give 0.99 AUC however you split it; scored on the day before customers decide, the same model falls to about 0.7. |
| [Grid, random and smart search under a budget](evaluation/search-strategies/) | Train a fixed number of RBF SVMs chosen by a grid, by seeded random search and by a compact TPE sampler, on a table of C and γ scores. See which values each one tries, and how big the difference in the best score really is. |
| [The best score you picked is not the score you will get](evaluation/nested-cv/) | Choose the best of m settings by 5-fold CV and the score you report is flattered by the choice. Nested cross-validation and fresh data show what the chosen model really delivers, over many simulated datasets. |
| [Complexity: where the validation score turns](evaluation/validation-curve/) | One complexity knob, the RBF width γ, plotted against the training score and the 5-fold CV score. Move γ and see the boundary go from too smooth to too wiggly, with a plain diagnosis for each zone. |
| [Would more data help?](evaluation/learning-curve/) | Hold the model fixed and grow the training set: plot the training and the CV score. A big gap asks for a simpler model, and for more data if the validation curve is still rising; two low curves that agree ask for a richer model; two high curves that agree mean you are done. |

### Model evaluation II: calibration, decisions and comparing models

Can you trust a model's probabilities, how to turn them into decisions from costs, and how to say with evidence that one model is really better than another.

| Simulation | What it shows |
|---|---|
| [Does a 70% forecast come true 70% of the time?](decisions/reliability-diagram/) | A forecast of 70% should come true on about 70% of such cases, like a 70% chance of rain: sort a loan model’s probabilities into bins, compare each bin with what really happened, and see which models can be trusted. |
| [Fixing the probabilities: Platt scaling and isotonic regression](decisions/calibration-fix/) | Fit Platt scaling (two numbers) or isotonic regression (a staircase) on a separate calibration set, apply it to held-out applicants, and see how the reliability curve, the scores and the ranking change. |
| [Pick the cut-off from the costs, not from 0.5](decisions/cost-threshold/) | Turn a calibrated probability into a yes or no from the money at stake: approve when the chance of repayment is above loss / (gain + loss), and see why 0.5 loses money and why an over-confident model breaks the rule. |
| [Is 86% really better than 85%?](decisions/test-set-noise/) | Two models with true accuracies of 85% and 86% will not score 85% and 86% on a test set: simulate 1,000 comparisons to see how often chance reverses the order, and use a bootstrap interval to judge one test set. |
| [Only the rows where the models disagree matter](decisions/mcnemar/) | Two models scored on the same test rows differ only where one is right and the other wrong, so McNemar’s test looks only at those rows (b against c) and a paired bootstrap gives an interval for the difference. |
| [The paired t-test across CV folds fools you](decisions/cv-t-test/) | Compare two models that are equally good, over and over on fresh data: a paired t-test on cross-validation fold differences cries “different” far too often, and Nadeau and Bengio’s corrected version does not. |
| [Same accuracy, different errors by group](decisions/group-metrics/) | Choose one threshold for everyone or one per group, and read the approval rate, true positive rate, false positive rate, precision, accuracy and profit that the same model gives for each group of made-up applicants. |

### Clustering in practice and Gaussian mixtures

K-means and hierarchical clustering and where they fail, how the features decide the clusters, Gaussian mixtures and the EM algorithm, choosing K with BIC, and turning clusters into segments a team can act on, on 5,852 real shop customers.

| Simulation | What it shows |
|---|---|
| [K-means step by step: assign, update, repeat](clustering/kmeans-steps/) | Watch K-means alternate between giving every point to its nearest centre and moving each centre to the mean of its points. Compare K-means++ with a random start, run 20 starts of each, and see why the inertia only goes down but can stop in a poor place. |
| [Where K-means fails](clustering/kmeans-fails/) | K-means expects round groups of similar size, on comparable scales. See it go wrong on moons, groups of unequal size, stretched groups, outliers and a feature in huge units, side by side with a Gaussian mixture and with hierarchical clustering, each scored against the true groups. |
| [Hierarchical clustering: linkage and the dendrogram](clustering/hierarchical/) | Join the two closest groups, again and again, and read the tree that results. Replay the merges one at a time, switch between single, complete, average and Ward linkage, move the cut, and see why single linkage follows two moons but chains through a bridge of points. |
| [Features decide the clusters (real customers)](clustering/features-decide/) | On 5,852 real shop customers, K-means with K = 4 gives very different segments from the raw, the standardised and the logged and standardised features. Read the cluster sizes and the profile, and see why a silhouette of 0.94 can describe a useless clustering. |
| [PCA before clustering](clustering/pca-before-clustering/) | Cluster the six customer features directly, or only their first few principal components? See how many components keep the structure, what each one means, how close the two clusterings are, and how whitening can change the answer. |
| [Gaussian mixtures: soft assignments](clustering/gmm-soft/) | A Gaussian mixture gives every point a probability of belonging to each component instead of one hard label. Change the components on a 2-D cloud, see the responsibilities as blended colours, and see K-means as the round, shrinking limit. |
| [The EM algorithm, one step at a time](clustering/em-steps/) | Run EM by hand on six customers, one button at a time: the E-step computes responsibilities, the M-step re-estimates means, spreads and weights, and the log-likelihood only goes up. Then run the same loop on a 2-D cloud. |
| [Covariance types: spherical, diagonal, tied, full](clustering/covariance-types/) | Fit spherical, diagonal, tied and full Gaussian mixtures to tilted clusters. See which ellipses each type can draw, count its free parameters (and how fast full grows with more features), and see which type BIC and AIC prefer on three kinds of data. |
| [Choosing K with BIC](clustering/choose-k-bic/) | Choose the number of components with BIC and AIC for each covariance type, next to K-means inertia and silhouette, on the real customers. Then shrink reg_covar and watch a component collapse onto a spike of identical customers and fake a great score. |
| [Profile and name the segments](clustering/profile-segments/) | Start from the five-segment Gaussian mixture of the class on the real customers. Profile every segment by size, medians and share of revenue, give it a name and an action, refit with another K and test its stability, and pick any customer to see how sure the model is. |

### Clustering II: density-based methods and evaluating clusters

DBSCAN with core, border and noise points, choosing eps with the k-distance plot, delivery hotspots on 20,640 California block groups, HDBSCAN for groups of different density, the silhouette, Davies-Bouldin and Calinski-Harabasz scores, stability across seeds and samples, a scorecard on 5,852 real customers, and how to choose a method.

| Simulation | What it shows |
|---|---|
| [DBSCAN: core, border and noise](clustering-density/dbscan-steps/) | Watch DBSCAN decide, point by point, which points are core, which are border and which are noise. Change eps and min_samples on twelve points you can check by hand, then replay the algorithm one step at a time. |
| [Choosing eps with the k-distance plot](clustering-density/k-distance/) | Sort every point by the distance to its k-th neighbour and look for the knee in the curve. Drag the eps line, see how many points become core, and compare the knee with the radius the business actually needs. |
| [Delivery hotspots on a map](clustering-density/geo-hotspots/) | Run DBSCAN with exact great-circle distances on 20,640 California block groups and move eps in kilometres. Compare the hotspots with K-means hubs and with HDBSCAN, and see how one eps can chain a whole metropolis into one cluster. |
| [One eps versus varying density](clustering-density/varying-density/) | Three groups of very different density plus noise: no single eps finds all three, HDBSCAN can. Drag eps for DBSCAN, change min_cluster_size for HDBSCAN, and score both and K-means against the true groups. A second data set, two moons, shows where one eps is enough. |
| [How HDBSCAN builds its clusters](clustering-density/hdbscan-how/) | Follow HDBSCAN from core distances to mutual reachability, the minimum spanning tree, the hierarchy and the condensed tree, and see which clusters it keeps and why. Seven steps on a by-hand example of eight points and on 100 points of different density. |
| [Silhouette, Davies-Bouldin and Calinski-Harabasz](clustering-density/evaluate-metrics/) | Score the same clustering with the silhouette, Davies-Bouldin and Calinski-Harabasz, with and without the noise points. See which shapes these scores reward and why a lower noise share can be a trap. |
| [Stability across seeds and samples](clustering-density/cluster-stability/) | Refit the same data with other random starts and other random 80% samples, and measure how often two fits agree (adjusted Rand index, ARI). Learn when a high stability means a good clustering and when it only means an empty or trivial answer. |
| [Comparing four methods on real customers](clustering-density/customer-scorecard/) | Compare K-means, a Gaussian mixture, Ward linkage and HDBSCAN on 5,852 real customers with the silhouette, Davies-Bouldin, Calinski-Harabasz, stability and the noise share, and see that the scores disagree. Read a profile, then write a one-paragraph recommendation. |
| [Choosing a clustering method](clustering-density/choose-method/) | Say what you know about your data (shape, noise, density, number of clusters, soft membership, size, explanation) and get a ranked list of K-means, GMM, Ward, DBSCAN and HDBSCAN from a score table you can read, with a reason for each. Then check the advice on seven toy shapes with all five methods side by side. |

### Anomaly detection

Point, contextual and collective anomalies, statistical baselines and why the z-score can miss outliers, Local Outlier Factor, Isolation Forest and the one-class SVM, and how to judge detectors under an analyst's daily alert budget, on 10,000 synthetic used-car listings with planted suspicious ones (made up, not real data).

| Simulation | What it shows |
|---|---|
| [Point, contextual and collective anomalies](anomaly/anomaly-types/) | See the three kinds of anomaly on used-car listings. A point anomaly stands out in one column, a contextual anomaly is ordinary overall but odd for its age, and a collective anomaly is a group of ordinary listings that is odd together. The listings are synthetic, with planted suspicious ones. |
| [z-score, robust z and IQR on the ten-price toy](anomaly/masking-z/) | Ten prices, two of them far too high. The z-score misses both because the two outliers inflate the mean and the standard deviation (masking). The robust z-score and the IQR fences catch them. Change the number and size of the outliers and see why. |
| [LOF by hand on the eight points](anomaly/lof-steps/) | Compute the Local Outlier Factor by hand on eight points on a number line: k-distance, neighbours, reachability distance, local reachability density and then the LOF. Click a point to see its arithmetic, drag a point to move it and switch k between 2 and 3. |
| [Local density: why one distance threshold fails](anomaly/lof-density/) | Two clouds of different density and one test point you can drag. The distance to the k-th neighbour looks like a global number, but the LOF compares it with the neighbours' own distances: the same gap of 1.5 from the nearest point gives LOF 3.01 next to the dense cloud and 1.12 next to the sparse one (this preset, k = 5). |
| [Random cuts, path length and score](anomaly/isolation-trees/) | Isolate a point with random cuts: an outlier is alone after a cut or two, an ordinary point needs many. Watch the cuts, record the path length, run 200 trees and turn the mean path length into the anomaly score 2^(-E[h] / c(n)). |
| [One-class SVM: nu and gamma](anomaly/ocsvm-boundary/) | Fit a one-class SVM to a blob of points (1,000 by default, 100 to 1,000 on the page) plus 8 distant ones. nu is an upper bound on the share of points called outliers and a lower bound on the share of support vectors; gamma sets how tightly the boundary wraps the data. Scale the features first. |
| [Precision@k and recall@k on the listings](anomaly/alert-budget/) | Analysts can read 100 listings a day. Move the budget k and watch precision@k and recall@k of four detectors on 10,000 synthetic listings with 150 planted suspicious ones. A perfect detector reaches recall 0.667 at k = 100. |
| [Detectors by kind: the scorecard](anomaly/detector-scorecard/) | Twelve detectors by kind of suspicious listing at the budget you choose, with the settings sweeps: LOF k, one-class SVM nu and gamma, Isolation Forest over ten seeds and over max_samples. Each detector has a blind spot, and the features decide what a detector can see. |
| [Supervised on top, the new trick and the quota](anomaly/labels-combine/) | This month brings 5,000 synthetic listings and a budget of 50 alerts. A random forest trained on the history is very precise but has never seen the new odometer-rollback trick. Reserve part of the budget for LOF and count how many rollbacks you catch. |

### Semi-supervised learning and learning with few labels

What to do when labels are the expensive part: why unlabelled data can help at all (smoothness, clusters, manifolds), self-training and when it goes wrong, label propagation and label spreading on graphs, choosing which labels to ask for with active learning, and weak and noisy labels, on the 1,797 handwritten digits and on small made-up toys.

| Simulation | What it shows |
|---|---|
| [The label bottleneck: what a label costs and what it buys](semi-supervised/label-cost/) | Labelling costs hours. Price a labelling job in working days (an illustration with our assumed minutes), then see what each extra label buys on the real handwritten digits, and look at the 50 labelled and the many unlabelled pictures you really have. |
| [Three assumptions that make unlabelled data useful](semi-supervised/assumptions-lab/) | Unlabelled data helps only if the labels follow the shape of the data. Test the smoothness assumption on real digit images, the cluster assumption on a toy cloud whose gap you open and close, and the manifold assumption on the two moons with a graph of nearby points. |
| [Self-training, one round at a time](semi-supervised/self-training-steps/) | Fit a model on the few labels, label the unlabelled points it is sure about, add them and fit again. Step through the rounds on a toy and on the class draw of digits, change the confidence threshold and the base model, and watch the pseudo-labels grow and stop. |
| [When self-training goes wrong](semi-supervised/confirmation-bias/) | A model that trains on its own guesses can make its mistakes permanent. Sweep the threshold and the base model on the digits, open the per-digit view, and watch the hard class get almost no pseudo-labels and be forgotten on a three-class toy. |
| [Label propagation by hand on six nodes](semi-supervised/propagation-by-hand/) | Two labels on a graph of six nodes: each node takes the average of its neighbours, round after round. Step through the arithmetic, change the weight of the bridge between the two groups, and compare clamped labels (propagation) with spreading. |
| [Label spreading on the moons: kernel, gamma and alpha](semi-supervised/spreading-dials/) | Run label spreading on the 300 moons with two labelled points. Change the kernel, gamma or k and alpha, add or remove labelled points, add one wrong label, and compare with a supervised logistic regression on the same labels. |
| [Supervised, self-training and label spreading on the digits](semi-supervised/ssl-scorecard/) | One table of the digits results: supervised only, self-training and label spreading at 10 to 400 labelled images, with the spread over random draws and the gain in points, a plot of seven label spreading settings, and an honest note on settings picked after looking at the test sweeps. |
| [Least confidence, margin and entropy](semi-supervised/uncertainty-sampling/) | Which unlabelled item should a human label next? Three probability rows, three uncertainty measures, and the different items they pick, then the same measures on real digit images that a model trained on ten labels finds torn between two digits. |
| [Active learning: which labels to ask for](semi-supervised/active-learning-race/) | Let the model choose which label to ask for next. Run the loop live on a toy against random labelling on the same points, then read the digits curves (mean of 20 runs) to see how many labels each of four strategies needs to reach a target accuracy. |
| [Weak labels from rules and noisy labels](semi-supervised/weak-and-noisy/) | Cheap labels are wrong sometimes. Edit three keyword rules on ten support tickets and read the votes, ties and gaps, then flip a share of the training labels on the digits (pinned numbers) and on a live toy, and watch logistic regression, a random forest and neighbour models cope differently. |

## How it is built

- **Plain static files.** HTML, CSS and vanilla JavaScript with canvas. No framework, no build step, no dependencies, and no network requests, so it also works offline: open `index.html` in a browser or serve the folder.
- **The algorithms are real.** `assets/ml-core.js` (PCA, SVD, trustworthiness, cross-validation folds), `assets/ml-svm.js` (a libsvm-style SMO solver behind SVC, epsilon-SVR and one-class SVM, plus logistic regression and TF-IDF) `assets/ml-embed.js` (t-SNE and UMAP) `assets/ml-eval.js` (fold schemes, AUC, feature selection, nested cross-validation, a compact TPE sampler and the data generators for the evaluation pages) and `assets/ml-decide.js` (reliability bins, Platt scaling, isotonic regression, Gaussian naive Bayes, profit against a threshold, McNemar and bootstrap tests, Student-t and chi-square distributions, the corrected resampled t-test and the made-up loan tables) are small and readable.
- **Colour and accessibility.** Series colours come from a palette checked for colour-blind separation in light and dark mode; classes also differ by marker shape. Every page works on a phone, respects the system dark-mode and reduced-motion settings, and has keyboard-operable controls.

## How the numbers are checked

`tests/` compares the JavaScript against scikit-learn on stored reference values:

```sh
./tests/run-all.sh        # needs only Node.js
```

- **PCA, SVD, trustworthiness, stratified folds:** agree with scikit-learn to rounding error (wine: 99.81% of variance on PC1 unscaled and 36.20% standardised; digits: 29 components for 95%).
- **SVC, SVR, one-class SVM:** same number of support vectors and decision values within about 4e-4 of scikit-learn at the same tolerance.
- **Logistic regression:** coefficients agree to 1e-8; the wine cross-validation curve agrees to within one validation sample.
- **Model evaluation:** the fold assignments of K-fold, stratified K-fold, group K-fold and the time-series split are identical to scikit-learn on stored inputs; the rank-based AUC and the ROC curve equal `roc_auc_score` and `roc_curve`; the F statistics and selected columns equal `f_classif` and `SelectKBest`; nearest centroid and k-nearest neighbours give the same predictions as scikit-learn. Property tests check that selection inside the folds stays near 50% on noise, that nested CV is below the best CV score on noise, and that the compact TPE beats random search on a smooth test function.
- **Model evaluation II:** the Brier score, log-loss and the reliability bins (with their counts) equal `brier_score_loss`, `log_loss` and `calibration_curve`; the isotonic regression thresholds and predictions equal `IsotonicRegression`; Platt scaling equals an unregularised `LogisticRegression` of the label on the score; Gaussian naive Bayes and the k-nearest-neighbour vote profile equal `GaussianNB` and `KNeighborsClassifier`; the exact McNemar p-value equals `scipy.stats.binomtest`, and the chi-square, Student-t and incomplete-beta functions, the paired t-test and the confusion counts by group equal SciPy and scikit-learn. Property tests check that calibration maps never decrease, that Platt scaling and isotonic regression lower the Brier score of an over-confident model, that the best threshold sits near loss / (gain + loss) for calibrated probabilities, that the naive paired t-test over cross-validation folds raises more false alarms than the corrected one, and that the bootstrap interval covers the true difference about 95% of the time.
- **Clustering:** K-means (from fixed starting centres), hierarchical merge heights and cuts for all four linkages (SciPy), Gaussian mixtures fitted by EM for all four covariance types (means, covariances, weights, log-likelihood, BIC and AIC against scikit-learn from the same start), silhouette, adjusted Rand index and PCA agree with scikit-learn to rounding error; the six-customer EM example and the real-customer BIC of the class model are checked as well.
- **Density clustering:** DBSCAN labels, core flags and neighbour counts (euclidean and exact haversine, on all 20,640 California block groups at four radii), HDBSCAN labels, probabilities, trees and stabilities against scikit-learn run with a stable sort, k-distance and Kneedle, Davies-Bouldin and Calinski-Harabasz, and the customer scorecard from the pinned class labels.
- **Anomaly detection:** the z-score, robust z and IQR baselines and the masking toy by hand, Local Outlier Factor (the textbook definition with ties; equal to scikit-learn on the eight-point toy, on 300 listings and for new points, and on all 10,000 listings with scikit-learn's tie rule), c(n) of the Isolation Forest, the one-class SVM (decision values within 1e-3 of scikit-learn, the support-vector count within 2, and the nu property outlier share <= nu <= support-vector share), average precision, ROC AUC and precision and recall at k, and every number of the class run reproduced from the stored per-listing scores. The Isolation Forest cannot reproduce scikit-learn's random numbers, so a fresh forest is compared with scikit-learn's expectation over 20 seeds and with the exact expected path length of a 1-D toy.
- **Semi-supervised learning:** the multinomial logistic regression (L-BFGS, scikit-learn's objective) against scikit-learn at tol 1e-12 (the library converges tightly; scikit-learn's default tol 1e-4 stops early, and the difference is measured and written in the file), the kNN and rbf similarity graphs and the matrices S and P of label spreading and label propagation, label spreading and propagation round by round on the six-node graph and to convergence, on 300 moons and on the 1,257 digits (the same scores, rounds and labels as scikit-learn on the same graph; scikit-learn breaks exact distance ties between digits differently from the lower row number, so a table of its own neighbour lists is shipped), the plain average-of-neighbours rule of the by-hand page against the deck, self-training (threshold) round by round, the three uncertainty measures and the active-learning loop (every pick equal to a scikit-learn loop with the same tie rule), Dijkstra and connected components on an epsilon graph against SciPy, per-class accuracy, label-noise injection and the keyword weak-supervision engine.
- **t-SNE:** the affinity matrix matches scikit-learn to 1e-10 and the first iterations follow its update rule. t-SNE is chaotic, so beyond a few iterations only quality (final KL divergence, trustworthiness) can be compared, not exact positions.
- **UMAP** is a compact re-implementation of the published recipe (smooth-kNN graph, fuzzy union, spectral start, edge-sampled SGD, transform of new points), **not** the `umap-learn` package, and is not bit-identical to it. Its curve parameters match SciPy's curve fit, and its graph and layout are checked by property tests.

To regenerate the reference values (needs Python with numpy, scipy, scikit-learn): `python3 tests/make_reference_core.py`, `make_reference_svm.py`, `make_reference_embed.py`, `make_reference_eval.py`, `make_reference_decide.py`, `make_reference_cluster.py` `make-anomaly-reference.py` and `make-semisup-reference.py`. The customer table of the clustering pages is rebuilt from the UCI download by `tests/build_retail_customers.py` and `tests/make_retail_data.py`.

## Run it locally

```sh
python3 -m http.server 8000      # then open http://localhost:8000/
```

## Deploy to GitHub Pages

The site is deployed by GitHub Actions (`.github/workflows/pages.yml`). On every push to `main` it runs the numerical checks in `tests/` and, if they pass, publishes the site. The tests and tooling are left out of the published files. You can also start it by hand from the **Actions** tab (**Run workflow**).

One-time setup in the repository on GitHub: **Settings → Pages → Build and deployment → Source: GitHub Actions**. The site is then served at `https://<user>.github.io/<repository>/`. All links are relative, so it works from any path, including after a rename.

## Adding a simulation

1. Add an entry to `assets/sims.js` (category, slug, title, text, the extra libraries it needs).
2. Create `<category>/<slug>/sim.js`; copy a similar page for the pattern (`UI.shell(id)` builds the page, `UI.Plot` draws).
3. Write its lesson in `tools/lessons/<category>/<slug>.js` (the field list and the style rules are in `tools/LESSONS.md`; copy `tools/lessons/svm-margin/max-margin.js`).
4. Run `node tools/make-lessons.js` (validates and builds the lesson), `PY=python3 node tools/check-lesson-code.js` (runs every snippet and compares its output with what the page shows; needs numpy, scipy and scikit-learn), `node tools/make-pages.js` (writes the page's `index.html`), `node tools/make-revision.js` and `node tools/make-readme.js`.

## Data and credits

- UCI **Online Retail II** (Chen, 2019, https://doi.org/10.24432/C5CG6D, CC BY 4.0): the clustering pages use a table of 5,852 customers (recency, orders, spend, distinct products, average order value, tenure) built from its invoices (cleaning rules in `tests/build_retail_customers.py`).
- **California block groups** (Pace and Barry, 1997; 1990 US census, as distributed with scikit-learn from StatLib): 20,640 locations with households and population, used by the density-clustering pages (rebuilt by `tests/make_density_data.py`).
- **Used-car listings** of the anomaly pages: 10,000 **synthetic** listings (Indian market, prices in rupees lakh) made up by us from a documented recipe, with 150 suspicious listings (1.5%) planted in four kinds so that the truth is known. They are not real data; the detector rankings hold for this table only (rebuilt by `tests/make_anomaly_data.py`).
- **Toys of the semi-supervised pages** (two moons, overlapping blobs, a 150-point self-training blob, a six-node graph and ten support tickets) are made by us and said so on every page; the class numbers are pinned from scikit-learn runs (`assets/data/toys12.js` and `pinned12.js`, rebuilt by `tests/make_semisup_data.py`).
- UCI **Wine** recognition data (Forina et al., 1991) and UCI **Optical Recognition of Handwritten Digits** (Alpaydin & Kaynak), both CC BY 4.0, loaded through scikit-learn and embedded in `assets/data/`.
- The customer-message corpus in the text simulation, the churn table and customer data in the evaluation pages, and the loan tables in the calibration, decision and model-comparison pages, are made up (generated in your browser).
- Some of the SVM pages point to StatQuest (Josh Starmer) videos on support vector machines as background viewing. The videos are cited, not reproduced; the examples and code here are original.

## Licence

The code, the page text and the made-up message corpus are released under the [MIT licence](LICENSE). The embedded datasets keep their own licences (CC BY 4.0, see above).
