// Lesson for clustering/covariance-types. Every number comes from the page's own code run in Node (20 samples per data set) or from scikit-learn.
module.exports = {
  idea: 'A Gaussian mixture draws every cluster as an ellipse. The <b>covariance type</b> decides which ellipses are allowed: circles, untilted ovals, one shared oval, or a free oval for each cluster. Freer types fit better but cost more numbers to learn, and BIC weighs the two.',
  why: 'Real clusters are rarely round. Pick spherical and a long tilted cluster is covered by a fat circle that swallows its neighbour. Pick full everywhere and you pay for numbers you may not need: each full covariance holds d(d + 1)/2 numbers, which is 55 when d = 10. The covariance type sets this balance, and BIC tells you which setting the data support.',
  analogy: 'A set of cookie cutters for cutting the shapes out of dough. Spherical: only round cutters, any size. Diagonal: ovals, but they must stand upright or lie flat. Tied: one oval cutter, used for every cluster and only moved around. Full: a custom cutter made for each cluster. Custom cutters fit best, but each one needs more measurements, and measuring costs time and can be wrong.',
  vocab: [
    ['Covariance matrix', 'The table of numbers that gives one cluster its shape. The diagonal says how wide the cluster is along each feature. The other numbers say how two features move together, and that is what tilts the ellipse.'],
    ['Spherical', 'One variance per cluster, the same in every direction. Every ellipse is a circle. Different clusters may have different radii.'],
    ['Diagonal', 'One variance per feature, for each cluster. An ellipse may be wide or tall, but it is never tilted.'],
    ['Tied', 'One covariance matrix shared by all clusters. Every cluster has the same size, stretch and tilt. Only the centres differ.'],
    ['Full', 'A separate full covariance matrix for each cluster: its own size, stretch and tilt.'],
    ['Free parameter', 'A number the model has to learn from the data. BIC and AIC count them. The weights add up to 1, so only K − 1 of them are free.'],
    ['BIC', '<span class="eq">k ln n − 2 ln L̂</span>, with k free parameters, n rows and L̂ the best likelihood found. Lower is better.'],
    ['AIC', '<span class="eq">2k − 2 ln L̂</span>. The same idea as BIC with a lighter fee: 2 for every parameter.']],
  steps: [
    { h: 'One cluster is one ellipse', p: 'With two features, a Gaussian cluster has a centre and a covariance matrix <span class="eq">Σ = [[σ₁², c], [c, σ₂²]]</span>. σ₁² and σ₂² say how wide the cloud is along each feature. c says how the two features move together. If c = 0 the ellipse is not tilted. If c &gt; 0 it leans up to the right. The solid line on the page is the ellipse one standard deviation from the centre, the dashed line is two.' },
    { h: 'Four ways to allow Σ', p: '<b>Spherical:</b> Σₖ = σₖ² · I, so one number per cluster. <b>Diagonal:</b> Σₖ = diag(σₖ₁², σₖ₂²), one number per feature per cluster. <b>Tied:</b> the same Σ for every cluster. <b>Full:</b> a different symmetric Σₖ for every cluster. Each choice is a rule about what shapes are possible.' },
    { h: 'Count the free parameters', p: 'Every type learns K × d centre numbers and K − 1 mixing weights. Only the covariance part changes: spherical K, diagonal K × d, tied d(d + 1)/2, full K × d(d + 1)/2. For d = 2 and K = 3 the totals are 3 + 6 + 2 = <b>11</b> (spherical), 6 + 6 + 2 = <b>14</b> (diagonal), 3 + 6 + 2 = <b>11</b> (tied) and 9 + 6 + 2 = <b>17</b> (full). The calculator does the same sum for any d and K.' },
    { h: 'Flexibility always fits better', p: 'Spherical is a special case of diagonal, diagonal is a special case of full, and tied is a special case of full. So the best log-likelihood can only go up as the type gets freer (up to local optima). On the page at K = 3: −940.3 for spherical, −911.9 for diagonal, −933.3 for tied, −799.1 for full. Log-likelihood alone always votes for full, so it cannot choose the type.' },
    { h: 'BIC charges for every number', p: '<span class="eq">BIC = k ln n − 2 ln L̂</span>. The first part is a fee: every free parameter costs ln n. With n = 300 that is 5.70. The second part, −2 ln L̂, is the misfit: it is smaller when the fit is better. Lower BIC is the better trade. A parameter earns its place only if it lowers −2 ln L̂ by more than ln n.' },
    { h: 'AIC charges less', p: '<span class="eq">AIC = 2k − 2 ln L̂</span>. The fee is always 2. Since ln n is above 2 once n is above 7, BIC is stricter, and much stricter for large n. So AIC sometimes prefers a bigger model. On the "two parallel clusters" data at K = 2, over 20 samples, BIC chose tied every time. AIC chose tied 18 times and full twice.' },
    { h: 'The winner depends on the clusters', p: 'Over 20 samples of 300 points each, at the true K: on tilted clusters of different shapes, full had the lowest BIC 20 times out of 20. On parallel clusters of the same shape, tied did, 20 out of 20. On round clusters of different sizes, spherical did, 20 out of 20. So BIC finds the simplest type that still draws the shapes it sees.' },
    { h: 'Choose the type and K together', p: 'With too few components a freer type can win for the wrong reason. On the round clusters with K = 2, full won 20 times out of 20, because one wide ellipse can cover two round clusters. On the real customers the logged features move together (orders against spend, correlation 0.85), which is tilt, and full had the lowest BIC for K = 2 to 7 in every run we made.' }],
  example: {
    title: 'BIC and AIC by hand: three tilted clusters',
    setup: 'The page with <b>Three tilted ellipses</b>, sample 1 (300 points) and K = 3. Four fits, one per covariance type. ln 300 = 5.7038. The last column is the BIC you get by adding the two before it.',
    table: { head: ['Type', 'Free parameters k', 'Log-likelihood', 'Fee: k × 5.7038', 'Misfit: −2 × log-likelihood', 'BIC', 'AIC'], rows: [
      ['Spherical', '11', '−940.3', '62.7', '1,880.6', '1,943.3', '1,902.6'],
      ['Diagonal', '14', '−911.9', '79.9', '1,823.8', '1,903.6', '1,851.8'],
      ['Tied', '11', '−933.3', '62.7', '1,866.6', '1,929.4', '1,888.6'],
      ['Full', '17', '−799.1', '97.0', '1,598.1', '1,695.1', '1,632.1']] },
    walk: [
      'Full has k = 17: 9 covariance numbers (3 clusters × 3), 6 centre numbers (3 × 2) and 2 free weights. Fee = 17 × 5.7038 = <b>97.0</b>.',
      'Its log-likelihood is −799.06, so the misfit is −2 × (−799.06) = <b>1,598.1</b>. BIC = 97.0 + 1,598.1 = <b>1,695.1</b>. AIC = 2 × 17 + 1,598.1 = <b>1,632.1</b>.',
      'Spherical has k = 11: 3 + 6 + 2. Fee = 11 × 5.7038 = 62.7. Misfit = −2 × (−940.30) = 1,880.6. BIC = <b>1,943.3</b>.',
      'Compare them. Full pays about 34 more in fees (6 extra numbers × 5.70) but its misfit is about 282 lower. The net is about 248 BIC points in favour of full.',
      'Diagonal cannot tilt, so its misfit (1,823.8) is still 226 above full, and it pays 79.9 in fees. Tied forces one shape on three different clusters: misfit 1,866.6.',
      'Check the order of the fees too: spherical and tied both have k = 11 (fee 62.7), yet tied fits better here (−933.3 against −940.3) because it can tilt.'],
    result: 'Full has the lowest BIC (1,695) and the lowest AIC (1,632). The next best, diagonal, is 209 BIC points higher. The same sums on the <b>Three round clusters</b> data go the other way: spherical (k = 11) has BIC 1,739 and full (k = 17) has 1,767, because full fits only 3 log-likelihood units better, which does not pay for 6 more numbers.' },
  read: [
    ['Coloured markers (circle, triangle, square)', 'The 300 points. Each is coloured and shaped by the component with the highest responsibility for it, that is, its most likely cluster.'],
    ['Solid and dashed ellipses', 'The fitted shape of each component: the solid line is 1 standard deviation from the centre, the dashed line is 2. The star is the component mean.'],
    ['Black dotted ellipses (tick "Show the true ellipses")', 'The 1 sd ellipses of the clusters that made the data. A good fit sits on top of them.'],
    ['Readout: Free parameters, and "covariance + means + weights"', 'k in the BIC formula, split into its three parts, for the type and K you have chosen.'],
    ['Readouts: Log-likelihood, BIC, AIC', 'The fit and the two scores. Lower BIC and lower AIC are better. The BIC readout turns green when your type has the lowest BIC at this K.'],
    ['Table: All four types at the chosen K', 'One row per type. "Change in BIC" is BIC minus the lowest BIC, so 0 marks the winner. A ✓ marks the lowest BIC and the lowest AIC. Click a type name to draw it.'],
    ['Plot: BIC against K', 'One line per type. The dashed vertical line is the K you chose and the black ring is the fit drawn above. Click the plot to move K.'],
    ['Calculator', 'The parameter count for any number of features d and components K. The bars compare the four types. The last line converts the counts into BIC fees for the 5,852 customers of the next page.']],
  experiments: [
    { do: 'Keep <i>Data set</i> on <i>Three tilted ellipses, different shapes</i> (K = 3). Under <i>Covariance type</i> click <i>Spherical</i>, then <i>Diagonal</i>, then <i>Tied</i>, then <i>Full</i>.', see: 'Spherical draws three circles, diagonal three untilted ovals (one wide, one round, one tall), tied three copies of the same tilted oval, full three different tilted ovals. On sample 1 the BIC is 1,943, 1,904, 1,929 and 1,695, with 11, 14, 11 and 17 free parameters.', why: 'Only full can tilt each ellipse separately. Its 6 extra numbers cost about 34 BIC points in fees and save about 280 points of misfit.' },
    { do: 'Stay on the same data set with <i>Full</i> chosen, tick <i>Show the true ellipses</i>, and press <i>New sample</i> three times.', see: 'The black dotted ellipses stay put and the fitted ellipses land close to them each time. Full has the lowest BIC every time (sample 2: 1,753 against at least 2,008 for the others; sample 3: 1,650 against at least 1,876). In 20 samples the lead was between 181 and 323 points.', why: 'The tilt is a real feature of this data, so a type that can draw it beats the others by far more than its fee.' },
    { do: 'Choose <i>Two parallel tilted clusters, same shape</i> (the page sets K = 2) and look at the table.', see: 'Tied has the lowest BIC, 1,154, with 8 parameters. Full is 14 points higher (1,167, 11 parameters) although its log-likelihood is a little better (−552.4 against −554.0). Spherical and diagonal are near 1,650. Tied was lowest in 20 of 20 samples (by 5 to 16 points); the lowest AIC was tied in 18 and full in 2.', why: 'The two clusters really share one shape, so the 3 extra numbers of full buy almost no fit. Tied has the right rule and no waste.' },
    { do: 'Choose <i>Three round clusters, different sizes</i> (K = 3).', see: 'Spherical has the lowest BIC, 1,739. Diagonal is 1,754 and full 1,767. Tied is worst, 1,868, because one shared size cannot suit three different radii. Spherical was lowest in 20 of 20 samples (by 6 to 17 points).', why: 'The clusters are round, so tilt buys nothing. Spherical still lets each cluster have its own size, which is what these clusters need.' },
    { do: 'On the round data set, drag <i>Number of components K</i> from 3 down to 2.', see: 'Full now has the lowest BIC, 1,880, against 2,002 for diagonal and 2,010 for spherical. At K = 2 full was lowest in 20 of 20 samples.', why: 'With only two components, one of them has to cover two round clusters. A stretched ellipse covers a pair better than a circle can. Type and K interact.' },
    { do: 'In the calculator press <i>The class data: d = 3, K = 5</i>, then <i>Ten features: d = 10, K = 5</i>.', see: 'For d = 3 the totals are 24, 34, 25 and 49, and full pays 425 BIC points of fee at n = 5,852. For d = 10 they are 59, 104, 109 and 329: full needs 5.6 times as many numbers as spherical and pays 2,854.', why: 'Full has d(d + 1)/2 numbers per cluster, and that grows with the square of d: 6 for d = 3 and 55 for d = 10.' }],
  remember: [
    { tag: 'Picture', text: 'Four cutters. <b>Spherical</b> = circles. <b>Diagonal</b> = upright or flat ovals. <b>Tied</b> = one oval for everyone. <b>Full</b> = a custom oval for each cluster.' },
    { tag: 'Mnemonic', text: '<b>Diagonal = no tilt.</b> The off-diagonal numbers of Σ are what tilt an ellipse, and diagonal sets them to zero.' },
    { tag: 'Formula in words', text: 'Free parameters = covariance numbers + K × d centre numbers + (K − 1) weights. Only the first part changes with the type: K, K × d, d(d + 1)/2 and K × d(d + 1)/2.' },
    { tag: 'Rule of thumb', text: 'A parameter earns its place only if it lowers −2 ln L̂ by more than ln n. That is 5.70 for 300 rows and 8.67 for 5,852 rows. A small gain in fit does not pay.' },
    { tag: 'Rule of thumb', text: 'Full grows with d². With many features or few rows, try a simpler type first. With d = 10, one full covariance is 55 numbers.' },
    { tag: 'Sanity check', text: 'At K = 1 tied and full are the same model, so their BIC is identical (2,295.3 on sample 1 of the tilted data). If it is not, something is wrong.' },
    { tag: 'Link to code', text: '<code>GaussianMixture(n_components=3, covariance_type="full")</code>, then <code>.bic(X)</code> and <code>.aic(X)</code>. The covariance type is one argument.' }],
  mistakes: [
    { wrong: '"Full covariance is always best because it is the most flexible."', right: 'It always fits at least as well, but BIC charges for the extra numbers. On round clusters spherical had the lowest BIC in 20 of 20 samples (K = 3), and on two parallel clusters tied did.' },
    { wrong: '"Spherical means all clusters have the same size."', right: 'Spherical gives each cluster its own radius. It is <b>tied</b> that forces one size and shape on all clusters.' },
    { wrong: '"Two models with the same number of parameters are equally good."', right: 'Spherical and tied both have 11 numbers at d = 2, K = 3, but spherical allows three sizes and no tilt while tied allows one size and one tilt. On the round data spherical fits at −838.1 and tied at −902.6.' },
    { wrong: '"The lowest BIC shows the model is a good description of the data."', right: 'BIC only ranks the models you tried, on the same data. All of them could be poor. Look at the ellipses on the points as well.' }],
  code: [
    {
      title: 'Fit the four covariance types to tilted clusters and compare BIC and AIC',
      py: 'import numpy as np\nfrom sklearn.mixture import GaussianMixture\n\nrng = np.random.RandomState(0)\ndef tilted(angle, centre, n=100):                     # a long thin cluster, turned by `angle`\n    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])\n    return rng.randn(n, 2) * [1.0, 0.25] @ R.T + centre\nX = np.vstack([tilted(0.7, [-2, -1]), tilted(-0.7, [1, 1.5]), tilted(1.4, [2, -1.5])])\nfor t in ["spherical", "diag", "tied", "full"]:\n    gm = GaussianMixture(3, covariance_type=t, n_init=5, random_state=0).fit(X)\n    print(f"{t:10s} BIC {gm.bic(X):7.1f}  AIC {gm.aic(X):7.1f}")',
      out: 'spherical  BIC  1989.3  AIC  1948.5\ndiag       BIC  1868.0  AIC  1816.1\ntied       BIC  1966.2  AIC  1925.4\nfull       BIC  1604.4  AIC  1541.4',
      walk: [
        ['rng.randn(n, 2) * [1.0, 0.25]', 'Draw n points from a round cloud, then stretch them: standard deviation 1.0 along the first feature and 0.25 along the second. That makes a long thin cluster.'],
        ['@ R.T + centre', 'Turn the cluster by the angle (a rotation matrix R) and move it to its centre. The turn is what puts tilt in the data.'],
        ['covariance_type=t', 'The argument that chooses the family of ellipses: "spherical", "diag", "tied" or "full". The default is "full".'],
        ['n_init=5, random_state=0', 'Run EM from 5 K-means starts and keep the best. Tilted clusters can trap one start, so use several. The seed makes the printout repeat.'],
        ['gm.bic(X), gm.aic(X)', 'Both take the data again and compute the score for the fitted model. Lower is better. Full wins by more than 250 points here, because every cluster has its own tilt.']],
      tip: 'Compare scores only between models fitted to the same X. The numbers mean nothing across different data sets.'
    },
    {
      title: 'Count the free parameters of each type (d = 3 features, K = 5)',
      py: 'import numpy as np\nfrom sklearn.mixture import GaussianMixture\n\nX = np.random.RandomState(0).randn(600, 3)           # 600 rows, d = 3 features\nK, d = 5, 3\nfree_cov = {"spherical": K, "diag": K * d, "tied": d * (d + 1) // 2, "full": K * d * (d + 1) // 2}\nfor t in ["spherical", "diag", "tied", "full"]:\n    gm = GaussianMixture(K, covariance_type=t, random_state=0).fit(X)\n    total = free_cov[t] + K * d + (K - 1)             # covariance + means + free weights\n    print(f"{t:10s} stored {gm.covariances_.size:2d}  free {free_cov[t]:2d}  total {total}")',
      out: 'spherical  stored  5  free  5  total 24\ndiag       stored 15  free 15  total 34\ntied       stored  9  free  6  total 25\nfull       stored 45  free 30  total 49',
      walk: [
        ['free_cov = {...}', 'The number of covariance numbers the model really has to learn, by type. A symmetric d × d matrix has d(d + 1)/2 free entries, not d × d, because the entry (i, j) equals (j, i).'],
        ['gm.covariances_.size', 'How many numbers scikit-learn <i>stores</i>. For "tied" and "full" it stores whole d × d matrices (9 and 45), which is more than the free count (6 and 30).'],
        ['K * d', 'The centres: K clusters, d coordinates each.'],
        ['(K - 1)', 'The mixing weights add up to 1, so once K − 1 are known the last one is fixed.'],
        ['total', 'The k that goes into BIC and AIC. The totals 24, 34, 25 and 49 are the numbers on the calculator for d = 3, K = 5.']],
      tip: 'Stored numbers are not free numbers. Count free ones for BIC.'
    },
    {
      title: 'Compute BIC and AIC by hand and match scikit-learn',
      py: 'import numpy as np\nfrom sklearn.mixture import GaussianMixture\n\nrng = np.random.RandomState(0)\nX = np.vstack([rng.randn(150, 2) * 0.5 + c for c in ([0, 0], [3, 1])])\ngm = GaussianMixture(2, covariance_type="full", random_state=0).fit(X)\nn, p = len(X), 2 * 2 + 2 * 3 + 1                      # means + covariances + one free weight\nlog_lik = gm.score(X) * n                             # score() is the MEAN log-likelihood per row\nprint("p =", p, " ln n =", round(np.log(n), 4))\nprint("BIC by hand", round(p * np.log(n) - 2 * log_lik, 2), " gm.bic", round(gm.bic(X), 2))\nprint("AIC by hand", round(2 * p - 2 * log_lik, 2), " gm.aic", round(gm.aic(X), 2))',
      out: 'p = 11  ln n = 5.7038\nBIC by hand 1347.13  gm.bic 1347.13\nAIC by hand 1306.39  gm.aic 1306.39',
      walk: [
        ['p = 2 * 2 + 2 * 3 + 1', 'Two clusters in two features, full covariance: 4 centre numbers, 2 × 3 = 6 covariance numbers and 1 free weight, so 11.'],
        ['gm.score(X) * n', '<code>score</code> returns the <b>average</b> log-likelihood per row. Multiply by n to get the total log-likelihood that the formulas use.'],
        ['p * np.log(n) - 2 * log_lik', 'BIC: the fee <span class="eq">p ln n</span> plus the misfit <span class="eq">−2 ln L̂</span>. <code>np.log</code> is the natural logarithm.'],
        ['2 * p - 2 * log_lik', 'AIC: the same misfit with a fee of 2 per parameter.'],
        ['round(..., 2)', 'Round both to 2 decimals so that the two ways of computing can be compared by eye. They agree.']],
      tip: 'If your hand BIC differs from gm.bic, check the parameter count first. It is the usual culprit.'
    }],
  check: [
    { q: 'Which covariance type forces <b>every cluster to have the same size, stretch and tilt</b>, and lets only the centres differ?', options: ['Tied', 'Spherical', 'Diagonal', 'Full'], answer: 0, why: 'Tied uses one covariance matrix for all clusters. Spherical lets each cluster have its own radius, diagonal its own widths, and full its own complete shape.' },
    { q: 'You fit a full covariance mixture with d = 4 features and K = 3 components. How many free parameters does it have?', options: ['44', '42', '62', '30'], answer: 0, why: 'Covariance: 3 × 4 × 5 / 2 = 30. Centres: 3 × 4 = 12. Weights: 3 − 1 = 2. Total 30 + 12 + 2 = 44. 42 forgets the weights, 62 counts the full 4 × 4 matrix (48) instead of its 10 free numbers, and 30 is the covariance part alone.' },
    { q: 'With n = 300 (ln n = 5.7), a bigger model adds 3 parameters and lowers <span class="eq">−2 ln L̂</span> by 10. What do the two scores say?', options: ['AIC prefers the bigger model, BIC prefers the smaller one', 'Both prefer the bigger model', 'Both prefer the smaller model', 'BIC prefers the bigger model, AIC prefers the smaller one'], answer: 0, why: 'AIC fee for 3 parameters: 3 × 2 = 6, which is less than the gain of 10, so AIC falls by 4 and prefers the bigger model. BIC fee: 3 × 5.7 = 17.1, which is more than 10, so BIC rises by 7.1 and prefers the smaller one.' }],
  teachback: { prompt: 'In two sentences, explain to a friend why a full covariance mixture does not always win, even though it always fits the points best.', model: 'A full covariance can match the data at least as well as any simpler type, but it has many more numbers to learn. BIC adds ln n for each number, so when the clusters are round, or all share one shape, a simpler type fits almost as well with fewer numbers and gets the lower BIC.' },
  cheat: 'Covariance type = which ellipses a mixture may draw. Spherical: circles (K numbers). Diagonal: untilted ovals (K × d). Tied: one shared oval (d(d + 1)/2). Full: a free oval per cluster (K × d(d + 1)/2). Add K × d centres and K − 1 weights. BIC = k ln n − 2 ln L̂; AIC = 2k − 2 ln L̂. Lowest wins.'
};
