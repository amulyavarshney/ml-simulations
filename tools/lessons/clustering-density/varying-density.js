// Lesson for clustering-density/varying-density: why one eps cannot serve groups of different density, and what HDBSCAN does instead.
module.exports = {
  idea: `DBSCAN uses one eps for every point. When one group is tight and another is sparse, a small eps loses the sparse group and a large eps merges the dense ones. HDBSCAN looks at every eps at once and keeps the clusters that last.`,
  why: `Real data have dense cities and thin towns. On the page's three groups the best DBSCAN score over every possible eps is an ARI of 0.73, because no eps is right for all three. HDBSCAN reaches 0.90 on the same points. Tuning eps harder cannot fix a problem that no eps solves.`,
  analogy: `You want to circle the groups of people in a photo with one circle of fixed size. A crowd at a concert is packed, a few friends at a cafe are closer than strangers, and people in a park are far apart. A small circle links the concert crowd but sees every park visitor alone. A big circle links the park, but it also joins the crowd and the cafe next door into one blob.`,
  vocab: [
    [`Density`, `How many points sit in one unit of area. In the page the tight group has about 668 points per unit area, the medium group 149 and the sparse group 7.7.`],
    [`Distance to the k-th point`, `The distance from a point to its k-th nearest point, the point itself counting as the first. A point is core for DBSCAN exactly when this distance is at most eps (k = min_samples).`],
    [`Merge`, `Two groups that DBSCAN puts into one cluster because some chain of core points links them, even though they are different groups.`],
    [`min_cluster_size`, `HDBSCAN's main setting: the smallest number of points that may form a cluster. Smaller groups are treated as noise. It is not an eps.`],
    [`Stability`, `How long a cluster stays together as the density level rises. HDBSCAN keeps the clusters with the highest stability.`],
    [`ARI, noise scored apart`, `Adjusted Rand index against the true groups. Every noise point, in the truth and in the clustering, counts as a group of one, so throwing a whole group away is not rewarded.`],
    [`eom and leaf`, `Two ways HDBSCAN picks clusters from its tree. <code>eom</code> (the default) keeps the most stable ones; <code>leaf</code> keeps the smallest ones at the bottom of the tree.`]],
  steps: [
    { h: `The three groups`, p: `The page makes 450 points (seed 1): a <b>tight</b> group of 84 points in a disc of radius 0.2, a <b>medium</b> group of 117 points in radius 0.5, a <b>sparse</b> group of 217 points in radius 3, and 32 points of uniform noise. The tight group is about 87 times denser than the sparse one.` },
    { h: `A small eps loses the sparse group`, p: `With min_samples 5 and eps 0.2, the tight and medium groups are found (every one of their points is core), but only 4.6% of the sparse group is core: 91% of it is noise. The result has 5 clusters and 50.2% noise, ARI 0.37. The sparse points are too far apart for a radius of 0.2.` },
    { h: `A large eps merges the dense groups`, p: `The closest tight and medium points are 0.32 apart. At eps 0.32 they are still two clusters; at eps 0.33 they become one. The sparse group needs about 0.54 before 90% of it is core. At eps 0.66 DBSCAN finds the sparse group whole, but tight and medium are one cluster: 2 clusters, ARI 0.73, the best on the grid.` },
    { h: `Why: distance scales like 1/density`, p: `On a line with density ρ, the expected distance to the k-th other point on either side is about <span class="eq">(k − 1) / (2ρ)</span>. With ρ = 20 and ρ = 1 and k = 5 that is 0.1 and 2.0. In 2-D the distance falls like <span class="eq">1/√ρ</span>: the density ratio 87 predicts a ratio of 9.3 between the medians, and the page measures 8.6 (0.407 against 0.047).` },
    { h: `No eps sits in the middle`, p: `For the dense groups you need an eps below 0.32. For 90% of the sparse group you need about 0.54. The two ranges do not meet. Over 20 random data sets the best DBSCAN ARI is 0.71 to 0.75, always with 2 clusters, and the best eps changes from 0.53 to 0.88. Changing min_samples from 2 to 15 does not help: the best stays 0.73.` },
    { h: `What HDBSCAN does instead`, p: `HDBSCAN does not fix one eps. It measures how crowded each point's neighbourhood is (the core distance), builds the whole tree of clusters for every distance from large to small, and records how long each cluster lasts. It keeps the clusters that last longest and sends groups smaller than min_cluster_size to noise. Dense and sparse groups each live at their own scale, so it can keep both.` },
    { h: `HDBSCAN still has settings`, p: `With min_cluster_size 5 to 15 (min_samples the same) it finds exactly 3 clusters on all 20 data sets (ARI 0.87 to 0.95). At 20 it loses a group once in 20, at 30 only 3 of 20 sets keep three clusters, at 40 none. The culprit is min_samples: with min_samples 5 and size 30 seed 1 still gives 3 clusters. The selection <code>leaf</code> keeps the smallest clusters: at size 10 on seed 1 it gives 9 clusters, 50.9% noise and ARI 0.17.` },
    { h: `How noise is scored`, p: `Scikit-learn's <code>adjusted_rand_score</code> treats the label -1 as one big group. At eps 0.2 that gives ARI 0.78, because the sparse group stays together as "noise". Scored apart it is 0.37. The best possible is about 0.95, not 1.00: some uniform noise points fall inside a group where nothing can tell them apart.` }],
  example: {
    title: `one data set, six eps values, and HDBSCAN (seed 1, min_samples 5)`,
    setup: `The 450 points of the page: 84 tight, 117 medium, 217 sparse, 32 noise. DBSCAN with min_samples 5 at six eps values, then HDBSCAN with min_cluster_size 10. ARI is against the true groups. Every number comes from code.`,
    table: { head: [`Method`, `Clusters`, `Noise`, `ARI, noise apart`, `ARI, noise as one`], rows: [
      [`DBSCAN eps 0.1`, `8`, `57.3%`, `0.17`, `0.68`],
      [`DBSCAN eps 0.2`, `5`, `50.2%`, `0.37`, `0.78`],
      [`DBSCAN eps 0.35`, `15`, `27.6%`, `0.19`, `0.29`],
      [`DBSCAN eps 0.66`, `2`, `3.3%`, `0.73`, `0.72`],
      [`DBSCAN eps 1.0`, `2`, `2.2%`, `0.70`, `0.70`],
      [`DBSCAN eps 1.35`, `1`, `1.8%`, `0.04`, `0.03`],
      [`HDBSCAN size 10`, `3`, `2.4%`, `0.90`, `0.90`]] },
    walk: [
      `eps 0.1 and 0.2: the dense groups are found, the sparse group is mostly noise. The noise share is 57.3% and 50.2%, and the score with noise apart is low (0.17 and 0.37).`,
      `Look at the last column for eps 0.2: 0.78 is much higher than 0.37, because "noise as one group" keeps the 217 sparse points together. A clustering that throws a whole group away looks good. That is why the page scores noise apart.`,
      `eps 0.35: tight and medium have merged (the gap is 0.32), and the sparse group falls into pieces: 15 clusters, ARI 0.19. A larger eps does not always give a larger score.`,
      `eps 0.66: the sparse group is one cluster, tight and medium are one cluster: 2 clusters, ARI 0.73. This is the best DBSCAN gets. At 1.35 everything is one cluster and the ARI is 0.04.`,
      `HDBSCAN with min_cluster_size 10: 3 clusters of 236, 118 and 85 points, noise 2.4%, ARI 0.90. The sparse group, the medium group and the tight group are each one cluster.`,
      `The last difference from 1.00 comes from 10 uniform noise points that fall inside the sparse disc: no method can tell them from sparse points. An oracle that knows the discs scores 0.95.`],
    result: `No single eps beats an ARI of 0.73 on these points; HDBSCAN gets 0.90 with 3 clusters and 2.4% noise. Over 20 data sets: DBSCAN at its best eps 0.71 to 0.75, HDBSCAN (size 10) 0.89 to 0.94, K-means with K = 3 0.40 to 0.45.` },
  read: [
    [`Panel "True groups"`, `The groups as they were made: tight, medium and sparse, each with its own colour and marker, and grey crosses for the uniform noise. The other panels are scored against it. The tight and medium groups are small: choose <i>Look at: Zoom: the two dense groups</i> to see them.`],
    [`Panels DBSCAN, HDBSCAN and K-means`, `The same points, coloured by the cluster each method found. A found cluster wears the colour of the true group it overlaps most. Grey crosses are points the method calls noise (K-means has none).`],
    [`Chip "ARI 0.37" and its colour`, `Adjusted Rand index against the true groups, noise scored apart. Green from 0.9, amber from 0.6, red below.`],
    [`Sentence under a panel`, `"Finds 2 of 3 groups cleanly": a group counts when at least 75% of it is in one cluster, that cluster is at least 75% that group, and no other group shares it. The rest names merged groups, groups called noise, and split groups.`],
    [`Marker size in the HDBSCAN panel`, `Membership probability: big markers are points that belong strongly to their cluster.`],
    [`Plot "ARI against eps"`, `Solid blue: DBSCAN's ARI at every eps for the current min_samples. Dashed grey: its noise share. Dashed orange: HDBSCAN's current ARI. Dotted: K-means. The vertical line is your eps; click or drag along the plot to move it. The ring marks the best eps.`],
    [`Table "What each group asks of eps"`, `For every true group: its points, density, the median and 90th percentile of the distance to the k-th point (k = min_samples), and the share of its points that are core at your eps.`],
    [`Table "Where did each true group go?"`, `For each method, the cluster that holds most of each true group, how much of the group it holds, and which other group shares that cluster.`],
    [`Plot "Noise share against min_samples"`, `How the noise share changes when min_samples goes from 2 to 20: DBSCAN at your eps (solid), HDBSCAN at your min_cluster_size (dashed).`],
    [`Box "Is it typical?"`, `Press the button to run 20 random data sets at the current settings: lowest, median and highest ARI of each method.`]],
  experiments: [
    { do: `Answer the Predict question (or press the second answer). Then read the readouts and the plot "ARI against eps".`, see: `The page sets eps to <b>0.66</b>. DBSCAN gets ARI <b>0.73</b> with <b>2 clusters</b>: "Finds 1 of 3 groups cleanly": tight and medium share one cluster. HDBSCAN gets <b>0.90</b> with 3 clusters, K-means <b>0.43</b>. The ring on the plot marks the best DBSCAN, and no point of the solid curve is higher.`, why: `At 0.66 the sparse group is core and joined, but the tight and medium groups, only 0.32 apart, are joined too.` },
    { do: `Choose <i>Zoom: the two dense groups</i> under <i>Look at</i>. Set <i>min_samples</i> to 5, then set <i>eps</i> to 0.1, 0.2, 0.32 and 0.33.`, see: `At 0.1: 8 clusters, <b>57%</b> noise, ARI 0.17. At 0.2: 5 clusters, <b>50%</b> noise, ARI <b>0.37</b>, and "noise as one" reads 0.78. At 0.32 the DBSCAN panel shows the tight and medium group in two colours; at <b>0.33</b> they become one cluster.`, why: `The closest tight point and medium point are 0.32 apart (readout "Tight to medium gap"). Any eps above that links them with a chain of core points.` },
    { do: `In the HDBSCAN box move <i>min_cluster_size</i> to 5, 10, 20, 30 and 40 (<i>min_samples = min_cluster_size</i> stays ticked). Then set it back to 10 and choose <i>leaf</i> under <i>Cluster selection</i>. Last, choose <i>eom</i>, untick <i>min_samples = min_cluster_size</i>, set <i>HDBSCAN min_samples</i> to 5 and move <i>min_cluster_size</i> to 30.`, see: `Sizes 5, 10 and 20 give 3 clusters (ARI <b>0.90</b>, 0.90, 0.92). At <b>30</b> it finds 2 clusters (ARI 0.71), at 40 also 2 (0.63). With <b>leaf</b> at size 10 it finds 9 clusters, <b>50.9% noise</b>, ARI 0.17. With min_samples 5 and size 30 it is back to 3 clusters, ARI <b>0.90</b>.`, why: `HDBSCAN works for a wide range of settings, but not any value. When min_samples is large, the core distances of the dense points grow and the gap between the two dense groups no longer stands out, so they are kept as one cluster. The leaf selection keeps the small branches of the tree and throws many points away.` },
    { do: `Set <i>min_samples</i> (DBSCAN) to 2, 5, 10 and 20 at eps 0.2 and read "DBSCAN noise". Then set <i>min_cluster_size</i> to 10, untick <i>min_samples = min_cluster_size</i> and set <i>HDBSCAN min_samples</i> to 1, 10 and 20 and read "HDBSCAN noise". Look at the plot "Noise share against min_samples".`, see: `DBSCAN noise: <b>23%</b>, <b>50%</b>, 55%, <b>58%</b>. HDBSCAN noise: <b>2.0%</b>, 2.4%, <b>3.3%</b>. The solid DBSCAN line climbs and flattens; the dashed HDBSCAN line stays near the bottom.`, why: `In DBSCAN a point needs min_samples neighbours inside a fixed eps, so a larger value turns thin points into noise. HDBSCAN lets the distance grow until the point has enough neighbours, so min_samples changes the tree a little but does not throw points away.` },
    { do: `Choose <i>Two moons plus noise (one density)</i> under <i>Data set</i>. Read the readouts at eps 0.30, then drag the vertical line in the plot "ARI against eps" from 0.2 to 0.45.`, see: `At eps 0.30 DBSCAN gets ARI <b>0.93</b> with 2 clusters and 6.7% noise, HDBSCAN <b>0.91</b>, K-means <b>0.17</b>. The ARI is above 0.9 only for eps between about <b>0.26 and 0.39</b>; at 0.40 the moons merge into one cluster (ARI 0.14).`, why: `Both moons have the same density, so one eps suits both and DBSCAN follows the curves that K-means cuts across. Even then eps has a window, and it is narrow.` },
    { do: `Choose <i>Three densities plus noise</i> again, then press <i>Run seeds 1 to 20 at these settings</i> (wait a few seconds).`, see: `Typically: DBSCAN at its best eps for each data set <b>0.71 to 0.75</b> (median 0.73), best eps from 0.53 to 0.88. HDBSCAN size 10: <b>0.89 to 0.94</b> (median 0.91), exactly 3 clusters on <b>20 of 20</b> sets. K-means K = 3: <b>0.40 to 0.45</b>.`, why: `The failure is not bad luck with one random set. It repeats for every seed, because it comes from the densities.` }],
  remember: [
    { tag: `Picture`, text: `One circle of fixed size for a concert crowd, a cafe and a park. A circle that links the park also links the crowd and the cafe.` },
    { tag: `Formula in words`, text: `Distance to the k-th neighbour is about <b>(k − 1) / (2 × density)</b> on a line and goes with <b>1 / √density</b> on a plane. Ten times the density means a tenth of the distance on a line.` },
    { tag: `Rule of thumb`, text: `If the sorted k-distance plot has no single sharp knee, the data may have several densities. Here the 5-distance stays under 0.12 for the dense 45% of the points and then climbs slowly through 0.24, 0.34 and 0.41. One eps will fail: try HDBSCAN.` },
    { tag: `Sanity check`, text: `Score with the noise points apart. If the score is high only when noise counts as one group, the method has thrown a whole group away.` },
    { tag: `Rule of thumb`, text: `HDBSCAN trades eps for min_cluster_size, a number you can read from the business ("a segment must have at least 100 customers"). Check a range of values: if the clusters change completely, do not trust them.` },
    { tag: `Link to code`, text: `<code>HDBSCAN(min_cluster_size=20, min_samples=10)</code>; labels -1 are noise, <code>probabilities_</code> says how strongly each point belongs.` }],
  mistakes: [
    { wrong: `"I will just tune eps until DBSCAN finds all three groups."`, right: `On these data no eps does. The best over a whole grid of eps values is an ARI of about 0.75, and 0.71 to 0.75 on the page's 20 random data sets.` },
    { wrong: `"An ARI of 0.78 means DBSCAN got 78% right."`, right: `With noise counted as one group, a clustering that calls the whole sparse group noise still scores 0.78. Scored apart it is 0.37. Always say how noise is scored and show the noise share next to the score.` },
    { wrong: `"HDBSCAN needs no settings."`, right: `It has min_cluster_size and min_samples. Sizes 5 to 15 work here, but with min_samples equal to 30 it loses a group on most data sets, and the <code>leaf</code> selection gives ARI 0.17 on seed 1.` },
    { wrong: `"A bigger min_samples fixes varying density."`, right: `It changes how thin a core point may be, but the best DBSCAN ARI stays at 0.73 for min_samples 2, 3, 5, 10 and 15. The problem is one eps, not one min_samples.` },
    { wrong: `"If DBSCAN works on the moons it works everywhere."`, right: `The moons have one density. Even there ARI is above 0.9 only for eps between 0.26 and 0.39. With groups of different density no eps works.` }],
  code: [
    {
      title: `One eps, five values: the score looks good only when noise counts as one group`,
      py: `import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

X, y = make_blobs(n_samples=[100, 100, 200], centers=[[0, 0], [0.8, 0], [6, 5]], cluster_std=[0.08, 0.12, 1.5], random_state=0)
for eps in (0.15, 0.25, 0.4, 0.6, 1.5):
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    apart = np.where(lab == -1, 10_000 + np.arange(len(lab)), lab)      # each noise point in a group of its own
    print(f"eps {eps:<4}: {lab.max() + 1} clusters, noise {(lab == -1).mean():.0%}, ARI noise as one group {adjusted_rand_score(y, lab):.2f}, noise apart {adjusted_rand_score(y, apart):.2f}")`,
      out: `eps 0.15: 2 clusters, noise 50%, ARI noise as one group 1.00, noise apart 0.38
eps 0.25: 8 clusters, noise 40%, ARI noise as one group 0.79, noise apart 0.39
eps 0.4 : 4 clusters, noise 25%, ARI noise as one group 0.41, noise apart 0.25
eps 0.6 : 4 clusters, noise 7%, ARI noise as one group 0.56, noise apart 0.55
eps 1.5 : 2 clusters, noise 0%, ARI noise as one group 0.74, noise apart 0.74`,
      walk: [
        [`make_blobs(n_samples=[100, 100, 200], centers=..., cluster_std=[0.08, 0.12, 1.5])`, `Three round groups with 100, 100 and 200 points. <code>cluster_std</code> is the spread of each: 0.08 (tight), 0.12 (medium) and 1.5 (sparse). The two dense groups are 0.8 apart. It returns the points <code>X</code> and the true group <code>y</code>.`],
        [`DBSCAN(eps=eps, min_samples=5).fit_predict(X)`, `Fits DBSCAN and returns the labels at once. -1 means noise.`],
        [`np.where(lab == -1, 10_000 + np.arange(len(lab)), lab)`, `Where the label is -1, put a new number that nobody else has (10,000 plus the row number); elsewhere keep the label. Every noise point is now a group of one.`],
        [`adjusted_rand_score(y, lab)`, `ARI against the true groups. Passed the raw labels it treats -1 as one big group, which flatters a clustering that throws a group away.`],
        [`eps 0.15`, `Half of the points are noise (the whole sparse group), yet the first score is 1.00. Scored apart it is 0.38.`],
        [`f"{eps:<4}"`, `Left-aligns eps in 4 characters so the columns line up.`]],
      tip: `No row reaches a good score on both: small eps loses the sparse group, large eps merges the two dense groups (0.74 at eps 1.5).`
    },
    {
      title: `HDBSCAN on the same points, and the effect of min_samples`,
      py: `import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

X, y = make_blobs(n_samples=[100, 100, 200], centers=[[0, 0], [0.8, 0], [6, 5]], cluster_std=[0.08, 0.12, 1.5], random_state=0)
apart = lambda lab: adjusted_rand_score(y, np.where(lab == -1, 10_000 + np.arange(len(lab)), lab))
scores = [apart(DBSCAN(eps=e, min_samples=5).fit_predict(X)) for e in np.arange(0.05, 2.0, 0.01)]
print("best DBSCAN ARI over", len(scores), "values of eps:", round(max(scores), 2))
for m in (3, 5, 10, 20):
    d = DBSCAN(eps=0.25, min_samples=m).fit_predict(X)
    h = HDBSCAN(min_cluster_size=20, min_samples=m, copy=True).fit_predict(X)
    print(f"min_samples {m:>2}: DBSCAN noise {(d == -1).mean():.0%}, HDBSCAN noise {(h == -1).mean():.0%}, HDBSCAN ARI {apart(h):.2f}")`,
      out: `best DBSCAN ARI over 195 values of eps: 0.75
min_samples  3: DBSCAN noise 28%, HDBSCAN noise 0%, HDBSCAN ARI 1.00
min_samples  5: DBSCAN noise 40%, HDBSCAN noise 0%, HDBSCAN ARI 1.00
min_samples 10: DBSCAN noise 50%, HDBSCAN noise 0%, HDBSCAN ARI 1.00
min_samples 20: DBSCAN noise 50%, HDBSCAN noise 0%, HDBSCAN ARI 1.00`,
      walk: [
        [`apart = lambda lab: ...`, `A one-line function: it turns every noise label into a label of its own and returns the ARI against <code>y</code>.`],
        [`np.arange(0.05, 2.0, 0.01)`, `195 values of eps from 0.05 up to 1.99. The list comprehension runs DBSCAN for each and keeps the score.`],
        [`max(scores)`, `The best DBSCAN can do with any eps on that grid: 0.75, not 1.00.`],
        [`HDBSCAN(min_cluster_size=20, min_samples=m, copy=True)`, `Scikit-learn 1.3 and later. <code>min_cluster_size</code> is the smallest cluster allowed, <code>min_samples</code> sets the core distance (the distance to the m-th point, itself the first). <code>copy=True</code> is the future default and silences a warning. There is no eps.`],
        [`.fit_predict(X)`, `Labels with -1 for noise, just like DBSCAN.`],
        [`DBSCAN noise vs HDBSCAN noise`, `Raising min_samples makes DBSCAN call more points noise (28% to 50%). HDBSCAN finds all three groups for every value, with no noise at all here.`]],
      tip: `Here HDBSCAN reaches 1.00 because there is no uniform noise in make_blobs. On the page, with 7% uniform noise, it reaches 0.90.`
    },
    {
      title: `Why: the distance to the 5th point goes with 1 / density`,
      py: `import numpy as np
from sklearn.neighbors import NearestNeighbors

rng = np.random.default_rng(0)
for rho in (20, 1):                                  # points per unit length on a long line
    x = rng.uniform(0, 5000 / rho, 5000).reshape(-1, 1)
    dist, _ = NearestNeighbors(n_neighbors=5).fit(x).kneighbors(x)   # column 4: the 5th point, itself the first
    print(f"density {rho:>2}: mean distance to the 5th point {dist[:, 4].mean():.3f}, formula (5 - 1) / (2 * density) = {4 / (2 * rho):.3f}")`,
      out: `density 20: mean distance to the 5th point 0.101, formula (5 - 1) / (2 * density) = 0.100
density  1: mean distance to the 5th point 2.006, formula (5 - 1) / (2 * density) = 2.000`,
      walk: [
        [`rng.uniform(0, 5000 / rho, 5000)`, `5000 random positions on a line whose length is chosen so that the density is rho points per unit length.`],
        [`.reshape(-1, 1)`, `scikit-learn wants a 2-D table: 5000 rows, 1 column. -1 means "work out this size".`],
        [`NearestNeighbors(n_neighbors=5).fit(x).kneighbors(x)`, `For every point, the distances to its 5 nearest points. The point itself is one of them, at distance 0, so column 0 is 0 and column 4 is the distance to the 5th point.`],
        [`dist[:, 4].mean()`, `The mean of column 4 over all points.`],
        [`4 / (2 * rho)`, `The formula <span class="eq">(k − 1) / (2ρ)</span> with k = 5: four other points, spread over two sides.`]],
      tip: `The dense line needs an eps of about 0.1 and the sparse line about 2.0: 20 times more, the ratio of the densities.`
    }],
  check: [
    { q: `Why can no single eps make DBSCAN find the tight, the medium and the sparse group on the page?`, options: [`An eps small enough to keep the dense groups apart is too small for the sparse group, and an eps big enough for the sparse group joins the dense groups`, `DBSCAN can only find two clusters at a time`, `min_samples was set too large`, `The groups overlap each other, so nobody could separate them`], answer: 0, why: `The dense groups are 0.32 apart and the sparse group needs about 0.54, so the two requirements on eps do not meet. The groups do not overlap, and min_samples 2 to 15 changes nothing.` },
    { q: `On a line with density 20 points per unit, how far is the 5th point (the point itself counted as the first) on average? Use <span class="eq">(k − 1) / (2ρ)</span>.`, options: [`0.10`, `0.25`, `0.40`, `0.05`], answer: 0, why: `(5 − 1) / (2 × 20) = 4 / 40 = 0.10. With density 1 the same formula gives 2.0, twenty times more.` },
    { q: `At eps 0.15 a DBSCAN run scores ARI 1.00 when noise counts as one group and 0.38 when noise is scored apart. What does it show?`, options: [`The clustering threw away a whole group as noise, and the first score hides it`, `The second score is wrong, because ARI never changes`, `The clustering found all three groups perfectly`, `Noise points should always be deleted before scoring`], answer: 0, why: `Half of the points were noise. Counting them as one group keeps the pairs inside the thrown-away group together, which looks like agreement. Scored apart, the lost group counts as an error.` }],
  teachback: { prompt: `In two sentences, explain why DBSCAN fails on a dense group next to a sparse group, and what HDBSCAN changes.`, model: `DBSCAN has one eps for every point, and the distance to the k-th neighbour is about ten times larger in a group that is ten times sparser (on a line), so the eps for the sparse group joins the dense groups and the eps for the dense groups makes the sparse group noise. HDBSCAN builds the tree of clusters for all distances at once and keeps the clusters that last longest, so each group can live at its own density.` },
  cheat: `One eps cannot serve groups of different density: the distance to the k-th neighbour is about (k − 1)/(2ρ) on a line, 1/√ρ on a plane. Best DBSCAN ARI here: 0.71 to 0.75. HDBSCAN keeps the clusters that last (0.89 to 0.94 for min_cluster_size 10) but also has settings. Score noise apart and show the noise share.`
};
