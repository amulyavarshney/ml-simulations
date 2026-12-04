// Lesson for clustering-density/dbscan-steps: core, border and noise points, eps and min_samples, the queue, chaining, and the scikit-learn call.
module.exports = {
  idea: `A point is <b>core</b> when at least <code>min_samples</code> points (itself included) lie within a distance <code>eps</code> of it. A cluster grows from a core point through other core points. A point reached but not core is <b>border</b>. A point nobody reaches is <b>noise</b>.`,
  why: `K-means puts every point into a round cluster, even a point that belongs nowhere, and you must choose K first. DBSCAN needs no K, follows any shape and says "noise" for lonely points. But eps and min_samples decide everything: a small eps turns a whole town into noise, and a large eps joins two cities into one cluster.`,
  analogy: `A crowd at a festival. A person counts as "in a crowd" if at least 3 people, counting themselves, are within arm's reach. A crowd spreads from person to person, but only through people who are themselves in a crowd. A person at the edge touches one crowded person, joins that crowd and cannot pull anyone else in. A person alone in the field belongs to no crowd.`,
  vocab: [
    [`eps`, `The radius of the circle around a point. A point is a neighbour when its distance is <b>at most</b> eps (equal counts). In scikit-learn: <code>eps</code>.`],
    [`min_samples`, `How many points the circle must hold for the centre to count as crowded. The centre <b>counts itself</b>. In scikit-learn: <code>min_samples</code>.`],
    [`Core point`, `A point with at least min_samples points within eps, itself included. Only core points start clusters and spread them.`],
    [`Border point`, `A point that is not core but lies within eps of a core point. It belongs to that cluster and spreads nothing.`],
    [`Noise point`, `A point that is neither core nor within eps of a core point. Its label is <code>-1</code>.`],
    [`Queue`, `The waiting list of points that a cluster still has to look at. Core points put their neighbours in it, border points add nothing.`],
    [`Chaining`, `Two groups joined into one cluster by a thin line of core points between them.`],
    [`labels_`, `The scikit-learn result: one number per point. 0, 1, 2 ... are clusters and -1 is noise. <code>core_sample_indices_</code> lists the core points.`]],
  steps: [
    { h: `The problem K-means leaves`, p: `K-means forces every point into one of K round groups. A customer who looks like nobody still gets a cluster, and a long curved group is cut into pieces. A better question is: <b>where are the crowded places?</b> A cluster is a crowd. A point alone in a sparse area is not part of any crowd, so it should be called noise.` },
    { h: `Two numbers define "crowded"`, p: `Draw a circle of radius <b>eps</b> around a point. The points inside, the point itself included, are its neighbours. If there are at least <b>min_samples</b> of them, the area is crowded. On the page, A (1, 1) has B (2, 1) and C (1, 2) at distance 1, so with eps = 1.1 it has 3 neighbours counting itself.` },
    { h: `Three kinds of point`, p: `<b>Core</b>: its circle holds at least min_samples points. <b>Border</b>: its circle is too empty, but it lies inside the circle of a core point. <b>Noise</b>: neither. With eps = 1.1 and min_samples = 3, E (3, 2) has only itself and D (2, 2): 2 points, so it is not core. D has 4 points and is core, and E is inside D's circle, so E is border.` },
    { h: `The algorithm is a queue`, p: `Take the first point not yet visited and count its neighbours. Not core: mark it noise for now. Core: start a cluster and put its neighbours in a queue. Take points from the queue one at a time: each joins the cluster, and if it is core its own neighbours join the queue too. When the queue is empty, the cluster is complete. Press <b>Step</b> on the page to watch this.` },
    { h: `Border points do not spread`, p: `A border point joins the cluster but its neighbours are not queued. Set min_samples to 4 with eps 1.1. Only D is core. A has B and C within 1.1, yet B and C are border points, not core, so nothing passes the cluster on to A. <b>A is noise.</b> Touching a cluster is not enough: you must touch a <b>core</b> point.` },
    { h: `Order changes only the border points`, p: `Which points are core, and which groups the core points form, do not depend on the order of the rows. The cluster <i>numbers</i> do. A border point that touches core points of two clusters joins the first cluster that reaches it, so reversing the rows can move it. Try the 7-point data set and the tick box <i>Visit the points in reverse order</i>.` },
    { h: `Chaining: one bridge joins two groups`, p: `With eps = 2.0 the 12 points give two clusters. With eps = 2.3 the point K (5, 3) has E, F and I at distance 2.236, so K has 4 neighbours and becomes core. K links the left group to the right group and everything becomes <b>one cluster</b>. A small change of eps changed the answer completely. The next page, the k-distance plot, is about choosing eps.` },
    { h: `The scikit-learn call`, p: `<code>DBSCAN(eps=1.1, min_samples=3).fit(X)</code> gives <code>labels_</code> (cluster number or -1 for noise) and <code>core_sample_indices_</code> (the rows that are core). Border points are the rows with a label of 0 or more that are not in that list. There is no <code>predict</code>: DBSCAN labels the points it was given.` }],
  example: {
    title: `twelve points, eps = 1.1, min_samples = 3`,
    setup: `Twelve points: A(1,1) B(2,1) C(1,2) D(2,2) E(3,2) F(6,1) G(7,1) H(8,1) I(4,5) J(9,5) K(5,3) L(1,6). For each point count the points within 1.1 (itself included). Distances: 1 between points one step apart, 1.41 on a diagonal, which is more than 1.1. Every number below is what the page shows.`,
    table: { head: [`Point`, `Within 1.1 (itself included)`, `Count`, `At least 3?`, `Role`], rows: [
      [`A`, `A, B, C`, `3`, `yes`, `core`],
      [`B`, `A, B, D`, `3`, `yes`, `core`],
      [`C`, `A, C, D`, `3`, `yes`, `core`],
      [`D`, `B, C, D, E`, `4`, `yes`, `core`],
      [`E`, `D, E`, `2`, `no`, `border (D is core)`],
      [`F`, `F, G`, `2`, `no`, `border (G is core)`],
      [`G`, `F, G, H`, `3`, `yes`, `core`],
      [`H`, `G, H`, `2`, `no`, `border (G is core)`],
      [`I, J, K, L`, `only themselves`, `1`, `no`, `noise`]] },
    walk: [
      `Step 1. The first point is A. Its count is 3, which is at least 3, so A is core and starts <b>cluster 0</b>. Its neighbours B and C go into the queue.`,
      `Steps 2 and 3. B (count 3) and C (count 3) are core and join cluster 0. B puts D in the queue. C has nothing new to add.`,
      `Step 4. D (count 4) is core and joins. It puts E in the queue.`,
      `Step 5. E has count 2, so it is <b>border</b>. It joins cluster 0 because core D reached it, but its neighbours are <b>not</b> queued. Step 6: the queue is empty and cluster 0 is complete with 5 points (4 core, 1 border).`,
      `Step 7. The next unvisited point is F. Count 2: not core, marked <b>noise for now</b>. Step 8: G has count 3, so it starts <b>cluster 1</b> and queues F and H. Step 9: F was marked noise, but core G reaches it, so it joins as border. Step 10: H joins as border. Step 11: cluster 1 is complete with 3 points (1 core, 2 border).`,
      `Steps 12 to 15. I, J, K and L each have count 1 (only themselves). No cluster can reach them: <b>noise</b>. The replay has 15 steps.`],
    result: `<b>5 core</b> (A B C D G), <b>3 border</b> (E F H), <b>4 noise</b> (I J K L), <b>2 clusters</b>: {A B C D E} and {F G H}. The page shows 5, 3, 4 (33.3%) and 2 under <i>Result for these settings</i>. scikit-learn gives the same sets (see the first code snippet).` },
  read: [
    [`Filled marker`, `A <b>core</b> point. Its colour and shape tell the cluster.`],
    [`Ring (empty marker with a coloured edge)`, `A <b>border</b> point: it belongs to the cluster of that colour but it is not core.`],
    [`Grey cross`, `<b>Noise</b>. In a replay it also marks a point that is noise <i>for now</i>.`],
    [`Small grey ring, "not visited yet"`, `During a replay: DBSCAN has not looked at this point yet.`],
    [`Dashed ring, "waiting in the queue"`, `During a replay: the point is in the queue of the cluster being built.`],
    [`Dashed circle and thin lines`, `The circle has radius <b>eps</b> around the point in focus (the point with the heavy black ring). The lines go to every point inside, itself aside.`],
    [`Data`, `The 12 points, a 7-point set built to show a border point shared by two clusters, and two sets of 300 toy points with 5% uniform noise.`],
    [`eps (radius of the circle) and min_samples (the point counts itself)`, `The two settings. They have their own ranges for each data set: eps 0.5 to 4 for the small sets, 0.1 to 1.2 for the toy points.`],
    [`The six runs from the notes`, `Six eps and min_samples pairs on the 12 points, so you can reproduce the class examples with one choice.`],
    [`Result for these settings`, `The counts of core, border and noise points, the number of clusters and how many steps a replay has. They show a dash until you step or press <i>Show final result</i>, so your prediction is not given away.`],
    [`Step ▶, ◀ Back, ▶ Play, Show final result, Start over, Steps replayed`, `The replay controls. One step is one point being looked at. The sentence under the plot says what happened, and the list under <i>Replay the algorithm</i> keeps the earlier steps.`],
    [`Table "Every point"`, `The count of neighbours within eps (itself included) for each point, who they are, and the point's role and cluster at this moment of the replay.`]],
  experiments: [
    { do: `Read the Predict box and press <i>Border</i>.`, see: `The page shows the first run of the notes with E selected. <b>Result for these settings</b> reads: Points 12, Core points 5, Border points 3, Noise points 4 (33.3%), Clusters 2, Steps in the replay 15. The box <i>Selected point</i> says E has 2 points within 1.1, which is fewer than 3, so E is not core, but core D is within 1.1, so E is a border point of cluster 0.`, why: `Core means "at least min_samples points in my own circle", border means "not core, but inside a core point's circle". E fails the first test and passes the second.` },
    { do: `Press <i>Start over</i>, then press <i>Step ▶</i> six times and read the sentence under the plot each time.`, see: `Step 1: A has 3 points within 1.1, so it is core and starts cluster 0, with B and C in the queue. Step 4: D has 4 points and queues E. Step 5: E has 2 points, so it is border and "its neighbours are not added to the queue". Step 6: "cluster 0 is complete: 5 points (4 core, 1 border)". Keep pressing: step 7 puts F aside as noise for now, step 8 starts cluster 1 at G, step 9 turns F into a border point of cluster 1, and steps 12 to 15 mark I, J, K and L as noise.`, why: `A cluster grows only through core points. A border point is the end of the road: it joins, but it does not queue its neighbours. A point first marked noise can still be claimed later, which is why the log says "for now".` },
    { do: `Under <i>The six runs from the notes</i> choose <i>Run 3: eps 2.0, min_samples 3</i>, then <i>Run 4: eps 2.3, min_samples 3</i>.`, see: `Run 3: Core points 8, Border points 0, Noise points 4 (33.3%), Clusters 2. Run 4: Core points 9, Border points 1, Noise points 2 (16.7%), Clusters 1. The note under the plot says K (5, 3) became core and linked the two groups.`, why: `At eps 2.3 the point K reaches E, F and I (each 2.236 away), so it has 4 points and becomes core. One core point in the gap is enough to connect two crowds. This is chaining.` },
    { do: `Choose <i>Run 5: eps 1.1, min_samples 4</i>. Then click the slider <i>Point (or click one on the plot)</i> and press <code>Home</code> to select A.`, see: `Core points 1, Border points 3, Noise points 8 (66.7%), Clusters 1. The box <i>Selected point</i> says A has 3 points within 1.1, which is fewer than 4, and that B and C are within 1.1 but none of them is core, so A is noise.`, why: `Only D is core. B, C and E are border points, and a border point cannot pass the cluster on. A touches border points only, so no core point reaches it.` },
    { do: `Choose the data set <i>7 points: one border point between two clusters</i>. Press <i>Step ▶</i> eight times, then <i>Show final result</i> and click D in the table. Next tick <i>Visit the points in reverse order</i> and click D again.`, see: `Result: Core points 2 (B and E), Border points 5, Noise points 0, Clusters 2, 11 steps. Step 8 says D "already belongs to cluster 0, which reached it first": D sits with A, B and C. With the tick box on, there are 13 steps and D sits with E, F and G, in cluster 0.`, why: `D is within 1.0 of both core points B and E but has only 3 points in its own circle, so it is border for both clusters and goes to the one that reaches it first. Core points and the two groups of core points did not change, only the order did.` },
    { do: `Choose <i>300 toy points: two moons + 5% noise</i> (as first loaded, before any <i>New toy points</i>) with min_samples 5. Click the eps slider and press <code>Home</code> (eps 0.10), then <code>→</code> to reach 0.15, 0.30 and 0.50.`, see: `eps 0.10: Core 32, Border 37, Noise 231 (77.0%), 12 clusters. eps 0.15: 127, 76, 97 (32.3%), 21 clusters. eps 0.30: 282, 6, 12 (4.0%), 2 clusters. eps 0.50: 293, 0, 7 (2.3%), 1 cluster. After <i>New toy points</i> the numbers change a little: at eps 0.30 you typically see 2 or 3 clusters and 1% to 4% noise.`, why: `A small eps leaves every circle nearly empty, so most points are noise and the moons break into pieces. A moderate eps follows each moon. A large eps lets the thin gap between the moons fill up and the two moons become one cluster.` }],
  remember: [
    { tag: `Picture`, text: `A festival crowd. <b>Core</b> = in the middle of a crowd. <b>Border</b> = at the edge, touching one person in the middle. <b>Noise</b> = alone in the field.` },
    { tag: `Rule of thumb`, text: `<b>Count yourself.</b> min_samples includes the point itself, so min_samples 3 means "me and two others". A point with no neighbour has count 1.` },
    { tag: `Sanity check`, text: `Core + border + noise = all points. In scikit-learn, noise is <code>(labels_ == -1).sum()</code> and core is <code>len(core_sample_indices_)</code>. If border comes out negative, you counted noise or core wrongly.` },
    { tag: `Trick`, text: `To classify one point by hand: (1) count the points within eps, itself included; (2) if the count is at least min_samples, core; (3) else look at the neighbours: is any of them core? Yes: border. No: noise.` },
    { tag: `Rule of thumb`, text: `Raise <b>min_samples</b> when the data are noisy (fewer points become core). Lower <b>eps</b> to split groups, raise it to join them. Change one at a time.` },
    { tag: `Link to code`, text: `<code>db.labels_</code> has the clusters and -1, <code>db.core_sample_indices_</code> the core rows. Border = clustered and not core.` }],
  mistakes: [
    { wrong: `"min_samples counts the other points."`, right: `It counts the point <b>itself</b>. With min_samples 3 a point needs 2 neighbours besides itself.` },
    { wrong: `"A point next to a cluster is in the cluster."`, right: `Only if it is within eps of a <b>core</b> point. A touches B and C at min_samples 4, but both are border points, so A is noise.` },
    { wrong: `"Noise points are outliers or errors."`, right: `Noise only means "not dense enough for these eps and min_samples". Raise eps and the same points join a cluster. Check noise points before you throw them away.` },
    { wrong: `"DBSCAN has no settings to tune because it has no K."`, right: `It has two, eps and min_samples, and the answer is very sensitive to eps: 2.0 gives two clusters on the 12 points and 2.3 gives one.` },
    { wrong: `"Every point has a fixed cluster, whatever the row order."`, right: `Core points and the groups they form do not change with the order. A border point that touches two clusters goes to the first one that reaches it, so the order can move it.` }],
  code: [
    {
      title: `Fit DBSCAN on the 12 points and split core, border and noise`,
      py: `import numpy as np\nfrom sklearn.cluster import DBSCAN\n\nnames = np.array(list("ABCDEFGHIJKL"))\nX = np.array([[1, 1], [2, 1], [1, 2], [2, 2], [3, 2], [6, 1], [7, 1], [8, 1], [4, 5], [9, 5], [5, 3], [1, 6]])\ndb = DBSCAN(eps=1.1, min_samples=3).fit(X)\nis_core = np.zeros(12, dtype=bool)\nis_core[db.core_sample_indices_] = True\nprint("labels:", db.labels_)\nprint("core:  ", "".join(names[is_core]))\nprint("border:", "".join(names[(db.labels_ >= 0) & ~is_core]))\nprint("noise: ", "".join(names[db.labels_ == -1]))`,
      out: `labels: [ 0  0  0  0  0  1  1  1 -1 -1 -1 -1]\ncore:   ABCDG\nborder: EFH\nnoise:  IJKL`,
      walk: [
        [`DBSCAN(eps=1.1, min_samples=3)`, `Builds the model with the two settings. Nothing is computed yet. There is no <code>n_clusters</code>: DBSCAN finds the number itself.`],
        [`.fit(X)`, `Runs the algorithm on the 12 rows (one row per point, two columns). It returns the model, so you can chain <code>.labels_</code>.`],
        [`db.labels_`, `One number per row: cluster 0, 1, ... or <b>-1 for noise</b>. The trailing underscore marks a result of fitting.`],
        [`db.core_sample_indices_`, `The row numbers of the core points: 0 1 2 3 6, that is A B C D G. scikit-learn does not list border points, so you derive them.`],
        [`is_core[...] = True`, `Makes a True or False for every row. <code>np.zeros(12, dtype=bool)</code> starts all False, and the core rows are switched on.`],
        [`(db.labels_ >= 0) & ~is_core`, `Border means: in a cluster (label 0 or more) <b>and</b> not core. <code>~</code> flips True and False, <code>&</code> means "and" for arrays.`]],
      tip: `The same sets as the page: core A B C D G, border E F H, noise I J K L.`
    },
    {
      title: `The six runs of the page: only eps and min_samples change`,
      py: `import numpy as np\nfrom sklearn.cluster import DBSCAN\n\nX = np.array([[1, 1], [2, 1], [1, 2], [2, 2], [3, 2], [6, 1], [7, 1], [8, 1], [4, 5], [9, 5], [5, 3], [1, 6]])\nfor eps, ms in [(1.1, 3), (1.5, 3), (2.0, 3), (2.3, 3), (1.1, 4), (1.1, 2)]:\n    db = DBSCAN(eps=eps, min_samples=ms).fit(X)\n    n_core = len(db.core_sample_indices_)\n    n_noise = int((db.labels_ == -1).sum())\n    print(f"eps={eps} min_samples={ms}: clusters={db.labels_.max() + 1} core={n_core} border={12 - n_core - n_noise} noise={n_noise}")`,
      out: `eps=1.1 min_samples=3: clusters=2 core=5 border=3 noise=4\neps=1.5 min_samples=3: clusters=2 core=6 border=2 noise=4\neps=2.0 min_samples=3: clusters=2 core=8 border=0 noise=4\neps=2.3 min_samples=3: clusters=1 core=9 border=1 noise=2\neps=1.1 min_samples=4: clusters=1 core=1 border=3 noise=8\neps=1.1 min_samples=2: clusters=2 core=8 border=0 noise=4`,
      walk: [
        [`for eps, ms in [(1.1, 3), ...]`, `Loops over six pairs of settings, each pair unpacked into two names. These are the six runs of the notes and of the page.`],
        [`db.labels_.max() + 1`, `Cluster numbers start at 0, so the largest label plus 1 is the number of clusters. Noise (-1) does not count. If everything is noise, the max is -1 and the result is 0.`],
        [`(db.labels_ == -1).sum()`, `True for each noise point; <code>.sum()</code> counts the Trues. <code>int(...)</code> turns the numpy number into a plain integer for printing.`],
        [`12 - n_core - n_noise`, `Every point is core, border or noise, so border is what remains.`],
        [`f"eps={eps} ..."`, `An f-string: the names in braces are replaced by their values.`]],
      tip: `Run 4 (eps 2.3) has one cluster and run 3 (eps 2.0) has two: this is chaining. Run 5 has 8 noise points because min_samples 4 is hard to reach.`
    },
    {
      title: `Reverse the rows: only a border point can change cluster`,
      py: `import numpy as np\nfrom sklearn.cluster import DBSCAN\n\npts = {"A": (0, 0), "B": (1, 0), "C": (0.5, 0.75), "D": (2, 0), "E": (3, 0), "F": (3.5, 0.75), "G": (4, 0)}\nfor order in ("ABCDEFG", "GFEDCBA"):\n    X = np.array([pts[c] for c in order])\n    labels = DBSCAN(eps=1.0, min_samples=4).fit(X).labels_\n    first = "".join(sorted(c for c, l in zip(order, labels) if l == 0))\n    print(order, "-> cluster 0 is", first, "| D is in cluster", labels[order.index("D")])`,
      out: `ABCDEFG -> cluster 0 is ABCD | D is in cluster 0\nGFEDCBA -> cluster 0 is DEFG | D is in cluster 0`,
      walk: [
        [`pts = {"A": (0, 0), ...}`, `A dictionary from a point's name to its coordinates: the 7-point data set of the page. B and E are core, and D lies between them.`],
        [`for order in ("ABCDEFG", "GFEDCBA")`, `The same points, first in the original row order, then reversed. A string can be looped over letter by letter.`],
        [`np.array([pts[c] for c in order])`, `Builds the table of rows in that order. DBSCAN reads the rows from the first to the last.`],
        [`zip(order, labels)`, `Pairs each letter with its label, so you can see which letters have label 0.`],
        [`labels[order.index("D")]`, `<code>order.index("D")</code> finds where D sits in this row order, and then its label is read.`]],
      tip: `D has label 0 both times, but cluster 0 is a different group each time: D joins whichever core point reaches it first. Core points never move between groups.`
    }],
  check: [
    { q: `A point P is not core, but it is within eps of a core point Q. What is P?`, options: [`A border point of Q's cluster`, `A noise point, because it is not core`, `A core point, because Q is core`, `A new cluster of its own`], answer: 0, why: `Not core and within eps of a core point means border: it joins Q's cluster but cannot spread it. Noise needs <i>no</i> core point within eps.` },
    { q: `Five points on a line at 0, 1, 2, 3 and 10, with eps = 1.0 and min_samples = 3. How many border points are there?`, options: [`2`, `0`, `1`, `4`], answer: 0, why: `Within 1.0 (itself included): the point 0 has {0, 1}, 1 has {0, 1, 2}, 2 has {1, 2, 3}, 3 has {2, 3}, and 10 has only itself. Core points are 1 and 2 (count 3). The points 0 and 3 have count 2 but touch a core point, so they are border. The point 10 is noise.` },
    { q: `On the 12 points, eps stays 1.1 and you raise min_samples from 3 to 4. What happens to point A?`, options: [`A becomes noise, because B and C are no longer core`, `A becomes core, because 4 is a bigger number`, `A stays in cluster 0, because it touches B and C`, `A joins cluster 1`], answer: 0, why: `A has 3 points within 1.1, below 4, so it is not core. B and C also have only 3 points, so they are not core either. Only D is core, and D is more than 1.1 from A. No core point reaches A: noise.` }],
  teachback: { prompt: `In two sentences, explain to a friend the difference between a core, a border and a noise point, and why a point that touches a cluster can still be noise.`, model: `A core point has at least min_samples points (itself included) within eps, a border point is not core but lies within eps of a core point, and a noise point is neither. A cluster only spreads through core points, so a point that touches only border points, like A when min_samples is 4, has no core point reaching it and stays noise.` },
  cheat: `DBSCAN(eps, min_samples). Core: at least min_samples points within eps, itself included. Border: not core, within eps of a core point; joins the cluster, spreads nothing. Noise: neither, label -1. Clusters grow through core points via a queue. Small eps: noise and fragments. Large eps: chaining. Border points can depend on the row order.`
};
