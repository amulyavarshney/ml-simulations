// Lesson for anomaly/lof-steps: the Local Outlier Factor by hand on the eight points of the class (a teaching toy), step by step, and what scikit-learn does with ties.
module.exports = {
  idea: `The <b>Local Outlier Factor</b> (LOF) asks: is this point much less crowded than its own neighbours? It divides the neighbours' density by the point's own density. About 1 means ordinary, much more than 1 means outlier.`,
  why: `A rule such as "flag any point more than 5 away from its nearest point" treats every region alike. On the eight points E and G are both 5 from their nearest point, but E sits next to a tightly packed group and G lies in a loose group where 5 is normal. A global rule flags both or neither. LOF compares each point with its own surroundings.`,
  analogy: `Houses on a map. A house 5 km from its nearest neighbour is odd in a crowded town where houses are 1 km apart, and ordinary in desert villages where houses are 8 to 10 km apart. You judge a house not by its raw distance, but by its distance compared with how spread out its neighbours are. That comparison is the LOF.`,
  vocab: [
    [`k`, `How many nearest neighbours each point looks at. The page offers k = 2 and k = 3. In scikit-learn it is <code>n_neighbors</code>.`],
    [`k-distance`, `The distance from a point to its k-th nearest other point: sort the distances and take number k. For E with k = 2 it is 6.`],
    [`Neighbours N<sub>k</sub>`, `Every point at most k-distance away. Usually exactly k points. A distance tie can add more.`],
    [`Reachability distance`, `<span class="eq">reach-dist(p, o) = max(k-distance(o), d(p, o))</span>: the distance from p to its neighbour o, but never less than o's own k-distance.`],
    [`lrd`, `Local reachability density: <span class="eq">1 / (mean reach-dist from p to its neighbours)</span>. It is big when the neighbours are close.`],
    [`LOF`, `The mean of <span class="eq">lrd(o) / lrd(p)</span> over the neighbours o. About 1: as dense as the neighbours. Much more than 1: much sparser, an outlier.`],
    [`Distance tie`, `Two points at the same distance, so the k-th and the next nearest point are equal. The textbook keeps all of them as neighbours. scikit-learn keeps exactly k.`],
    [`negative_outlier_factor_`, `What scikit-learn stores: minus the LOF. More negative means more outlying. Use <code>-model.negative_outlier_factor_</code> to get the LOF back.`]],
  steps: [
    { h: `Start with the puzzle`, p: `Look at the page. E is 5 from D. G is 5 from F and 5 from H. If "5 away" were the test, E and G would look equally odd. But E is next to a group of points packed 1 apart, and G lives in a loose group. The real question is not "how far?" but "how far compared with what is normal around here?" LOF answers it in five small steps.` },
    { h: `Step 1, k-distance: how far is my k-th neighbour?`, p: `Sort the distances from the point to all the others and take number k. For E and k = 2: D is 5 away and C is 6, so k-distance(E) = 6. A point in a packed group has a small k-distance (B: 1). A point in a loose group has a big one (H: 10). It is a first, rough measure of local spacing.` },
    { h: `Step 2, neighbours N<sub>k</sub>`, p: `N<sub>k</sub>(p) is every point whose distance to p is at most k-distance(p). For E: D and C. Usually that is exactly k points. If two points tie at the k-th distance, N<sub>k</sub> has more than k members, and the textbook definition keeps them all. Drag E to 9 on the page to see this happen to D.` },
    { h: `Step 3, reachability distance: do not look closer than your neighbour does`, p: `<span class="eq">reach-dist(p, o) = max(k-distance(o), d(p, o))</span>. From G to F the distance is 5, but F's own k-distance is 8, so the reach-dist is 8. The max keeps a point from counting as very dense just because it sits close to a neighbour whose own surroundings are loose. From E to D: max(2, 5) = 5, the plain distance.` },
    { h: `Step 4, lrd: turn distances into a density`, p: `Average the reach-dists from p to its neighbours and take the inverse: <span class="eq">lrd(p) = 1 / mean</span>. For E: (5 + 6) / 2 = 5.5, so lrd = 0.1818. For B: (2 + 1) / 2 = 1.5, so lrd = 0.6667. Short distances give a big density. The number only has meaning next to the lrd of the neighbours, which is what the next step does.` },
    { h: `Step 5, LOF: compare with the neighbours`, p: `<span class="eq">LOF(p) = mean over neighbours o of lrd(o) / lrd(p)</span>. For E both neighbours have lrd 0.6667 and E has 0.1818, so LOF = 3.667. For G: F has 0.1538, H has 0.1333 and G has 0.1111, so the ratios are 1.3846 and 1.2000, and LOF = 1.292. A ratio above 1 means the neighbours are denser than p.` },
    { h: `Reading the number`, p: `About 1 means as dense as the neighbours: A to D read exactly 1.000. Below 1 means denser than the neighbours, like the middle of a row. Well above 1 means much sparser: E, 3.667. There is no magic cut-off such as 1.5. LOF gives a ranking, and you decide how many of the top points a person can inspect.` },
    { h: `Limits: k and ties`, p: `k changes every number: with k = 3, E falls from 3.667 to 2.357 and F and H rise above 1. Distance ties are the second catch. The textbook keeps every tied point as a neighbour, scikit-learn keeps exactly k, so the two differ when a tie lands at the k-th place. The eight points are a teaching toy. A real table with duplicate rows has ties, so use scikit-learn's numbers for real work.` }],
  example: {
    title: `the eight points with k = 2, E and G by hand`,
    setup: `Eight points on a number line, A to H at 4, 5, 6, 7, 12, 20, 25 and 30 (a teaching toy, not data). Take k = 2. Every number below is what the page shows.`,
    table: { head: [`Point`, `Position`, `k-distance`, `N₂`, `Mean reach-dist`, `lrd`, `LOF`], rows: [
      [`A`, `4`, `2`, `B, C`, `1.5`, `0.6667`, `1.000`],
      [`B`, `5`, `1`, `A, C`, `1.5`, `0.6667`, `1.000`],
      [`C`, `6`, `1`, `B, D`, `1.5`, `0.6667`, `1.000`],
      [`D`, `7`, `2`, `C, B`, `1.5`, `0.6667`, `1.000`],
      [`E`, `12`, `6`, `D, C`, `5.5`, `0.1818`, `3.667`],
      [`F`, `20`, `8`, `G, E`, `6.5`, `0.1538`, `0.952`],
      [`G`, `25`, `5`, `F, H`, `9`, `0.1111`, `1.292`],
      [`H`, `30`, `10`, `G, F`, `7.5`, `0.1333`, `0.994`]] },
    walk: [
      `<b>E at 12.</b> Distances: D 5, C 6, B 7, A 8, F 8, G 13, H 18. The 2nd nearest is C, so k-distance(E) = 6 and N₂(E) = {D, C}.`,
      `Reach-dists from E: to D, max(k-distance(D) = 2, 5) = 5. To C, max(1, 6) = 6. The mean is 5.5, so lrd(E) = 1 / 5.5 = 0.1818.`,
      `E's neighbours are packed: D and C both have lrd 0.6667. LOF(E) = mean(0.6667 / 0.1818, 0.6667 / 0.1818) = <b>3.667</b>.`,
      `<b>G at 25.</b> Distances: F 5, H 5, E 13, D 18 and so on. So k-distance(G) = 5 and N₂(G) = {F, H}. Both are 5 away: G is as close to its neighbours as E is to D.`,
      `Reach-dists from G: to F, max(k-distance(F) = 8, 5) = 8. To H, max(10, 5) = 10. The 5 was replaced by 8 and 10, because F and H are spread out themselves. The mean is 9, so lrd(G) = 0.1111.`,
      `lrd(F) = 0.1538 (its reach-dists are 5 and 8) and lrd(H) = 0.1333 (5 and 10). Ratios: 0.1538 / 0.1111 = 1.385 and 0.1333 / 0.1111 = 1.200. LOF(G) = <b>1.292</b>.`],
    result: `LOF(E) = 3.667 and LOF(G) = 1.292, although both are 5 from their nearest point. The order from highest to lowest is E, G, A, B, C, D (all 1.000), H (0.994), F (0.952). scikit-learn gives the same numbers (first code snippet).` },
  read: [
    [`Orange diamond and blue circles`, `The selected point (orange diamond) and the other seven points. Letters A to H sit above the points.`],
    [`Numbers under the points`, `The quantity of the step you have reached: k-distance, number of neighbours, mean reach-dist, lrd or LOF. The caption at the top left of the plot names it. Close points get staggered rows so the numbers do not overlap.`],
    [`Shaded band and the "k-distance" bracket (steps 1 and 2)`, `The band covers everything within the k-distance of the selected point. The bracket shows the k-distance itself.`],
    [`Rings`, `The neighbours N<sub>k</sub> of the selected point, from step 2 on.`],
    [`Orange brackets in step 3`, `One per neighbour, with the label "D: max(2, 5) = 5". The solid part is the distance, a dashed part (when there is one) is the stretch up to the neighbour's own k-distance.`],
    [`Start over, Next step, 1 k-distance ... 5 LOF`, `The step buttons. The table and the readouts show a dash for steps you have not reached. The page opens at step 5.`],
    [`k (how many neighbours)`, `k = 2 is the by-hand case of the class. k = 3 changes every number.`],
    [`Selected point and Position of the selected point`, `Pick a point (or click it on the plot) and move it along the line. Positions are whole numbers from 0 to 36, so you can redo the arithmetic by hand.`],
    [`The selected point (readouts)`, `Its k-distance, neighbours, mean reach-dist, lrd and LOF, then the highest LOF in the data and the order from highest to lowest.`],
    [`The note under the plot`, `"No distance ties" means the numbers equal scikit-learn's. "Distance tie" names the point that has more than k neighbours.`],
    [`Compare two points`, `Two points side by side, with the neighbours' average lrd. It opens on E and G.`],
    [`Every point (table)`, `All eight rows. Click a row to select the point. "(tie)" marks a neighbour list with more than k members.`]],
  experiments: [
    { do: `Leave the page as it opens (k = 2, E selected, step 5 LOF). Click G on the plot, then click E.`, see: `G: k-distance 5, neighbours F, H, mean reach-dist 9, lrd 0.1111, LOF 1.292. E: k-distance 6, neighbours D, C, mean reach-dist 5.5, lrd 0.1818, LOF 3.667. The card <i>Compare two points</i> (E with G) says both are 5 from their nearest point.`, why: `The nearest-point distance is the same, but G's neighbours F and H have k-distances of 8 and 10 (spread out), while E's neighbours D and C have 2 and 1 (packed). LOF divides by the neighbours' own spacing.` },
    { do: `With E selected, press <i>Start over</i>, then press <i>Next step ▶</i> five times. Read the arithmetic line that appears each time.`, see: `One column of the table fills per step: k-distance 6, neighbours D and C, mean reach-dist 5.5, lrd 0.1818, LOF 3.667. In step 1 a band covers 6 to 18 on the line (everything within 6 of E). In step 3 two brackets read "C: max(1, 6) = 6" and "D: max(2, 5) = 5".`, why: `Each step uses only the result of the one before it: k-distance, then neighbours, then reach-dists, then lrd, then LOF.` },
    { do: `Press <i>k = 3</i> under <i>k (how many neighbours)</i>.`, see: `E 2.357, F 1.356, G 1.443, H 1.443, B and C 1.095, A and D 0.917. The readout <i>Order, highest first</i> reads E, G, H, F, B, C, A, D. E is still first, but its LOF fell from 3.667.`, why: `With k = 3 every point must reach one neighbour further, so all the k-distances and densities change. The ranking has E on top in both cases, but the other values move, so k is a choice you must make.` },
    { do: `Press <i>Reset the eight points</i>, set k = 2 and select E. Drag E to the left, or set <i>Position of the selected point</i> to 11, then 10, then 9, then 8.`, see: `LOF(E) reads 3.000 at 11, 2.333 at 10, 1.458 at 9 and 1.250 at 8. At 11 and 8 the note says "No distance ties". At 10 it says F has 3 neighbours (E and H are both 10 away), and at 9 it says D has 3 neighbours. At 8 the readout <i>Highest LOF in the data</i> is G (1.333).`, why: `E gets closer to the dense group, so its neighbours' density and its own come closer together and the ratio falls towards 1. At 8 the five points 4, 5, 6, 7, 8 are evenly spaced.` },
    { do: `Set E to 9 and read the note under the plot and the row D in the table.`, see: `The note says: D has 3 neighbours, not k = 2: B and E are both 2 away. The table shows "C, B, E (tie)" for D. The page gives LOF(E) = 1.458 and LOF(D) = 1.156. scikit-learn (third code snippet) gives LOF(E) = 1.667.`, why: `B and E are tied at distance 2 from D. The textbook keeps both, scikit-learn keeps only one of them, so D's k-distance is the same but its neighbour list, its lrd and the LOF of the points around it differ.` },
    { do: `Press <i>Reset the eight points</i>, select H, and move it from 30 to 36.`, see: `LOF(H) rises only from 0.994 to 1.273 (k = 2), and E stays at 3.667. H is now 11 from G, much further than E is from D.`, why: `H lies in the loose group, where large gaps are normal. Its neighbours G and F are far apart too, so H is not much sparser than they are. A distance rule would call H the biggest outlier. LOF does not.` }],
  remember: [
    { tag: `Picture`, text: `Town and desert. A gap of 5 is huge in a town of 1 km streets and small in a desert of 8 km gaps. LOF is the gap divided by what is normal next door.` },
    { tag: `Formula in words`, text: `<b>LOF = (average density of my neighbours) / (my density).</b> About 1 means equal, more than 1 means I am sparser than they are.` },
    { tag: `Trick`, text: `To redo a point by hand, write five numbers in order: k-distance, neighbours, reach-dists, lrd, LOF. Each one uses the line before.` },
    { tag: `Rule of thumb`, text: `About 1 is ordinary, well above 1 is an outlier, below 1 is more crowded than the neighbours. There is no fixed cut-off: rank the points and read the top.` },
    { tag: `Sanity check`, text: `In a row of evenly spaced points the ends read slightly above 1 and the middle below 1. On the page set E to 8: the middle point C reads 0.667 and the others 1.250. Do not call 1.25 an outlier.` },
    { tag: `Link to code`, text: `scikit-learn stores the negative: <code>-LocalOutlierFactor(n_neighbors=k).fit(X).negative_outlier_factor_</code> is the LOF.` }],
  mistakes: [
    { wrong: `"LOF measures how far a point is from the others."`, right: `It measures how sparse a point is compared with its neighbours. E and G are both 5 from their nearest point, yet LOF(E) = 3.667 and LOF(G) = 1.292.` },
    { wrong: `"k-distance is the distance to the nearest neighbour."`, right: `It is the distance to the <b>k-th</b> neighbour. For E with k = 2, the nearest point D is 5 away, but k-distance(E) = 6.` },
    { wrong: `"LOF above 1 means the point is an outlier."`, right: `It means the point is a little sparser than its neighbours. G reads 1.292. Rank the points and decide how many of the top ones you can inspect.` },
    { wrong: `"The page always gives scikit-learn's numbers."`, right: `Only when no distance tie lands at the k-th place. With E at 9 the page shows 1.458 (textbook) and scikit-learn gives 1.667.` },
    { wrong: `"k does not matter much."`, right: `It changes every number: E is 3.667 at k = 2 and 2.357 at k = 3. Later in the session k is chosen by raising it until the top of the list stops changing.` }],
  code: [
    {
      title: `scikit-learn on the eight points, k = 2 and k = 3`,
      py: `import numpy as np\nfrom sklearn.neighbors import LocalOutlierFactor\n\nx = np.array([4, 5, 6, 7, 12, 20, 25, 30]).reshape(-1, 1)    # A to H, one column\nfor k in (2, 3):\n    lof = LocalOutlierFactor(n_neighbors=k).fit(x)\n    print("k =", k, "LOF:", np.round(-lof.negative_outlier_factor_, 3))`,
      out: `k = 2 LOF: [1.    1.    1.    1.    3.667 0.952 1.292 0.994]\nk = 3 LOF: [0.917 1.095 1.095 0.917 2.357 1.356 1.443 1.443]`,
      walk: [
        [`np.array([4, 5, ...]).reshape(-1, 1)`, `scikit-learn wants a table: one row per point, one column per feature. The points have one feature (the position), so <code>reshape(-1, 1)</code> makes eight rows and one column.`],
        [`LocalOutlierFactor(n_neighbors=k)`, `Builds the model. <code>n_neighbors</code> is k. The scikit-learn default is 20, far too big for eight points.`],
        [`.fit(x)`, `Finds every point's neighbours, k-distance, lrd and LOF. It returns the model, so you can chain. There is no <code>predict</code> for the training points: the scores are stored.`],
        [`lof.negative_outlier_factor_`, `The result, with a trailing underscore. It holds minus the LOF, so more negative means more outlying.`],
        [`-lof.negative_outlier_factor_`, `The minus sign turns it back into the LOF you computed by hand: E 3.667 at k = 2, 2.357 at k = 3.`]],
      tip: `The same numbers as the page: A to D 1.000, E 3.667, F 0.952, G 1.292, H 0.994 for k = 2.`
    },
    {
      title: `The five steps in NumPy, no scikit-learn`,
      py: `import numpy as np\nx = np.array([4, 5, 6, 7, 12, 20, 25, 30.]); k = 2\nd = np.abs(x[:, None] - x[None, :])                   # distance between every pair\nnb = np.argsort(d, axis=1)[:, 1:k + 1]                # the k nearest others (column 0 is the point itself)\ndn = np.take_along_axis(d, nb, 1)                     # distances to those neighbours\nkdist = dn[:, -1]                                     # k-distance: distance to the k-th neighbour\nreach = np.maximum(kdist[nb], dn)                     # reach-dist(p, o) = max(k-distance(o), d(p, o))\nlrd = 1 / reach.mean(axis=1)                          # local reachability density\nlof = lrd[nb].mean(axis=1) / lrd                      # mean neighbour density / own density\nprint("k-distance:", kdist)\nprint("lrd:", np.round(lrd, 4))\nprint("LOF:", np.round(lof, 3))`,
      out: `k-distance: [ 2.  1.  1.  2.  6.  8.  5. 10.]\nlrd: [0.6667 0.6667 0.6667 0.6667 0.1818 0.1538 0.1111 0.1333]\nLOF: [1.    1.    1.    1.    3.667 0.952 1.292 0.994]`,
      walk: [
        [`x[:, None] - x[None, :]`, `Subtracts every point from every other: an 8 by 8 table of differences. <code>np.abs</code> turns them into distances. Row i is point i, column j is point j.`],
        [`np.argsort(d, axis=1)[:, 1:k + 1]`, `Sorts each row. Column 0 is the point itself (distance 0), so the slice <code>1:k + 1</code> keeps the k nearest others. This simple version has no ties: the toy was chosen so.`],
        [`np.take_along_axis(d, nb, 1)`, `Picks, for each row, the distances at the neighbour positions. The last one is the k-distance.`],
        [`np.maximum(kdist[nb], dn)`, `<code>kdist[nb]</code> is the k-distance of each neighbour. The max with the plain distance is the reachability distance.`],
        [`1 / reach.mean(axis=1)`, `Mean over the neighbours of each point, then the inverse: the lrd.`],
        [`lrd[nb].mean(axis=1) / lrd`, `The lrd of each point's neighbours, averaged, divided by its own lrd: the LOF. It equals scikit-learn's.`]],
      tip: `Change k to 3 and the LOF line prints the k = 3 values of the first snippet.`
    },
    {
      title: `A distance tie: drag E to 9 and the numbers part ways`,
      py: `import numpy as np\nfrom sklearn.neighbors import LocalOutlierFactor\n\nx = np.array([4, 5, 6, 7, 9, 20, 25, 30]).reshape(-1, 1)     # E dragged from 12 to 9\nd = np.sort(np.abs(x - x[3]).ravel())                         # distances from D (at 7)\nprint("distances from D:", d[1:5])                            # B and E are both 2 away\nlof = LocalOutlierFactor(n_neighbors=2).fit(x)\nprint("scikit-learn LOF of E:", round(float(-lof.negative_outlier_factor_[4]), 3))`,
      out: `distances from D: [1 2 2 3]\nscikit-learn LOF of E: 1.667`,
      walk: [
        [`x[3]`, `The fourth row is D (at 7). <code>x - x[3]</code> subtracts D's position from every point.`],
        [`np.sort(np.abs(...).ravel())`, `Distances from D, smallest first. <code>ravel()</code> flattens the one-column table into a plain list.`],
        [`d[1:5]`, `Skips d[0] = 0 (D itself). The next distances are 1 (C), 2 (B), 2 (E), 3 (A): the 2nd and 3rd nearest are tied.`],
        [`n_neighbors=2`, `scikit-learn keeps exactly 2 neighbours for D, so it must drop one of the tied points. The textbook (and the page, which shows 1.458 here) keeps both.`],
        [`round(float(...), 3)`, `<code>float</code> turns the numpy number into a plain number for rounding.`]],
      tip: `The tie only changes the points that touch it. The page names the tied point so you know when its numbers differ from scikit-learn's.`
    }],
  check: [
    { q: `A point has LOF = 1.0. What does that say?`, options: [`It is about as dense as its neighbours`, `Its nearest neighbour is exactly 1 unit away`, `It is the strongest outlier in the data`, `It has exactly one neighbour`], answer: 0, why: `LOF is a ratio: the neighbours' density divided by the point's own density. A ratio of 1 means equal density, so the point is ordinary.` },
    { q: `A point p has two neighbours. The reach-dists from p to them are 3 and 5. The neighbours have lrd 0.5 and 0.25. What is LOF(p)?`, options: [`1.5`, `0.375`, `3`, `4`], answer: 0, why: `lrd(p) = 1 / mean(3, 5) = 1 / 4 = 0.25. The ratios are 0.5 / 0.25 = 2 and 0.25 / 0.25 = 1. Their mean is 1.5.` },
    { q: `On the page, with k = 2, you drag E from 12 to 8, next to D. What happens to LOF(E)?`, options: [`It falls from 3.667 to 1.250`, `It stays at 3.667, because E is the same point`, `It rises, because E is now closer to D`, `It becomes 0`], answer: 0, why: `LOF compares E with its neighbours. At 8 the points 4, 5, 6, 7, 8 are evenly spaced, E's neighbours D and C are 1 and 2 away, and E is about as dense as they are: 1.250.` }],
  teachback: { prompt: `In two sentences, explain to a friend why E and G, both 5 away from their nearest point, get such different LOF values.`, model: `LOF compares a point's density with the density of its neighbours. E's neighbours D and C are packed 1 apart, so E is about 3.7 times sparser than they are, while G's neighbours F and H are spread out themselves, so G is only about 1.3 times sparser.` },
  cheat: `LOF(p) = mean over neighbours o of lrd(o) / lrd(p). Steps: k-distance (distance to the k-th neighbour), N<sub>k</sub> (all points within it), reach-dist(p, o) = max(k-distance(o), d(p, o)), lrd(p) = 1 / mean reach-dist. About 1 is ordinary, much more than 1 is an outlier. Eight points, k = 2: E 3.667, G 1.292, A to D 1.000. Ties make scikit-learn differ from the textbook.`
};
