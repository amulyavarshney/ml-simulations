// Lesson for anomaly/isolation-trees: random cuts, path length, c(n), the score 2^(-E[h]/c(n)), fresh forests, points per tree, and the scikit-learn call.
module.exports = {
  idea: `An odd point is easy to separate from the others. An <b>isolation tree</b> cuts at random positions until one point is alone. The number of cuts is the <b>path length</b>: few cuts means anomalous. Averaged over trees, short paths mean high scores.`,
  why: `Distance-based detectors compare every pair of points, which is slow on millions of listings. An isolation forest needs only random cuts, so it scales, and it gives a ranked list: analysts read the top 100. The price: the score changes with the random draw, and it depends on how many points each tree sees.`,
  analogy: `A teacher splits a classroom with random lines on the floor: "this side stays standing, the other side sits down". A student alone by the far wall is the only one left standing after one or two lines. A student in the middle of a tight group needs many lines before everybody else has sat down. The number of lines until a student stands alone is the path length.`,
  vocab: [
    [`Random cut`, `Pick a feature at random, then a position anywhere between the smallest and the largest value of the points still together. Points on one side go left, the others right.`],
    [`Isolation tree`, `Random cuts repeated on each side until one point is left. scikit-learn builds many of them in <code>IsolationForest</code>.`],
    [`Path length h(x)`, `The number of cuts until x is alone. If a depth limit stops the tree early with several points left, scikit-learn adds c(size) for them.`],
    [`c(n)`, `The average path length for n points: <span class="eq">c(n) = 2 (ln(n − 1) + 0.5772) − 2 (n − 1) / n</span>. c(8) = 3.296 and c(256) = 10.245. It rescales paths so different sample sizes can be compared.`],
    [`Anomaly score s`, `<span class="eq">s = 2<sup>−E[h] / c(n)</sup></span>, where E[h] is the mean path over the trees. About 0.5 is typical, towards 1 is anomalous, towards 0 is ordinary. It is not a probability.`],
    [`max_samples`, `How many points each tree sees. Each tree draws its own random sample. The scikit-learn default is 256. The page calls it <i>Points per tree</i>.`],
    [`Depth limit`, `scikit-learn stops a tree at depth ceil(log2 max_samples), which is 3 for 8 points. Anomalies are found early, so little is lost.`],
    [`score_samples`, `The scikit-learn method that returns the <b>negative</b> of s. Use <code>-score_samples(X)</code> to get "higher = more anomalous".`]],
  steps: [
    { h: `The idea: odd points are easy to separate`, p: `Take the numbers 1, 2, 3, 4, 5, 6, 7 and 20. Most of them sit in a tight group, and 20 sits far away. If you cut the number line at random places, the point 20 ends up alone quickly. A point in the middle of the group does not. So you can score "how odd" without ever defining "normal": count the cuts.` },
    { h: `One random cut`, p: `A cut picks a position between the smallest and the largest value that are still together, here 1 and 20, with every position equally likely. A cut at 12.2 sends 1 to 7 to the left and 20 to the right: 20 is alone after <b>one cut</b>. The chance that the first cut isolates 20 is the empty gap divided by the range, (20 − 7) / (20 − 1) = 13 / 19, which is 68%.` },
    { h: `An ordinary point needs many cuts`, p: `Now isolate 4. A cut at 12.2 keeps 1 to 7. A cut at 5.5 keeps 1 to 5. A cut at 2.6 keeps 3, 4, 5. A cut at 3.7 keeps 4 and 5. A cut at 4.4 leaves 4 alone. That is <b>five cuts</b>. Each cut threw away only a few points, because 4 has close neighbours on both sides.` },
    { h: `One tree is noise, many trees are a number`, p: `The cuts are random, so one path is a lucky or unlucky draw. For 20 the exact chances are 68% for one cut, 27% for two, 4% for three. For 4 the path is 4 cuts 34% of the time, 5 cuts 32%, 3 cuts 15%. Averaged over all possible trees, 20 needs <b>1.37</b> cuts and 4 needs <b>4.48</b>. A forest of 200 random trees estimates that average.` },
    { h: `From mean path to score`, p: `A short mean path should give a high score. The formula is <span class="eq">s = 2<sup>−E[h] / c(n)</sup></span>. Dividing by c(n) compares your path with a typical path for n points. With n = 8, c(8) = 3.296. If E[h] = c(n), the exponent is −1 and s = 0.5. If E[h] is a quarter of c(n), s = 0.841. If it is twice c(n), s = 0.25.` },
    { h: `Read the scores of the toy`, p: `Exact values for the eight points: the score of 20 is <b>0.750</b>, of 1 it is 0.517, of 7 it is 0.484, and the middle points 2 to 6 get 0.39 to 0.43. So 20 stands out from the group. scikit-learn returns the <b>negative</b> of these numbers from <code>score_samples</code>, because its convention is "higher is more normal".` },
    { h: `What a fresh forest changes`, p: `Each forest is a new random draw. Over 200 fresh forests of 200 trees, the mean path of 20 ranged from 1.28 to 1.45 (score 0.737 to 0.763) and the path of 4 from 4.32 to 4.63. The browser cannot reproduce scikit-learn's random numbers, so expect the same picture, not the same digits. scikit-learn also stops at depth 3 here, which moves 4 from 4.48 to 4.22.` },
    { h: `Points per tree decide what the forest can see`, p: `With only 4 of the 8 points in each tree, 20 scores about 0.56 instead of 0.75 and the gap to the middle points shrinks: a small sample hides how rare the point is. On our synthetic listings (made up by us, the 150 suspicious ones planted by us) precision@100 is 0.052 at 64 points per tree, 0.458 at 256, 0.778 at 1,024 and 0.890 at 10,000 (mean of 5 seeds).` }],
  example: {
    title: `the toy 1, 2, 3, 4, 5, 6, 7, 20, from cuts to score`,
    setup: `Eight numbers on a line, no depth limit, c(8) = 3.296. The table gives, for each point, the exact average path over every possible random tree (computed by code, no random numbers), the ratio E[h] / c(8) and the score. The page shows the same numbers in the column <i>Exact E[h]</i> once you answer the prediction or run a forest.`,
    table: { head: [`Point`, `Exact E[h]`, `E[h] / c(8)`, `Score 2^(−E[h] / c(8))`], rows: [
      [`1`, `3.13`, `0.951`, `0.517`],
      [`2`, `4.01`, `1.215`, `0.431`],
      [`3`, `4.35`, `1.319`, `0.401`],
      [`4`, `4.48`, `1.359`, `0.390`],
      [`5`, `4.45`, `1.350`, `0.392`],
      [`6`, `4.21`, `1.278`, `0.412`],
      [`7`, `3.45`, `1.047`, `0.484`],
      [`20`, `1.37`, `0.415`, `0.750`]] },
    walk: [
      `c(8) = 2 (ln 7 + 0.5772) − 2 × 7 / 8 = 2 × (1.9459 + 0.5772) − 1.75 = 5.0462 − 1.75 = <b>3.296</b>.`,
      `Isolate 20 by hand with one cut at 12.2: the points 1 to 7 are on the left and 20 is alone on the right. Cuts = 1, so h = 1. The exact average over all random cuts is 1.37, because the cut misses the gap 32% of the time.`,
      `Isolate 4 by hand with the cuts 12.2, 5.5, 2.6, 3.7, 4.4 (each cut keeps the side with 4): the number of points left is 7, 5, 3, 2 and 1 in turn. Cuts = 5, so h = 5. The exact average is 4.48.`,
      `Score of 20: E[h] / c(8) = 1.368 / 3.296 = 0.415, and 2<sup>−0.415</sup> = <b>0.750</b>.`,
      `Score of 4: E[h] / c(8) = 4.479 / 3.296 = 1.359, and 2<sup>−1.359</sup> = <b>0.390</b>.`],
    result: `The point 20 has the shortest path (1.37) and the highest score (0.750). The point 4 sits at 0.390, the lowest of the group together with 5 (0.392). A forest of 200 trees on the page gives numbers close to these, for example 1.42 and 0.742 for 20, and 4.45 and 0.392 for 4 in the first forest the page builds.` },
  read: [
    [`Orange star`, `The point you want to isolate. Choose it with <i>Point to isolate</i>, by clicking it, or with the arrow keys when the plot has focus.`],
    [`Blue circles`, `Points still together with the star in the current node.`],
    [`Pale grey circles`, `Points that earlier cuts have thrown away.`],
    [`Empty circles`, `Points that are not in this tree's sample. They only appear when <i>Points per tree</i> is smaller than the number of points.`],
    [`Numbered lines and shaded side`, `Each line is one random cut and its number is the cut number. The shaded side is thrown away. The dashed box is the room that is left.`],
    [`Selected point: Last isolation: cuts`, `How many cuts the last isolation needed. The path length h is the same number unless a depth limit stopped the tree early.`],
    [`Your isolations: runs and mean h`, `How many times you isolated this point and the mean path length of those runs.`],
    [`200 trees: mean path E[h]`, `The mean path length of the selected point over the 200 trees of the last forest you ran, and the score under it.`],
    [`Exact E[h] (all possible trees)`, `1-D toy only: the average over every possible random tree. A forest of many trees converges to it.`],
    [`Table: Every point`, `Your isolations, the forest's mean path, its score and the exact value (score in brackets) for every point. Click a row to select it.`],
    [`Histogram of path lengths`, `Bars: share of the 200 trees with this many cuts. Dots: the exact share (1-D toy, no depth limit). Solid line: forest mean. Dashed line: exact mean.`],
    [`From path length to score`, `The curve 2^(−E[h] / c(n)). The dashed lines mark c(n) and the score 0.5. Each dot is a point, the star is the selected one.`]],
  experiments: [
    { do: `On a fresh page keep the 1-D toy and the point 20 selected. Press <i>Isolate this point</i> eight times (pressing again skips the animation). Then move <i>Point to isolate</i> to 4 and press it eight times.`, see: `The point 20 needs 1, 2, 1, 1, 2, 1, 2, 1 cuts (mean 1.38). The point 4 needs 6, 5, 4, 4, 5, 4, 5, 4 cuts (mean 4.63). The row <i>Your isolations: runs and mean h</i> shows the means.`, why: `For 20 the chance of one cut is 68% and of at most two cuts 95%. For 4 the chance of four or more cuts is 83%. The page uses fixed seeds, so every student sees the same first runs, but another draw would give different numbers with the same pattern.` },
    { do: `Press <i>Run 200 trees</i> for the first time on a fresh page, then click the row 4 in the table, and the row 20.`, see: `For 20: mean path 1.42, score 0.742. For 4: mean path 4.45, score 0.392. The column <i>Exact E[h]</i> appears with 1.37 (0.750) for 20 and 4.48 (0.390) for 4. The histogram of 4 peaks at 4 and 5 cuts, and its dots sit on the bar tops.`, why: `200 random trees give an estimate of the exact average. They are close but not equal, because the cuts are random.` },
    { do: `Press <i>Build 20 fresh forests</i> with 20 selected, then select 4 and read the line again.`, see: `For 20 the mean path of the twenty forests ranges over about 1.25 to 1.5 and the score over about 0.73 to 0.77. For 4 it ranges over about 4.3 to 4.7 and the score over about 0.375 to 0.405. The exact value is printed in the same line.`, why: `Every forest is a new random draw. The spread is small next to the gap between 20 and 4, so the ranking is stable, but the third digit is not.` },
    { do: `Choose <i>Points per tree (max_samples)</i> 4, then press <i>Run 200 trees</i> with 20 selected and read the scores of 20 and of 4.`, see: `The score of 20 falls from about 0.75 to about 0.57 for the first forest (0.54 to 0.60 over twenty fresh forests) and the score of 4 stays near 0.39. The table loses its <i>Exact E[h]</i> column, and the readout <i>Exact E[h] (all possible trees)</i> says "only with all points per tree".`, why: `With 4 points per tree a typical path is short for every point (c(4) = 1.85), and half of the trees do not contain 20 at all. A small sample hides how rare the point is, so all scores move towards 0.5.` },
    { do: `Choose <i>Points per tree</i> 8 (all) again. Tick <i>Stop at the scikit-learn depth limit</i> and press <i>Run 200 trees</i>.`, see: `The exact column becomes 3.11, 3.87, 4.12, 4.22, 4.19, 4.03, 3.42 and 1.37 for the points 1, 2, 3, 4, 5, 6, 7 and 20. The point 4 now has the score 0.412 and the point 20 still has 0.750. After a short isolation of 4 the story may say that the depth limit stopped it and add c(size).`, why: `scikit-learn stops a tree at depth 3 for 8 points and adds c(size) for the points still together. Short paths, like the one of 20, are not affected, and long paths are cut short.` },
    { do: `Switch <i>Data</i> to the 2-D toy (D1 is selected). On a fresh page press <i>Isolate 20 times</i>, then move <i>Point to isolate</i> to 1 (press <code>Home</code>) and press <i>Isolate 20 times</i> again. Press <i>Run 200 trees</i> and read the table.`, see: `D1 needs 3.30 cuts on average (2 to 6) and the blob point 1 needs 8.75 (6 to 13). In the forest the three distant points D1, D2, D3 have scores of about 0.70 to 0.77 and the blob points about 0.33 to 0.57 (twenty forests), with c(33) = 6.147.`, why: `In 2-D every cut picks x or y at random. A distant point is cut away by one of the first few cuts that fall in the empty space between it and the blob. A point inside the blob needs cuts that pass close to it on all sides.` }],
  remember: [
    { tag: `Picture`, text: `Count the <b>cuts until alone</b>. Lonely points are alone after few cuts, crowded points after many.` },
    { tag: `Formula in words`, text: `Score = 2 to the power of minus (your mean path divided by a typical path c(n)). Mean path equal to c(n) gives 0.5.` },
    { tag: `Sanity check`, text: `A mean path of 1.4 with c(8) = 3.3 must give a score above 0.5. A mean path above c(n) must give a score below 0.5. If not, a sign is wrong.` },
    { tag: `Trick`, text: `With scikit-learn, flip the sign: <code>s = -forest.score_samples(X)</code>. Then higher means more anomalous, as in the class code.` },
    { tag: `Rule of thumb`, text: `Check max_samples before the number of trees. More trees reduce the wobble, but they cannot show what a small sample hides.` },
    { tag: `Rule of thumb`, text: `A forest in the browser or in a new run gives the same picture but not the same digits. Quote a range, or fix <code>random_state</code>.` }],
  mistakes: [
    { wrong: `"A score of 0.8 means an 80% chance that the point is an anomaly."`, right: `The score is not a probability. It only ranks: 0.5 means a typical path length and values towards 1 mean shorter paths. Pick the top k by score and have an analyst review them.` },
    { wrong: `"More trees will fix a weak forest."`, right: `On our synthetic listings precision@100 stayed near 0.42 to 0.47 for 10 to 500 trees (mean of 5 seeds). Points per tree mattered more: 0.052 at 64, 0.458 at 256, 0.778 at 1,024 and 0.890 at 10,000.` },
    { wrong: `"The forest scored 0.07 on the raw listing columns because a bait price is ordinary in every single column."`, right: `We checked: the list-price column has only five values and Luxury is rare (8% of listings), so the forest isolates Luxury cars fast. 77 of its top 100 were Luxury listings. Without the list-price column it reaches 0.25. Features decide what the forest can see. This is a result for these synthetic listings, not a verdict on the method.` },
    { wrong: `"In scikit-learn a higher score_samples means a more anomalous point."`, right: `It is the other way round: <code>score_samples</code> is the negative of s, so the most anomalous point has the most negative value.` }],
  code: [
    {
      title: `Fit an isolation forest on the toy and rank the points`,
      py: `import numpy as np\nfrom sklearn.ensemble import IsolationForest\n\nx = np.array([1, 2, 3, 4, 5, 6, 7, 20]).reshape(-1, 1)\nforest = IsolationForest(n_estimators=200, max_samples=8, random_state=0).fit(x)\nscore = -forest.score_samples(x)\nprint(np.round(score, 2))\nprint("most anomalous value:", x[score.argmax(), 0])\nprint("raw score_samples of 20:", round(float(forest.score_samples([[20]])[0]), 2))`,
      out: `[0.53 0.45 0.42 0.4  0.41 0.42 0.47 0.75]\nmost anomalous value: 20\nraw score_samples of 20: -0.75`,
      walk: [
        [`.reshape(-1, 1)`, `scikit-learn wants a 2-D table: one row per point, one column per feature. The 8 numbers become 8 rows and 1 column. The <code>-1</code> means "work out the number of rows".`],
        [`IsolationForest(n_estimators=200, max_samples=8, random_state=0)`, `200 random trees, each built on a random sample of 8 points (all of them here). <code>random_state=0</code> fixes the random numbers so the output repeats.`],
        [`.fit(x)`, `Builds the trees. There are no labels: the forest never sees which point is an anomaly.`],
        [`-forest.score_samples(x)`, `<code>score_samples</code> returns the negative of the score s. The minus sign turns it into "higher = more anomalous", as in the page.`],
        [`score.argmax()`, `The position of the largest score. <code>x[..., 0]</code> reads the value at that position: 20.`],
        [`forest.score_samples([[20]])`, `Scores a new point. It is −0.75: the page's score 0.750 with the sign flipped.`]],
      tip: `The scores are close to the page's exact values (0.75 for 20, 0.39 to 0.43 in the middle) but not equal: scikit-learn uses its own random numbers and stops at depth 3, so the point 1 gets 0.53 instead of 0.517.`
    },
    {
      title: `Compute c(n) and turn a mean path into a score`,
      py: `import numpy as np\n\ndef c(n):\n    return 2 * (np.log(n - 1) + 0.5772) - 2 * (n - 1) / n\n\nprint("c(8) =", round(c(8), 3), " c(256) =", round(c(256), 3))\nfor mean_path in (1.37, 4.48, c(8)):\n    print(f"E[h] = {mean_path:.2f} -> score {2 ** (-mean_path / c(8)):.3f}")`,
      out: `c(8) = 3.296  c(256) = 10.245\nE[h] = 1.37 -> score 0.750\nE[h] = 4.48 -> score 0.390\nE[h] = 3.30 -> score 0.500`,
      walk: [
        [`def c(n):`, `The average path length for n points, the same formula as on the page. <code>np.log</code> is the natural logarithm.`],
        [`0.5772`, `The Euler constant, about 0.5772. It comes from the harmonic numbers used to derive c(n).`],
        [`for mean_path in (1.37, 4.48, c(8))`, `Three mean paths: the point 20, the point 4, and a path exactly as long as c(8).`],
        [`2 ** (-mean_path / c(8))`, `The score formula. <code>**</code> is the power. The negative exponent makes short paths give scores near 1.`],
        [`f"... {x:.3f}"`, `An f-string with the number rounded to 3 decimals.`]],
      tip: `The third line shows that a path equal to c(n) gives exactly 0.5, the "typical" score.`
    },
    {
      title: `Fewer points per tree squeeze the scores`,
      py: `import numpy as np\nfrom sklearn.ensemble import IsolationForest\n\nrng = np.random.default_rng(1)\nX = np.vstack([rng.normal(size=(30, 2)), [[4.6, 3.8], [-4.2, 4.4], [4.9, -4.1]]])\nfor m in (8, 33):\n    f = IsolationForest(n_estimators=200, max_samples=m, random_state=0).fit(X)\n    s = -f.score_samples(X)\n    gap = s[30:].mean() - np.median(s[:30])\n    print(f"max_samples={m:2d}: distant points {s[30:].mean():.2f}, blob median {np.median(s[:30]):.2f}, gap {gap:.2f}")`,
      out: `max_samples= 8: distant points 0.61, blob median 0.47, gap 0.14\nmax_samples=33: distant points 0.74, blob median 0.40, gap 0.34`,
      walk: [
        [`np.vstack([...])`, `Stacks the blob (30 random points) and 3 distant points into one table of 33 rows and 2 columns.`],
        [`for m in (8, 33)`, `Runs the same forest twice: each tree sees 8 points, then all 33.`],
        [`s[30:]`, `The last three rows, the distant points. <code>s[:30]</code> is the blob.`],
        [`np.median(s[:30])`, `The typical score of the blob. The median ignores the few blob points near the edge.`],
        [`{m:2d}`, `Prints m in a field of width 2, so the two lines line up.`]],
      tip: `With 8 points per tree the gap between the distant points and the blob falls from 0.34 to 0.14. This is the same effect as on the page, on a smaller scale.`
    }],
  check: [
    { q: `Why does a point far from the others usually have a short path in an isolation tree?`, options: [`A random cut is likely to fall in the empty space and leave the point alone on one side`, `The tree measures its distance to the mean and stops when it is large`, `The forest gives it a label from the training set`, `Its feature values are always larger than c(n)`], answer: 0, why: `Random cuts are uniform over the range. A far point has a big empty gap next to it, so many cuts land in the gap and separate it. For 20 in the toy, 13 of the 19 units of the range are that gap.` },
    { q: `A forest has 8 points per tree, so c(8) = 3.296. A point has the mean path E[h] = 3.296. What is its score 2^(−E[h] / c(n))?`, options: [`0.5`, `1.0`, `0.25`, `0.75`], answer: 0, why: `E[h] / c(n) = 1, so the score is 2 to the power −1, which is 0.5. A typical path gives the typical score.` },
    { q: `You change the Points per tree of a forest from 8 to 4 on the toy and nothing else. What happens to the score of 20 and to its gap to the middle points?`, options: [`The score of 20 falls (about 0.75 to 0.56) and the gap shrinks`, `The score of 20 rises to nearly 1 and the gap grows`, `Nothing changes, only the number of trees matters`, `The score of 20 becomes exactly 0.5 for every forest`], answer: 0, why: `With 4 points per tree half of the trees do not contain 20. The paths become short for every point and the scores move towards 0.5. The middle points stay near 0.39, so the gap falls from about 0.36 to about 0.17.` }],
  teachback: { prompt: `In two sentences, explain to a friend why an isolation forest gives a short path to an anomaly, and how the path length becomes a score between 0 and 1.`, model: `Random cuts fall in the empty space around an odd point, so it is alone after a few cuts, while a point in a crowd needs many. The mean path length over many random trees is divided by c(n), the typical path for n points, and turned into the score 2 to the power minus E[h] / c(n): short paths give scores near 1 and a typical path gives 0.5.` },
  cheat: `Isolation tree: cut at random until a point is alone; path length h = number of cuts (plus c(size) if a depth limit stops early). Score s = 2^(−E[h]/c(n)), c(n) = 2(ln(n−1)+0.5772) − 2(n−1)/n; s = 0.5 is typical, towards 1 anomalous. scikit-learn's score_samples is −s. Fresh forests wobble; max_samples matters more than the number of trees.`
};
