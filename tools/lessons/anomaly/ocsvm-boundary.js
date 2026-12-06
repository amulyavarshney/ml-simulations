// Lesson for anomaly/ocsvm-boundary: the one-class SVM, f(x), the weights alpha, the nu property and why it is loose, gamma, scaling, and the scikit-learn call.
module.exports = {
  idea: `A one-class SVM draws one boundary around the data. Inside is normal, outside is flagged. <b>nu</b> bounds the flagged share from above and the support-vector share from below. <b>gamma</b> sets how tightly the boundary wraps the points.`,
  why: `You often have a history you trust but no labelled anomalies. The one-class SVM learns the shape of normal from that history and flags what falls outside. nu says how much of the history you allow outside, so you can choose it from the share of anomalies you expect. A bad nu or gamma flags nothing, or wraps every single point.`,
  analogy: `Fencing a field. You have 1,000 sheep and a fence that bends. nu is the share of sheep you accept leaving outside: nu = 0.05 allows 50. The fence touches a few sheep at the edge. Those are the support vectors, and only they decide where it stands. gamma is how floppy the fence is: a stiff fence (small gamma) makes one smooth loop, a floppy fence (large gamma) bends around single sheep.`,
  vocab: [
    [`One-class SVM`, `A support vector machine trained on one class only. It learns a boundary around the training points. In scikit-learn: <code>OneClassSVM</code>.`],
    [`nu`, `A number between 0 and 1. The share of points with f(x) < 0 is at most nu, and the share of support vectors is at least nu.`],
    [`RBF kernel`, `<span class="eq">K(x, x′) = exp(−γ ‖x − x′‖²)</span>: close to 1 for points that are near each other, close to 0 for points far apart.`],
    [`gamma (γ)`, `How far one point's influence reaches. Large gamma: short reach, a boundary that wraps single points. <code>gamma="scale"</code> is 1 / (n_features × variance of X).`],
    [`Decision function f(x)`, `<span class="eq">f(x) = Σ α<sub>i</sub> K(x<sub>i</sub>, x) − ρ</span>. Positive is inside, negative is outside, and f(x) = 0 is the boundary.`],
    [`Weights α<sub>i</sub>`, `One weight per training point, with 0 ≤ α<sub>i</sub> ≤ 1 and <span class="eq">Σ α<sub>i</sub> = nu × n</span>. Most points get α = 0.`],
    [`Support vector`, `A training point with α > 0. If α = 1 it is outside the boundary. If 0 < α < 1 it sits exactly on the boundary, with f(x) = 0.`],
    [`Scaling`, `Standardise each feature (<code>StandardScaler</code>) before the fit. The kernel works on distances, so a column in big units would decide them.`]],
  steps: [
    { h: `The problem: a boundary without labels`, p: `You have points that are mostly normal and you want a rule "inside is fine, outside is suspicious". A classifier needs two classes. The one-class SVM needs one: it looks for the smallest region, drawn with the RBF kernel, that holds most of the points. Fit it on a history you trust, then score new arrivals. That is why it is called a <b>novelty</b> detector.` },
    { h: `The boundary is where f(x) = 0`, p: `The model keeps a weight α<sub>i</sub> for each training point and scores any x with <span class="eq">f(x) = Σ α<sub>i</sub> K(x<sub>i</sub>, x) − ρ</span>. Close to many weighted points, f is large and positive. Far from all of them, every K is near 0 and f is about −ρ. The page paints f(x) > 0 blue, f(x) < 0 orange, and draws the line f(x) = 0.` },
    { h: `The weights add up to nu × n`, p: `The fit chooses the weights under two rules: each weight is between 0 and 1, and the weights add up to <b>nu × n</b>. With n = 1,008 and nu = 0.05 the total is 50.4. The weights are then spread so that the boundary is as simple as possible. Most points end with α = 0 and have no say. The others are the support vectors.` },
    { h: `Why two bounds hold`, p: `A point outside the boundary has the full weight α = 1. The total is only nu × n, so <b>at most nu × n points are outside</b>: the flagged share is at most nu. Each point carries at most 1, so at least nu × n points must carry some weight: the <b>support-vector share is at least nu</b>. On the page this reads "flagged share ≤ nu ≤ SV share".` },
    { h: `Why the gap between them can be large`, p: `A support vector with 0 < α < 1 sits exactly on the boundary, so it is not flagged. When nu × n is small, the total weight can be spread over many such points and nobody needs α = 1. With 208 points (200 in the blob) nu = 0.05 flags nothing and 26 points sit on the boundary. With 1,008 points the same nu flags 4.1% and has 6.0% support vectors.` },
    { h: `gamma: how far a point reaches`, p: `A large gamma makes K fall to 0 quickly, so each point only counts for itself. The boundary wraps single points and many more points sit on it. With 208 points at nu = 0.2, gamma 0.05 flags 19.7% and has 20.7% support vectors. At gamma 5 it flags only 7.2% and has 42.3% support vectors. The bounds still hold, they just get loose.` },
    { h: `Scale the features first`, p: `K uses the distance between points. If one column is in units 10 times larger, it decides the distance. On the page, with feature 2 in 10 times larger units, no scaling and gamma fixed at about 0.5, nothing is flagged and 200 points become support vectors. With scaling the same gamma flags 41 points at nu = 0.05.` },
    { h: `The listings and the fine print`, p: `On our 10,000 synthetic listings (made up by us, the suspicious ones planted by us) the class run with nu = 0.02 flagged 2.01% and had 2.13% support vectors. We chose nu = 0.02 from the expected share of anomalies, about 1.5%, rounded up. A free support vector has f = 0 up to rounding, so scikit-learn's <code>predict</code> can flag a few points more than nu × n.` }],
  example: {
    title: `ten points on a line, nu = 0.3, gamma = 0.1`,
    setup: `Ten numbers: eight close to 0 and two far away, 2.5 and −3. One feature, RBF kernel with gamma 0.1, nu = 0.3 so the weights add up to 0.3 × 10 = 3. The table is what the solver returns (scikit-learn with a tight tolerance; the page's library gives the same numbers).`,
    table: { head: [`Point`, `x`, `Weight α`, `f(x)`, `Role`], rows: [
      [`1`, `0.0`, `0`, `0.010`, `inside`],
      [`2`, `0.3`, `0`, `0.007`, `inside`],
      [`3`, `−0.2`, `0`, `0.007`, `inside`],
      [`4`, `0.1`, `0`, `0.010`, `inside`],
      [`5`, `−0.4`, `0.655`, `0.000`, `support vector on the boundary`],
      [`6`, `0.5`, `0.345`, `0.000`, `support vector on the boundary`],
      [`7`, `0.2`, `0`, `0.009`, `inside`],
      [`8`, `−0.1`, `0`, `0.009`, `inside`],
      [`9`, `2.5`, `1`, `−0.351`, `outside: flagged`],
      [`10`, `−3.0`, `1`, `−0.430`, `outside: flagged`]] },
    walk: [
      `The weights add up to 0.655 + 0.345 + 1 + 1 = <b>3.000</b> = nu × n. The rule holds.`,
      `Upper bound: at most nu × n = 3 points can have α = 1. Two do (points 9 and 10), so the flagged share is 2 / 10 = 20%, which is at most nu = 30%.`,
      `Lower bound: at least 3 points must carry weight. Four do (points 5, 6, 9, 10), so the support-vector share is 4 / 10 = 40%, which is at least nu = 30%. So 20% ≤ 30% ≤ 40%.`,
      `The two blob points at the edge, −0.4 and 0.5, have weights 0.655 and 0.345 (less than 1) and f = 0. They are support vectors on the boundary and are not flagged.`,
      `Check f for the point 2.5 with ρ = 1.9131: 0.655 × K(−0.4, 2.5) + 0.345 × K(0.5, 2.5) + 1 × K(2.5, 2.5) + 1 × K(−3, 2.5) = 0.2826 + 0.2311 + 1.0000 + 0.0486 = 1.5623. Then f = 1.5623 − 1.9131 = <b>−0.3508</b>, below 0: outside.`],
    result: `Two flagged points (the two far ones), four support vectors, and 20% ≤ nu = 30% ≤ 40%. The bounds hold and neither is tight, because 3 weights are spread over four points and two of them stay below 1.` },
  read: [
    [`Blue tint`, `Inside the boundary, f(x) > 0. A darker blue means a larger f, more normal.`],
    [`Orange tint and black line`, `Orange is outside, f(x) < 0. The black line is the boundary, f(x) = 0.`],
    [`Grey circles`, `Points inside the boundary. They are the blob and have no say unless they carry weight.`],
    [`Orange triangles`, `Flagged points: outside the boundary, f(x) < 0. The eight distant points are ours.`],
    [`Rings`, `Support vectors: points with weight α > 0. A ringed grey circle is a support vector on the boundary.`],
    [`Outside the boundary (flagged, f < 0)`, `How many points are flagged and their share of all points.`],
    [`Support vectors (alpha > 0)`, `How many points carry weight and their share.`],
    [`Exactly on the boundary (f = 0)`, `Points with |f| at most 0.0001: free support vectors. Not flagged.`],
    [`flagged share ≤ nu ≤ SV share`, `The nu property with your numbers. "holds" in green. If the flagged share is a few points above nu it says so in orange.`],
    [`Chart: flagged share and support-vector share against nu`, `Fourteen fits at your gamma. Orange triangles: flagged share, always on or below the dashed line. Blue circles: support-vector share, on or above it. The dots mark your nu.`],
    [`Box: Why the two bounds hold`, `The weights and the two bounds with your numbers: weights add up to nu × n, how many points are outside, how many are support vectors.`],
    [`Selected point`, `Click a point on the plot: its f(x), its weight α and whether it is inside, on the boundary or outside.`]],
  experiments: [
    { do: `Read the Predict box and press <i>About 20%</i>.`, see: `The page sets nu to 0.2. <i>Outside the boundary</i> reads 195 (19.3%), <i>Support vectors</i> 207 (20.5%), and the last line reads 19.35% ≤ 0.200 ≤ 20.54%: holds.`, why: `nu = 0.2 means the weights add up to 0.2 × 1,008 = 201.6. At most 201 points can have the full weight 1, and at least 202 must carry some weight. With this many points the bounds are tight.` },
    { do: `With 1,000 points in the blob and gamma = "scale", move <i>nu</i> to 0.02, then 0.05, then 0.2 and read <i>Outside the boundary</i> and <i>Support vectors</i>.`, see: `nu 0.02: 11 flagged (1.1%) and 37 support vectors (3.7%). nu 0.05: 41 (4.1%) and 60 (6.0%). nu 0.2: 195 (19.3%) and 207 (20.5%). In the chart the orange line stays on or below the dashed line and the blue line on or above it.`, why: `The flagged share rises with nu and never passes it. The support-vector share is always at least nu. The gap closes as nu × n grows. Over 20 random blobs the flagged share at nu = 0.02, 0.05, 0.2 ranged 0.8 to 1.1%, 3.7 to 4.4% and 19.3 to 19.6%.` },
    { do: `Set <i>Points in the blob</i> to 200. Move <i>nu</i> to 0.05, then to 0.07.`, see: `At 0.05: 0 flagged, 26 support vectors (12.5%), 26 points exactly on the boundary, 0 of 8 distant points flagged, and a note says nothing is flagged. At 0.07: 8 flagged, all 8 distant points, 24 support vectors, 16 points on the boundary.`, why: `At nu = 0.05 the weights add up to 10.4. They can be spread over 26 points on the boundary without any point needing weight 1, so nobody is outside. At 0.07 the total is 14.6 and the distant points need the full weight. Raise the number of points and the same nu flags points.` },
    { do: `Keep 200 points and nu = 0.2. Note the readouts with gamma = "scale". Then untick gamma = "scale", drag <i>gamma</i> to the left end (0.05) and then to the right end (5).`, see: `With "scale" (0.500): 37 flagged (17.8%), 45 support vectors (21.6%). At gamma 0.05: 41 flagged (19.7%), 43 support vectors (20.7%). At gamma 5: 15 flagged (7.2%), 88 support vectors (42.3%), 75 points exactly on the boundary.`, why: `A large gamma gives each point a narrow reach, so many points are needed to carry the total weight 41.6 and many sit on the boundary at f = 0. The bounds hold but the flagged share falls far below nu and the support-vector share rises far above it.` },
    { do: `Back at 1,000 points, tick gamma = "scale" and set nu to 0.05. Now set <i>Unit of feature 2</i> to 10 times larger, untick <i>Scale both features first</i>, untick gamma = "scale" and drag <i>gamma</i> to about 0.5. Then tick <i>Scale both features first</i> again.`, see: `With scaling: 41 flagged, 60 support vectors. After the unit change and no scaling, with gamma = "scale", 45 flagged and gamma used 0.009. With gamma fixed at about 0.5 and no scaling: 0 flagged, 200 support vectors (19.8%), 0 of 8 distant points flagged. Ticking the scaling brings back 41 and 60.`, why: `The kernel works on distances. In units 10 times larger the second feature dominates, and a fixed gamma of 0.5 is far too large for those distances: every point is far from every other one. gamma = "scale" adapts to the variance, a fixed number does not.` },
    { do: `Click a point with the orange triangle far from the blob, then a grey point near the centre of the blob.`, see: `The box <i>Selected point</i> reads, for a distant point, f(x) of about −4.6 to −5.1, outside, with α = 1 (the full weight 1). For a point near the centre f(x) is positive, about 0.3, with α = 0: it has no say in the boundary.`, why: `f(x) = Σ α<sub>i</sub> K − ρ is large and negative far from all weighted points. In the middle of the blob it is positive. Only points with α > 0 are support vectors and shape the boundary.` }],
  remember: [
    { tag: `Picture`, text: `A bendable <b>fence</b> around the sheep. nu is the share you allow outside, the touching sheep are the support vectors, gamma is how floppy the fence is.` },
    { tag: `Formula in words`, text: `The weights add up to nu × n. Each is at most 1. So at most nu × n points are outside, and at least nu × n points are support vectors.` },
    { tag: `Rule of thumb`, text: `Set nu from the share of anomalies you expect, rounded up. On the listings 1.5% became nu = 0.02.` },
    { tag: `Sanity check`, text: `If nothing is flagged, compute nu × n. On the page's blob nothing is flagged below about 13 (0.06 × 208 = 12.5 flags none, 0.065 × 208 = 13.5 flags 7). Raise nu or use more points.` },
    { tag: `Rule of thumb`, text: `Scale first, then use gamma="scale" or a small grid around it (0.1 to 1 on scaled data).` },
    { tag: `Link to code`, text: `<code>s = -m.decision_function(X)</code> gives "higher = more anomalous". <code>m.support_</code> lists the support vectors and <code>m.dual_coef_</code> their weights.` }],
  mistakes: [
    { wrong: `"nu is the share of points that will be flagged."`, right: `It is a bound. The flagged share is at most nu (a few points above is possible in floating point). With 208 points and nu = 0.05 the page flags 0%, with 1,008 points 4.1%.` },
    { wrong: `"Every support vector is an outlier."`, right: `Only support vectors with α = 1 are outside. Those with 0 < α < 1 sit exactly on the boundary. At nu = 0.05 with 1,008 points there are 60 support vectors and 41 flagged points.` },
    { wrong: `"A larger gamma always fits the data better, so it is better."`, right: `A large gamma wraps single points. On the page at gamma 5 the flagged share falls to 7.2% at nu = 0.2 and 42.3% of the points are support vectors. On the synthetic listings precision@100 fell from 0.87 (gamma 0.1 or 0.3) to 0.80 at gamma 1.0 and 0.72 at 3.0.` },
    { wrong: `"The RBF kernel does not need scaled features."`, right: `It works on distances, so a column in big units decides them. With feature 2 in units 10 times larger, no scaling and gamma fixed at 0.5, the page flags nothing.` },
    { wrong: `"predict() flags exactly nu of the points."`, right: `scikit-learn calls every f below 0 an outlier, and free support vectors come out as −1e-9 or +1e-9. On the page's 1,008 points at nu = 0.02 it flags 26 points (2.6%) against 11 for the rule f below −0.0001. Read nu as "about, never far above".` }],
  code: [
    {
      title: `Ten points: the weights, f(x) and the two bounds`,
      py: `import numpy as np\nfrom sklearn.svm import OneClassSVM\n\nx = np.array([0, .3, -.2, .1, -.4, .5, .2, -.1, 2.5, -3]).reshape(-1, 1)\nm = OneClassSVM(nu=0.3, gamma=0.1, tol=1e-10).fit(x)\nalpha = np.zeros(10)\nalpha[m.support_] = m.dual_coef_[0]\nf = m.decision_function(x)\nprint("alpha:", np.round(alpha, 3), " sum:", round(alpha.sum(), 2))\nprint("f(x): ", np.round(f, 3) + 0.0)\nprint("flagged:", np.where(f < -1e-4)[0] + 1, " support vectors:", m.support_ + 1)`,
      out: `alpha: [0.    0.    0.    0.    0.655 0.345 0.    0.    1.    1.   ]  sum: 3.0\nf(x):  [ 0.01   0.007  0.007  0.01   0.     0.     0.009  0.009 -0.351 -0.43 ]\nflagged: [ 9 10]  support vectors: [ 5  6  9 10]`,
      walk: [
        [`OneClassSVM(nu=0.3, gamma=0.1, tol=1e-10)`, `The model. <code>nu</code> is the bound, <code>gamma</code> the kernel reach, and <code>tol=1e-10</code> asks the solver to stop only when it is very close to the exact optimum, so the numbers match the page.`],
        [`m.support_`, `The row numbers of the support vectors (counting from 0): 4, 5, 8, 9, which are the points 5, 6, 9, 10.`],
        [`m.dual_coef_[0]`, `The weights α of those support vectors. All other points have α = 0, so <code>alpha</code> is a vector of zeros with these four filled in.`],
        [`alpha.sum()`, `The weights add up to nu × n = 0.3 × 10 = 3.0.`],
        [`m.decision_function(x)`, `f(x) for every point. The two far points are negative, the support vectors on the boundary are 0, the rest are positive.`],
        [`f < -1e-4`, `Flagged means below 0 by more than 1e-4. The small margin 1e-4 keeps free support vectors, which are 0 up to rounding, from being flagged by accident. The <code>+ 0.0</code> in the print only turns −0.0 into 0.0.`]],
      tip: `Two flagged, four support vectors, nu = 0.3: 20% ≤ 30% ≤ 40%, as in the worked example.`
    },
    {
      title: `The nu sweep: flagged share, predict and support-vector share`,
      py: `import numpy as np\nfrom sklearn.svm import OneClassSVM\nfrom sklearn.preprocessing import StandardScaler\n\nrng = np.random.default_rng(0)\nfar = [[5, .5], [3.6, 4.2], [-.5, 5.4], [-4, 3.5], [-5.2, -.8], [-3.4, -4.6], [.8, -5.3], [4.3, -3.9]]\nX = StandardScaler().fit_transform(np.vstack([rng.normal(size=(1000, 2)), far]))\nfor nu in (0.02, 0.05, 0.2):\n    m = OneClassSVM(nu=nu, gamma="scale").fit(X)\n    f = m.decision_function(X)\n    print(f"nu={nu}: f<0 by 1e-4 {(f < -1e-4).mean():.3f}, predict {(m.predict(X) == -1).mean():.3f}, SV {len(m.support_) / len(X):.3f}")`,
      out: `nu=0.02: f<0 by 1e-4 0.025, predict 0.035, SV 0.043\nnu=0.05: f<0 by 1e-4 0.050, predict 0.054, SV 0.062\nnu=0.2: f<0 by 1e-4 0.199, predict 0.200, SV 0.205`,
      walk: [
        [`rng.normal(size=(1000, 2))`, `A blob of 1,000 random points with 2 features. <code>default_rng(0)</code> fixes the random numbers. The 8 <code>far</code> points are stacked below it, as on the page.`],
        [`StandardScaler().fit_transform(...)`, `Subtracts each column's mean and divides by its standard deviation. Do this before an RBF kernel. <code>fit_transform</code> learns the mean and standard deviation and applies them in one go.`],
        [`gamma="scale"`, `scikit-learn's default: 1 / (n_features × X.var()), which is 0.5 for two scaled features.`],
        [`(f < -1e-4).mean()`, `The share of points with f below −1e-4. The mean of True and False values is the share of Trues.`],
        [`m.predict(X) == -1`, `<code>predict</code> returns −1 for outliers and +1 for inliers. Its share is a little higher than nu: free support vectors with f about −1e-9 count as outliers.`],
        [`len(m.support_) / len(X)`, `The support-vector share. It is at least nu in every row.`]],
      tip: `Both flagged shares track nu from above or just below, and the support-vector share stays above nu. At nu = 0.02 scikit-learn's default tolerance 1e-3 leaves a few points on either side of 0, so do not read the third decimal.`
    },
    {
      title: `Scale first: the same fixed gamma on raw and on scaled data`,
      py: `import numpy as np\nfrom sklearn.svm import OneClassSVM\nfrom sklearn.preprocessing import StandardScaler\n\nrng = np.random.default_rng(0)\nfar = [[5, .5], [3.6, 4.2], [-.5, 5.4], [-4, 3.5], [-5.2, -.8], [-3.4, -4.6], [.8, -5.3], [4.3, -3.9]]\nX = np.vstack([rng.normal(size=(1000, 2)), far]) * [1, 10]\nfor name, Z in (("raw units", X), ("scaled", StandardScaler().fit_transform(X))):\n    m = OneClassSVM(nu=0.05, gamma=0.5).fit(Z)\n    f = m.decision_function(Z)\n    print(f"{name}: flagged {(f < -1e-4).sum()}, support vectors {len(m.support_)}")`,
      out: `raw units: flagged 84, support vectors 240\nscaled: flagged 50, support vectors 62`,
      walk: [
        [`* [1, 10]`, `Multiplies column 0 by 1 and column 1 by 10: the second feature is now in units 10 times larger. NumPy applies the pair to every row.`],
        [`for name, Z in ((...), (...))`, `Runs the same model on two versions of the data: raw and scaled.`],
        [`OneClassSVM(nu=0.05, gamma=0.5)`, `The same fixed gamma for both. A fixed gamma means different things in different units.`],
        [`.sum()`, `The number of points with f below −1e-4. For a count, sum the Trues.`],
        [`len(m.support_)`, `The number of support vectors: 240 in raw units against 62 after scaling.`]],
      tip: `Raw: 240 support vectors and 84 flagged, because distances in the stretched feature are huge. Scaled: 62 and 50. These numbers come from this small script, so they differ a little from the page's (0 flagged, 200 support vectors) which uses another random blob and the page's exact solver, but the pattern is the same: the unscaled model is far from the nu you asked for.`
    }],
  check: [
    { q: `A one-class SVM is fitted to n = 200 points with nu = 0.1. What does the nu property say?`, options: [`At most 20 points are outside and at least 20 are support vectors`, `Exactly 20 points are outside`, `At least 20 points are outside and at most 20 are support vectors`, `Exactly 20 points are support vectors`], answer: 0, why: `The weights add up to nu × n = 20, and each is between 0 and 1. A point outside has weight 1, so at most 20 can be outside. At least 20 points need some weight, so at least 20 are support vectors.` },
    { q: `n = 500 and nu = 0.04. The weights add up to nu × n = 20. What is the largest number of points that can be outside, and the smallest number of support vectors?`, options: [`20 and 20`, `20 and 500`, `40 and 10`, `500 and 20`], answer: 0, why: `Each outside point uses the full weight 1, so at most 20 fit into the total. Each point carries at most 1, so at least 20 points must carry weight. Both bounds are 20, the number nu × n.` },
    { q: `On the page's data (1,008 points, nu = 0.05) you set Unit of feature 2 to 10 times larger, untick scaling and gamma = "scale", and fix gamma at about 0.5. What do you see?`, options: [`Nothing is flagged and 200 points become support vectors`, `The same 41 points are flagged as before`, `Every point is flagged`, `The boundary shrinks to a small circle in the centre`], answer: 0, why: `The second feature now dominates the distances, so every point is far from every other for gamma 0.5. The weights spread over many points on the boundary and none needs weight 1: 0 flagged, 200 support vectors (19.8%). With scaling the same gamma flags 41.` }],
  teachback: { prompt: `In two sentences, explain to a friend what nu does in a one-class SVM and why the share of flagged points is only bounded by it, not equal to it.`, model: `The weights of the training points add up to nu times n and each is at most 1, so at most nu times n points are outside the boundary and at least nu times n are support vectors. Support vectors with a weight below 1 sit exactly on the boundary and are not flagged, so when nu times n is small the flagged share can be far below nu.` },
  cheat: `One-class SVM: f(x) = Σ α_i K(x_i, x) − ρ, outside if f < 0, K = exp(−γ‖x−x′‖²). The weights add up to nu × n, each at most 1: flagged share ≤ nu ≤ support-vector share (loose when nu × n is small; predict can flag a few extra). Large gamma wraps single points. Scale the features first; set nu from the expected anomaly share.`
};
