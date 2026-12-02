// Lesson for clustering/gmm-soft: responsibilities as Bayes' rule, and K-means as the hard, round limit of a Gaussian mixture.
module.exports = {
  idea: `A Gaussian mixture does not force a point into one group. It gives every point a <b>responsibility</b> for each component: the probability, by Bayes' rule, that this component made the point. Shrink the components and the responsibilities snap to 0 and 1. That is K-means.`,
  why: `K-means says a customer is in group 2, full stop. A customer halfway between two groups is not really "group 2": the honest answer is "about 50-50". Hard labels hide this, so you act with full confidence on weak evidence. Responsibilities tell you how sure to be, and which points deserve a second look.`,
  analogy: `Two tea stalls stand on a street. A busy stall has more regulars (its <b>weight</b>) and a stall with a scattered crowd reaches wider (its <b>covariance</b>). You see a person at one spot. Which stall did she come from? Next to stall A: A, almost surely. At the midpoint: 50-50, unless one stall is busier. Now make every crowd huddle at its own stall: only the nearest stall can explain her. That is K-means.`,
  vocab: [
    [`Component`, `One bell-shaped cloud (a Gaussian) of the mixture, with a centre <span class="eq">μ</span>, a shape <span class="eq">Σ</span> (covariance) and a weight <span class="eq">π</span>. The stars and ellipses on the page.`],
    [`Weight π`, `The share of all points that this component is expected to make. The weights add up to 1.`],
    [`Density N(x | component)`, `How likely the component is to produce a point at x. High near its centre, falling off like a bell. The page shows it in the "density" column.`],
    [`Responsibility r`, `The probability that a given component made a given point, after seeing where the point is. The responsibilities of one point add up to 1.`],
    [`Bayes' rule`, `New belief = (prior × evidence) ÷ total. Here: <span class="eq">r = (π × density) ÷ Σ (π × density)</span>.`],
    [`Unsure point`, `On this page: a point whose largest responsibility is below 0.8. The model cannot say which component made it.`],
    [`Effective count N<sub>k</sub>`, `The sum of the responsibilities of component k. It is the number of points the component "owns", and it need not be a whole number.`],
    [`Hard assignment`, `Every point gets exactly one label (responsibility 1 for one component, 0 for the others). K-means gives only these.`]],
  steps: [
    { h: `The problem with a hard label`, p: `Two groups of customers touch in the middle. K-means draws one straight line halfway between its two centres and puts every point on one side. A point just left of the line and a point just right of it get different labels, though they sit almost on top of each other. The label says nothing about how close the call was.` },
    { h: `A mixture of bell-shaped clouds`, p: `Describe the data as K clouds. Component k has a centre <span class="eq">μ<sub>k</sub></span>, a covariance <span class="eq">Σ<sub>k</sub></span> (spread, stretch and tilt, the sliders on the page) and a weight <span class="eq">π<sub>k</sub></span>. The chance of seeing a point at x is the <b>mixture density</b> <span class="eq">p(x) = Σ π<sub>k</sub> · N(x | μ<sub>k</sub>, Σ<sub>k</sub>)</span>.` },
    { h: `Turn the question around`, p: `The mixture says how likely each component is to <i>make</i> a point. You want the reverse: given the point, which component made it? Bayes' rule does this. The prior is the weight <span class="eq">π<sub>k</sub></span>, the evidence is the density at the point. <span class="eq">r<sub>k</sub> = π<sub>k</sub> N(x | μ<sub>k</sub>, Σ<sub>k</sub>) ÷ Σ<sub>j</sub> π<sub>j</sub> N(x | μ<sub>j</sub>, Σ<sub>j</sub>)</span>. This is the responsibility.` },
    { h: `Read it on the page`, p: `Click "Most unsure point" on the default sample: point 91 at (0.01, −1.48). Both weights are 0.50. The densities are 0.0192 and 0.0199, so weight × density is 0.0096 and 0.0100, the total is 0.0196, and the responsibilities are <b>0.491</b> and <b>0.509</b>. With equal weights the ratio of the densities decides, and the point is almost the same distance from both centres.` },
    { h: `Which points are unsure?`, p: `Those where two components have similar weight × density: on the line between two centres, and anywhere the clouds overlap. A point far out to the left is not unsure: it is far from both centres, but the left component is still much more likely than the right one. On the default sample 39 of 200 points (19.5%) have a largest responsibility below 0.8.` },
    { h: `Weight and shape move the boundary`, p: `The boundary is where two responsibilities are equal. With equal weights and equal round clouds it is halfway between the centres. A heavier component wins more of the overlap: set the weight of component 1 to 0.80 and 90.5% of the points keep the label of their nearest centre, the rest go to the heavy component. A stretched component claims points along its long axis. That is why a mixture can fit tilted groups and K-means cannot.` },
    { h: `Shrink the clusters`, p: `Multiply every covariance by s. The density of a point at distance d from a round component is proportional to <span class="eq">e<sup>−d² / (2sσ²)</sup></span>. A small s magnifies every difference in distance, so the nearest component wins everything. At s = 0.01 on the default sample the unsure share is 0.0%. The likelihood is far worse (−17,855.1 against −600.3), because thin clouds explain the points badly: shrinking is a different, harder model, not a better fit.` },
    { h: `K-means is the hard limit`, p: `K-means is the mixture with <b>equal weights, equal round covariances and s shrunk to 0</b>. Then the winner is the nearest centre. Put the centres at the K-means centres and the page reads "Same label as a K-means fit" 100.0% at every s. Break one assumption (unequal weights, stretched clouds) and the winner is the component with the smallest distance measured in its own standard deviations. That is not the nearest centre, and the agreement stays below 100%.` }],
  example: {
    title: `three points, by hand, on the two-blob page`,
    setup: `Two round components of spread σ = 0.85 (variance 0.7225), centres (−1.15, 0) and (1.15, 0), weights 0.5 and 0.5. These are the starting components of "Two touching blobs". For a round 2-D bell, the density at squared distance d² is <span class="eq">N = 1 ÷ (2πσ²) × e<sup>−d² ÷ 2σ²</sup></span>, and <span class="eq">1 ÷ (2π × 0.7225) = 0.22028</span>.`,
    table: { head: [`Point`, `d₁² (to centre 1)`, `d₂² (to centre 2)`, `N₁`, `N₂`, `r₁`, `r₂`], rows: [
      [`(−1.15, 0)`, `0`, `5.29`, `0.22028`, `0.00566`, `0.9749`, `0.0251`],
      [`(0, 0)`, `1.3225`, `1.3225`, `0.08821`, `0.08821`, `0.5000`, `0.5000`],
      [`(0.5, 0.5)`, `2.9725`, `0.6725`, `0.02816`, `0.13831`, `0.1691`, `0.8309`]] },
    walk: [
      `Take the point (0.5, 0.5). Squared distance to centre 1: <span class="eq">(0.5 + 1.15)² + 0.5² = 2.7225 + 0.25 = 2.9725</span>. To centre 2: <span class="eq">(0.5 − 1.15)² + 0.5² = 0.4225 + 0.25 = 0.6725</span>.`,
      `Densities. <span class="eq">2σ² = 1.445</span>. Centre 1: <span class="eq">0.22028 × e<sup>−2.9725 ÷ 1.445</sup> = 0.22028 × e<sup>−2.0571</sup> = 0.22028 × 0.12782 = 0.02816</span>. Centre 2: <span class="eq">0.22028 × e<sup>−0.4654</sup> = 0.22028 × 0.62789 = 0.13831</span>.`,
      `Multiply by the weights (0.5 each): 0.01408 and 0.06916. The total is <span class="eq">0.01408 + 0.06916 = 0.08324</span>.`,
      `Divide: <span class="eq">r₁ = 0.01408 ÷ 0.08324 = 0.1691</span> and <span class="eq">r₂ = 0.06916 ÷ 0.08324 = 0.8309</span>. The point is closer to centre 2, so component 2 owns most of it, but component 1 keeps 17%.`,
      `The point (0, 0) is the same distance from both centres, so both densities are 0.08821 and the responsibilities are exactly the weights, 0.5 and 0.5. Change the weights to 0.8 and 0.2 and the same point gets 0.8000 and 0.2000. Point (0.5, 0.5) moves to 0.4488 and 0.5512.`,
      `Shrink: multiply the variance by s = 0.1, so 2σ² becomes 0.1445. The exponents become −20.57 and −4.654, a gap of 15.9, so the ratio of the densities is about <span class="eq">e<sup>15.9</sup></span>, and <span class="eq">r₂ = 1.0000</span>. The soft answer 0.83 has become the hard answer 1.`],
    result: `Responsibilities add up to 1 for every point. A point on a centre gets about 0.97 for it, the midpoint gets the weights, and the point at (0.5, 0.5) leans 0.83 to component 2. Shrinking the clouds to s = 0.1 turns that 0.83 into 1.0000.` },
  read: [
    [`Stars with a number`, `The centres of the components. Drag one, or click the plot and use the arrow keys (shift for bigger steps). The dashed ring marks the selected component.`],
    [`Solid and dashed ellipses`, `One and two standard deviations of each component. The solid ellipse holds about 39% of a component's points, the dashed one about 86%.`],
    [`Colour of a point`, `A blend of the component colours, weighted by the responsibilities. Pure blue or orange: sure. Muddy purple: unsure. Colours blend on "Soft (blend)"; "Hard (top component)" paints each point with its top component only.`],
    [`Marker shape`, `The shape of the top component (circle for component 1, triangle for 2, square for 3), so colour is never the only clue.`],
    [`Heavy outline on a point`, `An unsure point: largest responsibility below 0.8. The outline is dark in the light theme and light in the dark theme.`],
    [`Shaded background`, `The blend colour a point would get at that spot. It shows where the boundary between components lies. Switch it off with "Shade the regions behind the points".`],
    [`Readout: Total log-likelihood`, `The sum, over points, of the log of the mixture density. Higher (closer to zero) means the components explain the points better.`],
    [`Readout: Unsure points`, `The share of points with largest responsibility below 0.8, with the count.`],
    [`Readout: Effective counts N_k`, `The sum of each component's responsibilities.`],
    [`Readouts: Same label as nearest-centre rule / as a K-means fit`, `How many points keep the label they would get by the K-means rule with your centres, or from a K-means fit on these points (group numbers matched).`],
    [`"One point" table`, `Weight, density, weight × density and responsibility for the chosen point. Click a point, or use "Most unsure point" and "Next point".`],
    [`Lower plot`, `For your components, how the unsure share (orange) and the agreement with the nearest-centre rule (blue, dashed) change with s. The vertical line is the current s.`]],
  experiments: [
    { do: `Keep "Two touching blobs" and the first sample. Press <b>Most unsure point</b> and read the table.`, see: `Point 91 at (0.01, −1.48): weights 0.50 and 0.50, densities 0.0192 and 0.0199, responsibilities 0.491 and 0.509. The readout "Unsure points" says 19.5% (39 of 200).`, why: `The point is almost the same distance from both centres, so weight × density is almost equal, and Bayes' rule splits the credit almost evenly.` },
    { do: `Drag star 2 as far to the right as the plot allows (it stops at x = 3.69).`, see: `"Unsure points" falls from 19.5% to 10.5% (21 of 200), but "Total log-likelihood" falls from −600.3 to −817.8, and "Same label as a K-means fit" falls from 95.5% to 62.5%.`, why: `Fewer points sit between the components, so fewer are unsure. But component 2 now sits where almost no points are. Being sure is not being right: the model is more confident and fits worse.` },
    { do: `Press "Reset components". Move the slider <b>Multiply every covariance by s</b> to 0.50, then 0.10, then 0.01.`, see: `Unsure points: 10.5%, 2.5%, then 0.0%. Total log-likelihood: −656.8, −1,812.0, −17,855.1. "Same label as nearest-centre rule" stays at 100.0%. Component colours turn pure.`, why: `Thin components give a point a large distance in standard deviations to every centre but one. Responsibilities go to 0 and 1. The likelihood collapses because thin clouds explain the spread of the points badly.` },
    { do: `Press "Make them round and equal", then "Move centres to the K-means centres". Move the s slider to 1.00, 0.10 and 0.03.`, see: `"Same label as a K-means fit" reads 100.0% at every s. "Unsure points" reads 17.0% at s = 1.00, 1.5% at s = 0.10 and 0.0% at s = 0.03 (and below).`, why: `Equal weights, equal round clouds and K-means centres: the top component of every point is its nearest centre, which is exactly the K-means label. Shrinking only removes the doubt.` },
    { do: `Choose "Three blobs, one overlapping", press <b>Fit (EM)</b>, then move s to 0.01.`, see: `Weights become about 0.47, 0.28 and 0.25. At s = 1.00 "Same label as nearest-centre rule" reads 93.8% and "Same label as a K-means fit" 87.9%. At s = 0.01 they read 93.3% and 87.5%, and unsure points fall to 0.4% (1 of 240). Press "Make them round and equal" and "Move centres to the K-means centres": both go to 100.0%.`, why: `The fitted components differ in weight and shape. Shrinking still makes every responsibility 0 or 1, but the winner is the component with the smallest distance in its own standard deviations, which is not always the nearest centre.` },
    { do: `Choose "Tilted clusters" (components start round, on the true centres). Note the log-likelihood, then press <b>Fit (EM)</b>.`, see: `"Total log-likelihood" rises from −768.1 to −644.4. The ellipses stretch (about 4.2, 3.1 and 2.1 times longer than wide) and tilt to follow the groups.`, why: `Round components cannot match long thin groups. Letting each component have its own stretch and tilt (a full covariance) gives a much better fit, which the likelihood rewards.` }],
  remember: [
    { tag: `Formula in words`, text: `<b>Responsibility = my share of the total.</b> Weight × density for this component, divided by weight × density added over all components.` },
    { tag: `Sanity check`, text: `The responsibilities of one point always add to 1, and the effective counts N<sub>k</sub> add to the number of points. Equal densities give responsibilities equal to the weights.` },
    { tag: `Picture`, text: `Unsure points live in the <b>overlap</b>, on the line between two centres. A point far out is not unsure just because it is far: what matters is which component is relatively closer.` },
    { tag: `Rule of thumb`, text: `K-means is a mixture with <b>equal weights, equal round clouds, shrunk to zero</b>. If your groups are round and equal, the two give similar answers. If not, the mixture can do more.` },
    { tag: `Trick`, text: `A confident model is not a correct one. Look at the log-likelihood as well as the unsure share: shrinking makes everything sure and the likelihood terrible.` },
    { tag: `Link to code`, text: `<code>predict_proba</code> returns the responsibilities (rows add to 1). <code>predict</code> returns their argmax, the hard label.` }],
  mistakes: [
    { wrong: `"A responsibility of 0.83 means this point is 83% in cluster 2, as a fact about the point."`, right: `It is the <b>model's belief</b>, given its centres, spreads and weights. With a wrong model the number is confidently wrong. Check the fit, not just the numbers.` },
    { wrong: `"Smaller s fits the data better because the model becomes sure."`, right: `Sure is not the same as good. On the default sample the log-likelihood falls from −600.3 to −17,855.1 at s = 0.01. Shrinking is a different, hard model.` },
    { wrong: `"A Gaussian mixture and K-means always give the same labels."`, right: `Only when the components are round, equal in weight and spread, and the centres match. With stretched or unequal components the labels differ (93.8% and 87.9% agreement in experiment 5).` },
    { wrong: `"Points far from every centre must be the unsure ones."`, right: `Responsibility compares components with each other. A far point on the left is still much closer to the left component, so it can be 99% sure. Unsure points sit between components.` }],
  code: [
    {
      title: `Fit a mixture and read the responsibilities`,
      py: `import numpy as np
from sklearn.mixture import GaussianMixture

rng = np.random.default_rng(0)                          # seeded: the output never changes
X = np.vstack([rng.normal([-1.15, 0], 0.85, (100, 2)),  # blob on the left
               rng.normal([1.15, 0], 0.85, (100, 2))])  # blob on the right, touching it

gm = GaussianMixture(n_components=2, covariance_type="full", n_init=10, random_state=0).fit(X)
resp = gm.predict_proba(X)                              # one row per point, one column per component
print("weights:", np.round(gm.weights_, 2), "means:", np.round(gm.means_, 2).tolist())
print("first row:", np.round(resp[0], 3), "sum:", resp[0].sum().round(3))
print("share unsure (max resp < 0.8):", round(float((resp.max(axis=1) < 0.8).mean()), 3))`,
      out: `weights: [0.55 0.45] means: [[0.93, 0.02], [-1.33, 0.03]]
first row: [0.076 0.924] sum: 1.0
share unsure (max resp < 0.8): 0.14`,
      walk: [
        [`np.random.default_rng(0)`, `A seeded random generator, so every run draws the same points. <code>rng.normal(mean, sd, size)</code> draws bell-shaped values around <code>mean</code>.`],
        [`np.vstack([...])`, `Stacks the two blobs on top of each other into one table with 200 rows (points) and 2 columns (features).`],
        [`GaussianMixture(n_components=2, covariance_type="full", n_init=10, random_state=0)`, `The model. <code>n_components</code> is K. <code>"full"</code> lets every component have its own tilt and stretch. <code>n_init=10</code> runs EM from 10 starts and keeps the best, because EM can get stuck. <code>random_state</code> fixes the random choices.`],
        [`.fit(X)`, `Runs EM. It learns <code>weights_</code>, <code>means_</code> and <code>covariances_</code> (names that end in an underscore are results of fitting). Component numbers are arbitrary: here component 0 is the right blob.`],
        [`gm.predict_proba(X)`, `The responsibilities: an array with one row per point and one column per component. Each row adds to 1.`],
        [`resp.max(axis=1) < 0.8`, `<code>max(axis=1)</code> takes the largest value in each row, the top responsibility. Comparing with 0.8 gives True for unsure points, and <code>.mean()</code> turns the Trues into a share.`]],
      tip: `The share you get here (0.14) differs from the page's 19.5% because the page uses the true generating components, while scikit-learn fits its own to a different random sample.`
    },
    {
      title: `K-means as the hard limit: shrink round, equal components`,
      py: `import numpy as np
from sklearn.cluster import KMeans

rng = np.random.default_rng(0)
X = np.vstack([rng.normal([-1.15, 0], 0.85, (100, 2)), rng.normal([1.15, 0], 0.85, (100, 2))])
km = KMeans(2, n_init=10, random_state=0).fit(X)
d2 = ((X[:, None, :] - km.cluster_centers_[None]) ** 2).sum(axis=2)  # squared distance to each centre
var0 = km.inertia_ / X.size                  # one shared variance: mean squared distance per coordinate
for s in [1, 0.1, 0.01]:
    logp = -d2 / (2 * s * var0)              # equal weights, equal variances: only the distance is left
    r = np.exp(logp - logp.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    print(s, "unsure:", round(float((r.max(1) < 0.8).mean()), 3), "same as KMeans:", bool((r.argmax(1) == km.labels_).all()))`,
      out: `1 unsure: 0.12 same as KMeans: True
0.1 unsure: 0.005 same as KMeans: True
0.01 unsure: 0.0 same as KMeans: True`,
      walk: [
        [`KMeans(2, n_init=10, random_state=0).fit(X)`, `The hard clustering. <code>cluster_centers_</code> are the means and <code>labels_</code> the hard labels.`],
        [`d2 = ((X[:, None, :] - centres[None]) ** 2).sum(axis=2)`, `Subtracting a (200, 1, 2) array and a (1, 2, 2) array gives every point minus every centre; squaring and summing over the last axis gives the squared distance, shape (200, 2).`],
        [`var0 = km.inertia_ / X.size`, `<code>inertia_</code> is the total squared distance to the centres, and <code>X.size</code> counts all 400 numbers, so this is the average squared distance per coordinate: one shared variance for both components.`],
        [`logp = -d2 / (2 * s * var0)`, `The log of weight × density for round clouds. The weights are equal and the variances are equal, so every term except the distance cancels when you divide. Shrinking by s divides the variance by 1/s.`],
        [`np.exp(logp - logp.max(1, keepdims=True))`, `Subtracting the row maximum first keeps the exponentials from underflowing to 0 at s = 0.01. Dividing by the row sum then gives responsibilities that add to 1.`],
        [`r.argmax(1) == km.labels_`, `Compares the top component of every point with the K-means label. <code>.all()</code> is True only if every one of the 200 points agrees.`]],
      tip: `At s = 1 the same rule already gives the K-means labels: shrinking does not change who wins, it only removes the doubt (unsure falls from 0.12 to 0.0).`
    }],
  check: [
    { q: `A point has weight × density equal to 0.01 for component 1 and 0.03 for component 2. What is its responsibility for component 1?`, options: [`0.25`, `0.33`, `0.75`, `0.01`], answer: 0, why: `The total is 0.01 + 0.03 = 0.04, so r₁ = 0.01 ÷ 0.04 = 0.25 and r₂ = 0.75. Dividing 0.01 by 0.03 (0.33) forgets that responsibilities add to 1.` },
    { q: `Which description fits K-means, seen as a Gaussian mixture?`, options: [`Equal weights, equal round covariances, and covariances shrunk until every responsibility is 0 or 1`, `Full covariances fitted by EM with n_init = 10`, `One component with a very large covariance`, `Components with weights that are all 0.5 for every point`], answer: 0, why: `With equal weights and equal round covariances the winner is the nearest centre. Shrinking the covariances makes the responsibility of the winner 1 and every other 0.` },
    { q: `On the two-blob page you move "Multiply every covariance by s" from 1 to 0.01 and change nothing else. What happens?`, options: [`The unsure share goes to about 0% and the total log-likelihood falls sharply`, `The unsure share goes to about 0% and the total log-likelihood rises`, `The unsure share rises because the components get thinner`, `Nothing changes because the centres did not move`], answer: 0, why: `Thin components make every point far, in standard deviations, from all but one centre, so responsibilities become 0 or 1 (unsure 0.0%). The thin clouds explain the data badly, so the log-likelihood falls from −600.3 to −17,855.1.` }],
  teachback: { prompt: `In two sentences, explain to a friend what a responsibility is and how K-means is related to it.`, model: `A responsibility is the probability, by Bayes' rule, that a component made a point: its weight times its density at the point, divided by the same quantity added over all components. K-means is the special case with equal weights and equal round components shrunk so far that every responsibility is 0 or 1, so each point goes to its nearest centre.` },
  cheat: `Responsibility r<sub>ik</sub> = π<sub>k</sub> N(x<sub>i</sub> | μ<sub>k</sub>, Σ<sub>k</sub>) ÷ Σ<sub>j</sub> π<sub>j</sub> N(x<sub>i</sub> | μ<sub>j</sub>, Σ<sub>j</sub>): Bayes' rule, rows add to 1. Unsure points sit in the overlap. Multiply every covariance by s → 0 and r becomes 0 or 1. With equal weights and equal round clouds that is K-means (nearest centre).`
};
