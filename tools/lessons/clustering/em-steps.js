// Lesson for clustering/em-steps: the EM algorithm on six customers (the class numbers), then in 2-D with local optima.
module.exports = {
  idea: `EM fits a mixture by repeating two easy steps. The <b>E-step</b> uses the current parameters to give every point a responsibility for each component. The <b>M-step</b> uses those responsibilities as weights to re-estimate the means, spreads and mixing weights. The log-likelihood never goes down.`,
  why: `You cannot compute the best means and spreads without knowing which component made which point, and you cannot assign points without knowing the components. EM breaks the circle: guess, assign softly, refit, repeat. On six customers it is flat after 5 iterations. The catch: it can stop on a plateau that is not the best one.`,
  analogy: `You see six customers standing along a street and you must place two tea stalls. First guess where the stalls are. Each customer then splits her loyalty between the stalls by distance: that is the E-step. Now move each stall to the loyalty-weighted average position of its customers, widen or narrow its crowd, and set its popularity: that is the M-step. With the new stalls, the loyalties change a little. Repeat until nothing moves.`,
  vocab: [
    [`E-step`, `<b>E</b>xpectation. With the parameters fixed, compute the responsibility of every component for every point. It changes no parameter.`],
    [`M-step`, `<b>M</b>aximisation. With the responsibilities fixed, compute the new means, spreads and weights that fit them best.`],
    [`Responsibility r<sub>ik</sub>`, `The probability that component k made point i, from Bayes' rule. Each row of responsibilities adds to 1.`],
    [`Effective count N<sub>k</sub>`, `<span class="eq">N<sub>k</sub> = Σ<sub>i</sub> r<sub>ik</sub></span>. The number of points that component k owns. The N<sub>k</sub> add to n.`],
    [`Mixing weight π<sub>k</sub>`, `<span class="eq">π<sub>k</sub> = N<sub>k</sub> ÷ n</span>: the share of the points that component k owns.`],
    [`Log-likelihood`, `The sum, over points, of the log of the mixture density <span class="eq">Σ π<sub>k</sub> N(x | μ<sub>k</sub>, σ<sub>k</sub>)</span>. EM raises it at every iteration. It is negative here, and closer to zero is better.`],
    [`Convergence`, `Stop when the log-likelihood changes by less than a tolerance (the page uses 0.000001 in Mode A and 0.0001 in Mode B).`],
    [`Local optimum`, `A plateau of the log-likelihood that EM cannot leave because every small move makes it worse, even though a higher plateau exists elsewhere.`]],
  steps: [
    { h: `The chicken-and-egg problem`, p: `Six customers have typical basket sizes x = 1, 2, 3, 6, 9 and 11 items. You think there are two groups, small and large baskets. If you knew which customer belonged to which group, the means and spreads would be easy: average each group. If you knew the means and spreads, the groups would be easy: compare the densities. You know neither.` },
    { h: `Start from a guess`, p: `Take means <span class="eq">μ = (2, 8)</span>, spreads <span class="eq">σ = (2, 2)</span> and weights <span class="eq">π = (0.5, 0.5)</span>. These are the starting values of the page. The log-likelihood of this guess is −15.5653: the sum of the logs of the six row totals of the E-step table.` },
    { h: `E-step: who made whom?`, p: `For every customer compute <span class="eq">π<sub>k</sub> × N(x | μ<sub>k</sub>, σ<sub>k</sub>)</span> for both groups, add the two, and divide each by the total. For the customer at 6 this is 0.0135 and 0.0605, total 0.0740, so <b>r₁ = 0.1824</b> and r₂ = 0.8176. The other five give 0.9975, 0.9890, 0.9526, 0.0025 and 0.0001 for group 1.` },
    { h: `M-step: refit using those weights`, p: `Every customer counts for a group as much as her responsibility. <span class="eq">N<sub>k</sub> = Σ r</span>: 3.1241 and 2.8759. <span class="eq">μ<sub>k</sub> = Σ r·x ÷ N<sub>k</sub></span>: 2.2251 and 8.7099. <span class="eq">σ<sub>k</sub> = √(Σ r·(x − μ<sub>k</sub>)² ÷ N<sub>k</sub>)</span>: 1.2449 and 2.1682. <span class="eq">π<sub>k</sub> = N<sub>k</sub> ÷ 6</span>: 0.5207 and 0.4793.` },
    { h: `The log-likelihood only goes up`, p: `After one iteration it is −14.6320, then −14.2532, −14.1999, −14.1998, −14.1998. Why can it not fall? The E-step builds a guess about who made whom that is exactly right at the current parameters. The M-step then finds the parameters that fit that guess best, so the true log-likelihood cannot drop below where it started. Flat means converged.` },
    { h: `Where it stops`, p: `After 8 iterations the parameters are <span class="eq">μ = (1.9920, 8.6095)</span>, <span class="eq">σ = (0.8152, 2.1250)</span>, <span class="eq">π = (0.4951, 0.5049)</span>. Group 1 has become tight around 1, 2 and 3, and group 2 wide around 6, 9 and 11. The customer at 6 now has responsibility 0.0000 for group 1: she was pulled into group 2 as that group's mean and spread adapted.` },
    { h: `EM only climbs, so the start matters`, p: `EM goes uphill from where it starts and stops on the first plateau. Start both means at 5 and the two groups stay identical forever (log-likelihood −16.3340, both means 5.3333). In 2-D, ten random starts on three round blobs typically give 8 to 10 runs at the best value and the others stuck tens of units lower. Use several starts (<code>n_init</code>) or a K-means start, and keep the best.` },
    { h: `K-means is the hard case of EM`, p: `Make the responsibilities hard (1 for the nearest centre, 0 for the others) and keep all spreads equal and round. The E-step becomes "assign every point to its nearest centre" and the M-step becomes "move each centre to the mean of its points". That is exactly K-means. EM is the soft version, with weights and spreads that can differ.` }],
  example: {
    title: `one full EM iteration on six customers`,
    setup: `Customers x = 1, 2, 3, 6, 9, 11. Start: <span class="eq">μ = (2, 8)</span>, <span class="eq">σ = (2, 2)</span>, <span class="eq">π = (0.5, 0.5)</span>. The density is <span class="eq">N(x | μ, σ) = 1 ÷ (σ√(2π)) × e<sup>−(x−μ)² ÷ 2σ²</sup></span> and <span class="eq">1 ÷ (2 × 2.5066) = 0.19947</span>.`,
    table: { head: [`x`, `π₁ × N₁`, `π₂ × N₂`, `Row total`, `r₁`, `r₂`], rows: [
      [`1`, `0.0880`, `0.0002`, `0.0882`, `0.9975`, `0.0025`],
      [`2`, `0.0997`, `0.0011`, `0.1008`, `0.9890`, `0.0110`],
      [`3`, `0.0880`, `0.0044`, `0.0924`, `0.9526`, `0.0474`],
      [`6`, `0.0135`, `0.0605`, `0.0740`, `0.1824`, `0.8176`],
      [`9`, `0.0002`, `0.0880`, `0.0882`, `0.0025`, `0.9975`],
      [`11`, `0.0000`, `0.0324`, `0.0324`, `0.0001`, `0.9999`]] },
    walk: [
      `Customer at 6, group 1. Distance to the mean 2 is 4, squared 16. <span class="eq">2σ² = 8</span>. Density = <span class="eq">0.19947 × e<sup>−16 ÷ 8</sup> = 0.19947 × 0.13534 = 0.02700</span>. Times the weight 0.5: <b>0.0135</b>.`,
      `Customer at 6, group 2. Distance to the mean 8 is −2, squared 4. Density = <span class="eq">0.19947 × e<sup>−4 ÷ 8</sup> = 0.19947 × 0.60653 = 0.12099</span>. Times 0.5: <b>0.0605</b>.`,
      `Row total <span class="eq">0.0135 + 0.0605 = 0.0740</span>. Responsibility for group 1: <span class="eq">0.0135 ÷ 0.0740 = 0.1824</span>. Shortcut (equal weights and spreads): <span class="eq">1 ÷ (1 + e<sup>(16 − 4) ÷ 8</sup>) = 1 ÷ (1 + e<sup>1.5</sup>) = 0.1824</span>.`,
      `Log-likelihood: add the natural logs of the six row totals. With the unrounded totals from the page this is <b>−15.5653</b> (the four-decimal totals shown in the table give −15.5658, so keep more digits when you check it).`,
      `M-step, group 1. <span class="eq">N₁ = 0.9975 + 0.9890 + 0.9526 + 0.1824 + 0.0025 + 0.0001 = 3.1241</span>. <span class="eq">Σ r₁·x = 6.9514</span>, so <span class="eq">μ₁ = 6.9514 ÷ 3.1241 = 2.2251</span>.`,
      `Spread. With the new mean, <span class="eq">Σ r₁·(x − 2.2251)² = 4.8418</span>, so <span class="eq">σ₁ = √(4.8418 ÷ 3.1241) = 1.2449</span>. Weight: <span class="eq">π₁ = 3.1241 ÷ 6 = 0.5207</span>. Group 2 gives 8.7099, 2.1682 and 0.4793 the same way (N₂ = 2.8759).`,
      `With the new parameters the log-likelihood is <b>−14.6320</b>, up from −15.5653.`],
    result: `After one iteration μ = (2.2251, 8.7099), σ = (1.2449, 2.1682), π = (0.5207, 0.4793) and the log-likelihood rose by 0.9333. Further iterations give −14.2532, −14.1999, −14.1998 and then no visible change.` },
  read: [
    [`Blue and orange curves`, `Weight × bell-curve density of each group (π × N). Their heights show how much of the crowd each group explains at that x.`],
    [`Dashed black curve`, `The sum of the two curves: the mixture density. The log-likelihood is the sum of its log at the six customers.`],
    [`Stars on dashed vertical lines`, `The group means μ₁ and μ₂, labelled with their current value.`],
    [`Six markers on the baseline`, `The customers. Grey before the first E-step. After it, coloured by their responsibilities (a blend of blue and orange) with the shape of the top group. The customer at x = 6 has a thick outline.`],
    [`Numbers above the markers`, `The responsibility for group 1 from the last E-step, to 2 decimals.`],
    [`Buttons E-step, M-step, Run one iteration, Run to convergence, Reset`, `E-step is enabled when the next step is an E-step, M-step when the next step is an M-step. The line under the buttons says which is next.`],
    [`E-step table`, `The weight × density for each group, the row total and the responsibilities. The "Sum" row shows N₁ and N₂.`],
    [`Arithmetic card`, `One row of the table redone with ordinary arithmetic. Choose the customer. It shows the sigmoid shortcut while the weights and spreads are equal.`],
    [`M-step table`, `The weighted sums that become the new μ, σ and π. Appears after an E-step and says whether the M-step has been applied.`],
    [`Log-likelihood plot`, `One point per iteration (0 = the starting parameters). It never goes down.`],
    [`Mode B: ellipses, stars, dashed paths`, `The components in 2-D at 1 and 2 standard deviations, their means, and where each mean has been. Points are grey until the first E-step, then coloured by responsibility. After an M-step the colours are out of date until the next E-step.`],
    [`Mode B: dot strip`, `The final log-likelihood of each of the 10 random starts. A green circle reached the best value (within 0.5), an orange triangle stopped lower, the blue diamond is one K-means start.`]],
  experiments: [
    { do: `Mode A with the default sliders (μ₁ = 2.0, μ₂ = 8.0, customer at x = 6.0). Press <b>E-step</b>, then <b>M-step</b>, then <b>Run one iteration</b> three times.`, see: `After the E-step: responsibility 0.1824 for the customer at 6. After the M-step: iteration 1, log-likelihood −14.6320 (change +0.9333), μ = 2.2251 / 8.7099, σ = 1.2449 / 2.1682, π = 0.5207 / 0.4793. Then −14.2532, −14.1999, −14.1998.`, why: `These are the class numbers. The first iteration does most of the work: the guess was good but the spreads of 2 were too wide for the tight group of 1, 2, 3.` },
    { do: `Press Reset. Move <b>Move the customer who sits at 6</b> to x = 5.0, then press <b>E-step</b>. Repeat with x = 4.0, 7.0 and 8.0.`, see: `Responsibility for group 1: 0.5000 at x = 5.0, 0.8176 at 4.0, 0.0474 at 7.0 and 0.0110 at 8.0.`, why: `x = 5 is exactly halfway between the means 2 and 8, so the two distances are equal and both groups get 0.5. The responsibility follows an S-shape (a sigmoid) in the position.` },
    { do: `With the customer at x = 6.0, set both starting means to 5.0 and press <b>Run to convergence</b>. Then set μ₂ to 5.1 and press it again.`, see: `With equal means: iteration 2, log-likelihood −16.3340, both means 5.3333, both σ = 3.6818, and no further change. With μ₂ = 5.1 EM splits the groups: it needs 40 iterations and ends at −14.1998 with μ = 1.9920 / 8.6093.`, why: `When both groups start identical, every responsibility is 0.5 and the M-step gives both groups the same parameters. The symmetry is never broken. A tiny difference grows slowly.` },
    { do: `With the customer at x = 6.0, set μ₁ = 12.0 and μ₂ = 0.0 (the groups named the other way round) and press <b>Run to convergence</b>.`, see: `It ends at the same log-likelihood, −14.1998, after 10 iterations, with the means swapped: μ₁ = 8.6096 and μ₂ = 1.9920.`, why: `The names "group 1" and "group 2" are arbitrary. The model is the same; only the labels are exchanged.` },
    { do: `Set μ₁ = 8.0, μ₂ = 12.0 and move the customer who sits at 6 to x = 11.0. Press <b>Run to convergence</b>.`, see: `After 8 iterations the page warns that a group has collapsed: group 2 has σ near 0 because two customers sit at exactly 11, and the log-likelihood would grow without limit.`, why: `A group that fits two identical points has zero spread, so its density is infinite there. This is why scikit-learn adds <code>reg_covar</code> to every variance. The page uses 0 so that the by-hand numbers are exact.` },
    { do: `Switch to <b>B: 2-D cloud</b> (three round blobs, K = 3, start from Random points). Press <b>E-step</b>, <b>M-step</b>, then <b>Run to convergence</b>. Then press <b>10 random starts</b>.`, see: `Log-likelihood −529.09 at the start, −463.37 after one iteration, −456.41 after 5. The ten starts: 9 end at −456.41, one (start 8) at −496.27, and the K-means start at −456.41. Choose "Start 8" in the list and press Run to convergence: it needs 61 iterations and stops at −496.27 with one component owning only 3.0 points.`, why: `Random starts can put two means in one blob and none in another. EM then climbs to a plateau that is 39.9 lower. Across many data sets and starts, K = 3 gives typically 8 to 10 good starts out of 10, and K = 2 only about 2 to 9.` }],
  remember: [
    { tag: `Picture`, text: `<b>E: guess who made whom. M: move the components to fit that guess. Repeat.</b> The E-step changes no parameter, and the M-step changes no responsibility.` },
    { tag: `Formula in words`, text: `New mean = weighted average of the points. New variance = weighted average of squared distances to the new mean. New weight = effective count ÷ n. The weights are the responsibilities.` },
    { tag: `Sanity check`, text: `Each row of responsibilities adds to 1. The N<sub>k</sub> add to n (3.1241 + 2.8759 = 6). The log-likelihood after each iteration must not fall (with <code>reg_covar</code> above 0 it may dip by a hair).` },
    { tag: `Rule of thumb`, text: `Never trust one run. Use <code>n_init</code> of 10 or more, or a K-means start, and keep the run with the highest log-likelihood. Compare the final values: a gap of tens means a stuck run.` },
    { tag: `Trick`, text: `On an exam, the equal-weight, equal-spread E-step is a sigmoid: <span class="eq">r₁ = 1 ÷ (1 + e<sup>(d₁² − d₂²) ÷ 2σ²</sup>)</span>. Work out the two squared distances, subtract, divide by 2σ².` },
    { tag: `Link to code`, text: `<code>GaussianMixture(max_iter=k)</code> runs exactly k iterations; <code>n_iter_</code>, <code>converged_</code> and <code>lower_bound_</code> (mean log-likelihood per point) report how it stopped.` }],
  mistakes: [
    { wrong: `"The E-step updates the means."`, right: `The E-step only computes responsibilities. The means, spreads and weights change in the <b>M-step</b>.` },
    { wrong: `"EM always finds the best possible mixture."`, right: `It finds <b>a</b> peak near its start. Ten random starts on three blobs gave 9 at −456.41 and one at −496.27. Run several starts and keep the best.` },
    { wrong: `"The log-likelihood should end near 0 or at a fixed target."`, right: `Its size depends on the data (−14.1998 for six customers, −456.41 for 150 points). Only compare values for the same data and the same number of points, and call it converged when it stops changing.` },
    { wrong: `"Starting both means at the same place is fine, EM will sort it out."`, right: `Identical components get identical responsibilities forever. At 5.0 and 5.0 EM stops at −16.3340 with one blurred group. Start the components apart.` }],
  code: [
    {
      title: `One EM iteration written in NumPy`,
      py: `import numpy as np

x = np.array([1., 2., 3., 6., 9., 11.])
mu, sd, pi = np.array([2., 8.]), np.array([2., 2.]), np.array([.5, .5])

def pdf(x, m, s): return np.exp(-(x - m) ** 2 / (2 * s ** 2)) / (s * np.sqrt(2 * np.pi))
dens = np.stack([pi[k] * pdf(x, mu[k], sd[k]) for k in range(2)], axis=1)  # E-step: pi_k x N(x | mu_k, sd_k)
r = dens / dens.sum(axis=1, keepdims=True)                                 # responsibilities: row total = 1
Nk = r.sum(axis=0)                                                         # M-step: effective counts
mu2 = (r * x[:, None]).sum(axis=0) / Nk
sd2 = np.sqrt((r * (x[:, None] - mu2) ** 2).sum(axis=0) / Nk)
print("r1:", np.round(r[:, 0], 4).tolist(), "log-lik:", round(float(np.log(dens.sum(axis=1)).sum()), 4))
print("mu:", np.round(mu2, 4), "sd:", np.round(sd2, 4), "pi:", np.round(Nk / len(x), 4))`,
      out: `r1: [0.9975, 0.989, 0.9526, 0.1824, 0.0025, 0.0001] log-lik: -15.5653
mu: [2.2251 8.7099] sd: [1.2449 2.1682] pi: [0.5207 0.4793]`,
      walk: [
        [`pdf(x, m, s)`, `The bell-curve density written out: <code>exp(−(x−m)² / 2s²) / (s√2π)</code>. NumPy applies it to all six customers at once.`],
        [`np.stack([...], axis=1)`, `Builds a table with one row per customer and one column per group, holding weight × density. This is the E-step table of the page.`],
        [`dens / dens.sum(axis=1, keepdims=True)`, `Divides each row by its total. <code>axis=1</code> sums along the row; <code>keepdims=True</code> keeps the result as a column so the division lines up row by row. These are the responsibilities.`],
        [`r.sum(axis=0)`, `Adds down each column: the effective counts N₁ and N₂ (3.1241 and 2.8759).`],
        [`(r * x[:, None]).sum(axis=0) / Nk`, `<code>x[:, None]</code> turns x into a column so it multiplies each row of r. The column sums divided by N<sub>k</sub> are the weighted averages: the new means.`],
        [`np.log(dens.sum(axis=1)).sum()`, `The log of each row total, added up: the log-likelihood of the <i>old</i> parameters, −15.5653.`]],
      tip: `Wrap these lines in a loop that feeds mu, sd, pi back in, and you have the whole algorithm.`
    },
    {
      title: `The same iterations with GaussianMixture`,
      py: `import numpy as np
from sklearn.mixture import GaussianMixture

x = np.array([[1.], [2.], [3.], [6.], [9.], [11.]])
for it in [1, 2, 3, 4, 5]:
    gm = GaussianMixture(n_components=2, covariance_type="spherical", means_init=[[2.], [8.]],
                         precisions_init=[0.25, 0.25], weights_init=[.5, .5], reg_covar=0,
                         max_iter=it, tol=0).fit(x)          # stop after exactly it EM iterations
    ll = gm.score_samples(x).sum()                           # log-likelihood of the parameters now
    print(it, f"{ll:.4f}", np.round(gm.means_.ravel(), 4), np.round(gm.weights_, 4))`,
      out: `1 -14.6320 [2.2251 8.7099] [0.5207 0.4793]
2 -14.2532 [2.0471 8.6512] [0.5024 0.4976]
3 -14.1999 [1.9945 8.62  ] [0.4961 0.5039]
4 -14.1998 [1.9925 8.6126] [0.4953 0.5047]
5 -14.1998 [1.9922 8.6104] [0.4952 0.5048]`,
      walk: [
        [`means_init=[[2.], [8.]]`, `The starting means, one row per component. Without it scikit-learn starts from K-means.`],
        [`precisions_init=[0.25, 0.25]`, `A precision is 1 ÷ variance. With σ = 2 the variance is 4 and the precision is 0.25. <code>weights_init</code> sets the starting π.`],
        [`reg_covar=0`, `The default 1e-6 adds a tiny amount to every variance, which changes the fourth decimal. Zero reproduces the hand numbers exactly.`],
        [`max_iter=it, tol=0`, `<code>max_iter</code> caps the number of EM iterations; <code>tol=0</code> stops scikit-learn from stopping early. (It warns that it did not converge: that is expected here.)`],
        [`gm.score_samples(x).sum()`, `<code>score_samples</code> returns the log of the mixture density at every customer; the sum is the log-likelihood of the parameters after <code>it</code> iterations.`]],
      tip: `Row 1 is the first M-step: the same −14.6320, 2.2251 and 8.7099 as the page after one iteration.`
    },
    {
      title: `Local optima: one start each, then n_init=10`,
      py: `import numpy as np
from sklearn.mixture import GaussianMixture

rng = np.random.default_rng(1)
centres = np.array([[-2.1, -1.5], [2.1, -1.5], [0.0, 2.2]])
X = np.vstack([rng.normal(c, 0.65, (50, 2)) for c in centres])        # three round blobs, 150 points
best = [GaussianMixture(3, init_params="random_from_data", n_init=1, random_state=s).fit(X).lower_bound_ for s in range(10)]
print("one start each:", np.round(best, 3).tolist())
gm = GaussianMixture(3, init_params="random_from_data", n_init=10, random_state=0).fit(X)
print("n_init=10 keeps the best:", round(gm.lower_bound_, 3))`,
      out: `one start each: [-2.851, -2.851, -2.851, -2.851, -3.177, -2.851, -2.851, -2.851, -2.851, -2.851]
n_init=10 keeps the best: -2.851`,
      walk: [
        [`init_params="random_from_data"`, `Start with K random data points as the centres, as the page does in Mode B. The default <code>"kmeans"</code> starts from a K-means run.`],
        [`n_init=1`, `One EM run from one start. Different <code>random_state</code> values give different starts.`],
        [`.lower_bound_`, `The mean log-likelihood per point at the end of the best run. Nine starts reach −2.851 per point (that is −2.851 × 150 = −427.7 in total), one stops at −3.177.`],
        [`n_init=10`, `Runs 10 starts and keeps the one with the highest <code>lower_bound_</code>. A stuck run is simply thrown away.`]],
      tip: `Always compare the final lower bound across starts. A gap of 0.3 per point, as here, is a stuck run, not noise.`
    }],
  check: [
    { q: `What does the E-step compute?`, options: [`The responsibility of every component for every point, using the current parameters`, `The new means, spreads and weights, using the current responsibilities`, `The number of components K`, `The final cluster labels and nothing else`], answer: 0, why: `The E-step holds the parameters fixed and computes responsibilities by Bayes' rule. Updating the means, spreads and weights is the M-step.` },
    { q: `For one customer, π₁ × N₁ = 0.0135 and π₂ × N₂ = 0.0605. What is her responsibility for group 1?`, options: [`0.18`, `0.22`, `0.82`, `0.0135`], answer: 0, why: `The row total is 0.0135 + 0.0605 = 0.0740, so r₁ = 0.0135 ÷ 0.0740 = 0.1824. Dividing by 0.0605 alone (0.22) forgets that responsibilities add to 1.` },
    { q: `You start both group means at 5.0 with equal spreads and equal weights, and run EM to convergence. What happens?`, options: [`Both groups stay identical, the means end at 5.3333 and the log-likelihood is −16.3340`, `EM finds the best split anyway, with means near 2 and 8.6`, `The log-likelihood goes down at each iteration`, `EM fails with an error at the first E-step`], answer: 0, why: `Identical components give every customer responsibility 0.5 for each, so the M-step makes both components identical again: the average of all six customers, 5.3333. EM never breaks the tie.` }],
  teachback: { prompt: `In two sentences, explain what the E-step and the M-step do and why the log-likelihood never decreases.`, model: `The E-step uses the current means, spreads and weights to compute how responsible each component is for each point, and the M-step uses those responsibilities as weights to compute better means, spreads and weights. The E-step's guess is exactly right at the current parameters and the M-step picks the best parameters for that guess, so the log-likelihood can only stay the same or rise.` },
  cheat: `E-step: r<sub>ik</sub> = π<sub>k</sub> N(x<sub>i</sub>|μ<sub>k</sub>,σ<sub>k</sub>) ÷ the same summed over k. M-step: N<sub>k</sub> = Σ r, μ<sub>k</sub> = Σ r·x ÷ N<sub>k</sub>, σ<sub>k</sub>² = Σ r·(x−μ<sub>k</sub>)² ÷ N<sub>k</sub>, π<sub>k</sub> = N<sub>k</sub> ÷ n. The log-likelihood never falls. EM can stop on a local optimum: use n_init ≥ 10.`
};
