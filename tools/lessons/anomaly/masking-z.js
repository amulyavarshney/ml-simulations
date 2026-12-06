// Lesson for anomaly/masking-z: the z-score, the robust z-score and the IQR fences on the ten-price toy; masking and breakdown points.
module.exports = {
  idea: `The z-score measures distance from the mean in standard deviations. But an outlier drags the mean and the standard deviation towards itself, so it hides its own z-score. The median, the MAD and the quartiles hardly move, so rules built on them still see it.`,
  why: `Take ten prices where two are 41 and 40 lakh and eight are about 4. The z-score flags neither: z = 2.03 and 1.97. With n values no z can pass √(n − 1), so with ten prices the rule "above 3" can never fire. A check built on z would let both through. Robust rules fix this.`,
  analogy: `A teacher checks who arrives late. Eight students arrive within 5 minutes of 9:00 and two arrive 40 minutes late. The class average and the class spread now include those two, so 40 minutes no longer looks unusual next to the spread. A teacher who asks "what does the typical student do?" looks at the middle student, and the two late ones stand out at once.`,
  vocab: [
    [`z-score`, `<span class="eq">z = (x − mean) / sd</span>: how many standard deviations a value is from the mean. A common rule flags |z| above 3.`],
    [`Masking`, `Outliers hiding themselves: they inflate the mean and the standard deviation, so their own z-scores shrink.`],
    [`Median and MAD`, `The median is the middle value. The MAD (median absolute deviation) is the median of |x − median|: the typical distance from the middle.`],
    [`Robust z-score`, `<span class="eq">(x − median) / (1.4826 × MAD)</span>. The constant 1.4826 = 1 / 0.6745 makes the MAD comparable to a standard deviation for bell-shaped data. A common rule flags |robust z| above 3.5.`],
    [`Quartiles and IQR`, `Q1 and Q3 are the 25th and 75th percentiles. IQR = Q3 − Q1 is the width of the middle half of the values.`],
    [`Tukey fences`, `The limits Q1 − 1.5 IQR and Q3 + 1.5 IQR. A value outside them is flagged.`],
    [`Breakdown point`, `The share of bad values a rule can survive before it fails. The mean and sd: 0%, one outlier is enough. The IQR fences: 25%. The median and MAD: 50%.`],
    [`Population and sample sd`, `numpy <code>.std()</code> divides by n (population). pandas <code>.std()</code> divides by n − 1 (sample). The class uses the population sd; say which one you use.`]],
  steps: [
    { h: `The toy: ten prices`, p: `Ten asking prices in lakh, made up by us: 4.0, 4.2, 4.1, 3.9, 4.3, 4.1, 4.0, 4.2, 41.0, 40.0. Eight are ordinary. Two are far too high, perhaps a slipped digit. A good rule should flag exactly 41 and 40. We try three rules: the z-score, the robust z-score and the IQR fences.` },
    { h: `The z-score by hand`, p: `The mean is 113.8 / 10 = 11.38. The squared distances from the mean add up to 2,120.556, so the variance is 212.056 and the standard deviation (dividing by n, as numpy does) is 14.562. Then <span class="eq">z(41) = (41 − 11.38) / 14.562 = 2.034</span> and z(40) = 1.965. Both are below 3, so the rule flags nothing.` },
    { h: `Why they hide: masking`, p: `Without the two high prices the mean is 4.1 and the sd is 0.122. With them the mean is 11.38 and the sd is 14.562, about 119 times larger. The outliers stretch the ruler that measures them. This is <b>masking</b>: any rule built on the mean and the sd can be blinded by the very values it should catch.` },
    { h: `A ceiling on z`, p: `With n values, no |z| can pass <span class="eq">√(n − 1)</span> when you divide by n. For n = 10 that is 3.000, reached only when nine values are identical and one is far away. So with ten prices the rule "above 3" can never fire. With the pandas sd (n − 1) the ceiling is (n − 1) / √n = 2.846 and z(41) is 1.93. Raise the two outliers to 400 and z stays near 2.` },
    { h: `Robust z: median and MAD`, p: `Sort the prices: 3.9, 4.0, 4.0, 4.1, 4.1, 4.2, 4.2, 4.3, 40.0, 41.0. The median is (4.1 + 4.2) / 2 = 4.15. The distances |price − 4.15| have median 0.15: that is the MAD. Then <span class="eq">(41 − 4.15) / (1.4826 × 0.15) = 165.7</span>, and 161.2 for 40. Flag above 3.5. The two outliers do not move the median or the MAD.` },
    { h: `The IQR fences`, p: `Q1 = 4.025 and Q3 = 4.275 (numpy interpolates between neighbours), so IQR = 0.25. The fences are Q1 − 1.5 IQR = 3.65 and Q3 + 1.5 IQR = 4.65. A price outside them is flagged. 41 and 40 are far above 4.65, so both are flagged. The quartiles ignore the top quarter of the values, which is why the two outliers cannot move them.` },
    { h: `Every rule has a breaking point`, p: `Add a third high price, 39. Now 3 of 11 prices are high. The z of 41 is only 1.695. The IQR fences fail too: Q3 jumps to 21.65, the IQR becomes 17.6 and the upper fence 48.05, so nothing is flagged. The robust z still flags all three (124.1, 120.7 and 117.4). Breakdown points: z-score 0%, IQR 25%, median and MAD 50%.` },
    { h: `What the toy does not show`, p: `Ten prices are a toy. On normal data |z| above 3 flags 0.27% of values, the Tukey fences 0.70% and robust z above 3.5 flags 0.047%. On the price column of the 10,000 synthetic listings, skewed to the right, the three rules flag 220, 608 and 711 listings. And all three read one column: z and robust z flag none of the 45 planted bait prices, the fences flag 2. The next pages use several columns together.` }],
  example: {
    title: `the ten prices under three rules`,
    setup: `Prices in lakh: 4.0, 4.2, 4.1, 3.9, 4.3, 4.1, 4.0, 4.2, 41.0, 40.0 (made up). Mean 11.38, sd 14.562 (population). Median 4.15, MAD 0.15. Q1 4.025, Q3 4.275, IQR 0.25, upper fence 4.65. Four of the ten prices are shown.`,
    table: { head: [`Price`, `z-score`, `Robust z`, `Above the upper fence by`], rows: [
      [`4.0`, `−0.507`, `−0.7`, `0 (inside)`],
      [`4.3`, `−0.486`, `0.7`, `0 (inside)`],
      [`41.0`, `2.034`, `165.7`, `145.4 IQRs`],
      [`40.0`, `1.965`, `161.2`, `141.4 IQRs`]] },
    walk: [
      `z of 4.0: <span class="eq">(4.0 − 11.38) / 14.562 = −0.507</span>. The ordinary prices sit about half a sd below the mean, because the mean was pulled up.`,
      `z of 41: <span class="eq">(41 − 11.38) / 14.562 = 2.034</span>. Below 3, so not flagged. Same for 40: 1.965.`,
      `Robust z of 4.3: <span class="eq">(4.3 − 4.15) / (1.4826 × 0.15) = 0.7</span>. Of 41: <span class="eq">(41 − 4.15) / 0.2224 = 165.7</span>. Above 3.5, flagged.`,
      `Upper fence: <span class="eq">4.275 + 1.5 × 0.25 = 4.65</span>. 41 is above it by <span class="eq">(41 − 4.65) / 0.25 = 145.4</span> IQRs. 4.3 is inside.`,
      `The ordinary prices keep small scores under the first two rules (about 0.5 for the z-score, at most 1.1 for the robust z) and sit inside the fences. Only the robust z and the fences separate the high prices from them.`],
    result: `The z-score flags 0 of the 2 high prices (2.034 and 1.965, both below 3). The robust z flags both (165.7 and 161.2). The IQR fences flag both (above 4.65). Masking blinded only the z-score.` },
  read: [
    [`Plot: The prices on a number line`, `One dot per price. Blue circles are not flagged by the selected method, orange triangles are flagged. The high prices have their value written above them.`],
    [`Shaded zone and dashed edges`, `The prices the selected method does not flag: mean ± 3 sd for the z-score, median ± 3.5 × 1.4826 MAD for the robust z, the two fences for the IQR rule. The dotted line is the mean (z-score) or the median.`],
    [`Plot: The score of each price`, `One bar per price. The score is |z|, |robust z|, or how far outside the nearest fence a price is, in IQRs. A bar above the solid line is flagged; for the IQR rule the line is 0.`],
    [`Dashed bound line (Show the bound line)`, `The largest |z| any value can reach with this many prices: √(n − 1) with the population sd, (n − 1) / √n with the sample sd. Only for the z-score.`],
    [`Slider: Number of high prices`, `0 to 3 high prices on top of the eight ordinary ones.`],
    [`Slider: Value of the highest price (lakh)`, `The highest price; the other high prices are 1 and 2 lakh lower. At 41 and two high prices you get the class toy.`],
    [`Method and Standard deviation of the z-score`, `Which rule the two plots follow, and whether the z-score divides by n (numpy, the class) or by n − 1 (pandas).`],
    [`Table: Every price under the three rules`, `The z-score, the robust z and the distance beyond the fences for every price. Amber cells are flagged.`],
    [`Card: The arithmetic for the highest price`, `The same three calculations written out with the current numbers. The selected method has a blue outline.`],
    [`Readouts: The numbers`, `Mean, sd, median, MAD, Q1, Q3, IQR, the fences, the bound and the scores of the highest price.`],
    [`Readouts: What each rule flags`, `How many of the high prices each rule flags and how many prices in all. Green: every high price and nothing else. Red: it misses some.`]],
  experiments: [
    { do: `Press <i>Neither</i> in the Predict box, or just read the page as it loads (z-score, 2 high prices, 41 and 40).`, see: `<i>z of the highest price</i> <b>2.034</b> (not flagged); the table shows 2.034 and 1.965. <i>What each rule flags</i>: z-score <b>0 of the 2</b> high prices, Robust z 2 of the 2, IQR fences 2 of the 2. The Predict box also switches on the bound line at 3.000.`, why: `The two high prices lift the mean to 11.38 and the sd to 14.562, so their own z-scores stay below 3. This is masking.` },
    { do: `Click <i>Robust z</i> under <i>Method</i>.`, see: `The bars of 41.0 and 40.0 jump from 2.03 and 1.97 to <b>165.7</b> and <b>161.2</b>, and the other eight stay below 1.2. The shaded zone shrinks from −32.31 to 55.07 lakh to 3.37 to 4.93 lakh, and the two dots become orange triangles.`, why: `The median 4.15 and the MAD 0.15 do not feel the two outliers, so the unit of measurement stays small and the outliers are far away in that unit.` },
    { do: `With <i>Method</i> on z-score, set <i>Number of high prices</i> to 1, then 0, then 3.`, see: `With 1 high price: <i>z of the highest price</i> <b>2.828</b>, equal to the bound 2.828, still below 3. With 0: no rule flags anything and the bound is 2.646. With 3: z of 41 is 1.695 (the three z are 1.695, 1.632 and 1.570) and the bound is 3.162.`, why: `One outlier among n values can reach √(n − 1) at most (here √8 = 2.828). More high prices hide each other: for k equal, very large outliers among n values each z tends to √((n − k) / k), which is 2.83 for k = 1, 2.00 for k = 2 and 1.63 for k = 3.` },
    { do: `Set <i>Number of high prices</i> to 3 and choose <i>IQR fences</i>. Then choose <i>Robust z</i>.`, see: `<i>Q1 and Q3</i> 4.05 and 21.65, <i>IQR</i> 17.6, <i>Fences</i> −22.35 and 48.05. <i>What each rule flags</i>: IQR fences <b>0 of the 3</b> (red). The sentence under the charts says the fences fail. With Robust z: 3 of the 3 are flagged, with robust z 124.1, 120.7 and 117.4.`, why: `3 of the 11 prices are high, more than a quarter. Q3 is now one of the high prices, so the upper fence moves out to 48.05. The median and the MAD survive until half the prices are high.` },
    { do: `Press <i>Back to the toy: 41 and 40</i>, choose z-score, then drag <i>Value of the highest price (lakh)</i> up to 400.`, see: `<i>z of the highest price</i> becomes 2.003 (the other high price 1.997) and never gets near 3, while <i>Robust z of the highest price</i> grows to about 1,780. The bound line stays at 3.000.`, why: `When both outliers grow together, the mean and the sd grow with them. z tends to √((n − k) / k) = √(8 / 2) = 2. A bigger outlier does not make the z-score bigger.` },
    { do: `Press <i>Back to the toy: 41 and 40</i> and choose <i>Sample (pandas)</i> under <i>Standard deviation of the z-score</i>.`, see: `<i>Standard deviation</i> 15.35 (sample, n − 1), <i>z of the highest price</i> 1.93, and <i>Largest |z| possible</i> 2.846 = (n − 1) / √n (population: 3.000). The robust z and the fences do not change.`, why: `Dividing by n − 1 makes the sd a little larger and every z a little smaller, and lowers the ceiling from 3.000 to 2.846. Median, MAD and quartiles do not use an sd at all.` }],
  remember: [
    { tag: `Picture`, text: `The z-score uses a <b>rubber ruler</b>: an outlier stretches it. The robust rules use a ruler made of the middle of the data, which the outliers cannot reach.` },
    { tag: `Rule of thumb`, text: `With n values and the population sd, <b>|z| ≤ √(n − 1)</b>. With n = 10 the rule "above 3" cannot fire. Check n before you trust a z-score on a small sample.` },
    { tag: `Sanity check`, text: `Compare the mean with the median. Here they are 11.38 and 4.15. A big gap means outliers (or skew) are dragging the mean, and the z-score is not trustworthy.` },
    { tag: `Formula in words`, text: `<b>Robust z = (x − median) / (1.4826 × MAD).</b> The 1.4826 turns the MAD into a standard-deviation-sized unit for bell-shaped data.` },
    { tag: `Rule of thumb`, text: `Breakdown points: <b>z 0%, IQR 25%, median and MAD 50%.</b> The more outliers you fear, the more robust the rule must be.` },
    { tag: `Link to code`, text: `<code>np.median(x)</code>, <code>np.percentile(x, [25, 75])</code>, and <code>x.std(ddof=1)</code> for the pandas sd. SciPy has <code>median_abs_deviation(x, scale="normal")</code>, which includes the 1.4826.` }],
  mistakes: [
    { wrong: `"A huge outlier always has a huge z-score."`, right: `Not in a small sample: |z| cannot pass √(n − 1). Ten prices cap z at 3, and with two outliers growing together z stays near 2 even at 400.` },
    { wrong: `"The IQR rule is robust, so it always works."`, right: `It breaks when more than a quarter of the values are high. With 3 high prices among 11, the upper fence is 48.05 and nothing is flagged.` },
    { wrong: `"numpy and pandas give the same z-score."`, right: `numpy divides by n and pandas by n − 1. The z of 41 is 2.034 with numpy and 1.93 with pandas. Name the one you used.` },
    { wrong: `"Robust z above 3.5 and z above 3 flag the same share of normal data."`, right: `On normal data z above 3 flags 0.27%, the fences flag 0.70% and robust z above 3.5 flags 0.047%. The cut-offs are not interchangeable.` }],
  code: [
    {
      title: `The z-score by hand: masking and its ceiling`,
      py: `import numpy as np\n\nx = np.array([4.0, 4.2, 4.1, 3.9, 4.3, 4.1, 4.0, 4.2, 41.0, 40.0])   # prices in lakh\nz = (x - x.mean()) / x.std()                                          # numpy std divides by n\nprint("mean", round(float(x.mean()), 2), "sd", round(float(x.std()), 3))\nprint("z of 41 and 40:", np.round(z[-2:], 3))\nprint("flagged by |z| > 3:", int((np.abs(z) > 3).sum()))\nprint("largest z possible with", len(x), "prices:", round(float(np.sqrt(len(x) - 1)), 3))\nprint("z of 41 with the sample sd (ddof=1):", round(float((41.0 - x.mean()) / x.std(ddof=1)), 2))`,
      out: `mean 11.38 sd 14.562\nz of 41 and 40: [2.034 1.965]\nflagged by |z| > 3: 0\nlargest z possible with 10 prices: 3.0\nz of 41 with the sample sd (ddof=1): 1.93`,
      walk: [
        [`x.mean(), x.std()`, `The mean and the standard deviation of all ten prices, outliers included. <code>x.std()</code> divides by n; that is the population sd the class uses.`],
        [`(x - x.mean()) / x.std()`, `Subtracting a number and dividing by a number work on the whole array at once, so you get ten z-scores.`],
        [`z[-2:]`, `The last two entries, for the prices 41 and 40. <code>np.round(..., 3)</code> prints three decimals.`],
        [`(np.abs(z) > 3).sum()`, `<code>np.abs</code> drops the sign. The comparison gives True or False for each price, and the sum counts the Trues: zero, nothing is flagged.`],
        [`np.sqrt(len(x) - 1)`, `The ceiling of any |z| among 10 values, √9 = 3. No price can ever pass it.`],
        [`x.std(ddof=1)`, `<code>ddof</code> is "delta degrees of freedom": the divisor is n − ddof. ddof=1 is the sample sd that pandas uses by default.`]],
      tip: `If your z-scores from numpy and pandas disagree, check ddof first.`
    },
    {
      title: `Robust z and the IQR fences with numpy`,
      py: `import numpy as np\n\nx = np.array([4.0, 4.2, 4.1, 3.9, 4.3, 4.1, 4.0, 4.2, 41.0, 40.0])\nmed = np.median(x)\nmad = np.median(np.abs(x - med))                         # median absolute deviation\nrz = (x - med) / (1.4826 * mad)                          # robust z-score\nq1, q3 = np.percentile(x, [25, 75])\nupper = q3 + 1.5 * (q3 - q1)                             # Tukey upper fence\nprint("median", med, "MAD", round(float(mad), 2), "robust z:", np.round(rz[-2:], 1))\nprint("Q1", q1, "Q3", q3, "upper fence", round(float(upper), 2))\nprint("robust z flags", int((np.abs(rz) > 3.5).sum()), "| IQR flags", int((x > upper).sum()))`,
      out: `median 4.15 MAD 0.15 robust z: [165.7 161.2]\nQ1 4.025 Q3 4.275 upper fence 4.65\nrobust z flags 2 | IQR flags 2`,
      walk: [
        [`np.median(np.abs(x - med))`, `Distance of every price from the median, then the median of those distances: the MAD. It is the typical distance, and two outliers cannot change a median much.`],
        [`1.4826 * mad`, `The consistency constant. For bell-shaped data the MAD is 0.6745 sd, so 1 / 0.6745 = 1.4826 times the MAD is about one sd.`],
        [`np.percentile(x, [25, 75])`, `The 25th and 75th percentiles, Q1 and Q3, returned as two numbers. numpy interpolates between neighbouring sorted values, which gives 4.025 and 4.275.`],
        [`q3 + 1.5 * (q3 - q1)`, `Tukey's upper fence: Q3 plus 1.5 times the IQR. The lower fence is Q1 minus the same amount.`],
        [`(x > upper).sum()`, `Counts the prices above the fence. This toy has no price below the lower fence.`]],
      tip: `Use scipy.stats.median_abs_deviation(x, scale="normal") if you want the MAD already multiplied by 1.4826.`
    },
    {
      title: `A third high price: the fences fail, the robust z does not`,
      py: `import numpy as np\n\nx = np.array([4.0, 4.2, 4.1, 3.9, 4.3, 4.1, 4.0, 4.2, 41.0, 40.0, 39.0])   # a third high price\nq1, q3 = np.percentile(x, [25, 75])\nupper = q3 + 1.5 * (q3 - q1)\nmed = np.median(x)\nrz = (x - med) / (1.4826 * np.median(np.abs(x - med)))\nz = (x - x.mean()) / x.std()\nprint("Q3", q3, "upper fence", round(float(upper), 2), "| IQR flags", int((x > upper).sum()))\nprint("robust z flags", int((np.abs(rz) > 3.5).sum()), "| z flags", int((np.abs(z) > 3).sum()))\nprint("z of the three high prices:", np.round(z[-3:], 3))`,
      out: `Q3 21.65 upper fence 48.05 | IQR flags 0\nrobust z flags 3 | z flags 0\nz of the three high prices: [1.695 1.632 1.57 ]`,
      walk: [
        [`np.array([... 39.0])`, `Eleven prices, three of them high: more than a quarter of the data.`],
        [`np.percentile(x, [25, 75])`, `Q3 now falls between 4.3 and 39.0, so it jumps to 21.65. The IQR grows to 17.6 and the upper fence to 48.05.`],
        [`(x > upper).sum()`, `No price exceeds 48.05: the IQR rule flags nothing.`],
        [`np.abs(rz) > 3.5`, `The median 4.2 and the MAD 0.2 are still computed from the ordinary prices, so all three high prices have robust z above 117.`],
        [`np.round(z[-3:], 3)`, `The three high prices mask each other: their z-scores are only about 1.6 to 1.7, far below 3.`]],
      tip: `Which rule fails first depends on how many bad values there are, not only on how bad they are. Check how many you expect.`
    }],
  check: [
    { q: `Why does the z-score of 41 stay below 3 in the ten-price toy?`, options: [`The two high prices raise the mean and the standard deviation, so they hide themselves`, `The z-score ignores prices above 40`, `The standard deviation is smaller than the mean`, `The median is larger than the mean`], answer: 0, why: `Mean 11.38 and sd 14.562 both include 41 and 40. The sd is about 119 times larger than without them, so 41 is only 2.034 sd above the mean.` },
    { q: `With the population standard deviation, what is the largest |z| any value can reach among n = 20 values?`, options: [`4.359`, `4.249`, `19`, `3`], answer: 0, why: `The bound is √(n − 1) = √19 = 4.359. The value 4.249 = 19 / √20 is the bound for the sample sd (pandas), and 19 is not a bound on z at all.` },
    { q: `You add a third high price (39) to the toy, so 3 of 11 prices are high. What happens?`, options: [`The IQR fences flag nothing, but the robust z still flags all three`, `The IQR fences and the robust z both flag all three`, `The z-score now flags all three`, `The robust z fails first, because the MAD doubles`], answer: 0, why: `Q3 jumps to 21.65, so the upper fence is 48.05 and no price is above it. The median 4.2 and the MAD 0.2 are hardly changed, so the robust z is 124.1, 120.7 and 117.4. The z of the three is below 1.7.` }],
  teachback: { prompt: `In two sentences, explain why the z-score can miss two huge prices, and what a robust rule does differently.`, model: `The two huge prices pull the mean up and blow up the standard deviation, so their own z-scores shrink (2.03 and 1.97 here), and with ten values no z can ever pass 3. A robust rule measures distance from the median in MAD units, or uses quartile fences, and a few huge values barely move those, so the huge prices stay far away (robust z of 165.7).` },
  cheat: `z = (x − mean) / sd is masked by outliers: they inflate both, and with n values |z| never passes √(n − 1) (3.000 for n = 10). Robust z = (x − median) / (1.4826 MAD) and the IQR fences (Q1 − 1.5 IQR, Q3 + 1.5 IQR) use quantiles that outliers barely move. Breakdown: z 0%, IQR 25%, median and MAD 50%.`
};
