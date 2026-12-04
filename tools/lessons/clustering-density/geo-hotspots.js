// Lesson for clustering-density/geo-hotspots: DBSCAN on the California block groups with haversine distances, chaining, and why K-means hubs answer another question.
module.exports = {
  idea: `On a map, DBSCAN joins block groups that have at least min_samples neighbours within eps kilometres and calls the rest noise. It finds where it is dense, not where to put K centres. One eps can also chain a whole metropolis into one cluster.`,
  why: `A delivery start-up must decide where hubs go and which areas are too thin to serve. K-means with 10 hubs leaves 54.9% of the 20,640 block groups more than 25 km from a hub. DBSCAN at eps 10 km leaves only 3.9% noise but builds one cluster 228 km by 252 km: no hub serves that.`,
  analogy: `Look at California from a night flight. DBSCAN draws a line around every patch of lights that are close enough to touch. A road of villages 5 km apart looks like one glowing river, so eps is how far apart two lights may be and still count as joined. K-means is different: it sticks 10 pins in the map where they cover the lights best, and it never says that a dark desert is empty.`,
  vocab: [
    [`Block group`, `A small census area (the 1990 census here). The data have 20,640 of them, each with a longitude, a latitude, households and population.`],
    [`Haversine distance`, `The great-circle distance between two points on a sphere, in km, from their latitude and longitude. It follows the curve of the Earth, so a degree of longitude counts for fewer km in the north.`],
    [`eps (in km)`, `The radius of a neighbourhood. A block group is core when at least min_samples block groups (itself included) lie within eps of it.`],
    [`Noise share`, `The share of block groups that are in no cluster (label -1). It is a result of your eps and min_samples, not a setting.`],
    [`Chaining`, `Dense neighbourhoods that touch one after another join into one cluster, even when its two ends are far apart.`],
    [`Hub`, `A K-means centre: the place where a delivery depot would stand. Every block group is given to its nearest hub, so there is no noise.`],
    [`Radians`, `A unit for angles: 180 degrees is π radians (3.14159). <code>np.radians</code> converts. scikit-learn's haversine metric wants latitude and longitude in radians, and eps as an angle: eps in km divided by 6371.0088.`]],
  steps: [
    { h: `Degrees are not kilometres`, p: `One degree of latitude is always 111.2 km. One degree of longitude is 93.3 km at 33° N, 88.8 km at 37° N and only 82.6 km at 42° N. So an eps of "0.05 degrees" would be a different radius in Los Angeles than near the Oregon border, and not round. Use kilometres on the sphere.` },
    { h: `The haversine formula`, p: `For two points with latitudes φ₁, φ₂ and longitudes λ₁, λ₂ (in radians): <span class="eq">d = 2R · arcsin √( sin²(Δφ/2) + cos φ₁ · cos φ₂ · sin²(Δλ/2) )</span>, with <span class="eq">R = 6371.0088 km</span>. The cos φ factors shrink the east-west part in the north. Example: 0.1° of longitude at 34° N is 9.22 km, not the 11.12 km a flat map gives.` },
    { h: `Tell scikit-learn`, p: `Convert latitude and longitude to radians with <code>np.radians</code>, give the rows in the order [latitude, longitude], and set <code>eps = eps_km / 6371.0088</code>, so 5 km is 0.000785. Use <code>metric="haversine"</code> and <code>algorithm="ball_tree"</code>: a ball tree can answer "who is within eps?" for this metric without comparing all 20,640 points with each other.` },
    { h: `The noise share is an answer`, p: `With min_samples 10, eps 1 km calls 75.0% of the block groups noise and finds 239 tiny clusters. At 2 km the noise is 25.1%, at 5 km 9.1%, at 10 km 3.9%. You never set the noise share. You set eps and min_samples and read it. A noise share that is very high or very low means the radius does not match the data.` },
    { h: `Chaining: one eps, two densities`, p: `Los Angeles is dense and small towns are thin. At eps 5 km the largest cluster has 8,530 block groups and spans 121 km north to south and 214 km east to west: the basin and the Inland Empire are joined by a chain of dense neighbourhoods. At 10 km it has 10,451 block groups and spans 228 by 252 km (306 km corner to corner). A hub serves about 5 km.` },
    { h: `Hubs answer another question`, p: `K-means with K hubs minimises squared distance and gives every block group to a hub. With K = 5, 10 and 20 the share more than 25 km from its hub is 76.7%, 54.9% and 35.7% (great-circle distances). Most of those far block groups are not noise: at eps 5 km, 84.3% of them sit in a DBSCAN cluster. They are dense areas wider than a hub radius, not empty land.` },
    { h: `Let the business pick the radius`, p: `The k-distance knee for k = 10 is 10.05 km, but it is a guide. A hub serves about 5 km, so start at eps 5 km. Chaining is real there too, but a bigger min_samples can cut it: at eps 5 km, min_samples 30 gives 45 clusters, 17.9% noise, and the longest distance inside the largest cluster falls from 215 km to 149 km. You trade noise for compact clusters.` }],
  example: {
    title: `one eps, seven runs on the California block groups`,
    setup: `DBSCAN with exact haversine distances, min_samples 10, on all 20,640 block groups. Every number comes from code. "Longest" is the largest great-circle distance between two block groups of the largest cluster.`,
    table: { head: [`eps`, `Clusters`, `Noise share`, `Largest cluster`, `Longest inside it`], rows: [
      [`1 km`, `239`, `75.0%`, `93`, `18 km`],
      [`2 km`, `97`, `25.1%`, `6,634`, `101 km`],
      [`3 km`, `102`, `15.0%`, `7,167`, `106 km`],
      [`4 km`, `98`, `12.0%`, `8,261`, `186 km`],
      [`5 km`, `86`, `9.1%`, `8,530`, `215 km`],
      [`7 km`, `61`, `6.2%`, `8,681`, `239 km`],
      [`10 km`, `40`, `3.9%`, `10,451`, `306 km`]] },
    walk: [
      `Read down the noise column: it falls from 75.0% to 3.9% as eps grows. Small eps asks for a dense neighbourhood inside 1 km, which only the centres of cities have.`,
      `Read down the "Largest cluster" column: from 93 to 10,451. At 1 km there is no large cluster. From 2 km on one cluster holds a third to a half of all block groups.`,
      `The number of clusters does not fall in a straight line: 239, 97, 102, 98, 86, 61, 40. First tiny clusters grow into towns and are no longer split, then towns merge.`,
      `Compare 5 km with 10 km. Doubling eps adds only 1,921 block groups to the largest cluster but makes its longest distance 306 km instead of 215 km. The chain reaches further, not wider.`,
      `Now ask the business question. A hub serves about 5 km. A cluster whose two ends are 215 km apart cannot be one service area. So the cluster is a starting point for placing hubs, not the answer.`],
    result: `Seven runs, one data set: the noise share runs from 75.0% to 3.9% and the largest cluster from 93 to 10,451 block groups. At 10 km, close to the knee (10.05 km), the largest cluster is 306 km across. Read noise, sizes and extent together before you trust one eps.` },
  read: [
    [`Map of block groups`, `Each dot is one of the 20,640 block groups, placed by longitude and latitude on a flat map with the same scale on both axes. The scale bar says "about" because the flat map is exact only near 37° N. Distances in the readouts are great-circle, not read from the map.`],
    [`Colours 1 to 5, and the numbers on the map`, `The five largest clusters, in order of size. The same number is written on the map and in the table "The five largest clusters", so you never need the colour to tell them apart. All other clusters share one colour.`],
    [`Grey crosses`, `Noise: block groups in no cluster. Noise is never given a cluster colour.`],
    [`Dashed rectangle`, `The bounding box, on the flat map, of the largest cluster. It shows how far the cluster reaches. The readouts give the exact km.`],
    [`Stars`, `K-means hubs (tick "Show the hubs on the map"). In the K-means view the block groups take the colour of their hub; pale ones are more than 25 km from it.`],
    [`Readout: Noise (in no cluster)`, `The number and share of block groups with label -1.`],
    [`Readouts: extent north to south, east to west, longest distance`, `Great-circle size of the largest cluster: the latitude range times 111.2 km, the longitude range along the cluster's mean latitude, and the largest distance between two of its block groups. They turn amber above 100 km.`],
    [`Readout: Equals the class table?`, `"yes" when eps and min_samples match one of the seven rows of the class table below the map and this run gives the same clusters, noise and sizes.`],
    [`Readouts under K-means hubs`, `The share of block groups within or beyond 25 km and beyond 50 km of their hub, with households as weights in brackets. "Flat fitting map" repeats it with distances on the map that K-means was fitted on (the number in the slides).`],
    [`Table "Hubs and DBSCAN answer different questions"`, `Counts block groups by distance to a hub (within 25 km or beyond) against DBSCAN noise (in a cluster or noise).`]],
  experiments: [
    { do: `Answer the Predict question, or choose <i>K-means hubs</i> under <i>Colour the block groups by</i> with <i>Hubs K</i> 10 and <i>Hubs from</i> <i>Class run</i>. Read the box <i>K-means hubs</i>.`, see: `<b>Within 25 km of a hub: 45.1%.</b> More than 25 km: <b>54.9%</b> (55.2% of households); more than 50 km: <b>24.4%</b>. On the flat fitting map it is 54.3% beyond 25 km (the number in the slides). In the table "Hubs and DBSCAN answer different questions" (eps 5 km, min_samples 10), 9,557 block groups are far from a hub and in a cluster, and only 1,775 are far and noise.`, why: `Ten hubs cannot cover a state where the Los Angeles basin alone is over 100 km wide. K-means gives every block group to a hub, so far block groups are not noise: most sit in dense areas wider than a hub radius.` },
    { do: `Choose <i>DBSCAN</i>, keep <i>min_samples</i> 10, and move <i>eps (km)</i> to 1, 2, 5 and 10, or click those rows in the class table.`, see: `At 1 km: 239 clusters, <b>75.0%</b> noise. At 2 km: 97 clusters, 25.1%. At 5 km: <b>86 clusters, 9.1%</b> (1,881 block groups). At 10 km: <b>40 clusters, 3.9%</b>. The readout "Equals the class table?" says yes each time.`, why: `A larger eps reaches more neighbours, so more block groups become core points and fewer are noise. The noise share is the result of your two settings, not a setting.` },
    { do: `Set eps to 5 km and look at the readouts for the largest cluster. Choose <i>Look at: Los Angeles basin and Inland Empire</i>, then set eps to 10 km.`, see: `At 5 km the largest cluster has <b>8,530</b> block groups and spans <b>121 km</b> north to south and <b>214 km</b> east to west (longest distance 215 km); the amber "That is chaining" sentence appears. At 10 km it has <b>10,451</b> block groups and spans <b>228 by 252 km</b> (longest 306 km).`, why: `Block groups of the dense basin have many neighbours inside 5 km, so each one reaches its neighbour's neighbours. The cluster grows along a chain until a gap bigger than eps stops it.` },
    { do: `Set eps to 5 km and raise <i>min_samples</i> from 10 to 30.`, see: `Clusters fall from 86 to <b>45</b>, noise rises from 9.1% to <b>17.9%</b>, and the largest cluster shrinks from 8,530 to 7,532 block groups. Its longest distance falls from <b>215 km to 149 km</b>.`, why: `A core point now needs 30 neighbours, so the thin links of the chain stop being core and the chain breaks. The price is that thin places become noise. You cannot get compact clusters and no noise at the same time with one eps.` },
    { do: `Choose <i>HDBSCAN (class)</i> and click <i>30</i>, <i>100</i> and <i>300</i> under <i>HDBSCAN min_cluster_size</i>.`, see: `<b>30: 61 clusters, 17.1% noise</b>, largest 6,667. <b>100: 23 clusters, 32.8% noise</b>, largest 6,427 (79 by 78 km, longest 98 km). <b>300: 6 clusters, 22.9% noise</b>, largest 8,465 (120 by 201 km, longest 202 km).`, why: `HDBSCAN looks at every eps at once and keeps stable clusters, so it needs no eps. It still has a setting, min_cluster_size, and a large value joins the metro again. The page shows scikit-learn's class labels because fitting 20,640 points takes about 10 s.` },
    { do: `Choose <i>K-means hubs</i>, click <i>Fresh fit</i> with K = 10, then press <i>Another random start</i> three or four times. Then set <i>Hubs K</i> to 5 and 20 with <i>Class run</i>.`, see: `The fresh fits typically leave about <b>52% to 64%</b> of block groups beyond 25 km (the class run: 54.9%). With the class run, K = 5 gives <b>76.7%</b> and K = 20 gives <b>35.7%</b> beyond 25 km. The readout names the fit: "fresh fit" or "class run".`, why: `K-means finds a local optimum, so another random start can place the hubs differently. More hubs lower the far share, but every hub costs money, so the business radius decides K, not the data.` }],
  remember: [
    { tag: `Picture`, text: `DBSCAN draws <b>outlines around patches of lights</b>. K-means sticks <b>pins in the map</b>. Outlines can be 200 km long and pins always leave some places far away.` },
    { tag: `Formula in words`, text: `<code>eps = km / 6371.0088</code>. Then the same radius means the same number of km everywhere. Forget the division and eps 5 means 5 radians, which is more than the whole Earth.` },
    { tag: `Rule of thumb`, text: `Start eps from the business radius (what one hub can serve), then look at the knee of the k-distance plot as a second opinion. Never take the knee as the answer.` },
    { tag: `Sanity check`, text: `Read three numbers together: clusters, noise share, and the width of the largest cluster in km. A width far above the service radius means chaining, even when the noise looks good.` },
    { tag: `Trick`, text: `A bigger <code>min_samples</code> breaks chains and raises the noise share. A bigger eps joins chains and lowers the noise share. Move them in opposite directions to keep the noise share about the same.` },
    { tag: `Link to code`, text: `<code>np.radians(X)</code> with X as [latitude, longitude], <code>metric="haversine"</code>, <code>algorithm="ball_tree"</code>, and eps divided by the Earth radius.` }],
  mistakes: [
    { wrong: `"I can give DBSCAN the latitude and longitude as they are, and eps = 0.05."`, right: `Degrees of longitude shrink away from the equator, so 0.05 is a different radius in the north and the south, and it differs between east-west and north-south. Convert to radians and use the haversine metric, or project to km.` },
    { wrong: `"The knee of the k-distance plot is the right eps."`, right: `The knee (10.05 km here) is a guide. At 10 km the largest cluster is 10,451 block groups and 306 km across. The radius the business can serve (about 5 km) should decide.` },
    { wrong: `"A block group far from its K-means hub is a block group with no demand."`, right: `At eps 5 km, 84.3% of the block groups beyond 25 km from a hub are in a DBSCAN cluster. K-means has no noise label, so it hands every block group, empty or dense, to some hub.` },
    { wrong: `"Fewer noise points means a better clustering."`, right: `Noise falls as eps grows, and at the same time clusters chain. A noise share of 3.9% sits next to a cluster 306 km across. Look at sizes and extent as well.` },
    { wrong: `"The distances on the map are the distances DBSCAN used."`, right: `The map is a flat drawing and its km are exact only near 37° N (a few per cent off elsewhere). DBSCAN and every readout use exact great-circle distances.` }],
  code: [
    {
      title: `Why you need haversine: a tenth of a degree of longitude`,
      py: `import numpy as np
from sklearn.metrics.pairwise import haversine_distances

R = 6371.0088
a, b = np.radians([[34.0, -118.0], [34.0, -117.9]])
d_km = haversine_distances([a, b])[0, 1] * R
print("great circle:", round(d_km, 2), "km")
print("flat, 111.195 km per degree:", round(0.1 * 111.195, 2), "km")
print("eps for 5 km:", round(5 / R, 6), "radians")`,
      out: `great circle: 9.22 km
flat, 111.195 km per degree: 11.12 km
eps for 5 km: 0.000785 radians`,
      walk: [
        [`R = 6371.0088`, `The Earth radius in km. The haversine function returns an angle in radians; multiplying by R turns the angle into km.`],
        [`np.radians([[34.0, -118.0], [34.0, -117.9]])`, `Two points, each written as [latitude, longitude] in degrees, converted to radians. scikit-learn expects exactly this order and unit. Unpacking with <code>a, b =</code> gives the two rows.`],
        [`haversine_distances([a, b])`, `A 2 by 2 table of angles between all pairs of points. Entry [0, 1] is the angle from a to b.`],
        [`* R`, `Angle times radius is the arc length in km: 9.22 km.`],
        [`0.1 * 111.195`, `What you would get by treating a degree of longitude like a degree of latitude: 11.12 km, which is 21% too long at 34° N.`],
        [`5 / R`, `The eps to give DBSCAN for a 5 km radius: an angle in radians, 0.000785.`]],
      tip: `The same conversion works for any radius: <code>eps = radius_km / 6371.0088</code>.`
    },
    {
      title: `DBSCAN with haversine on a small map patch, and K-means for contrast`,
      py: `import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics.pairwise import haversine_distances

rng = np.random.default_rng(0)
lons = np.arange(-118.0, -117.0, 0.1)          # ten villages along one road, 0.1 degree apart
X = np.vstack([rng.normal([34.0, lo], 0.006, (20, 2)) for lo in lons] + [rng.uniform([33.8, -118.2], [34.2, -116.8], (30, 2))])
lab = DBSCAN(eps=3 / 6371.0088, min_samples=10, metric="haversine", algorithm="ball_tree").fit_predict(np.radians(X))
print("DBSCAN: clusters", lab.max() + 1, "| noise share", round((lab == -1).mean(), 3))
km = KMeans(3, n_init=10, random_state=0).fit(X)           # 3 hubs, no noise label at all
far = haversine_distances(np.radians(X), np.radians(km.cluster_centers_)).min(axis=1) * 6371.0088
print("K-means: noise share 0.0 | farthest point from its hub:", round(far.max(), 1), "km")`,
      out: `DBSCAN: clusters 10 | noise share 0.113
K-means: noise share 0.0 | farthest point from its hub: 27.2 km`,
      walk: [
        [`rng = np.random.default_rng(0)`, `A seeded random generator, so the same points appear every run.`],
        [`rng.normal([34.0, lo], 0.006, (20, 2))`, `20 points around latitude 34.0 and longitude <code>lo</code>, spread 0.006° (about 0.6 km): one small village. The list comprehension makes ten of them.`],
        [`rng.uniform([33.8, -118.2], [34.2, -116.8], (30, 2))`, `30 points anywhere in a box: the thin countryside, which should be noise.`],
        [`DBSCAN(eps=3 / 6371.0088, min_samples=10, metric="haversine", algorithm="ball_tree")`, `3 km as an angle, 10 neighbours needed, haversine distance, and a ball tree to search quickly. <code>fit_predict</code> returns the labels directly.`],
        [`lab.max() + 1`, `Labels run 0, 1, 2 ... and -1 is noise, so the number of clusters is the largest label plus one.`],
        [`(lab == -1).mean()`, `The share of points labelled noise: 11.3%.`],
        [`KMeans(3 ...).fit(X)`, `K-means fitted on degrees (fine for a small patch). Every point gets one of three hubs, so there is no noise.`],
        [`.min(axis=1)`, `For each point the distance to its nearest hub, in km: the farthest point is 27.2 km away from its hub.`]],
      tip: `DBSCAN found the ten villages (10 clusters). K-means with 3 hubs cannot, and it gives every countryside point a hub. They answer different questions.`
    },
    {
      title: `Chaining: raise eps and ten villages become one road`,
      py: `import numpy as np
from sklearn.cluster import DBSCAN

rng = np.random.default_rng(0)
lons = np.arange(-118.0, -117.0, 0.1)
X = np.vstack([rng.normal([34.0, lo], 0.006, (20, 2)) for lo in lons] + [rng.uniform([33.8, -118.2], [34.2, -116.8], (30, 2))])
for eps_km in (3, 6, 9, 30):
    lab = DBSCAN(eps=eps_km / 6371.0088, min_samples=10, metric="haversine", algorithm="ball_tree").fit(np.radians(X)).labels_
    print(f"eps {eps_km:>2} km: {lab.max() + 1:>2} clusters, noise {(lab == -1).mean():.1%}, largest {np.bincount(lab[lab >= 0]).max()}")`,
      out: `eps  3 km: 10 clusters, noise 11.3%, largest 21
eps  6 km:  7 clusters, noise 9.1%, largest 85
eps  9 km:  1 clusters, noise 6.1%, largest 216
eps 30 km:  1 clusters, noise 0.0%, largest 230`,
      walk: [
        [`for eps_km in (3, 6, 9, 30):`, `Try four radii on the same points.`],
        [`.fit(np.radians(X)).labels_`, `<code>fit</code> learns the clusters; the trailing underscore marks <code>labels_</code> as a result of fitting.`],
        [`np.bincount(lab[lab >= 0])`, `Counts how many points carry each label 0, 1, 2 ... The filter <code>lab >= 0</code> drops the noise label -1, which bincount cannot take.`],
        [`f"eps {eps_km:>2} km: ..."`, `An f-string. <code>:>2</code> right-aligns the number in 2 characters, <code>:.1%</code> prints a share as a percentage with one decimal.`],
        [`eps 3 and 9`, `At 3 km each village is its own cluster. Villages are about 8 km apart, so at 9 km each reaches the next one: one cluster of 216 points along 90 km of road. That is chaining.`]],
      tip: `The same thing happened on the California map at eps 5 km: the basin and the Inland Empire became one cluster 214 km wide.`
    }],
  check: [
    { q: `A start-up places 10 K-means hubs on 20,640 block groups. Which statement is true?`, options: [`About 45% of the block groups are within 25 km of a hub, and no block group is called noise`, `About 90% are within 25 km of a hub, because K-means minimises distance`, `Block groups far from every hub are labelled noise, as in DBSCAN`, `The hubs are the same as the DBSCAN clusters`], answer: 0, why: `Ten centres cannot cover the state: 45.1% are within 25 km and 54.9% beyond. K-means has no noise label, so far block groups still get a hub, and its hubs are not DBSCAN clusters.` },
    { q: `You want DBSCAN to use a radius of 5 km with haversine distances. What do you pass as <code>eps</code>?`, options: [`5 / 6371.0088, about 0.000785`, `5`, `5 * 6371.0088`, `5 / 111.195, about 0.045`], answer: 0, why: `With metric="haversine" the points are in radians and eps is an angle in radians: the radius in km divided by the Earth radius 6371.0088 km. Passing 5 means 5 radians, more than the whole Earth.` },
    { q: `On the California map you raise eps from 5 km to 10 km (min_samples 10). What happens?`, options: [`The noise share falls from 9.1% to 3.9%, and the largest cluster grows to 10,451 block groups, 306 km across`, `The noise share rises, because a bigger radius is stricter`, `The number of clusters rises from 86 to about 400`, `Nothing changes, because eps only moves the plot`], answer: 0, why: `A bigger radius reaches more neighbours, so fewer block groups are noise (86 to 40 clusters, 9.1% to 3.9% noise). Chains grow with it, so the largest cluster spans 228 by 252 km.` }],
  teachback: { prompt: `In two sentences, explain to a friend why the same eps gives a sensible cluster in a small town but a 200 km cluster in Los Angeles, and what you would use to choose eps.`, model: `DBSCAN only asks whether a block group has enough neighbours within eps, so in a dense metro every block group reaches the next one and the clusters chain across the basin and the Inland Empire. I would start from the radius the business can serve (about 5 km for a hub), use the k-distance knee as a second opinion, and check the width of the largest cluster in km.` },
  cheat: `Map data: use haversine, [lat, lon] in radians, eps = km / 6371.0088, ball_tree. Noise share is a result of eps and min_samples. A big eps chains dense areas: eps 5 km gives one cluster 121 by 214 km, 10 km one 228 by 252 km. K-means hubs answer where to put K centres (no noise); DBSCAN answers where it is dense.`
};
