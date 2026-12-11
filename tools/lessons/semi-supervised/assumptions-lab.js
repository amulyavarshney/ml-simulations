// Lesson for semi-supervised/assumptions-lab: smoothness (real digits), cluster (a toy made by us) and manifold (the 300 moons, a toy made by us).
module.exports = {
  idea: `Unlabelled points help only if the data has a shape that links them to the labels. Three assumptions name that shape: close points share labels (smoothness), classes form clusters with empty space between them (cluster), the data lies along a thin curved path (manifold).`,
  why: `Self-training and label spreading are not magic. They help when one of these assumptions holds and they hurt when it does not. If you cannot name the assumption, you cannot say why unlabelled data should help. A wrong assumption does not warn you: the method still runs and still prints an accuracy.`,
  analogy: `Sorting 1,000 unnamed exam scripts when 2 carry a name. <b>Smoothness</b>: scripts with the same handwriting come from the same student, so a named script names its look-alikes. <b>Cluster</b>: the handwriting falls into bunches with clear gaps, and one name labels a whole bunch. <b>Manifold</b>: one student's handwriting changes slowly through the year, so you link January to December by following the scripts month by month, not by comparing the two directly.`,
  vocab: [
    [`Smoothness assumption`, `Points that are close in the input space tend to have the same label. A statement about positions and labels together.`],
    [`Cluster assumption`, `Points in the same cluster tend to share a label. So a class boundary should pass through an empty strip, not through the middle of a crowd.`],
    [`Manifold assumption`, `The data lies near a thin curved path (a manifold) inside the space. Distance should then be measured along that path, not straight through the empty space around it.`],
    [`Similarity graph`, `Points are the nodes. Two nodes are joined by an edge when they are alike. In an epsilon graph, alike means closer than ε.`],
    [`Epsilon (ε)`, `The radius of an epsilon graph. You choose it. Too small and the graph falls into many pieces. Too large and edges jump across gaps.`],
    [`Distance along the data`, `The length of the shortest walk from one point to another that follows graph edges only (found by Dijkstra's algorithm). It is infinite when no walk exists.`],
    [`Piece (connected component)`, `A set of points that can all reach each other by walking along edges. Points in different pieces can never reach each other.`],
    [`Nearest neighbour`, `For one point, the other point at the smallest distance. For images, the distance is the Euclidean distance between the 64 pixel values.`]],
  steps: [
    { h: `The problem: unlabelled points have no label`, p: `An unlabelled point can only help through where it sits. Its position is useful only if position tells you something about the label. The three assumptions are three ways in which that can be true. The Smoothness tab uses real data (the handwritten digits). The Cluster and Manifold tabs use <b>toys made by us</b>, so that we know every true label.` },
    { h: `Smoothness on real digits`, p: `Take the 1,257 pool images (8 by 8 pixels). For each image, find the nearest other image by pixel distance. Does it show the same digit? For 1,238 of 1,257 images it does: <b>98.5%</b>. Now shuffle the labels, keeping the pictures. The agreement falls to 130 of 1,257: <b>10.3%</b>, about 1 in 10, which is chance for 10 digits. The pictures did not change. Smoothness is about pictures and labels together.` },
    { h: `Smoothness is a tendency, not a law`, p: `Look at the 5 nearest images of each image. For 1,158 of 1,257 images (92.1%) all 5 show the same digit. For the other 99 images (7.9%) at least one shows another digit, and for 24 images at most 2 of 5 agree. Pool image 158 is a 9 and none of its 5 nearest images is a 9. A label that spreads to such a neighbourhood would mislead. Most of the pool is smooth, not all.` },
    { h: `Cluster assumption: the empty strip (a toy)`, p: `Our cloud has 240 points. The two classes are its two halves. A slider, <i>Gap</i>, pulls the halves apart by that distance and leaves an exactly empty strip. Only 2 points are labelled, far apart along the boundary. A straight line made from just those 2 labels is right for 79.0% of the 238 unlabelled points at gap 2. A cut through the emptiest strip, which never uses a label except to <b>name</b> the two sides, is right for 100%.` },
    { h: `When there is no gap, the assumption is false`, p: `At gap 0 the same cloud is continuous. The widest empty strip is only 0.16, no wider than the spaces between neighbouring points inside the cloud. The cut is arbitrary: right for 45.4% on this toy. Over 100 toys it is right for 50% on average (range 37% to 65%): a coin flip. The straight line is right for 54.2% here. The unlabelled points add nothing, and a method that trusts the cluster assumption can do worse than one that ignores them.` },
    { h: `Manifold assumption: walk along the data`, p: `300 points on two curved moons (noise 0.07). Points A and B are on the upper moon, 1.749 apart in a straight line. Point C is on the lower moon, 0.845 from A in a straight line, but with empty space between them. Join every pair of points closer than ε = 0.2 and walk only along edges. A to B along the data: <b>2.032</b> (14 hops). A to C: <b>unreachable</b>. The graph has 2 pieces, one per moon.` },
    { h: `ε decides, so the assumption is also a choice`, p: `The closest points of different moons are 0.258 apart. At ε = 0.26 one edge joins the moons: A to C becomes 4.420 along the data (22 hops), 5.2 times the straight line. At ε = 0.3 five edges join them and A to C is 1.392 (7 hops), 1.65 times the straight line. At ε = 0.6, 515 edges join the moons and A to C is 0.864: the graph no longer follows the shape, and a label could leak from one moon to the other.` },
    { h: `What to do before you trust unlabelled data`, p: `Name the assumption. Test it on what you can see. Smoothness: do nearest neighbours agree on the labelled part? Cluster: is there an empty strip, and is it wider than the spaces inside a class? Manifold: how many pieces does the graph have, and does a walk stay on one moon? A gain shown on one of our toys proves nothing for your data. The next pages build the methods on these assumptions: self-training, and label spreading on a similarity graph.` }],
  example: {
    title: `the moons at three values of ε`,
    setup: `Points A, B and C of the 300 moons (<b>a toy made by us</b>): A and B on the upper moon, C on the lower. Straight distances: A to B 1.749, A to C 0.845. The closest points of different moons are 0.258 apart. The table gives the distance along the graph (hops in brackets).`,
    table: { head: [`ε`, `Pieces`, `Edges that join the moons`, `A to B along the data`, `A to C along the data`], rows: [
      [`0.20`, `2`, `0`, `2.032 (14)`, `unreachable`],
      [`0.26`, `1`, `1`, `2.025 (11)`, `4.420 (22)`],
      [`0.30`, `1`, `5`, `2.021 (9)`, `1.392 (7)`]] },
    walk: [
      `At ε = 0.2 an edge needs two points closer than 0.2. No point of the upper moon has a point of the lower moon that close, because the closest pair is 0.258 apart. So no edge joins the moons: 2 pieces, and A to C has no walk.`,
      `A to B stays on one moon, so it is always reachable. Its walk is longer than the straight line, 2.032 against 1.749, because the walk follows the curve: <span class="eq">2.032 ÷ 1.749 = 1.16</span>.`,
      `At ε = 0.26 exactly one pair of points (0.258 apart) gets an edge. The graph is now one piece, but the only road from A to C goes along the upper moon, across that one edge and back along the lower moon: 22 hops, 4.420 long.`,
      `At ε = 0.3 five edges cross the gap, so the road is short: 7 hops, <span class="eq">1.392 ÷ 0.845 = 1.65</span> times the straight line.`,
      `One number, ε, took A to C from unreachable to 4.420 to 1.392. That is why ε must be chosen with a look at the data.`],
    result: `The straight distance never changes (0.845). The distance along the data goes from unreachable (ε = 0.2) to 4.420 (ε = 0.26) to 1.392 (ε = 0.3), because ε decides whether the graph follows the moons or jumps the gap.` },
  read: [
    [`Tabs Smoothness, Cluster, Manifold`, `The three assumptions. The right-hand controls change with the tab. Use the left and right arrow keys on a tab to move between tabs.`],
    [`Predict first`, `Pick one answer. The right one is A to B. The reveal sets ε = 0.2 on the Manifold tab.`],
    [`Smoothness: grid of 30 images`, `30 pool images with no label shown. Click one, or use Previous image and Next image, or press the arrow keys on the grid.`],
    [`Smoothness: row of 6 images`, `The star image is the picked image. A dashed frame means the same label as the picked image. A red frame with a cross means a different label. The small number in the corner is the label.`],
    [`Shuffle the labels`, `Every image keeps its picture but gets another image's digit. The row, the readouts and the bars change to the shuffled numbers.`],
    [`Show an image whose neighbours disagree`, `Steps through the 24 pool images that have 2 or fewer of their 5 nearest images with the same digit.`],
    [`Bars True labels and Shuffled labels`, `Class numbers for the whole pool: the share of images whose nearest other image has the same label, 98.5% (1,238 of 1,257) and 10.3% (130 of 1,257).`],
    [`Cluster: stars, dashed line, solid line and shaded band`, `Stars are the 2 labelled points. The dashed black line is the straight line made from those 2 labels. The solid purple line is the cut through the emptiest strip, with the strip shaded. Blue circles and orange triangles are the true classes of the other points; tick Hide the true classes to see what a model sees.`],
    [`Cluster readouts`, `Gap you set, the accuracy of the straight line and of the cut on the unlabelled points, and the widest empty strip the search found. Far corners is a deliberately bad pair, like the two tips of the moons. Another random pair draws a typical one.`],
    [`Manifold: thin lines and green lines`, `Thin grey lines are graph edges. Green lines are edges that join the two moons.`],
    [`Manifold: A, B, C and the thick lines`, `Diamonds with letters. The larger one with a thick ring is the point you move: drag it, or press the arrow keys on the plot (keys A, B and C choose the point). A thick black line is the shortest walk from A to B, a thick purple line from A to C, dashed lines are the straight lines.`],
    [`Manifold readouts and table`, `Edges, pieces (with their sizes), edges that join the two moons and the closest points of different moons (0.258). The table gives, for each pair, the straight distance, the distance along the data, their ratio and the number of hops.`]],
  experiments: [
    { do: `Open the <i>Manifold</i> tab (it opens there) with ε at 0.20. Read the readouts and the table.`, see: `<i>Edges in the graph</i> 2,259, <i>Pieces of the graph (components)</i> 2 (sizes 150 + 150), <i>Edges that join the two moons</i> 0, <i>Closest points of different moons</i> 0.258. In the table: A to B 1.749 straight, 2.032 along the data, 1.16 ×, 14 hops. A to C 0.845 straight, <b>unreachable</b>.`, why: `The closest points of the two moons are 0.258 apart, more than ε = 0.2. No edge crosses the gap, so a walk from A cannot reach C although C is closer than B in a straight line.` },
    { do: `Press <i>ε 0.26</i>, read the table, then press <i>ε 0.3</i> and read it again.`, see: `At 0.26: 1 piece, <i>Edges that join the two moons</i> 1, A to C 4.420 along the data, 5.23 ×, 22 hops. At 0.3: 1 piece, 3,772 edges, 5 edges join the moons, A to C 1.392, 1.65 ×, 7 hops; A to B 2.021, 9 hops.`, why: `At 0.26 the single edge across the gap is the only road, so the walk goes a long way round to reach it. At 0.3 five edges cross the gap and the road is short. The assumption "walk along the data" depends on ε.` },
    { do: `Open <i>Smoothness</i>. Read the readouts for the first image, then tick <i>Shuffle the labels</i>.`, see: `Pool image 798, true digit 4, <b>5 of 5</b> nearest other images with the same label, nearest distance 0.91. After shuffling its label is 5 and it reads <b>0 of 5</b>. The bar for Shuffled labels is the bright one: 10.3% (130 of 1,257), against 98.5% for True labels.`, why: `The pictures and the distances did not change. Only the link between picture and label was cut, so a nearest image is no longer informative. With smoothness broken, unlabelled data cannot help.` },
    { do: `Untick <i>Shuffle the labels</i> and press <i>Show an image whose neighbours disagree</i>.`, see: `<i>Picked image</i> pool image 158 (neighbours disagree: 1 of 24), its label 9 (true digit), <b>0 of 5</b>. The row shows red frames with crosses. <i>Whole pool: images whose 5 nearest all have the same label</i> reads 92.1% (1,158 of 1,257).`, why: `Smoothness is true for most images, not all. About 1 pool image in 13 has a neighbour with another digit among its 5 nearest. Near the border between two digits, labels change.` },
    { do: `Open <i>Cluster</i>. Read the readouts at gap 2.00, then press <i>Gap 0</i>.`, see: `At gap 2: <i>Straight line from the 2 labels: right</i> 79.0%, <i>Cut through the emptiest strip: right</i> 100.0%, <i>Widest empty strip the search found</i> 2.01 (true gap 2.00). At gap 0: 54.2%, 45.4% and 0.16 (true gap 0). The sentence under the plot says there is no gap and the assumption is false.`, why: `At gap 2 the strip is empty and wide, so the cut finds it and the 2 labels only name the sides. At gap 0 the strip does not exist: 0.16 is no wider than the spaces inside the cloud, so the cut is arbitrary. This is the first toy; other toys give other numbers (range 37% to 65% for the cut at gap 0 over 100 toys).` },
    { do: `Press <i>Gap 2</i>, then press <i>Another random pair</i> four times. Read <i>Straight line from the 2 labels</i> each time.`, see: `The straight line is right for 94.5%, 100.0%, 74.8% and 96.2% (pairs 2 to 5). The cut stays at 100.0% every time. Press <i>Far corners</i> to return to 79.0%.`, why: `The line depends on which 2 points happen to be labelled: it can be perfect or poor. The cut does not depend on them, because it looks at where the points are and uses the labels only to name the sides.` }],
  remember: [
    { tag: `Picture`, text: `Smoothness: neighbours agree. Cluster: the boundary runs through the empty street, not the crowd. Manifold: walk the road, do not jump the river.` },
    { tag: `Rule of thumb`, text: `Before you use unlabelled data, name the assumption and test it on what you can see. If you cannot name it, you have no reason to expect a gain.` },
    { tag: `Formula in words`, text: `Distance along the data is the sum of the edge lengths of the shortest walk. It is never shorter than the straight line, and it is infinite when the points are in different pieces.` },
    { tag: `Sanity check`, text: `Shuffle the labels and run your check again. If the nearest-neighbour agreement does not fall to about 1 in the number of classes, your check is not measuring smoothness.` },
    { tag: `Trick`, text: `To choose ε, count the pieces for several values: 0.2, 0.26, 0.3. Keep an ε where the pieces match what you believe about the data, and where raising it a little does not suddenly merge them.` },
    { tag: `Link to code`, text: `<code>connected_components(G)[0]</code> in the code below is the number of pieces. It is the quickest check of an epsilon graph.` }],
  mistakes: [
    { wrong: `"Unlabelled data always helps."`, right: `It helps when an assumption holds. At gap 0 the cluster assumption is false and the cut is a coin flip. With shuffled labels the smoothness assumption is false. Later pages show a case where unlabelled data hurts.` },
    { wrong: `"The distance between two points is the straight line."`, right: `If the data lies on a curve, the useful distance follows the curve. C is 0.845 from A in a straight line but unreachable along the data at ε = 0.2, and 4.420 away at ε = 0.26.` },
    { wrong: `"A larger ε is safer, because then the graph is connected."`, right: `A connected graph is not a good graph. At ε = 0.6 the graph is one piece but 515 edges join the two moons, and A to C is 0.864: labels can leak from one moon to the other.` },
    { wrong: `"The cut through the emptiest strip learned from the labels."`, right: `It never used them to find the strip. It looked only at where the points are. The 2 labels only name the two sides. That is why it is right for 100% even when the labelled points are a bad draw.` },
    { wrong: `"Smoothness holds for every image."`, right: `99 of the 1,257 digit images (7.9%) have at least one different digit among their 5 nearest images. It is a tendency, not a law.` }],
  code: [
    { title: `Smoothness: do nearest neighbours share the label?`, py: `import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
X, y = load_digits(return_X_y=True)
Xp, Xt, yp, yt = train_test_split(X / 16, y, test_size=0.3, stratify=y, random_state=12)
nb = NearestNeighbors(n_neighbors=2).fit(Xp).kneighbors(Xp)[1][:, 1]
shuffled = np.random.default_rng(0).permutation(yp)
print("true labels:", round(float((yp == yp[nb]).mean()), 4))
print("shuffled labels:", round(float((shuffled == shuffled[nb]).mean()), 4))`, out: `true labels: 0.9849
shuffled labels: 0.1034`, walk: [
      [`NearestNeighbors(n_neighbors=2).fit(Xp)`, `Builds a search structure over the 1,257 pool images. We ask for 2 neighbours because the first one is the image itself.`],
      [`.kneighbors(Xp)[1][:, 1]`, `<code>kneighbors</code> returns (distances, indices). <code>[1]</code> picks the indices. <code>[:, 1]</code> keeps column 1: the nearest <i>other</i> image of every row (column 0 is the image itself).`],
      [`np.random.default_rng(0).permutation(yp)`, `The same labels in a random order: every image keeps its pixels but gets another image's label. Seed 0 makes it repeatable.`],
      [`(yp == yp[nb]).mean()`, `<code>yp[nb]</code> is the label of each image's neighbour. <code>==</code> compares it with the image's own label, and the mean of the True values is the share that agree.`],
      [`round(float(...), 4)`, `<code>float</code> turns a NumPy number into a Python number so the printout is stable.`]],
      tip: `The page quotes these class numbers as 98.5% and 10.3%: 1,238 and 130 of 1,257 images.` },
    { title: `Cluster: the widest empty strip`, py: `import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(12)
a, b = 0.8 * rng.normal(size=240), 1.6 * rng.normal(size=240)
y = (a >= 0).astype(int)
for gap in (0.0, 2.0):
    X = np.c_[a + np.where(y == 1, gap / 2, -gap / 2), b]
    L = [np.argmin(np.where(y == k, np.hypot(X[:, 0] - (k - .5), X[:, 1] - (2 - 4 * k)), 9)) for k in (0, 1)]
    U = np.setdiff1d(np.arange(240), L)
    acc = LogisticRegression(C=10).fit(X[L], y[L]).score(X[U], y[U])
    widest = np.diff(np.sort(X[:, 0]))[36:-36].max()
    print("gap", gap, "| line from 2 labels:", round(acc, 3), "| widest empty strip:", round(float(widest), 2))`, out: `gap 0.0 | line from 2 labels: 0.525 | widest empty strip: 0.05
gap 2.0 | line from 2 labels: 0.706 | widest empty strip: 2.01`, walk: [
      [`a, b = 0.8 * rng.normal(...), 1.6 * rng.normal(...)`, `<code>a</code> is the position across the class boundary (narrow), <code>b</code> the position along it (wide). Class 1 is <code>a >= 0</code>: the two classes are the two halves of one cloud.`],
      [`np.where(y == 1, gap / 2, -gap / 2)`, `Moves class 1 right by gap/2 and class 0 left by gap/2. The empty strip between them is exactly <code>gap</code> wide. A toy made by us, with Python's random numbers, so the numbers differ from the page's.`],
      [`L = [np.argmin(...) for k in (0, 1)]`, `The two labelled points: for each class the point nearest to (−0.5, 2) and (0.5, −2). They are far apart along the boundary, a bad draw on purpose.`],
      [`LogisticRegression(C=10).fit(X[L], y[L]).score(X[U], y[U])`, `A straight line made from only the 2 labelled rows, scored on the 238 other points.`],
      [`np.diff(np.sort(X[:, 0]))[36:-36].max()`, `Sort the points across the boundary, take the spaces between neighbours, ignore the 36 smallest and 36 largest positions (15% on each side), and take the widest space. No label is used.`]],
      tip: `The strip is 0.05 at gap 0 and 2.01 at gap 2. The page searches 180 directions, not only x, which is why it is right for 45.4% and not about 79% at gap 0.` },
    { title: `Manifold: distance along the data`, py: `import numpy as np
from sklearn.datasets import make_moons
from sklearn.neighbors import radius_neighbors_graph
from scipy.sparse.csgraph import connected_components, shortest_path
X, y = make_moons(n_samples=300, noise=0.07, random_state=12)
for eps in (0.2, 0.3):
    G = radius_neighbors_graph(X, eps, mode="distance")
    d = shortest_path(G, directed=False)
    print(eps, connected_components(G, directed=False)[0], "pieces, A to C", round(float(d[68, 116]), 3), "A to B", round(float(d[68, 100]), 3))`, out: `0.2 2 pieces, A to C inf A to B 2.032
0.3 1 pieces, A to C 1.392 A to B 2.021`, walk: [
      [`make_moons(n_samples=300, noise=0.07, random_state=12)`, `The 300 moons of the page. A toy made by us. <code>X</code> holds the points, <code>y</code> the moon (0 or 1).`],
      [`radius_neighbors_graph(X, eps, mode="distance")`, `An epsilon graph: an edge between two points closer than <code>eps</code>, and the edge weight is their distance. It is returned as a sparse matrix.`],
      [`shortest_path(G, directed=False)`, `The length of the shortest walk between every pair of points. <code>directed=False</code> lets a walk go both ways along an edge. Unreachable pairs get <code>inf</code>.`],
      [`connected_components(G, directed=False)[0]`, `The number of pieces. <code>[0]</code> keeps the count, the second item is the piece number of every point.`],
      [`d[68, 116]`, `Row 68 is point A, row 116 is point C, row 100 is point B. The same three rows the page uses.`]],
      tip: `Change <code>eps</code> to 0.26 and you get 1 piece and A to C 4.42: the one-edge case.` }],
  check: [
    { q: `On the Manifold tab at ε = 0.2, A and C are only 0.845 apart in a straight line, yet the page says A to C is unreachable. Why?`, options: [`The graph has two pieces, because the closest points of the two moons are 0.258 apart, more than 0.2`, `Distance along the data is a bug when two points are close`, `A and C lie on the same moon, so no walk is needed`], answer: 0, why: `No edge joins the two moons at ε = 0.2, so the moons are separate pieces and a walk cannot cross. A is on the upper moon and C on the lower one; "closer in a straight line" does not matter when the walk has to follow edges.` },
    { q: `At ε = 0.3 the distance along the data from A to C is 1.392 and the straight distance is 0.845. How many times longer is the walk?`, options: [`About 1.2 times`, `About 1.65 times`, `About 4.4 times`, `About 5.2 times`], answer: 1, why: `1.392 ÷ 0.845 = 1.65. The 5.2 times figure belongs to ε = 0.26, where A to C is 4.420 and the walk uses the single edge across the gap.` },
    { q: `You shuffle the digit labels but keep every picture. What happens to the share of images whose nearest image has the same label?`, options: [`It stays 98.5%, because the pictures are unchanged`, `It falls to about 10%, which is chance for 10 digits`, `It falls to 0%`], answer: 1, why: `The neighbours are the same, but the labels no longer follow the pictures. A neighbour has the same shuffled label by chance, about 1 time in 10: 130 of 1,257 images (10.3%). It does not fall to 0%, because a random label still matches by luck.` }],
  teachback: { prompt: `In two sentences, say what the cluster assumption and the manifold assumption each claim, and one thing you could check on your own data to see whether it holds.`, model: `The cluster assumption says points in one cluster share a label, so a class boundary should run through an empty strip; you can look for such a strip and compare its width with the spaces inside the classes. The manifold assumption says the data lies along a thin curved path, so distance should follow the path; you can build an epsilon graph and check how many pieces it has and whether a walk stays on one path.` },
  cheat: `Unlabelled data helps only through an assumption. Smoothness: close points share labels (digits: 98.5% of nearest neighbours agree, 10.3% after shuffling). Cluster: the boundary lies in an empty strip (toy: cut right for 100% at gap 2, about 50% at gap 0). Manifold: measure distance along the data (A to C: unreachable at ε 0.2, 4.420 at 0.26, 1.392 at 0.3). Name the assumption, then test it.`
};
