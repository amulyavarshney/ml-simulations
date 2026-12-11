"""Writes the two data files of the Session 12 semi-supervised pages (all numbers come from scikit-learn 1.9.1 and from findings12.json; nothing is typed in by hand):
  assets/data/toys12.js    the toys made by us: the 300 two moons (make_moons(300, noise 0.07, random_state 12)) with the two tips, the middle point that gets the wrong label and the manifold points A, B, C;
                           the 600 overlapping blobs of slide 17 (default_rng(900)) with their 10 labelled points; the 150-point blob toy of the self-training slide (default_rng(3)) with its 6 labelled
                           points; the six-node graph; the ten support tickets and the three keyword rules; the uncertainty rows A, B, C
  assets/data/pinned12.js  the digits split (pool and test rows of train_test_split(random_state=12)), the single labelled draw of the class code slides (draw 27 of 30, default_rng(27)) with the test
                           predictions of the three models, the self-training round table and the label-spreading scores, the digits of slides 3, 5 and 19, a class active-learning run, and the whole of
                           findings12.json, figure_numbers12.json and chunk_outputs12.json (every class number the pages quote)
Run:  <venv python> -I tests/make_semisup_data.py [~/Downloads/AML_Session12_doc_sources]
      (the folder holds findings12.json, deck/figures12/figure_numbers12.json and deck/chunk_outputs12.json; needs numpy, scipy and scikit-learn 1.9.1)
The script ASSERTS that it reproduces the numbers of chunk_outputs12.json (supervised 0.857, self-training 0.907 with 88.9% pseudo-labelled and 92.0% right, label spreading 0.933 with 90.5% right)
and the toy numbers of findings12.json, then writes the two files. Digits themselves are NOT stored again: assets/data/digits.js (MLDATA.digits) equals load_digits (checked by tests/test-semisup.js)."""
import json, os, sys, warnings

import numpy as np
import sklearn
from scipy.sparse.csgraph import connected_components, shortest_path
from sklearn.datasets import load_digits, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors, radius_neighbors_graph
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier

warnings.filterwarnings("ignore")
assert sklearn.__version__ == "1.9.1", sklearn.__version__
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/Downloads/AML_Session12_doc_sources")
F = json.load(open(os.path.join(DOCS, "findings12.json")))
FIG = json.load(open(os.path.join(DOCS, "deck", "figures12", "figure_numbers12.json")))
CHUNK = json.load(open(os.path.join(DOCS, "deck", "chunk_outputs12.json")))


def dump(o):
    return json.dumps(o, separators=(",", ":"), allow_nan=False)


def r6(a, d=6):
    return [round(float(v), d) for v in np.ravel(a)]


# ================================================================================================================= digits: the common setup (as findings12.py)
D = load_digits(); X = D.data / 16.0; y = D.target
Xp, Xt, yp, yt, ip, it = train_test_split(X, y, np.arange(len(y)), test_size=0.3, stratify=y, random_state=12)
assert len(yp) == 1257 and len(yt) == 540


def draw(rng, per):
    idx = []
    for k in range(10): idx += list(rng.choice(np.where(yp == k)[0], per, replace=False))
    return np.array(idx)


def lr(C=10.0): return LogisticRegression(C=C, max_iter=3000)


def partial(li): yy = np.full(len(yp), -1); yy[li] = yp[li]; return yy


# ----------------------------------------------------------------------------------------------------------------- the class draw (27 of 30)
li = draw(np.random.default_rng(27), 5); yy = partial(li); unl = yy == -1
sup = lr().fit(Xp[li], yp[li]); sup_pred = sup.predict(Xt)
st = SelfTrainingClassifier(lr(), threshold=0.8).fit(Xp, yy); st_pred = st.predict(Xt); m = st.labeled_iter_ > 0
ls = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2).fit(Xp, yy); ls_pred = ls.predict(Xt)
out = {"self": [f"supervised only: {sup.score(Xt, yt):.3f}", f"self-training:   {st.score(Xt, yt):.3f}", f"pseudo-labelled: {100 * m.mean():.1f}% of the pool", f"pseudo-labels that are right: {100 * (st.transduction_[m] == yp[m]).mean():.1f}%"],
       "spread": [f"supervised only: {sup.score(Xt, yt):.3f}", f"label spreading: {ls.score(Xt, yt):.3f}", f"labels given to the unlabelled images: {100 * (ls.transduction_[unl] == yp[unl]).mean():.1f}% right"]}
assert out["self"] == CHUNK["outputs"]["self"] and out["spread"] == CHUNK["outputs"]["spread"], (out, CHUNK["outputs"])
print("class draw 27 reproduces chunk_outputs12.json:", out["self"][:2], out["spread"][1])

rounds = []                                  # test accuracy after r rounds of self-training: SelfTrainingClassifier(max_iter=r) (r = 0 is the supervised model)
acc_after = []
for r in range(0, 11):
    s_ = SelfTrainingClassifier(lr(), threshold=0.8, max_iter=r).fit(Xp, yy); acc_after.append(round(float(s_.score(Xt, yt)), 4))
for r in range(1, 11):
    sel = st.labeled_iter_ == r; cnt = np.bincount(st.transduction_[sel], minlength=10); right = int((st.transduction_[sel] == yp[sel]).sum())
    rounds.append({"round": r, "new": int(sel.sum()), "per_class": cnt.tolist(), "right": right, "model_accuracy_after_round": acc_after[r]})
class_draw = {
    "seed": 27, "per_class": 5, "labelled": li.tolist(), "settings": "LogisticRegression(C=10, max_iter=3000); SelfTrainingClassifier(threshold=0.8, max_iter=10); LabelSpreading(knn, n_neighbors=7, alpha=0.2); scikit-learn default tol",
    "supervised": {"accuracy": round(float(sup.score(Xt, yt)), 4), "test_pred": sup_pred.tolist()},
    "self_training": {"accuracy": round(float(st.score(Xt, yt)), 4), "test_pred": st_pred.tolist(), "n_iter": int(st.n_iter_), "termination": st.termination_condition_, "labeled_iter": st.labeled_iter_.tolist(),
                      "transduction": st.transduction_.tolist(), "share_pseudo_labelled": round(float(m.mean()), 4), "pseudo_label_accuracy": round(float((st.transduction_[m] == yp[m]).mean()), 4),
                      "never_labelled": int((st.labeled_iter_ == -1).sum()), "accuracy_after_round": acc_after, "rounds": rounds},
    "label_spreading": {"accuracy": round(float(ls.score(Xt, yt)), 4), "test_pred": ls_pred.tolist(), "n_iter": int(ls.n_iter_), "transduction": ls.transduction_.tolist(), "unlabelled_accuracy": round(float((ls.transduction_[unl] == yp[unl]).mean()), 4),
                        "F6": r6(ls.label_distributions_, 6), "F_shape": list(ls.label_distributions_.shape)}}

# ----------------------------------------------------------------------------------------------------------------- slides 3 and 5: the 50 labelled and 30 shown unlabelled images; the shuffled labels
f03_li = draw(np.random.default_rng(0), 5); f03_unl = np.setdiff1d(np.arange(len(yp)), f03_li); f03_show = np.random.default_rng(1).choice(f03_unl, 30, replace=False)
shuffled = np.random.default_rng(0).permutation(yp)
nn = NearestNeighbors(n_neighbors=2).fit(Xp); nb = nn.kneighbors(Xp)[1][:, 1]
assert round(float((yp == yp[nb]).mean()), 4) == FIG["smooth_digits"]["nearest_neighbour_same_digit"] and round(float((shuffled == shuffled[nb]).mean()), 4) == FIG["smooth_digits"]["shuffled_labels"]

# ----------------------------------------------------------------------------------------------------------------- slide 19: the digits a model trained on 10 labelled images is unsure about
rng = np.random.default_rng(2000); start19 = draw(rng, 1); pool19 = np.setdiff1d(np.arange(len(yp)), start19)
m10 = lr().fit(Xp[start19], yp[start19]); P = m10.predict_proba(Xp[pool19]); srt = np.sort(P, axis=1); margin = srt[:, -1] - srt[:, -2]
items = []
for grp, sel in (("torn", np.argsort(margin)[:3]), ("sure", np.argsort(-margin)[:3])):
    for j in sel:
        o = np.argsort(-P[j]); i = int(pool19[j])
        items.append({"group": grp, "pool_row": i, "digit_row": int(ip[i]), "truth": int(yp[i]), "top": int(o[0]), "p_top": round(float(P[j, o[0]]), 3), "second": int(o[1]), "p_second": round(float(P[j, o[1]]), 3),
                      "margin": round(float(margin[j]), 4), "pixels": [int(round(v * 16)) for v in Xp[i]]})
assert [{k: it_[k] for k in ("top", "p_top", "second", "p_second", "truth")} for it_ in items[:3]] == FIG["uncertain_digits"]["torn"]
assert [{k: it_[k] for k in ("top", "p_top", "second", "p_second", "truth")} for it_ in items[3:]] == FIG["uncertain_digits"]["sure"]
uncertain = {"start": start19.tolist(), "model": FIG["uncertain_digits"]["model"], "test_accuracy": round(float(m10.score(Xt, yt)), 4), "items": items}

# the start set of the deck's active-learning code chunk (r2.choice(..., 1) with replacement) and the class run it prints
r2 = np.random.default_rng(2000); start_chunk = np.concatenate([r2.choice(np.where(yp == k)[0], 1) for k in range(10)])
clf = lr(); lab = list(start_chunk); picks = []; accs = []
for r in range(15):
    clf.fit(Xp[lab], yp[lab]); accs.append(round(float(clf.score(Xt, yt)), 4)); rest = np.setdiff1d(np.arange(len(yp)), lab)
    p = np.sort(clf.predict_proba(Xp[rest]), axis=1); mg = p[:, -1] - p[:, -2]; new = rest[np.argsort(mg)[:10]]; picks.append(new.tolist()); lab += list(new)
clf.fit(Xp[lab], yp[lab]); accs.append(round(float(clf.score(Xt, yt)), 4))
assert "%d labels: test accuracy %.3f" % (len(lab), accs[-1]) == CHUNK["outputs"]["active"][0], (len(lab), accs[-1])
active_run = {"strategy": "margin", "model": "LogisticRegression(C=10, max_iter=3000)", "start_chunk": start_chunk.tolist(), "start_findings": start19.tolist(), "start_sets_equal": bool(set(start_chunk) == set(start19)),
              "picks": picks, "accuracy": accs, "labels": [10 + 10 * r for r in range(16)], "note": "the deck's code chunk; start = r2.choice(where(y_pool == k)[0], 1) for each digit, rng(2000)"}
print("active run:", accs[-1], "start sets equal:", active_run["start_sets_equal"])

# the 7 nearest pool images (the image itself included: what LabelSpreading's knn kernel uses) as scikit-learn lists them. The digits are whole numbers of 1/16, so squared distances are exact and many rows have an
# EXACT tie between the 7th and the 8th image; scikit-learn's argpartition takes one of the two, ML.knnGraph takes the lower row number. They differ in 5 rows; a page that must give the class numbers digit for
# digit uses this table (ML.poolKnn7()).
nn7b = NearestNeighbors(n_neighbors=7).fit(Xp); i7 = nn7b.kneighbors(Xp, 7)[1]
D2 = np.concatenate([((Xp[a:a + 100, None, :] - Xp[None, :, :]) ** 2).sum(2) for a in range(0, len(yp), 100)])
low = np.argsort(D2, axis=1, kind="stable")[:, :7]                                       # the lower-row-number rule of ML.knnGraph
srt = np.sort(D2, axis=1); tie_rows = [int(r) for r in np.where(srt[:, 6] == srt[:, 7])[0]]
differs = [int(r) for r in range(len(yp)) if set(low[r]) != set(i7[r])]
assert len(differs) == 5 and set(differs) <= set(tie_rows) and (np.sort(np.take_along_axis(D2, i7, 1), 1) == srt[:, :7]).all(), (differs, tie_rows)
knn7_pool = {"k": 7, "includes_self": True, "boundary_tie_rows": tie_rows, "rows_that_differ_from_lower_row_rule": differs,
             "note": "NearestNeighbors(7).fit(Xpool).kneighbors(Xpool): row r lists the 7 nearest pool rows of pool row r, nearest first (row r itself first unless an identical image ties); flat 1,257 x 7. boundary_tie_rows: the 7th and 8th image are at exactly the same distance",
             "nbr": i7.ravel().tolist()}

pinned = {"version": 1, "sklearn": sklearn.__version__, "knn7_pool": knn7_pool, "split": {"random_state": 12, "test_size": 0.3, "stratify": True, "pool_idx": ip.tolist(), "test_idx": it.tolist(), "pool": 1257, "test": 540},
          "f03": {"labelled": f03_li.tolist(), "shown_unlabelled": f03_show.tolist(), "note": "slide 3: draw(default_rng(0), 5) and default_rng(1).choice(unlabelled, 30)"},
          "smooth": {"shuffled_pool_labels": shuffled.tolist(), "note": "default_rng(0).permutation(pool labels): slide 5, nearest-neighbour agreement 0.9849 against 0.1034"},
          "class_draw": class_draw, "uncertain": uncertain, "active_run": active_run,
          "findings": F, "figures": FIG, "chunks": CHUNK}

# ================================================================================================================= toys (made by us)
MOON_NOISE = F["moons"]["noise"]
Xm, ym = make_moons(n_samples=300, noise=MOON_NOISE, random_state=12)
tip0 = int(np.argmin(np.where(ym == 0, Xm[:, 0], 9))); tip1 = int(np.argmax(np.where(ym == 1, Xm[:, 0], -9)))
assert np.allclose(Xm[tip0], F["moons"]["labelled_points"]["class0_tip"], atol=1e-3) and np.allclose(Xm[tip1], F["moons"]["labelled_points"]["class1_tip"], atol=1e-3)
mid0 = int(np.argmin(np.where(ym == 0, np.abs(Xm[:, 0]) + np.abs(Xm[:, 1] - 1.0), 9)))
assert np.allclose(Xm[mid0], F["moons"]["one_wrong_label"]["wrong_point"], atol=1e-3)
EPS = F["manifold"]["eps"]; G = radius_neighbors_graph(Xm, EPS, mode="distance"); SP = shortest_path(G, directed=False)


def near(cls, target): return int(np.argmin(np.where(ym == cls, np.hypot(Xm[:, 0] - target[0], Xm[:, 1] - target[1]), 9)))


pa, pb, pc = near(0, (-0.87, 0.5)), near(0, (0.87, 0.5)), near(1, (0.0, 0.5))
assert np.allclose(Xm[pa], F["manifold"]["A_moon0"], atol=1e-3) and np.allclose(Xm[pb], F["manifold"]["B_moon0"], atol=1e-3) and np.allclose(Xm[pc], F["manifold"]["C_moon1"], atol=1e-3)
assert round(float(SP[pa, pb]), 4) == F["manifold"]["along_data_A_B"] and not np.isfinite(SP[pa, pc]) and F["manifold"]["along_data_A_C"] is None
assert connected_components(G, directed=False)[0] == F["manifold"]["graph_components_at_eps"]
moons = {"n": 300, "noise": MOON_NOISE, "random_state": 12, "X": [[float(a), float(b)] for a, b in Xm], "y": ym.tolist(), "tip0": tip0, "tip1": tip1, "wrong_label_point": mid0, "wrong_label_given": 1,
         "labelled_points": F["moons"]["labelled_points"],
         "manifold": {"eps": EPS, "A": pa, "B": pb, "C": pc, "A_xy": Xm[pa].round(3).tolist(), "B_xy": Xm[pb].round(3).tolist(), "C_xy": Xm[pc].round(3).tolist(),
                      "closest_points_of_different_moons": F["manifold"]["closest_points_of_different_moons"]},
         "rule": "tip0 = the point of class 0 with the smallest x; tip1 = the point of class 1 with the largest x; wrong_label_point = the class-0 point nearest to (0, 1) in |dx| + |dy| (it is given the label 1); A, B, C = the points of class 0, 0, 1 nearest to (-0.87, 0.5), (0.87, 0.5), (0, 0.5)"}

rng = np.random.default_rng(900); N = 600; SD = F["overlap"]["sd"]
yb = np.repeat([0, 1], N // 2); Xb = rng.normal(0, SD, (N, 2)) + np.where(yb[:, None] == 0, [-1.0, 0.0], [1.0, 0.0])
lb = np.concatenate([rng.choice(np.where(yb == 0)[0], 5, replace=False), rng.choice(np.where(yb == 1)[0], 5, replace=False)])
overlap = {"n": N, "sd": SD, "centres": F["overlap"]["centres"], "numpy_seed": 900, "X": [[round(float(a), 6), round(float(b), 6)] for a, b in Xb], "y": yb.tolist(), "labelled": lb.tolist(),
           "note": "the picture of slide 17 (default_rng(900)); the class numbers are means over 100 such draws (default_rng(900 + s)), see findings.overlap"}

rng = np.random.default_rng(3); n = 75
Xs = np.vstack([rng.normal(0, 1.1, (n, 2)) + [-1.8, 0], rng.normal(0, 1.1, (n, 2)) + [1.8, 0]]); ys = np.repeat([0, 1], n)
lab = np.concatenate([rng.choice(np.where(ys == 0)[0], 3, replace=False), rng.choice(np.where(ys == 1)[0], 3, replace=False)]); ysp = np.full(2 * n, -1); ysp[lab] = ys[lab]
chk = []
for r in (0, 1, 2, 4):
    s_ = SelfTrainingClassifier(LogisticRegression(C=10), threshold=0.9, max_iter=r).fit(Xs, ysp); lab_now = s_.transduction_ if r > 0 else ysp; mm = lab_now >= 0
    chk.append({"round": r, "labelled": int(mm.sum())})
assert [c["labelled"] for c in chk] == [c["labelled"] for c in FIG["self_training_toy"]["rounds"]], (chk, FIG["self_training_toy"]["rounds"])
selftrain = {"n": 2 * n, "X": [[round(float(a), 6), round(float(b), 6)] for a, b in Xs], "y": ys.tolist(), "labelled": lab.tolist(), "threshold": 0.9, "C": 10, "numpy_seed": 3,
             "rounds_in_deck": FIG["self_training_toy"]["rounds"], "note": "the toy of slide 8 (two blobs, sd 1.1, centres -1.8 and +1.8, 75 points each, 3 labelled per blob); the deck shows rounds 0, 1, 2 and 4"}

gt = F["graph_toy"]
graph_toy = {"nodes": gt["nodes"], "edges": gt["edges"], "labelled": gt["labelled"], "bridge": 0.2, "scores_by_round": gt["scores_by_round"], "rounds_until_signs_final": gt["rounds_until_signs_final"],
             "strong_bridge_weight_1_converged": gt["strong_bridge_weight_1_converged"],
             "layout": {"a1": [0.12, 0.2], "a2": [0.12, 0.8], "a3": [0.38, 0.5], "b1": [0.62, 0.5], "b2": [0.88, 0.8], "b3": [0.88, 0.2]}}

ws = F["weak_supervision"]
RULES = [{"name": "refund_or_charged", "keywords": ["refund", "charged"], "label": "billing"}, {"name": "password_login_email", "keywords": ["password", "login", "email"], "label": "account"},
         {"name": "crash_or_slow", "keywords": ["crash", "slow"], "label": "bug"}]
tickets = [{"text": r["text"], "truth": r["truth"]} for r in ws["tickets"]]
weak = {"tickets": tickets, "rules": RULES, "labels": ["billing", "account", "bug", "other"], "deck": {k: ws[k] for k in ("n", "labelled_by_rules", "right", "wrong", "no_rule_fired", "tie_between_rules")},
        "majority_in_deck": [r["majority"] for r in ws["tickets"]], "votes_in_deck": [r["votes"] for r in ws["tickets"]]}

toys = {"version": 1, "sklearn": sklearn.__version__, "note": "TOYS made by us (sklearn make_moons, numpy normal draws); the deck numbers are in pinned12.js", "moons": moons, "overlap": overlap, "selftrain": selftrain,
        "graph_toy": graph_toy, "weak": weak, "uncertainty": F["uncertainty_toy"]}

# ================================================================================================================= write
HEAD_TOYS = """/* The TOY data sets of the Session 12 pages (semi-supervised learning). Every one of them is MADE BY US (scikit-learn make_moons and numpy random draws), not real data: a page that shows them must say "TOY made by us".
 * Read it with ML.toys12() from ml-semisup.js. Browser: window.TOYS12. Node: module.exports (also sets globalThis.TOYS12).
 *   moons         300 points of make_moons(300, noise 0.07, random_state 12): X [[x, y]], y, tip0 and tip1 (the far tip of each moon: the two labelled points of the class), wrong_label_point (a point in the middle
 *                 of moon 0 that gets the WRONG label 1), manifold {eps 0.2, A, B, C (row numbers), the xy of the three points}, the rule that picked them
 *   overlap       600 points of two overlapping blobs (centres -1 and +1 on the x axis, sd 1.5), numpy default_rng(900), and the 10 labelled rows of slide 17
 *   selftrain     the 150-point two-blob toy of slide 8 (default_rng(3)) with its 6 labelled rows, threshold 0.9, C 10
 *   graph_toy     the six-node graph (a1, a2, a3, b1, b2, b3), its edges, the two labelled nodes, a layout in [0, 1] x [0, 1] and the scores by round of findings12.json
 *   weak          the ten support tickets (text and true label), the three keyword rules of the deck and what the deck's regular-expression code gave for them
 *   uncertainty   the rows A, B, C of slide 19 with the three measures of findings12.json
 * Built by tests/make_semisup_data.py (which asserts every number against findings12.json and figure_numbers12.json). */
"""
HEAD_PINNED = """/* The PINNED numbers of the Session 12 pages (scikit-learn 1.9.1): everything the class code printed and everything a page quotes, so that a page can show the class numbers exactly.
 * Read it with ML.pinned12() from ml-semisup.js. Browser: window.PINNED12. Node: module.exports (also sets globalThis.PINNED12).
 *   split         the digits split of train_test_split(test_size 0.3, stratify, random_state 12): pool_idx (1,257 rows of MLDATA.digits, in the order of the pool) and test_idx (540 rows). Pool row r is digit pool_idx[r].
 *   f03           slide 3: the 50 labelled pool rows (5 per digit, default_rng(0)) and 30 unlabelled rows that are shown
 *   smooth        slide 5: the pool labels shuffled (default_rng(0).permutation), for the nearest-neighbour agreement 98.49% against 10.34%
 *   class_draw    draw 27 of the 30 (default_rng(27), 5 labelled pool rows per digit = 50): the test predictions and test accuracy of the supervised model (0.857), self-training (0.907; labeled_iter and
 *                 transduction per pool row, the round table: new pseudo-labels per round and per digit, how many are right, the test accuracy after each round) and label spreading (0.933; transduction,
 *                 the score matrix F as 1,257 x 10 numbers to 6 decimals), with scikit-learn's default tol (see the header of ml-semisup.js: a tightly converged logistic regression gives other numbers)
 *   uncertain     slide 19: the 10 labelled rows (one per digit, default_rng(2000)), the test accuracy of the model they give (0.5259), and three torn and three sure digits with their pixels (0 to 16),
 *                 truth, top two digits and probabilities
 *   active_run    the deck's active-learning code chunk (margin, 10 start images, batch 10, 15 rounds): the picks of every round and the test accuracy after each (160 labels: 0.937)
 *   knn7_pool     the 7 nearest pool images of every pool image as scikit-learn lists them (flat 1,257 x 7, the image itself included), with the rows where the 7th and 8th image tie exactly and the 5 rows where scikit-learn's pick differs from the lower row number: ML.poolKnn7()
 *   findings, figures, chunks   the whole of findings12.json, figure_numbers12.json and chunk_outputs12.json (every number of the deck)
 * Built by tests/make_semisup_data.py (which asserts the class numbers against chunk_outputs12.json). */
"""
WRAP = "(function (g) {\n  var D = %s;\n  g.%s = D;\n  if (typeof module === 'object' && module.exports) module.exports = D;\n})(typeof self !== 'undefined' ? self : globalThis);\n"


def write(name, var, head, obj):
    txt = head + WRAP % (dump(obj), var)
    p = os.path.join(ROOT, "assets", "data", name)
    open(p, "w").write(txt); print("wrote", name, round(len(txt.encode()) / 1024), "KB")
    assert len(txt.encode()) < 600 * 1024


write("toys12.js", "TOYS12", HEAD_TOYS, toys)
write("pinned12.js", "PINNED12", HEAD_PINNED, pinned)
