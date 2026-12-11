"""Reference values from scikit-learn 1.9.1 for assets/ml-semisup.js (Session 12: semi-supervised learning and learning with few labels).
Run (needs numpy, scipy and scikit-learn 1.9.1; the sources folder holds findings12.json, which is cross-checked):
    <venv python> -I tests/make-semisup-reference.py [~/Downloads/AML_Session12_doc_sources]
Writes tests/reference_semisup.json. What it stores (every block says which scikit-learn call made it):
  digits          sha256 of load_digits pixels (uint8) and labels (int8), of the split indices of train_test_split(random_state=12), and the first rows: assets/data/digits.js and pinned12.js must equal them
  lr              LogisticRegression(C, max_iter) at tol = 1e-12 (the exact optimum; scikit-learn's own default tol 1e-4 stops early, the default-tol numbers are stored beside it to show how far off it is):
                  3-class 2-D (C 0.1, 1, 10, 100), binary 2-D, the two moons tips, 50 labelled digits (draw 27) at C = 10 and C = 1, all 1,257 pool digits; coef_, intercept_, probabilities, objective
  graphs          kneighbors_graph with and without the point itself, kNN neighbours of the 1,257 digits (k = 7), rbf_kernel, and the matrices S (LabelSpreading._build_graph) and P (LabelPropagation) of a small set
  spreading       LabelSpreading and LabelPropagation: six-node graph by round (kernel = callable), moons (tips, five alphas, the one wrong label, the five fixed random pairs), the digits draw 27 (knn 7: alpha 0.2, alpha 0.8 and propagation),
                  awkward cases (isolated node, class with no label, one labelled class only, alpha near 1, a tie, no labelled point, bad alpha)
  selftrain       SelfTrainingClassifier(LogisticRegression, threshold): draw 27 (exact optimum and default tol), the 150-point toy, zero pseudo-labels in round 1, all labelled, one class only
  uncertainty     least confidence, margin and entropy of random probability rows and of A, B, C
  active          the active-learning loop in plain scikit-learn with the STABLE tie rule (np.argsort(-score, kind = 'stable')) and the exact entropy: digits (start = the 10 images of default_rng(2000)),
                  margin, least confidence, entropy for 15 rounds of 10 and 'random' with a fixed permutation; and a small 2-D toy with all four strategies
  dijkstra        scipy shortest_path on radius_neighbors_graph of the moons: components and distances at eps 0.2 and 0.3 for A, B, C and 30 fixed pairs
  metrics         recall per class (= per-class accuracy)
  weak            the deck's regular-expression engine on the ten tickets for the default rules and four edits
  moons           first rows of make_moons(300, noise 0.07, random_state 12), for assets/data/toys12.js
"""
import hashlib, json, os, re, sys, warnings

import numpy as np
import sklearn
from scipy import optimize
from scipy.sparse.csgraph import connected_components, shortest_path
from sklearn.datasets import load_digits, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors, kneighbors_graph, radius_neighbors_graph
from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier

warnings.filterwarnings("ignore")
assert sklearn.__version__ == "1.9.1", sklearn.__version__
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/Downloads/AML_Session12_doc_sources")
F = json.load(open(os.path.join(DOCS, "findings12.json")))
R = {"sklearn": sklearn.__version__, "numpy": np.__version__}


def L(a, d=None):
    a = np.asarray(a)
    return (np.round(a, d) if d is not None else a).tolist()


def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


# ============================================================================================ digits and the class split
D = load_digits(); X = D.data / 16.0; y = D.target
Xp, Xt, yp, yt, ip, it = train_test_split(X, y, np.arange(len(y)), test_size=0.3, stratify=y, random_state=12)


def draw(rng, per):
    idx = []
    for k in range(10): idx += list(rng.choice(np.where(yp == k)[0], per, replace=False))
    return np.array(idx)


R["digits"] = {"sha_pixels": sha(D.data.astype(np.uint8)), "sha_labels": sha(D.target.astype(np.int8)), "sha_pool_idx": sha(ip.astype(np.int32)), "sha_test_idx": sha(it.astype(np.int32)),
               "pool_idx_head": ip[:10].tolist(), "test_idx_head": it[:10].tolist(), "n_pool": len(yp), "n_test": len(yt), "first_pixels": D.data[0].astype(int).tolist(), "first_label": int(y[0])}
li = draw(np.random.default_rng(27), 5); yy = np.full(len(yp), -1); yy[li] = yp[li]


# ============================================================================================ logistic regression
def objective(m, Xtr, ytr, C):
    """C * sum log-loss + 1/2 |W|^2 (intercept free): the objective that ML.lrFit minimises (scikit-learn's objective times C n)."""
    cls = m.classes_; lp = m.predict_log_proba(Xtr); idx = np.searchsorted(cls, ytr)
    return float(C * -lp[np.arange(len(ytr)), idx].sum() + 0.5 * (m.coef_ ** 2).sum())


def polished(Xtr, ytr, C):
    """an independent high-precision optimum (scipy L-BFGS-B, ftol 0, long memory) of the same objective, to check the scikit-learn reference at tol 1e-12"""
    cls = np.unique(ytr); K = len(cls); Yi = np.searchsorted(cls, ytr); n, d = Xtr.shape
    if K == 2:
        def fg(p):
            z = Xtr @ p[:d] + p[d]; t = Yi; f = C * (np.logaddexp(0, z) - t * z).sum() + 0.5 * (p[:d] ** 2).sum(); s = 1 / (1 + np.exp(-z)); g = np.zeros(d + 1); c = C * (s - t); g[:d] = Xtr.T @ c + p[:d]; g[d] = c.sum(); return f, g
        r = optimize.minimize(fg, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 100000, "maxcor": 100, "gtol": 1e-13, "ftol": 0, "maxfun": 200000})
        return r.x[:d].reshape(1, d), r.x[d:]
    def fg(p):
        W = p[:K * d].reshape(K, d); b = p[K * d:]; Z = Xtr @ W.T + b; Z -= Z.max(1, keepdims=True); E = np.exp(Z); P = E / E.sum(1, keepdims=True)
        f = C * -np.log(P[np.arange(n), Yi]).sum() + 0.5 * (W ** 2).sum(); Pm = P.copy(); Pm[np.arange(n), Yi] -= 1; Pm *= C
        return f, np.concatenate([(Pm.T @ Xtr + W).ravel(), Pm.sum(0)])
    r = optimize.minimize(fg, np.zeros(K * d + K), jac=True, method="L-BFGS-B", options={"maxiter": 100000, "maxcor": 100, "gtol": 1e-13, "ftol": 0, "maxfun": 200000})
    return r.x[:K * d].reshape(K, d), r.x[K * d:]


def lr_case(name, Xtr, ytr, C, Xq, extra=None, nq=None):
    exact = LogisticRegression(C=C, max_iter=20000, tol=1e-12).fit(Xtr, ytr); dflt = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)
    W2, b2 = polished(Xtr, ytr, C); Pe = exact.predict_proba(Xq)
    # the polished optimum gives the same probabilities as the scikit-learn tol 1e-12 fit (the reference is trustworthy)
    lin = Xq @ W2.T + b2
    if W2.shape[0] == 1: p1 = 1 / (1 + np.exp(-lin[:, 0])); Pp = np.column_stack([1 - p1, p1])
    else: e = np.exp(lin - lin.max(1, keepdims=True)); Pp = e / e.sum(1, keepdims=True)
    agree = float(np.abs(Pe - Pp).max())
    assert agree < 2e-5, (name, agree)  # scikit-learn stops on its ftol (about 64 eps) before the gradient is zero: the ill-conditioned full-pool fit agrees with the polished optimum to about 4e-6
    out = {"C": C, "classes": exact.classes_.tolist(), "coef": L(exact.coef_), "intercept": L(exact.intercept_), "n_iter": int(exact.n_iter_[0]), "objective": objective(exact, Xtr, ytr, C), "objective_default_tol": objective(dflt, Xtr, ytr, C),
           "proba": L(Pe[:nq] if nq else Pe), "pred": exact.predict(Xq).tolist(), "n_iter_default_tol": int(dflt.n_iter_[0]), "proba_default_tol": L(dflt.predict_proba(Xq)[:nq] if nq else dflt.predict_proba(Xq)),
           "pred_default_tol": dflt.predict(Xq).tolist(), "max_proba_difference_default_tol_vs_exact": float(np.abs(dflt.predict_proba(Xq) - Pe).max()), "polished_vs_sklearn_max_proba_diff": agree}
    if extra: out.update(extra)
    return out


rs = np.random.RandomState(5)
Xs3 = np.vstack([rs.normal(0, 0.8, (12, 2)) + c for c in ([-1.5, 0], [1.5, 0.5], [0, 2.2])]); ys3 = np.repeat([0, 1, 2], 12); Xq3 = rs.uniform(-3, 3, (20, 2))
rs = np.random.RandomState(6)
Xb2 = np.vstack([rs.normal(0, 1.1, (20, 2)) + [-1, 0], rs.normal(0, 1.1, (20, 2)) + [1, 0]]); yb2 = np.repeat([0, 1], 20); Xqb = rs.uniform(-3, 3, (20, 2))
Xm, ym = make_moons(n_samples=300, noise=0.07, random_state=12)
tip0 = int(np.argmin(np.where(ym == 0, Xm[:, 0], 9))); tip1 = int(np.argmax(np.where(ym == 1, Xm[:, 0], -9))); tips = np.array([tip0, tip1])
lrs = {"multi_3class": {"X": L(Xs3), "y": ys3.tolist(), "Xq": L(Xq3), "cases": [lr_case("multi", Xs3, ys3, C, Xq3) for C in (0.1, 1.0, 10.0, 100.0)]},
       "binary_blobs": {"X": L(Xb2), "y": yb2.tolist(), "Xq": L(Xqb), "cases": [lr_case("binary", Xb2, yb2, C, Xqb) for C in (0.1, 1.0, 10.0)]}}
unl_m = np.setdiff1d(np.arange(300), tips)
lrs["moons_tips"] = lr_case("tips", Xm[tips], ym[tips], 1.0, Xm[unl_m], extra={"accuracy_on_unlabelled": float(LogisticRegression().fit(Xm[tips], ym[tips]).score(Xm[unl_m], ym[unl_m]))})
lrs["moons_tips"].pop("proba_default_tol"); lrs["moons_tips"]["proba"] = lrs["moons_tips"]["proba"][:20]
assert round(lrs["moons_tips"]["accuracy_on_unlabelled"], 4) == F["moons"]["tips"]["supervised"]
lrs["digits_draw27_C10"] = lr_case("d27", Xp[li], yp[li], 10.0, Xt, nq=40, extra={"accuracy": None})
lrs["digits_draw27_C10"]["accuracy"] = float((np.array(lrs["digits_draw27_C10"]["pred"]) == yt).mean()); lrs["digits_draw27_C10"]["accuracy_default_tol"] = float((np.array(lrs["digits_draw27_C10"]["pred_default_tol"]) == yt).mean())
lrs["digits_draw27_C1"] = lr_case("d27c1", Xp[li], yp[li], 1.0, Xt, nq=40)
lrs["digits_draw27_C1"]["accuracy"] = float((np.array(lrs["digits_draw27_C1"]["pred"]) == yt).mean())
lrs["digits_all_C10"] = lr_case("dall", Xp, yp, 10.0, Xt, nq=20); lrs["digits_all_C10"]["accuracy"] = float((np.array(lrs["digits_all_C10"]["pred"]) == yt).mean())
for k in ("coef", "pred_default_tol"): lrs["digits_all_C10"].pop(k)
R["lr"] = lrs
print("lr done; default-tol difference on the 50-label digits:", lrs["digits_draw27_C10"]["max_proba_difference_default_tol_vs_exact"], flush=True)

# ============================================================================================ graphs
rs = np.random.RandomState(1); Xg = rs.uniform(0, 1, (40, 2)); yg = np.full(40, -1); yg[[0, 1, 2, 3]] = [0, 1, 0, 1]
nn = NearestNeighbors(n_neighbors=5).fit(Xg); d_in, i_in = nn.kneighbors(Xg, 5); d_ex, i_ex = nn.kneighbors(None, 5)
gk = nn.kneighbors_graph(Xg, 5, mode="connectivity").toarray()                                    # the METHOD with the training points as queries is what the knn kernel of LabelSpreading uses: it includes the point itself
gk_fn = kneighbors_graph(Xg, 5, mode="connectivity").toarray()                                      # the FUNCTION kneighbors_graph(X, 5) (include_self False) leaves the point out: the same as kneighbors(None)
rs_ = LabelSpreading(kernel="knn", n_neighbors=5, alpha=0.3).fit(Xg, yg); Sk = rs_._build_graph(); Sk = Sk.toarray() if hasattr(Sk, "toarray") else np.asarray(Sk)
rp_ = LabelPropagation(kernel="knn", n_neighbors=5).fit(Xg, yg); Pk = rp_._build_graph(); Pk = Pk.toarray() if hasattr(Pk, "toarray") else np.asarray(Pk)
rr_ = LabelSpreading(kernel="rbf", gamma=3.0, alpha=0.3).fit(Xg, yg); Sr = np.asarray(rr_._build_graph())
rq_ = LabelPropagation(kernel="rbf", gamma=3.0).fit(Xg, yg); Pr = np.asarray(rq_._build_graph())
nnp = NearestNeighbors(n_neighbors=7).fit(Xp); dp, ipn = nnp.kneighbors(nnp._fit_X, 7)
R["graphs"] = {"X": L(Xg), "y": yg.tolist(), "knn5_including_self": i_in.tolist(), "knn5_including_self_dist": L(d_in), "knn5_excluding_self": i_ex.tolist(), "knn5_connectivity_diag": float(np.trace(gk)), "knn5_function_diag": float(np.trace(gk_fn)), "knn5_function_equals_excluding_self": bool((gk_fn == (np.eye(40)[i_ex].sum(1))).all()),
               "knn5_connectivity_row_sums": gk.sum(1).tolist(), "rbf3": L(rbf_kernel(Xg, Xg, gamma=3.0)), "S_knn5": L(Sk), "P_knn5": L(Pk), "S_rbf3": L(Sr), "P_rbf3": L(Pr),
               "digits_knn7": ipn.tolist(), "digits_knn7_dist_head": L(dp[:20]), "digits_knn7_self_first": bool((ipn[:, 0] == np.arange(len(yp))).all()),
               "digits_pool_duplicates": int(len(yp) - len(np.unique(np.round(Xp, 9), axis=0)))}

# ============================================================================================ spreading
names = ["a1", "a2", "a3", "b1", "b2", "b3"]


def toyW(bridge):
    Wm = np.zeros((6, 6))
    for (a, b), w in {("a1", "a2"): 1, ("a1", "a3"): 1, ("a2", "a3"): 1, ("b1", "b2"): 1, ("b1", "b3"): 1, ("b2", "b3"): 1, ("a3", "b1"): bridge}.items():
        Wm[names.index(a), names.index(b)] = Wm[names.index(b), names.index(a)] = w
    return Wm


def callable_kernel(Wm):
    """scikit-learn's LabelPropagation divides the affinity matrix it gets from a callable kernel IN PLACE: hand it a copy every time, or the next fit sees a row-normalised matrix"""
    return lambda A, B=None: Wm.copy()


y6 = np.array([0, -1, -1, -1, -1, 1]); sp_out = {"nodes": names, "y": y6.tolist()}
for bridge in (0.2, 1.0):
    Wm = toyW(bridge); blk = {"W": L(Wm), "propagation": {}, "spreading_0.2": {}, "spreading_0.99": {}}
    for r in (1, 2, 3, 5, 10, 30, 200):
        for key, mk in (("propagation", lambda r: LabelPropagation(kernel=callable_kernel(Wm), max_iter=r, tol=0)), ("spreading_0.2", lambda r: LabelSpreading(kernel=callable_kernel(Wm), alpha=0.2, max_iter=r, tol=0)),
                        ("spreading_0.99", lambda r: LabelSpreading(kernel=callable_kernel(Wm), alpha=0.99, max_iter=r, tol=0))):
            m_ = mk(r).fit(np.zeros((6, 1)), y6); blk[key][str(r)] = {"F": L(m_.label_distributions_), "n_iter": int(m_.n_iter_)}
    for key, mk in (("propagation", lambda: LabelPropagation(kernel=callable_kernel(Wm), max_iter=100000, tol=1e-13)), ("spreading_0.2", lambda: LabelSpreading(kernel=callable_kernel(Wm), alpha=0.2, max_iter=100000, tol=1e-13)),
                    ("spreading_0.99", lambda: LabelSpreading(kernel=callable_kernel(Wm), alpha=0.99, max_iter=100000, tol=1e-13))):
        m_ = mk().fit(np.zeros((6, 1)), y6); blk[key]["converged"] = {"F": L(m_.label_distributions_), "n_iter": int(m_.n_iter_), "transduction": m_.transduction_.tolist()}
    # the plain average-of-neighbours rule and the signed spreading, in numpy (what the by-hand page shows)
    f = np.array([1.0, 0, 0, 0, 0, -1.0]); hist = [f.copy()]
    for _ in range(200):
        g = Wm @ f / Wm.sum(1); g[0], g[5] = 1.0, -1.0; f = g; hist.append(f.copy())
    blk["avg_rule"] = {str(r): L(hist[r]) for r in (0, 1, 2, 3, 5, 10, 200)}
    dg = np.sqrt(Wm.sum(0)); Sm = Wm / dg[:, None] / dg[None, :]; y0 = np.array([1.0, 0, 0, 0, 0, -1.0])
    for al in (0.2, 0.5, 0.99):
        f = y0.copy(); h = [f.copy()]
        for _ in range(200): f = al * (Sm @ f) + (1 - al) * y0; h.append(f.copy())
        blk[f"signed_{al}"] = {str(r): L(h[r]) for r in (0, 1, 2, 3, 5, 10, 200)}
    sp_out[f"bridge_{bridge}"] = blk
for r in ("0", "1", "2", "3", "5", "10", "200"):
    assert [round(v, 4) for v in sp_out["bridge_0.2"]["avg_rule"][r]] == F["graph_toy"]["scores_by_round"][r], r

# moons
y2 = np.full(300, -1); y2[tips] = ym[tips]; u2 = y2 == -1
mo = {"tips": [tip0, tip1], "alpha": {}}
for a in (0.2, 0.5, 0.8, 0.95, 0.99):
    m_ = LabelSpreading(kernel="rbf", gamma=20, alpha=a, max_iter=5000).fit(Xm, y2); mo["alpha"][str(a)] = {"accuracy": float(m_.score(Xm[u2], ym[u2])), "n_iter": int(m_.n_iter_), "transduction": m_.transduction_.tolist()}
    if a == 0.99: mo["alpha"][str(a)]["F"] = L(m_.label_distributions_)
assert [round(mo["alpha"][k]["accuracy"], 4) for k in ("0.2", "0.5", "0.8", "0.95", "0.99")] == [F["moons"]["tips"]["label_spreading_by_alpha"][k] for k in ("0.2", "0.5", "0.8", "0.95", "0.99")]
mid0 = int(np.argmin(np.where(ym == 0, np.abs(Xm[:, 0]) + np.abs(Xm[:, 1] - 1.0), 9))); y3 = y2.copy(); y3[mid0] = 1; u3 = y3 == -1
m3 = LabelSpreading(kernel="rbf", gamma=20, alpha=0.99, max_iter=5000).fit(Xm, y3)
mo["one_wrong"] = {"point": mid0, "accuracy": float(m3.score(Xm[u3], ym[u3])), "share_moon0_turned_wrong": float((m3.transduction_[ym == 0] == 1).mean()), "n_iter": int(m3.n_iter_)}
assert round(mo["one_wrong"]["accuracy"], 4) == F["moons"]["one_wrong_label"]["label_spreading_accuracy_on_unlabelled"]
mo["pairs"] = []
rng = np.random.default_rng(31)
for _ in range(5):
    a_, b_ = int(rng.choice(np.where(ym == 0)[0])), int(rng.choice(np.where(ym == 1)[0])); yp2 = np.full(300, -1); yp2[[a_, b_]] = ym[[a_, b_]]; u_ = yp2 == -1
    rec = {"labelled": [a_, b_]}
    for a in (0.99, 0.2):
        m_ = LabelSpreading(kernel="rbf", gamma=20, alpha=a, max_iter=5000).fit(Xm, yp2); rec[f"spreading_{a}"] = {"accuracy": float(m_.score(Xm[u_], ym[u_])), "n_iter": int(m_.n_iter_)}
    rec["supervised"] = float(LogisticRegression().fit(Xm[[a_, b_]], ym[[a_, b_]]).score(Xm[u_], ym[u_])); mo["pairs"].append(rec)
mk_ = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2).fit(Xm, y2); mo["knn7_alpha0.2"] = {"accuracy": float(mk_.score(Xm[u2], ym[u2])), "n_iter": int(mk_.n_iter_), "transduction": mk_.transduction_.tolist()}
mp_ = LabelPropagation(kernel="rbf", gamma=20, max_iter=5000).fit(Xm, y2); mo["propagation_rbf20"] = {"accuracy": float(mp_.score(Xm[u2], ym[u2])), "n_iter": int(mp_.n_iter_), "transduction": mp_.transduction_.tolist()}
# overlapping blobs: ten labels, knn 7 alpha 0.2 (a fixed draw, so that the JS and scikit-learn see the same numbers)
rng = np.random.default_rng(900); N = 600; yb = np.repeat([0, 1], N // 2); Xb = rng.normal(0, 1.5, (N, 2)) + np.where(yb[:, None] == 0, [-1.0, 0.0], [1.0, 0.0])
lb = np.concatenate([rng.choice(np.where(yb == 0)[0], 5, replace=False), rng.choice(np.where(yb == 1)[0], 5, replace=False)]); yb_ = np.full(N, -1); yb_[lb] = yb[lb]; ub = yb_ == -1
mb = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2, max_iter=200).fit(Xb, yb_)
mo["overlap_draw900"] = {"labelled": lb.tolist(), "spreading_knn7_alpha0.2": float(mb.score(Xb[ub], yb[ub])), "n_iter": int(mb.n_iter_), "transduction": mb.transduction_.tolist(), "supervised": float(LogisticRegression().fit(Xb[lb], yb[lb]).score(Xb[ub], yb[ub]))}
sp_out["moons"] = mo

# digits, draw 27
dg = {}
for name, mk in (("spreading_knn7_alpha0.2", lambda: LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2)), ("propagation_knn7", lambda: LabelPropagation(kernel="knn", n_neighbors=7)),
                 ("spreading_knn7_alpha0.8", lambda: LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.8))):
    m_ = mk().fit(Xp, yy); un = yy == -1
    dg[name] = {"n_iter": int(m_.n_iter_), "transduction": m_.transduction_.tolist(), "F_rows": {str(i): L(m_.label_distributions_[i], 12) for i in range(0, len(yp), 97)}, "test_pred": m_.predict(Xt).tolist(),
                "test_accuracy": float(m_.score(Xt, yt)), "unlabelled_accuracy": float((m_.transduction_[un] == yp[un]).mean()), "test_proba_rows": L(m_.predict_proba(Xt[:30]), 12)}
assert round(dg["spreading_knn7_alpha0.2"]["test_accuracy"], 3) == 0.933
sp_out["digits_draw27"] = dg
# awkward cases
aw = {}
W5 = np.zeros((5, 5)); W5[0, 1] = W5[1, 0] = W5[1, 2] = W5[2, 1] = 1.0; W5[2, 3] = W5[3, 2] = 1.0                                            # node 4 has no edge at all
y5 = np.array([0, -1, -1, 1, -1])
for key, mk in (("spreading", lambda: LabelSpreading(kernel=callable_kernel(W5), alpha=0.3, max_iter=200, tol=1e-9)), ("propagation", lambda: LabelPropagation(kernel=callable_kernel(W5), max_iter=200, tol=1e-9))):
    m_ = mk().fit(np.zeros((5, 1)), y5); aw[f"isolated_{key}"] = {"W": L(W5), "y": y5.tolist(), "F": L(m_.label_distributions_), "transduction": m_.transduction_.tolist(), "n_iter": int(m_.n_iter_)}
W4 = W5[:4, :4]; y4 = y5[:4]                                                                                                               # the same graph WITHOUT the isolated node: what the connected points should get
for key, mk in (("spreading", lambda: LabelSpreading(kernel=callable_kernel(W4), alpha=0.3, max_iter=200, tol=1e-9)), ("propagation", lambda: LabelPropagation(kernel=callable_kernel(W4), max_iter=200, tol=1e-9))):
    m_ = mk().fit(np.zeros((4, 1)), y4); aw[f"isolated_{key}"]["without_the_node"] = {"F": L(m_.label_distributions_), "n_iter": int(m_.n_iter_), "transduction": m_.transduction_.tolist()}
y6b = np.array([0, -1, -1, 2, -1, -1])                                                                                                        # class 1 has no labelled point
for key, mk in (("spreading", lambda: LabelSpreading(kernel=callable_kernel(toyW(0.2)), alpha=0.2, max_iter=500, tol=1e-9)), ("propagation", lambda: LabelPropagation(kernel=callable_kernel(toyW(0.2)), max_iter=500, tol=1e-9))):
    m_ = mk().fit(np.zeros((6, 1)), y6b); aw[f"missing_class_{key}"] = {"y": y6b.tolist(), "classes": m_.classes_.tolist(), "F": L(m_.label_distributions_), "transduction": m_.transduction_.tolist(), "n_iter": int(m_.n_iter_)}
y6c = np.array([1, -1, -1, -1, -1, -1])                                                                                                       # one labelled class only
for key, mk in (("spreading", lambda: LabelSpreading(kernel=callable_kernel(toyW(0.2)), alpha=0.2)), ("propagation", lambda: LabelPropagation(kernel=callable_kernel(toyW(0.2))))):
    m_ = mk().fit(np.zeros((6, 1)), y6c); aw[f"one_class_{key}"] = {"y": y6c.tolist(), "classes": m_.classes_.tolist(), "F": L(m_.label_distributions_), "transduction": m_.transduction_.tolist(), "n_iter": int(m_.n_iter_)}
for al in (0.9999, 0.999):
    for mi in (30, 5000):
        m_ = LabelSpreading(kernel=callable_kernel(toyW(0.2)), alpha=al, max_iter=mi, tol=1e-3).fit(np.zeros((6, 1)), y6); aw[f"alpha_{al}_max_iter_{mi}"] = {"F": L(m_.label_distributions_), "n_iter": int(m_.n_iter_), "transduction": m_.transduction_.tolist()}
W3 = np.array([[0, 1.0, 0], [1.0, 0, 1.0], [0, 1.0, 0]]); y3t = np.array([0, -1, 1])                                                           # the middle node is exactly between the two labels
for key, mk in (("spreading", lambda: LabelSpreading(kernel=callable_kernel(W3), alpha=0.5, max_iter=50, tol=1e-9)), ("propagation", lambda: LabelPropagation(kernel=callable_kernel(W3), max_iter=50, tol=1e-9))):
    m_ = mk().fit(np.zeros((3, 1)), y3t); aw[f"tie_{key}"] = {"F": L(m_.label_distributions_, 12), "transduction": m_.transduction_.tolist(), "n_iter": int(m_.n_iter_)}
errs = {}
for key, fn in (("no_labelled_point", lambda: LabelSpreading(kernel=callable_kernel(toyW(0.2))).fit(np.zeros((6, 1)), np.full(6, -1))), ("alpha_1", lambda: LabelSpreading(kernel=callable_kernel(toyW(0.2)), alpha=1.0).fit(np.zeros((6, 1)), y6)),
                ("alpha_0", lambda: LabelSpreading(kernel=callable_kernel(toyW(0.2)), alpha=0.0).fit(np.zeros((6, 1)), y6))):
    try: fn(); errs[key] = None
    except Exception as e: errs[key] = type(e).__name__ + ": " + str(e).split("\n")[0][:160]
aw["errors"] = errs; sp_out["awkward"] = aw
R["spreading"] = sp_out
print("spreading done", flush=True)

# ============================================================================================ self-training
st = {}
for name, tol in (("exact", 1e-12), ("default_tol", 1e-4)):
    s_ = SelfTrainingClassifier(LogisticRegression(C=10, max_iter=20000 if tol < 1e-6 else 3000, tol=tol), threshold=0.8).fit(Xp, yy); m = s_.labeled_iter_ > 0
    st[f"draw27_{name}"] = {"labeled_iter": s_.labeled_iter_.tolist(), "transduction": s_.transduction_.tolist(), "n_iter": int(s_.n_iter_), "termination": s_.termination_condition_, "test_accuracy": float(s_.score(Xt, yt)),
                            "share_pseudo_labelled": float(m.mean()), "pseudo_label_accuracy": float((s_.transduction_[m] == yp[m]).mean()),
                            "per_round_new": [int((s_.labeled_iter_ == r).sum()) for r in range(1, int(s_.n_iter_) + 1)]}
    accr = []
    for r in range(0, 11): accr.append(float(SelfTrainingClassifier(LogisticRegression(C=10, max_iter=20000 if tol < 1e-6 else 3000, tol=tol), threshold=0.8, max_iter=r).fit(Xp, yy).score(Xt, yt)))
    st[f"draw27_{name}"]["accuracy_after_round"] = accr
assert round(st["draw27_default_tol"]["test_accuracy"], 3) == 0.907
# toy of the deck (150 points, default_rng(3))
rng = np.random.default_rng(3); n = 75
Xs = np.vstack([rng.normal(0, 1.1, (n, 2)) + [-1.8, 0], rng.normal(0, 1.1, (n, 2)) + [1.8, 0]]); ys = np.repeat([0, 1], n)
lab = np.concatenate([rng.choice(np.where(ys == 0)[0], 3, replace=False), rng.choice(np.where(ys == 1)[0], 3, replace=False)]); ysp = np.full(2 * n, -1); ysp[lab] = ys[lab]
for name, tol in (("exact", 1e-12), ("default_tol", 1e-4)):
    s_ = SelfTrainingClassifier(LogisticRegression(C=10, max_iter=20000 if tol < 1e-6 else 3000, tol=tol), threshold=0.9, max_iter=50).fit(Xs, ysp)
    st[f"toy150_{name}"] = {"labeled_iter": s_.labeled_iter_.tolist(), "n_iter": int(s_.n_iter_), "termination": s_.termination_condition_, "transduction": s_.transduction_.tolist(),
                            "per_round_new": [int((s_.labeled_iter_ == r).sum()) for r in range(1, int(s_.n_iter_) + 1)], "accuracy_all": float((s_.predict(Xs) == ys).mean()),
                            "pseudo_label_accuracy": float((s_.transduction_[s_.labeled_iter_ > 0] == ys[s_.labeled_iter_ > 0]).mean())}
st["toy150_labelled"] = lab.tolist()
# edge cases (small toy: ten points)
rs = np.random.RandomState(8); Xe = np.vstack([rs.normal(0, 0.7, (10, 2)) + [-2, 0], rs.normal(0, 0.7, (10, 2)) + [2, 0]]); ye = np.repeat([0, 1], 10); yep = np.full(20, -1); yep[[0, 1, 10, 11]] = ye[[0, 1, 10, 11]]
st["edge_X"] = L(Xe); st["edge_y"] = ye.tolist(); st["edge_y_partial"] = yep.tolist()
s_ = SelfTrainingClassifier(LogisticRegression(C=1, max_iter=20000, tol=1e-12), threshold=0.999999).fit(Xe, yep)
st["no_new_in_round_1"] = {"n_iter": int(s_.n_iter_), "termination": s_.termination_condition_, "labeled_iter": s_.labeled_iter_.tolist()}
s_ = SelfTrainingClassifier(LogisticRegression(C=1, max_iter=20000, tol=1e-12), threshold=0.5).fit(Xe, yep)
st["threshold_0.5"] = {"n_iter": int(s_.n_iter_), "termination": s_.termination_condition_, "labeled_iter": s_.labeled_iter_.tolist(), "transduction": s_.transduction_.tolist()}
s_ = SelfTrainingClassifier(LogisticRegression(C=1, max_iter=20000, tol=1e-12), threshold=0.9, max_iter=1).fit(Xe, yep)
st["max_iter_1"] = {"n_iter": int(s_.n_iter_), "termination": s_.termination_condition_, "labeled_iter": s_.labeled_iter_.tolist()}
s_ = SelfTrainingClassifier(LogisticRegression(C=1, max_iter=20000, tol=1e-12), threshold=0.9, max_iter=0).fit(Xe, yep)
st["max_iter_0"] = {"n_iter": int(s_.n_iter_), "termination": s_.termination_condition_, "labeled_iter": s_.labeled_iter_.tolist()}
s_ = SelfTrainingClassifier(LogisticRegression(C=1, max_iter=20000, tol=1e-12), threshold=0.9).fit(Xe, ye)
st["all_labelled"] = {"n_iter": int(s_.n_iter_), "termination": s_.termination_condition_, "labeled_iter": s_.labeled_iter_.tolist()}
yone = np.full(20, -1); yone[[0, 1]] = 0
try: SelfTrainingClassifier(LogisticRegression(C=1)).fit(Xe, yone); st["one_class_error"] = None
except Exception as e: st["one_class_error"] = type(e).__name__ + ": " + str(e)
# the 30 labelled draws of the class (default_rng(0..29), 5 per digit): self-training at scikit-learn's default tol (the class mean 0.907) and at the exact optimum
dd = []
for sd in range(30):
    li_ = draw(np.random.default_rng(sd), 5); y_ = np.full(len(yp), -1); y_[li_] = yp[li_]; row = []
    for tol in (1e-4, 1e-9):
        s_ = SelfTrainingClassifier(LogisticRegression(C=10, max_iter=20000 if tol < 1e-6 else 3000, tol=tol), threshold=0.8).fit(Xp, y_); m_ = s_.labeled_iter_ > 0
        row += [float(s_.score(Xt, yt)), float(m_.mean()), float((s_.transduction_[m_] == yp[m_]).mean())]
    dd.append(row)
dd = np.array(dd)
st["draws30"] = {"default_tol": {"mean_accuracy": float(dd[:, 0].mean()), "mean_share": float(dd[:, 1].mean()), "mean_pseudo_accuracy": float(dd[:, 2].mean())},
                 "exact": {"mean_accuracy": float(dd[:, 3].mean()), "mean_share": float(dd[:, 4].mean()), "mean_pseudo_accuracy": float(dd[:, 5].mean())},
                 "max_abs_accuracy_difference": float(np.abs(dd[:, 0] - dd[:, 3]).max()), "draws_that_differ": int((np.abs(dd[:, 0] - dd[:, 3]) > 1e-9).sum())}
assert round(st["draws30"]["default_tol"]["mean_accuracy"], 3) == F["digits_main"]["self_training"]["mean"], st["draws30"]
R["selftrain"] = st
print("selftrain done", flush=True)

# ============================================================================================ uncertainty
rs = np.random.RandomState(3); Pu = rs.dirichlet([1, 1, 1, 1], 25); Pu[3] = [0.25, 0.25, 0.25, 0.25]; Pu[4] = [1, 0, 0, 0]; Pu[5] = [0.5, 0.5, 0, 0]
srt = np.sort(Pu, axis=1); ent = -(np.where(Pu > 0, Pu * np.log(np.where(Pu > 0, Pu, 1)), 0)).sum(1)
R["uncertainty"] = {"P": L(Pu), "least_confidence": L(1 - srt[:, -1]), "margin": L(srt[:, -1] - srt[:, -2]), "entropy": L(ent), "toy": F["uncertainty_toy"]}

# ============================================================================================ active learning (the same loop as findings12.py with the stable tie rule and the exact entropy)
def al_scores(strategy, Pp):
    srt = np.sort(Pp, axis=1)
    return {"least confidence": 1 - srt[:, -1], "margin": -(srt[:, -1] - srt[:, -2]), "entropy": -(np.where(Pp > 0, Pp * np.log(np.where(Pp > 0, Pp, 1)), 0)).sum(1)}[strategy]


def al_run(Xtr, ytr, Xte, yte, start, strategy, rounds, batch, C, perm=None):
    lab = list(start); pool = np.setdiff1d(np.arange(len(ytr)), lab); mdl = LogisticRegression(C=C, max_iter=20000, tol=1e-12).fit(Xtr[lab], ytr[lab]); accs = [float(mdl.score(Xte, yte))]; picks = []
    for r in range(rounds):
        if strategy == "random":
            lab_set = set(lab); pick = np.array([i for i in perm if i not in lab_set][:batch])
        else:
            sc = al_scores(strategy, mdl.predict_proba(Xtr[pool])); pick = pool[np.argsort(-sc, kind="stable")[:batch]]
        lab += list(pick); pool = np.setdiff1d(pool, pick); mdl = LogisticRegression(C=C, max_iter=20000, tol=1e-12).fit(Xtr[lab], ytr[lab]); accs.append(float(mdl.score(Xte, yte))); picks.append([int(i) for i in pick])
    return {"picks": picks, "accuracy": accs, "labels": [len(start) + batch * r for r in range(rounds + 1)]}


start27 = draw(np.random.default_rng(2000), 1); perm_d = np.random.default_rng(7).permutation(len(yp))
al = {"start": start27.tolist(), "perm": perm_d.tolist(), "digits": {}}
for strat in ("margin", "least confidence", "entropy"): al["digits"][strat] = al_run(Xp, yp, Xt, yt, start27, strat, 15, 10, 10.0)
al["digits"]["random"] = al_run(Xp, yp, Xt, yt, start27, "random", 15, 10, 10.0, perm=perm_d)
rs = np.random.RandomState(11); Xa = np.vstack([rs.normal(0, 1.2, (60, 2)) + [-1.2, 0], rs.normal(0, 1.2, (60, 2)) + [1.2, 0]]); ya = np.repeat([0, 1], 60); Xat = np.vstack([rs.normal(0, 1.2, (200, 2)) + [-1.2, 0], rs.normal(0, 1.2, (200, 2)) + [1.2, 0]]); yat = np.repeat([0, 1], 200)
start_t = np.array([0, 1, 60, 61]); perm_t = np.random.default_rng(8).permutation(120)
al["toy"] = {"X": L(Xa), "y": ya.tolist(), "Xtest": L(Xat), "ytest": yat.tolist(), "start": start_t.tolist(), "perm": perm_t.tolist(), "C": 1.0, "batch": 5, "rounds": 8, "runs": {}}
for strat in ("margin", "least confidence", "entropy"): al["toy"]["runs"][strat] = al_run(Xa, ya, Xat, yat, start_t, strat, 8, 5, 1.0)
al["toy"]["runs"]["random"] = al_run(Xa, ya, Xat, yat, start_t, "random", 8, 5, 1.0, perm=perm_t)
# the 20 seeds of the deck at scikit-learn's default tol (the class numbers: reproduced here from the same loop) and at the exact optimum with the stable tie rule: how far the class means move
# (a live run of the library has the exact optimum). Seeds 2000 + s, means at 10, 60, 110 and 160 labels.
def al_seed(strategy, seed, tol, stable):
    rng = np.random.default_rng(seed); lab = list(draw(rng, 1)); pool = np.setdiff1d(np.arange(len(yp)), lab)
    mk = lambda: LogisticRegression(C=10, max_iter=20000 if tol < 1e-6 else 3000, tol=tol)
    m = mk().fit(Xp[lab], yp[lab]); acc = [float(m.score(Xt, yt))]
    for r in range(15):
        if strategy == "random": pick = rng.choice(pool, 10, replace=False)
        else:
            Pp = m.predict_proba(Xp[pool]); srt = np.sort(Pp, axis=1)
            sc = {"least confidence": 1 - srt[:, -1], "margin": -(srt[:, -1] - srt[:, -2]), "entropy": -(Pp * np.log(Pp + 1e-12)).sum(1)}[strategy]
            pick = pool[np.argsort(-sc, kind="stable" if stable else "quicksort")[:10]]
        lab += list(pick); pool = np.setdiff1d(pool, pick); m = mk().fit(Xp[lab], yp[lab]); acc.append(float(m.score(Xt, yt)))
    return acc, [int(i) for i in lab[:10]]
means = {}
for strat in ("random", "least confidence", "margin", "entropy"):
    d_ = np.array([al_seed(strat, 2000 + s, 1e-4, False)[0] for s in range(20)]).mean(0); e_ = np.array([al_seed(strat, 2000 + s, 1e-12, True)[0] for s in range(20)]).mean(0)
    means[strat] = {"labels_at": [10, 60, 110, 160], "default_tol_mean": [round(float(d_[i]), 4) for i in (0, 5, 10, 15)], "exact_mean": [round(float(e_[i]), 4) for i in (0, 5, 10, 15)],
                    "deck_mean": [F["active_learning"]["curves"][strat]["mean"][i] for i in (0, 5, 10, 15)]}
    assert means[strat]["default_tol_mean"] == means[strat]["deck_mean"], (strat, means[strat])
al["means_20_seeds"] = means
al["margin_exact_seeds"] = {str(2000 + s): {"start": al_seed("margin", 2000 + s, 1e-12, True)[1], "accuracy": al_seed("margin", 2000 + s, 1e-12, True)[0]} for s in range(5)}
R["active"] = al
# the class loop (np.argsort, 1e-12 in the entropy, default tol) against the exact one: how many picks differ, informational
print("active done", flush=True)

# ============================================================================================ dijkstra on the moons
EPSV = 0.2
cross = np.hypot(Xm[ym == 0][:, None, 0] - Xm[ym == 1][None, :, 0], Xm[ym == 0][:, None, 1] - Xm[ym == 1][None, :, 1])


def near(cls, target): return int(np.argmin(np.where(ym == cls, np.hypot(Xm[:, 0] - target[0], Xm[:, 1] - target[1]), 9)))


pa, pb, pc = near(0, (-0.87, 0.5)), near(0, (0.87, 0.5)), near(1, (0.0, 0.5)); rng = np.random.default_rng(5)
pairs = [[int(a), int(b)] for a, b in rng.integers(0, 300, (30, 2))]
dj = {"A": pa, "B": pb, "C": pc, "closest_points_of_different_moons": float(cross.min()), "pairs": pairs, "eps": {}}
for e in (0.2, 0.3, 0.1, 0.6):
    G = radius_neighbors_graph(Xm, e, mode="distance"); SP = shortest_path(G, directed=False); nc, lab_ = connected_components(G, directed=False)
    inf = lambda v: None if not np.isfinite(v) else float(v)
    dj["eps"][str(e)] = {"components": int(nc), "sizes": np.bincount(lab_).tolist(), "n_edges": int(G.nnz // 2), "along_A_B": inf(SP[pa, pb]), "along_A_C": inf(SP[pa, pc]), "along_B_C": inf(SP[pb, pc]),
                         "pairs": [inf(SP[a, b]) for a, b in pairs]}
dj["straight_A_B"] = float(np.hypot(*(Xm[pa] - Xm[pb]))); dj["straight_A_C"] = float(np.hypot(*(Xm[pa] - Xm[pc])))
assert round(dj["eps"]["0.2"]["along_A_B"], 4) == F["manifold"]["along_data_A_B"] and dj["eps"]["0.2"]["along_A_C"] is None and dj["eps"]["0.2"]["components"] == 2
R["dijkstra"] = dj

# ============================================================================================ metrics
rs = np.random.RandomState(2); yt_ = rs.randint(0, 4, 60); yp_ = np.where(rs.rand(60) < 0.7, yt_, rs.randint(0, 4, 60))
R["metrics"] = {"y_true": yt_.tolist(), "y_pred": yp_.tolist(), "recall": L(recall_score(yt_, yp_, average=None, labels=[0, 1, 2, 3])), "support": L(np.bincount(yt_, minlength=4)), "correct": L(np.diag(confusion_matrix(yt_, yp_, labels=[0, 1, 2, 3]))),
                "accuracy": float((yt_ == yp_).mean())}

# ============================================================================================ weak supervision (the deck's engine: re.search of "kw1|kw2" case-insensitively, rules vote once, strict top-two tie)
tickets = [(r["text"], r["truth"]) for r in F["weak_supervision"]["tickets"]]


def weak(rules):
    rows = []
    for text, truth in tickets:
        votes = {}
        for name, kws, lab in rules:
            ks = [k.strip() for k in kws if k.strip()]
            if ks and re.search("|".join(re.escape(k) for k in ks), text, re.I): votes[name] = lab
        cnt = {}
        for lab in votes.values(): cnt[lab] = cnt.get(lab, 0) + 1
        top = sorted(cnt.items(), key=lambda kv: -kv[1]); final = None if not top or (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0]
        rows.append({"majority": final, "status": "none" if not top else "tie" if final is None else "label", "n_votes": len(votes)})
    cov = [r for r, (t, tr) in zip(rows, tickets) if r["majority"] is not None]
    right = sum(r["majority"] == tr for r, (t, tr) in zip(rows, tickets) if r["majority"] is not None)
    return {"rows": rows, "labelled": len(cov), "right": int(right), "wrong": len(cov) - int(right), "tie": sum(r["status"] == "tie" for r in rows), "none": sum(r["status"] == "none" for r in rows)}


base = [("r1", ["refund", "charged"], "billing"), ("r2", ["password", "login", "email"], "account"), ("r3", ["crash", "slow"], "bug")]
variants = {"default": base, "delete_refund_rule": base[1:], "add_please_to_billing": [("r1", ["refund", "charged", "please"], "billing")] + base[1:], "extra_account_rule": base + [("r4", ["cannot", "forgot"], "account")],
            "two_rules_same_label": base + [("r4", ["crashes", "keeps"], "bug")], "empty_keyword_and_case": [("r1", ["REFUND", "", " charged "], "billing")] + base[1:]}
R["weak"] = {"tickets": [{"text": t, "truth": tr} for t, tr in tickets], "variants": {k: {"rules": [{"name": n, "keywords": kw, "label": lb} for n, kw, lb in v], **weak(v)} for k, v in variants.items()}}
d_ = R["weak"]["variants"]["default"]; w = F["weak_supervision"]
assert (d_["labelled"], d_["right"], d_["wrong"], d_["none"], d_["tie"]) == (w["labelled_by_rules"], w["right"], w["wrong"], w["no_rule_fired"], w["tie_between_rules"])

# ============================================================================================ moons (the points of toys12.js)
R["moons"] = {"X_head": L(Xm[:6]), "X_tail": L(Xm[-3:]), "y_sum": int(ym.sum()), "tip0": tip0, "tip1": tip1, "sha_X": sha(np.round(Xm, 9)), "mid0": mid0, "A": pa, "B": pb, "C": pc}

def clean(v):
    """JSON has no NaN: scikit-learn gives nan for the all-zero row of the label-propagation matrix (an unlabelled point without neighbours); it is stored as null"""
    if isinstance(v, float) and not np.isfinite(v): return None
    if isinstance(v, dict): return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list): return [clean(x) for x in v]
    return v


json.dump(clean(R), open(os.path.join(ROOT, "tests", "reference_semisup.json"), "w"), separators=(",", ":"), allow_nan=False)
print("wrote tests/reference_semisup.json", round(os.path.getsize(os.path.join(ROOT, "tests", "reference_semisup.json")) / 1024), "KB")
