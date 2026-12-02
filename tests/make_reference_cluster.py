"""Reference values from scikit-learn and SciPy for assets/ml-cluster.js.
Run from anywhere:  python3 tests/make_reference_cluster.py [folder with SPINE.md, findings.json, hand_em.json]
(needs numpy, scipy, scikit-learn and pandas; the folder defaults to ~/Downloads/AML_Session8_doc_sources).
Writes tests/reference_cluster.json: K-means from fixed starting centres (KMeans, Lloyd), the four hierarchical linkages
(scipy.cluster.hierarchy.linkage, fcluster), Gaussian mixtures from fixed starting parameters for the four covariance types
(GaussianMixture with means_init, weights_init, precisions_init: one, five and many EM steps, reg_covar 1e-6 and 5e-2, one, two and three
dimensions), silhouette and adjusted Rand index, PCA with and without whitening, the six-customer EM example, and the facts about the
5,852 real customers (assets/data/retail.js) that do not depend on a random start: skewness, correlations, the BIC of scikit-learn's own
5-component fit and of its collapsed fit (re-scored by the JavaScript), the PCA of the six features, the pinned K-means and GMM solutions."""
import json, os, re, sys, warnings
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score, silhouette_samples

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/Downloads/AML_Session8_doc_sources")
rs = np.random.RandomState(20268)
ref = {}
L = lambda a: np.asarray(a).tolist()

# ------------------------------------------------------------------ small data sets
def blobs(n, centres, sds, rs):
    X = []
    for c, s in zip(centres, sds):
        X.append(rs.normal(c, s, size=(n // len(centres), len(c))))
    return np.vstack(X)
X2 = blobs(150, [[-2, -1], [2, -1.5], [0, 2.5]], [0.8, 0.9, 0.7], rs)                      # three clusters, 2-D
A3 = np.array([[1.0, 0.6, 0.0], [0.0, 1.0, 0.8], [0.3, 0.0, 1.0]])
X4 = rs.normal(size=(200, 3)) @ A3 + np.repeat(np.array([[0, 0, 0], [3, 1, 0], [-2, 3, 1], [1, -3, 2]]), 50, axis=0)   # four clusters, 3-D

# ------------------------------------------------------------------ K-means from fixed centres
ref["kmeans"] = []
for name, X, k, tol, pick in [("two_d_k3_tol_default", X2, 3, 1e-4, [0, 60, 120]), ("two_d_k5_tol0", X2, 5, 0.0, [3, 33, 66, 99, 140]), ("three_d_k4_tol_default", X4, 4, 1e-4, [5, 70, 120, 190]), ("two_d_k3_loose", X2, 3, 0.05, [10, 70, 130])]:
    init = X[pick] + 0.3
    km = KMeans(k, init=init, n_init=1, algorithm="lloyd", max_iter=300, tol=tol).fit(X)
    ref["kmeans"].append({"name": name, "X": L(X), "k": k, "tol": tol, "init": L(init), "labels": L(km.labels_), "centers": L(km.cluster_centers_), "inertia": float(km.inertia_), "n_iter": int(km.n_iter_)})

# ------------------------------------------------------------------ hierarchical clustering
def hc_case(name, X):
    c = {"name": name, "X": L(X), "linkages": {}}
    for m in ["single", "complete", "average", "ward"]:
        Z = linkage(X, m); n = len(X)
        ks = [k for k in (2, 3, 4, 6) if k < n]
        h = Z[:, 2]; cuts = [float((h[i] + h[i + 1]) / 2) for i in (n // 3, n // 2, n - 4) if i + 1 < len(h)]
        c["linkages"][m] = {"Z": L(Z), "maxclust": {str(k): L(fcluster(Z, k, "maxclust")) for k in ks}, "distance": [{"t": t, "labels": L(fcluster(Z, t, "distance"))} for t in cuts]}
    return c
ref["hclust"] = [hc_case("three_d_n40", rs.normal(size=(40, 3)) * [1, 2, 0.5] + np.repeat([[0, 0, 0], [3, 3, 0]], 20, axis=0)), hc_case("two_d_blobs_n60", blobs(60, [[-2, 0], [2, 0], [0, 3]], [0.6, 0.6, 0.6], rs))]
ref["hclust_six"] = {m: L(linkage(np.array([[1.0], [2], [3], [6], [9], [11]]), m)) for m in ["single", "complete", "average", "ward"]}

# ------------------------------------------------------------------ Gaussian mixtures from fixed starting parameters
def native_init(ct, covs):
    K, d = len(covs), covs[0].shape[0]
    if ct == "full": use = [c.copy() for c in covs]; prec = np.array([np.linalg.inv(c) for c in use])
    elif ct == "tied": use = [covs[0].copy()] * K; prec = np.linalg.inv(covs[0])
    elif ct == "diag": var = np.array([np.diag(c) for c in covs]); use = [np.diag(v) for v in var]; prec = 1 / var
    else: var = np.array([np.mean(np.diag(c)) for c in covs]); use = [v * np.eye(d) for v in var]; prec = 1 / var
    return use, prec

def gmm_cases(name, X, means, covs, weights, cases):
    out = {"name": name, "X": L(X), "K": len(means), "d": X.shape[1], "means": L(means), "weights": L(weights), "cases": []}
    for ct in ["spherical", "diag", "tied", "full"]:
        use, prec = native_init(ct, covs)
        for max_iter, tol, reg in cases:
            g = GaussianMixture(len(means), covariance_type=ct, means_init=means, weights_init=weights, precisions_init=prec, max_iter=max_iter, tol=tol, reg_covar=reg, n_init=1).fit(X)
            n = len(X)
            out["cases"].append({"cov": ct, "max_iter": max_iter, "tol": tol, "reg": reg, "covs_init": L(use), "weights": L(g.weights_), "means": L(g.means_), "covariances": L(g.covariances_),
                                 "loglik": float(g.score(X) * n), "bic": float(g.bic(X)), "aic": float(g.aic(X)), "n_iter": int(g.n_iter_), "converged": bool(g.converged_), "proba": L(g.predict_proba(X)), "n_params": int(g._n_parameters())})
    return out
CASES = [(1, 0.0, 1e-6), (5, 0.0, 1e-6), (300, 1e-3, 1e-6), (300, 1e-6, 5e-2)]
Xg = np.vstack([rs.multivariate_normal([-2, -1], [[1.0, 0.7], [0.7, 0.8]], 40), rs.multivariate_normal([2, 0], [[0.6, -0.4], [-0.4, 1.2]], 30), rs.multivariate_normal([0, 3], [[0.5, 0.0], [0.0, 0.3]], 20)])
rs.shuffle(Xg)
ref["gmm"] = [
    gmm_cases("two_d_k3", Xg, np.array([[-1.5, -0.5], [1.0, 0.5], [0.0, 2.0]]), [np.array([[1.5, 0.2], [0.2, 1.0]]), np.array([[1.0, -0.3], [-0.3, 2.0]]), np.array([[0.8, 0.0], [0.0, 0.6]])], np.array([0.4, 0.35, 0.25]), CASES),
    gmm_cases("one_d_k2", np.concatenate([rs.normal(0, 1, 40), rs.normal(4, 1.5, 30)])[:, None], np.array([[0.5], [3.0]]), [np.array([[2.0]]), np.array([[3.0]])], np.array([0.5, 0.5]), CASES),
    gmm_cases("three_d_k2", X4[::2], np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 1.0]]), [np.eye(3) * 2, np.array([[2.0, 0.5, 0.0], [0.5, 1.5, 0.2], [0.0, 0.2, 1.0]])], np.array([0.6, 0.4]), CASES[:3]),
]

# ------------------------------------------------------------------ Gaussian log-density
from scipy.stats import multivariate_normal
gauss = []
for d in (1, 2, 3):
    A = rs.normal(size=(d, d)); S = A @ A.T + 0.3 * np.eye(d); m = rs.normal(size=d); xs = rs.normal(size=(5, d)) * 2
    gauss.append({"d": d, "mean": L(m), "cov": L(S), "x": L(xs), "logpdf": L(np.atleast_1d(multivariate_normal(m, S).logpdf(xs)))})
ref["gauss"] = gauss

# ------------------------------------------------------------------ the six-customer example
x6 = np.array([1.0, 2, 3, 6, 9, 11])[:, None]
hand = json.load(open(os.path.join(DOCS, "hand_em.json")))
six = {"hand": hand, "sklearn": {}}
for it in (1, 8):
    g = GaussianMixture(2, covariance_type="spherical", means_init=[[2.0], [8.0]], precisions_init=1 / np.array([2.0, 2.0]) ** 2, weights_init=[0.5, 0.5], max_iter=it, tol=0, n_init=1).fit(x6)
    six["sklearn"][str(it)] = {"means": L(g.means_.ravel()), "var": L(g.covariances_), "weights": L(g.weights_)}
ref["six"] = six

# ------------------------------------------------------------------ silhouette and adjusted Rand index
sil = []
lab_blob = KMeans(4, n_init=3, random_state=0).fit_predict(X4)
lab_rand = rs.randint(0, 3, size=60); lab_rand[7] = 3     # cluster 3 has exactly one member
for name, X, lab in [("blobs_k4", X4, lab_blob), ("random_labels_with_singleton", X4[:60], lab_rand), ("two_d_k3", X2, KMeans(3, n_init=3, random_state=1).fit_predict(X2))]:
    sil.append({"name": name, "X": L(X), "labels": L(lab), "score": float(silhouette_score(X, lab)), "samples": L(silhouette_samples(X, lab))})
ref["silhouette"] = sil
pairs = [("random_4_vs_3", rs.randint(0, 4, 120), rs.randint(0, 3, 120)), ("permuted_same", lab_blob, (lab_blob + 2) % 4), ("one_cluster_each", np.zeros(30, int), np.zeros(30, int)),
         ("kmeans_vs_random", lab_blob, rs.randint(0, 4, 200)), ("nested", np.repeat(np.arange(6), 10), np.repeat(np.arange(3), 20)), ("all_singletons", np.arange(20), np.arange(20)), ("one_vs_many", np.zeros(40, int), rs.randint(0, 5, 40))]
ref["ari"] = [{"name": n, "a": L(a), "b": L(b), "ari": float(adjusted_rand_score(a, b))} for n, a, b in pairs]

# ------------------------------------------------------------------ PCA
Xp = rs.normal(size=(80, 5)) @ rs.normal(size=(5, 5)) + 3
pc = []
for scale in (False, True):
    Xin = (Xp - Xp.mean(0)) / Xp.std(0) if scale else Xp
    p = PCA().fit(Xin); pw = PCA(whiten=True).fit(Xin)
    pc.append({"scale": scale, "X": L(Xp), "ratio": L(p.explained_variance_ratio_), "values": L(p.explained_variance_), "components": L(p.components_), "scores": L(p.transform(Xin)), "white_scores": L(pw.transform(Xin))})
ref["pca"] = pc

# ------------------------------------------------------------------ the real customers
txt = open(os.path.join(ROOT, "assets", "data", "retail.js")).read()
R = json.loads(re.search(r"var R = (\{.*\});", txt).group(1))
COLS = R["columns"]
df = pd.DataFrame({c: R[c] for c in COLS}); df.insert(0, "customer_id", R["ids"])
rfm = df[COLS[:3]].to_numpy(float)
def log_std(a):
    Lg = np.log1p(a); mu, sd = Lg.mean(0), Lg.std(0); return (Lg - mu) / sd, mu, sd
Z, mu, sd = log_std(rfm); X6, mu6, sd6 = log_std(df[COLS].to_numpy(float))
real = {"n": len(df), "col_sums": {c: float(df[c].sum()) for c in COLS}, "id_sum": int(df.customer_id.sum()), "mean": L(mu), "sd": L(sd), "Z_first": L(Z[:3]), "Z_last": L(Z[-2:]),
        "skew_raw": {c: float(df[c].skew()) for c in COLS[:3]}, "skew_log": {c: float(np.log1p(df[c]).skew()) for c in COLS[:3]}, "corr_log": L(np.corrcoef(Z.T)),
        "share_one_order": float((df.frequency == 1).mean())}
GMM_KW = dict(n_init=10, reg_covar=1e-2, random_state=1)
def gmm_dump(g, Zd):
    n = len(Zd)
    return {"weights": L(g.weights_), "means": L(g.means_), "covariances": L(g.covariances_), "loglik": float(g.score(Zd) * n), "bic": float(g.bic(Zd)), "aic": float(g.aic(Zd)), "sizes": L(np.bincount(g.predict(Zd), minlength=len(g.weights_))),
            "min_eig": float(min(np.linalg.eigvalsh(c).min() for c in g.covariances_))}
g5 = GaussianMixture(5, covariance_type="full", **GMM_KW).fit(Z)
real["gmm5"] = gmm_dump(g5, Z); real["gmm5"]["proba_first"] = L(g5.predict_proba(Z[:5]))
real["gmm8_collapsed"] = gmm_dump(GaussianMixture(8, covariance_type="full", n_init=5, random_state=1).fit(Z), Z)              # scikit-learn default reg_covar = 1e-6
real["gmm8_regularised"] = gmm_dump(GaussianMixture(8, covariance_type="full", **GMM_KW).fit(Z), Z)
p6 = PCA().fit(X6); k6 = KMeans(5, n_init=10, random_state=0).fit(X6); p3 = PCA(3).fit(X6); k6p = KMeans(5, n_init=10, random_state=0).fit(p3.transform(X6))
p3w = PCA(3, whiten=True).fit(X6); k6w = KMeans(5, n_init=10, random_state=0).fit(p3w.transform(X6))
real["pca6"] = {"ratio": L(p6.explained_variance_ratio_), "components": L(p6.components_), "scores_first": L(p6.transform(X6)[:3]), "white3_first": L(p3w.transform(X6)[:3])}
Zstd = (rfm - rfm.mean(0)) / rfm.std(0)
def km_dump(X, k):
    m = KMeans(k, n_init=10, random_state=0).fit(X)
    return {"centers": L(m.cluster_centers_), "sizes": L(np.bincount(m.labels_, minlength=k)), "inertia": float(m.inertia_), "silhouette": float(silhouette_score(X, m.labels_)), "labels_head": L(m.labels_[:40])}
real["pinned"] = {"kmeans4_raw": km_dump(rfm, 4), "kmeans4_std": km_dump(Zstd, 4), "kmeans4_log": km_dump(Z, 4), "kmeans5_log": km_dump(Z, 5),
                  "kmeans5_six": {"centers": L(k6.cluster_centers_)}, "kmeans5_pc3": {"centers": L(k6p.cluster_centers_)}, "kmeans5_pc3_whitened": {"centers": L(k6w.cluster_centers_), "sizes": L(np.bincount(k6w.labels_))}}
real["pinned_ari"] = {"kmeans5_vs_gmm5": float(adjusted_rand_score(KMeans(5, n_init=10, random_state=0).fit(Z).labels_, g5.predict(Z))), "six_vs_pc3": float(adjusted_rand_score(k6.labels_, k6p.labels_)), "pc3_vs_whitened": float(adjusted_rand_score(k6p.labels_, k6w.labels_))}
ref["real"] = real
ref["findings"] = json.load(open(os.path.join(DOCS, "findings.json")))

json.dump(ref, open(os.path.join(ROOT, "tests", "reference_cluster.json"), "w"), allow_nan=False)
print("ok", {k: (len(v) if isinstance(v, (list, dict)) else 1) for k, v in ref.items()}, "gmm5 bic", real["gmm5"]["bic"], "collapsed bic", real["gmm8_collapsed"]["bic"], "min eig", real["gmm8_collapsed"]["min_eig"])
