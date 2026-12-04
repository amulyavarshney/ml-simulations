"""Reference values from scikit-learn 1.9 and SciPy for assets/ml-density.js (Session 9: DBSCAN, k-distance, HDBSCAN, scores, stability, geography).
Run (needs numpy, scipy, scikit-learn and pandas; the folder holds california_locations.csv, pinned9.json, findings9.json and s9_lib.py):
    python3 tests/make_reference_density.py [~/Downloads/AML_Session9_doc_sources]
Writes tests/reference_density.json. What it stores:
  DBSCAN        labels, core flags and neighbour counts of DBSCAN (euclidean toys, the 12 by-hand points, a lattice with exact ties at eps, a weighted fit, and
                haversine on a 3,000-point California sample); for ALL 20,640 California points only SHA-256 digests of the arrays (the labels are also checked against pinned9.js)
  k-distance    sorted k-th neighbour distances (NearestNeighbors), the Kneedle index of s9_lib.knee on them
  HDBSCAN       scikit-learn's algorithm with ONE change: equal edge weights keep the order in which Prim's algorithm found them. scikit-learn sorts the minimum spanning
                tree with np.argsort(kind="quicksort"), which is not stable, so with tied weights (common: a point whose core distance is larger than its distance to two
                clusters joins both at the same weight) the tree, and sometimes one border point, depends on the numpy version and the CPU. The JavaScript is stable and
                is compared with this patched run (identical in every digit of the tree). The un-patched scikit-learn labels are stored too, to count how often the plain
                estimator differs (it is a handful of points at most).
  scores        Davies-Bouldin, Calinski-Harabasz and silhouette, with and without the noise points; the Session 9 customer scorecard from the pinned labels
  stability     s9_lib.subsample_stability on the customers (K-means K = 5, six seeds) and seed-to-seed ARI of single-start K-means
  geography     s9_lib.to_km, the column sums of the 20,640 block groups, the numbers of findings9.json that the pinned labels must reproduce"""
import hashlib, itertools, json, os, re, sys, warnings
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.cluster._hdbscan import hdbscan as _hdb
from sklearn.cluster._hdbscan._linkage import make_single_linkage
from sklearn.cluster._hdbscan._tree import _condense_tree
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/Downloads/AML_Session9_doc_sources")
sys.path.insert(0, DOCS)
import s9_lib  # noqa: E402  (to_km, knee, subsample_stability, R_EARTH_KM)

R = s9_lib.R_EARTH_KM
rs = np.random.RandomState(20269)
L = lambda a: np.asarray(a).tolist()
sha = lambda a, dt: hashlib.sha256(np.ascontiguousarray(a, dtype=dt).tobytes()).hexdigest()
rnd = lambda a, d=12: np.round(np.asarray(a, dtype=float), d).tolist()
ref = {}
geo = s9_lib.load_geo(os.path.join(DOCS, "california_locations.csv"))
PIN = json.load(open(os.path.join(DOCS, "pinned9.json")))
FIND = json.load(open(os.path.join(DOCS, "findings9.json")))
rad_all = s9_lib.to_rad(geo)
sample = np.array(PIN["geo_sample3000_indices"])
latlon_all = np.c_[geo.latitude.to_numpy(), geo.longitude.to_numpy()]            # degrees, the rows ML.californiaLatLon() returns
rad_s = rad_all[sample]


# ------------------------------------------------------------------ DBSCAN
def db_case(name, X, eps, ms, metric="euclidean", weights=None, keep_X=True):
    """eps in the units of X (km for haversine, X given in radians then)"""
    if metric == "haversine":
        m = DBSCAN(eps=eps / R, min_samples=ms, metric="haversine", algorithm="ball_tree").fit(X, sample_weight=weights)
    else:
        m = DBSCAN(eps=eps, min_samples=ms).fit(X, sample_weight=weights)
    core = np.zeros(len(X), int); core[m.core_sample_indices_] = 1
    nb = NearestNeighbors(radius=eps / R if metric == "haversine" else eps, metric=metric, algorithm="ball_tree" if metric == "haversine" else "auto").fit(X).radius_neighbors(X, return_distance=False)
    counts = np.array([len(a) for a in nb]) if weights is None else np.array([weights[a].sum() for a in nb])
    return {"name": name, "metric": metric, "eps": eps, "min_samples": ms, "X": L(X) if keep_X else None, "labels": L(m.labels_), "core": "".join(map(str, core)), "counts": L(counts), "weights": None if weights is None else L(weights)}


def blobs(sizes, centres, sds, d=2):
    return np.vstack([rs.normal(c, s, size=(n, d)) for n, c, s in zip(sizes, centres, sds)])


Xb = blobs([70, 70, 70], [[-2, -1], [2, -1.5], [0, 2.5]], [0.55, 0.6, 0.45]); Xb = np.vstack([Xb, rs.uniform(-4, 4, size=(25, 2))])
t = np.linspace(0, np.pi, 110); Xm = np.vstack([np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)]]) + rs.normal(0, 0.07, (220, 2)); Xm = np.vstack([Xm, rs.uniform(-1.5, 2.5, size=(20, 2))])
X3 = blobs([60, 60], [[0, 0, 0], [2.5, 1, -1]], [0.5, 0.6], d=3)
X1 = np.concatenate([rs.normal(0, 0.4, 60), rs.normal(4, 0.5, 60)])[:, None]
lat = np.array([[x, y] for x in range(10) for y in range(10)], float)               # integer lattice: many pairs at exactly eps
demo = np.array([[1, 1], [2, 1], [1, 2], [2, 2], [3, 2], [6, 1], [7, 1], [8, 1], [4, 5], [9, 5], [5, 3], [1, 6]], float)
dbc = []
for name, X in [("blobs_noise", Xb), ("moons_noise", Xm)]:
    for eps, ms in [(0.25, 4), (0.4, 6), (0.6, 10), (0.15, 3)]:
        dbc.append(db_case(name, X, eps, ms))
for eps, ms in [(0.8, 4), (1.2, 6)]: dbc.append(db_case("three_d", X3, eps, ms))
for eps, ms in [(0.3, 4), (0.6, 8)]: dbc.append(db_case("one_d", X1, eps, ms))
for eps, ms in [(1.0, 3), (1.0, 5), (np.sqrt(2), 5), (np.sqrt(2), 9), (2.0, 13), (2.0, 5)]: dbc.append(db_case("lattice", lat, float(eps), ms))
for eps, ms in [(1.1, 3), (1.5, 3), (2.0, 3), (2.3, 3), (1.1, 4), (1.1, 2)]: dbc.append(db_case("demo12", demo, eps, ms))
w = rs.choice([0.5, 1.0, 2.0, 3.0], size=len(Xb)); dbc.append(db_case("blobs_noise_weighted", Xb, 0.4, 8, weights=w))
ref["dbscan"] = dbc
# haversine on the 3,000-point sample (rows are [lat, lon] in degrees for the JavaScript; scikit-learn gets radians)
dbg = []
for eps, ms in [(2, 10), (3, 10), (5, 10), (10, 10), (5, 3), (2, 30)]:
    c = db_case("geo_sample3000", rad_s, float(eps), ms, metric="haversine", keep_X=False); dbg.append(c)
ref["dbscan_geo_sample"] = {"sample": L(sample), "cases": dbg}
# all 20,640 block groups: digests only (the labels must also equal the class labels in pinned9.js)
full = []
for eps in (2, 3, 5, 10):
    c = db_case("geo_full", rad_all, float(eps), 10, metric="haversine", keep_X=False)
    lab = np.array(c["labels"]); assert lab.tolist() == PIN["geo_dbscan_eps%d_ms10" % eps], "the fresh DBSCAN run differs from pinned9.json"
    full.append({"eps": eps, "min_samples": 10, "labels_sha": sha(lab, "<i4"), "counts_sha": sha(c["counts"], "<i4"), "core_sha": sha(np.array(list(c["core"]), dtype=int), "<i4"), "n_core": c["core"].count("1"),
                 "counts_sum": int(np.sum(c["counts"])), "counts_max": int(np.max(c["counts"])), "n_clusters": int(lab.max() + 1), "noise": int((lab < 0).sum())})
ref["dbscan_geo_full"] = full

# ------------------------------------------------------------------ k-distance and Kneedle
def kd(X, k, metric="euclidean"):
    return np.sort(NearestNeighbors(n_neighbors=k, metric=metric).fit(X).kneighbors(X)[0][:, -1] * (R if metric == "haversine" else 1.0))
kdc = []
for name, X in [("blobs_noise", Xb), ("three_d", X3), ("lattice", lat), ("demo12", demo), ("one_d", X1)]:
    for k in (1, 3, 6):
        if k <= len(X): kdc.append({"name": name, "k": k, "X": L(X), "sorted": L(kd(X, k))})
ref["kdist"] = kdc
ks = []
for k in (3, 10): ks.append({"k": k, "sorted": rnd(kd(rad_s, k, "haversine"), 11)})
ref["kdist_geo_sample"] = ks
full_kd = kd(rad_all, 10, "haversine"); kn = s9_lib.knee(full_kd); qi = np.linspace(0, len(full_kd) - 1, 201).round().astype(int)
ref["kdist_geo_full"] = {"k": 10, "n": len(full_kd), "knee_index": int(kn), "knee_value": float(full_kd[kn]), "rank_quantile": float(kn / len(full_kd)), "indices": L(qi), "values": rnd(full_kd[qi], 12), "sum": float(full_kd.sum())}
curves = {"convex": np.sort(rs.exponential(1.0, 500) ** 2), "plateau_then_jump": np.r_[np.linspace(0, 1, 300), np.linspace(1.2, 9, 60)], "noisy": np.sort(np.abs(rs.normal(0, 1, 400)) + rs.rand(400) * 0.2), "steps": np.repeat(np.arange(20.0), 5)}
ref["kneedle"] = [{"name": k, "values": L(v), "index": int(s9_lib.knee(v))} for k, v in curves.items()]

# ------------------------------------------------------------------ HDBSCAN (stable tie order) and the plain estimator
def process_mst_stable(mst):
    return make_single_linkage(mst[np.argsort(mst["distance"], kind="stable")])
PLAIN = _hdb._process_mst


def hd_run(X, mcs, ms, sel, metric, single=False, patched=True):
    _hdb._process_mst = process_mst_stable if patched else PLAIN
    try:
        m = HDBSCAN(min_cluster_size=mcs, min_samples=ms, cluster_selection_method=sel, metric=metric, allow_single_cluster=single, copy=True).fit(X)
    finally:
        _hdb._process_mst = PLAIN
    return m


def stability_of(cond, n):
    """_compute_stability (a cdef function, not importable) written out: sum over rows of (lambda - birth of the parent) * child size"""
    root = cond["parent"].min(); births = {int(root): 0.0}
    for r in cond:
        births[int(r["child"])] = float(r["value"])
    st = {}
    for r in cond:
        p = int(r["parent"]); st[p] = st.get(p, 0.0) + (float(r["value"]) - births[p]) * int(r["cluster_size"])
    return [st[k] for k in sorted(st)]


DATASETS = {}   # name -> rows exactly as the JavaScript gets them (degrees [lat, lon] for the haversine sets)


def hd_case(name, X, mcs, ms, sel, metric="euclidean", single=False, tree=False, cuts=False, store=True, core=False):
    """X: the rows the JavaScript gets (degrees for haversine; scikit-learn gets the radians). tree: also store the single-linkage and condensed trees and the stabilities."""
    if store: DATASETS.setdefault(name, L(X))
    Xs = np.radians(X) if metric == "haversine" else X
    m = hd_run(Xs, mcs, ms, sel, metric, single); mp = hd_run(Xs, mcs, ms, sel, metric, single, patched=False)
    slt = m._single_linkage_tree_; cond = _condense_tree(slt, mcs)
    n = len(X); k = mcs if ms is None else ms
    c = {"name": name, "metric": metric, "min_cluster_size": mcs, "min_samples": ms, "selection": sel, "allow_single_cluster": single, "n": n,
         "labels": L(m.labels_), "probabilities": rnd(m.probabilities_, 11), "n_clusters": int(m.labels_.max() + 1),
         "plain_diff": int((m.labels_ != mp.labels_).sum()), "plain_ari": float(adjusted_rand_score(m.labels_, mp.labels_))}
    if core or tree:
        c["core"] = rnd(NearestNeighbors(n_neighbors=k, metric=metric).fit(Xs).kneighbors(Xs)[0][:, -1], 14)
    if tree:
        c["slt"] = [[int(a["left_node"]), int(a["right_node"]), float(a["value"]), int(a["cluster_size"])] for a in slt]
        c["condensed"] = [[int(a["parent"]), int(a["child"]), float(a["value"]), int(a["cluster_size"])] for a in cond]
        c["stability"] = stability_of(cond, n)
    if cuts:
        h = np.sort(slt["value"]); c["cuts"] = []
        for q in (0.3, 0.6, 0.9):
            cut = float(h[int(q * (len(h) - 1))]) * 1.0000001; c["cuts"].append({"cut": cut, "min_cluster_size": mcs, "labels": L(m.dbscan_clustering(cut, min_cluster_size=mcs))})
    return c


vary = np.vstack([blobs([80, 80, 80], [[-2.6, 1.9], [2.2, 2.0], [-0.2, -1.9]], [0.12, 0.42, 1.05]), rs.uniform(-4.5, 4.5, size=(30, 2))])
Xd = np.vstack([Xb[:120], Xb[:120]])                                                  # every point twice: zero distances, lambda = infinity
one_blob = rs.normal(0, 0.5, size=(90, 2))
from_retail = None
txt = open(os.path.join(ROOT, "assets", "data", "retail.js")).read(); RJ = json.loads(re.search(r"var R = (\{.*\});", txt).group(1))
rfm = np.c_[RJ["recency"], RJ["frequency"], RJ["monetary"]].astype(float); Zr = np.log1p(rfm); Zr = (Zr - Zr.mean(0)) / Zr.std(0)
cases = []
TREES = {("blobs_noise", 5, None), ("blobs_noise", 15, 5), ("moons_noise", 10, None), ("varying", 10, None), ("duplicates", 4, 2), ("lattice", 4, None), ("one_dimension", 10, None), ("three_d", 20, 5), ("customers", 20, None), ("geo_small", 8, None), ("blobs_noise", 3, 1)}
CUTS = {("blobs_noise", 10, None), ("moons_noise", 10, None), ("varying", 10, None)}
def add(name, X, mcs, ms, sel, **kw):
    cases.append(hd_case(name, X, mcs, ms, sel, tree=(name, mcs, ms) in TREES and sel == "eom", cuts=(name, mcs, ms) in CUTS and sel == "eom", **kw))
cust = Zr[np.arange(0, 5852, 14)[:420]]; geo_small = latlon_all[sample[np.arange(0, 3000, 12)[:240]]]
for sel in ("eom", "leaf"):
    for mcs, ms in [(5, None), (10, None), (15, 5), (8, 12), (3, 1)]:
        add("blobs_noise", Xb, mcs, ms, sel); add("moons_noise", Xm, mcs, ms, sel); add("varying", vary, mcs, ms, sel)
    for mcs, ms in [(5, None), (4, 2), (10, 3)]: add("duplicates", Xd, mcs, ms, sel)
    for mcs, ms in [(4, None), (6, 3)]: add("lattice", lat, mcs, ms, sel)
    for mcs, ms in [(10, None), (25, 8)]: add("one_dimension", X1, mcs, ms, sel)
    for mcs, ms in [(10, None), (20, 5)]: add("three_d", X3, mcs, ms, sel)
    for mcs, ms in [(20, None), (40, 10)]: add("customers", cust, mcs, ms, sel)
    for mcs, ms in [(8, None), (20, 6)]: add("geo_small", geo_small, mcs, ms, sel, metric="haversine")
for single in (False, True):
    for sel in ("eom", "leaf"):
        cases.append(hd_case("one_blob", one_blob, 8, None, sel, single=single)); cases.append(hd_case("blobs_noise", Xb, 25, None, sel, single=single))
ref["hdbscan"] = cases; ref["datasets"] = DATASETS
big = []
for mcs, ms, sel in [(30, None, "eom"), (100, None, "eom"), (100, None, "leaf"), (50, 10, "eom")]:
    c = hd_case("geo_sample3000", latlon_all[sample], mcs, ms, sel, metric="haversine", store=False, core=(mcs == 30)); big.append(c)
ref["hdbscan_geo_sample"] = big
# all 20,640 block groups (the JavaScript needs {maxN: 21000} and about 10 s per fit: only DENSITY_SLOW=1 node tests/test-density.js runs this): digests of the stable-tie run, and how far the class run (plain scikit-learn) is from it
full_hd = []
for mcs in (30, 100, 300):
    m = hd_run(rad_all, mcs, None, "eom", "haversine"); pin = np.array(PIN["geo_hdbscan_mcs%d_eom" % mcs])
    full_hd.append({"min_cluster_size": mcs, "labels_sha": sha(m.labels_, "<i4"), "n_clusters": int(m.labels_.max() + 1), "noise": int((m.labels_ < 0).sum()), "prob_sum": float(m.probabilities_.sum()),
                    "pinned_diff": int((m.labels_ != pin).sum()), "pinned_clusters": int(pin.max() + 1), "pinned_noise": int((pin < 0).sum()), "pinned_ari": float(adjusted_rand_score(m.labels_, pin))})
ref["hdbscan_geo_full"] = full_hd

# ------------------------------------------------------------------ scores
def score_case(name, X, lab):
    lab = np.asarray(lab); m = lab >= 0; out = {"name": name, "X": L(X), "labels": L(lab)}
    out["db_all"] = float(davies_bouldin_score(X, lab)); out["ch_all"] = float(calinski_harabasz_score(X, lab)); out["sil_all"] = float(silhouette_score(X, lab))
    if m.sum() < len(lab) and len(set(lab[m])) > 1:
        out["db_clean"] = float(davies_bouldin_score(X[m], lab[m])); out["ch_clean"] = float(calinski_harabasz_score(X[m], lab[m])); out["sil_clean"] = float(silhouette_score(X[m], lab[m]))
    return out
sc = []
sc.append(score_case("blobs_kmeans3", Xb[:210], KMeans(3, n_init=3, random_state=0).fit_predict(Xb[:210])))
sc.append(score_case("blobs_kmeans6", Xb[:210], KMeans(6, n_init=3, random_state=1).fit_predict(Xb[:210])))
sc.append(score_case("moons_dbscan_noise", Xm, DBSCAN(eps=0.25, min_samples=5).fit_predict(Xm)))
sc.append(score_case("moons_kmeans2", Xm, KMeans(2, n_init=3, random_state=0).fit_predict(Xm)))
sc.append(score_case("three_d_dbscan_noise", X3, DBSCAN(eps=0.5, min_samples=5).fit_predict(X3)))
sc.append(score_case("one_dimension_kmeans4", X1, KMeans(4, n_init=3, random_state=0).fit_predict(X1)))
sc.append(score_case("customers_hdbscan_every6th", Zr[::6], HDBSCAN(min_cluster_size=20).fit_predict(Zr[::6])))
sc.append({"name": "identical_points", "X": [[1.0, 1.0]] * 6, "labels": [0, 0, 0, 1, 1, 1], "db_all": float(davies_bouldin_score(np.ones((6, 2)), [0, 0, 0, 1, 1, 1])), "ch_all": float(calinski_harabasz_score(np.ones((6, 2)), [0, 0, 0, 1, 1, 1]))})
ref["scores"] = sc
card = []
for key, nm in [("retail_K-means_K5", "K-means K=5"), ("retail_GMM_K5", "GMM K=5 (full)"), ("retail_Ward_K5", "Ward K=5"), ("retail_HDBSCAN_min_cluster_size100", "HDBSCAN min_cluster_size=100"), ("retail_HDBSCAN_min_cluster_size300", "HDBSCAN min_cluster_size=300")]:
    lab = np.array(PIN[key]); m = lab >= 0
    card.append({"key": key, "method": nm, "noise_share": float((~m).mean()), "sil_all": float(silhouette_score(Zr, lab)), "sil_clean": float(silhouette_score(Zr[m], lab[m])), "db_clean": float(davies_bouldin_score(Zr[m], lab[m])),
                 "ch_clean": float(calinski_harabasz_score(Zr[m], lab[m])), "db_all": float(davies_bouldin_score(Zr, lab)), "ch_all": float(calinski_harabasz_score(Zr, lab))})
ref["scorecard"] = card
ref["scorecard_findings"] = FIND["retail_scorecard"]

# ------------------------------------------------------------------ stability (the protocol of s9_lib.subsample_stability, K-means with 3 starts as findings9.py)
km5 = lambda X, s: KMeans(5, n_init=3, random_state=s).fit_predict(X)
st = [s9_lib.subsample_stability(Zr, km5, B=20, frac=0.8, seed=sd) for sd in range(6)]
ref["stability"] = {"kmeans5_B20_seeds0to5": [list(map(float, s)) for s in st], "class_run": {"mean": FIND["retail_scorecard"][0]["stability_mean_ari_20_subsamples_80pct"], "min": FIND["retail_scorecard"][0]["stability_min"], "max": FIND["retail_scorecard"][0]["stability_max"]},
                    "by_K_class": FIND["kmeans_stability_by_K_10_subsamples"]}
labs = [KMeans(5, n_init=1, random_state=s).fit_predict(Zr) for s in range(10)]
pairs = [adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)]
ref["stability"]["kmeans5_single_start_seeds_0to9"] = {"mean": float(np.mean(pairs)), "min": float(np.min(pairs)), "max": float(np.max(pairs))}

# ------------------------------------------------------------------ geography
ref["geo"] = {"n": len(geo), "sum_lon_e2": int(np.round(geo.longitude * 100).sum()), "sum_lat_e2": int(np.round(geo.latitude * 100).sum()), "sum_households": int(geo.households.sum()), "sum_population": int(geo.population.sum()),
              "first_rows": geo.head(3).to_dict("list"), "last_row": geo.tail(1).to_dict("list"), "lonlat_sha": sha(np.c_[np.round(geo.longitude * 100), np.round(geo.latitude * 100)], "<i4"),
              "hh_sha": sha(geo.households, "<i4"), "pop_sha": sha(geo.population, "<i4"), "n_locations": int(len(set(zip(geo.longitude, geo.latitude))))}
xy = s9_lib.to_km(geo); ref["to_km"] = {"first": L(xy[:4]), "last": L(xy[-2:]), "ptp": L(np.ptp(xy, axis=0)), "sum": L(xy.sum(0)), "subset_idx": L(sample[:40]), "subset": L(s9_lib.to_km(geo.iloc[sample[:40]]))}
ref["haversine_km"] = [{"a": a, "b": b, "km": float(2 * R * np.arcsin(np.sqrt(np.sin(np.radians(a[0] - b[0]) / 2) ** 2 + np.cos(np.radians(a[0])) * np.cos(np.radians(b[0])) * np.sin(np.radians(a[1] - b[1]) / 2) ** 2)))}
                       for a, b in [([34.05, -118.24], [37.77, -122.42]), ([32.72, -117.16], [34.05, -118.24]), ([37.0, -120.0], [37.0, -120.0]), ([39.5, -121.0], [39.5, -120.9])]]
ref["pinned_digests"] = {k: sha(np.array(v), "<i4") for k, v in PIN.items()}
ref["findings"] = {k: FIND[k] for k in ("dbscan_geo_ms10", "hdbscan_geo", "kmeans_hubs_geo", "largest_cluster_extent_eps5", "largest_cluster_extent_eps10", "kdist10_quantiles_50_75_90_95_99", "kdist10_knee_km",
                                        "kdist10_knee_rank_quantile", "dbscan_by_hand", "hdbscan_retail_by_mcs", "kmeans_stability_by_K_10_subsamples", "ari_gmm_vs_kmeans_retail")}
# the K-means hubs of findings9.py: 10 starts, seed 0, on the projected plane (the JavaScript fits its own, on other random starts, and uses the class hubs of pinned9.js for the class numbers).
# Distances in that plane are a few per cent off (one reference latitude), so the numbers a page shows come from great-circle distances to the spherical centroid of each cluster (s9_compute.py)
hubs = {}; U = np.c_[np.cos(np.radians(geo.latitude)) * np.cos(np.radians(geo.longitude)), np.cos(np.radians(geo.latitude)) * np.sin(np.radians(geo.longitude)), np.sin(np.radians(geo.latitude))]
hh = geo.households.to_numpy()
for K in (5, 10, 20):
    m = KMeans(K, n_init=10, random_state=0).fit(xy); dgc = np.zeros(len(geo))
    for k in range(K):
        sel = m.labels_ == k; c = U[sel].mean(0); c /= np.linalg.norm(c); dgc[sel] = 2 * R * np.arcsin(np.sqrt(np.sin((np.radians(geo.latitude.to_numpy()[sel]) - np.arcsin(c[2])) / 2) ** 2 + np.cos(np.radians(geo.latitude.to_numpy()[sel])) * np.cos(np.arcsin(c[2])) * np.sin((np.radians(geo.longitude.to_numpy()[sel]) - np.arctan2(c[1], c[0])) / 2) ** 2))
    hubs[str(K)] = {"inertia": float(m.inertia_), "labels_sha": sha(m.labels_, "<i4"), "gc_share_25": float((dgc > 25).mean()), "gc_share_50": float((dgc > 50).mean()), "gc_weighted_25": float(hh[dgc > 25].sum() / hh.sum()), "gc_dist_sum": float(dgc.sum()),
                    "plane_share_25": float((np.linalg.norm(xy - m.cluster_centers_[m.labels_], axis=1) > 25).mean())}
ref["kmeans_hubs_inertia"] = hubs
# exact extents of the largest DBSCAN clusters (great-circle: latitude range x 111.195 km, longitude range along the mean latitude, the longest distance between two block groups by brute force in chunks)
from sklearn.metrics.pairwise import haversine_distances
ext = {}
for eps in (5, 10):
    lab = np.array(PIN["geo_dbscan_eps%d_ms10" % eps]); bigc = int(np.argmax(np.bincount(lab[lab >= 0]))); sel = lab == bigc; la, lo = geo.latitude.to_numpy()[sel], geo.longitude.to_numpy()[sel]; pts = np.radians(np.c_[la, lo]); best = 0.0
    for a in range(0, len(pts), 1000): best = max(best, float(haversine_distances(pts[a:a + 1000], pts).max()) * R)
    ext[str(eps)] = {"cluster": bigc, "n": int(sel.sum()), "north_south_km": float((la.max() - la.min()) * np.pi / 180 * R), "east_west_km": float((lo.max() - lo.min()) * np.pi / 180 * R * np.cos(np.radians(la.mean()))), "longest_km": best,
                     "lat_range": [float(la.min()), float(la.max())], "lon_range": [float(lo.min()), float(lo.max())]}
ref["cluster_extent_km"] = ext
def clean(o):
    """JSON cannot hold Infinity or NaN: write them as the strings "Infinity" and "NaN" (the test reads them back with Number())"""
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o): return "NaN" if np.isnan(o) else ("Infinity" if o > 0 else "-Infinity")
    return o
json.dump(clean(ref), open(os.path.join(ROOT, "tests", "reference_density.json"), "w"), allow_nan=False)
agree = sum(1 for c in cases if c["plain_diff"] == 0)
print("ok: dbscan cases", len(dbc), "hdbscan cases", len(cases), "(plain scikit-learn equals the stable-tie run in %d of them)" % agree, "geo sample hdbscan", len(big),
      "bytes", os.path.getsize(os.path.join(ROOT, "tests", "reference_density.json")))
