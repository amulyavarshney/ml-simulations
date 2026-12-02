"""Writes assets/data/retail.js: the 5,852 customers of the Session 8 case (from retail_customers.csv, which s8_lib.py builds from UCI Online Retail II)
plus the "pinned" scikit-learn solutions that the slides and the notebook quote (K-means and the 5-component Gaussian mixture on the log-standardised
features), so that a simulation can reproduce the class numbers exactly instead of a nearby local optimum.
Run:  python3 tests/make_retail_data.py <path to retail_customers.csv>      (needs numpy, scikit-learn, pandas)
The fits are exactly those of findings.py (KMeans n_init=10 random_state=0; GaussianMixture K=5 full, n_init=10, reg_covar=1e-2, random_state=1)."""
import csv, json, os, sys, warnings
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(sys.argv[1])))
COLS = ["recency", "frequency", "monetary", "items", "aov", "tenure"]
INT = {"recency", "frequency", "items", "tenure"}

def fmt(name, s):
    x = float(s)
    if name in INT:
        assert x == int(x), (name, s)
        return str(int(x))
    x = round(x, 2)
    return str(int(x)) if x == int(x) else repr(x)

ids = [int(r["customer_id"]) for r in rows]
assert ids == sorted(ids) and len(set(ids)) == len(ids) == 5852
cols = {c: [fmt(c, r[c]) for r in rows] for c in COLS}

# the pinned fits are computed from the numbers exactly as stored in the file (so the file is self-consistent)
A = {c: np.array([float(v) for v in cols[c]]) for c in COLS}
rfm = np.column_stack([A[c] for c in COLS[:3]]); all6 = np.column_stack([A[c] for c in COLS])
def log_std(a):
    L = np.log1p(a); return (L - L.mean(0)) / L.std(0)
Z, X6, Zstd = log_std(rfm), log_std(all6), (rfm - rfm.mean(0)) / rfm.std(0)
km = lambda X, k: KMeans(k, n_init=10, random_state=0).fit(X).cluster_centers_.tolist()
g = GaussianMixture(5, covariance_type="full", n_init=10, reg_covar=1e-2, random_state=1).fit(Z)
pinned = {"note": "scikit-learn fits quoted in the Session 8 slides; see tests/make_retail_data.py", "kmeans4_raw": km(rfm, 4), "kmeans4_std": km(Zstd, 4), "kmeans4_log": km(Z, 4), "kmeans5_log": km(Z, 5),
          "kmeans5_six": km(X6, 5), "kmeans5_pc3": km(PCA(3).fit_transform(X6), 5), "kmeans5_pc3_whitened": km(PCA(3, whiten=True).fit_transform(X6), 5),
          "gmm5": {"cov": "full", "regCovar": 0.01, "weights": g.weights_.tolist(), "means": g.means_.tolist(), "covs": g.covariances_.tolist()}}
body = ",".join(['"n":%d' % len(rows), '"snapshot":"2011-12-10"', '"columns":%s' % json.dumps(COLS), '"ids":[%s]' % ",".join(str(i) for i in ids)]
                + ['"%s":[%s]' % (c, ",".join(cols[c])) for c in COLS] + ['"pinned":%s' % json.dumps(pinned, separators=(",", ":"))])
js = """/* Customer table built from UCI Online Retail II: Chen, D. (2019). Online Retail II [Dataset]. UCI Machine Learning Repository,
 * https://doi.org/10.24432/C5CG6D, CC BY 4.0. Invoices of a UK online gift retailer, 1 Dec 2009 to 9 Dec 2011.
 * Cleaning: rows without a Customer ID, cancellation invoices (start with "C"), non-positive quantity or price and non-product codes dropped.
 * 5,852 customers; columns are parallel arrays in customer-id order. Snapshot date 10 Dec 2011 (the day after the last invoice).
 *   recency   days since the last order        frequency  distinct invoices          monetary  total spend in pounds (2 decimals)
 *   items     distinct products bought         aov        monetary / frequency       tenure    days since the first order
 * `pinned` holds the scikit-learn solutions quoted in class (K-means centres, the 5-component GMM): read them with ML.retailPinned(name).
 * Use ML.retail() from ml-cluster.js to get rows. Browser: window.RETAIL. Node: module.exports (also sets globalThis.RETAIL). */
(function (g) {
  var R = {%s};
  g.RETAIL = R;
  if (typeof module === 'object' && module.exports) module.exports = R;
})(typeof self !== 'undefined' ? self : globalThis);
""" % body
open(os.path.join(ROOT, "assets", "data", "retail.js"), "w").write(js)
print("assets/data/retail.js:", len(js.encode()), "bytes; gmm5 BIC", g.bic(Z))
