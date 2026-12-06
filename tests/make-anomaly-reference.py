"""Reference values from scikit-learn 1.9.1 for assets/ml-anomaly.js (Session 10: anomaly detection).
Run (needs numpy, pandas, scipy and scikit-learn; the folder holds listings.csv, findings10.json and s10_lib.py, and assets/data/pinned10.js must be built):
    python3 -I tests/make-anomaly-reference.py [~/Downloads/AML_Session10_doc_sources]
Writes tests/reference_anomaly.json. What it stores:
  lof_toy         the eight points 4, 5, 6, 7, 12, 20, 25, 30: scikit-learn's LOF for k = 2 and 3 (negative_outlier_factor_ negated)
  lof_sample      300 listings (285 genuine and 15 planted, RandomState(10)), their context features, scikit-learn's LOF for k = 5, 20, 35, 75, and the novelty-mode scores of 25 new points (k = 20)
  lof_lattice     a 6 x 6 integer lattice with many exact distance ties: scikit-learn's LOF (k = 3 and 5), to report how the tie conventions differ (informational)
  cn              scikit-learn's _average_path_length for n = 1..300 and a few larger n
  iforest_sample  600 listings (context features): the MEAN over 20 seeds of scikit-learn's Isolation Forest score (200 trees, max_samples 256) and the spread over seeds; the JS forest cannot
                  reproduce scikit-learn's random numbers, so the test compares a fresh JS forest with this expectation (rank correlation, mean difference)
  ocsvm_toy       a fixed 2-D toy (60 points + 80 query points): OneClassSVM decision values, support-vector count for nu 0.05 and 0.2, gamma 'scale' and 0.5, at tol = 1e-8 (the exact optimum)
                  and at scikit-learn's default tol = 1e-3 (the default run is itself only accurate to about 1e-3)
  ocsvm_sample    400 listings (context features), nu 0.02 and 0.1, gamma 'scale': decision values at the rows and support-vector counts (tol 1e-8)
  metrics         random scores with many ties: average_precision_score, roc_auc_score, precision and recall at k, stable top-k rows
  listings        the table of listings.csv in a few checksums (column sums, counts, first and last rows), the context and raw-log feature means and sds, the first rows of both matrices
  pinned          scikit-learn's average precision and ROC AUC of every pinned score array of assets/data/pinned10.js (decoded here by an independent Python decoder), and its precision, recall
                  and kinds found at k = 100 (k = 50 for the this-month arrays); the script ASSERTS that they equal findings10.json (the numbers the class quotes)
  (findings10.json itself is embedded in assets/data/pinned10.js; the script asserts that the embedded copy equals the file)"""
import base64, json, os, re, sys, warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.ensemble._iforest import _average_path_length
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/Downloads/AML_Session10_doc_sources")
sys.dont_write_bytecode = True; sys.path.insert(0, DOCS)
import s10_lib  # noqa: E402  (load_listings, X_std, sha)
import sklearn  # noqa: E402
assert sklearn.__version__ == "1.9.1", sklearn.__version__

KINDS = ["bait_price", "odometer_rollback", "price_typo", "km_typo", "normal"]
df = s10_lib.load_listings(os.path.join(DOCS, "listings.csv")); y = df.is_suspicious.to_numpy(); kind = df.kind.to_numpy(); n = len(df)
findings = json.load(open(os.path.join(DOCS, "findings10.json")))
ctx = pd.DataFrame({"age": df.age.astype(float), "log_kmpy": np.log(df.km / df.age), "log_ratio": np.log(df.price / df.new_price)})
Xc = ((ctx - ctx.mean()) / ctx.std(ddof=0)).to_numpy()
Xr = s10_lib.X_std(df)
R = {"sklearn": sklearn.__version__, "numpy": np.__version__}
rs = np.random.RandomState(10)
gen_idx = np.flatnonzero(y == 0); pl_idx = np.flatnonzero(y == 1)


def sample_rows(m_gen, m_pl, seed):
    r = np.random.RandomState(seed)
    return np.sort(np.concatenate([r.choice(gen_idx, m_gen, replace=False), r.choice(pl_idx, m_pl, replace=False)]))


# ------------------------------------------------------------------ LOF
x8 = np.array([4, 5, 6, 7, 12, 20, 25, 30], float)[:, None]
R["lof_toy"] = {"x": x8[:, 0].tolist(), **{"k%d" % k: (-LocalOutlierFactor(n_neighbors=k).fit(x8).negative_outlier_factor_).tolist() for k in (2, 3)}}
rows = sample_rows(285, 15, 10); X3 = Xc[rows]
q = np.random.RandomState(11); Q = np.vstack([X3[q.choice(len(X3), 20, replace=False)] + q.normal(0, 0.4, (20, 3)), q.uniform(-3, 5, (5, 3))])
nov = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X3)
R["lof_sample"] = {"rows": rows.tolist(), "X": X3.tolist(), "k": {str(k): (-LocalOutlierFactor(n_neighbors=k).fit(X3).negative_outlier_factor_).tolist() for k in (5, 20, 35, 75)},
                   "query": Q.tolist(), "novelty_k20": (-nov.score_samples(Q)).tolist()}
g6 = np.array([[a, b] for a in range(6) for b in range(6)], float)
R["lof_lattice"] = {"X": g6.tolist(), **{"k%d" % k: (-LocalOutlierFactor(n_neighbors=k).fit(g6).negative_outlier_factor_).tolist() for k in (3, 5)}}

# ------------------------------------------------------------------ c(n)
ns = list(range(1, 301)) + [500, 1000, 10000]
R["cn"] = {"n": ns, "c": [float(_average_path_length(np.array([m]))[0]) for m in ns]}

# ------------------------------------------------------------------ Isolation Forest
rows6 = sample_rows(570, 30, 12); X6 = Xc[rows6]
sc = np.array([-IsolationForest(n_estimators=200, max_samples=256, random_state=s).fit(X6).score_samples(X6) for s in range(20)])
R["iforest_sample"] = {"rows": rows6.tolist(), "X": X6.tolist(), "mean_score": sc.mean(axis=0).tolist(), "sd_over_seeds": sc.std(axis=0).tolist(), "planted": y[rows6].tolist()}

# ------------------------------------------------------------------ one-class SVM
t = np.random.RandomState(3); Xt = np.vstack([t.normal(0, 1, (50, 2)), t.uniform(-5, 5, (10, 2))]); Tq = t.uniform(-5, 5, (80, 2))
oc = {"X": Xt.tolist(), "T": Tq.tolist(), "fits": []}
for nu in (0.05, 0.2):
    for gamma in ("scale", 0.5):
        e = {"nu": nu, "gamma": gamma}
        for tag, tol in (("exact", 1e-8), ("default", 1e-3)):
            m = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma, tol=tol).fit(Xt)
            e[tag] = {"gamma_used": float(m._gamma), "dec_train": m.decision_function(Xt).tolist(), "dec_query": m.decision_function(Tq).tolist(), "nsv": int(len(m.support_)), "n_out": int((m.decision_function(Xt) < 0).sum())}
        oc["fits"].append(e)
R["ocsvm_toy"] = oc
rows4 = sample_rows(392, 8, 13); X4 = Xc[rows4]
R["ocsvm_sample"] = {"rows": rows4.tolist(), "X": X4.tolist(), "fits": []}
for nu in (0.02, 0.1):
    m = OneClassSVM(kernel="rbf", nu=nu, gamma="scale", tol=1e-8).fit(X4)
    R["ocsvm_sample"]["fits"].append({"nu": nu, "gamma_used": float(m._gamma), "dec_train": m.decision_function(X4).tolist(), "nsv": int(len(m.support_)), "n_out": int((m.decision_function(X4) < 0).sum())})

# ------------------------------------------------------------------ metrics with ties
mr = np.random.RandomState(5); ym = (mr.uniform(size=500) < 0.12).astype(int); sm = np.round(mr.normal(size=500) + 1.5 * ym, 1)
topk = lambda s, k: np.argsort(-s, kind="stable")[:k]
R["metrics"] = {"y": ym.tolist(), "score": sm.tolist(), "ap": float(average_precision_score(ym, sm)), "auc": float(roc_auc_score(ym, sm)),
                "at_k": {str(k): {"precision": float(ym[topk(sm, k)].mean()), "recall": float(ym[topk(sm, k)].sum() / ym.sum())} for k in (1, 10, 50, 100, 400)}, "top20": topk(sm, 20).tolist(),
                "distinct_scores": int(len(np.unique(sm)))}

# ------------------------------------------------------------------ the listings table and the feature matrices
Lsum = {"n": n, "sum_age": int(df.age.sum()), "sum_km": int(df.km.sum()), "sum_price_h": int(np.round(df.price * 100).sum()), "sum_new_price": float(df.new_price.sum()), "segment_counts": df.segment.value_counts().to_dict(),
        "kind_counts": {k: int((kind == k).sum()) for k in KINDS}, "suspicious": int(y.sum()), "sha256_prefix": s10_lib.sha(df)[:16],
        "first": df.head(5)[["segment", "new_price", "age", "km", "price", "kind"]].values.tolist(), "last": df.tail(3)[["segment", "new_price", "age", "km", "price", "kind"]].values.tolist(),
        "ctx_mean": ctx.mean().tolist(), "ctx_sd": ctx.std(ddof=0).tolist(), "ctx_first": Xc[:5].tolist(), "ctx_rows_9999": Xc[9999].tolist(), "raw_first": Xr[:5].tolist(), "raw_last": Xr[9999].tolist(),
        "raw_mean_log": [float(np.log(df.km_k).mean()), float(np.log(df.price).mean()), float(np.log(df.new_price).mean())]}
R["listings"] = Lsum

# ------------------------------------------------------------------ pinned scores, decoded independently from assets/data/pinned10.js
body = re.search(r"var B = (\{.*\});\n", open(os.path.join(ROOT, "assets", "data", "pinned10.js")).read()).group(1); B = json.loads(body)


def decode(b64, n, d):
    u = base64.b64decode(b64); p = 0; out = []
    for _ in range(n):
        v, sh = 0, 0
        while True:
            b = u[p]; p += 1; v += (b & 127) << sh; sh += 7
            if not b & 128: break
        out.append((-(v + 1) // 2 if v % 2 else v // 2) / 10 ** d)
    assert p == len(u)
    return np.array(out)


A = {k: decode(e["b64"], e["n"], e["d"]) for k, e in B["arrays"].items()}
assert B["findings"] == findings
kcount = lambda idx, kd: [int((kd[idx] == k).sum()) for k in KINDS]
pin = {}
for k, a in A.items():
    if k.endswith("now_half"):
        yy, kd, kk = y[5000:], kind[5000:], 50
    else:
        yy, kd, kk = y, kind, 100
    t = topk(a, kk); pin[k] = {"n": len(a), "k": kk, "ap": float(average_precision_score(yy, a)), "auc": float(roc_auc_score(yy, a)), "precision": float(yy[t].mean()), "recall": float(yy[t].sum() / yy.sum()), "kinds": kcount(t, kd)}
R["pinned"] = pin
# the arrays must reproduce what the class quotes (precision, recall, AP, ROC AUC to 3 decimals; kinds found exactly)
U, M = findings["univariate"], findings["model_based"]
claims = {"z_max": U["scorecard"][0], "robust_z_max": U["scorecard"][1], "iqr": U["scorecard"][2], "z_max_log": U["scorecard_on_logs"][0], "robust_z_max_log": U["scorecard_on_logs"][1], "lof20": M["scorecard"][0], "lof75": M["scorecard"][1],
          "iforest_seed0": M["scorecard"][2], "ocsvm_nu0.02": M["scorecard"][3], "lof75_raw": M["on_raw_columns"][0], "iforest_raw_seed0": M["on_raw_columns"][1], "ocsvm_raw": M["on_raw_columns"][2], "residual_robust_z": M["price_residual_robust_z"]}
for k, c in claims.items():
    p = pin[k]; assert [round(p["precision"], 3), round(p["recall"], 3), round(p["ap"], 3), round(p["auc"], 3)] == [c["precision_at_k"], c["recall_at_k"], c["average_precision"], c["roc_auc"]], (k, p, c)
    assert p["kinds"] == [c["kinds_in_top_k"][q] for q in KINDS], (k, p["kinds"], c["kinds_in_top_k"])
json.dump(R, open(os.path.join(ROOT, "tests", "reference_anomaly.json"), "w"), separators=(",", ":"))
print("tests/reference_anomaly.json:", os.path.getsize(os.path.join(ROOT, "tests", "reference_anomaly.json")), "bytes")
