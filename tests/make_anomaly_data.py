"""Writes the two data files of the Session 10 anomaly pages:
  assets/data/listings10.js   the 10,000 SYNTHETIC used-car listings (segment, age, km, price, truth kind) of listings.csv
  assets/data/pinned10.js     the per-listing scores of the class detectors (scikit-learn 1.9.1) and the class numbers of findings10.json
Run:  python3 -I tests/make_anomaly_data.py <listings.csv> <pinned10.json> <findings10.json>
(the folder AML_Session10_doc_sources holds the three files and s10_lib.py; they are built there by s10_lib.py and findings10.py). Needs numpy, pandas and
scikit-learn (the Isolation Forest scores are recomputed, see below); everything else uses the standard library only.

Encoding (decoded again by the two files themselves; nothing else needs to know it):
  varint   unsigned LEB128: 7 bits per byte, low bits first, the high bit of a byte says "more bytes follow"
  zigzag   0, -1, 1, -2, ... -> 0, 1, 2, 3, ... (so that a signed integer is a small varint)
  scores   round(score * 10^decimals) as a zigzag varint; 4 decimals for every array except iforest_seed0 (5 decimals, see below)
Everything is base64 text, so the files are plain JavaScript.

WHY iforest_seed0 HAS 5 DECIMALS. pinned10.json rounds every score to 4 decimals. The Isolation Forest scores only run from 0.395 to 0.720, so 4 decimals leave
only 2,042 distinct values among 10,000 listings and the 100th and 101st listing tie: by index, numpy's stable argsort then gives precision@100 0.47 and 15 price typos,
while the class run (full precision) has 0.48 and 16. At 5 decimals (7,018 distinct values) the top-100 list equals the class run. This script therefore recomputes
IsolationForest(n_estimators=200, max_samples=256, random_state=0) on the context features exactly as s10_lib / findings10.py do, checks that it agrees with
pinned10.json to 4 decimals, and stores it at 5 decimals. With that, every row of findings10.json that the pages quote (precision, recall, AP, ROC AUC, kinds found of
13 scores, the rank average, precision and recall at k, the supervised experiment) is reproduced exactly from the stored arrays (tests/test-anomaly.js checks all of it)."""
import base64, json, os, sys, warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KINDS = ["bait_price", "odometer_rollback", "price_typo", "km_typo", "normal"]      # kind index 0..4 in the data file (4 = genuine)
SEGMENTS = ["Hatchback", "Sedan", "Compact SUV", "SUV", "Luxury"]
NEW_PRICE = [6.5, 10.5, 11.5, 19.0, 38.0]
SCORE_NAMES = ["z_max", "robust_z_max", "iqr", "z_max_log", "robust_z_max_log", "lof20", "lof75", "iforest_seed0", "ocsvm_nu0.02", "residual_robust_z",
               "lof75_raw", "iforest_raw_seed0", "ocsvm_raw", "rf_now_half", "rf_scores_as_features_now_half"]
DECIMALS = {k: 4 for k in SCORE_NAMES}; DECIMALS["iforest_seed0"] = 5


def varint(v):
    assert v >= 0
    out = bytearray()
    while v >= 128:
        out.append((v & 127) | 128); v >>= 7
    out.append(v); return bytes(out)


def zigzag(v):
    return (-2 * v - 1) if v < 0 else 2 * v


enc_plain = lambda a: b"".join(varint(int(v)) for v in a)
enc_zig = lambda a: b"".join(varint(zigzag(int(v))) for v in a)
b64 = lambda b: base64.b64encode(b).decode("ascii")


def listings(csv_path, root):
    df = pd.read_csv(csv_path); assert len(df) == 10000 and (df.listing_id.to_numpy() == np.arange(1, 10001)).all()
    seg = df.segment.map({s: i for i, s in enumerate(SEGMENTS)}).to_numpy(); assert not np.isnan(seg.astype(float)).any()
    assert (df.new_price.to_numpy() == np.array(NEW_PRICE)[seg]).all()                    # new_price is a function of the segment
    assert df.age.between(1, 12).all() and (df.km % 100 == 0).all() and (df.km_k.to_numpy() == df.km.to_numpy() / 1000.0).all()
    priceH = np.round(df.price.to_numpy() * 100).astype(int); assert (priceH / 100 == df.price.to_numpy()).all()
    kmH = (df.km // 100).to_numpy()
    kind = df.kind.map({k: i for i, k in enumerate(KINDS[:4] + ["normal"])}).to_numpy(); assert not np.isnan(kind.astype(float)).any()
    assert ((kind < 4).astype(int) == df.is_suspicious.to_numpy()).all()
    sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(csv_path)))
    import s10_lib
    sha = s10_lib.sha(df); assert sha.startswith("b9eec7304ec1483c"), sha
    body = json.dumps({"n": len(df), "segment": b64(enc_plain(seg)), "age": b64(enc_plain(df.age)), "kmH": b64(enc_plain(kmH)), "priceH": b64(enc_plain(priceH)), "kind": b64(enc_plain(kind))}, separators=(",", ":"))
    js = """/* The 10,000 SYNTHETIC used-car listings of Session 10 (anomaly detection). They are NOT real listings and NOT Cars24 data: s10_lib.py builds them from a documented recipe
 * (Indian market, prices in rupees lakh, seed 10) and then PLANTS 150 suspicious listings (1.5%%) of four kinds whose truth we know. Everything a page says about them must say so.
 * One value per listing, in the row order of listings.csv (listing 1 is row 0; listing_id = row + 1). Source table SHA-256 prefix b9eec7304ec1483c.
 *   segment  Uint8Array   0 Hatchback, 1 Sedan, 2 Compact SUV, 3 SUV, 4 Luxury   (3,768 / 2,245 / 1,973 / 1,218 / 796)
 *   age      Uint8Array   years, 1 to 12
 *   kmH      Uint16Array  odometer in HUNDREDS of km (km = kmH * 100; every odometer is a multiple of 100 km), so km_k = kmH / 10 thousand km exactly
 *   priceH   Uint16Array  asking price in HUNDREDTHS of a lakh (price = priceH / 100 lakh), so the price equals the 2-decimal number of the table exactly
 *   kind     Uint8Array   the TRUTH, never an input of a detector: 0 bait_price (45), 1 odometer_rollback (40), 2 price_typo (35), 3 km_typo (30), 4 genuine (9,850)
 *   newPrice [6.5, 10.5, 11.5, 19, 38]  list price when new, in lakh, by segment index (new_price of a listing = newPrice[segment])
 * fuel and owners of the table are left out (no detector sees them). The columns are stored as base64 varints and decoded when the file loads.
 * Read it with ML.listings() from ml-anomaly.js (plain numbers and the derived columns). Browser: window.LISTINGS10. Node: module.exports (also sets globalThis.LISTINGS10).
 * Built by tests/make_anomaly_data.py from listings.csv. */
(function (g) {
  var B = %s;
  function bytes(s) { var bin = atob(s), u = new Uint8Array(bin.length); for (var i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; }
  function varints(u, n, Out) { var out = new Out(n), p = 0; for (var i = 0; i < n; i++) { var v = 0, sh = 0, b; do { b = u[p++]; v += (b & 127) * Math.pow(2, sh); sh += 7; } while (b & 128); out[i] = v; } return out; }
  var L = { n: B.n, segment: varints(bytes(B.segment), B.n, Uint8Array), age: varints(bytes(B.age), B.n, Uint8Array), kmH: varints(bytes(B.kmH), B.n, Uint16Array),
            priceH: varints(bytes(B.priceH), B.n, Uint16Array), kind: varints(bytes(B.kind), B.n, Uint8Array),
            segmentNames: %s, newPrice: %s, kindNames: %s,
            source: 'synthetic used-car listings (s10_lib.make_listings, seed 10), planted suspicious listings; sha256 prefix b9eec7304ec1483c' };
  g.LISTINGS10 = L;
  if (typeof module === 'object' && module.exports) module.exports = L;
})(typeof self !== 'undefined' ? self : globalThis);
""" % (body, json.dumps(SEGMENTS), json.dumps(NEW_PRICE), json.dumps(KINDS))
    open(os.path.join(root, "assets", "data", "listings10.js"), "w").write(js)
    print("assets/data/listings10.js:", len(js.encode()), "bytes"); return df


def context_X(df):
    ctx = pd.DataFrame({"age": df.age.astype(float), "log_kmpy": np.log(df.km / df.age), "log_ratio": np.log(df.price / df.new_price)})
    return ((ctx - ctx.mean()) / ctx.std(ddof=0)).to_numpy()


def pinned(json_path, findings_path, df, root):
    from s10_lib import score_iforest
    P = json.load(open(json_path)); F = json.load(open(findings_path))
    assert F["data"]["sha256_prefix"] == "b9eec7304ec1483c" and F["sklearn"] == "1.9.1"
    full = score_iforest(context_X(df), 0)                                          # IsolationForest(200 trees, max_samples 256, random_state 0), -score_samples
    assert np.abs(np.round(full, 4) - np.array(P["iforest_seed0"])).max() == 0, "the recomputed Isolation Forest differs from pinned10.json"
    P["iforest_seed0"] = full.tolist()
    arrays = {}
    for k in SCORE_NAMES:
        a = np.array(P[k], float); d = DECIMALS[k]; q = np.round(a * 10 ** d).astype(np.int64)
        assert len(a) == (5000 if k.endswith("now_half") else 10000) and np.abs(q / 10.0 ** d - a).max() <= 0.5 / 10 ** d + 1e-12
        arrays[k] = {"n": len(a), "d": d, "b64": b64(enc_zig(q))}
    assert P["now_half_first_listing_id"] == 5001
    body = json.dumps({"version": 1, "n": 10000, "nowFirst": 5001, "arrays": arrays, "findings": F}, separators=(",", ":"))
    js = """/* The class scores of Session 10 (scikit-learn 1.9.1, seed 0), one value per listing of listings10.js, so that a page can show the class numbers exactly. Scores are "higher = more anomalous".
 * The listings are SYNTHETIC and the suspicious ones are planted: these rankings hold for this table, these features and these planted kinds, not for real listings.
 * Arrays of 10,000 (row = listing_id - 1), 4 decimals unless noted:
 *   z_max, robust_z_max, iqr                  max over price, km_k, age of |z|, |robust z| (median, 1.4826 MAD) and the IQR fence distance, on the raw columns
 *   z_max_log, robust_z_max_log               the same two on log price, log km_k and age
 *   lof20, lof75                              LocalOutlierFactor(n_neighbors = 20 or 75) on the context features (age, log km per year, log price share; standardised)
 *   iforest_seed0 (5 decimals)                IsolationForest(n_estimators=200, random_state=0) on the context features, as -score_samples
 *   ocsvm_nu0.02                              OneClassSVM(rbf, nu=0.02, gamma='scale') on the context features, as -decision_function
 *   residual_robust_z                         robust z of the residual of a linear model of log price on age, km, segment, fuel
 *   lof75_raw, iforest_raw_seed0, ocsvm_raw   LOF k=75, Isolation Forest (seed 0) and one-class SVM (nu 0.02) on the raw columns (age, log km, log price, log list price; standardised)
 * Arrays of 5,000 for THIS MONTH (listings 5,001 to 10,000: element j is listing 5,001 + j, zero-based row 5,000 + j):
 *   rf_now_half                               probability of 'suspicious' from a random forest trained on listings 1 to 5,000 (the 23 history rollbacks labelled genuine)
 *   rf_scores_as_features_now_half            the same forest with the three anomaly scores (lof75, iforest_seed0, ocsvm_nu0.02) added as features
 * findings: the whole of findings10.json (every class number: scorecards, sweeps, precision and recall at k, supervised experiment, by-hand toys).
 * Stored as base64 zig-zag varints of round(score * 10^d) and decoded when the file loads (values are the decimal numbers to the nearest double).
 * Read it with ML.pinnedScores(name) and ML.class10() from ml-anomaly.js. Browser: window.PINNED10. Node: module.exports (also sets globalThis.PINNED10).
 * Built by tests/make_anomaly_data.py from pinned10.json (iforest_seed0 recomputed at 5 decimals, see that script) and findings10.json. */
(function (g) {
  var B = %s;
  function bytes(s) { var bin = atob(s), u = new Uint8Array(bin.length); for (var i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; }
  function zig(u, n, scale) { var out = new Float64Array(n), p = 0; for (var i = 0; i < n; i++) { var v = 0, sh = 0, b; do { b = u[p++]; v += (b & 127) * Math.pow(2, sh); sh += 7; } while (b & 128); out[i] = (v %% 2 ? -(v + 1) / 2 : v / 2) / scale; } return out; }
  var S = {}, D = {}; for (var k in B.arrays) { var e = B.arrays[k]; S[k] = zig(bytes(e.b64), e.n, Math.pow(10, e.d)); D[k] = e.d; }
  var P = { version: B.version, n: B.n, nowFirst: B.nowFirst, names: Object.keys(S), decimals: D, scores: S, findings: B.findings };
  g.PINNED10 = P;
  if (typeof module === 'object' && module.exports) module.exports = P;
})(typeof self !== 'undefined' ? self : globalThis);
""" % body
    open(os.path.join(root, "assets", "data", "pinned10.js"), "w").write(js)
    print("assets/data/pinned10.js:", len(js.encode()), "bytes")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    d = listings(sys.argv[1], ROOT); pinned(sys.argv[2], sys.argv[3], d, ROOT)
