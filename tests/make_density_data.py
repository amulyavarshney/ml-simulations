"""Writes the two data files of the Session 9 density pages:
  assets/data/california.js   the 20,640 California block groups (longitude and latitude in hundredths of a degree, households, population)
  assets/data/pinned9.js      the scikit-learn labels quoted in class (DBSCAN and HDBSCAN on the block groups, five clusterings of the customers)
Run:  python3 tests/make_density_data.py <california_locations.csv> <pinned9.json>
(the folder AML_Session9_doc_sources holds both, and s9_lib.py; they are built there by s9_lib.py and findings9.py). The K-means hubs need numpy, pandas and scikit-learn
(KMeans(K, n_init=10, random_state=0) on s9_lib.to_km of the block groups, exactly as findings9.py); everything else uses the standard library only.

Encoding (decoded again by assets/data/california.js itself and by ML.pinnedLabels in assets/ml-density.js):
  varint   unsigned LEB128: 7 bits per byte, low bits first, the high bit of a byte says "more bytes follow"
  delta    the first value, then every difference to the previous value (zig-zag: 0, -1, 1, -2, ... -> 0, 1, 2, 3, ...), each as a varint
  rle      pairs (label + 1, run length), both varints, so that the noise label -1 becomes 0
Everything is base64 text, so the files are plain JavaScript."""
import base64, csv, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def varint(v):
    assert v >= 0
    out = bytearray()
    while v >= 128:
        out.append((v & 127) | 128); v >>= 7
    out.append(v); return bytes(out)


def zigzag(v):
    return (-2 * v - 1) if v < 0 else 2 * v


def enc_plain(a):
    return b"".join(varint(v) for v in a)


def enc_delta(a):
    prev, out = 0, []
    for v in a:
        out.append(varint(zigzag(v - prev))); prev = v
    return b"".join(out)


def enc_rle(a):
    out, i = [], 0
    while i < len(a):
        j = i
        while j < len(a) and a[j] == a[i]:
            j += 1
        out.append(varint(a[i] + 1)); out.append(varint(j - i)); i = j
    return b"".join(out)


b64 = lambda b: base64.b64encode(b).decode("ascii")


def california(csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    assert len(rows) == 20640
    lon = [round(float(r["longitude"]) * 100) for r in rows]; lat = [round(float(r["latitude"]) * 100) for r in rows]
    hh = [int(r["households"]) for r in rows]; pop = [int(r["population"]) for r in rows]
    for i, r in enumerate(rows):  # the integers are exactly the 2-decimal numbers of the table
        assert lon[i] / 100 == float(r["longitude"]) and lat[i] / 100 == float(r["latitude"])
    assert min(hh) >= 0 and min(pop) >= 0
    body = '{"n":%d,"lon":"%s","lat":"%s","households":"%s","population":"%s"}' % (len(rows), b64(enc_delta(lon)), b64(enc_delta(lat)), b64(enc_plain(hh)), b64(enc_plain(pop)))
    js = """/* The 20,640 block groups of California in the 1990 US census, as distributed with scikit-learn (fetch_california_housing, cal_housing.tgz from StatLib).
 * Pace, R. K. and Barry, R. (1997). Sparse spatial autoregressions. Statistics & Probability Letters 33, 291-297.
 * Four columns, one value per block group, in the row order of the scikit-learn table (the pinned labels in pinned9.js use the same order):
 *   lonE2, latE2  longitude and latitude in HUNDREDTHS of a degree (Int16Array; -12223 means -122.23 degrees, so degrees = value / 100 exactly)
 *   households, population  counts (Uint16Array)
 * Many block groups share a location (12,590 distinct locations among 20,640 rows): the coordinates are rounded to 0.01 degree (about 1 km).
 * Stored as base64 text (longitude and latitude as zig-zag differences to the previous row, the counts as plain varints) and decoded when the file loads.
 * Read it with ML.california() from ml-density.js (degrees, as Float64Array). Browser: window.CALIFORNIA. Node: module.exports (also sets globalThis.CALIFORNIA).
 * Built by tests/make_density_data.py from california_locations.csv. */
(function (g) {
  var B = %s;
  function bytes(s) { var bin = atob(s), u = new Uint8Array(bin.length); for (var i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; }
  function varints(u, n, delta, Out) {
    var out = new Out(n), p = 0, prev = 0;
    for (var i = 0; i < n; i++) {
      var v = 0, sh = 0, b; do { b = u[p++]; v += (b & 127) * Math.pow(2, sh); sh += 7; } while (b & 128);
      if (delta) { prev += (v %% 2 ? -(v + 1) / 2 : v / 2); out[i] = prev; } else out[i] = v;
    }
    return out;
  }
  var C = { n: B.n, lonE2: varints(bytes(B.lon), B.n, true, Int16Array), latE2: varints(bytes(B.lat), B.n, true, Int16Array),
            households: varints(bytes(B.households), B.n, false, Uint16Array), population: varints(bytes(B.population), B.n, false, Uint16Array),
            source: 'California block groups, 1990 census (Pace and Barry 1997), scikit-learn fetch_california_housing' };
  g.CALIFORNIA = C;
  if (typeof module === 'object' && module.exports) module.exports = C;
})(typeof self !== 'undefined' ? self : globalThis);
""" % body
    open(os.path.join(ROOT, "assets", "data", "california.js"), "w").write(js)
    print("assets/data/california.js:", len(js.encode()), "bytes")


def hubs(csv_path):
    """the K-means hubs of findings9.py (K = 5, 10, 20): centres in km on the projected plane. A fresh fit in the browser lands on other local optima
    (for K = 10 scikit-learn's class run is a slightly WORSE optimum than the best of 10 JavaScript starts), so the class numbers need these centres."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(csv_path)))
    import s9_lib
    from sklearn.cluster import KMeans
    g = s9_lib.load_geo(csv_path); xy = s9_lib.to_km(g)
    return {str(K): [[float(a), float(b)] for a, b in KMeans(K, n_init=10, random_state=0).fit(xy).cluster_centers_] for K in (5, 10, 20)}


def pinned(json_path, csv_path):
    P = json.load(open(json_path))
    arrays = {}
    for k, v in P.items():
        if k.endswith("indices"):
            arrays[k] = {"n": len(v), "kind": "delta", "b64": b64(enc_delta(v))}
        else:
            arrays[k] = {"n": len(v), "kind": "rle", "b64": b64(enc_rle(v))}
    body = json.dumps({"version": 1, "arrays": arrays, "hubs": hubs(csv_path)}, separators=(",", ":"))
    js = """/* The scikit-learn labels quoted in the Session 9 class run (scikit-learn 1.9.1), so that a page can show the class numbers exactly.
 * geo_dbscan_eps{2,3,5,10}_ms10   DBSCAN, haversine, eps in km, min_samples 10, on the 20,640 California block groups (row order of california.js; -1 = noise)
 * geo_hdbscan_mcs{30,100,300}_eom HDBSCAN, haversine, min_cluster_size = mcs, min_samples = mcs, 'eom', on the same 20,640 rows
 * geo_sample3000_indices          3,000 row numbers (sorted) of the block groups used for live HDBSCAN pages (RandomState(9).choice)
 * retail_*                        five clusterings of the 5,852 Session 8 customers (log1p, standardised recency, frequency, monetary): K-means K=5,
 *                                 GMM K=5 (full), Ward K=5, HDBSCAN min_cluster_size 100 and 300 (-1 = noise); cluster numbers are scikit-learn's
 * hubs                           K-means centres (km, the ML.californiaKm plane) of the class run: K = 5, 10, 20 (KMeans n_init 10, random_state 0): read with ML.pinnedHubs(K)
 * Run-length encoded (pairs of label + 1 and run length; the sample indices as zig-zag differences), base64, decoded by ML.pinnedLabels in ml-density.js.
 * Built by tests/make_density_data.py from findings9.py's pinned9.json. Browser: window.PINNED9. Node: module.exports (also sets globalThis.PINNED9). */
(function (g) {
  var P = %s;
  g.PINNED9 = P;
  if (typeof module === 'object' && module.exports) module.exports = P;
})(typeof self !== 'undefined' ? self : globalThis);
""" % body
    open(os.path.join(ROOT, "assets", "data", "pinned9.js"), "w").write(js)
    print("assets/data/pinned9.js:", len(js.encode()), "bytes")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    california(sys.argv[1]); pinned(sys.argv[2], sys.argv[1])
