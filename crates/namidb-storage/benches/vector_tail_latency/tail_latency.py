# tail_latency.py: vector query latency against the flat (exactly scanned) delta tail of a vector index,
# through a running namidb-server's HTTP API. Used by run.sh in this directory; see its header.
#   tail_latency.py setup <port> <dim>
#   tail_latency.py load <port> <dim> <from> <to>          create :Doc {id, emb} for ids [from, to), 4 conns x 500 rows
#   tail_latency.py waitbase <log> <rows> <secs>           wait until the engine log shows a vector base build of >= rows
#   tail_latency.py query <port> <dim> <nq> <tag> <out>    nq timed k=10 queries (after 30 warm-up); a trickle writer adds
#                                                          one row every 5 s so the tail stays busy
#   tail_latency.py sustain <port> <dim> <rate> <secs> <tag> <out> <log> [qconns]
#                                                          a writer adds <rate> rows/s (100-row statements, paced) for <secs>
#                                                          while qconns (default 1) closed-loop connections time k=10 queries
# Vectors: TAIL_BENCH_DATA names a directory with vectors.npy (N x d0 float32) and queries.npy; other dimensions are a
# fixed Gaussian projection of them (seed 7). Without it, clustered synthetic vectors (seed 11) are used. Ids past N reuse
# a row with seeded noise. Every vector is unit length. Needs python3 with numpy.
import sys, os, json, time, threading, http.client, base64, re
import numpy as np
CO = os.environ.get("TAIL_BENCH_DATA", "")
H = "127.0.0.1"
_X = {}

def mats(dim):
    if dim not in _X:
        if CO:
            X = np.load(CO + "/vectors.npy", mmap_mode="r")
            Q = np.load(CO + "/queries.npy")
        else:
            rng = np.random.default_rng(11)
            centers = rng.normal(0, 1, (256, 768)).astype(np.float32)
            X = centers[rng.integers(0, 256, 200_000)] + rng.normal(0, 0.6, (200_000, 768)).astype(np.float32)
            Q = centers[rng.integers(0, 256, 1_000)] + rng.normal(0, 0.6, (1_000, 768)).astype(np.float32)
        if dim != X.shape[1]:
            M = np.random.default_rng(7).normal(0, 1, (X.shape[1], dim)).astype(np.float32) / np.sqrt(dim)
            X = np.asarray(X, dtype=np.float32) @ M
            Q = Q.astype(np.float32) @ M
        _X[dim] = (X, Q)
    return _X[dim]

def vec(dim, i):
    X, _ = mats(dim)
    v = np.asarray(X[i % X.shape[0]], dtype=np.float64)
    if i >= X.shape[0]:
        rng = np.random.default_rng(i)
        v = v + rng.normal(0, 0.05 / np.sqrt(v.shape[0]), v.shape[0]) * np.linalg.norm(v) * 8
    v = v / max(np.linalg.norm(v), 1e-12)
    return {"$f32_b64": base64.b64encode(v.astype("<f4").tobytes()).decode()}

def qvec(dim, n):
    _, Q = mats(dim)
    v = np.asarray(Q[n % Q.shape[0]], dtype=np.float64)
    v = v / max(np.linalg.norm(v), 1e-12)
    return [float(x) for x in v]

def post(conn, q, p):
    body = json.dumps({"query": q, "params": p}).encode()
    conn.request("POST", "/v0/cypher", body, {"Content-Type": "application/json"})
    r = conn.getresponse(); raw = r.read()
    return r.status, raw, r.getheader("Retry-After")

def run(conn, q, p, refused=None):
    while True:
        s, raw, ra = post(conn, q, p)
        if s == 200: return raw
        if s == 503:
            if refused is not None: refused[0] += 1
            time.sleep(float(ra or 1)); continue
        raise SystemExit("status %s %s" % (s, raw[:300]))

def pcts(lat):
    a = np.array(lat) if lat else np.array([0.0])
    return {"n": len(lat), "p50_ms": round(float(np.percentile(a, 50)), 2), "p90_ms": round(float(np.percentile(a, 90)), 2),
            "p99_ms": round(float(np.percentile(a, 99)), 2), "mean_ms": round(float(a.mean()), 2), "max_ms": round(float(a.max()), 2)}

KNN = "CALL db.index.vector.queryNodes('doc_emb', 10, $q) YIELD node, score RETURN node.id AS id, score"
cmd = sys.argv[1]
if cmd == "setup":
    P, dim = int(sys.argv[2]), int(sys.argv[3])
    c = http.client.HTTPConnection(H, P, timeout=600)
    run(c, "CREATE VECTOR INDEX doc_emb IF NOT EXISTS ON :Doc(emb) METRIC cosine DIMENSION %d" % dim, {})
    print("setup ok dim", dim)
elif cmd == "load":
    P, dim, lo, hi = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); B = 500
    mats(dim)
    nxt = [lo]; lock = threading.Lock(); t0 = time.time()
    def worker():
        conn = http.client.HTTPConnection(H, P, timeout=900)
        while True:
            with lock:
                i = nxt[0]
                if i >= hi: return
                nxt[0] = i + B
            rows = [{"id": j, "emb": vec(dim, j)} for j in range(i, min(i + B, hi))]
            run(conn, "UNWIND $rows AS r CREATE (:Doc {id: r.id, emb: r.emb})", {"rows": rows})
    ts = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print(json.dumps({"load_from": lo, "load_to": hi, "dim": dim, "seconds": round(time.time() - t0, 1)}), flush=True)
elif cmd == "waitbase":
    log, rows, secs = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); t0 = time.time()
    pat = re.compile(r"mode=BasePrefix .*?input_rows=(\d+)")
    while time.time() - t0 < secs:
        txt = re.sub(r"\x1b\[[0-9;]*m", "", open(log, errors="replace").read())
        got = [int(m.group(1)) for m in pat.finditer(txt)]
        if any(g >= rows for g in got):
            print("base of >= %d rows after %.0f s (builds so far %d)" % (rows, time.time() - t0, len(got))); break
        time.sleep(5)
    else:
        print("no base of %d rows after %d s" % (rows, secs))
elif cmd == "query":
    P, dim, nq, tag, out = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
    mats(dim)
    stop = [False]
    def trickle():
        conn = http.client.HTTPConnection(H, P, timeout=600); k = 0
        while not stop[0]:
            j = 50_000_000 + int(time.time() * 1000) % 10_000_000 + k; k += 1
            run(conn, "CREATE (:Doc {id: $id, emb: $emb})", {"id": j, "emb": vec(dim, j)})
            for _ in range(50):
                if stop[0]: break
                time.sleep(0.1)
    tt = threading.Thread(target=trickle); tt.start()
    conn = http.client.HTTPConnection(H, P, timeout=600)
    lat = []
    for n in range(nq + 30):
        t = time.perf_counter(); raw = run(conn, KNN, {"q": qvec(dim, n)}); dt = (time.perf_counter() - t) * 1000
        if n == 0:
            rws = json.loads(raw).get("rows", [])
            assert len(rws) == 10, raw[:300]
        if n >= 30: lat.append(dt)
    stop[0] = True; tt.join()
    res = {"tag": tag, "dim": dim, **pcts(lat)}
    print(json.dumps(res), flush=True)
    with open(out, "a") as f: f.write(json.dumps(res) + "\n")
elif cmd == "sustain":
    P, dim, rate, secs, tag, out, log = (int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]),
                                         sys.argv[6], sys.argv[7], sys.argv[8])
    qconns = int(sys.argv[9]) if len(sys.argv) > 9 else 1
    mats(dim)
    B = 100
    stop = [False]; written = [0]; wlat = []; refused = [0]
    start_id = 10_000_000
    t0 = time.time()
    def writer():
        conn = http.client.HTTPConnection(H, P, timeout=900); i = 0
        while not stop[0]:
            due = t0 + (i * B) / rate
            now = time.time()
            if due > now: time.sleep(min(due - now, 0.5)); continue
            rows = [{"id": start_id + i * B + j, "emb": vec(dim, 200_000 + i * B + j)} for j in range(B)]
            ts = time.time()
            run(conn, "UNWIND $rows AS r CREATE (:Doc {id: r.id, emb: r.emb})", {"rows": rows}, refused)
            wlat.append((ts - t0, (time.time() - ts) * 1000)); written[0] += B; i += 1
    qlat = []; qlock = threading.Lock()
    def querier(c):
        conn = http.client.HTTPConnection(H, P, timeout=600); n = c * 1000
        while not stop[0]:
            ts = time.time(); raw = run(conn, KNN, {"q": qvec(dim, n)}); dt = (time.time() - ts) * 1000
            if n == c * 1000:
                assert len(json.loads(raw).get("rows", [])) == 10, raw[:300]
            with qlock: qlat.append((ts - t0, dt))
            n += 1
    ths = [threading.Thread(target=writer)] + [threading.Thread(target=querier, args=(c,)) for c in range(qconns)]
    [t.start() for t in ths]
    time.sleep(secs); stop[0] = True; [t.join() for t in ths]
    wall = time.time() - t0
    txt = re.sub(r"\x1b\[[0-9;]*m", "", open(log, errors="replace").read())
    builds = re.findall(r"^(\S+) .*mode=BasePrefix .*?input_rows=(\d+).*?prepare_millis=(\d+)", txt, re.M)
    lat = [d for _, d in qlat]
    buckets = []
    for b in range(int(secs // 30) + 1):
        xs = [d for t, d in qlat if b * 30 <= t < (b + 1) * 30]
        if xs: buckets.append([b * 30, round(float(np.percentile(xs, 50)), 1), round(float(np.percentile(xs, 99)), 1), len(xs)])
    res = {"tag": tag, "dim": dim, "rate_target": rate, "secs": secs, "qconns": qconns, **pcts(lat),
           "qps": round(len(lat) / wall, 1), "rows_written": written[0], "rows_per_s": round(written[0] / wall, 1),
           "write_refusals": refused[0], "write": pcts([d for _, d in wlat]),
           "base_builds_total": len(builds), "base_builds": [[b[0][11:19], int(b[1]), int(b[2])] for b in builds][-20:],
           "buckets_30s_p50_p99_n": buckets}
    print(json.dumps(res), flush=True)
    with open(out, "a") as f: f.write(json.dumps(res) + "\n")
    with open(out + "." + tag + ".lat", "w") as f:
        for t, d in qlat: f.write("%.3f %.2f\n" % (t, d))
