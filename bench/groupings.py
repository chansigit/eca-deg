"""Both Fat clusterings (globals + locals each): two calls against one call with a 2-column codes array, alternated.
usage: FAT=<dir> groupings.py <threads> <rounds>; prints each timing and whether the bytes agree."""
import json, os, sys, time
sys.path.insert(0, os.environ.get("ECA_DEG_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import numpy as np, scipy.sparse as sp, eca_deg
F = os.environ["FAT"]
meta = json.load(open(f"{F}/meta.json"))
X = sp.csr_matrix(tuple(np.load(f"{F}/{n}.npy") for n in ("data", "indices", "indptr")), shape=meta["shape"])
cols = np.stack([np.load(f"{F}/codes-{k['key']}.npy") for k in meta["keys"]], axis=1)
comps = [[(g, None if r is None else tuple(r)) for g, r in k["globals"] + k["locals"]] for k in meta["keys"]]
T, rounds = int(sys.argv[1]), int(sys.argv[2])
out = lambda r: b"".join(a.tobytes() for a in (r._z, r._nz1, r._nz2, r._m1, r._m2))
for i in range(rounds):
    t = time.perf_counter()
    two = [eca_deg.wilcoxon(X, cols[:, k], comps[k], n_threads=T) for k in range(cols.shape[1])]
    t2 = time.perf_counter() - t
    t = time.perf_counter()
    one = eca_deg.wilcoxon(X, cols, comps, n_threads=T)
    t1 = time.perf_counter() - t
    same = all(out(a) == out(b) for a, b in zip(one, two))
    print(f"round {i} T={T}: two calls {t2:.3f}s, one call {t1:.3f}s, same bytes {same}", flush=True)
