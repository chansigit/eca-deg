"""Time Result.table at 1 thread on K562 (OVR or OVO) and save it. usage: tbl_time.py <data dir> <ovr|ovo> <out.pkl>"""
import json, os, sys, time
sys.path.insert(0, os.environ.get("ECA_DEG_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import numpy as np, scipy.sparse as sp
import eca_deg
d, task, out = sys.argv[1:4]
meta = json.load(open(f"{d}/meta.json"))
X = sp.csr_matrix(tuple(np.load(f"{d}/{n}.npy") for n in ("data", "indices", "indptr")), shape=meta["shape"])
codes = np.load(f"{d}/codes.npy"); cats = meta["cats"]; ic = cats.index("control")
cmps = None if task == "ovr" else [(g, ic) for g in range(len(cats)) if g != ic]
r = eca_deg.wilcoxon(X, codes, cmps, n_threads=4)
del X
for _ in range(3):
    t = time.perf_counter(); df = r.table(top_n=50, n_threads=1); print(f"table 1T {time.perf_counter() - t:.3f}s", flush=True)
df.to_pickle(out)
