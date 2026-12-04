"""Engine-only runs on the saved Fat buffers. usage: drive.py <key 0|1> <globals|locals|both> <threads> <reps> [tie 0|1]"""
import json, os, sys, time
sys.path.insert(0, os.environ.get("ECA_DEG_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import numpy as np, scipy.sparse as sp, eca_deg
F = os.environ["FAT"]  # the folder save_fat.py wrote
meta = json.load(open(f"{F}/meta.json"))
X = sp.csr_matrix(tuple(np.load(f"{F}/{n}.npy", mmap_mode=None if os.environ.get("INMEM") else "r") for n in ("data", "indices", "indptr")), shape=meta["shape"])
k = meta["keys"][int(sys.argv[1])]
codes = np.load(f"{F}/codes-{k['key']}.npy")
cmps = {"globals": k["globals"], "locals": k["locals"], "both": k["globals"] + k["locals"]}[sys.argv[2]]
cmps = [(g, None if r is None else tuple(r)) for g, r in cmps]
T, reps = int(sys.argv[3]), int(sys.argv[4])
tie = bool(int(sys.argv[5])) if len(sys.argv) > 5 else True
X.data[:1].sum(); np.asarray(X.indices).sum()  # page in
for _ in range(reps):
    t = time.perf_counter()
    res = eca_deg.wilcoxon(X, codes, cmps, n_threads=T, tie_correct=tie)
    print(f"{k['key']} {sys.argv[2]} T={T}: {time.perf_counter() - t:.3f}s", flush=True)
if os.environ.get("SAVE"):
    np.savez(os.environ["SAVE"], z=res._z, nz1=res._nz1, nz2=res._nz2, m1=res._m1, m2=res._m2)
