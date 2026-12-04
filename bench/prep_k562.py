"""K562 essential (Replogle 2022, scPerturb copy) for the illico comparison: normalize_total(1e4) + log1p from the
raw counts, float32 CSR with sorted indices, saved as npy parts plus labels. Run with python -I (downloaded file)."""

import json
import sys

import anndata as ad
import numpy as np
import scipy.sparse as sp

src, out = sys.argv[1], sys.argv[2]
a = ad.read_h5ad(src)
print(a)
print(a.obs.columns.tolist())
X = a.X if sp.issparse(a.X) else sp.csr_matrix(a.X)
X = sp.csr_matrix(X, dtype=np.float32)
X.sort_indices()
x = X.data
print(
    "raw: integer-valued",
    bool(np.all(x == np.round(x))),
    "max",
    float(x.max()),
    "nnz",
    X.nnz,
)
lib = np.asarray(X.sum(axis=1)).ravel()
X = sp.diags((1e4 / np.maximum(lib, 1)).astype(np.float32)) @ X
X = sp.csr_matrix(X, dtype=np.float32)
np.log1p(X.data, out=X.data)
X.sort_indices()
key = sys.argv[3] if len(sys.argv) > 3 else "perturbation"
labels = a.obs[key].astype(str).to_numpy()
cats, codes = np.unique(labels, return_inverse=True)
print(
    "groups",
    len(cats),
    "sizes min/median/max",
    np.bincount(codes).min(),
    int(np.median(np.bincount(codes))),
    np.bincount(codes).max(),
    "control-like:",
    [c for c in cats if "control" in c.lower() or "non-targeting" in c.lower()],
)
for name in ("data", "indices", "indptr"):
    np.save(f"{out}/{name}.npy", getattr(X, name))
np.save(f"{out}/codes.npy", codes.astype(np.int32))
json.dump(
    {
        "shape": list(X.shape),
        "cats": cats.tolist(),
        "var_names": a.var_names.astype(str).tolist(),
        "key": key,
    },
    open(f"{out}/meta.json", "w"),
)
print("saved", X.shape, X.nnz, "density", X.nnz / X.shape[0] / X.shape[1])
