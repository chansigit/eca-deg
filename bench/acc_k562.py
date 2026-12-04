"""Accuracy of eca-deg on K562: every group against the control, z from exact float values (no levels) vs eca-deg,
tie correction on and off. Exact U by searchsorted into the control's sorted columns; exact tie term from the
control's runs plus the group's values. usage: acc_k562.py <data dir> <threads> [n_groups (default all)]"""

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.special import erfc
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import eca_deg  # noqa: E402

d, T = sys.argv[1], int(sys.argv[2])
meta = json.load(open(f"{d}/meta.json"))
X = sp.csr_matrix(tuple(np.load(f"{d}/{n}.npy") for n in ("data", "indices", "indptr")), shape=meta["shape"])
codes = np.load(f"{d}/codes.npy")
cats = meta["cats"]
ic = next(i for i, c in enumerate(cats) if c.lower() == "control")
groups = [g for g in range(len(cats)) if g != ic and (codes == g).any()]
if len(sys.argv) > 3:
    groups = sorted(np.random.default_rng(0).choice(groups, int(sys.argv[3]), replace=False).tolist())
G = X.shape[1]
t0 = time.time()
ours = {tie: eca_deg.wilcoxon(X, codes, [(g, ic) for g in groups], tie_correct=tie, n_threads=T) for tie in (True, False)}
print(f"eca-deg both: {time.time() - t0:.1f}s", flush=True)

C = X[codes == ic].toarray().astype(np.float64)
nc = C.shape[0]
off = np.arange(G, dtype=np.float64) * 100.0  # column g lives in [100 g, 100 g + 100): one global sorted array
Cs = np.sort(C, axis=0).T + off[:, None]  # genes x nc, each row sorted
flat = Cs.ravel()
start = np.arange(G) * nc
st = np.empty((G, nc), bool)
st[:, 0] = True
st[:, 1:] = Cs[:, 1:] != Cs[:, :-1]
rid = np.cumsum(st.ravel()) - 1
runs = np.bincount(rid).astype(np.float64)
gene_of_run = (np.flatnonzero(st.ravel()) // nc)
TC = np.bincount(gene_of_run, weights=runs**3 - runs, minlength=G)
mC = C.mean(axis=0)
del C, st, rid, runs, gene_of_run, Cs


def bh(p):
    m = p.size
    o = np.argsort(p, kind="stable")
    a = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(a, 1)
    return out


rows = []
for i, g in enumerate(groups):
    A = X[codes == g].toarray().astype(np.float64)
    na, N = A.shape[0], A.shape[0] + nc
    sh = (A + off[None, :]).ravel()
    gcol = np.tile(np.arange(G), na)
    lt = np.searchsorted(flat, sh, "left") - start[gcol]
    le = np.searchsorted(flat, sh, "right") - start[gcol]
    U = np.bincount(gcol, weights=(lt + le) / 2.0, minlength=G)  # U of the group: control below + half the ties
    u, first, ca = np.unique(sh, return_index=True, return_counts=True)
    cc = (le - lt)[first].astype(np.float64)
    t = cc + ca
    Tt = TC + np.bincount(gcol[first], weights=(t**3 - t) - (cc**3 - cc), minlength=G)
    d_ = U - na * nc / 2.0
    zs = {}
    for tie in (True, False):
        v = na * nc / 12.0 * ((N + 1) - (Tt / (N * (N - 1)) if tie else 0.0 * Tt))
        z = np.zeros(G)
        ok = (v > 0) & (d_ != 0)
        z[ok] = d_[ok] / np.sqrt(v[ok])
        zs[tie] = z
    lfc = np.log2((np.expm1(A.mean(axis=0)) + 1e-9) / (np.expm1(mC) + 1e-9))
    pct = (A > 0).mean(axis=0)
    for tie in (True, False):
        r = ours[tie]
        zo, ze = r.z[i], zs[tie]
        top = lambda z, k: set(np.lexsort((np.arange(G), -z))[:k])  # noqa: E731
        so, se = bh(erfc(np.abs(zo) / np.sqrt(2))) < 0.05, bh(erfc(np.abs(ze) / np.sqrt(2))) < 0.05
        rows.append(dict(
            group=cats[g], n=na, tie=tie,
            top10=len(top(zo, 10) & top(ze, 10)), top50=len(top(zo, 50) & top(ze, 50)),
            rho=float(spearmanr(zo, ze).statistic), dz=float(np.abs(zo - ze).max()),
            jac=float((so & se).sum() / (so | se).sum()) if (so | se).any() else 1.0, nsig_exact=int(se.sum()), nsig_ours=int(so.sum()),
            pct_same=bool(np.array_equal(r.pct1[i], pct)),
            dlfc=float(np.nanmax(np.abs(r.logfc[i] - lfc))),
        ))
    if i % 200 == 0:
        print(i, f"{time.time() - t0:.0f}s", flush=True)

import pandas as pd  # noqa: E402

df = pd.DataFrame(rows)
df.to_csv(sys.stdout.buffer if False else f"{d}/../acc-k562-ovo.csv", index=False)
for tie, s in df.groupby("tie"):
    print(f"tie {tie}: comparisons {len(s)}; top10 median {s.top10.median():.0f} min {s.top10.min()}; "
          f"top50 median {s.top50.median():.0f} min {s.top50.min()}; rho min {s.rho.min():.5f}; "
          f"max dz {s.dz.max():.4f} (median {s.dz.median():.4f}); jaccard min {s.jac.min():.4f} median {s.jac.median():.4f}; "
          f"pct identical {s.pct_same.all()}; max dlogfc {s.dlfc.max():.4f} (median {s.dlfc.median():.4f})")
