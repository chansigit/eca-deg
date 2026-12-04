"""Feasibility: one-vs-rest rank sums by counting quantized levels (0.01 steps) instead of sorting, on the TS-clean Fat
round-2 buffers (79,952 cells, 242M stored values); one thread. Compared with the exact sort-based _rank_sums."""
import time, numpy as np, numba, scipy.sparse as sp
import msp.integrate.deg as D, ecarsi.stages.common as C
from msp.deg_logging import _rank_sums
REF = dict(path="/scratch/groups/lei/chensj16/eca/pool/requests/Fat-ts-20261028-78e44cf194443932282c.compute-round-54532d8e11b126d8/f7ee501db2e24e2dad619d2a8b76963c/outputs/prepared.json",
           sha256="07d46d54a7ccd3bab4e74f806069215ea5d61c48b445502b6d2ae2d7371b7260")
numba.set_num_threads(1)
bundle, plan, ad = C._deg_buffers(REF)
n, G = ad.shape
t = time.perf_counter(); X = sp.csc_matrix(ad.X); print(f"CSR->CSC {time.perf_counter()-t:.1f}s nnz {X.nnz/1e6:.0f}M", flush=True)
t = time.perf_counter(); q = np.maximum(1, np.rint(X.data * 100)).astype(np.uint16); idx = X.indices.astype(np.uint32); print(f"quantize {time.perf_counter()-t:.1f}s max level {q.max()}", flush=True)

@numba.njit(parallel=True, cache=False)
def ovr_count(indptr, idx, q, codes, sizes, n_cells, L):
    k = len(sizes); out = np.zeros((k, len(indptr)-1)); nz = np.zeros((k, len(indptr)-1), np.int32); s = np.zeros((k, len(indptr)-1))
    for j in numba.prange(len(indptr)-1):
        lo, hi = indptr[j], indptr[j+1]
        cnt = np.zeros(L + 1, np.int64)
        for p in range(lo, hi): cnt[q[p]] += 1
        cnt[0] = n_cells - (hi - lo)
        mid = np.empty(L + 1); below = 0
        for l in range(L + 1):
            mid[l] = below + (cnt[l] + 1) * 0.5; below += cnt[l]
        stored = np.zeros(k, np.int64)
        for p in range(lo, hi):
            g = codes[idx[p]]; out[g, j] += mid[q[p]]; stored[g] += 1; s[g, j] += q[p]
        for g in range(k):
            out[g, j] += (sizes[g] - stored[g]) * mid[0]; nz[g, j] = stored[g]
    return out, nz, s

for item in plan:
    cats = item["cats"]; codes = ad.obs[item["key"]].cat.codes.to_numpy().astype(np.int32); sizes = np.bincount(codes, minlength=len(cats))
    ovr_count(X.indptr, idx, q, codes, sizes, n, int(q.max()))  # compile
    t = time.perf_counter(); r, nz, s = ovr_count(X.indptr, idx, q, codes, sizes, n, int(q.max())); tc = time.perf_counter() - t
    t = time.perf_counter(); exact = _rank_sums(X.indptr, X.indices, X.data, codes, sizes, n); te = time.perf_counter() - t
    # z-scores both ways; agreement of each group's top 50 genes
    def z(rs):
        return (rs - sizes[:, None] * (n + 1) / 2) / np.sqrt(sizes[:, None] * (n - sizes[:, None]) * (n + 1) / 12)
    za, ze = z(r), z(exact)
    top = [len(set(np.argsort(-za[g])[:50]) & set(np.argsort(-ze[g])[:50])) / 50 for g in range(len(cats))]
    print(f"{item['key']} {len(cats)} groups: counting {tc:.2f}s (with pct+sums) vs exact sort {te:.1f}s; top-50 overlap min {min(top):.2f} median {np.median(top):.2f}; max |z diff| {np.abs(za-ze).max():.3f}", flush=True)
