"""eca-deg: Wilcoxon rank-sum tests for every comparison of a clustering, in one pass over the matrix.

Values are compared as fixed-point levels, round(levels_per_unit * x) (half up; a nonzero value is at least level 1):
with log-normalized expression and the default 100 levels per unit, two cells tie when their values agree to two
decimals. Ranks then come from counting levels, not from sorting; the test is otherwise the usual normal
approximation of the Mann-Whitney U (tie-corrected by default, no continuity correction).
"""

import os

import numpy as np

from ._core import engine_name, free_device, make_table, run_engine

__version__ = "0.1.0"
__all__ = ["Result", "engine_name", "wilcoxon"]


def _cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


class _OnDevice:
    """The GPU engine's results (z, nz1, nz2, mean1, mean2) left on the device for Result.table; freed with the last
    Result that uses them."""

    def __init__(self, lib, ptrs, ld):
        self.lib, self.ptrs, self.ld = lib, ptrs, ld

    def __del__(self):
        for p in self.ptrs:
            if p:
                free_device(self.lib, p)


def _addr(a):
    return 0 if a is None else a.__array_interface__["data"][0]


def _matrix(X):
    """The engine's view of X: CSR (sorted indices) or row-major dense, float32/float64. Copies only what must change.
    A cupyx CSR matrix stays on its GPU (only indptr comes to the host)."""
    if type(X).__module__.startswith("cupyx."):  # cupyx.scipy.sparse
        import cupy as cp

        if X.format != "csr":
            X = X.tocsr()
        data, indices = X.data, X.indices
        if data.dtype not in (cp.float32, cp.float64):
            data = data.astype(cp.float32)
        if indices.dtype not in (cp.int32, cp.int64):
            indices = indices.astype(cp.int64)
        data, indices = cp.ascontiguousarray(data), cp.ascontiguousarray(indices)
        indptr = np.ascontiguousarray(X.indptr.get(), dtype=np.int64)
        n, g = X.shape
        return dict(
            n_rows=n,
            n_cols=g,
            dense=False,
            f64=data.dtype == cp.float64,
            idx64=indices.dtype == cp.int64,
            data=data.data.ptr,
            indices=indices.data.ptr,
            indptr=_addr(indptr),
            ld=0,
            on_device=True,
        ), (data, indices, indptr)
    if hasattr(X, "format") and hasattr(X, "tocsr"):  # scipy.sparse
        if X.format != "csr":
            X = X.tocsr()
        data, indices = X.data, X.indices
        if data.dtype not in (np.float32, np.float64):
            data = data.astype(np.float32)
        if indices.dtype not in (np.int32, np.int64):
            indices = indices.astype(np.int64)
        data, indices = np.ascontiguousarray(data), np.ascontiguousarray(indices)
        indptr = np.ascontiguousarray(X.indptr, dtype=np.int64)
        n, g = X.shape
        keep = (data, indices, indptr)
        return dict(
            n_rows=n,
            n_cols=g,
            dense=False,
            f64=data.dtype == np.float64,
            idx64=indices.dtype == np.int64,
            data=_addr(data),
            indices=_addr(indices),
            indptr=_addr(indptr),
            ld=0,
        ), keep
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be 2-D (cells x genes)")
    if X.dtype not in (np.float32, np.float64):
        X = X.astype(np.float32)
    if X.shape[1] > 0 and X.strides[1] != X.itemsize or X.strides[0] < 0:
        X = np.ascontiguousarray(X)
    ld = X.strides[0] // X.itemsize if X.shape[0] > 1 else X.shape[1]
    n, g = X.shape
    return dict(
        n_rows=n,
        n_cols=g,
        dense=True,
        f64=X.dtype == np.float64,
        idx64=False,
        data=_addr(X),
        indices=0,
        indptr=0,
        ld=ld,
    ), (X,)


def _as_set(ref):
    if isinstance(ref, (int, np.integer)):
        return (int(ref),)
    return tuple(sorted({int(r) for r in ref}))


def _joint(cols):
    """Joint groups of the columns' codes: the distinct rows with some code >= 0, in lexicographic order (one column:
    its non-empty groups in order). Returns their codes (J x K) and each row's joint group (-1: in no grouping)."""
    n, K = cols.shape
    if K == 1:  # the non-empty groups in order, without sorting the rows
        c = cols[:, 0]
        inc = c >= 0
        used = np.zeros(int(c.max(initial=-1)) + 1, bool)
        used[c[inc]] = True
        jcodes = np.full(n, -1, np.int32)
        jcodes[inc] = (np.cumsum(used) - 1)[c[inc]]
        return np.flatnonzero(used).astype(np.int64).reshape(-1, 1), jcodes
    inc = (cols >= 0).any(axis=1)
    sub = cols[inc].astype(np.int64) + 1  # 0 = not in that grouping
    key, first = np.zeros(sub.shape[0], np.int64), np.zeros(0, np.int64)
    for k in range(K):  # renumbered after each column, so the key stays below rows x groups
        span = int(sub[:, k].max(initial=0)) + 1
        _, first, key = np.unique(key * span + sub[:, k], return_index=True, return_inverse=True)
    jcodes = np.full(n, -1, np.int32)
    jcodes[inc] = key.ravel()
    return sub[first] - 1, jcodes


def wilcoxon(
    X,
    codes,
    comparisons=None,
    *,
    tie_correct=True,
    levels_per_unit=100,
    n_threads=None,
    block_entries=None,
    device="cpu",
):
    """Rank-sum tests of groups of cells, for every gene.

    X: cells x genes, scipy.sparse CSR (indices sorted within rows; other sparse formats are converted) or a dense
       array; non-negative values (log-normalized expression).
    codes: per cell, its group 0..k-1, or -1 for a cell in no test (neither group nor reference). A cells x K array
       holds K groupings (e.g. two clusterings, or one lineage per column): all are tested in one pass over X, and
       the result is a list of K Results, each the same as a call with that column alone.
    comparisons: list of (group, reference); reference None = every other cell of the grouping, an int = that
       group, an iterable = those groups. Default: every non-empty group against the rest. With K groupings, a list
       of K such lists (or None).
    n_threads: default the CPUs this process may use. Results do not depend on it.
    block_entries: values copied per pass (2 bytes each); default 256 per row, between 2^24 and 2^27. Results do not
       depend on it.
    device: "cpu", or "gpu" for the CUDA engine (the same bytes; needs eca_deg/_gpu.so, built with ECA_DEG_CUDA=1).
       With "gpu", X may also be a cupyx.scipy.sparse CSR matrix: it is read where it is, on the GPU.
    """
    if device not in ("cpu", "gpu"):
        raise ValueError('device must be "cpu" or "gpu"')
    gpu_lib = None
    if device == "gpu":
        gpu_lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_gpu.so")
        if not os.path.exists(gpu_lib):
            raise RuntimeError("eca-deg was built without its GPU engine (build with ECA_DEG_CUDA=1)")
        gpu_lib = os.fsencode(gpu_lib)
    mat, keep = _matrix(X)
    if mat.get("on_device") and device != "gpu":
        raise ValueError('X is on the GPU: use device="gpu"')
    codes = np.asarray(codes)
    many = codes.ndim == 2
    cols = codes if many else codes.reshape(-1, 1)
    if codes.ndim not in (1, 2) or cols.shape[0] != mat["n_rows"]:
        raise ValueError(f"codes must have one entry (or row) per row of X ({mat['n_rows']})")
    if cols.size and cols.dtype.kind not in "iu":
        raise ValueError("codes must be integers")
    if cols.size and cols.min() < -1:
        raise ValueError("codes must be >= -1")
    K = cols.shape[1]
    if not many:
        comparisons = [comparisons]
    elif comparisons is None:
        comparisons = [None] * K
    elif len(comparisons) != K:
        raise ValueError(f"comparisons must hold one list per grouping ({K})")
    joint, jcodes = _joint(cols)

    # clusters (the joint groups of each non-empty group of each grouping), and per grouping its comparisons
    runs, n_runs, gr_ptr, target, rest, gr_rest, jobs, gr_job, n1, n2, spans = [], [], [0], [], [], [0], [], [0], [], [], []
    for kk in range(K):
        col, jk = cols[:, kk], joint[:, kk]
        nk = int(col.max()) + 1 if col.size else 0
        sizes = np.bincount(col[col >= 0], minlength=nk).astype(np.int64)
        order = np.argsort(jk, kind="stable")
        bounds = np.searchsorted(jk[order], np.arange(nk + 1))
        gid = np.full(nk, -1, np.int64)
        present = np.flatnonzero(sizes)
        gid[present] = gr_ptr[-1] + np.arange(present.size)
        # each non-empty group's joint groups as ranges of adjacent ones, [lo, hi) pairs: a range starts where the
        # group changes or the joint index jumps
        sel = order[bounds[0] :]
        grp = jk[sel]
        start = np.flatnonzero(np.r_[sel.size > 0, (grp[1:] != grp[:-1]) | (np.diff(sel) != 1)])
        end = np.r_[start[1:], sel.size]
        runs.append(np.stack([sel[start], sel[end - 1] + 1], axis=1).ravel())
        n_runs.append(np.bincount(grp[start], minlength=nk)[present])
        gr_ptr.append(gr_ptr[-1] + present.size)
        total = int(sizes.sum())
        comps = comparisons[kk]
        comps = [(int(g), None) for g in np.flatnonzero(sizes)] if comps is None else list(comps)
        where = f"grouping {kk}, comparison" if many else "comparison"
        spans.append((len(target), len(target) + len(comps), comps))
        sets = {}
        for i, (g, ref) in enumerate(comps):
            g = int(g)
            if not 0 <= g < nk or sizes[g] == 0:
                raise ValueError(f"{where} {i}: group {g} has no cells")
            ci = len(target)
            target.append(gid[g])
            n1.append(sizes[g])
            if ref is None or (isinstance(ref, str) and ref == "rest"):
                rest.append(ci)
                n2.append(total - sizes[g])
            else:
                refs = [r for r in _as_set(ref) if 0 <= r < nk and sizes[r] > 0]
                if g in refs:
                    raise ValueError(f"{where} {i}: group {g} is also in its reference")
                n2.append(int(sizes[refs].sum()) if refs else 0)
                sets.setdefault(tuple(int(gid[r]) for r in refs), []).append(ci)
            if n2[-1] == 0:
                raise ValueError(f"{where} {i}: the reference has no cells")
        jobs += sets.items()
        gr_rest.append(len(rest))
        gr_job.append(len(jobs))

    def flat(lists, per=1):
        ptr = np.zeros(len(lists) + 1, np.int64)
        ptr[1:] = np.cumsum([len(x) // per for x in lists])
        return ptr, np.asarray([x for xs in lists for x in xs], np.int32)

    cl_ptr = np.zeros(gr_ptr[-1] + 1, np.int64)
    np.cumsum(np.concatenate(n_runs), out=cl_ptr[1:])
    cl_run = np.concatenate(runs).astype(np.int32)
    ref_ptr, ref_idx = flat([r for r, _ in jobs])
    cmp_ptr, cmp_idx = flat([c for _, c in jobs])
    arr = dict(
        cl_ptr=cl_ptr,
        cl_run=cl_run,
        gr_ptr=np.asarray(gr_ptr, np.int64),
        gr_rest_ptr=np.asarray(gr_rest, np.int64),
        gr_job_ptr=np.asarray(gr_job, np.int64),
        target=np.asarray(target, np.int32),
        rest=np.asarray(rest, np.int32),
        job_ref_ptr=ref_ptr,
        job_ref=ref_idx,
        job_cmp_ptr=cmp_ptr,
        job_cmp=cmp_idx,
    )
    ng, C = mat["n_cols"], len(target)
    out = dict(
        z=np.zeros((ng, C)),
        nz1=np.zeros((ng, C), np.int32),
        nz2=np.zeros((ng, C), np.int32),
        mean1=np.zeros((ng, C), np.float32),
        mean2=np.zeros((ng, C), np.float32),
    )
    if n_threads is None:
        n_threads = _cpus()
    if block_entries is None:  # long runs per row and pass; the copy buffer stays at 32-256 MB
        block_entries = min(max(256 * mat["n_rows"], 1 << 24), 1 << 27)
    args = dict(
        mat,
        codes=_addr(jcodes),
        n_groups=int(joint.shape[0]),
        n_comp=C,
        n_clusters=gr_ptr[-1],
        n_groupings=K,
        tie_correct=bool(tie_correct),
        levels_per_unit=float(levels_per_unit),
        n_threads=int(n_threads),
        block_entries=int(block_entries),
        profile=bool(os.environ.get("ECA_DEG_PROFILE")),
        mode=int(os.environ.get("ECA_DEG_MODE", 0)),  # 1 walk, 2 count: tests and benchmarks
        # tuning runs (0 = this CPU build's tuned value): rows and lines the copy prefetches, weight of counting
        prefetch_rows=int(os.environ.get("ECA_DEG_PF", 0)),
        prefetch_lines=int(os.environ.get("ECA_DEG_PL", 0)),
        count_weight=int(os.environ.get("ECA_DEG_CW", 0)),
    )
    args.update({name: _addr(a) for name, a in arr.items()})
    args.update({name: _addr(a) for name, a in out.items()})
    args["keep_device"] = gpu_lib is not None
    dev = None
    if C and ng and joint.shape[0]:
        ptrs = run_engine(args, gpu_lib)
        if ptrs:
            dev = _OnDevice(gpu_lib, ptrs, C)
    del keep
    n1, n2 = np.asarray(n1, np.int64), np.asarray(n2, np.int64)
    res = [Result(comps, n1[a:b], n2[a:b], levels_per_unit, device=dev and (dev, a),
                  **{n: x[:, a:b] for n, x in out.items()})
           for a, b, comps in spans]
    return res if many else res[0]


def _bh(p):
    """Benjamini-Hochberg within each row."""
    m = p.shape[1]
    if m == 0:
        return p.copy()
    order = np.argsort(p, axis=1, kind="stable")
    adj = np.take_along_axis(p, order, axis=1) * (m / np.arange(1, m + 1))
    adj = np.minimum.accumulate(adj[:, ::-1], axis=1)[:, ::-1]
    np.minimum(adj, 1.0, out=adj)
    out = np.empty_like(adj)
    np.put_along_axis(out, order, adj, axis=1)
    return out


class Result:
    """Per comparison (rows) and gene (columns): z, pvals, pvals_adj (BH over all genes), logfc, pct1, pct2."""

    def __init__(
        self, comparisons, n1, n2, levels_per_unit, *, z, nz1, nz2, mean1, mean2, device=None
    ):
        self.comparisons, self.n1, self.n2, self.levels_per_unit = (
            comparisons,
            n1,
            n2,
            levels_per_unit,
        )
        self._z, self._nz1, self._nz2, self._m1, self._m2 = z, nz1, nz2, mean1, mean2
        self._dev = device  # (_OnDevice, first column) of a GPU result

    @property
    def z(self):
        return self._z.T

    @property
    def pct1(self):
        return self._nz1.T / self.n1[:, None]

    @property
    def pct2(self):
        return self._nz2.T / self.n2[:, None]

    @property
    def mean1(self):
        return self._m1.T

    @property
    def mean2(self):
        return self._m2.T

    @property
    def logfc(self):
        """log2 fold change of the means after expm1 (scanpy's definition for log1p data)."""
        a = np.expm1(self._m1.T.astype(np.float64))
        b = np.expm1(self._m2.T.astype(np.float64))
        return np.log2((a + 1e-9) / (b + 1e-9))

    @property
    def pvals(self):
        from scipy.special import erfc

        return erfc(np.abs(self.z) / np.sqrt(2.0))

    @property
    def pvals_adj(self):
        return _bh(self.pvals)

    def table(self, top_n=50, full=False, names=None, n_threads=None, device=None):
        """Long table: per comparison its genes by z, highest first (ties by gene index); top_n rows, or all.
        pval_adj is Benjamini-Hochberg over all genes of the comparison. With names, the gene column is categorical
        (its categories the names; plain strings when names repeat). device: "gpu" builds it on the GPU from the
        engine's copies there (the same bytes; the default for a result of the GPU engine), "cpu" on the CPU."""
        import pandas as pd

        G, C = self._z.shape
        k = G if full else min(int(top_n), G)
        cols = {name: np.empty((C, k)) for name in ("oz", "p", "padj", "logfc", "pct1", "pct2")}
        gene = np.empty((C, k), np.int32)
        n1 = np.ascontiguousarray(self.n1, np.int64)
        n2 = np.ascontiguousarray(self.n2, np.int64)
        ld = self._z.strides[0] // self._z.itemsize if G else C  # a slice of a wider result: one row per gene
        args = dict(z=_addr(self._z), nz1=_addr(self._nz1), nz2=_addr(self._nz2), mean1=_addr(self._m1),
                    mean2=_addr(self._m2), n1=_addr(n1), n2=_addr(n2), n_genes=G, n_comp=C, k=k, ld=ld,
                    n_threads=int(n_threads or _cpus()), gene=_addr(gene), **{n: _addr(a) for n, a in cols.items()})
        if device not in (None, "cpu", "gpu"):
            raise ValueError('device must be "cpu" or "gpu"')
        if device == "gpu" and self._dev is None:
            raise ValueError('this result has no copy on the GPU (compute it with device="gpu")')
        gpu = None
        if self._dev is not None and device != "cpu":
            dev, a = self._dev
            gpu = dev.lib
            z, nz1, nz2, m1, m2 = dev.ptrs
            args.update(z=z + 8 * a, nz1=nz1 + 4 * a, nz2=nz2 + 4 * a, mean1=m1 + 4 * a, mean2=m2 + 4 * a, ld=dev.ld,
                        on_device=True)
        if C and k:
            make_table(args, gpu)
        genes = gene.ravel()
        if names is not None:  # categories, not one string object per row (unless the names repeat)
            names = pd.Index(names)
            genes = pd.Categorical.from_codes(genes, names) if names.is_unique else names.to_numpy()[genes]
        # copy=False: the frame takes the arrays as they are (a copy of every column cost ~1 s at 17.6 M rows)
        return pd.DataFrame({
            "comparison": np.repeat(np.arange(C, dtype=np.int32), k),
            "rank": np.tile(np.arange(k, dtype=np.int32), C),
            "gene": genes,
            "z": cols["oz"].ravel(),
            "pval": cols["p"].ravel(),
            "pval_adj": cols["padj"].ravel(),
            "logfc": cols["logfc"].ravel(),
            "pct1": cols["pct1"].ravel(),
            "pct2": cols["pct2"].ravel(),
        }, copy=False)
