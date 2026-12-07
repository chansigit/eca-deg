"""eca-deg: Wilcoxon rank-sum tests for every comparison of a clustering, in one pass over the matrix.

Values are compared as fixed-point levels, round(levels_per_unit * x) (half up; a nonzero value is at least level 1):
with log-normalized expression and the default 100 levels per unit, two cells tie when their values agree to two
decimals. Ranks then come from counting levels, not from sorting; the test is otherwise the usual normal
approximation of the Mann-Whitney U (tie-corrected by default, no continuity correction).
"""

import math
import operator
import os

import numpy as np

from ._core import engine_name, make_table, run_engine
from ._scanpy import rank_genes_groups

__version__ = "0.1.4"
__all__ = ["Result", "engine_name", "rank_genes_groups", "release_gpu_memory", "wilcoxon"]


def _cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def _addr(a):
    return 0 if a is None else a.__array_interface__["data"][0]


def _float(a):
    """float32 or float64 in native byte order (a float64 stays float64); other real types become float32."""
    if a.dtype.kind == "c":
        raise ValueError("X must be real")
    if a.dtype.kind == "f" and a.dtype.itemsize == 8:
        return a.astype("=f8", copy=False)
    return a.astype("=f4", copy=False)


def _csr_check(n, indptr, n_data, n_indices):
    """indptr must be a CSR's row pointer for n rows over n_data values: the engines read the rows' ranges as given."""
    if (
        indptr.shape != (n + 1,)
        or indptr[0] != 0
        or indptr[-1] > min(n_data, n_indices)
        or (n > 0 and np.any(indptr[1:] < indptr[:-1]))
    ):
        raise ValueError("X is not a valid CSR matrix (indptr)")


def _matrix(X):
    """The engine's view of X: CSR (sorted indices) or row-major dense, float32/float64. Copies only what must change.
    A cupyx CSR matrix stays on its GPU (only indptr comes to the host)."""
    if type(X).__module__.startswith("cupyx."):  # cupyx.scipy.sparse
        import cupy as cp

        if X.format != "csr":
            X = X.tocsr()
        data, indices = X.data, X.indices
        if data.device.id != indices.device.id or data.device.id != X.indptr.device.id:
            raise ValueError("the parts of X are on different GPUs")
        with data.device:
            if data.dtype not in (cp.float32, cp.float64):
                data = data.astype(cp.float32)
            if indices.dtype not in (cp.int32, cp.int64):
                indices = indices.astype(cp.int64)
            data, indices = cp.ascontiguousarray(data), cp.ascontiguousarray(indices)
            indptr = np.ascontiguousarray(X.indptr.get(), dtype=np.int64)
        n, g = X.shape
        _csr_check(n, indptr, data.size, indices.size)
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
        data, indices = _float(X.data), X.indices
        if indices.dtype not in (np.int32, np.int64):
            indices = indices.astype(np.int64)
        data, indices = np.ascontiguousarray(data), np.ascontiguousarray(indices)
        indptr = np.ascontiguousarray(X.indptr, dtype=np.int64)
        n, g = X.shape
        _csr_check(n, indptr, data.size, indices.size)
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
    X = _float(X)
    # rows of whole elements at a non-negative stride, the elements of a row adjacent; else a copy
    if X.shape[1] > 0 and X.strides[1] != X.itemsize or X.strides[0] < 0 or X.strides[0] % X.itemsize:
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
        return (operator.index(ref),)
    return tuple(sorted({operator.index(r) for r in ref}))  # 0.9 is no group (int() would make it 0)


def _joint(cols):
    """Joint groups of the columns' codes: the distinct rows with some code >= 0, in lexicographic order (one column:
    its non-empty groups in order). Returns their codes (J x K) and each row's joint group (-1: in no grouping)."""
    n, K = cols.shape
    if K == 1:  # the non-empty groups in order, without sorting the rows
        c = cols[:, 0]
        if c.size and c.min() >= 0:
            cnt = np.bincount(c)
            if cnt.all():  # no cell excluded and no group empty: the groups are the joint groups
                # a copy: the engine reads the codes twice without the GIL, so the caller's array must not change under it
                return np.arange(cnt.size, dtype=np.int64).reshape(-1, 1), c.astype(np.int32)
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


def release_gpu_memory():
    """Give back the device memory the GPU engine keeps between calls (its own pool; a call reuses it instead of
    allocating). Nothing to do if the GPU engine never ran."""
    import ctypes

    lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_gpu.so")
    if os.path.exists(lib) and ctypes.CDLL(lib).ed_gpu_release_memory() != 0:
        raise RuntimeError("eca-deg could not release its GPU memory")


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
    block_entries: values copied per pass (2 bytes each); default by CPU build: 768 per row between 2^24 and 2^28, 256
       per row up to 2^27 on the AVX-512 (Sapphire Rapids class) and Zen 4 builds. Results do not depend on it.
    device: "cpu", or "gpu" for the CUDA engine (the same bytes; needs eca_deg/_gpu.so: in the release wheels; from source
       `bash build_gpu.sh` before installing).
       With "gpu", X may also be a cupyx.scipy.sparse CSR matrix: it is read where it is, on the GPU.
    """
    if device not in ("cpu", "gpu"):
        raise ValueError('device must be "cpu" or "gpu"')
    gpu_lib = None
    if device == "gpu":
        gpu_lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_gpu.so")
        if not os.path.exists(gpu_lib):
            raise RuntimeError("eca-deg was installed without its GPU engine (eca_deg/_gpu.so: bash build_gpu.sh, then install)")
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
    cmin = int(cols.min()) if cols.size else 0
    if cols.size and (cmin < -1 or cols.max() >= 2**31 - 1):
        raise ValueError("codes must be >= -1 and below 2^31 - 1")
    if cols.dtype.kind == "u":  # -1 below needs a signed type
        cols = cols.astype(np.int64)
    K = cols.shape[1]
    if K == 0:
        raise ValueError("codes has no grouping (no column)")
    lpu = float(levels_per_unit)
    if not (math.isfinite(lpu) and lpu > 0):
        raise ValueError("levels_per_unit must be a positive number")
    if mat["n_rows"] >= 2**30 or mat["n_cols"] >= 2**31:
        raise ValueError("X may have fewer than 2^30 rows and 2^31 columns")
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
        sizes = np.bincount(col if cmin >= 0 else col[col >= 0], minlength=nk).astype(np.int64)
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
        end = np.r_[start[1:], sel.size][: start.size]  # none for a grouping of only -1
        runs.append(np.stack([sel[start], sel[end - 1] + 1], axis=1).ravel())
        n_runs.append(np.bincount(grp[start], minlength=nk)[present])
        gr_ptr.append(gr_ptr[-1] + present.size)
        total = int(sizes.sum())
        comps = comparisons[kk]
        where = f"grouping {kk}, comparison" if many else "comparison"
        sets, seen = {}, {}  # seen: a reference as given -> its groups, their cells, their cluster ids
        if comps is None:  # every non-empty group against the rest: arrays, no step per comparison
            g_all = np.flatnonzero(sizes)
            comps = [(g, None) for g in g_all.tolist()]
            ci0 = len(target)
            spans.append((ci0, ci0 + len(comps), comps))
            n_ref = total - sizes[g_all]
            if n_ref.size and n_ref.min() == 0:
                raise ValueError(f"{where} {int(np.argmin(n_ref))}: the reference has no cells")
            target += gid[g_all].tolist()
            n1 += sizes[g_all].tolist()
            n2 += n_ref.tolist()
            rest += range(ci0, ci0 + len(comps))
            comps = ()
        else:
            comps = list(comps)
            spans.append((len(target), len(target) + len(comps), comps))
        sz, gi = sizes.tolist(), gid.tolist()  # Python ints: thousands of comparisons, no numpy scalars per step
        for i, (g, ref) in enumerate(comps):
            g = operator.index(g)
            if not 0 <= g < nk or sz[g] == 0:
                raise ValueError(f"{where} {i}: group {g} has no cells")
            ci = len(target)
            target.append(gi[g])
            n1.append(sz[g])
            if ref is None or (isinstance(ref, str) and ref == "rest"):
                rest.append(ci)
                n2.append(total - sz[g])
            else:
                ints = (int, np.integer)  # only plain ints as cache keys: 0-d arrays do not hash, and (0.0, 3.0) == (0, 3)
                plain = isinstance(ref, (tuple, frozenset)) and all(isinstance(r, ints) for r in ref)
                key = ref if isinstance(ref, ints) or plain else None
                hit = seen.get(key) if key is not None else None
                if hit is None:
                    refs = [r for r in _as_set(ref) if 0 <= r < nk and sz[r] > 0]
                    hit = (frozenset(refs), sum(sz[r] for r in refs), tuple(gi[r] for r in refs))
                    if key is not None:
                        seen[key] = hit
                if g in hit[0]:
                    raise ValueError(f"{where} {i}: group {g} is also in its reference")
                n2.append(hit[1])
                sets.setdefault(hit[2], []).append(ci)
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
    if block_entries is None:  # the engine's default for this CPU's build
        block_entries = 0
    elif not 1 <= block_entries <= 2**31:  # positions within a block are 32-bit
        raise ValueError("block_entries must be between 1 and 2^31")
    args = dict(
        mat,
        codes=_addr(jcodes),
        n_groups=int(joint.shape[0]),
        n_comp=C,
        n_clusters=gr_ptr[-1],
        n_groupings=K,
        tie_correct=bool(tie_correct),
        levels_per_unit=lpu,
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
    if C and ng and joint.shape[0]:
        if mat.get("on_device"):  # on the GPU that holds X
            with keep[0].device:
                run_engine(args, gpu_lib)
        else:
            run_engine(args, gpu_lib)
    del keep
    n1, n2 = np.asarray(n1, np.int64), np.asarray(n2, np.int64)
    res = [Result(comps, n1[a:b], n2[a:b], levels_per_unit, **{n: x[:, a:b] for n, x in out.items()})
           for a, b, comps in spans]
    return res if many else res[0]


class Result:
    """Per comparison (rows) and gene (columns): z, pvals, pvals_adj (BH over all genes), logfc, pct1, pct2."""

    def __init__(
        self, comparisons, n1, n2, levels_per_unit, *, z, nz1, nz2, mean1, mean2
    ):
        self.comparisons, self.n1, self.n2, self.levels_per_unit = (
            comparisons,
            n1,
            n2,
            levels_per_unit,
        )
        self._z, self._nz1, self._nz2, self._m1, self._m2 = z, nz1, nz2, mean1, mean2
        self._every = None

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

    # logfc, pvals and pvals_adj come from the table's code (one call for all genes, kept): the same bytes as table()

    def _all_genes(self):
        if self._every is None:
            cols, gene, _, _ = self._make(self._z.shape[0], None, rows=False)
            order = gene.astype(np.intp)
            self._every = {}
            for name in ("logfc", "p", "padj"):
                a = np.empty_like(cols[name])
                np.put_along_axis(a, order, cols[name], axis=1)
                self._every[name] = a
        return self._every

    @property
    def logfc(self):
        """log2 fold change of the means after expm1 (scanpy's definition for log1p data)."""
        return self._all_genes()["logfc"]

    @property
    def pvals(self):
        return self._all_genes()["p"]

    @property
    def pvals_adj(self):
        """Benjamini-Hochberg over all genes of each comparison."""
        return self._all_genes()["padj"]

    def _make(self, k, n_threads, rows=True, by_rank=False):
        G, C = self._z.shape
        shape = (k, C) if by_rank else (C, k)  # by_rank: a row per rank, a column per comparison
        cols = {name: np.empty(shape) for name in ("oz", "p", "padj", "logfc", "pct1", "pct2")}
        gene = np.empty(shape, np.int32)
        comp, rank = (np.empty(shape, np.int32) for _ in range(2)) if rows else (None, None)
        n1 = np.ascontiguousarray(self.n1, np.int64)
        n2 = np.ascontiguousarray(self.n2, np.int64)
        ld = self._z.strides[0] // self._z.itemsize if G else C  # a slice of a wider result: one row per gene
        args = dict(z=_addr(self._z), nz1=_addr(self._nz1), nz2=_addr(self._nz2), mean1=_addr(self._m1),
                    mean2=_addr(self._m2), n1=_addr(n1), n2=_addr(n2), n_genes=G, n_comp=C, k=k, ld=ld,
                    n_threads=int(n_threads or _cpus()), gene=_addr(gene), comp=_addr(comp), rank=_addr(rank), by_rank=by_rank,
                    **{n: _addr(a) for n, a in cols.items()})
        if C and k:
            make_table(args)
        return cols, gene, comp, rank

    def table(self, top_n=50, full=False, names=None, n_threads=None):
        """Long table: per comparison its genes by z, highest first (ties by gene index); top_n rows, or all.
        pval_adj is Benjamini-Hochberg over all genes of the comparison. With names, the gene column is categorical
        (its categories the names; plain strings when names repeat)."""
        import pandas as pd

        G = self._z.shape[0]
        cols, gene, comp, rank = self._make(G if full else min(int(top_n), G), n_threads)
        genes = gene.ravel()
        if names is not None:  # categories, not one string object per row (unless the names repeat)
            names = pd.Index(names)
            genes = pd.Categorical.from_codes(genes, names) if names.is_unique else names.to_numpy()[genes]
        # copy=False: the frame takes the arrays as they are (a copy of every column cost ~1 s at 17.6 M rows)
        return pd.DataFrame({
            "comparison": comp.ravel(),
            "rank": rank.ravel(),
            "gene": genes,
            "z": cols["oz"].ravel(),
            "pval": cols["p"].ravel(),
            "pval_adj": cols["padj"].ravel(),
            "logfc": cols["logfc"].ravel(),
            "pct1": cols["pct1"].ravel(),
            "pct2": cols["pct2"].ravel(),
        }, copy=False)
