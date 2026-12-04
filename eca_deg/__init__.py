"""eca-deg: Wilcoxon rank-sum tests for every comparison of a clustering, in one pass over the matrix.

Values are compared as fixed-point levels, round(levels_per_unit * x) (half up; a nonzero value is at least level 1):
with log-normalized expression and the default 100 levels per unit, two cells tie when their values agree to two
decimals. Ranks then come from counting levels, not from sorting; the test is otherwise the usual normal
approximation of the Mann-Whitney U (tie-corrected by default, no continuity correction).
"""

import os

import numpy as np

from ._core import engine_name, make_table, run_engine

__version__ = "0.1.0"
__all__ = ["Result", "engine_name", "wilcoxon"]


def _cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def _addr(a):
    return 0 if a is None else a.__array_interface__["data"][0]


def _matrix(X):
    """The engine's view of X: CSR (sorted indices) or row-major dense, float32/float64. Copies only what must change."""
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


def wilcoxon(
    X,
    codes,
    comparisons=None,
    *,
    tie_correct=True,
    levels_per_unit=100,
    n_threads=None,
    block_entries=None,
):
    """Rank-sum tests of groups of cells, for every gene.

    X: cells x genes, scipy.sparse CSR (indices sorted within rows; other sparse formats are converted) or a dense
       array; non-negative values (log-normalized expression).
    codes: per cell, its group 0..k-1, or -1 for a cell in no test (neither group nor reference).
    comparisons: list of (group, reference); reference None = every other included cell, an int = that group, an
       iterable = those groups. Default: every non-empty group against the rest.
    n_threads: default the CPUs this process may use. Results do not depend on it.
    block_entries: values copied per pass (2 bytes each); default 256 per row, between 2^24 and 2^27. Results do not
       depend on it.
    """
    mat, keep = _matrix(X)
    codes = np.asarray(codes)
    if codes.ndim != 1 or codes.shape[0] != mat["n_rows"]:
        raise ValueError(f"codes must have one entry per row of X ({mat['n_rows']})")
    if codes.size and codes.dtype.kind not in "iu":
        raise ValueError("codes must be integers")
    if codes.size and codes.min() < -1:
        raise ValueError("codes must be >= -1")
    k = int(codes.max()) + 1 if codes.size else 0
    sizes = np.bincount(codes[codes >= 0], minlength=k).astype(np.int64)
    lut = np.full(
        k + 1, -1, np.int32
    )  # compact the non-empty groups; lut[-1] keeps -1 at -1
    nonempty = np.flatnonzero(sizes)
    lut[nonempty] = np.arange(nonempty.size, dtype=np.int32)
    ccodes = lut[codes] if codes.size else codes.astype(np.int32)
    total = int(sizes.sum())

    if comparisons is None:
        comparisons = [(int(g), None) for g in nonempty]
    comparisons = list(comparisons)
    target = np.empty(len(comparisons), np.int32)
    n1 = np.empty(len(comparisons), np.int64)
    n2 = np.empty(len(comparisons), np.int64)
    rest, jobs = [], {}
    for i, (g, ref) in enumerate(comparisons):
        g = int(g)
        if not 0 <= g < k or sizes[g] == 0:
            raise ValueError(f"comparison {i}: group {g} has no cells")
        target[i] = lut[g]
        n1[i] = sizes[g]
        if ref is None or (isinstance(ref, str) and ref == "rest"):
            rest.append(i)
            n2[i] = total - sizes[g]
        else:
            members = tuple(r for r in _as_set(ref) if 0 <= r < k and sizes[r] > 0)
            if g in members:
                raise ValueError(f"comparison {i}: group {g} is also in its reference")
            n2[i] = sizes[list(members)].sum() if members else 0
            jobs.setdefault(tuple(int(lut[r]) for r in members), []).append(i)
        if n2[i] == 0:
            raise ValueError(f"comparison {i}: the reference has no cells")

    ref_ptr, ref_idx, cmp_ptr, cmp_idx = [0], [], [0], []
    for members, cmps in jobs.items():
        ref_idx += members
        ref_ptr.append(len(ref_idx))
        cmp_idx += cmps
        cmp_ptr.append(len(cmp_idx))
    arr = dict(
        rest=np.asarray(rest, np.int32),
        job_ref_ptr=np.asarray(ref_ptr, np.int64),
        job_ref=np.asarray(ref_idx, np.int32),
        job_cmp_ptr=np.asarray(cmp_ptr, np.int64),
        job_cmp=np.asarray(cmp_idx, np.int32),
    )
    ng, C = mat["n_cols"], len(comparisons)
    out = dict(
        z=np.zeros((ng, C)),
        nz1=np.zeros((ng, C), np.int32),
        nz2=np.zeros((ng, C), np.int32),
        mean1=np.zeros((ng, C), np.float32),
        mean2=np.zeros((ng, C), np.float32),
    )
    if n_threads is None:
        n_threads = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count()
        )
    if block_entries is None:  # long runs per row and pass; the copy buffer stays at 32-256 MB
        block_entries = min(max(256 * mat["n_rows"], 1 << 24), 1 << 27)
    ccodes = np.ascontiguousarray(ccodes, dtype=np.int32)
    args = dict(
        mat,
        codes=_addr(ccodes),
        n_groups=int(nonempty.size),
        n_comp=C,
        target=_addr(target),
        n_rest=len(rest),
        n_jobs=len(jobs),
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
    if C and ng and total:
        run_engine(args)
    del keep
    return Result(comparisons, n1, n2, levels_per_unit, **out)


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
        self, comparisons, n1, n2, levels_per_unit, *, z, nz1, nz2, mean1, mean2
    ):
        self.comparisons, self.n1, self.n2, self.levels_per_unit = (
            comparisons,
            n1,
            n2,
            levels_per_unit,
        )
        self._z, self._nz1, self._nz2, self._m1, self._m2 = z, nz1, nz2, mean1, mean2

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

    def table(self, top_n=50, full=False, names=None, n_threads=None):
        """Long table: per comparison its genes by z, highest first (ties by gene index); top_n rows, or all.
        pval_adj is Benjamini-Hochberg over all genes of the comparison."""
        import pandas as pd

        G, C = self._z.shape
        k = G if full else min(int(top_n), G)
        cols = {name: np.empty((C, k)) for name in ("oz", "p", "padj", "logfc", "pct1", "pct2")}
        gene = np.empty((C, k), np.int32)
        n1 = np.ascontiguousarray(self.n1, np.int64)
        n2 = np.ascontiguousarray(self.n2, np.int64)
        args = dict(z=_addr(self._z), nz1=_addr(self._nz1), nz2=_addr(self._nz2), mean1=_addr(self._m1),
                    mean2=_addr(self._m2), n1=_addr(n1), n2=_addr(n2), n_genes=G, n_comp=C, k=k,
                    n_threads=int(n_threads or _cpus()), gene=_addr(gene), **{n: _addr(a) for n, a in cols.items()})
        if C and k:
            make_table(args)
        genes = gene.ravel()
        return pd.DataFrame({
            "comparison": np.repeat(np.arange(C), k),
            "rank": np.tile(np.arange(k), C),
            "gene": np.asarray(names)[genes] if names is not None else genes,
            "z": cols["oz"].ravel(),
            "pval": cols["p"].ravel(),
            "pval_adj": cols["padj"].ravel(),
            "logfc": cols["logfc"].ravel(),
            "pct1": cols["pct1"].ravel(),
            "pct2": cols["pct2"].ravel(),
        })
