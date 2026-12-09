"""The C entry (libeca_deg.so, tools/build_capi.py) against the Python API: the same bytes.

ECA_DEG_CAPI_LIB=<path to libeca_deg.so> python -m pytest tests/test_capi.py   (skipped without it)"""

import ctypes
import os

import numpy as np
import pytest
import scipy.sparse as sp
from test_wilcoxon import COMPARISONS, data

import eca_deg

LIB = os.environ.get("ECA_DEG_CAPI_LIB")
pytestmark = pytest.mark.skipif(not LIB, reason="ECA_DEG_CAPI_LIB is not set")
P = ctypes.c_void_p


@pytest.fixture(scope="module")
def lib():
    lib = ctypes.CDLL(LIB)
    i64, i32, dbl = ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    lib.eca_deg_version.restype = lib.eca_deg_kernel.restype = ctypes.c_char_p
    lib.eca_deg_wilcoxon.argtypes = (
        [i64, i64, i64, P, P, ctypes.c_int, P, ctypes.c_int, P, i32, i32, P, P, P, ctypes.c_int, dbl, ctypes.c_int, i64]
        + [P] * 9
        + [ctypes.c_char_p, ctypes.c_int]
    )
    lib.eca_deg_group_stats.argtypes = [i64, i64, P, P, P, P, i64, P, i32, ctypes.c_int, P, P, ctypes.c_char_p, ctypes.c_int]
    return lib


def addr(a):
    return None if a is None else a.ctypes.data


def c_wilcoxon(lib, X, codes, comparisons, k, tie_correct=True, lpu=100.0, n_threads=1):
    """eca_deg_wilcoxon on a scipy CSR matrix; comparisons as the Python API's (group, None | int | groups)."""
    codes = np.ascontiguousarray(codes, np.int32)
    n_groups = int(codes.max(initial=-1)) + 1
    target = np.asarray([g for g, _ in comparisons], np.int32)
    refs = [[] if r is None else [r] if np.isscalar(r) else list(r) for _, r in comparisons]
    ref_ptr = np.zeros(len(refs) + 1, np.int64)
    ref_ptr[1:] = np.cumsum([len(r) for r in refs])
    ref = np.asarray([x for r in refs for x in r], np.int32)
    C = len(comparisons)
    out = {n: np.full(C * k, -7.0) for n in ("z", "pval", "pval_adj", "logfc", "pct1", "pct2")}
    gene, n1, n2 = np.full(C * k, -7, np.int32), np.zeros(C, np.int64), np.zeros(C, np.int64)
    err = ctypes.create_string_buffer(512)
    indptr = np.ascontiguousarray(X.indptr, np.int64)
    rc = lib.eca_deg_wilcoxon(
        X.shape[0],
        X.shape[1],
        X.indices.size,
        addr(indptr),
        addr(X.indices),
        X.indices.dtype == np.int64,
        addr(X.data),
        X.data.dtype == np.float64,
        addr(codes),
        n_groups,
        C,
        addr(target),
        addr(ref_ptr),
        addr(ref),
        tie_correct,
        lpu,
        n_threads,
        k,
        addr(gene),
        *(addr(out[n]) for n in out),
        addr(n1),
        addr(n2),
        err,
        len(err),
    )
    return rc, err.value.decode(), dict(out, gene=gene, n1=n1, n2=n2)


def py_table(X, codes, comparisons, k, tie_correct=True):
    res = eca_deg.wilcoxon(X, codes, comparisons, tie_correct=tie_correct, n_threads=2)
    t = res.table(top_n=k)
    cols = dict(gene="gene", z="z", pval="pval", pval_adj="pval_adj", logfc="logfc", pct1="pct1", pct2="pct2")
    return {c: t[name].to_numpy() for c, name in cols.items()} | dict(n1=res.n1, n2=res.n2)


def same(got, want):
    for name, w in want.items():
        assert got[name].tobytes() == np.ascontiguousarray(w, got[name].dtype).tobytes(), name


def test_version_and_kernel(lib):
    assert lib.eca_deg_version().decode().startswith(eca_deg.__version__)
    assert lib.eca_deg_kernel().decode() == eca_deg.engine_name()


@pytest.mark.parametrize("tie", [True, False])
def test_the_python_apis_bytes(lib, tie):
    dense, codes = data(n=900, g=60, seed=5)
    X = sp.csr_matrix(dense)
    for k in (0, 7, 60):
        want = py_table(X, codes, COMPARISONS, k, tie)
        for threads in (1, 3):
            rc, err, got = c_wilcoxon(lib, X, codes, COMPARISONS, k, tie_correct=tie, n_threads=threads)
            assert rc == 0, err
            same(got, want)
    # int64 indices: the same bytes as int32
    wide = X.copy()
    wide.indices = X.indices.astype(np.int64)
    rc, err, got = c_wilcoxon(lib, wide, codes, COMPARISONS, 9, tie_correct=tie)
    assert rc == 0, err
    same(got, py_table(X, codes, COMPARISONS, 9, tie))
    # float64 values are read as float64, not narrowed: values one float32 step away from a level's edge (0.015 is
    # level 2 in float64, level 1 in float32) give a table the float32 matrix does not
    d64 = X.astype(np.float64)
    d64.data = np.round(d64.data, 2) + 0.005
    assert (np.float32(d64.data) * 100 != d64.data * 100).any()
    rc, err, got = c_wilcoxon(lib, d64, codes, COMPARISONS, 9, tie_correct=tie)
    assert rc == 0, err
    want = py_table(d64, codes, COMPARISONS, 9, tie)
    same(got, want)
    narrowed = py_table(d64.astype(np.float32), codes, COMPARISONS, 9, tie)
    assert any(want[n].tobytes() != np.asarray(narrowed[n]).tobytes() for n in ("z", "logfc"))


def test_empty_groups_excluded_rows_and_references(lib):
    dense, codes = data(n=700, g=40, seed=11)
    codes = np.where(codes == 1, 6, codes)  # groups 1 and 5 have no rows; 6 has
    X = sp.csr_matrix(dense)
    comps = [(0, None), (6, None), (2, [1, 5, 3]), (3, [2, 99]), (4, [0, 6]), (0, [6, 4]), (2, [3, 1])]
    rc, err, got = c_wilcoxon(lib, X, codes, comps, 11)
    assert rc == 0, err
    same(got, py_table(X, codes, comps, 11))


def test_errors(lib):
    dense, codes = data(n=300, g=20, seed=3)
    X = sp.csr_matrix(dense)
    for comps, msg in (
        ([(5, None)], "comparison 0: group 5 has no cells"),
        ([(0, None), (2, [2, 3])], "comparison 1: group 2 is also in its reference"),
        ([(0, [9])], "comparison 0: the reference has no cells"),
    ):
        rc, err, _ = c_wilcoxon(lib, X, codes, comps, 5)
        assert (rc, err) == (1, msg)
    rc, err, _ = c_wilcoxon(lib, X, codes, [(0, None)], 21)
    assert (rc, err) == (1, "k must be between 0 and n_cols")
    bad = X.copy()
    bad.data[3] = -1.0
    assert c_wilcoxon(lib, bad, codes, [(0, None)], 5)[:2] == (1, "values must be non-negative numbers (no NaN)")
    bad = X.copy()
    row = np.flatnonzero(np.diff(bad.indptr) >= 2)[0]
    bad.indices[bad.indptr[row]], bad.indices[bad.indptr[row] + 1] = bad.indices[bad.indptr[row] + 1], bad.indices[bad.indptr[row]]
    assert c_wilcoxon(lib, bad, codes, [(0, None)], 5)[:2] == (1, "column indices must be sorted and unique within each row")


def test_group_stats(lib):
    dense, codes = data(n=500, g=30, seed=4)
    csc = sp.csc_matrix(dense)
    csc.indptr = csc.indptr.astype(np.int64)
    cols = np.asarray([3, 0, 17, 3, 29], np.int32)
    group = np.ascontiguousarray(codes, np.int32)
    G = int(group.max()) + 1
    want_sum, want_pos = np.zeros((cols.size, G)), np.zeros((cols.size, G), np.int64)
    for c, j in enumerate(cols):  # float64 sums in the CSC's order
        for e in range(csc.indptr[j], csc.indptr[j + 1]):
            g = group[csc.indices[e]]
            if g >= 0:
                want_sum[c, g] += np.float64(csc.data[e])
                want_pos[c, g] += csc.data[e] > 0
    for threads in (1, 4):
        s, p = np.full((cols.size, G), np.nan), np.full((cols.size, G), -1, np.int64)
        err = ctypes.create_string_buffer(256)
        rc = lib.eca_deg_group_stats(
            csc.shape[0],
            csc.shape[1],
            addr(csc.indptr),
            addr(csc.indices),
            addr(csc.data),
            addr(cols),
            cols.size,
            addr(group),
            G,
            threads,
            addr(s),
            addr(p),
            err,
            len(err),
        )
        assert rc == 0, err.value
        assert s.tobytes() == want_sum.tobytes() and np.array_equal(p, want_pos)
    bad = np.asarray([30], np.int32)
    rc = lib.eca_deg_group_stats(
        csc.shape[0],
        csc.shape[1],
        addr(csc.indptr),
        addr(csc.indices),
        addr(csc.data),
        addr(bad),
        1,
        addr(group),
        G,
        1,
        addr(s),
        addr(p),
        err,
        len(err),
    )
    assert (rc, err.value) == (1, b"a gene in cols is out of range")
    # a range that only the end of indptr shows to be wrong: [0, 2) of a matrix with one entry
    ip = np.asarray([0, 2, 1], np.int64)
    one, row, col0 = np.asarray([1.0], np.float32), np.asarray([0], np.int32), np.asarray([0], np.int32)
    rc = lib.eca_deg_group_stats(2, 2, addr(ip), addr(row), addr(one), addr(col0), 1, addr(np.zeros(2, np.int32)), 1, 1, addr(s), addr(p), err, len(err))
    assert (rc, err.value) == (1, b"not a valid CSC matrix (indptr)")
