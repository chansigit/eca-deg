"""eca_deg against an independent reference: scipy's rankdata on the same levels, and scipy's mannwhitneyu."""

import os

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, rankdata

import eca_deg


def levels(x, lpu=100):
    x = np.asarray(x, dtype=np.float64)
    lv = np.floor(x * lpu + 0.5)
    lv[(x != 0) & (lv == 0)] = 1
    return lv


def ref_z(a, b, tie=True):
    pool = np.concatenate([a, b])
    n1, n2 = len(a), len(b)
    N = n1 + n2
    u = rankdata(pool)[:n1].sum() - n1 * (n1 + 1) / 2
    _, t = np.unique(pool, return_counts=True)
    t = t.astype(np.float64)
    T = (t**3 - t).sum() if tie else 0.0
    var = n1 * n2 / 12 * ((N + 1) - T / (N * (N - 1)))
    if u == n1 * n2 / 2 or var <= 0:
        return 0.0
    return (u - n1 * n2 / 2) / np.sqrt(var)


def data(n=600, g=40, k=5, density=0.3, seed=0, spread=3.0):
    rng = np.random.default_rng(seed)
    codes = rng.integers(-1, k, n).astype(np.int64)
    dense = np.zeros((n, g), np.float32)
    mask = rng.random((n, g)) < density
    shift = rng.random((k + 1, g)) * spread  # group effects, so z spans a range
    vals = rng.gamma(2.0, 0.4, (n, g)) + shift[codes + 1]
    vals = np.round(vals, 2) + rng.uniform(
        -0.004, 0.004, (n, g)
    )  # two decimals plus noise inside the level
    dense[mask] = vals[mask]
    dense[:, 0] = 0  # a gene with no expression
    dense[:, 1] = np.where(codes == 2, 1.5, 0)  # expressed only in group 2, all tied
    return dense, codes


def check(res, dense, codes, comparisons, tie=True):
    lv = levels(dense)
    k = codes.max() + 1
    for c, (g, ref) in enumerate(comparisons):
        a = codes == g
        if ref is None:
            b = (codes >= 0) & ~a
        else:
            refs = [ref] if np.isscalar(ref) else list(ref)
            b = np.isin(codes, refs)
        assert g < k
        for j in range(dense.shape[1]):
            want = ref_z(lv[a, j], lv[b, j], tie)
            assert res.z[c, j] == pytest.approx(want, rel=1e-11, abs=1e-12), (c, j)
        assert np.array_equal(res._nz1[:, c], (dense[a] != 0).sum(0))
        assert np.array_equal(res._nz2[:, c], (dense[b] != 0).sum(0))
        np.testing.assert_allclose(
            res.mean1[c], lv[a].mean(0) / 100, rtol=1e-6, atol=1e-7
        )
        np.testing.assert_allclose(
            res.mean2[c], lv[b].mean(0) / 100, rtol=1e-6, atol=1e-7
        )


COMPARISONS = [
    (0, None),
    (1, None),
    (2, None),
    (3, None),
    (4, None),
    (0, 1),
    (2, 1),
    (3, (0, 1)),
    (4, (0, 1)),
    (1, [2, 3, 4]),
]


@pytest.mark.parametrize("tie", [True, False])
def test_against_rankdata(tie):
    dense, codes = data()
    res = eca_deg.wilcoxon(
        sp.csr_matrix(dense), codes, COMPARISONS, tie_correct=tie, n_threads=3
    )
    check(res, dense, codes, COMPARISONS, tie)


def test_pvalues_match_scipy():
    dense, codes = data(seed=1)
    res = eca_deg.wilcoxon(sp.csr_matrix(dense), codes, COMPARISONS, n_threads=2)
    lv = levels(dense)
    p = res.pvals
    for c, (g, ref) in enumerate(COMPARISONS):
        a = codes == g
        b = (
            (codes >= 0) & ~a
            if ref is None
            else np.isin(codes, [ref] if np.isscalar(ref) else list(ref))
        )
        for j in range(2, dense.shape[1]):
            want = mannwhitneyu(
                lv[a, j], lv[b, j], method="asymptotic", use_continuity=False
            ).pvalue
            assert p[c, j] == pytest.approx(want, rel=1e-9, abs=1e-300)


def test_default_is_every_group_against_rest_and_empty_groups():
    dense, codes = data(seed=2)
    codes = np.where(codes == 3, 7, codes)  # groups 3, 5, 6 empty
    res = eca_deg.wilcoxon(sp.csr_matrix(dense), codes)
    assert [g for g, _ in res.comparisons] == [0, 1, 2, 4, 7]
    check(res, dense, codes, res.comparisons)


def test_small_groups_and_stored_zeros():
    dense, codes = data(seed=3)
    codes[:] = np.where(codes == 4, 0, codes)
    codes[5], codes[9], codes[11] = 4, 5, 5  # one cell, two cells
    X = sp.csr_matrix(dense)
    X.data[::7] = 0  # explicit zeros stay stored
    dense = X.toarray()
    cmp = [(4, None), (5, None), (4, 5), (5, (0, 1))]
    res = eca_deg.wilcoxon(X, codes, cmp, n_threads=4)
    check(res, dense, codes, cmp)


def test_level_edges():
    n = 200
    rng = np.random.default_rng(4)
    vals = np.array(
        [
            0.004,
            0.0049,
            0.005,
            0.0051,
            0.014,
            0.015,
            9.214,
            9.215,
            9.225,
            1e-30,
            655.34,
        ],
        np.float32,
    )
    dense = rng.choice(vals, (n, len(vals))).astype(np.float32)
    dense[rng.random(dense.shape) < 0.3] = 0
    codes = rng.integers(0, 3, n)
    cmp = [(0, None), (1, 2)]
    res = eca_deg.wilcoxon(dense, codes, cmp)
    check(res, dense, codes, cmp)


def test_too_large_negative_nan_unsorted():
    codes = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError, match="too large"):
        eca_deg.wilcoxon(
            np.array([[0, 1], [700, 0], [1, 1], [2, 2]], np.float32), codes
        )
    with pytest.raises(ValueError, match="non-negative"):
        eca_deg.wilcoxon(np.array([[0, 1], [-1, 0], [1, 1], [2, 2]], np.float32), codes)
    with pytest.raises(ValueError, match="non-negative"):
        eca_deg.wilcoxon(
            np.array([[0, np.nan], [1, 0], [1, 1], [2, 2]], np.float32), codes
        )
    X = sp.csr_matrix(np.array([[1, 2], [3, 0], [0, 4], [5, 6]], np.float32))
    X.indices[:2] = X.indices[1::-1]
    X.has_sorted_indices = False
    with pytest.raises(ValueError, match="sorted"):
        eca_deg.wilcoxon(X, codes)
    with pytest.raises(ValueError, match="no cells"):
        eca_deg.wilcoxon(X, codes, [(3, None)])
    with pytest.raises(ValueError, match="also in its reference"):
        eca_deg.wilcoxon(X, codes, [(0, [0, 1])])


def outputs(res):
    return b"".join(a.tobytes() for a in (res._z, res._nz1, res._nz2, res._m1, res._m2))


def test_same_bytes_for_threads_blocks_layouts_and_types():
    dense, codes = data(n=900, g=60, seed=5)
    X = sp.csr_matrix(dense)
    base = outputs(eca_deg.wilcoxon(X, codes, COMPARISONS, n_threads=1))
    for threads in (2, 3, 8):
        for block in (1 << 24, 50, 1000):
            assert (
                outputs(
                    eca_deg.wilcoxon(
                        X, codes, COMPARISONS, n_threads=threads, block_entries=block
                    )
                )
                == base
            )
    assert outputs(eca_deg.wilcoxon(dense, codes, COMPARISONS, n_threads=3)) == base
    assert (
        outputs(
            eca_deg.wilcoxon(dense.astype(np.float64), codes, COMPARISONS, n_threads=3)
        )
        == base
    )
    big = sp.csr_matrix((X.data.astype(np.float64), X.indices, X.indptr), X.shape)
    big.indices, big.indptr = X.indices.astype(np.int64), X.indptr.astype(np.int64)  # scipy's constructor may narrow
    assert big.indices.dtype == np.int64
    assert outputs(eca_deg.wilcoxon(big, codes, COMPARISONS, n_threads=5)) == base
    wide = np.zeros((dense.shape[0], dense.shape[1] + 7), np.float32)
    wide[:, 3 : 3 + dense.shape[1]] = dense
    assert (
        outputs(eca_deg.wilcoxon(wide[:, 3 : 3 + dense.shape[1]], codes, COMPARISONS))
        == base
    )
    ro = sp.csr_matrix(X)
    ro.data.flags.writeable = False
    assert outputs(eca_deg.wilcoxon(ro, codes, COMPARISONS)) == base


def test_walking_and_counting_give_the_same_bytes():
    dense, codes = data(n=800, g=50, seed=8, density=0.6)
    X = sp.csr_matrix(dense)
    for tie in (True, False):
        got = []
        for mode in ("1", "2", "0"):
            os.environ["ECA_DEG_MODE"] = mode
            try:
                got.append(outputs(eca_deg.wilcoxon(X, codes, COMPARISONS, tie_correct=tie, n_threads=3)))
            finally:
                del os.environ["ECA_DEG_MODE"]
        assert got[0] == got[1] == got[2]


def runnable_variants():
    out = []
    for name in ("sse2", "avx2", "znver2", "avx512", "znver4"):
        os.environ["ECA_DEG_ARCH"] = name
        try:
            eca_deg.engine_name()
            out.append(name)
        except ValueError:
            pass
        finally:
            del os.environ["ECA_DEG_ARCH"]
    return out


def test_every_cpu_variant_gives_the_same_bytes():
    dense, codes = data(n=700, g=50, seed=6)
    X = sp.csr_matrix(dense)
    names = runnable_variants()
    assert "sse2" in names
    got = {}
    for name in names:
        os.environ["ECA_DEG_ARCH"] = name
        try:
            res = eca_deg.wilcoxon(X, codes, COMPARISONS, n_threads=4)
            tab = res.table(full=True)  # m = 50: the store past the end hit malloc's next chunk header
            got[name] = outputs(res) + pd.util.hash_pandas_object(tab).to_numpy().tobytes()
        finally:
            del os.environ["ECA_DEG_ARCH"]
    assert len(set(got.values())) == 1, sorted(got)


def test_table_and_bh():
    dense, codes = data(seed=7)
    res = eca_deg.wilcoxon(sp.csr_matrix(dense), codes, COMPARISONS[:3])
    tab = res.table(top_n=5, names=[f"g{i}" for i in range(dense.shape[1])])
    assert len(tab) == 15
    for c, sub in tab.groupby("comparison"):
        z = res.z[c]
        order = sorted(range(len(z)), key=lambda j: (-z[j], j))[:5]
        assert list(sub["gene"]) == [f"g{j}" for j in order]
    p = res.pvals[0]
    m = len(p)
    o = np.argsort(p)
    want = np.minimum(
        1, np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    )
    np.testing.assert_allclose(res.pvals_adj[0][o], want)
    full = res.table(full=True)
    assert len(full) == 3 * dense.shape[1]
    c, g = full["comparison"].to_numpy(), full["gene"].to_numpy()
    m = dense.shape[1]
    np.testing.assert_array_equal(c, np.repeat(np.arange(3, dtype=np.int32), m))
    np.testing.assert_array_equal(full["rank"], np.tile(np.arange(m, dtype=np.int32), 3))
    for col, attr in (("z", "z"), ("pval", "pvals"), ("pval_adj", "pvals_adj"), ("logfc", "logfc"),
                      ("pct1", "pct1"), ("pct2", "pct2")):  # the attributes are the table's bytes
        assert full[col].to_numpy().tobytes() == getattr(res, attr)[c, g].tobytes(), col


def test_table_by_rank_is_the_transpose():
    """_make(by_rank=True) (rank_genes_groups' layout, a row per rank) writes the same values as the default layout."""
    dense, codes = data(seed=9)
    res = eca_deg.wilcoxon(sp.csr_matrix(dense), codes, COMPARISONS)
    for k in (1, 7, dense.shape[1]):
        a, b = res._make(k, 3), res._make(k, 3, by_rank=True)
        for x, y in zip((a[0][n] for n in sorted(a[0])), (b[0][n] for n in sorted(b[0]))):
            assert y.shape == x.T.shape and np.array_equal(x.T, y)
        for x, y in zip(a[1:], b[1:]):
            assert np.array_equal(x.T, y)


def test_table_ties_and_zeros():
    """Duplicated genes tie in |z| and all-zero genes have z = 0: the table's BH skips both (same result)."""
    dense, codes = data(seed=11)
    dense = np.hstack([dense, dense[:, :6], dense[:, :3], np.zeros((dense.shape[0], 4), dense.dtype)])
    res = eca_deg.wilcoxon(sp.csr_matrix(dense), codes, COMPARISONS)
    assert (res.z == 0).any()
    full = res.table(full=True)
    c, g = full["comparison"].to_numpy(), full["gene"].to_numpy()
    np.testing.assert_allclose(full["pval_adj"], res.pvals_adj[c, g], rtol=1e-12)
    for cc in range(len(COMPARISONS)):  # z descending, equal z (0 and -0 too) by gene
        z = res.z[cc]
        np.testing.assert_array_equal(g[c == cc], np.lexsort((np.arange(len(z)), -z)))
    for k in range(1, dense.shape[1] + 1):  # cuts inside every tie block, the negative ones too
        top = res.table(top_n=k)
        want = full[full["rank"] < k].reset_index(drop=True)
        np.testing.assert_array_equal(top["gene"], want["gene"])
        np.testing.assert_array_equal(top["pval_adj"], want["pval_adj"])
