"""The GPU engine gives the CPU engine's bytes. Skipped without eca_deg/_gpu.so or a GPU."""

import os

import numpy as np
import pytest
import scipy.sparse as sp

import eca_deg
from test_groupings import groupings
from test_wilcoxon import COMPARISONS, data, outputs


def _gpu_ok():
    if not os.path.exists(os.path.join(os.path.dirname(eca_deg.__file__), "_gpu.so")):
        return "no _gpu.so"
    try:
        eca_deg.wilcoxon(
            np.ones((4, 2), np.float32), np.array([0, 1, 0, 1]), device="gpu"
        )
    except RuntimeError as e:
        return str(e)
    return None


SKIP = _gpu_ok()
pytestmark = pytest.mark.skipif(
    SKIP is not None, reason=f"GPU engine not runnable: {SKIP}"
)


def same(X, codes, comps, **kw):
    cpu = eca_deg.wilcoxon(X, codes, comps, n_threads=3, **kw)
    gpu = eca_deg.wilcoxon(X, codes, comps, n_threads=3, device="gpu", **kw)
    for a, b in zip(
        cpu if isinstance(cpu, list) else [cpu], gpu if isinstance(gpu, list) else [gpu]
    ):
        assert outputs(a) == outputs(b)


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("lpu", [100, 7])
def test_one_grouping(tie, lpu):
    dense, codes = data(n=900, g=60, seed=5)
    X = sp.csr_matrix(dense)
    same(X, codes, COMPARISONS, tie_correct=tie, levels_per_unit=lpu)
    same(X, codes, None, tie_correct=tie, levels_per_unit=lpu)
    same(dense, codes, COMPARISONS, tie_correct=tie, levels_per_unit=lpu)


def test_small_groups_stored_zeros_and_types():
    dense, codes = data(seed=3)
    codes[:] = np.where(codes == 4, 0, codes)
    codes[5], codes[9], codes[11] = 4, 5, 5
    X = sp.csr_matrix(dense)
    X.data[::7] = 0
    cmp = [(4, None), (5, None), (4, 5), (5, (0, 1)), (0, None)]
    same(X, codes, cmp)
    X64 = sp.csr_matrix(
        (X.data.astype(np.float64), X.indices.astype(np.int64), X.indptr), shape=X.shape
    )
    same(X64, codes, cmp)


@pytest.mark.parametrize("tie", [True, False])
def test_several_groupings(tie):
    dense, cols, comps = groupings()
    same(sp.csr_matrix(dense), cols, comps, tie_correct=tie)


def test_wide_levels_use_global_scratch():
    rng = np.random.default_rng(1)
    dense = (rng.random((500, 30)) < 0.4) * rng.uniform(
        0, 600, (500, 30)
    )  # up to level 60,000
    codes = rng.integers(0, 4, 500)
    same(
        sp.csr_matrix(dense.astype(np.float32)), codes, [(0, None), (1, 2), (3, (0, 1))]
    )


def test_errors_as_on_the_cpu():
    codes = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError, match="too large"):
        eca_deg.wilcoxon(
            np.array([[0, 1], [700, 0], [1, 1], [2, 2]], np.float32),
            codes,
            device="gpu",
        )
    with pytest.raises(ValueError, match="non-negative"):
        eca_deg.wilcoxon(
            np.array([[0, np.nan], [1, 0], [1, 1], [2, 2]], np.float32),
            codes,
            device="gpu",
        )
    X = sp.csr_matrix(np.array([[1, 2], [3, 0], [0, 4], [5, 6]], np.float32))
    X.indices[:2] = X.indices[1::-1]
    X.has_sorted_indices = False
    with pytest.raises(ValueError, match="sorted"):
        eca_deg.wilcoxon(X, codes, device="gpu")
    for bad, match in ((-1.0, "non-negative"), (np.nan, "non-negative"), (700.0, "too large")):
        X = sp.csr_matrix(np.array([[1, 2], [3, 0], [0, 4], [5, 6]], np.float32))
        X.data[3] = bad  # sparse rows take the unchecked packing; the exact checks name the error
        with pytest.raises(ValueError, match=match):
            eca_deg.wilcoxon(X, codes, device="gpu")
    X = sp.csr_matrix(np.array([[1, 2], [3, 0], [0, 4], [5, 6]], np.float32))
    X.indices[-1] = 5
    with pytest.raises(ValueError, match="out of range"):
        eca_deg.wilcoxon(X, codes, device="gpu")


def test_matrix_on_the_gpu():
    cp = pytest.importorskip("cupy")
    cpsp = pytest.importorskip("cupyx.scipy.sparse")
    dense, codes = data()
    X = sp.csr_matrix(dense)
    want = outputs(eca_deg.wilcoxon(X, codes, COMPARISONS, n_threads=3))
    for dt in (np.float32, np.float64):
        D = cpsp.csr_matrix(X.astype(dt))
        assert outputs(eca_deg.wilcoxon(D, codes, COMPARISONS, n_threads=3, device="gpu")) == want
    with pytest.raises(ValueError, match="use device"):
        eca_deg.wilcoxon(cpsp.csr_matrix(X), codes)
    codes = np.array([0, 1, 0, 1])
    base = np.array([[1, 2], [3, 0], [0, 4], [5, 6]], np.float32)
    for bad, match in ((-1.0, "non-negative"), (np.nan, "non-negative"), (700.0, "too large")):
        X = sp.csr_matrix(base)
        X.data[3] = bad
        with pytest.raises(ValueError, match=match):
            eca_deg.wilcoxon(cpsp.csr_matrix(X), codes, device="gpu")
    X = sp.csr_matrix(base)
    X.indices[:2] = X.indices[1::-1]
    D = cpsp.csr_matrix((cp.asarray(X.data), cp.asarray(X.indices), cp.asarray(X.indptr)), shape=X.shape)
    with pytest.raises(ValueError, match="sorted"):
        eca_deg.wilcoxon(D, codes, device="gpu")


def test_table_on_the_gpu(monkeypatch):
    def check(res, **kw):
        a, b = res.table(device="cpu", **kw), res.table(**kw)  # a GPU result's table: on the GPU by default
        for col in a.columns:
            assert a[col].to_numpy().tobytes() == b[col].to_numpy().tobytes(), (kw, col)

    dense, codes = data(seed=11)  # ties in |z| (repeated genes) and z = 0 (genes without expression)
    dense = np.hstack([dense, dense[:, :6], dense[:, :3], np.zeros((dense.shape[0], 4), dense.dtype)])
    res = eca_deg.wilcoxon(sp.csr_matrix(dense), codes, COMPARISONS, device="gpu")
    for kw in (dict(full=True), dict(top_n=1), dict(top_n=7), dict(top_n=dense.shape[1] - 1)):
        check(res, **kw)
    monkeypatch.setenv("ECA_DEG_TABLE_BATCH", "2")  # several batches of comparisons
    check(res, full=True)
    check(res, top_n=5)
    dense, cols, comps = groupings()
    for r in eca_deg.wilcoxon(sp.csr_matrix(dense), cols, comps, device="gpu"):  # column slices of one result
        check(r, full=True)
    with pytest.raises(ValueError, match="no copy on the GPU"):
        eca_deg.wilcoxon(sp.csr_matrix(dense), cols[:, 0], COMPARISONS).table(device="gpu")
