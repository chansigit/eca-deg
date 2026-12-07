"""The Python boundary and the engines' edges (independent review of 66afeb5): every case gives the bytes of the plain
call or a clear error."""

import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp
from test_wilcoxon import COMPARISONS, data, outputs

import eca_deg

w = eca_deg.wilcoxon


def test_fewer_threads_than_asked():
    """OpenMP may give fewer threads than n_threads (here OMP_THREAD_LIMIT=1): every chunk of rows is still done."""
    code = (
        "import numpy as np, scipy.sparse as sp, eca_deg\n"
        "from test_wilcoxon import COMPARISONS, data, outputs\n"
        "d, c = data(n=900, g=60, seed=5)\n"
        "for X in (sp.csr_matrix(d), d):\n"
        "    a = outputs(eca_deg.wilcoxon(X, c, COMPARISONS, n_threads=1))\n"
        "    b = outputs(eca_deg.wilcoxon(X, c, COMPARISONS, n_threads=4))\n"
        "    assert a == b\n"
        "    r = eca_deg.wilcoxon(X, c, COMPARISONS, n_threads=4)\n"
        "    assert r.table(full=True, n_threads=4).equals(r.table(full=True, n_threads=1))\n"
    )
    env = dict(os.environ, OMP_THREAD_LIMIT="1", OMP_DYNAMIC="TRUE", PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, "-c", code], env=env, check=True, cwd=os.path.dirname(__file__))


def test_attributes_are_the_tables_bytes_far_in_the_tail():
    c = np.repeat([0, 1], 723)  # complete separation: |z| = sqrt(1445), p a subnormal double
    r = w(c[:, None].astype(float), c, [(1, 0)], n_threads=1)
    t = r.table(full=True, n_threads=1)
    assert r.pvals.item() == t.pval.iloc[0] > 0
    assert r.pvals_adj.item() == t.pval_adj.iloc[0]


def test_dense_views_and_types():
    dense, codes = data(n=300, g=20, seed=2)
    base = outputs(w(dense, codes, COMPARISONS))
    rec = np.zeros(dense.shape[0], dtype=[("x", "f4", (dense.shape[1],)), ("pad", "u1")])
    rec["x"] = dense
    assert rec["x"].strides[0] % 4  # rows not a whole number of elements apart
    assert outputs(w(rec["x"], codes, COMPARISONS)) == base
    assert outputs(w(dense.astype(">f4"), codes, COMPARISONS)) == base
    d64 = dense.astype(np.float64)
    assert outputs(w(d64.astype(">f8"), codes, COMPARISONS)) == outputs(w(d64, codes, COMPARISONS))
    x = np.array([[0.015], [0.0]])  # float64 is not narrowed: 0.015 * 100 stays at level 2 (float32: 1)
    one = [(0, 1)]
    assert w(x.astype(">f8"), [0, 1], one).mean1.item() == w(x, [0, 1], one).mean1.item() == np.float32(0.02)
    with pytest.raises(ValueError, match="real"):
        w(dense.astype(np.complex64), codes)


def test_bad_csr():
    X = sp.eye(2, format="csr", dtype=np.float32)
    X.data = X.data[:1]  # indptr reaches past the values
    with pytest.raises(ValueError, match="indptr"):
        w(X, [0, 1])
    X = sp.eye(3, format="csr", dtype=np.float32)
    X.indptr = np.array([0, 2, 1, 3], X.indptr.dtype)  # falls
    with pytest.raises(ValueError, match="indptr"):
        w(X, [0, 1, 0])


def test_arguments():
    x, c = [[0.0], [1.0]], [0, 1]
    for lpu in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="levels_per_unit"):
            w(x, c, levels_per_unit=lpu)
    with pytest.raises(TypeError):  # 0.9 is not group 0
        w(x, c, [(0.9, 1)])
    with pytest.raises(TypeError):
        w(x, c, [(0, [1.5])])
    with pytest.raises(ValueError, match="no grouping"):
        w(x, np.zeros((2, 0), np.int64))
    with pytest.raises(ValueError, match="block_entries"):
        w(x, c, block_entries=0)
    dense, codes = data(n=300, g=20, seed=2)
    codes[codes < 0] = 0
    assert outputs(w(dense, codes.astype(np.uint64), COMPARISONS)) == outputs(w(dense, codes, COMPARISONS))


def test_a_grouping_of_only_excluded_cells():
    dense, codes = data(n=300, g=20, seed=2)
    two = np.stack([codes, np.full_like(codes, -1)], axis=1)
    a, b = w(dense, two)
    assert outputs(a) == outputs(w(dense, codes)) and b.comparisons == []


def test_references_the_cache_does_not_change():
    """A reference of 0-d integer arrays works (cupy's tuple(array) gives those); a float in a reference is an error
    even after an equal reference of ints (the per-call reference cache must not let it through)."""
    dense, codes = data(n=300, g=20, seed=3)
    plain = outputs(w(dense, codes, [(1, (0, 3))]))
    assert outputs(w(dense, codes, [(1, (np.array(0), np.array(3)))])) == plain
    with pytest.raises(TypeError):
        w(dense, codes, [(2, (0, 3)), (1, (0.0, 3.0))])


def test_logfc_where_expm1_overflows():
    """Counts at levels_per_unit 1 can have means above 709: the log fold change is still finite (0 for equal)."""
    r = w(np.array([[800.0], [800.0], [3.0], [0.0]]), [0, 1, 2, 2], [(0, 1), (0, 2), (2, 0)], levels_per_unit=1)
    lf = r.logfc[:, 0]
    assert lf[0] == 0 and np.isfinite(lf).all() and lf[1] > 1000 and lf[2] == -lf[1]
    assert np.isfinite(r.table(full=True).logfc).all()
