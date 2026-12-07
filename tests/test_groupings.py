"""Several groupings in one call: each Result has the bytes of a call with that column alone."""

import os

import numpy as np
import pytest
import scipy.sparse as sp
from test_wilcoxon import COMPARISONS, data, outputs

import eca_deg


def groupings(n=900, g=60, seed=5):
    dense, c0 = data(n=n, g=g, seed=seed, density=0.5)
    rng = np.random.default_rng(seed + 1)
    c1 = rng.integers(-1, 7, n)  # another clustering, its own excluded cells
    c2 = np.where(np.isin(c0, (0, 1)), rng.integers(0, 3, n), -1)  # a lineage: groups 0 and 1 reclustered
    c3 = np.where(c0 == 3, rng.integers(0, 2, n), -1)  # a second lineage, disjoint from the first
    cols = np.stack([c0, c1, c2, c3], axis=1)
    comps = [COMPARISONS, None, [(0, None), (1, [2]), (2, (0, 1)), (1, None)], [(1, 0), (0, None)]]
    return dense, cols, comps


@pytest.mark.parametrize("mode", ["0", "1", "2"])
@pytest.mark.parametrize("tie", [True, False])
def test_each_grouping_has_the_bytes_of_its_own_call(mode, tie):
    dense, cols, comps = groupings()
    X = sp.csr_matrix(dense)
    os.environ["ECA_DEG_MODE"] = mode
    try:
        alone = [eca_deg.wilcoxon(X, cols[:, k], comps[k], tie_correct=tie, n_threads=1) for k in range(cols.shape[1])]
        for threads, block in ((1, 1 << 24), (3, 700)):
            got = eca_deg.wilcoxon(X, cols, comps, tie_correct=tie, n_threads=threads, block_entries=block)
            assert len(got) == cols.shape[1]
            for a, b in zip(got, alone):
                assert outputs(a) == outputs(b)
                assert np.array_equal(a.n1, b.n1) and np.array_equal(a.n2, b.n2)
    finally:
        del os.environ["ECA_DEG_MODE"]
    for a, b in zip(eca_deg.wilcoxon(dense, cols, comps, tie_correct=tie), alone):
        assert outputs(a) == outputs(b)


def test_tables_defaults_and_errors():
    dense, cols, comps = groupings(seed=9)
    X = sp.csr_matrix(dense)
    got = eca_deg.wilcoxon(X, cols, [None, None, comps[2], None])
    for k, res in enumerate(got):
        alone = eca_deg.wilcoxon(X, cols[:, k], None if k != 2 else comps[2])
        assert res.comparisons == alone.comparisons
        assert res.table(top_n=7).equals(alone.table(top_n=7))
        assert res.table(full=True).equals(alone.table(full=True))
    one = eca_deg.wilcoxon(X, cols[:, :1])  # a single column as a 2-D array: a list of one
    assert isinstance(one, list) and outputs(one[0]) == outputs(eca_deg.wilcoxon(X, cols[:, 0]))
    with pytest.raises(ValueError, match="one list per grouping"):
        eca_deg.wilcoxon(X, cols, [None])
    with pytest.raises(ValueError, match="grouping 2, comparison 0: group 5 has no cells"):
        eca_deg.wilcoxon(X, cols, [None, None, [(5, None)], None])
