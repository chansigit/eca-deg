"""eca_deg.rank_genes_groups against scanpy.tl.rank_genes_groups(method="wilcoxon") on values already on the 0.01
grid (so both rank the same values): the same uns layout, the same numbers per gene, scores in descending order."""

import numpy as np
import pytest
import scipy.sparse as sp

sc = pytest.importorskip("scanpy")
ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")

import eca_deg  # noqa: E402

FIELDS = ("names", "scores", "pvals", "pvals_adj", "logfoldchanges")


def make(seed=0, n=600, g=80):
    rng = np.random.default_rng(seed)
    groups = rng.choice(list("abcd"), n)
    lam = rng.gamma(0.4, 1.0, g)[None, :].repeat(n, 0)
    for i, k in enumerate("abcd"):  # markers
        lam[groups == k, 5 * i : 5 * i + 5] *= 6
    counts = rng.poisson(lam).astype(np.float64)
    x = np.log1p(counts / np.maximum(counts.sum(1, keepdims=True), 1) * 1e3)
    x = np.round(x, 2).astype(np.float32)
    labels = pd.Categorical(groups, categories=list("abcd"))
    labels[rng.choice(n, 20, replace=False)] = np.nan  # no group: in every rest
    a = ad.AnnData(sp.csr_matrix(x), obs=pd.DataFrame({"g": labels}, index=[f"c{i}" for i in range(n)]))
    a.var_names = [f"gene{j}" for j in range(g)]
    return a


def per_gene(res, group):
    return {res["names"][group][i]: tuple(res[f][group][i] for f in FIELDS[1:]) for i in range(len(res["names"]))}


def same(ours, theirs, groups):
    assert ours["names"].dtype.names == theirs["names"].dtype.names == tuple(groups)
    for f in FIELDS:
        assert ours[f].dtype == theirs[f].dtype, f
    for k in groups:
        s = ours["scores"][k]
        assert np.all(s[:-1] >= s[1:])
        o, t = per_gene(ours, k), per_gene(theirs, k)
        assert o.keys() == t.keys()
        genes = sorted(o)
        o, t = np.array([o[x] for x in genes]), np.array([t[x] for x in genes])
        np.testing.assert_allclose(o[:, 0], t[:, 0], rtol=1e-5, atol=1e-5)  # scores (float32)
        np.testing.assert_allclose(o[:, 1:3], t[:, 1:3], rtol=1e-6, atol=1e-300)  # pvals, pvals_adj
        np.testing.assert_allclose(o[:, 3], t[:, 3], rtol=1e-4, atol=1e-4)  # logfoldchanges


@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("corr", ["benjamini-hochberg", "bonferroni"])
def test_rest_like_scanpy(tie, corr):
    a, b = make(), make()
    sc.tl.rank_genes_groups(a, "g", method="wilcoxon", pts=True, tie_correct=tie, corr_method=corr)
    eca_deg.rank_genes_groups(b, "g", pts=True, tie_correct=tie, corr_method=corr, n_threads=2)
    same(b.uns["rank_genes_groups"], a.uns["rank_genes_groups"], list("abcd"))
    for k in ("pts", "pts_rest"):
        pd.testing.assert_frame_equal(b.uns["rank_genes_groups"][k], a.uns["rank_genes_groups"][k], check_dtype=False)
    p = b.uns["rank_genes_groups"]["params"]
    assert {k: p[k] for k in a.uns["rank_genes_groups"]["params"]} == a.uns["rank_genes_groups"]["params"]
    df = sc.get.rank_genes_groups_df(b, None)
    assert len(df) == 4 * b.n_vars and {"pct_nz_group", "pct_nz_reference"} <= set(df.columns)


def test_reference_group_subset_and_n_genes():
    a, b = make(1), make(1)
    kw = dict(groups=["a", "c"], reference="b", pts=True)
    sc.tl.rank_genes_groups(a, "g", method="wilcoxon", **kw)
    eca_deg.rank_genes_groups(b, "g", **kw)
    same(b.uns["rank_genes_groups"], a.uns["rank_genes_groups"], ["a", "c"])
    pd.testing.assert_frame_equal(b.uns["rank_genes_groups"]["pts"], a.uns["rank_genes_groups"]["pts"], check_dtype=False)
    assert "pts_rest" not in b.uns["rank_genes_groups"]
    eca_deg.rank_genes_groups(b, "g", groups=["d", "a"], n_genes=7, key_added="top")
    t, full = b.uns["top"], make(1)
    eca_deg.rank_genes_groups(full, "g", groups=["d", "a"])
    assert t["names"].dtype.names == ("d", "a") and len(t["names"]) == 7
    for k in ("d", "a"):
        np.testing.assert_array_equal(t["scores"][k], full.uns["rank_genes_groups"]["scores"][k][:7])


def test_rankby_abs_log1p_base_layer_raw_copy():
    a, b = make(2), make(2)
    for x in (a, b):
        x.uns["log1p"] = {"base": 2}
        x.layers["L"] = x.X.toarray()
        x.raw = x.copy()
        x.X = sp.csr_matrix(x.X.shape, dtype=np.float32)  # X empty: the raw (default) or the layer is used
    sc.tl.rank_genes_groups(a, "g", method="wilcoxon", rankby_abs=True)
    c = eca_deg.rank_genes_groups(b, "g", rankby_abs=True, copy=True)
    assert "rank_genes_groups" not in b.uns
    ours, theirs = c.uns["rank_genes_groups"], a.uns["rank_genes_groups"]
    for k in "abcd":
        s = np.abs(ours["scores"][k])
        assert np.all(s[:-1] >= s[1:])
        o, t = per_gene(ours, k), per_gene(theirs, k)
        for gene in o:
            np.testing.assert_allclose(o[gene], t[gene], rtol=1e-4, atol=1e-5)
    eca_deg.rank_genes_groups(b, "g", layer="L", use_raw=False, key_added="L")
    sc.tl.rank_genes_groups(a, "g", method="wilcoxon", layer="L", use_raw=False, key_added="L")
    same(b.uns["L"], a.uns["L"], list("abcd"))


def test_errors_like_scanpy():
    a = make(3)
    a.obs["g"] = a.obs["g"].cat.add_categories(["solo"])
    a.obs.loc[a.obs_names[0], "g"] = "solo"
    with pytest.raises(ValueError, match="only contain one sample"):
        eca_deg.rank_genes_groups(a, "g")
    with pytest.raises(ValueError, match="Specify a sequence"):
        eca_deg.rank_genes_groups(a, "g", groups="a")
    with pytest.raises(ValueError, match="needs to be one of"):
        eca_deg.rank_genes_groups(a, "g", groups=["a"], reference="zz")
    with pytest.raises(ValueError, match="adata.raw"):
        eca_deg.rank_genes_groups(a, "g", groups=["a"], use_raw=True)
    with pytest.raises(ValueError, match="wilcoxon"):
        eca_deg.rank_genes_groups(a, "g", groups=["a"], method="t-test")
