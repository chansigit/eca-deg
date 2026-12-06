"""A scanpy-compatible front end: rank_genes_groups(adata, groupby, ...) runs eca-deg's Wilcoxon and writes
adata.uns[key_added] in scanpy's layout, so sc.get.rank_genes_groups_df and the sc.pl.rank_genes_groups_* plots read
it as they read scanpy's own."""

import numpy as np


def rank_genes_groups(
    adata,
    groupby,
    *,
    use_raw=None,
    groups="all",
    reference="rest",
    n_genes=None,
    rankby_abs=False,
    pts=False,
    key_added=None,
    copy=False,
    method=None,
    corr_method="benjamini-hochberg",
    tie_correct=False,
    layer=None,
    n_threads=None,
    device="cpu",
    levels_per_unit=100,
):
    """scanpy.tl.rank_genes_groups(method="wilcoxon") on eca-deg: the same arguments (the ones listed), the same
    adata.uns[key_added or "rank_genes_groups"] (params; names, scores, pvals, pvals_adj, logfoldchanges as
    recarrays with a field per group; pts and pts_rest with pts=True). Returns the AnnData with copy=True, else None.

    The data must be log-normalized and non-negative (as scanpy expects). The values are compared at 1 /
    levels_per_unit (two decimals by default), so scores differ from scanpy's by that rounding; values already on
    that grid give scanpy's ranks. Cells without a group (NaN) and groups not selected are in every "rest", as in
    scanpy. Genes with equal scores are ordered by their index. tie_correct defaults to False, as in scanpy.
    n_threads, device ("cpu" or "gpu") and levels_per_unit are eca-deg's (see eca_deg.wilcoxon)."""
    import pandas as pd

    from . import __version__, wilcoxon

    if method not in (None, "wilcoxon"):
        raise ValueError('method: eca-deg computes the "wilcoxon" test only')
    if corr_method not in ("benjamini-hochberg", "bonferroni"):
        raise ValueError("corr_method must be 'benjamini-hochberg' or 'bonferroni'")
    if use_raw is True and adata.raw is None:
        raise ValueError("Received `use_raw=True`, but `adata.raw` is empty.")
    if use_raw is None:
        use_raw = adata.raw is not None and layer is None
    if layer is not None and use_raw:
        raise ValueError("Cannot specify `layer` and have `use_raw=True`.")
    if copy:
        adata = adata.copy()
    if layer is not None:
        X, var_names = adata.layers[layer], adata.var_names
    elif use_raw:
        X, var_names = adata.raw.X, adata.raw.var_names
    else:
        X, var_names = adata.X, adata.var_names

    cat = pd.Categorical(adata.obs[groupby])
    names = [str(c) for c in cat.categories]
    at = {n: i for i, n in enumerate(names)}
    reference = str(reference)
    if reference != "rest" and reference not in at:
        raise ValueError(f"reference = {reference} needs to be one of groupby = {cat.categories.tolist()}.")
    if isinstance(groups, str) and groups == "all":
        order = list(names)
    elif isinstance(groups, (str, int)):
        raise ValueError("Specify a sequence of groups")
    else:
        order = [str(g) for g in groups]
        if reference != "rest" and reference not in order:
            order.append(reference)
    unknown = [g for g in order if g not in at]
    if unknown:
        raise ValueError(f"groups {unknown} are not in groupby = {cat.categories.tolist()}")
    codes = np.asarray(cat.codes, dtype=np.int32).copy()
    codes[codes < 0] = len(names)  # no group: in every rest
    sizes = np.bincount(codes, minlength=len(names) + 1)
    small = [g for g in order if sizes[at[g]] < 2]
    if small:
        raise ValueError(f"Could not calculate statistics for groups {', '.join(small)} since they only contain one sample.")
    tested = [g for g in order if g != reference]
    if not tested:
        raise ValueError("no group to test against the reference")
    ref = None if reference == "rest" else at[reference]
    r = wilcoxon(X, codes, [(at[g], ref) for g in tested], tie_correct=tie_correct, levels_per_unit=levels_per_unit,
                 n_threads=n_threads, device=device)

    G, C = len(var_names), len(tested)
    k = G if n_genes is None else max(0, min(int(n_genes), G))
    if rankby_abs:  # by |z|, ties by gene index; the values from the attributes (one full table)
        gene = np.argsort(-np.abs(r.z), axis=1, kind="stable")[:, :k]
        take = lambda a: np.take_along_axis(a, gene, axis=1)  # noqa: E731
        scores, p, padj, lfc = take(r.z), take(r.pvals), take(r.pvals_adj), take(r.logfc)
    else:
        t = r.table(top_n=k, full=k == G, n_threads=n_threads)
        col = lambda c: t[c].to_numpy().reshape(C, k)  # noqa: E731
        gene, scores, p, padj, lfc = col("gene"), col("z"), col("pval"), col("pval_adj"), col("logfc")
    if corr_method == "bonferroni":
        padj = np.minimum(p * G, 1.0)
    base = adata.uns.get("log1p", {}).get("base")
    if base is not None:  # scanpy's expm1 in that base
        e = lambda m: np.expm1(np.take_along_axis(m, gene, axis=1).astype(np.float64) * np.log(base))  # noqa: E731
        lfc = np.log2((e(r.mean1) + 1e-9) / (e(r.mean2) + 1e-9))
    gene_names = np.asarray(var_names, dtype=object)

    def rec(a, dtype):
        return np.rec.fromarrays([np.asarray(a[c], dtype=dtype) for c in range(C)], names=tested)

    res = {
        "params": dict(groupby=groupby, reference=reference, method="wilcoxon", use_raw=use_raw, layer=layer,
                       corr_method=corr_method, tie_correct=tie_correct, engine=f"eca-deg {__version__}"),
        "names": rec(gene_names[gene], "O"),
        "scores": rec(scores, "float32"),
        "pvals": rec(p, "float64"),
        "pvals_adj": rec(padj, "float64"),
        "logfoldchanges": rec(lfc, "float32"),
    }
    if pts:
        pct1, pct2 = r.pct1, r.pct2
        frac = {g: pct1[i] for i, g in enumerate(tested)}
        if ref is not None:
            frac[reference] = pct2[0]
        res["pts"] = pd.DataFrame({g: frac[g] for g in order}, index=var_names)
        if ref is None:
            res["pts_rest"] = pd.DataFrame({g: pct2[i] for i, g in enumerate(tested)}, index=var_names)
    adata.uns[key_added or "rank_genes_groups"] = res
    return adata if copy else None
