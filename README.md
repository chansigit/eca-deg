# eca-deg

Wilcoxon rank-sum tests for single-cell clusters: every comparison of a clustering (each group against the rest,
or against a set of reference groups) in one pass over the expression matrix, built for the ECA project.

```python
import eca_deg
res = eca_deg.wilcoxon(X, codes, [(0, None), (1, None), (3, (0, 2))], n_threads=8)
res.z, res.pvals, res.pvals_adj, res.logfc, res.pct1, res.pct2   # comparisons x genes
res.table(top_n=50, names=var_names)                             # long table, genes by z within each comparison
```

- `X`: cells x genes (fewer than 2^30 cells), scipy CSR (indices sorted within each row) or a dense array,
  log-normalized values. The matrix is not copied (float32 or float64 in native byte order; other types are
  converted).
- `codes`: per cell its group 0..k-1, or -1 for a cell that takes part in no test.
- Several groupings in one pass: `codes` as a cells x K array (two clusterings, or one lineage per column) and
  `comparisons` as a list of K lists (or None) return a list of K results, each the same bytes as a call with that
  column alone; the matrix is read once.
- Values are compared as fixed-point levels, `round(100 * x)` (half up; a nonzero value is at least level 1;
  `levels_per_unit` changes the 100): two cells tie when their values agree to two decimals. Ranks then come from
  counting levels instead of sorting.
- The test is the normal approximation of the Mann-Whitney U, tie-corrected (`tie_correct=True`), no continuity
  correction; `pvals_adj` is Benjamini-Hochberg over all genes of a comparison; `logfc` is
  `log2((expm1(mean1) + 1e-9) / (expm1(mean2) + 1e-9))` of the level means (where that overflows, means above
  ~709, the difference of the two logs); `pct1`/`pct2` count nonzero cells. `pvals`, `pvals_adj` and `logfc` come
  from the table's code: the same bytes as `table()`.
- Results do not depend on the number of threads (nor on how many OpenMP grants), on the CPU, or on the GPU.

Speed notes for callers (measured in [docs/experiments.md](https://github.com/chansigit/eca-deg/blob/main/docs/experiments.md)):

- A process whose threads span two or more NUMA domains (a whole two-socket or multi-domain node) runs fastest and
  steadiest under `numactl --interleave=all`: the matrix and the engine's buffers on every domain (Rome, 32
  threads: 0.385 -> 0.343 s; 8 threads: first call 1.49 -> 0.93 s).
- The engine puts its own buffers and the results on 2 MB pages where the kernel has them (each page first touched by
  one thread). The input is the caller's: on Linux kernels before 4.6 numpy does not ask for huge pages, and
  `NUMPY_MADVISE_HUGEPAGE=1` puts the loaded matrix on them too, which the copy reads faster (K562, Sapphire Rapids:
  8 threads 0.50 -> 0.44 s, 64 threads 0.088 -> 0.082 s), and makes a full table of 1 GB about 30 % cheaper,
  counting its release (numpy leaves it off there because compaction was slow on them; a node short of free 2 MB
  blocks falls back to 4 KB pages by itself).

Against illico (Rust, tie correction on, continuity off), one Sapphire Rapids node (Xeon Platinum 8462Y+, 4 x 16
cores), NUMA-pinned, eca-deg 0.1.4 with its top-50 result table, median of three calls:

| Task | 1 thread | 8 threads | 64 threads | memory |
|---|---|---|---|---|
| K562 (310 k cells, 2,058 groups), every group vs the rest | 5.98 s vs 81.8 s | 0.80 s vs 11.3 s | 0.152 s vs 3.45 s | 0.57 GB vs 1.2-9.6 GB |
| K562, every group vs the control | 6.62 s vs 94.9 s | 0.88 s vs 14.3 s | 0.166 s vs 3.13 s | 0.57 GB vs 1.2-1.5 GB |
| One MSP round of TS Fat (80 k cells, 42 k genes, 56 comparisons) | 1.44 s vs 71.1 s | 0.205 s vs 10.8 s | 0.087 s vs 3.52 s | 0.10 GB vs 0.13-1.56 GB |

More: [docs/experiments.md](https://github.com/chansigit/eca-deg/blob/main/docs/experiments.md), every optimization tried, kept or dropped, and why.

## scanpy

`eca_deg.rank_genes_groups` takes `scanpy.tl.rank_genes_groups`'s arguments for the Wilcoxon test and writes the
same `adata.uns["rank_genes_groups"]` (names, scores, pvals, pvals_adj, logfoldchanges, and pts / pts_rest with
`pts=True`), so `sc.get.rank_genes_groups_df` and the `sc.pl.rank_genes_groups_*` plots read it unchanged:

```python
import eca_deg
# sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon")
eca_deg.rank_genes_groups(adata, "leiden", n_threads=8)
```

Arguments: `groupby`, `use_raw`, `groups`, `reference`, `n_genes`, `rankby_abs`, `pts`, `key_added`, `copy`,
`method` (only `"wilcoxon"`), `corr_method` (`"benjamini-hochberg"` or `"bonferroni"`), `tie_correct` (False, as in
scanpy), `layer`; and eca-deg's `n_threads`, `device`, `levels_per_unit`. Cells without a group and groups not
selected are in every "rest", as in scanpy; `adata.uns["log1p"]["base"]` is honoured for the fold changes. On values
with two decimals the numbers are scanpy's; on other values they differ by the two-decimal rounding of the values
(see above). Genes with equal scores are listed by their index (scanpy's order among them is arbitrary).

## C

`libeca_deg.so` carries the engine and a C entry for callers without Python (eca-olap's Rust service):
`eca_deg_wilcoxon` runs one grouping's comparisons and writes each comparison's top `k` rows of the result table, the
same bytes as `wilcoxon(...).table(top_n=k)`; `eca_deg_group_stats` sums chosen genes per group from a CSC matrix;
`eca_deg_version` and `eca_deg_kernel` name the release and the CPU build. Declarations and contract in
[src/eca_deg_capi.h](src/eca_deg_capi.h). The library exports only these, links libstdc++ in and needs libgomp, libm
and libc:

```bash
python tools/build_capi.py <out dir>                              # libeca_deg.so, eca_deg_capi.h, BUILD
ECA_DEG_CAPI_LIB=<out dir>/libeca_deg.so python -m pytest tests/test_capi.py
```

## Install

```bash
pip install eca-deg
```

PyPI and the GitHub releases have wheels for Linux on x86-64 with glibc 2.28 or newer (RHEL 8, Ubuntu 20.04 and later), CPython 3.9
to 3.13, and carry the GPU engine. Elsewhere build from source (below). `tools/build-wheels.sh` builds the release
wheels.

## GPU

`wilcoxon(..., device="gpu")` runs the same tests on an NVIDIA GPU and gives the same bytes as the CPU. `X` may be a
scipy matrix in host memory or a `cupyx.scipy.sparse` CSR matrix already on the GPU (read where it is). The engine
(`eca_deg/_gpu.so`, `src/gpu.cu`) carries the CUDA runtime and needs only the driver: machine code for V100 to
H100 (compute capability 7.0 to 9.0) and PTX for newer GPUs; a CUDA 12 driver. Limits of this version: at most
65,536 genes, fewer than 2^21 cells, and the matrix's levels must fit on the GPU. The engine keeps the device
memory of a call for the next one (its own pool, like cupy's); `eca_deg.release_gpu_memory()` gives it back. The result table is built on the
CPU. K562 (310 k cells, 2,058 groups) every group against the rest with the full table, on one L40S (0.1.4, 8
threads): 0.26-0.32 s from GPU memory, against 1.37-1.55 s for rapids-singlecell's exact Wilcoxon
([docs/experiments.md](https://github.com/chansigit/eca-deg/blob/main/docs/experiments.md)). The GPU engine needs
few CPU threads: on nodes with several NUMA nodes (the L40S nodes measured) `n_threads=8` is as fast as 16 and
steadier.

## Build

The engine (`src/engine.cpp`) is compiled five times (baseline x86-64, AVX2, Zen 2, AVX-512, Zen 4);
`src/dispatch.cpp` picks one at import for the CPU it runs on (Skylake-SP gets the AVX2 build), `ECA_DEG_ARCH=<name>` forces one. All builds use
`-ffp-contract=off` and no fast-math, and give the same bytes. The result table's exp, expm1, log2 and erfc are
FreeBSD msun's (`src/emath.hpp`), not the system's: the system libm differs between machines, so p values and fold
changes would too.

```bash
bash build_gpu.sh        # optional: the GPU engine, eca_deg/_gpu.so (nvcc from CUDA 12.8, -fmad=false)
pip install .            # or: python setup.py build_ext --inplace
python -m pytest tests   # tests/test_gpu.py runs where _gpu.so and a GPU are
```
