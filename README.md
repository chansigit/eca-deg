# eca-deg

Wilcoxon rank-sum tests for single-cell clusters: every comparison of a clustering (each group against the rest,
or against a set of reference groups) in one pass over the expression matrix, built for the ECA project.

```python
import eca_deg
res = eca_deg.wilcoxon(X, codes, [(0, None), (1, None), (3, (0, 2))], n_threads=8)
res.z, res.pvals, res.pvals_adj, res.logfc, res.pct1, res.pct2   # comparisons x genes
res.table(top_n=50, names=var_names)                             # long table, genes by z within each comparison
```

- `X`: cells x genes, scipy CSR (indices sorted within each row) or a dense array, log-normalized values. The
  matrix is not copied.
- `codes`: per cell its group 0..k-1, or -1 for a cell that takes part in no test.
- Several groupings in one pass: `codes` as a cells x K array (two clusterings, or one lineage per column) and
  `comparisons` as a list of K lists (or None) return a list of K results, each the same bytes as a call with that
  column alone; the matrix is read once.
- Values are compared as fixed-point levels, `round(100 * x)` (half up; a nonzero value is at least level 1;
  `levels_per_unit` changes the 100): two cells tie when their values agree to two decimals. Ranks then come from
  counting levels instead of sorting.
- The test is the normal approximation of the Mann-Whitney U, tie-corrected (`tie_correct=True`), no continuity
  correction; `pvals_adj` is Benjamini-Hochberg over all genes of a comparison; `logfc` is
  `log2((expm1(mean1) + 1e-9) / (expm1(mean2) + 1e-9))` of the level means; `pct1`/`pct2` count nonzero cells.
- Results do not depend on the number of threads or on the CPU.

Speed notes for callers (measured in docs/experiments.md):

- A process whose threads span two or more NUMA domains (a whole two-socket or multi-domain node) runs fastest and
  steadiest under `numactl --interleave=all`: the matrix and the engine's buffers on every domain (Rome, 32
  threads: 0.385 -> 0.343 s; 8 threads: first call 1.49 -> 0.93 s).
- On Linux kernels before 4.6 numpy does not ask for huge pages; `NUMPY_MADVISE_HUGEPAGE=1` makes a full table of
  1 GB about 30 % cheaper, counting its release (numpy leaves it off there because compaction was slow on them).

More: [docs/experiments.md](docs/experiments.md), every optimization tried, kept or dropped, and why.

## Install

```bash
pip install eca-deg -f https://github.com/chansigit/eca-deg/releases/expanded_assets/v0.1.0
```

The release has wheels for Linux on x86-64 with glibc 2.28 or newer (RHEL 8, Ubuntu 20.04 and later), CPython 3.9
to 3.13. Elsewhere build from source (below). `tools/build-wheels.sh` builds the release wheels.

## Build

The engine (`src/engine.cpp`) is compiled five times (baseline x86-64, AVX2, Zen 2, AVX-512, Zen 4);
`src/dispatch.cpp` picks one at import for the CPU it runs on (Skylake-SP gets the AVX2 build), `ECA_DEG_ARCH=<name>` forces one. All builds use
`-ffp-contract=off` and no fast-math, and give the same bytes. The result table's exp, expm1, log2 and erfc are
FreeBSD msun's (`src/emath.hpp`), not the system's: the system libm differs between machines, so p values and fold
changes would too.

```bash
pip install .            # or: python setup.py build_ext --inplace
python -m pytest tests
```
