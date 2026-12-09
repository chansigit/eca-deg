/* eca-deg's C entry, for callers without Python (eca-olap's Rust service). It lives in libeca_deg.so
 * (tools/build_capi.py): the engine and the table code of the Python package, with no Python inside.
 *
 * Every function only reads its inputs, keeps nothing once it has returned, and may be called from several threads at
 * once. Results do not depend on n_threads, nor on the CPU.
 *
 * A function that can fail returns 0, or one of the codes below with a message in err (NUL-terminated, at most
 * errlen bytes; err may be NULL). After a failure the outputs hold nothing to use. */
#ifndef ECA_DEG_CAPI_H
#define ECA_DEG_CAPI_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#define ECA_DEG_API __attribute__((visibility("default")))

#define ECA_DEG_EINVAL 1 /* an argument is wrong: err says which */
#define ECA_DEG_ENOMEM 2
#define ECA_DEG_EOTHER 3

/* The release ("0.1.5"). A build that is not a release's tag names its commit ("0.1.4+g1234567"), and says so when
 * the source tree had uncommitted changes ("0.1.4+g1234567.dirty"). */
ECA_DEG_API const char* eca_deg_version(void);

/* The CPU build this machine runs ("sse2", "avx2", "znver2", "avx512", "znver4"): for logs, results do not depend on it. */
ECA_DEG_API const char* eca_deg_kernel(void);

/* Wilcoxon rank-sum tests of groups of cells for every gene, and each comparison's result table: the bytes of the
 * Python API's eca_deg.wilcoxon(X, codes, comparisons, tie_correct=, levels_per_unit=).table(top_n=k) for one grouping
 * (tests/test_capi.py). README.md describes the test, the levels and the table's columns.
 *
 * The matrix: cells x genes in CSR, n_rows < 2^30, column indices sorted within each row, values non-negative.
 *   indptr   [n_rows + 1], from 0, never decreasing; nnz is the length of indices and data
 *   indices  int32, or int64 with idx64 != 0
 *   data     float32, or float64 with f64 != 0
 * The groups:
 *   codes    [n_rows] each row's group 0..n_groups-1, or -1 for a row that is in no test (neither group nor
 *            reference: a view of some of the rows needs no copy of the matrix)
 * The comparisons: n_comp of them, comparison i tests group target[i] against
 *   - the groups ref[ref_ptr[i] .. ref_ptr[i + 1]), pooled; or
 *   - every other row that has a group ("the rest") where that range is empty, or for every comparison when ref_ptr
 *     is NULL.
 *   A target without rows is an error, as is a reference without rows or one that holds its target; a reference group
 *   without rows (or a number that is no group) counts for nothing.
 * tie_correct, levels_per_unit: as in the Python API (its defaults: 1 and 100.0). 1 <= n_threads <= 65536.
 *
 * Outputs, each [n_comp * k], comparison i in [i * k, (i + 1) * k): its first k genes by z, highest first, equal z by
 * gene index; 0 <= k <= n_cols, k = n_cols for every gene.
 *   gene      the gene's column
 *   z         the test's statistic
 *   pval      two-sided, normal approximation
 *   pval_adj  Benjamini-Hochberg over all n_cols genes of the comparison, whatever k
 *   logfc     log2((expm1(mean1) + 1e-9) / (expm1(mean2) + 1e-9))
 *   pct1/2    the fraction of the tested group's / the reference's rows with a nonzero value
 * n1, n2 (each [n_comp], or NULL): the rows of the tested group and of the reference. */
ECA_DEG_API int eca_deg_wilcoxon(
    int64_t n_rows, int64_t n_cols, int64_t nnz, const int64_t* indptr, const void* indices, int idx64, const void* data, int f64,
    const int32_t* codes, int32_t n_groups,
    int32_t n_comp, const int32_t* target, const int64_t* ref_ptr, const int32_t* ref,
    int tie_correct, double levels_per_unit, int n_threads,
    int64_t k, int32_t* gene, double* z, double* pval, double* pval_adj, double* logfc, double* pct1, double* pct2,
    int64_t* n1, int64_t* n2,
    char* err, int errlen);

/* Per-group sums of chosen genes, from the matrix in CSC (genes x cells: a gene's entries are adjacent).
 *   indptr [n_cols + 1], indices (rows, int32), data (float32): the whole CSC matrix; indptr from 0, never
 *          decreasing, indices and data hold indptr[n_cols] entries, a row at most once within a gene
 *   cols   [n_sel] the genes wanted (a gene may repeat)
 *   group  [n_rows] each row's group 0..n_groups-1, or negative for a row that is not counted
 * Outputs, each [n_sel * n_groups], gene cols[c] and group g at [c * n_groups + g]; the function writes all of them.
 *   sum    the sum of the group's values of the gene, in float64, added in the order the CSC stores them
 *   npos   how many of them are > 0
 * 1 <= n_threads <= 65536; each gene is summed by one thread, so the sums are the same bytes for any number. */
ECA_DEG_API int eca_deg_group_stats(
    int64_t n_rows, int64_t n_cols, const int64_t* indptr, const int32_t* indices, const float* data,
    const int32_t* cols, int64_t n_sel, const int32_t* group, int32_t n_groups, int n_threads,
    double* sum, int64_t* npos,
    char* err, int errlen);

#ifdef __cplusplus
}
#endif
#endif
