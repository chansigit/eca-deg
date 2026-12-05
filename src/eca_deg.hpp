// eca-deg: Wilcoxon rank-sum tests for every comparison of a clustering in one pass over the matrix.
// Expression values become fixed-point levels (round(levels_per_unit * x), a nonzero value at least level 1), so
// each gene's ranks come from counting levels instead of sorting.
#pragma once
#include <cstdint>

namespace ed {

// Cells x genes. CSR (indices sorted within each row) or dense row-major; float32 or float64 values.
struct Matrix {
    int64_t n_rows = 0, n_cols = 0;
    bool dense = false, f64 = false, idx64 = false;
    const void* data = nullptr;
    const void* indices = nullptr;    // CSR: int32 or int64
    const int64_t* indptr = nullptr;  // CSR: n_rows + 1
    int64_t ld = 0;                   // dense: elements from one row to the next
    bool on_device = false;           // GPU engine: data and indices on the device (CSR), indptr on the host
};

struct Tests {
    const int32_t* codes = nullptr;  // per row: its group 0..n_groups-1, or -1 = not in any test
    int32_t n_groups = 0;            // every group has at least one row
    int32_t n_comp = 0;
    // Groupings (several clusterings, or one lineage each) share one pass over the matrix. Rows are ordered by their
    // group: the distinct combination of their clusters (one grouping: its cluster), so a cluster is a set of groups.
    int32_t n_clusters = 0;
    const int64_t* cl_ptr = nullptr;  // [n_clusters + 1] into the ranges of cl_run
    const int32_t* cl_run = nullptr;  // the groups of each cluster: ranges [cl_run[2m], cl_run[2m + 1]) of groups
    int32_t n_groupings = 0;
    const int64_t* gr_ptr = nullptr;       // [n_groupings + 1]: grouping k's clusters are gr_ptr[k]..gr_ptr[k + 1]
    const int64_t* gr_rest_ptr = nullptr;  // [n_groupings + 1] into rest
    const int64_t* gr_job_ptr = nullptr;   // [n_groupings + 1]: grouping k's jobs
    const int32_t* target = nullptr;       // [n_comp] the tested cluster of each comparison
    const int32_t* rest = nullptr;  // comparisons against every other row of their grouping, grouping by grouping
    const int64_t* job_ref_ptr = nullptr;  // comparisons against a set of clusters, one job per distinct set
    const int32_t* job_ref = nullptr;      // the clusters of each set
    const int64_t* job_cmp_ptr = nullptr;
    const int32_t* job_cmp = nullptr;  // the comparisons of each set
    bool tie_correct = true;
    double levels_per_unit = 100.0;
    int n_threads = 1;
    int64_t block_entries = int64_t(1) << 24;
    bool profile = false;  // phase times to stderr
    int mode = 0;          // per gene: 0 the cheaper way, 1 walk the entries, 2 count per group (tests)
    // Tuning (benchmarks): 0 = the value tuned for this build (ED_PF, ED_PL, COUNT_WEIGHT in engine.cpp)
    int prefetch_rows = 0, prefetch_lines = 0, count_weight = 0;
    bool keep_device = false;  // GPU engine: hand its copies of the results to the caller (Out::device)
};

// Results, gene-major: element [gene * n_comp + comparison].
struct Out {
    double* z = nullptr;
    int32_t* nz1 = nullptr;  // nonzero cells in the tested group
    int32_t* nz2 = nullptr;  // nonzero cells in the reference
    float* mean1 = nullptr;  // mean of the levels / levels_per_unit
    float* mean2 = nullptr;
    void* device[5] = {};  // GPU engine with keep_device: z, nz1, nz2, mean1, mean2 on the device (free: gpu_free)
};

// Error bits a kernel returns.
enum : int { E_UNSORTED = 1, E_INDEX = 2, E_NEGATIVE = 4, E_RANGE = 8, E_MEMORY = 16, E_GPU = 32 };
constexpr int MAX_LEVEL = 65535;

struct TableIn {  // the engine's results (gene-major: [gene * ld + comparison]) and group sizes
    const double* z;
    const int32_t *nz1, *nz2;
    const float *mean1, *mean2;
    const int64_t *n1, *n2;  // [n_comp]
    int64_t n_genes, n_comp, k;
    int64_t ld;  // elements from one gene to the next (n_comp, or more for a slice of a wider result)
    int n_threads;
    bool on_device = false;  // GPU table: z, nz1, nz2, mean1 and mean2 on the device (n1, n2 on the host)
};
struct TableOut {  // [n_comp][k]
    int32_t* gene;
    double *z, *p, *padj, *logfc, *pct1, *pct2;
};
void table(const TableIn&, const TableOut&);
// out[g] = log2((expm1(a[g]) + 1e-9) / (expm1(b[g]) + 1e-9)) in the CPU build dispatch.cpp picks (src/vmath.cpp)
using LogfcFn = void (*)(const float* a, const float* b, double* out, int64_t n);
LogfcFn logfc_fn();

using RunFn = int (*)(const Matrix&, const Tests&, const Out&);
const char* kernel_name();
void run(const Matrix&, const Tests&, const Out&);  // throws std::invalid_argument / std::bad_alloc
// The GPU engine (src/gpu.cu) from the shared library at lib_path: same results; also std::runtime_error.
void run_gpu(const char* lib_path, const Matrix&, const Tests&, const Out&);
// The result table on the GPU, the same bytes as table(); and the release of Out::device arrays.
void table_gpu(const char* lib_path, const TableIn&, const TableOut&);
void gpu_free(const char* lib_path, void* p);

}  // namespace ed
