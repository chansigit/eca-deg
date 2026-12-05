# distutils: language = c++
# cython: language_level=3
"""Bindings of the C++ engine. Arguments are addresses of arrays that eca_deg/__init__.py has checked and keeps alive."""
from libc.stdint cimport int32_t, int64_t
from libcpp cimport bool as cbool

cdef extern from "eca_deg.hpp" namespace "ed" nogil:
    cdef cppclass Matrix:
        int64_t n_rows, n_cols
        cbool dense, f64, idx64
        const void* data
        const void* indices
        const int64_t* indptr
        int64_t ld
        cbool on_device

    cdef cppclass Tests:
        const int32_t* codes
        int32_t n_groups, n_comp
        int32_t n_clusters
        const int64_t* cl_ptr
        const int32_t* cl_run
        int32_t n_groupings
        const int64_t* gr_ptr
        const int64_t* gr_rest_ptr
        const int64_t* gr_job_ptr
        const int32_t* target
        const int32_t* rest
        const int64_t* job_ref_ptr
        const int32_t* job_ref
        const int64_t* job_cmp_ptr
        const int32_t* job_cmp
        cbool tie_correct
        double levels_per_unit
        int n_threads
        int64_t block_entries
        cbool profile
        int mode
        int prefetch_rows, prefetch_lines, count_weight
        cbool keep_device

    cdef cppclass Out:
        double* z
        int32_t* nz1
        int32_t* nz2
        float* mean1
        float* mean2
        void* device[5]

    cdef cppclass TableIn:
        const double* z
        const int32_t* nz1
        const int32_t* nz2
        const float* mean1
        const float* mean2
        const int64_t* n1
        const int64_t* n2
        int64_t n_genes, n_comp, k, ld
        int n_threads
        cbool on_device

    cdef cppclass TableOut:
        int32_t* gene
        double* z
        double* p
        double* padj
        double* logfc
        double* pct1
        double* pct2

    void table(const TableIn&, const TableOut&) except +
    const char* kernel_name() except +
    void run(const Matrix&, const Tests&, const Out&) except +
    void run_gpu(const char*, const Matrix&, const Tests&, const Out&) except +
    void table_gpu(const char*, const TableIn&, const TableOut&) except +
    void gpu_free(const char*, void*) except +


def engine_name():
    return kernel_name().decode()


def run_engine(dict a, bytes gpu_lib=None):
    """gpu_lib: the path of _gpu.so to run on the GPU; None: the CPU engine. Returns the device addresses of the
    results (z, nz1, nz2, mean1, mean2) when the GPU engine kept them (keep_device), else None."""
    cdef Matrix m
    cdef Tests t
    cdef Out o
    m.n_rows = a["n_rows"]; m.n_cols = a["n_cols"]
    m.dense = a["dense"]; m.f64 = a["f64"]; m.idx64 = a["idx64"]
    m.data = <const void*><size_t>a["data"]
    m.indices = <const void*><size_t>a["indices"]
    m.indptr = <const int64_t*><size_t>a["indptr"]
    m.ld = a["ld"]
    m.on_device = a.get("on_device", False)
    t.codes = <const int32_t*><size_t>a["codes"]
    t.n_groups = a["n_groups"]; t.n_comp = a["n_comp"]
    t.n_clusters = a["n_clusters"]
    t.cl_ptr = <const int64_t*><size_t>a["cl_ptr"]
    t.cl_run = <const int32_t*><size_t>a["cl_run"]
    t.n_groupings = a["n_groupings"]
    t.gr_ptr = <const int64_t*><size_t>a["gr_ptr"]
    t.gr_rest_ptr = <const int64_t*><size_t>a["gr_rest_ptr"]
    t.gr_job_ptr = <const int64_t*><size_t>a["gr_job_ptr"]
    t.target = <const int32_t*><size_t>a["target"]
    t.rest = <const int32_t*><size_t>a["rest"]
    t.job_ref_ptr = <const int64_t*><size_t>a["job_ref_ptr"]
    t.job_ref = <const int32_t*><size_t>a["job_ref"]
    t.job_cmp_ptr = <const int64_t*><size_t>a["job_cmp_ptr"]
    t.job_cmp = <const int32_t*><size_t>a["job_cmp"]
    t.tie_correct = a["tie_correct"]; t.levels_per_unit = a["levels_per_unit"]
    t.n_threads = a["n_threads"]; t.block_entries = a["block_entries"]; t.profile = a["profile"]; t.mode = a["mode"]
    t.prefetch_rows = a["prefetch_rows"]; t.prefetch_lines = a["prefetch_lines"]; t.count_weight = a["count_weight"]
    t.keep_device = a.get("keep_device", False)
    o.z = <double*><size_t>a["z"]
    o.nz1 = <int32_t*><size_t>a["nz1"]
    o.nz2 = <int32_t*><size_t>a["nz2"]
    o.mean1 = <float*><size_t>a["mean1"]
    o.mean2 = <float*><size_t>a["mean2"]
    cdef const char* lib = NULL
    if gpu_lib is not None:
        lib = gpu_lib
    with nogil:
        if lib == NULL:
            run(m, t, o)
        else:
            run_gpu(lib, m, t, o)
    if lib != NULL and t.keep_device:
        return tuple(<size_t>o.device[i] for i in range(5))
    return None


def make_table(dict a, bytes gpu_lib=None):
    """gpu_lib: build it on the GPU from results on the device (a["on_device"])."""
    cdef TableIn i
    cdef TableOut o
    i.z = <const double*><size_t>a["z"]
    i.nz1 = <const int32_t*><size_t>a["nz1"]
    i.nz2 = <const int32_t*><size_t>a["nz2"]
    i.mean1 = <const float*><size_t>a["mean1"]
    i.mean2 = <const float*><size_t>a["mean2"]
    i.n1 = <const int64_t*><size_t>a["n1"]
    i.n2 = <const int64_t*><size_t>a["n2"]
    i.n_genes = a["n_genes"]; i.n_comp = a["n_comp"]; i.k = a["k"]; i.ld = a["ld"]; i.n_threads = a["n_threads"]
    i.on_device = a.get("on_device", False)
    o.gene = <int32_t*><size_t>a["gene"]
    o.z = <double*><size_t>a["oz"]
    o.p = <double*><size_t>a["p"]
    o.padj = <double*><size_t>a["padj"]
    o.logfc = <double*><size_t>a["logfc"]
    o.pct1 = <double*><size_t>a["pct1"]
    o.pct2 = <double*><size_t>a["pct2"]
    cdef const char* lib = NULL
    if gpu_lib is not None:
        lib = gpu_lib
    with nogil:
        if lib == NULL:
            table(i, o)
        else:
            table_gpu(lib, i, o)


def free_device(bytes gpu_lib, size_t p):
    gpu_free(gpu_lib, <void*>p)
