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

    cdef cppclass Tests:
        const int32_t* codes
        int32_t n_groups, n_comp
        const int32_t* target
        int32_t n_rest
        const int32_t* rest
        int32_t n_jobs
        const int64_t* job_ref_ptr
        const int32_t* job_ref
        const int64_t* job_cmp_ptr
        const int32_t* job_cmp
        cbool tie_correct
        double levels_per_unit
        int n_threads
        int64_t block_entries

    cdef cppclass Out:
        double* z
        int32_t* nz1
        int32_t* nz2
        float* mean1
        float* mean2

    const char* kernel_name() except +
    void run(const Matrix&, const Tests&, const Out&) except +


def engine_name():
    return kernel_name().decode()


def run_engine(dict a):
    cdef Matrix m
    cdef Tests t
    cdef Out o
    m.n_rows = a["n_rows"]; m.n_cols = a["n_cols"]
    m.dense = a["dense"]; m.f64 = a["f64"]; m.idx64 = a["idx64"]
    m.data = <const void*><size_t>a["data"]
    m.indices = <const void*><size_t>a["indices"]
    m.indptr = <const int64_t*><size_t>a["indptr"]
    m.ld = a["ld"]
    t.codes = <const int32_t*><size_t>a["codes"]
    t.n_groups = a["n_groups"]; t.n_comp = a["n_comp"]
    t.target = <const int32_t*><size_t>a["target"]
    t.n_rest = a["n_rest"]; t.rest = <const int32_t*><size_t>a["rest"]
    t.n_jobs = a["n_jobs"]
    t.job_ref_ptr = <const int64_t*><size_t>a["job_ref_ptr"]
    t.job_ref = <const int32_t*><size_t>a["job_ref"]
    t.job_cmp_ptr = <const int64_t*><size_t>a["job_cmp_ptr"]
    t.job_cmp = <const int32_t*><size_t>a["job_cmp"]
    t.tie_correct = a["tie_correct"]; t.levels_per_unit = a["levels_per_unit"]
    t.n_threads = a["n_threads"]; t.block_entries = a["block_entries"]
    o.z = <double*><size_t>a["z"]
    o.nz1 = <int32_t*><size_t>a["nz1"]
    o.nz2 = <int32_t*><size_t>a["nz2"]
    o.mean1 = <float*><size_t>a["mean1"]
    o.mean2 = <float*><size_t>a["mean2"]
    with nogil:
        run(m, t, o)
