// eca-deg's C entry (eca_deg_capi.h): what eca_deg/__init__.py's wilcoxon() and Result.table() do for one grouping,
// without Python. Compiled for baseline x86-64 like dispatch.cpp and table.cpp. tests/test_capi.py holds it to the
// Python API's bytes: the comparisons are laid out for the engine exactly as wilcoxon() lays them out.
#include "eca_deg_capi.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "eca_deg.hpp"

#ifndef ECA_DEG_VERSION
#error "ECA_DEG_VERSION is set by tools/build_capi.py"
#endif

namespace {

int fail(int code, const char* msg, char* err, int errlen) {
    if (err && errlen > 0) std::snprintf(err, static_cast<size_t>(errlen), "%s", msg);
    return code;
}

// What a C++ exception becomes for the caller (called inside a catch block).
int caught(char* err, int errlen) {
    try {
        throw;
    } catch (const std::invalid_argument& e) {
        return fail(ECA_DEG_EINVAL, e.what(), err, errlen);
    } catch (const std::bad_alloc&) {
        return fail(ECA_DEG_ENOMEM, "out of memory", err, errlen);
    } catch (const std::exception& e) {
        return fail(ECA_DEG_EOTHER, e.what(), err, errlen);
    } catch (...) {
        return fail(ECA_DEG_EOTHER, "unknown error", err, errlen);
    }
}

[[noreturn]] void bad(const std::string& msg) { throw std::invalid_argument(msg); }
[[noreturn]] void bad_comparison(int64_t i, const std::string& msg) { bad("comparison " + std::to_string(i) + ": " + msg); }

// Zeroed and not yet touched (calloc's fresh pages, as numpy's zeros): the engine touches its results' pages itself.
template <class T>
struct Zeros {
    T* p;
    explicit Zeros(size_t n) : p(static_cast<T*>(std::calloc(n ? n : 1, sizeof(T)))) {
        if (!p) throw std::bad_alloc();
    }
    Zeros(const Zeros&) = delete;
    ~Zeros() { std::free(p); }
};

// CSR-style pointer and items of a list of lists.
template <class T>
void flat(const std::vector<std::vector<T>>& lists, std::vector<int64_t>& ptr, std::vector<T>& items) {
    ptr.assign(1, 0);
    for (const auto& l : lists) {
        items.insert(items.end(), l.begin(), l.end());
        ptr.push_back(static_cast<int64_t>(items.size()));
    }
}

}  // namespace

extern "C" {

const char* eca_deg_version(void) { return ECA_DEG_VERSION; }

const char* eca_deg_kernel(void) {
    try {
        return ed::kernel_name();
    } catch (...) {  // ECA_DEG_ARCH names a build this CPU cannot run
        return "unknown";
    }
}

int eca_deg_wilcoxon(
    int64_t n_rows, int64_t n_cols, int64_t nnz, const int64_t* indptr, const void* indices, int idx64, const void* data, int f64,
    const int32_t* codes, int32_t n_groups,
    int32_t n_comp, const int32_t* target, const int64_t* ref_ptr, const int32_t* ref,
    int tie_correct, double levels_per_unit, int n_threads,
    int64_t k, int32_t* gene, double* z, double* pval, double* pval_adj, double* logfc, double* pct1, double* pct2,
    int64_t* n1, int64_t* n2,
    char* err, int errlen) {
    try {
        if (n_rows < 0 || n_rows >= (int64_t(1) << 30) || n_cols < 0 || n_cols >= (int64_t(1) << 31))
            bad("the matrix may have fewer than 2^30 rows and 2^31 columns");
        if (!indptr || indptr[0] != 0 || indptr[n_rows] > nnz) bad("not a valid CSR matrix (indptr)");
        for (int64_t r = 0; r < n_rows; ++r)
            if (indptr[r + 1] < indptr[r]) bad("not a valid CSR matrix (indptr)");
        if (indptr[n_rows] > 0 && (!indices || !data)) bad("indices and data must be given");
        if (!(std::isfinite(levels_per_unit) && levels_per_unit > 0)) bad("levels_per_unit must be a positive number");
        if (n_threads < 1 || n_threads > 65536) bad("n_threads must be between 1 and 65536");
        if (n_groups < 0 || n_comp < 0 || (n_rows > 0 && !codes) || (n_comp > 0 && !target))
            bad("codes and target must be given, n_groups and n_comp not negative");
        if (k < 0 || k > n_cols) bad("k must be between 0 and n_cols");
        if (n_comp > 0 && k > 0 && !(gene && z && pval && pval_adj && logfc && pct1 && pct2)) bad("an output array is missing");

        // The groups that have rows, in order, are the engine's groups; with one grouping each is a cluster of its own.
        std::vector<int64_t> size(static_cast<size_t>(n_groups), 0);
        for (int64_t r = 0; r < n_rows; ++r) {
            const int32_t c = codes[r];
            if (c < -1 || c >= n_groups) bad("codes must be between -1 and n_groups - 1");
            if (c >= 0) size[c]++;
        }
        std::vector<int32_t> gid(static_cast<size_t>(n_groups), -1);
        std::vector<int64_t> csize;  // rows of each cluster
        int64_t total = 0;
        for (int32_t g = 0; g < n_groups; ++g)
            if (size[g]) {
                gid[g] = static_cast<int32_t>(csize.size());
                csize.push_back(size[g]);
                total += size[g];
            }
        const int32_t J = static_cast<int32_t>(csize.size());
        std::vector<int32_t> jcodes(static_cast<size_t>(n_rows));  // a copy: the engine reads the codes twice
        for (int64_t r = 0; r < n_rows; ++r) jcodes[r] = codes[r] < 0 ? -1 : gid[codes[r]];

        // Comparisons against the rest, and one job per distinct reference set (in the order the sets first appear).
        std::vector<int32_t> tgt(static_cast<size_t>(n_comp)), rest;
        std::vector<int64_t> s1(static_cast<size_t>(n_comp)), s2(static_cast<size_t>(n_comp));
        std::map<std::vector<int32_t>, size_t> job_of;
        std::vector<std::vector<int32_t>> job_refs, job_cmps;
        for (int32_t i = 0; i < n_comp; ++i) {
            const int32_t g = target[i];
            if (g < 0 || g >= n_groups || size[g] == 0) bad_comparison(i, "group " + std::to_string(g) + " has no cells");
            tgt[i] = gid[g];
            s1[i] = size[g];
            const int64_t lo = ref_ptr ? ref_ptr[i] : 0, hi = ref_ptr ? ref_ptr[i + 1] : 0;
            if (lo < 0 || hi < lo || (hi > lo && !ref)) bad("ref_ptr must start at 0 or above and never decrease, with ref given");
            if (lo == hi) {
                rest.push_back(i);
                s2[i] = total - size[g];
            } else {
                std::vector<int32_t> set;
                for (int64_t j = lo; j < hi; ++j) {
                    const int32_t r = ref[j];
                    if (r == g) bad_comparison(i, "group " + std::to_string(g) + " is also in its reference");
                    if (r >= 0 && r < n_groups && size[r] > 0) set.push_back(gid[r]);
                }
                std::sort(set.begin(), set.end());
                set.erase(std::unique(set.begin(), set.end()), set.end());
                s2[i] = 0;
                for (const int32_t q : set) s2[i] += csize[q];
                const auto at = job_of.emplace(set, job_refs.size());
                if (at.second) {
                    job_refs.push_back(set);
                    job_cmps.emplace_back();
                }
                job_cmps[at.first->second].push_back(i);
            }
            if (s2[i] == 0) bad_comparison(i, "the reference has no cells");
        }

        const size_t cells = static_cast<size_t>(n_cols) * static_cast<size_t>(n_comp);  // gene-major: [gene * n_comp + comparison]
        Zeros<double> ez(cells);
        Zeros<int32_t> nz1(cells), nz2(cells);
        Zeros<float> m1(cells), m2(cells);
        if (n_comp && n_cols && J) {
            std::vector<int64_t> cl_ptr(static_cast<size_t>(J) + 1), job_ref_ptr, job_cmp_ptr;
            std::vector<int32_t> cl_run(2 * static_cast<size_t>(J)), job_ref, job_cmp;
            for (int32_t q = 0; q < J; ++q) cl_ptr[q + 1] = q + 1, cl_run[2 * q] = q, cl_run[2 * q + 1] = q + 1;
            flat(job_refs, job_ref_ptr, job_ref);
            flat(job_cmps, job_cmp_ptr, job_cmp);
            const int64_t gr_ptr[2] = {0, J}, gr_rest_ptr[2] = {0, static_cast<int64_t>(rest.size())},
                          gr_job_ptr[2] = {0, static_cast<int64_t>(job_refs.size())};
            ed::Matrix m;
            m.n_rows = n_rows, m.n_cols = n_cols, m.f64 = f64 != 0, m.idx64 = idx64 != 0;
            m.data = data, m.indices = indices, m.indptr = indptr;
            ed::Tests t;
            t.codes = jcodes.data(), t.n_groups = J, t.n_comp = n_comp;
            t.n_clusters = J, t.cl_ptr = cl_ptr.data(), t.cl_run = cl_run.data();
            t.n_groupings = 1, t.gr_ptr = gr_ptr, t.gr_rest_ptr = gr_rest_ptr, t.gr_job_ptr = gr_job_ptr;
            t.target = tgt.data(), t.rest = rest.data();
            t.job_ref_ptr = job_ref_ptr.data(), t.job_ref = job_ref.data();
            t.job_cmp_ptr = job_cmp_ptr.data(), t.job_cmp = job_cmp.data();
            t.tie_correct = tie_correct != 0, t.levels_per_unit = levels_per_unit, t.n_threads = n_threads;
            const char* profile = std::getenv("ECA_DEG_PROFILE");  // phase times to stderr, as the Python API
            t.profile = profile && *profile;
            ed::Out o;
            o.z = ez.p, o.nz1 = nz1.p, o.nz2 = nz2.p, o.mean1 = m1.p, o.mean2 = m2.p;
            ed::run(m, t, o);
        }
        if (n_comp && k) {
            ed::TableIn in;
            in.z = ez.p, in.nz1 = nz1.p, in.nz2 = nz2.p, in.mean1 = m1.p, in.mean2 = m2.p;
            in.n1 = s1.data(), in.n2 = s2.data();
            in.n_genes = n_cols, in.n_comp = n_comp, in.k = k, in.ld = n_comp, in.n_threads = n_threads;
            ed::TableOut out;
            out.gene = gene, out.z = z, out.p = pval, out.padj = pval_adj, out.logfc = logfc, out.pct1 = pct1, out.pct2 = pct2;
            ed::table(in, out);
        }
        if (n1) std::copy(s1.begin(), s1.end(), n1);
        if (n2) std::copy(s2.begin(), s2.end(), n2);
        return 0;
    } catch (...) {
        return caught(err, errlen);
    }
}

int eca_deg_group_stats(
    int64_t n_rows, int64_t n_cols, const int64_t* indptr, const int32_t* indices, const float* data,
    const int32_t* cols, int64_t n_sel, const int32_t* group, int32_t n_groups, int n_threads,
    double* sum, int64_t* npos,
    char* err, int errlen) {
    try {
        if (n_rows < 0 || n_cols < 0 || n_sel < 0 || n_groups < 0) bad("n_rows, n_cols, n_sel and n_groups must not be negative");
        if (n_threads < 1 || n_threads > 65536) bad("n_threads must be between 1 and 65536");
        if (!indptr || (n_sel > 0 && !cols) || (n_rows > 0 && !group)) bad("indptr, cols and group must be given");
        if (n_sel > 0 && n_groups > 0 && !(sum && npos)) bad("an output array is missing");
        for (int64_t r = 0; r < n_rows; ++r)
            if (group[r] >= n_groups) bad("group must be below n_groups");
        // the whole indptr, not only the chosen genes' ranges: a range can only be checked against the end
        if (indptr[0] != 0) bad("not a valid CSC matrix (indptr)");
        for (int64_t j = 0; j < n_cols; ++j)
            if (indptr[j + 1] < indptr[j]) bad("not a valid CSC matrix (indptr)");
        if (indptr[n_cols] > 0 && !(indices && data)) bad("indices and data must be given");
        for (int64_t c = 0; c < n_sel; ++c)
            if (cols[c] < 0 || cols[c] >= n_cols) bad("a gene in cols is out of range");
        int out_of_range = 0;
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1) reduction(| : out_of_range)
        for (int64_t c = 0; c < n_sel; ++c) {
            double* s = sum + c * n_groups;
            int64_t* p = npos + c * n_groups;
            for (int32_t g = 0; g < n_groups; ++g) s[g] = 0.0, p[g] = 0;
            const int64_t col = cols[c];
            for (int64_t j = indptr[col]; j < indptr[col + 1]; ++j) {
                if (static_cast<uint64_t>(static_cast<int64_t>(indices[j])) >= static_cast<uint64_t>(n_rows)) {
                    out_of_range = 1;
                    continue;
                }
                const int32_t g = group[indices[j]];
                if (g < 0) continue;
                s[g] += data[j];
                p[g] += data[j] > 0;
            }
        }
        if (out_of_range) bad("a row index is out of range");
        return 0;
    } catch (...) {
        return caught(err, errlen);
    }
}

}  // extern "C"
