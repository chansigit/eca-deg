// The GPU engine: the same tests as engine.cpp from the same integers (rank sums, tie sums, counts, level sums), so
// the same bytes. Built into eca_deg/_gpu.so by nvcc (setup.py, ECA_DEG_CUDA=1); dispatch.cpp loads it on request.
//
// Steps of one call:
//  1. Host: included rows in group order; their stored values become levels exactly as on the CPU (level_of), packed
//     as gene << 16 | level, 4 bytes a value (the transfer is the cost on a host matrix).
//  2. Device: the values of each group counted per gene, the counts scanned into each gene's segment and each group's
//     place in it, then every level written to its place (2 bytes): the CPU's gene-major stream. The order inside one
//     group and gene is free (atomic cursors): no sum below depends on it.
//  3. One block per gene (taken from a counter): the groups' offsets in the segment, then per grouping the histogram
//     of its rows, the weights w[l] = 2 * (rows below l) + (rows at l) and the tie sum; each warp takes comparisons:
//     twice the U of a target is the sum of the weights of its rows. A set of reference clusters gets its own
//     histogram; a target's pooled tie term grows by 3x(x + 1) per value (x: the level's count so far), counted in
//     the warp's own histogram.
// Limits of this version: genes below 65,536, fewer than 2^21 included rows, values that fit on the device.
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <omp.h>

#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <mutex>
#include <string>
#include <vector>

#include "eca_deg.hpp"

namespace ed {
namespace gpu {
namespace {

using u16 = uint16_t;
using u32 = uint32_t;
using u64 = unsigned long long;
using i64 = int64_t;

constexpr int NT = 256, NW = NT / 32;

struct CudaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw CudaError(std::string(what) + ": " + cudaGetErrorString(e));
}

double alloc_s = 0;  // seconds in cudaMalloc this call (ECA_DEG_PROFILE)

template <class T>
struct DBuf {  // device array
    T* p = nullptr;
    DBuf() = default;
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    ~DBuf() { release(); }
    void alloc(i64 n, const char* what) {
        release();
        const double t = omp_get_wtime();
        ck(cudaMallocAsync(reinterpret_cast<void**>(&p), (n > 0 ? n : 1) * sizeof(T), 0), what);
        alloc_s += omp_get_wtime() - t;
    }
    void release() {
        if (p) cudaFreeAsync(p, 0);
        p = nullptr;
    }
};
template <class T>
void upload(DBuf<T>& d, const T* h, i64 n, const char* what) {
    d.alloc(n, what);
    if (n > 0) ck(cudaMemcpy(d.p, h, n * sizeof(T), cudaMemcpyHostToDevice), what);
}

struct HBuf {  // pinned host memory
    char* p = nullptr;
    HBuf() = default;
    HBuf(const HBuf&) = delete;
    HBuf& operator=(const HBuf&) = delete;
    ~HBuf() {
        if (p) cudaFreeHost(p);
    }
    void alloc(size_t n, const char* what) {
        ck(cudaHostAlloc(reinterpret_cast<void**>(&p), n, cudaHostAllocDefault), what);
        cap = n;
    }
    size_t cap = 0;
};
struct Events {  // two events, destroyed with the call
    cudaEvent_t e[2] = {};
    Events() {
        for (int i = 0; i < 2; ++i) {
            const cudaError_t r = cudaEventCreateWithFlags(&e[i], cudaEventDisableTiming);
            if (r != cudaSuccess) {  // the destructor does not run for a constructor that throws
                for (int j = 0; j < i; ++j) cudaEventDestroy(e[j]);
                ck(r, "cudaEventCreate");
            }
        }
    }
    ~Events() {
        for (auto& x : e) cudaEventDestroy(x);
    }
};
// Device to host through the two pinned buffers, piece by piece; nthr threads copy each piece into the caller's array
// (whose pages are touched for the first time there, in parallel) while the next piece comes down.
template <class T>
void download(T* dst, const T* src, i64 n, HBuf* hb, Events& ev, int nthr, cudaStream_t st) {
    const i64 per = static_cast<i64>(hb[0].cap / sizeof(T)), pieces = (n + per - 1) / per;
    auto issue = [&](i64 k) {
        const i64 a = k * per;
        ck(cudaMemcpyAsync(hb[k & 1].p, src + a, std::min(per, n - a) * sizeof(T), cudaMemcpyDeviceToHost, st),
           "copy the results");
        ck(cudaEventRecord(ev.e[k & 1], st), "event");
    };
    for (i64 k = 0; k < std::min<i64>(pieces, 2); ++k) issue(k);
    for (i64 k = 0; k < pieces; ++k) {
        ck(cudaEventSynchronize(ev.e[k & 1]), "synchronize");
        const i64 a = k * per, m = std::min(per, n - a);
        const T* s = reinterpret_cast<const T*>(hb[k & 1].p);
#pragma omp parallel for num_threads(nthr) schedule(static)
        for (i64 i = 0; i < m; ++i) dst[a + i] = s[i];
        if (k + 2 < pieces) issue(k + 2);
    }
}

// As engine.cpp's level_of: round half up of x * lpu, a nonzero value at least level 1.
inline u32 level_of(double x, double lpu, int& err) {
    const double v = x * lpu;
    if (!(v >= 0.0)) {
        err |= E_NEGATIVE;
        return 0;
    }
    if (v >= MAX_LEVEL + 0.5) {
        err |= E_RANGE;
        return MAX_LEVEL;
    }
    const u32 q = static_cast<u32>(v + 0.5);
    return q + static_cast<u32>(q == 0 && x != 0);
}

struct Dev {
    int G, K, C, NC, n_genes, Lmax;
    i64 N;
    const i64* size;  // [NC] rows of each cluster
    const i64* uN;    // [K] rows of each grouping
    const i64 *cl_ptr, *gr_ptr, *gr_rest_ptr, *gr_job_ptr, *job_ref_ptr, *job_cmp_ptr;
    const int *cl_run, *target, *rest, *job_ref, *job_cmp;
    bool tie;
    double lpu;
    const u16* lev;     // each gene's levels, group by group
    const i64* gstart;  // [n_genes + 1]
    const int* gend;    // [G * n_genes]: where group g ends in gene j's segment
    double* z;
    int *nz1, *nz2;
    float *m1, *m2;
    int* scratch;  // per block when shared memory is too small
    i64 scr_ints;
    bool use_shared;
    bool jobs;     // comparisons against sets of clusters: their histogram and weights (hr, wr)
    bool tie_ha;   // and with tie correction: a histogram per warp (ha)
};

__device__ __forceinline__ u64 f3(u64 t) { return t * t * t - t; }

// engine.cpp's zscore with the same operations in the same order (-fmad=false), so the same double.
__device__ double zscore(i64 u2, i64 na, i64 nr, u64 ties, bool tie) {
    const i64 d = u2 - na * nr;
    if (d == 0) return 0.0;
    const i64 n = na + nr;
    u64 q = f3(static_cast<u64>(n));
    if (tie) q -= ties;
    if (q == 0) return 0.0;
    const double var4 = static_cast<double>(na) * static_cast<double>(nr) * static_cast<double>(q) /
                        (3.0 * static_cast<double>(n) * static_cast<double>(n - 1));
    return static_cast<double>(d) / sqrt(var4);
}

__device__ void put(const Dev& d, i64 j, int ci, i64 u2, i64 na, i64 nr, u64 ties, i64 nz, i64 nzr, i64 ls, i64 lsr) {
    const i64 e = j * d.C + ci;
    d.z[e] = zscore(u2, na, nr, ties, d.tie);
    d.nz1[e] = static_cast<int>(nz);
    d.nz2[e] = static_cast<int>(nzr);
    d.m1[e] = static_cast<float>(static_cast<double>(ls) / (d.lpu * static_cast<double>(na)));
    d.m2[e] = static_cast<float>(static_cast<double>(lsr) / (d.lpu * static_cast<double>(nr)));
}

template <class T>
__device__ __forceinline__ T warp_sum(T v) {  // the sum in every lane
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One comparison's integer sums, held by one lane until the warp has 32: then put() runs on every lane at once (its
// doubles, FP64 at 1/64 rate on many GPUs, once per lane instead of 32 times on lane 0 alone). The same operations
// for each comparison, so the same bytes.
struct Held {
    i64 u2, na, nr, nz, nzr, ls, lsr;
    u64 ties;
    int ci = -1;
};
__device__ __forceinline__ void hold(Held& h, int lane, int t, int ci, i64 u2, i64 na, i64 nr, u64 ties, i64 nz,
                                     i64 nzr, i64 ls, i64 lsr) {
    if (lane == (t & 31)) {
        h.ci = ci;
        h.u2 = u2;
        h.na = na;
        h.nr = nr;
        h.ties = ties;
        h.nz = nz;
        h.nzr = nzr;
        h.ls = ls;
        h.lsr = lsr;
    }
}
__device__ __forceinline__ void flush(const Dev& d, i64 j, Held& h) {
    if (h.ci >= 0) put(d, j, h.ci, h.u2, h.na, h.nr, h.ties, h.nz, h.nzr, h.ls, h.lsr);
    h.ci = -1;
}

using BScan = cub::BlockScan<int, NT>;
using BRedI = cub::BlockReduce<i64, NT>;
using BRedU = cub::BlockReduce<u64, NT>;
using BRedM = cub::BlockReduce<int, NT>;
union Temp {
    typename BScan::TempStorage scan;
    typename BRedI::TempStorage ri;
    typename BRedU::TempStorage ru;
    typename BRedM::TempStorage rm;
};

struct Shared {
    Temp tmp;
    i64 a, b;
    u64 t3;
    int j, L;
};

// w[l] = 2 * (rows below l) + h[l] over [0, L); the tie sum (t^3 - t over the levels) into sh.t3
__device__ void weights(const int* h, int* w, int L, bool tie, Shared& sh) {
    int carry = 0;
    u64 t3 = 0;
    for (int base = 0; base < L; base += NT) {
        const int l = base + threadIdx.x;
        const int x = l < L ? h[l] : 0;
        int ex, agg;
        BScan(sh.tmp.scan).ExclusiveSum(x, ex, agg);
        __syncthreads();
        if (l < L) {
            w[l] = 2 * (carry + ex) + x;
            if (tie) t3 += f3(static_cast<u64>(x));
        }
        carry += agg;
    }
    if (tie) {
        const u64 s = BRedU(sh.tmp.ru).Sum(t3);
        if (threadIdx.x == 0) sh.t3 = s;
    } else if (threadIdx.x == 0) {
        sh.t3 = 0;
    }
    __syncthreads();
}

// sums over the block: (a, b) into sh.a, sh.b
__device__ void block_sum2(i64 a, i64 b, Shared& sh) {
    const i64 sa = BRedI(sh.tmp.ri).Sum(a);
    __syncthreads();
    const i64 sb = BRedI(sh.tmp.ri).Sum(b);
    if (threadIdx.x == 0) {
        sh.a = sa;
        sh.b = sb;
    }
    __syncthreads();
}

constexpr int TILE = NT * 32;  // values per block of the layout kernels

// The group of the i-th packed value: the last g with gentry[g] <= i (empty groups share their offset).
__device__ __forceinline__ int group_of(const i64* gentry, int G, i64 i) {
    int lo = 0, hi = G;
    while (hi - lo > 1) {
        const int m = (lo + hi) >> 1;
        if (gentry[m] <= i) lo = m;
        else hi = m;
    }
    return lo;
}

// The packed values [v0, v1), a tile per block: one more in cnt[g * ng + gene] each (global atomics: the counts of a
// group and its genes stay in L2; a warp's values are one row's, so different genes).
__global__ void __launch_bounds__(NT) count_kernel(const u32* packed, const i64* gentry, int G, i64 v0, i64 v1, int ng,
                                                   int* cnt) {
    const i64 a = v0 + static_cast<i64>(blockIdx.x) * TILE + threadIdx.x, b = min(v0 + static_cast<i64>(blockIdx.x + 1) * TILE, v1);
    if (a >= b) return;
    int g = group_of(gentry, G, a);
    for (i64 i = a; i < b; i += NT) {
        while (i >= gentry[g + 1]) ++g;
        atomicAdd(cnt + static_cast<i64>(g) * ng + (packed[i] >> 16), 1);
    }
}

// A CSR matrix already on the device, without a packed copy. Count: a warp per included row (row p of the group
// order, its group from the rows' group starts gsz), one more in cnt[g * ng + gene] per stored value, reading only the
// indices; their structure (sorted, in range) raised as flag[0]. Scatter: the same rows again, each value's level to
// its place (cursors as scatter_kernel's), the value checks as flag[0], the highest level as flag[1]. Per value 4 + 8
// bytes read and 2 written, against 8 + 4 + 4 read and 4 + 2 written through the packed copy.
template <class I>
__global__ void __launch_bounds__(NT) count_csr_kernel(const I* idx, const i64* ptr, const i64* perm, i64 N,
                                                       const i64* gsz, int G, int ng, int* cnt, int* flag) {
    const i64 p = static_cast<i64>(blockIdx.x) * NW + threadIdx.x / 32;
    if (p >= N) return;
    const int lane = threadIdx.x & 31, g = group_of(gsz, G, p);
    const i64 a = ptr[perm[p]], n = ptr[perm[p] + 1] - a;
    int* c = cnt + static_cast<i64>(g) * ng;
    int bad = 0;
    for (i64 q = lane; q < n; q += 32) {
        const i64 j = static_cast<i64>(idx[a + q]);
        const bool ok = j >= 0 && j < ng && (q == 0 || j > static_cast<i64>(idx[a + q - 1]));
        bad |= !ok;
        if (ok) atomicAdd(c + j, 1);
    }
    if (__any_sync(0xffffffffu, bad) && lane == 0) atomicOr(flag, 1);
}
template <class V, class I>
__global__ void __launch_bounds__(NT) scatter_csr_kernel(const V* data, const I* idx, const i64* ptr, const i64* perm,
                                                         i64 N, const i64* gsz, int G, int ng, double lpu, int* cur,
                                                         const i64* gstart, u16* lev, int* flag) {
    const i64 p = static_cast<i64>(blockIdx.x) * NW + threadIdx.x / 32;
    if (p >= N) return;
    const int lane = threadIdx.x & 31, g = group_of(gsz, G, p);
    const i64 a = ptr[perm[p]], n = ptr[perm[p] + 1] - a;
    int* c = cur + static_cast<i64>(g) * ng;
    constexpr double LIM = MAX_LEVEL + 2.0;
    int bad = 0, m = 0;
    for (i64 q = lane; q < n; q += 32) {
        const double xd = static_cast<double>(data[a + q]);
        double v = xd * lpu + 0.5;  // the host packing's branch-free level (pack_sparse)
        v = v < LIM ? v : LIM;
        const double lo = xd != 0.0 ? 1.0 : 0.0;
        v = v > lo ? v : lo;
        const int l = static_cast<int>(v);
        m = l > m ? l : m;
        bad |= xd < 0.0;
        const int j = static_cast<int>(idx[a + q]);  // checked by the count
        lev[gstart[j] + atomicAdd(c + j, 1)] = static_cast<u16>(l);
    }
    bad |= m > MAX_LEVEL;
    for (int s = 16; s; s >>= 1) m = max(m, __shfl_down_sync(0xffffffffu, m, s));
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) {
        if (bad) atomicOr(flag, 1);
        atomicMax(flag + 1, m);
    }
}
template <class V, class I>
void launch_csr(bool scatter, const void* data, const void* idx, const i64* ptr, const i64* perm, i64 N,
                const i64* gsz, int G, int ng, double lpu, int* cnt, const i64* gstart, u16* lev, int* flag) {
    const int blocks = static_cast<int>((N + NW - 1) / NW);
    if (scatter)
        scatter_csr_kernel<V, I><<<blocks, NT>>>(static_cast<const V*>(data), static_cast<const I*>(idx), ptr, perm, N,
                                                 gsz, G, ng, lpu, cnt, gstart, lev, flag);
    else
        count_csr_kernel<I><<<blocks, NT>>>(static_cast<const I*>(idx), ptr, perm, N, gsz, G, ng, cnt, flag);
}

// The same by chunks of a group's rows (a block per chunk), the cursors in shared memory: two 16-bit counters per word
// (a chunk has fewer than 65,536 rows), no global atomics. Count: the chunk's count per gene to ccnt[c * ng + gene].
// Scatter: each value to gstart[gene] + start[c * ng + gene] + its rank in the chunk.
constexpr int NTC = 512, NWC = NTC / 32;
template <class I>
__global__ void __launch_bounds__(NTC) count_chunk_kernel(const I* idx, const i64* ptr, const i64* perm,
                                                          const i64* crow, int ng, int* ccnt, int* flag) {
    extern __shared__ unsigned int cw[];
    const int nwd = (ng + 1) >> 1, c = blockIdx.x;
    for (int i = threadIdx.x; i < nwd; i += NTC) cw[i] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    int bad = 0;
    for (i64 p = crow[c] + threadIdx.x / 32; p < crow[c + 1]; p += NWC) {
        const i64 a = ptr[perm[p]], n = ptr[perm[p] + 1] - a;
        for (i64 q = lane; q < n; q += 32) {
            const i64 j = static_cast<i64>(idx[a + q]);
            const bool ok = j >= 0 && j < ng && (q == 0 || j > static_cast<i64>(idx[a + q - 1]));
            bad |= !ok;
            if (ok) atomicAdd(cw + (j >> 1), 1u << ((j & 1) * 16));
        }
    }
    if (__any_sync(0xffffffffu, bad) && lane == 0) atomicOr(flag, 1);
    __syncthreads();
    int* out = ccnt + static_cast<i64>(c) * ng;
    for (int j = threadIdx.x; j < ng; j += NTC) out[j] = static_cast<int>((cw[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu);
}
template <class V, class I>
__global__ void __launch_bounds__(NTC) scatter_chunk_kernel(const V* data, const I* idx, const i64* ptr, const i64* perm,
                                                            const i64* crow, int ng, double lpu, const int* start,
                                                            const i64* gstart, u16* lev, int* flag) {
    extern __shared__ unsigned int cw[];
    const int nwd = (ng + 1) >> 1, c = blockIdx.x;
    for (int i = threadIdx.x; i < nwd; i += NTC) cw[i] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int* st = start + static_cast<i64>(c) * ng;
    constexpr double LIM = MAX_LEVEL + 2.0;
    int bad = 0, m = 0;
    for (i64 p = crow[c] + threadIdx.x / 32; p < crow[c + 1]; p += NWC) {
        const i64 a = ptr[perm[p]], n = ptr[perm[p] + 1] - a;
        for (i64 q = lane; q < n; q += 32) {
            const double xd = static_cast<double>(data[a + q]);
            double v = xd * lpu + 0.5;  // the host packing's branch-free level (pack_sparse)
            v = v < LIM ? v : LIM;
            const double lo = xd != 0.0 ? 1.0 : 0.0;
            v = v > lo ? v : lo;
            const int l = static_cast<int>(v);
            m = l > m ? l : m;
            bad |= xd < 0.0;
            const int j = static_cast<int>(idx[a + q]);  // checked by the count
            const int sh = (j & 1) * 16;
            const unsigned int r = (atomicAdd(cw + (j >> 1), 1u << sh) >> sh) & 0xFFFFu;
            lev[gstart[j] + st[j] + static_cast<i64>(r)] = static_cast<u16>(l);
        }
    }
    bad |= m > MAX_LEVEL;
    for (int s = 16; s; s >>= 1) m = max(m, __shfl_down_sync(0xffffffffu, m, s));
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) {
        if (bad) atomicOr(flag, 1);
        atomicMax(flag + 1, m);
    }
}
template <class V, class I>
void launch_chunk(bool scatter, const void* data, const void* idx, const i64* ptr, const i64* perm, const i64* crow,
                  int nch, int ng, double lpu, int* ccnt, const i64* gstart, u16* lev, int* flag, size_t smem) {
    if (scatter)
        scatter_chunk_kernel<V, I><<<nch, NTC, smem>>>(static_cast<const V*>(data), static_cast<const I*>(idx), ptr, perm,
                                                       crow, ng, lpu, ccnt, gstart, lev, flag);
    else
        count_chunk_kernel<I><<<nch, NTC, smem>>>(static_cast<const I*>(idx), ptr, perm, crow, ng, ccnt, flag);
}
template <class V, class I>
void chunk_smem(size_t smem) {  // once per kernel and size
    ck(cudaFuncSetAttribute(count_chunk_kernel<I>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)),
       "shared memory");
    ck(cudaFuncSetAttribute(scatter_chunk_kernel<V, I>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)),
       "shared memory");
}
// Each group's end in each gene's segment, from the chunk starts: the start of the next group's first chunk.
__global__ void gend_kernel(const int* start, const i64* total, const i64* cfirst, int G, int nch, int ng, int* gend) {
    const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<i64>(G) * ng) return;
    const int g = static_cast<int>(i / ng), j = static_cast<int>(i % ng);
    const i64 c = cfirst[g + 1];
    gend[i] = c < nch ? start[c * ng + j] : static_cast<int>(total[j]);
}

// Per gene: each group's start in the gene's segment (in place of its count) and the gene's total.
__global__ void colscan_kernel(int* cnt, int G, int ng, i64* total) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ng) return;
    int run = 0;
    for (int g = 0; g < G; ++g) {
        int* p = cnt + static_cast<i64>(g) * ng + j;
        const int c = *p;
        *p = run;
        run += c;
    }
    total[j] = run;
}

// Each level to its place, a tile per block: cur[g * ng + gene] (the group's start in the gene) is the cursor; it ends
// as the group's end there.
__global__ void __launch_bounds__(NT) scatter_kernel(const u32* packed, const i64* gentry, int G, i64 nnz, int ng,
                                                     int* cur, const i64* gstart, u16* lev) {
    const i64 a = static_cast<i64>(blockIdx.x) * TILE + threadIdx.x, b = min(static_cast<i64>(blockIdx.x + 1) * TILE, nnz);
    if (a >= b) return;
    int g = group_of(gentry, G, a);
    for (i64 i = a; i < b; i += NT) {
        while (i >= gentry[g + 1]) ++g;
        const u32 p = packed[i];
        const int gene = static_cast<int>(p >> 16);
        lev[gstart[gene] + atomicAdd(cur + static_cast<i64>(g) * ng + gene, 1)] = static_cast<u16>(p & 0xFFFFu);
    }
}

__global__ void __launch_bounds__(NT) genes_kernel(Dev d, int* next, int j0, int j1) {
    extern __shared__ int4 dyn[];
    __shared__ Shared sh;
    const int Lm = d.Lmax, G = d.G;
    int* base = d.use_shared ? reinterpret_cast<int*>(dyn) : d.scratch + static_cast<i64>(blockIdx.x) * d.scr_ints;
    // only what this call's comparisons use: more blocks per SM in shared memory
    int* h = base;
    int* w = h + Lm;
    int* hr = w + Lm;
    int* wr = d.jobs ? hr + Lm : hr;
    int* ha = d.jobs ? wr + Lm : wr;  // NW histograms, kept zero between uses
    int* go = d.tie_ha ? ha + NW * Lm : ha;
    if (d.tie_ha)
        for (int i = threadIdx.x; i < NW * Lm; i += NT) ha[i] = 0;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int* haw = ha + warp * Lm;
    __syncthreads();
    for (;;) {
        if (threadIdx.x == 0) sh.j = j0 + atomicAdd(next, 1);
        __syncthreads();
        const int j = sh.j;
        if (j >= j1) break;
        const i64 b = d.gstart[j], e = d.gstart[j + 1];
        if (b == e) {  // nothing stored: every output stays zero (the CPU puts z 0, counts 0, means 0)
            __syncthreads();
            continue;
        }
        const u16* v = d.lev + b;
        const int len = static_cast<int>(e - b);
        int ml = 0;
        for (int i = threadIdx.x; i < len; i += NT) ml = max(ml, static_cast<int>(v[i]));
        const int mlb = BRedM(sh.tmp.rm).Reduce(ml, cub::Max());
        if (threadIdx.x == 0) sh.L = mlb + 1;
        for (int g = threadIdx.x; g <= G; g += NT) go[g] = g == 0 ? 0 : d.gend[static_cast<i64>(g - 1) * d.n_genes + j];
        __syncthreads();
        const int L = sh.L;
        for (int k = 0; k < d.K; ++k) {
            if (d.gr_rest_ptr[k + 1] > d.gr_rest_ptr[k]) {  // against the rest of the grouping
                for (int l = threadIdx.x; l < L; l += NT) h[l] = 0;
                __syncthreads();
                i64 st = 0, ls = 0;
                if (d.uN[k] == d.N) {  // every included row
                    for (int i = threadIdx.x; i < len; i += NT) {
                        const int l = v[i];
                        atomicAdd(h + l, 1);
                        ++st;
                        ls += l;
                    }
                } else {  // the runs of the grouping's clusters
                    for (i64 q = d.gr_ptr[k]; q < d.gr_ptr[k + 1]; ++q)
                        for (i64 m = d.cl_ptr[q]; m < d.cl_ptr[q + 1]; ++m) {
                            const int a = go[d.cl_run[2 * m]], z = go[d.cl_run[2 * m + 1]];
                            for (int i = a + threadIdx.x; i < z; i += NT) {
                                const int l = v[i];
                                atomicAdd(h + l, 1);
                                ++st;
                                ls += l;
                            }
                        }
                }
                block_sum2(st, ls, sh);
                const i64 U_lsum = sh.b;
                if (threadIdx.x == 0) h[0] += static_cast<int>(d.uN[k] - sh.a);
                __syncthreads();
                weights(h, w, L, d.tie, sh);
                const u64 ties = sh.t3;
                const i64 U_nz = d.uN[k] - h[0];
                Held hd;
                int t = 0;
                for (i64 r = d.gr_rest_ptr[k] + warp; r < d.gr_rest_ptr[k + 1]; r += NW, ++t) {
                    const int ci = d.rest[r], q = d.target[ci];
                    i64 u2 = 0, nz = 0, lsq = 0, sc = 0;
                    for (i64 m = d.cl_ptr[q]; m < d.cl_ptr[q + 1]; ++m) {
                        const int a = go[d.cl_run[2 * m]], z = go[d.cl_run[2 * m + 1]];
                        for (int i = a + lane; i < z; i += 32) {
                            const int l = static_cast<int>(v[i]);
                            u2 += w[l];
                            nz += l != 0;
                            lsq += l;
                        }
                        sc += z - a;
                    }
                    u2 = warp_sum(u2);
                    nz = warp_sum(nz);
                    lsq = warp_sum(lsq);
                    const i64 na = d.size[q], nr = d.uN[k] - na;
                    u2 += (na - sc) * static_cast<i64>(w[0]) - na * na;
                    hold(hd, lane, t, ci, u2, na, nr, ties, nz, U_nz - nz, lsq, U_lsum - lsq);
                    if ((t & 31) == 31) flush(d, j, hd);
                }
                flush(d, j, hd);
                __syncthreads();
            }
            for (i64 jb = d.gr_job_ptr[k]; jb < d.gr_job_ptr[k + 1]; ++jb) {  // against a set of clusters
                for (int l = threadIdx.x; l < L; l += NT) hr[l] = 0;
                __syncthreads();
                i64 rs = 0, lsr = 0, nr = 0;
                for (i64 m = d.job_ref_ptr[jb]; m < d.job_ref_ptr[jb + 1]; ++m) {
                    const int q = d.job_ref[m];
                    nr += d.size[q];
                    for (i64 c = d.cl_ptr[q]; c < d.cl_ptr[q + 1]; ++c) {
                        const int a = go[d.cl_run[2 * c]], z = go[d.cl_run[2 * c + 1]];
                        for (int i = a + threadIdx.x; i < z; i += NT) {
                            const int l = static_cast<int>(v[i]);
                            atomicAdd(hr + l, 1);
                            ++rs;
                            lsr += l;
                        }
                    }
                }
                block_sum2(rs, lsr, sh);
                const i64 lsr_all = sh.b;
                if (threadIdx.x == 0) hr[0] += static_cast<int>(nr - sh.a);
                __syncthreads();
                weights(hr, wr, L, d.tie, sh);
                const u64 tiesr = sh.t3;
                const i64 nzr = nr - hr[0];
                Held hd;
                int t = 0;
                for (i64 m = d.job_cmp_ptr[jb] + warp; m < d.job_cmp_ptr[jb + 1]; m += NW, ++t) {
                    const int ci = d.job_cmp[m], q = d.target[ci];
                    i64 u2 = 0, nz = 0, lsq = 0, sc = 0;
                    u64 dt = 0;
                    for (i64 c = d.cl_ptr[q]; c < d.cl_ptr[q + 1]; ++c) {
                        const int a = go[d.cl_run[2 * c]], z = go[d.cl_run[2 * c + 1]];
                        for (int i = a + lane; i < z; i += 32) {
                            const int l = static_cast<int>(v[i]);
                            u2 += wr[l];
                            nz += l != 0;
                            lsq += l;
                            if (d.tie) {
                                const u64 x = static_cast<u64>(hr[l]) + static_cast<u64>(atomicAdd(haw + l, 1));
                                dt += 3 * x * (x + 1);
                            }
                        }
                        sc += z - a;
                    }
                    u2 = warp_sum(u2);
                    nz = warp_sum(nz);
                    lsq = warp_sum(lsq);
                    dt = warp_sum(dt);
                    __syncwarp();
                    {
                        const i64 na = d.size[q];
                        u64 ties = tiesr;
                        if (d.tie) {
                            const u64 x0 = static_cast<u64>(hr[0]) + static_cast<u64>(haw[0]);
                            const u64 x1 = x0 + static_cast<u64>(na - sc);  // the zeros not stored
                            ties += dt + (f3(x1) - f3(x0));
                        }
                        u2 += (na - sc) * static_cast<i64>(wr[0]);
                        hold(hd, lane, t, ci, u2, na, nr, ties, nz, nzr, lsq, lsr_all);
                        if ((t & 31) == 31) flush(d, j, hd);
                    }
                    __syncwarp();
                    if (d.tie) {
                        for (i64 c = d.cl_ptr[q]; c < d.cl_ptr[q + 1]; ++c) {
                            const int a = go[d.cl_run[2 * c]], z = go[d.cl_run[2 * c + 1]];
                            for (int i = a + lane; i < z; i += 32) haw[v[i]] = 0;
                        }
                        __syncwarp();
                    }
                }
                flush(d, j, hd);
                __syncthreads();
            }
        }
    }
}

// The packing of included sparse rows [p0, p1) into out (row p at roff[p] - roff[p0]) without per-value checks: the
// CPU copy's branch-free level (level_fast: the same value as level_of for valid input), a loop the compiler
// vectorizes. Returns nonzero when a row is unsorted or has an index out of range, a value is negative or NaN, or a
// level passes MAX_LEVEL: the exact checks then name the error (nothing of this chunk goes to the device).
template <class V, class I>
int pack_sparse(const V* data, const I* idx, const i64* ptr, const i64* perm, const i64* roff, i64 p0, i64 p1, i64 ng,
                double lpu, u32* out, int nthr, int& maxl) {
    constexpr double LIM = MAX_LEVEL + 2.0;
    int bad = 0, ml = maxl;
#pragma omp parallel for num_threads(nthr) schedule(dynamic, 64) reduction(| : bad) reduction(max : ml)
    for (i64 p = p0; p < p1; ++p) {
        const i64 a = ptr[perm[p]], n = ptr[perm[p] + 1] - a;
        const V* x = data + a;
        const I* ix = idx + a;
        u32* o = out + (roff[p] - roff[p0]);
        int neg = 0, m = 0, uns = 0;
        for (i64 q = 0; q < n; ++q) {
            const double xd = static_cast<double>(x[q]);
            double v = xd * lpu + 0.5;
            v = v < LIM ? v : LIM;  // NaN and +inf: LIM
            const double lo = xd != 0.0 ? 1.0 : 0.0;
            v = v > lo ? v : lo;
            neg |= xd < 0.0;
            const int l = static_cast<int>(v);
            m = l > m ? l : m;
            o[q] = static_cast<u32>(ix[q]) << 16 | static_cast<u32>(l);
        }
        for (i64 q = 1; q < n; ++q) uns |= ix[q] <= ix[q - 1];
        bad |= neg | uns | (m > MAX_LEVEL) | (n > 0 && (ix[0] < 0 || static_cast<i64>(ix[n - 1]) >= ng));
        ml = m > ml ? m : ml;
    }
    maxl = ml;
    return bad;
}

double now() { return omp_get_wtime(); }

// The caller's fresh result pages, touched by nthr threads while the device works (the copies then do not fault):
// on 2 MB pages where the kernel has them, each 2 MB piece by one thread (engine.cpp's huge_zeros, copied: on 2 MB
// pages, threads meeting one page at once all wait while the kernel clears it).
void touch(void* p, i64 bytes, int nthr) {
    if (!p || bytes <= 0) return;
    const uintptr_t H = uintptr_t(2) << 20, a = reinterpret_cast<uintptr_t>(p), e = a + static_cast<uintptr_t>(bytes),
                    a0 = a & ~(H - 1);
#ifdef MADV_HUGEPAGE
    const uintptr_t lo = (a + H - 1) & ~(H - 1), hi = e & ~(H - 1);
    if (hi > lo) madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_HUGEPAGE);
#endif
    const i64 np = static_cast<i64>((e - a0 + H - 1) / H);
#pragma omp parallel for num_threads(nthr) schedule(static, 1)
    for (i64 k = 0; k < np; ++k) {
        uintptr_t lo = a0 + static_cast<uintptr_t>(k) * H, hi = lo + H;
        lo = lo < a ? a : lo;
        hi = hi > e ? e : hi;
        for (uintptr_t q = lo; q < hi; q = (q & ~uintptr_t(4095)) + 4096) *reinterpret_cast<volatile char*>(q) = 0;
    }
}

std::mutex one_call;              // one call at a time: the pinned buffers are shared
HBuf* const pinned = new HBuf[2];  // kept for the process (never freed: the runtime may be gone at exit)

// The CPU's error for a bad matrix (host memory): every row's structure first, then every value's level.
int name_error(const Matrix& M, const std::vector<i64>& perm, i64 ng, double lpu) {
    const float* f32 = static_cast<const float*>(M.data);
    const double* f64 = static_cast<const double*>(M.data);
    const int32_t* i32 = static_cast<const int32_t*>(M.indices);
    const int64_t* ix64 = static_cast<const int64_t*>(M.indices);
    auto val_at = [&](i64 q) { return M.f64 ? f64[q] : static_cast<double>(f32[q]); };
    auto idx_at = [&](i64 q) { return M.idx64 ? ix64[q] : static_cast<i64>(i32[q]); };
    int e = 0;
    if (!M.dense)
        for (const i64 r : perm) {  // unsorted first, then the ends' range
            const i64 a = M.indptr[r], n = M.indptr[r + 1] - a;
            int bad = 0;
            for (i64 q = 1; q < n; ++q) bad |= idx_at(a + q) <= idx_at(a + q - 1);
            if (bad) e |= E_UNSORTED;
            else if (n > 0 && (idx_at(a) < 0 || idx_at(a + n - 1) >= ng)) e |= E_INDEX;
        }
    if (e) return e;
    for (const i64 r : perm) {
        if (M.dense)
            for (i64 j = 0; j < ng; ++j) level_of(val_at(r * M.ld + j), lpu, e);
        else
            for (i64 q = M.indptr[r]; q < M.indptr[r + 1]; ++q) level_of(val_at(q), lpu, e);
    }
    return e ? e : E_RANGE;  // E_RANGE: v + 0.5 rounded up to 2^16 at the very edge (as on the CPU)
}

int run(const Matrix& M, const Tests& T, const Out& O) {
    const double t0 = now();
    alloc_s = 0;
    const i64 R = M.n_rows, ng = M.n_cols;
    const int G = T.n_groups, K = T.n_groupings, C = T.n_comp, NC = T.n_clusters;
    if (ng > 65536 || G > 65536) throw std::invalid_argument("the GPU engine takes at most 65,536 genes and 65,536 groups");
    const int nthr = T.n_threads > 0 ? T.n_threads : 1;
    // 1. included rows in group order
    std::vector<i64> gsize(G + 1, 0);
    for (i64 r = 0; r < R; ++r)
        if (T.codes[r] >= 0) gsize[T.codes[r] + 1]++;
    for (int g = 0; g < G; ++g) gsize[g + 1] += gsize[g];
    const i64 N = gsize[G];
    if (N >= (i64(1) << 21)) throw std::invalid_argument("the GPU engine takes fewer than 2^21 included rows");
    std::vector<i64> perm(N);
    {
        std::vector<i64> pos(gsize.begin(), gsize.end() - 1);
        for (i64 r = 0; r < R; ++r)
            if (T.codes[r] >= 0) perm[pos[T.codes[r]]++] = r;
    }
    const float* f32 = static_cast<const float*>(M.data);
    const double* f64 = static_cast<const double*>(M.data);
    const int32_t* i32 = static_cast<const int32_t*>(M.indices);
    const int64_t* ix64 = static_cast<const int64_t*>(M.indices);
    auto val_at = [&](i64 q) { return M.f64 ? f64[q] : static_cast<double>(f32[q]); };
    // stored values per row (dense: the nonzero ones)
    std::vector<i64> roff(N + 1, 0);
    if (M.dense) {
#pragma omp parallel for num_threads(nthr) schedule(dynamic, 256)
        for (i64 p = 0; p < N; ++p) {
            const i64 r = perm[p];
            i64 c = 0;
            for (i64 j = 0; j < ng; ++j) c += val_at(r * M.ld + j) != 0;
            roff[p + 1] = c;
        }
    } else {
        for (i64 p = 0; p < N; ++p) {
            const i64 n = M.indptr[perm[p] + 1] - M.indptr[perm[p]];
            if (n > ng) return E_UNSORTED;  // a column twice (and a chunk below must hold a whole row)
            roff[p + 1] = n;
        }
    }
    for (i64 p = 0; p < N; ++p) roff[p + 1] += roff[p];
    const i64 nnz = roff[N];
    std::vector<i64> gentry(G + 1);
    for (int g = 0; g <= G; ++g) gentry[g] = roff[gsize[g]];
    // rows per cluster and per grouping
    std::vector<i64> csize(NC > 0 ? NC : 1, 0), uN(K > 0 ? K : 1, 0);
    for (int k = 0; k < K; ++k)
        for (i64 q = T.gr_ptr[k]; q < T.gr_ptr[k + 1]; ++q) {
            for (i64 m = T.cl_ptr[q]; m < T.cl_ptr[q + 1]; ++m)
                for (int g = T.cl_run[2 * m]; g < T.cl_run[2 * m + 1]; ++g) csize[q] += gsize[g + 1] - gsize[g];
            uN[k] += csize[q];
        }
    double tp[8] = {now()};  // profile marks
    int np = 1;
    auto mark = [&]() {
        if (T.profile) ck(cudaDeviceSynchronize(), "synchronize");
        tp[np++] = now();
    };

    // 2. device: the packed values, chunk by chunk (packed by the host threads into one pinned buffer while the other
    // goes up and is counted), then each gene's levels, group by group
    int dev = 0, sms = 0, smem_optin = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "attribute");
    ck(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev), "attribute");
    // one call at a time per process: the pinned buffers are shared, and two calls must not hold the device memory of
    // both while one waits. On every way out the stream is drained before the lock goes: no copy from a pinned buffer
    // may still run when the next call fills it.
    std::lock_guard<std::mutex> lock(one_call);
    {  // EXPERIMENT: the device's default pool keeps up to ECA_DEG_GPU_KEEP bytes between calls (default: all)
        cudaMemPool_t pool;
        ck(cudaDeviceGetDefaultMemPool(&pool, dev), "memory pool");
        const char* k = std::getenv("ECA_DEG_GPU_KEEP");
        unsigned long long keep = k ? std::strtoull(k, nullptr, 10) : ~0ull;
        ck(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep), "memory pool");
    }
    struct Drain {
        ~Drain() { cudaStreamSynchronize(0); }
    } drain;
    DBuf<u32> dpacked;
    DBuf<u16> dlev;
    DBuf<i64> dgentry, dtotal, dgstart;
    DBuf<int> dcnt;
    if (!M.on_device) dpacked.alloc(nnz, "device memory for the values");  // a matrix on the device is read twice instead
    upload(dgentry, gentry.data(), G + 1, "copy the group offsets");
    dcnt.alloc(static_cast<i64>(G) * ng, "device memory for the counts per group and gene");
    ck(cudaMemset(dcnt.p, 0, static_cast<size_t>(G) * ng * sizeof(int)), "memset");
    const i64 CH = i64(1) << 24;  // values per chunk (64 MB): a row has at most 65,536
    HBuf* hb = pinned;
    Events fr;  // fr.e[b]: buffer b's upload done
    for (int b = 0; b < 2; ++b)
        if (!hb[b].p) hb[b].alloc(static_cast<size_t>(CH) * sizeof(u32), "pinned host memory");
    mark();
    int err = 0, maxl = 0;
    const double lpu = T.levels_per_unit;
    double pack_s = 0;
    DBuf<i64> dperm, dptr, dgsz;  // a matrix on the device: rows in group order, its indptr, the groups' first rows
    DBuf<int> dflag;
    auto csr = [&](bool scatter) {  // count (structure checked) or scatter (values checked): the error and highest level
        auto go = M.f64 ? (M.idx64 ? launch_csr<double, int64_t> : launch_csr<double, int32_t>)
                        : (M.idx64 ? launch_csr<float, int64_t> : launch_csr<float, int32_t>);
        if (N > 0) go(scatter, M.data, M.indices, dptr.p, dperm.p, N, dgsz.p, G, static_cast<int>(ng), lpu, dcnt.p,
                      dgstart.p, dlev.p, dflag.p);
        ck(cudaGetLastError(), scatter ? "scatter" : "count");
        int fl[2];
        ck(cudaMemcpy(fl, dflag.p, sizeof fl, cudaMemcpyDeviceToHost), "flags");
        err = fl[0];
        maxl = fl[1];
    };
    // a matrix on the device by chunks of rows when two 16-bit cursors per gene fit in a block's shared memory
    const size_t csmem = static_cast<size_t>((ng + 1) / 2) * sizeof(unsigned int);
    const char* chunk_env = std::getenv("ECA_DEG_GPU_CHUNK");  // 0: the global cursors (tests, benchmarks)
    const bool chunked = M.on_device && csmem <= static_cast<size_t>(smem_optin) && !(chunk_env && chunk_env[0] == '0');
    int nch = 0;
    std::vector<i64> crow, cfirst;
    DBuf<i64> dcrow, dcfirst;
    DBuf<int> dccnt;
    auto chunk = [&](bool scatter) {
        auto go = M.f64 ? (M.idx64 ? launch_chunk<double, int64_t> : launch_chunk<double, int32_t>)
                        : (M.idx64 ? launch_chunk<float, int64_t> : launch_chunk<float, int32_t>);
        if (nch > 0) go(scatter, M.data, M.indices, dptr.p, dperm.p, dcrow.p, nch, static_cast<int>(ng), lpu, dccnt.p,
                        dgstart.p, dlev.p, dflag.p, csmem);
        ck(cudaGetLastError(), scatter ? "scatter" : "count");
        int fl[2];
        ck(cudaMemcpy(fl, dflag.p, sizeof fl, cudaMemcpyDeviceToHost), "flags");
        err = fl[0];
        maxl = fl[1];
    };
    if (M.on_device) {  // the caller's CSR on this device: counted here, scattered after the scan
        if (M.dense) throw std::invalid_argument("a matrix on the GPU must be CSR");
        ck(cudaDeviceSynchronize(), "synchronize");  // the caller's work on its arrays
        upload(dperm, perm.data(), N, "upload");
        upload(dptr, M.indptr, R + 1, "upload");
        upload(dgsz, gsize.data(), G + 1, "upload");
        upload(dflag, std::vector<int>(2, 0).data(), 2, "upload");
        if (chunked) {
            // rows per chunk: about 8 chunks per SM over the included rows, between 64 and 4,096
            const i64 CR = std::max<i64>(64, std::min<i64>(4096, N / (8 * static_cast<i64>(std::max(sms, 1)))));
            cfirst.assign(G + 1, 0);
            crow.push_back(0);
            for (int g = 0; g < G; ++g) {
                cfirst[g] = static_cast<i64>(crow.size()) - 1;
                for (i64 p = gsize[g]; p < gsize[g + 1];) {
                    p = std::min(p + CR, gsize[g + 1]);
                    crow.push_back(p);
                }
            }
            nch = static_cast<int>(crow.size()) - 1;
            cfirst[G] = nch;
            upload(dcrow, crow.data(), nch + 1, "upload");
            upload(dcfirst, cfirst.data(), G + 1, "upload");
            dccnt.alloc(static_cast<i64>(nch) * ng, "device memory for the counts per chunk and gene");
            static size_t set_for = 0;  // the shared memory attribute, per size (calls are serialized)
            if (set_for != csmem) {
                auto f = M.f64 ? (M.idx64 ? chunk_smem<double, int64_t> : chunk_smem<double, int32_t>)
                               : (M.idx64 ? chunk_smem<float, int64_t> : chunk_smem<float, int32_t>);
                f(csmem);
                set_for = csmem;
            }
            chunk(false);
        } else {
            csr(false);
        }
    }
    for (i64 p0 = 0, c = 0; !M.on_device && p0 < N; ++c) {
        const i64 p1 = std::upper_bound(roff.begin() + p0 + 1, roff.end(), roff[p0] + CH) - roff.begin() - 1;
        const int b = static_cast<int>(c & 1);
        if (c >= 2) ck(cudaEventSynchronize(fr.e[b]), "synchronize");
        const double tq = now();
        u32* buf = reinterpret_cast<u32*>(hb[b].p);
        if (M.dense) {
#pragma omp parallel for num_threads(nthr) schedule(dynamic, 64) reduction(| : err) reduction(max : maxl)
            for (i64 p = p0; p < p1; ++p) {
                const i64 r = perm[p];
                u32* out = buf + (roff[p] - roff[p0]);
                for (i64 j = 0; j < ng; ++j) {
                    const double x = val_at(r * M.ld + j);
                    if (x == 0) continue;
                    const u32 l = level_of(x, lpu, err);
                    maxl = std::max(maxl, static_cast<int>(l));
                    *out++ = static_cast<u32>(j) << 16 | l;
                }
            }
        } else {
            const i64* pp = perm.data();
            const i64* ro = roff.data();
            err = M.f64 ? (M.idx64 ? pack_sparse(f64, ix64, M.indptr, pp, ro, p0, p1, ng, lpu, buf, nthr, maxl)
                                   : pack_sparse(f64, i32, M.indptr, pp, ro, p0, p1, ng, lpu, buf, nthr, maxl))
                        : (M.idx64 ? pack_sparse(f32, ix64, M.indptr, pp, ro, p0, p1, ng, lpu, buf, nthr, maxl)
                                   : pack_sparse(f32, i32, M.indptr, pp, ro, p0, p1, ng, lpu, buf, nthr, maxl));
        }
        pack_s += now() - tq;
        if (err) break;
        const i64 v0 = roff[p0], v1 = roff[p1];
        if (v1 > v0) {
            ck(cudaMemcpyAsync(dpacked.p + v0, hb[b].p, (v1 - v0) * sizeof(u32), cudaMemcpyHostToDevice, 0), "upload");
            ck(cudaEventRecord(fr.e[b], 0), "event");
            count_kernel<<<static_cast<int>((v1 - v0 + TILE - 1) / TILE), NT>>>(dpacked.p, dgentry.p, G, v0, v1,
                                                                                static_cast<int>(ng), dcnt.p);
            ck(cudaGetLastError(), "count");
        }
        p0 = p1;
    }
    auto named = [&]() {  // the CPU's error: a copy of a matrix on the device to name it
        ck(cudaDeviceSynchronize(), "synchronize");
        if (!M.on_device) return name_error(M, perm, ng, lpu);
        const i64 n = M.indptr[R], vs = M.f64 ? 8 : 4, is = M.idx64 ? 8 : 4;
        std::vector<char> hd(n * vs + 1), hi(n * is + 1);
        ck(cudaMemcpy(hd.data(), M.data, n * vs, cudaMemcpyDeviceToHost), "copy the matrix");
        ck(cudaMemcpy(hi.data(), M.indices, n * is, cudaMemcpyDeviceToHost), "copy the matrix");
        Matrix H = M;
        H.data = hd.data();
        H.indices = hi.data();
        H.on_device = false;
        return name_error(H, perm, ng, lpu);
    };
    if (err) return named();
    mark();
    dtotal.alloc(ng + 1, "gene totals");
    ck(cudaMemset(dtotal.p, 0, (ng + 1) * sizeof(i64)), "memset");
    if (ng > 0) colscan_kernel<<<static_cast<int>((ng + 255) / 256), 256>>>(chunked ? dccnt.p : dcnt.p, chunked ? nch : G,
                                                                            static_cast<int>(ng), dtotal.p);
    ck(cudaGetLastError(), "scan");
    dgstart.alloc(ng + 1, "gene starts");
    size_t tb = 0;
    ck(cub::DeviceScan::ExclusiveSum(nullptr, tb, dtotal.p, dgstart.p, ng + 1), "scan (size)");
    {
        DBuf<char> tmp;
        tmp.alloc(static_cast<i64>(tb), "device memory for the scan");
        ck(cub::DeviceScan::ExclusiveSum(tmp.p, tb, dtotal.p, dgstart.p, ng + 1), "scan");
    }
    dlev.alloc(nnz, "device memory for the levels");
    if (chunked) {
        chunk(true);
        if (err) return named();
        if (static_cast<i64>(G) * ng > 0)
            gend_kernel<<<static_cast<int>((static_cast<i64>(G) * ng + 255) / 256), 256>>>(
                dccnt.p, dtotal.p, dcfirst.p, G, nch, static_cast<int>(ng), dcnt.p);
        ck(cudaGetLastError(), "group ends");
        dccnt.release();
    } else if (M.on_device) {
        csr(true);
        if (err) return named();
    } else if (nnz > 0) {
        scatter_kernel<<<static_cast<int>((nnz + TILE - 1) / TILE), NT>>>(dpacked.p, dgentry.p, G, nnz,
                                                                          static_cast<int>(ng), dcnt.p, dgstart.p, dlev.p);
    }
    ck(cudaGetLastError(), "scatter");
    dpacked.release();
    dtotal.release();
    mark();

    // 3. per gene
    DBuf<int> dcl_run, dtarget, drest, djob_ref, djob_cmp, dscratch, dnext, dnz1, dnz2;
    DBuf<i64> dsize, duN, dcl_ptr, dgr_ptr, dgr_rest, dgr_job, djob_ref_ptr, djob_cmp_ptr;
    DBuf<double> dz;
    DBuf<float> dm1, dm2;
    const i64 n_runs = T.cl_ptr[NC], n_rest = T.gr_rest_ptr[K], n_jobs = T.gr_job_ptr[K];
    upload(dsize, csize.data(), static_cast<i64>(csize.size()), "upload");
    upload(duN, uN.data(), static_cast<i64>(uN.size()), "upload");
    upload(dcl_ptr, T.cl_ptr, NC + 1, "upload");
    upload(dcl_run, T.cl_run, 2 * n_runs, "upload");
    upload(dgr_ptr, T.gr_ptr, K + 1, "upload");
    upload(dgr_rest, T.gr_rest_ptr, K + 1, "upload");
    upload(dgr_job, T.gr_job_ptr, K + 1, "upload");
    upload(dtarget, T.target, C, "upload");
    upload(drest, T.rest, n_rest, "upload");
    upload(djob_ref_ptr, T.job_ref_ptr, n_jobs + 1, "upload");
    upload(djob_ref, T.job_ref, T.job_ref_ptr[n_jobs], "upload");
    upload(djob_cmp_ptr, T.job_cmp_ptr, n_jobs + 1, "upload");
    upload(djob_cmp, T.job_cmp, T.job_cmp_ptr[n_jobs], "upload");
    const i64 no = ng * C;
    dz.alloc(no, "device memory for the results");
    dnz1.alloc(no, "device memory for the results");
    dnz2.alloc(no, "device memory for the results");
    dm1.alloc(no, "device memory for the results");
    dm2.alloc(no, "device memory for the results");
    ck(cudaMemset(dz.p, 0, no * sizeof(double)), "memset");
    ck(cudaMemset(dnz1.p, 0, no * sizeof(int)), "memset");
    ck(cudaMemset(dnz2.p, 0, no * sizeof(int)), "memset");
    ck(cudaMemset(dm1.p, 0, no * sizeof(float)), "memset");
    ck(cudaMemset(dm2.p, 0, no * sizeof(float)), "memset");
    // the genes in slices: a slice's results (gene-major, so one range) go down while the next slices are computed
    const char* sl_env = std::getenv("ECA_DEG_GPU_SLICES");  // EXPERIMENT
    const int S = sl_env ? std::max(1, std::atoi(sl_env)) : 1;
    upload(dnext, std::vector<int>(S, 0).data(), S, "upload");
    Dev d{};
    d.G = G;
    d.K = K;
    d.C = C;
    d.NC = NC;
    d.n_genes = static_cast<int>(ng);
    d.Lmax = maxl + 1;
    d.N = N;
    d.size = dsize.p;
    d.uN = duN.p;
    d.cl_ptr = dcl_ptr.p;
    d.gr_ptr = dgr_ptr.p;
    d.gr_rest_ptr = dgr_rest.p;
    d.gr_job_ptr = dgr_job.p;
    d.job_ref_ptr = djob_ref_ptr.p;
    d.job_cmp_ptr = djob_cmp_ptr.p;
    d.cl_run = dcl_run.p;
    d.target = dtarget.p;
    d.rest = drest.p;
    d.job_ref = djob_ref.p;
    d.job_cmp = djob_cmp.p;
    d.tie = T.tie_correct;
    d.lpu = lpu;
    d.lev = dlev.p;
    d.gstart = dgstart.p;
    d.gend = dcnt.p;
    d.z = dz.p;
    d.nz1 = dnz1.p;
    d.nz2 = dnz2.p;
    d.m1 = dm1.p;
    d.m2 = dm2.p;
    d.jobs = n_jobs > 0;
    d.tie_ha = d.jobs && d.tie;
    d.scr_ints = static_cast<i64>(2 + (d.jobs ? 2 : 0) + (d.tie_ha ? NW : 0)) * d.Lmax + G + 1;
    const size_t smem = static_cast<size_t>(d.scr_ints) * sizeof(int);
    int blocks = sms * 4;
    d.use_shared = smem + sizeof(Shared) <= static_cast<size_t>(smem_optin);
    if (d.use_shared) {
        ck(cudaFuncSetAttribute(genes_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)),
           "shared memory");
        int per_sm = 0;
        ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, genes_kernel, NT, smem), "occupancy");
        blocks = sms * std::max(per_sm, 1);
    } else {
        blocks = static_cast<int>(std::min<i64>(blocks, std::max<i64>(ng, 1)));  // scratch for the blocks that run
        dscratch.alloc(static_cast<i64>(blocks) * d.scr_ints, "device scratch");
        d.scratch = dscratch.p;
    }
    blocks = static_cast<int>(std::min<i64>(blocks, std::max<i64>(ng, 1)));
    mark();
    std::vector<int> jcut(S + 1);
    for (int s = 0; s <= S; ++s) jcut[s] = static_cast<int>(ng * s / S);
    struct Stream {
        cudaStream_t s = nullptr;
        std::vector<cudaEvent_t> ev;
        ~Stream() {
            for (auto e : ev) cudaEventDestroy(e);
            if (s) cudaStreamDestroy(s);
        }
    } cs;
    ck(cudaStreamCreateWithFlags(&cs.s, cudaStreamNonBlocking), "stream");
    for (int s = 0; s < S; ++s) {
        cudaEvent_t e;
        ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
        cs.ev.push_back(e);
        if (ng > 0 && C > 0 && jcut[s + 1] > jcut[s])
            genes_kernel<<<std::min(blocks, jcut[s + 1] - jcut[s]), NT, d.use_shared ? smem : 0>>>(d, dnext.p + s,
                                                                                                    jcut[s], jcut[s + 1]);
        ck(cudaGetLastError(), "genes");
        ck(cudaEventRecord(e, 0), "event");
    }
    touch(O.z, no * static_cast<i64>(sizeof(double)), nthr);
    touch(O.nz1, no * static_cast<i64>(sizeof(int)), nthr);
    touch(O.nz2, no * static_cast<i64>(sizeof(int)), nthr);
    touch(O.mean1, no * static_cast<i64>(sizeof(float)), nthr);
    touch(O.mean2, no * static_cast<i64>(sizeof(float)), nthr);
    mark();
    for (int s = 0; s < S; ++s) {
        ck(cudaStreamWaitEvent(cs.s, cs.ev[s], 0), "wait");
        const i64 a = static_cast<i64>(jcut[s]) * C, n = static_cast<i64>(jcut[s + 1] - jcut[s]) * C;
        download(O.z + a, dz.p + a, n, hb, fr, nthr, cs.s);
        download(O.nz1 + a, dnz1.p + a, n, hb, fr, nthr, cs.s);
        download(O.nz2 + a, dnz2.p + a, n, hb, fr, nthr, cs.s);
        download(O.mean1 + a, dm1.p + a, n, hb, fr, nthr, cs.s);
        download(O.mean2 + a, dm2.p + a, n, hb, fr, nthr, cs.s);
    }
    mark();
    if (T.profile) {  // the device frees, timed (otherwise the buffers go at the return)
        for (auto* x : {&dlev}) x->release();
        for (auto* x : {&dgentry, &dtotal, &dgstart, &dperm, &dptr, &dgsz, &dsize, &duN, &dcl_ptr, &dgr_ptr, &dgr_rest,
                        &dgr_job, &djob_ref_ptr, &djob_cmp_ptr, &dcrow, &dcfirst})
            x->release();
        for (auto* x : {&dccnt, &dcnt, &dflag, &dcl_run, &dtarget, &drest, &djob_ref, &djob_cmp, &dscratch, &dnext, &dnz1, &dnz2})
            x->release();
        dz.release();
        dm1.release();
        dm2.release();
        mark();
    }
    if (T.profile)
        std::fprintf(stderr,
                     "eca_deg gpu: %d threads, %lld rows, %lld genes, %lld values, L %d, %s scratch, %d blocks: "
                     "total %.3fs, prep %.3fs, alloc %.3fs, pack+upload+count %.3fs (pack %.3fs), layout %.3fs, "
                     "setup %.3fs, genes %.3fs, download %.3fs, free %.3fs; cudaMalloc %.3fs in all\n",
                     nthr, static_cast<long long>(N), static_cast<long long>(ng), static_cast<long long>(nnz),
                     d.Lmax, d.use_shared ? "shared" : "global", blocks, tp[np - 1] - t0, tp[0] - t0, tp[1] - tp[0],
                     tp[2] - tp[1], pack_s, tp[3] - tp[2], tp[4] - tp[3], tp[5] - tp[4], tp[6] - tp[5], tp[7] - tp[6], alloc_s);
    return 0;
}

}  // namespace
}  // namespace gpu
}  // namespace ed

// Error bits as the CPU engine's; E_GPU with the message for a CUDA failure or a limit of this version.
extern "C" __attribute__((visibility("default"))) int ed_gpu_run(const ed::Matrix* m, const ed::Tests* t,
                                                                 const ed::Out* o, char* msg, int msg_len) {
    try {
        return ed::gpu::run(*m, *t, *o);
    } catch (const std::bad_alloc&) {
        return ed::E_MEMORY;
    } catch (const std::exception& e) {
        std::snprintf(msg, msg_len, "%s", e.what());
        return ed::E_GPU;
    }
}
