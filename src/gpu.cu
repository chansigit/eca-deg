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
#include "emath.hpp"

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

template <class T>
struct DBuf {  // device array
    T* p = nullptr;
    DBuf() = default;
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    ~DBuf() { release(); }
    void alloc(i64 n, const char* what) {
        release();
        ck(cudaMalloc(&p, (n > 0 ? n : 1) * sizeof(T)), what);
    }
    void release() {
        if (p) cudaFree(p);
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
    cudaEvent_t e[2];
    Events() {
        for (auto& x : e) ck(cudaEventCreateWithFlags(&x, cudaEventDisableTiming), "cudaEventCreate");
    }
    ~Events() {
        for (auto& x : e) cudaEventDestroy(x);
    }
};
// Device to host through the two pinned buffers, piece by piece; nthr threads copy each piece into the caller's array
// (whose pages are touched for the first time there, in parallel) while the next piece comes down.
template <class T>
void download(T* dst, const T* src, i64 n, HBuf* hb, Events& ev, int nthr) {
    const i64 per = static_cast<i64>(hb[0].cap / sizeof(T)), pieces = (n + per - 1) / per;
    auto issue = [&](i64 k) {
        const i64 a = k * per;
        ck(cudaMemcpyAsync(hb[k & 1].p, src + a, std::min(per, n - a) * sizeof(T), cudaMemcpyDeviceToHost, 0),
           "copy the results");
        ck(cudaEventRecord(ev.e[k & 1], 0), "event");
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
__device__ __forceinline__ T warp_sum(T v) {
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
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

// A CSR matrix already on the device, packed there: a warp per included row (row p of the group order to
// out[roff[p]...]), the host packing's branch-free level and its checks raised as flag[0]; flag[1] the highest level.
template <class V, class I>
__global__ void __launch_bounds__(NT) pack_kernel(const V* data, const I* idx, const i64* ptr, const i64* perm,
                                                  const i64* roff, i64 N, i64 ng, double lpu, u32* out, int* flag) {
    const i64 p = static_cast<i64>(blockIdx.x) * NW + threadIdx.x / 32;
    if (p >= N) return;  // the whole warp
    const int lane = threadIdx.x & 31;
    const i64 a = ptr[perm[p]], n = ptr[perm[p] + 1] - a;
    u32* o = out + roff[p];
    constexpr double LIM = MAX_LEVEL + 2.0;
    int bad = 0, m = 0;
    for (i64 q = lane; q < n; q += 32) {
        const double xd = static_cast<double>(data[a + q]);
        double v = xd * lpu + 0.5;
        v = v < LIM ? v : LIM;
        const double lo = xd != 0.0 ? 1.0 : 0.0;
        v = v > lo ? v : lo;
        const int l = static_cast<int>(v);
        m = l > m ? l : m;
        const i64 j = static_cast<i64>(idx[a + q]);
        bad |= (xd < 0.0) | (j < 0) | (j >= ng) | (q > 0 && j <= static_cast<i64>(idx[a + q - 1]));
        o[q] = static_cast<u32>(j) << 16 | static_cast<u32>(l);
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
void launch_pack(const void* data, const void* idx, const i64* ptr, const i64* perm, const i64* roff, i64 N, i64 ng,
                 double lpu, u32* out, int* flag) {
    pack_kernel<V, I><<<static_cast<int>((N + NW - 1) / NW), NT>>>(static_cast<const V*>(data), static_cast<const I*>(idx),
                                                                   ptr, perm, roff, N, ng, lpu, out, flag);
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

__global__ void __launch_bounds__(NT) genes_kernel(Dev d, int* next) {
    extern __shared__ int4 dyn[];
    __shared__ Shared sh;
    const int Lm = d.Lmax, G = d.G;
    int* base = d.use_shared ? reinterpret_cast<int*>(dyn) : d.scratch + static_cast<i64>(blockIdx.x) * d.scr_ints;
    int* h = base;
    int* w = h + Lm;
    int* hr = w + Lm;
    int* wr = hr + Lm;
    int* ha = wr + Lm;  // NW histograms, kept zero between uses
    int* go = ha + NW * Lm;
    for (int i = threadIdx.x; i < NW * Lm; i += NT) ha[i] = 0;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int* haw = ha + warp * Lm;
    __syncthreads();
    for (;;) {
        if (threadIdx.x == 0) sh.j = atomicAdd(next, 1);
        __syncthreads();
        const int j = sh.j;
        if (j >= d.n_genes) break;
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
                for (i64 r = d.gr_rest_ptr[k] + warp; r < d.gr_rest_ptr[k + 1]; r += NW) {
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
                    if (lane == 0) {
                        const i64 na = d.size[q], nr = d.uN[k] - na;
                        u2 += (na - sc) * static_cast<i64>(w[0]) - na * na;
                        put(d, j, ci, u2, na, nr, ties, nz, U_nz - nz, lsq, U_lsum - lsq);
                    }
                }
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
                for (i64 m = d.job_cmp_ptr[jb] + warp; m < d.job_cmp_ptr[jb + 1]; m += NW) {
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
                    if (lane == 0) {
                        const i64 na = d.size[q];
                        u64 ties = tiesr;
                        if (d.tie) {
                            const u64 x0 = static_cast<u64>(hr[0]) + static_cast<u64>(haw[0]);
                            const u64 x1 = x0 + static_cast<u64>(na - sc);  // the zeros not stored
                            ties += dt + (f3(x1) - f3(x0));
                        }
                        u2 += (na - sc) * static_cast<i64>(wr[0]);
                        put(d, j, ci, u2, na, nr, ties, nz, nzr, lsq, lsr_all);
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

// The caller's fresh result pages, touched by nthr threads while the device works (the copies then do not fault).
void touch(void* p, i64 bytes, int nthr) {
    char* c = static_cast<char*>(p);
#pragma omp parallel for num_threads(nthr) schedule(static)
    for (i64 i = 0; i < bytes; i += 4096) c[i] = 0;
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

int run(const Matrix& M, const Tests& T, Out& O) {  // O.device written (keep_device)
    const double t0 = now();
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
        for (i64 p = 0; p < N; ++p) roff[p + 1] = M.indptr[perm[p] + 1] - M.indptr[perm[p]];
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
    DBuf<u32> dpacked;
    DBuf<u16> dlev;
    DBuf<i64> dgentry, dtotal, dgstart;
    DBuf<int> dcnt;
    dpacked.alloc(nnz, "device memory for the values");
    upload(dgentry, gentry.data(), G + 1, "copy the group offsets");
    dcnt.alloc(static_cast<i64>(G) * ng, "device memory for the counts per group and gene");
    ck(cudaMemset(dcnt.p, 0, static_cast<size_t>(G) * ng * sizeof(int)), "memset");
    const i64 CH = i64(1) << 24;  // values per chunk (64 MB): a row has at most 65,536
    std::lock_guard<std::mutex> lock(one_call);
    HBuf* hb = pinned;
    Events fr;  // fr.e[b]: buffer b's upload done
    for (int b = 0; b < 2; ++b)
        if (!hb[b].p) hb[b].alloc(static_cast<size_t>(CH) * sizeof(u32), "pinned host memory");
    mark();
    int err = 0, maxl = 0;
    const double lpu = T.levels_per_unit;
    double pack_s = 0;
    if (M.on_device) {  // the caller's CSR on this device: packed there, then counted
        if (M.dense) throw std::invalid_argument("a matrix on the GPU must be CSR");
        ck(cudaDeviceSynchronize(), "synchronize");  // the caller's work on its arrays
        DBuf<i64> dperm, droff, dptr;
        DBuf<int> dflag;
        upload(dperm, perm.data(), N, "upload");
        upload(droff, roff.data(), N + 1, "upload");
        upload(dptr, M.indptr, R + 1, "upload");
        upload(dflag, std::vector<int>(2, 0).data(), 2, "upload");
        auto go = M.f64 ? (M.idx64 ? launch_pack<double, int64_t> : launch_pack<double, int32_t>)
                        : (M.idx64 ? launch_pack<float, int64_t> : launch_pack<float, int32_t>);
        if (N > 0) go(M.data, M.indices, dptr.p, dperm.p, droff.p, N, ng, lpu, dpacked.p, dflag.p);
        ck(cudaGetLastError(), "pack");
        int fl[2];
        ck(cudaMemcpy(fl, dflag.p, sizeof fl, cudaMemcpyDeviceToHost), "flags");
        err = fl[0];
        maxl = fl[1];
        if (!err && nnz > 0)
            count_kernel<<<static_cast<int>((nnz + TILE - 1) / TILE), NT>>>(dpacked.p, dgentry.p, G, 0, nnz,
                                                                           static_cast<int>(ng), dcnt.p);
        ck(cudaGetLastError(), "count");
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
    if (err) {
        ck(cudaDeviceSynchronize(), "synchronize");
        if (!M.on_device) return name_error(M, perm, ng, lpu);
        const i64 n = M.indptr[R], vs = M.f64 ? 8 : 4, is = M.idx64 ? 8 : 4;  // a copy to name it
        std::vector<char> hd(n * vs + 1), hi(n * is + 1);
        ck(cudaMemcpy(hd.data(), M.data, n * vs, cudaMemcpyDeviceToHost), "copy the matrix");
        ck(cudaMemcpy(hi.data(), M.indices, n * is, cudaMemcpyDeviceToHost), "copy the matrix");
        Matrix H = M;
        H.data = hd.data();
        H.indices = hi.data();
        H.on_device = false;
        return name_error(H, perm, ng, lpu);
    }
    mark();
    dtotal.alloc(ng + 1, "gene totals");
    ck(cudaMemset(dtotal.p, 0, (ng + 1) * sizeof(i64)), "memset");
    if (ng > 0) colscan_kernel<<<static_cast<int>((ng + 255) / 256), 256>>>(dcnt.p, G, static_cast<int>(ng), dtotal.p);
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
    if (nnz > 0)
        scatter_kernel<<<static_cast<int>((nnz + TILE - 1) / TILE), NT>>>(dpacked.p, dgentry.p, G, nnz,
                                                                          static_cast<int>(ng), dcnt.p, dgstart.p, dlev.p);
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
    upload(dnext, std::vector<int>(1, 0).data(), 1, "upload");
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
    d.scr_ints = static_cast<i64>(4 + NW) * d.Lmax + G + 1;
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
        dscratch.alloc(static_cast<i64>(blocks) * d.scr_ints, "device scratch");
        d.scratch = dscratch.p;
    }
    blocks = static_cast<int>(std::min<i64>(blocks, std::max<i64>(ng, 1)));
    mark();
    if (ng > 0 && C > 0) genes_kernel<<<blocks, NT, d.use_shared ? smem : 0>>>(d, dnext.p);
    ck(cudaGetLastError(), "genes");
    touch(O.z, no * static_cast<i64>(sizeof(double)), nthr);
    touch(O.nz1, no * static_cast<i64>(sizeof(int)), nthr);
    touch(O.nz2, no * static_cast<i64>(sizeof(int)), nthr);
    touch(O.mean1, no * static_cast<i64>(sizeof(float)), nthr);
    touch(O.mean2, no * static_cast<i64>(sizeof(float)), nthr);
    mark();
    download(O.z, dz.p, no, hb, fr, nthr);
    download(O.nz1, dnz1.p, no, hb, fr, nthr);
    download(O.nz2, dnz2.p, no, hb, fr, nthr);
    download(O.mean1, dm1.p, no, hb, fr, nthr);
    download(O.mean2, dm2.p, no, hb, fr, nthr);
    if (T.keep_device) {  // the caller's now (gpu_free)
        O.device[0] = dz.p;
        O.device[1] = dnz1.p;
        O.device[2] = dnz2.p;
        O.device[3] = dm1.p;
        O.device[4] = dm2.p;
        dz.p = nullptr;
        dnz1.p = dnz2.p = nullptr;
        dm1.p = dm2.p = nullptr;
    }
    mark();
    if (T.profile)
        std::fprintf(stderr,
                     "eca_deg gpu: %d threads, %lld rows, %lld genes, %lld values, L %d, %s scratch, %d blocks: "
                     "total %.3fs, prep %.3fs, alloc %.3fs, pack+upload+count %.3fs (pack %.3fs), layout %.3fs, "
                     "setup %.3fs, genes %.3fs, download %.3fs\n",
                     nthr, static_cast<long long>(N), static_cast<long long>(ng), static_cast<long long>(nnz),
                     d.Lmax, d.use_shared ? "shared" : "global", blocks, tp[np - 1] - t0, tp[0] - t0, tp[1] - tp[0],
                     tp[2] - tp[1], pack_s, tp[3] - tp[2], tp[4] - tp[3], tp[5] - tp[4], tp[6] - tp[5]);
    return 0;
}


// ---- The result table (table.cpp's, the same bytes): per batch of comparisons, keys of |z| and z per gene, two
// stable segmented sorts (genes by |z| descending, by z descending, ties by gene index), one block per comparison for
// BH (a reverse scan over the |z| order: each position's block end and the running minimum of p * m / rank over
// block ends, from 1), then the output rows. emath.hpp's functions, as on the CPU.

__device__ __forceinline__ u64 bits_of(double x) { return static_cast<u64>(__double_as_longlong(x)); }
__device__ __forceinline__ double of_bits(u64 u) { return __longlong_as_double(static_cast<long long>(u)); }

// keys of comparisons [c0, c0 + B): |z| descending as ascending ~bits(|z|); z descending (-0 as +0) as table.cpp
__global__ void tkeys_kernel(const double* z, i64 ld, i64 c0, int m, i64 n, u64* ka, u64* kz, int* g1, int* g2,
                             int* off, int B) {
    for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < n; i += static_cast<i64>(gridDim.x) * blockDim.x) {
        const i64 c = i / m;
        const int g = static_cast<int>(i - c * m);
        const double v = z[g * ld + c0 + c];
        ka[i] = ~bits_of(fabs(v));
        const u64 u = bits_of(v == 0.0 ? 0.0 : v);
        kz[i] = ~((u >> 63) ? ~u : (u | (u64(1) << 63)));
        g1[i] = g;
        g2[i] = g;
        if (g == 0) off[c] = static_cast<int>(c * m);
        if (i == n - 1) off[B] = static_cast<int>(n);
    }
}

struct QE {  // running minimum of the BH terms, and the nearest block end at or after a position
    double q;
    int e;
};
struct QEMin {
    __device__ __forceinline__ QE operator()(const QE& a, const QE& b) const {
        return {b.q < a.q ? b.q : a.q, b.e < a.e ? b.e : a.e};
    }
};
struct QEPrefix {  // carried from the tile after (positions beyond it)
    QE run;
    __device__ QE operator()(QE agg) {
        const QE old = run;
        run = QEMin()(old, agg);
        return old;
    }
};

constexpr int BH_IT = 4, BH_TILE = NT * BH_IT;
__global__ void __launch_bounds__(NT) bh_kernel(const u64* ka, const int* ga, int m, int* pos, int* be, double* pe,
                                                double* qb) {
    const i64 base = static_cast<i64>(blockIdx.x) * m;
    ka += base;
    ga += base;
    pos += base;
    be += base;
    pe += base;
    qb += base;
    for (int r = threadIdx.x; r < m; r += NT) pos[ga[r]] = r;
    using Scan = cub::BlockScan<QE, NT>;
    __shared__ typename Scan::TempStorage tmp;
    const double dm = static_cast<double>(m);
    QEPrefix pre{{1.0, 0x7fffffff}};
    for (int t0 = 0; t0 < m; t0 += BH_TILE) {  // t0: reversed position (r = m - 1 - s)
        QE v[BH_IT];
        int rr[BH_IT];
        for (int i = 0; i < BH_IT; ++i) {
            const int sidx = t0 + threadIdx.x * BH_IT + i, r = m - 1 - sidx;
            rr[i] = r;
            v[i] = {em::inf(), 0x7fffffff};
            if (r < 0) continue;
            if (r == m - 1 || ka[r + 1] != ka[r]) {
                const double a = of_bits(~ka[r]);
                const double p = a != 0.0 ? em::erfc(a * M_SQRT1_2) : 1.0;
                pe[r] = p;
                v[i] = {a != 0.0 ? p * dm / static_cast<double>(r + 1) : em::inf(), r};
            }
        }
        Scan(tmp).InclusiveScan(v, v, QEMin(), pre);
        __syncthreads();
        for (int i = 0; i < BH_IT; ++i)
            if (rr[i] >= 0) {
                qb[rr[i]] = v[i].q;
                be[rr[i]] = v[i].e;
            }
    }
}

struct TOut {  // device output columns of one batch, [c * k + j]
    int* gene;
    double *z, *p, *padj, *logfc, *pct1, *pct2;
};
__global__ void tout_kernel(const int* order, const int* pos, const int* be, const double* pe, const double* qb, int m,
                            i64 k, i64 n, const double* z, const int* nz1, const int* nz2, const float* m1,
                            const float* m2, i64 ld, i64 c0, const i64* n1, const i64* n2, TOut o) {
    for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < n; i += static_cast<i64>(gridDim.x) * blockDim.x) {
        const i64 c = i / k, j = i - c * k, s = c * m;
        const int g = order[s + j];
        const int b = be[s + pos[s + g]];
        const i64 e = g * ld + c0 + c;
        o.gene[i] = g;
        o.z[i] = z[e];
        o.p[i] = pe[s + b];
        o.padj[i] = qb[s + b];
        const double e1 = em::expm1(static_cast<double>(m1[e])), e2 = em::expm1(static_cast<double>(m2[e]));
        o.logfc[i] = em::log2((e1 + 1e-9) / (e2 + 1e-9));
        o.pct1[i] = nz1[e] / static_cast<double>(n1[c0 + c]);
        o.pct2[i] = nz2[e] / static_cast<double>(n2[c0 + c]);
    }
}

int grid_for(i64 n) { return static_cast<int>(std::min<i64>((n + NT - 1) / NT, 65535)); }

void table(const TableIn& in, const TableOut& out) {
    if (!in.on_device) throw std::invalid_argument("the GPU table reads the results on the device");
    const i64 m = in.n_genes, C = in.n_comp, k = in.k, ld = in.ld;
    const int nthr = in.n_threads > 0 ? in.n_threads : 1;
    if (C == 0 || k == 0 || m == 0) return;
    if (m >= (i64(1) << 31) / 2) throw std::invalid_argument("too many genes for the GPU table");
    std::lock_guard<std::mutex> lock(one_call);
    const char* pe = std::getenv("ECA_DEG_PROFILE");
    const bool prof = pe && *pe == '1';  // stage times to stderr (the stages then do not overlap)
    double tp = now(), t_alloc = 0, t_comp = 0, t_touch = 0, t_down = 0;
    HBuf* hb = pinned;
    const i64 CH = i64(1) << 24;
    for (int b = 0; b < 2; ++b)
        if (!hb[b].p) hb[b].alloc(static_cast<size_t>(CH) * sizeof(u32), "pinned host memory");
    Events ev;
    // comparisons per batch: what fits in half the free device memory (sort scratch about 24 bytes an element)
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const double per_cmp = static_cast<double>(m) * (8 + 8 + 4 + 4 + 4 + 4 + 4 + 4 + 8 + 8 + 24) + static_cast<double>(k) * 52;
    i64 B = std::max<i64>(1, std::min<i64>({C, static_cast<i64>(0.5 * free_b / per_cmp), ((i64(1) << 31) - 1) / m}));
    if (const char* e = std::getenv("ECA_DEG_TABLE_BATCH"); e && *e) B = std::max<i64>(1, std::min<i64>(B, std::atol(e)));  // tests
    DBuf<u64> dka_in, dka, dkz_in, dkz;
    DBuf<int> dg1, dg2, dga, dorder, dpos, dbe, doff;
    DBuf<double> dpe, dqb;
    DBuf<i64> dn1, dn2;
    const i64 E = B * m, KO = B * k;
    dka_in.alloc(E, "table keys");
    dka.alloc(E, "table keys");
    dkz_in.alloc(E, "table keys");
    dkz.alloc(E, "table keys");
    dg1.alloc(E, "table genes");
    dg2.alloc(E, "table genes");
    dga.alloc(E, "table genes");
    dorder.alloc(E, "table genes");
    dpos.alloc(E, "table positions");
    dbe.alloc(E, "table block ends");
    dpe.alloc(E, "table p");
    dqb.alloc(E, "table q");
    doff.alloc(B + 1, "table offsets");
    upload(dn1, in.n1, C, "upload");
    upload(dn2, in.n2, C, "upload");
    DBuf<int> ogene;
    DBuf<double> oz, op, opadj, olf, op1, op2;
    ogene.alloc(KO, "table output");
    oz.alloc(KO, "table output");
    op.alloc(KO, "table output");
    opadj.alloc(KO, "table output");
    olf.alloc(KO, "table output");
    op1.alloc(KO, "table output");
    op2.alloc(KO, "table output");
    size_t tb = 0, tb2 = 0;
    ck(cub::DeviceSegmentedSort::StableSortPairs(nullptr, tb, dka_in.p, dka.p, dg1.p, dga.p, static_cast<int>(E),
                                                 static_cast<int>(B), doff.p, doff.p + 1),
       "sort (size)");
    DBuf<char> tmp;
    tmp.alloc(static_cast<i64>(tb), "sort scratch");
    const TOut to{ogene.p, oz.p, op.p, opadj.p, olf.p, op1.p, op2.p};
    const double* z = in.z;
    if (prof) {
        ck(cudaDeviceSynchronize(), "synchronize");
        t_alloc = now() - tp;
    }
    for (i64 c0 = 0; c0 < C; c0 += B) {
        const i64 nb = std::min(B, C - c0), n = nb * m, no = nb * k;
        double ta = now();
        tkeys_kernel<<<grid_for(n), NT>>>(z, ld, c0, static_cast<int>(m), n, dka_in.p, dkz_in.p, dg1.p, dg2.p, doff.p,
                                          static_cast<int>(nb));
        ck(cudaGetLastError(), "table keys");
        tb2 = tb;
        ck(cub::DeviceSegmentedSort::StableSortPairs(tmp.p, tb2, dka_in.p, dka.p, dg1.p, dga.p, static_cast<int>(n),
                                                     static_cast<int>(nb), doff.p, doff.p + 1),
           "sort by |z|");
        tb2 = tb;
        ck(cub::DeviceSegmentedSort::StableSortPairs(tmp.p, tb2, dkz_in.p, dkz.p, dg2.p, dorder.p, static_cast<int>(n),
                                                     static_cast<int>(nb), doff.p, doff.p + 1),
           "sort by z");
        bh_kernel<<<static_cast<int>(nb), NT>>>(dka.p, dga.p, static_cast<int>(m), dpos.p, dbe.p, dpe.p, dqb.p);
        ck(cudaGetLastError(), "table BH");
        tout_kernel<<<grid_for(no), NT>>>(dorder.p, dpos.p, dbe.p, dpe.p, dqb.p, static_cast<int>(m), k, no, z,
                                          in.nz1, in.nz2, in.mean1, in.mean2, ld, c0, dn1.p, dn2.p, to);
        ck(cudaGetLastError(), "table rows");
        if (prof) {
            ck(cudaDeviceSynchronize(), "synchronize");
            t_comp += now() - ta;
            ta = now();
        }
        const i64 h = c0 * k;
        if (c0 == 0) {  // the caller's fresh pages, touched while the first batch runs
            touch(out.gene, C * k * static_cast<i64>(sizeof(int)), nthr);
            for (double* a : {out.z, out.p, out.padj, out.logfc, out.pct1, out.pct2})
                touch(a, C * k * static_cast<i64>(sizeof(double)), nthr);
        }
        if (prof) {
            t_touch += now() - ta;
            ta = now();
        }
        download(out.gene + h, ogene.p, no, hb, ev, nthr);
        download(out.z + h, oz.p, no, hb, ev, nthr);
        download(out.p + h, op.p, no, hb, ev, nthr);
        download(out.padj + h, opadj.p, no, hb, ev, nthr);
        download(out.logfc + h, olf.p, no, hb, ev, nthr);
        download(out.pct1 + h, op1.p, no, hb, ev, nthr);
        download(out.pct2 + h, op2.p, no, hb, ev, nthr);
        if (prof) t_down += now() - ta;
    }
    if (prof)
        std::fprintf(stderr, "eca_deg gpu table: %d threads, %lld comparisons in batches of %lld, %lld rows: alloc %.3fs, "
                     "keys+sorts+BH+rows %.3fs, touch %.3fs, download %.3fs, before the frees %.3fs\n", nthr,
                     (long long)C, (long long)B, (long long)(C * k), t_alloc, t_comp, t_touch, t_down, now() - tp);
}

}  // namespace
}  // namespace gpu
}  // namespace ed

// Error bits as the CPU engine's; E_GPU with the message for a CUDA failure or a limit of this version.
extern "C" __attribute__((visibility("default"))) int ed_gpu_run(const ed::Matrix* m, const ed::Tests* t,
                                                                 const ed::Out* o, char* msg, int msg_len) {
    try {
        return ed::gpu::run(*m, *t, *const_cast<ed::Out*>(o));
    } catch (const std::bad_alloc&) {
        return ed::E_MEMORY;
    } catch (const std::exception& e) {
        std::snprintf(msg, msg_len, "%s", e.what());
        return ed::E_GPU;
    }
}

extern "C" __attribute__((visibility("default"))) int ed_gpu_table(const ed::TableIn* in, const ed::TableOut* out,
                                                                   char* msg, int msg_len) {
    try {
        const double t0 = ed::gpu::now();
        ed::gpu::table(*in, *out);
        if (const char* pe = std::getenv("ECA_DEG_PROFILE"); pe && *pe == '1')
            std::fprintf(stderr, "eca_deg gpu table: with the frees %.3fs\n", ed::gpu::now() - t0);
        return 0;
    } catch (const std::bad_alloc&) {
        return ed::E_MEMORY;
    } catch (const std::exception& e) {
        std::snprintf(msg, msg_len, "%s", e.what());
        return ed::E_GPU;
    }
}

extern "C" __attribute__((visibility("default"))) void ed_gpu_free(void* p) {
    if (p) cudaFree(p);
}
