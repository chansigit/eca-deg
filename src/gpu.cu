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
#include <cstring>
#include <stdexcept>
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

// Per group, its values counted per gene (in shared memory when the genes fit) into cnt[g * ng + gene].
__global__ void __launch_bounds__(NT) count_kernel(const u32* packed, const i64* gentry, int G, int ng, int* cnt,
                                                   bool sh_ok) {
    extern __shared__ int4 dyn[];
    for (int g = blockIdx.x; g < G; g += gridDim.x) {
        int* out = cnt + static_cast<i64>(g) * ng;
        int* h = sh_ok ? reinterpret_cast<int*>(dyn) : out;  // global: cnt was zeroed
        if (sh_ok) {
            for (int i = threadIdx.x; i < ng; i += NT) h[i] = 0;
            __syncthreads();
        }
        for (i64 i = gentry[g] + threadIdx.x; i < gentry[g + 1]; i += NT) atomicAdd(h + (packed[i] >> 16), 1);
        if (sh_ok) {
            __syncthreads();
            for (int i = threadIdx.x; i < ng; i += NT) out[i] = h[i];
            __syncthreads();
        }
    }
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

// Per group, each level to its place: cur[g * ng + gene] (the group's start in the gene) is the cursor; it ends as
// the group's end there.
__global__ void __launch_bounds__(NT) scatter_kernel(const u32* packed, const i64* gentry, int G, int ng, int* cur,
                                                     const i64* gstart, u16* lev, bool sh_ok) {
    extern __shared__ int4 dyn[];
    for (int g = blockIdx.x; g < G; g += gridDim.x) {
        int* row = cur + static_cast<i64>(g) * ng;
        int* c = sh_ok ? reinterpret_cast<int*>(dyn) : row;
        if (sh_ok) {
            for (int i = threadIdx.x; i < ng; i += NT) c[i] = row[i];
            __syncthreads();
        }
        for (i64 i = gentry[g] + threadIdx.x; i < gentry[g + 1]; i += NT) {
            const u32 p = packed[i];
            const int gene = static_cast<int>(p >> 16);
            lev[gstart[gene] + atomicAdd(c + gene, 1)] = static_cast<u16>(p & 0xFFFFu);
        }
        if (sh_ok) {
            __syncthreads();
            for (int i = threadIdx.x; i < ng; i += NT) row[i] = c[i];
            __syncthreads();
        }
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

double now() { return omp_get_wtime(); }

int run(const Matrix& M, const Tests& T, const Out& O) {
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
    // stored values per row (dense: the nonzero ones), checks as on the CPU
    std::vector<i64> roff(N + 1, 0);
    int err = 0;
    const float* f32 = static_cast<const float*>(M.data);
    const double* f64 = static_cast<const double*>(M.data);
    const int32_t* i32 = static_cast<const int32_t*>(M.indices);
    const int64_t* ix64 = static_cast<const int64_t*>(M.indices);
    auto val_at = [&](i64 q) { return M.f64 ? f64[q] : static_cast<double>(f32[q]); };
    auto idx_at = [&](i64 q) { return M.idx64 ? ix64[q] : static_cast<i64>(i32[q]); };
#pragma omp parallel for num_threads(nthr) schedule(dynamic, 1024) reduction(| : err)
    for (i64 p = 0; p < N; ++p) {
        const i64 r = perm[p];
        if (M.dense) {
            i64 c = 0;
            for (i64 j = 0; j < ng; ++j) c += val_at(r * M.ld + j) != 0;
            roff[p + 1] = c;
        } else {
            const i64 a = M.indptr[r], b = M.indptr[r + 1];
            for (i64 q = a + 1; q < b; ++q)
                if (idx_at(q) <= idx_at(q - 1)) err |= E_UNSORTED;
            if (b > a && (idx_at(a) < 0 || idx_at(b - 1) >= ng)) err |= E_INDEX;
            roff[p + 1] = b - a;
        }
    }
    if (err & E_UNSORTED) return E_UNSORTED;
    if (err) return err;
    for (i64 p = 0; p < N; ++p) roff[p + 1] += roff[p];
    const i64 nnz = roff[N];
    std::vector<u32> packed(nnz > 0 ? nnz : 1);
    int maxl = 0;
    const double lpu = T.levels_per_unit;
#pragma omp parallel for num_threads(nthr) schedule(dynamic, 1024) reduction(| : err) reduction(max : maxl)
    for (i64 p = 0; p < N; ++p) {
        const i64 r = perm[p];
        u32* out = packed.data() + roff[p];
        if (M.dense) {
            for (i64 j = 0; j < ng; ++j) {
                const double x = val_at(r * M.ld + j);
                if (x == 0) continue;
                const u32 l = level_of(x, lpu, err);
                maxl = std::max(maxl, static_cast<int>(l));
                *out++ = static_cast<u32>(j) << 16 | l;
            }
        } else {
            for (i64 q = M.indptr[r]; q < M.indptr[r + 1]; ++q) {
                const u32 l = level_of(val_at(q), lpu, err);
                maxl = std::max(maxl, static_cast<int>(l));
                *out++ = static_cast<u32>(idx_at(q)) << 16 | l;
            }
        }
    }
    if (err) return err;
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
    const double t1 = now();

    // 2. device: each gene's levels, group by group
    cudaEvent_t ev[6];
    for (auto& x : ev) ck(cudaEventCreate(&x), "cudaEventCreate");
    ck(cudaEventRecord(ev[0]), "event");
    DBuf<u32> dpacked;
    DBuf<u16> dlev;
    DBuf<i64> dgentry, dtotal, dgstart;
    DBuf<int> dcnt;
    upload(dpacked, packed.data(), nnz, "copy the values to the device");
    upload(dgentry, gentry.data(), G + 1, "copy the group offsets");
    ck(cudaEventRecord(ev[1]), "event");
    int dev = 0, sms = 0, smem_optin = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "attribute");
    ck(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev), "attribute");
    dcnt.alloc(static_cast<i64>(G) * ng, "device memory for the counts per group and gene");
    ck(cudaMemset(dcnt.p, 0, static_cast<size_t>(G) * ng * sizeof(int)), "memset");
    const size_t hs = static_cast<size_t>(ng) * sizeof(int);
    const bool sh_ok = hs <= static_cast<size_t>(smem_optin);
    if (sh_ok) {
        ck(cudaFuncSetAttribute(count_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(hs)), "attr");
        ck(cudaFuncSetAttribute(scatter_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(hs)), "attr");
    }
    const int gblocks = std::max(1, std::min(G, sms * 8));
    if (nnz > 0) count_kernel<<<gblocks, NT, sh_ok ? hs : 0>>>(dpacked.p, dgentry.p, G, static_cast<int>(ng), dcnt.p, sh_ok);
    ck(cudaGetLastError(), "count");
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
        scatter_kernel<<<gblocks, NT, sh_ok ? hs : 0>>>(dpacked.p, dgentry.p, G, static_cast<int>(ng), dcnt.p, dgstart.p,
                                                         dlev.p, sh_ok);
    ck(cudaGetLastError(), "scatter");
    dpacked.release();
    dtotal.release();
    ck(cudaEventRecord(ev[2]), "event");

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
    ck(cudaEventRecord(ev[3]), "event");
    if (ng > 0 && C > 0) genes_kernel<<<blocks, NT, d.use_shared ? smem : 0>>>(d, dnext.p);
    ck(cudaGetLastError(), "genes");
    ck(cudaEventRecord(ev[4]), "event");
    ck(cudaMemcpy(O.z, dz.p, no * sizeof(double), cudaMemcpyDeviceToHost), "copy the results");
    ck(cudaMemcpy(O.nz1, dnz1.p, no * sizeof(int), cudaMemcpyDeviceToHost), "copy the results");
    ck(cudaMemcpy(O.nz2, dnz2.p, no * sizeof(int), cudaMemcpyDeviceToHost), "copy the results");
    ck(cudaMemcpy(O.mean1, dm1.p, no * sizeof(float), cudaMemcpyDeviceToHost), "copy the results");
    ck(cudaMemcpy(O.mean2, dm2.p, no * sizeof(float), cudaMemcpyDeviceToHost), "copy the results");
    ck(cudaEventRecord(ev[5]), "event");
    ck(cudaEventSynchronize(ev[5]), "synchronize");
    if (T.profile) {
        float ms[5];
        for (int i = 0; i < 5; ++i) ck(cudaEventElapsedTime(ms + i, ev[i], ev[i + 1]), "event");
        std::fprintf(stderr,
                     "eca_deg gpu: %d threads, %lld rows, %lld genes, %lld values, L %d, %s scratch, %d blocks: "
                     "total %.3fs, host %.3fs, upload %.3fs, layout %.3fs, setup %.3fs, genes %.3fs, download %.3fs\n",
                     nthr, static_cast<long long>(N), static_cast<long long>(ng), static_cast<long long>(nnz),
                     d.Lmax, d.use_shared ? "shared" : "global", blocks, now() - t0, t1 - t0, ms[0] / 1e3,
                     ms[1] / 1e3, ms[2] / 1e3, ms[3] / 1e3, ms[4] / 1e3);
    }
    for (auto& x : ev) cudaEventDestroy(x);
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
