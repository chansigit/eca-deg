// The engine, compiled once per CPU family (setup.py defines ED_NS and -march; dispatch.cpp picks one at run time).
// No STL containers and no exceptions here: a template instantiated in two variant objects would be merged by the
// linker into one copy, which could carry AVX-512 code into the baseline path. Errors come back as bits.
//
// Steps of one call:
//  1. Included rows are put in group order (a stable counting sort); each group is a contiguous range of positions.
//  2. Pass 0 counts the stored entries of each gene per thread chunk of rows; a gene's entries from chunk k start
//     after those of chunks 0..k-1, so the layout below does not depend on the number of threads.
//  3. Genes are cut into blocks of about block_entries entries. For each block, every thread copies the levels of
//     its rows into the block's gene-major stream (a row cursor remembers where the previous block stopped) and
//     records where each group starts in each gene; then threads take genes and count.
//  4. Per gene: a histogram of levels gives each level's weight w[l] = 2 * (rows below l) + (rows at l); twice the
//     Mann-Whitney U of a group is the sum of the weights of its rows (minus n^2 against the rest).
#include <omp.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <emmintrin.h>
#include <sys/mman.h>

#include "eca_deg.hpp"

#ifndef ED_NS
#define ED_NS k_native
#endif

namespace ed {
namespace ED_NS {
namespace {

using u16 = uint16_t;
using u32 = uint32_t;
using u128 = unsigned __int128;

template <class T>
struct Buf {  // a malloc'ed array; zero-filled on request
    T* p = nullptr;
    int64_t n = 0;
    Buf() = default;
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { std::free(p); }
    // huge: on 2 MB pages where the kernel has them (the copy's stream and group starts: a block's write heads and a
    // group start's entries each touch one 4 KB page per gene, a thousand or more, which the TLB cannot hold); the
    // kernel falls back to 4 KB pages by itself
    bool alloc(int64_t count, bool zero, bool huge = false) {
        std::free(p);
        p = nullptr;
        n = count;
        const size_t bytes = static_cast<size_t>(count > 0 ? count : 1) * sizeof(T);
#ifdef MADV_HUGEPAGE
        const size_t H = size_t(2) << 20;
        if (huge && bytes >= H) {
            const size_t rb = (bytes + H - 1) / H * H;
            void* q = nullptr;
            if (posix_memalign(&q, H, rb) != 0) return false;
            madvise(q, rb, MADV_HUGEPAGE);
            if (zero) std::memset(q, 0, bytes);
            p = static_cast<T*>(q);
            return true;
        }
#endif
        p = static_cast<T*>(zero ? std::calloc(count > 0 ? count : 1, sizeof(T)) : std::malloc(bytes));
        return p != nullptr;
    }
    bool grow_zero(int64_t count) {  // keeps the contents, zero-fills the new part
        if (count <= n) return true;
        T* q = static_cast<T*>(std::realloc(p, count * sizeof(T)));
        if (!q) return false;
        std::memset(q + n, 0, (count - n) * sizeof(T));
        p = q;
        n = count;
        return true;
    }
    T& operator[](int64_t i) { return p[i]; }
    const T& operator[](int64_t i) const { return p[i]; }
};

inline int64_t imax(int64_t a, int64_t b) { return a > b ? a : b; }

// First touch of a fresh buffer, each 2 MB piece by one thread (a zero in every 4 KB). On 2 MB pages, when the
// threads met a page first in the copy or the count, all of them faulted on the same page at once and waited while
// the kernel cleared it (SPR, 64 threads: copy 0.093 -> 0.119 s, the count of results on huge pages 0.036 -> 0.145
// s; docs/experiments.md). Only for buffers whose contents are written later or are zeros already.
void touch_pages(void* base, size_t bytes, int T) {
    if (!base || bytes == 0) return;
    const uintptr_t H = uintptr_t(2) << 20, a = reinterpret_cast<uintptr_t>(base), e = a + bytes, a0 = a & ~(H - 1);
    const int64_t np = static_cast<int64_t>((e - a0 + H - 1) / H);
#pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int64_t k = 0; k < np; ++k) {
        uintptr_t lo = a0 + static_cast<uintptr_t>(k) * H, hi = lo + H;
        lo = lo < a ? a : lo;
        hi = hi > e ? e : hi;
        for (uintptr_t q = lo; q < hi; q = (q & ~uintptr_t(4095)) + 4096) *reinterpret_cast<volatile char*>(q) = 0;
    }
}

// The results on 2 MB pages (zeros from numpy, not yet touched): ask for huge pages over the whole 2 MB pieces
// inside, then touch them one thread per piece. Freeing 563 MB of K562 results took 35 ms on 4 KB pages, 2 ms on
// 2 MB pages; the count's page faults at 64 threads cost ~10 ms.
void huge_zeros(void* base, size_t bytes, int T) {
#ifdef MADV_HUGEPAGE
    const uintptr_t H = uintptr_t(2) << 20, a = reinterpret_cast<uintptr_t>(base), e = a + bytes;
    const uintptr_t lo = (a + H - 1) & ~(H - 1), hi = e & ~(H - 1);
    if (hi > lo) madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_HUGEPAGE);
#endif
    touch_pages(base, bytes, T);
}
// a product of two values that fit in 32 bits, written so that the compiler sees it: one vpmuludq per lane where
// AVX2 has no 64-bit multiply (Rome), instead of three and the shifts of a full 64 x 64 product
inline uint64_t mulw(uint64_t a, uint64_t b) { return static_cast<uint64_t>(static_cast<uint32_t>(a)) * static_cast<uint32_t>(b); }

inline u128 f3(int64_t t) {  // t^3 - t, the tie term of t equal values
    const u128 x = static_cast<u128>(static_cast<uint64_t>(t));
    return x * x * x - x;
}

// u128 to double without libgcc's __floatuntidf call (and the spills around it) when q fits 64 bits (N < 2.6 M);
// both conversions round correctly, so the same double
inline double u128d(u128 q) {
    return (q >> 64) == 0 ? static_cast<double>(static_cast<uint64_t>(q)) : static_cast<double>(q);
}

// z of the rank-sum test from 2U (exact). Variance n_a n_r / 12 * ((N+1) - T / (N (N-1))) with T the sum of tie
// terms, written as n_a n_r (N^3 - N - T) / (12 N (N-1)) so that all-tied data give exactly 0.
inline double zscore(int64_t u2, int64_t na, int64_t nr, u128 ties, bool tie) {
    const int64_t d = u2 - na * nr;
    if (d == 0) return 0.0;
    const int64_t n = na + nr;
    u128 q = f3(n);
    if (tie) q -= ties;
    if (q == 0) return 0.0;
    const double var4 = static_cast<double>(na) * static_cast<double>(nr) * u128d(q) /
                        (3.0 * static_cast<double>(n) * static_cast<double>(n - 1));
    return static_cast<double>(d) / std::sqrt(var4);
}

// Level of a value: round half up of x * levels_per_unit; a nonzero value is at least level 1.
// The copy's level without checks: round half up of x * lpu, at least 1 when x != 0 (same value as level_of for
// valid x). Branch-free; vmin keeps the lowest x, and NaN and infinity convert to 2^63, so a bad value shows as
// vmin < 0 or a level above MAX_LEVEL, and level_of over the included rows then names the error.
inline uint64_t level_fast(double x, double lpu, __m128d& vmin) {
    const __m128d xv = _mm_set_sd(x);
    const __m128d v = _mm_add_sd(_mm_mul_sd(xv, _mm_set_sd(lpu)), _mm_set_sd(0.5));
    const __m128d one = _mm_and_pd(_mm_cmpneq_sd(xv, _mm_setzero_pd()), _mm_set_sd(1.0));
    vmin = _mm_min_sd(xv, vmin);
    return static_cast<uint64_t>(_mm_cvttsd_si64(_mm_max_sd(one, v)));  // max_sd(a, b) is b when either is NaN
}

// The copy's main path: levels of ED_VW values at once (a native vector of doubles: 8 with AVX-512, 4 with AVX;
// GCC splits wider generic vectors into scalars there), the same operations as level_fast, so the same levels.
// NaN and values past the levels clamp to MAX_LEVEL + 2, so a bad value shows as a level above MAX_LEVEL; vmin keeps
// the lowest x. The baseline build has no vector path.
#if defined(__AVX512F__)
#define ED_VW 8
#elif defined(__AVX__)
#define ED_VW 4
#endif
#ifdef ED_VW
typedef double vd __attribute__((vector_size(8 * ED_VW)));
typedef float vf __attribute__((vector_size(4 * ED_VW)));
typedef int32_t vi __attribute__((vector_size(4 * ED_VW)));

inline vd load_v(const double* x) {
    vd v;
    std::memcpy(&v, x, sizeof v);
    return v;
}

inline vd load_v(const float* x) {
    vf v;
    std::memcpy(&v, x, sizeof v);
    return __builtin_convertvector(v, vd);
}

template <class V>
inline vi level_v(const V* x, double lpu, vd& vmin) {
    const vd xd = load_v(x), zero = {}, one = zero + 1.0, lim = zero + (MAX_LEVEL + 2.0);
    vd v = xd * lpu + 0.5;
    v = v < lim ? v : lim;  // NaN and +inf: lim
    const vd lo = xd != zero ? one : zero;
    v = v > lo ? v : lo;
    vmin = xd < vmin ? xd : vmin;
    return __builtin_convertvector(v, vi);
}
#endif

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

// Tuned per build (setup.py may define them per CPU; Tests can override them for tuning runs):
#ifndef COUNT_WEIGHT  // a level step costs COUNT_WEIGHT / 8 of an entry step (choice of walking or counting)
#define COUNT_WEIGHT 2
#endif
#ifndef ED_PF  // the copy prefetches ED_PL lines of the row ED_PF positions ahead
#define ED_PF 8
#endif
#ifndef ED_PL
#define ED_PL 8
#endif
#ifndef ED_BPR  // default block (block_entries 0): ED_BPR values per row, between 2^24 and 2^ED_BMAX. Fewer row visits
#define ED_BPR 768  // pay on Rome, Milan and Skylake-SP; Sapphire Rapids and Zen 4 want 256 (setup.py)
#endif
#ifndef ED_BMAX
#define ED_BMAX 28
#endif
#ifndef ED_PW  // each store of the vector copy prefetches, for writing, its gene's stream ED_PW values further on
#define ED_PW 32
#endif

struct Scratch {
    Buf<int32_t> h, w, hr, wr, ha;  // per level; kept zero between genes, except w and wr
    Buf<int32_t> hf, wf;            // the histogram of every included row and its weights (hf zero between genes)
    Buf<int32_t> hg;                // the counting mode: one histogram per cluster
    // this gene's summaries, read with the levels: per group its highest level, level sum, nonzero and stored
    // entries; per cluster (one more: the groups outside a grouping) 1 + its highest level (its histogram's range)
    // and the same sums
    Buf<u16> gm;
    Buf<int64_t> gs, gz, gn;
    Buf<int32_t> top;
    Buf<int64_t> cls, cnz, cst;
    Buf<int8_t> md;  // per grouping: 1 walk, 2 count
    bool full = false;              // hf holds this gene's histogram
    int64_t f_lsum = 0, f_nz = 0;
    u128 f_ties = 0;
    bool ensure(int64_t levels) {
        return h.grow_zero(levels) && w.grow_zero(levels) && hr.grow_zero(levels) && wr.grow_zero(levels) &&
               ha.grow_zero(levels) && hf.grow_zero(levels) && wf.grow_zero(levels);
    }
};

struct Ctx {
    const Tests* t;
    const Out* o;
    int64_t N, C;
    const int64_t* size;  // rows per cluster
    const int64_t* uN;    // rows per grouping
    const int32_t* lo;    // per cluster of a single run: its groups [lo, hi); lo = -1 for several runs
    const int32_t* hi;
    const uint8_t* one;   // per grouping: all its clusters are single runs
    const int32_t* gcl;   // [grouping * groups + group]: the group's cluster in that grouping, or n_clusters
    // the choice of walking or counting, per grouping k: walking costs 2 len (if it has comparisons against the rest)
    // + sum over clusters of mult * stored + wlp * levels; counting 2 len + clp * levels
    const int64_t* mult;  // per cluster: 1 per job it is a reference of, f per job comparison it is the target of
    const int64_t* wlp;
    const int64_t* clp;
    bool tie;
    bool small;  // N < 2^21: every tie sum fits in int64
    bool tiny;   // N < 2^17: every tie sum is an integer below 2^53, exact in doubles in any order
    double lpu;
    int mode;  // 0: per gene and grouping the cheaper of walking and counting, 1: walk, 2: count
    // per-group summaries (highest level, level sum, nonzero entries) from a pass over each gene's levels: they pay
    // with several groupings or reference-set jobs (level ranges, sums the walks need not add); one grouping
    // against the rest walks every entry once anyway, so there the walks add the sums (K562: +9 % count cycles)
    bool sum;
};

// The entries of cluster q in the stream s: f(p, pe) per run [p, pe) (a range of adjacent groups). ONE: every
// cluster of the grouping is one run (a single grouping, and the first of several), compiled as the plain loop it
// then is. The walks step a pointer: with an index and the stream's base the hot loops ran out of registers.
template <bool ONE, bool SUM, class F>
inline void runs(const Ctx& c, const Scratch& S, int32_t q, const u16* s, const u32* go, u32 base, F f) {
    if (SUM && S.cst[q] == 0) return;  // nothing stored: sparse genes skip most clusters' runs
    if (ONE) {
        f(s + (go[c.lo[q]] - base), s + (go[c.hi[q]] - base));
        return;
    }
    for (int64_t m = c.t->cl_ptr[q]; m < c.t->cl_ptr[q + 1]; ++m)
        f(s + (go[c.t->cl_run[2 * m]] - base), s + (go[c.t->cl_run[2 * m + 1]] - base));
}

// Stored entries of cluster q (without the per-group pass)
template <bool ONE>
inline int64_t stored(const Ctx& c, int32_t q, const u32* go) {
    if (ONE) return go[c.hi[q]] - go[c.lo[q]];
    int64_t n = 0;
    for (int64_t m = c.t->cl_ptr[q]; m < c.t->cl_ptr[q + 1]; ++m) n += go[c.t->cl_run[2 * m + 1]] - go[c.t->cl_run[2 * m]];
    return n;
}

inline void put(const Ctx& c, int64_t j, int32_t ci, int64_t u2, int64_t na, int64_t nr, u128 ties, int64_t nz,
                int64_t nzr, int64_t ls, int64_t lsr) {
    const int64_t e = j * c.C + ci;
    c.o->z[e] = zscore(u2, na, nr, ties, c.tie);
    c.o->nz1[e] = static_cast<int32_t>(nz);
    c.o->nz2[e] = static_cast<int32_t>(nzr);
    c.o->mean1[e] = static_cast<float>(static_cast<double>(ls) / (c.lpu * static_cast<double>(na)));
    c.o->mean2[e] = static_cast<float>(static_cast<double>(lsr) / (c.lpu * static_cast<double>(nr)));
}

// Sum of t^3 - t over the levels of a histogram (b == nullptr) or of the sum of two.
inline u128 tie_sum(const int32_t* a, const int32_t* b, int64_t n, bool small, bool tiny) {
    if (tiny) {  // vector doubles: AVX2 has no 64-bit integer multiply, so int64 cubes cost five multiplies a lane
        double acc = 0;
        if (b) {
#pragma omp simd reduction(+ : acc)
            for (int64_t l = 0; l < n; ++l) {
                const double x = static_cast<double>(a[l] + b[l]);
                acc += x * x * x - x;
            }
        } else {
#pragma omp simd reduction(+ : acc)
            for (int64_t l = 0; l < n; ++l) {
                const double x = static_cast<double>(a[l]);
                acc += x * x * x - x;
            }
        }
        return static_cast<u128>(static_cast<int64_t>(acc));
    }
    if (small) {
        int64_t acc = 0;
        if (b)
            for (int64_t l = 0; l < n; ++l) {
                const int64_t x = static_cast<int64_t>(a[l]) + b[l];
                acc += x * x * x - x;
            }
        else
            for (int64_t l = 0; l < n; ++l) {
                const int64_t x = a[l];
                acc += x * x * x - x;
            }
        return static_cast<u128>(acc);
    }
    u128 acc = 0;
    for (int64_t l = 0; l < n; ++l) {
        const int64_t x = static_cast<int64_t>(a[l]) + (b ? b[l] : 0);
        if (x > 1) acc += f3(x);
    }
    return acc;
}

// Prefix weights w[l] = 2 * (rows below l) + (rows at l) = 2 * (inclusive prefix) - h[l] of histogram h over
// [0, n), four levels at a time: the prefix of four in two shifted adds, then the running total of the levels
// before them (a scalar loop carried `below` through one add per level). 2N must fit in int32.
inline void weights(const int32_t* h, int32_t* w, int64_t n) {
    __m128i carry = _mm_setzero_si128();  // 2 * rows below these four, in every lane
    int64_t l = 0;
    for (; l + 4 <= n; l += 4) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h + l));
        __m128i p = _mm_add_epi32(x, _mm_slli_si128(x, 4));
        p = _mm_add_epi32(p, _mm_slli_si128(p, 8));
        const __m128i p2 = _mm_add_epi32(p, p);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(w + l), _mm_add_epi32(carry, _mm_sub_epi32(p2, x)));
        carry = _mm_add_epi32(carry, _mm_shuffle_epi32(p2, 0xFF));
    }
    int32_t below2 = _mm_cvtsi128_si32(carry);
    for (; l < n; ++l) {
        w[l] = below2 + h[l];
        below2 += 2 * h[l];
    }
}

// The histogram of grouping k's rows ("the rest" of its comparisons), its weights and sums. A grouping of every
// included row shares one per gene (S.hf), made by the first that needs it; others build theirs in S.h (cleared by
// the caller). fill(h, ls) adds the grouping's rows to h, except the zeros that are not stored, and their levels to
// ls; it returns the number of stored entries.
struct Uni {
    const int32_t* w;
    int64_t lsum, nz;
    u128 ties;
};
template <class F>
Uni universe(const Ctx& c, Scratch& S, int32_t k, int64_t Lp, F fill) {
    const bool all = c.uN[k] == c.N;
    if (all && S.full) return {S.wf.p, S.f_lsum, S.f_nz, S.f_ties};
    int32_t* h = all ? S.hf.p : S.h.p;
    int32_t* w = all ? S.wf.p : S.w.p;
    int64_t ls = 0;
    const int64_t st = fill(h, ls);
    h[0] += static_cast<int32_t>(c.uN[k] - st);
    weights(h, w, Lp);
    const Uni u{w, ls, c.uN[k] - h[0], c.tie ? tie_sum(h, nullptr, Lp, c.small, c.tiny) : 0};
    if (all) {
        S.full = true;
        S.f_lsum = u.lsum;
        S.f_nz = u.nz;
        S.f_ties = u.ties;
    }
    return u;
}

// Walking: each comparison reads the entries of its clusters. SUM: the clusters' level sums and nonzero entries
// are known (Ctx::sum); otherwise the walks add them.
template <bool ONE, bool SUM>
void gene_walk(const Ctx& c, Scratch& S, int32_t k, const u16* s, int64_t len, const u32* go, u32 base, int64_t j,
               int64_t L) {
    const Tests& t = *c.t;
    const int64_t Lp = L + 1;
    if (t.gr_rest_ptr[k] < t.gr_rest_ptr[k + 1]) {  // against the rest: one histogram of the grouping's rows
        const Uni U = universe(c, S, k, Lp, [&](int32_t* h, int64_t& ls) -> int64_t {
            int64_t st = 0;
            for (int64_t q = t.gr_ptr[k]; q < t.gr_ptr[k + 1] && SUM; ++q) {
                ls += S.cls[q];
                st += S.cst[q];
            }
            if (c.uN[k] == c.N) {
                for (int64_t e = 0; e < len; ++e) {
                    h[s[e]]++;
                    if (!SUM) ls += s[e];
                }
                return len;
            }
            for (int64_t q = t.gr_ptr[k]; q < t.gr_ptr[k + 1]; ++q)
                runs<ONE, SUM>(c, S, static_cast<int32_t>(q), s, go, base, [&](const u16* p, const u16* pe) {
                    if (!SUM) st += pe - p;
                    for (; p != pe; ++p) {
                        h[*p]++;
                        if (!SUM) ls += *p;
                    }
                });
            return st;
        });
        const int32_t* w = U.w;
        for (int64_t i = t.gr_rest_ptr[k]; i < t.gr_rest_ptr[k + 1]; ++i) {
            const int32_t ci = t.rest[i], q = t.target[ci];
            int64_t u2 = 0, nz = SUM ? S.cnz[q] : 0, ls = SUM ? S.cls[q] : 0, sc = SUM ? S.cst[q] : 0;
            runs<ONE, SUM>(c, S, q, s, go, base, [&](const u16* p, const u16* pe) {
                if (!SUM) sc += pe - p;
                for (; p != pe; ++p) {
                    const int64_t l = *p;
                    u2 += w[l];
                    if (!SUM) {
                        nz += l != 0;
                        ls += l;
                    }
                }
            });
            const int64_t na = c.size[q], nr = c.uN[k] - na;
            u2 += (na - sc) * static_cast<int64_t>(w[0]) - na * na;
            put(c, j, ci, u2, na, nr, U.ties, nz, U.nz - nz, ls, U.lsum - ls);
        }
        if (c.uN[k] != c.N) std::memset(S.h.p, 0, Lp * sizeof(int32_t));
    }
    for (int64_t jb = t.gr_job_ptr[k]; jb < t.gr_job_ptr[k + 1]; ++jb) {  // against a set of clusters
        int32_t* hr = S.hr.p;
        int32_t* wr = S.wr.p;
        int32_t* ha = S.ha.p;
        // the levels of the references and of the targets (without SUM: all)
        int64_t nr = 0, rs = 0, lsr = 0, Lr = SUM ? 1 : Lp, Lw = SUM ? 1 : Lp;
        for (int64_t m = t.job_ref_ptr[jb]; m < t.job_ref_ptr[jb + 1]; ++m) {
            runs<ONE, SUM>(c, S, t.job_ref[m], s, go, base, [&](const u16* p, const u16* pe) {
                if (!SUM) rs += pe - p;
                for (; p != pe; ++p) {
                    hr[*p]++;
                    if (!SUM) lsr += *p;
                }
            });
            nr += c.size[t.job_ref[m]];
            if (SUM) {
                rs += S.cst[t.job_ref[m]];
                lsr += S.cls[t.job_ref[m]];
                Lr = imax(Lr, S.top[t.job_ref[m]]);
            }
        }
        for (int64_t m = t.job_cmp_ptr[jb]; m < t.job_cmp_ptr[jb + 1] && SUM; ++m) Lw = imax(Lw, S.top[t.target[t.job_cmp[m]]]);
        hr[0] += static_cast<int32_t>(nr - rs);
        weights(hr, wr, Lw);  // hr is zero above Lr
        const u128 tiesr = c.tie ? tie_sum(hr, nullptr, Lr, c.small, c.tiny) : 0;
        const int64_t nzr = nr - hr[0];
        for (int64_t m = t.job_cmp_ptr[jb]; m < t.job_cmp_ptr[jb + 1]; ++m) {
            const int32_t ci = t.job_cmp[m], q = t.target[ci];
            const int64_t na = c.size[q];
            int64_t u2 = 0, nz = SUM ? S.cnz[q] : 0, ls = SUM ? S.cls[q] : 0, sc = SUM ? S.cst[q] : 0;
            u128 ties = tiesr;
            const auto clear = [&](const u16* p, const u16* pe) {
                for (; p != pe; ++p) ha[*p] = 0;
            };
            if (c.tie && c.small) {
                // the pooled tie term t^3 - t of a level grows by 3x(x + 1) when its count goes from x to x + 1:
                // added while walking (ha: the cluster's own counts so far), so a second walk only clears ha
                int64_t d = 0;
                runs<ONE, SUM>(c, S, q, s, go, base, [&](const u16* p, const u16* pe) {
                    if (!SUM) sc += pe - p;
                    for (; p != pe; ++p) {
                        const int64_t l = *p;
                        const int64_t x = hr[l] + ha[l];
                        u2 += wr[l];
                        if (!SUM) {
                            nz += l != 0;
                            ls += l;
                        }
                        d += 3 * x * (x + 1);
                        ha[l]++;
                    }
                });
                const int64_t x0 = hr[0] + ha[0], x1 = x0 + (na - sc);  // the zeros not stored
                d += (x1 * x1 * x1 - x1) - (x0 * x0 * x0 - x0);
                ties += static_cast<u128>(d);
                u2 += (na - sc) * static_cast<int64_t>(wr[0]);
                ha[0] = 0;
                runs<ONE, SUM>(c, S, q, s, go, base, clear);
                put(c, j, ci, u2, na, nr, ties, nz, nzr, ls, lsr);
                continue;
            }
            // ha: the cluster's own histogram, for the tie terms
            runs<ONE, SUM>(c, S, q, s, go, base, [&](const u16* p, const u16* pe) {
                if (!SUM) sc += pe - p;
                for (; p != pe; ++p) {
                    const int64_t l = *p;
                    u2 += wr[l];
                    if (!SUM) {
                        nz += l != 0;
                        ls += l;
                    }
                    ha[l]++;
                }
            });
            u2 += (na - sc) * static_cast<int64_t>(wr[0]);
            // the pooled tie terms change only at the levels the cluster has (level 0 first); the walk clears ha
            ha[0] += static_cast<int32_t>(na - sc);
            if (c.tie) {
                ties += f3(hr[0] + ha[0]) - f3(hr[0]);
                ha[0] = 0;
                runs<ONE, SUM>(c, S, q, s, go, base, [&](const u16* p, const u16* pe) {
                    for (; p != pe; ++p) {
                        const int64_t l = *p;
                        if (ha[l]) ties += f3(hr[l] + ha[l]) - f3(hr[l]);
                        ha[l] = 0;
                    }
                });
            } else {
                ha[0] = 0;
                runs<ONE, SUM>(c, S, q, s, go, base, clear);
            }
            put(c, j, ci, u2, na, nr, ties, nz, nzr, ls, lsr);
        }
        std::memset(hr, 0, Lr * sizeof(int32_t));
    }
}

// Counting: one histogram per cluster of grouping k, then every comparison works on histograms only (dense genes).
template <bool ONE, bool SUM>
void gene_count(const Ctx& c, Scratch& S, int32_t k, const u16* s, const u32* go, u32 base, int64_t j, int64_t L,
                int32_t* hg, bool built) {
    const Tests& t = *c.t;
    const int64_t Lp = L + 1, q0 = t.gr_ptr[k], nk = t.gr_ptr[k + 1] - q0;
    const int64_t* lq = S.cls.p;  // filled by the build without SUM
    // cluster q's histogram is hg[(q - q0) * Lp, + top(q)); the rest is not written
    const auto top = [&](int64_t q) -> int64_t { return SUM ? S.top[q] : Lp; };
    for (int64_t q = q0; q < q0 + nk && !built; ++q) {
        int32_t* hh = hg + (q - q0) * Lp;
        std::memset(hh, 0, top(q) * sizeof(int32_t));
        int64_t ls = 0, sc = SUM ? S.cst[q] : 0;
        runs<ONE, SUM>(c, S, static_cast<int32_t>(q), s, go, base, [&](const u16* p, const u16* pe) {
            if (!SUM) sc += pe - p;
            for (; p != pe; ++p) {
                hh[*p]++;
                if (!SUM) ls += *p;
            }
        });
        if (!SUM) S.cls[q] = ls;
        hh[0] += static_cast<int32_t>(c.size[q] - sc);
    }
    if (t.gr_rest_ptr[k] < t.gr_rest_ptr[k + 1]) {
        const Uni U = universe(c, S, k, Lp, [&](int32_t* h, int64_t& ls) -> int64_t {
            for (int64_t q = 0; q < nk; ++q) {
                const int32_t* hh = hg + q * Lp;
                for (int64_t l = 0, n = top(q0 + q); l < n; ++l) h[l] += hh[l];
                ls += lq[q0 + q];
            }
            return c.uN[k];  // hg counts every row, the zeros that are not stored too
        });
        for (int64_t i = t.gr_rest_ptr[k]; i < t.gr_rest_ptr[k + 1]; ++i) {
            const int32_t ci = t.rest[i], q = t.target[ci];
            const int32_t* hh = hg + (q - q0) * Lp;
            uint64_t uu = 0;
            for (int64_t l = 0, n = top(q); l < n; ++l) uu += mulw(hh[l], U.w[l]);
            const int64_t u2 = static_cast<int64_t>(uu), ls = lq[q];
            const int64_t na = c.size[q], nr = c.uN[k] - na, nz = na - hh[0];
            put(c, j, ci, u2 - na * na, na, nr, U.ties, nz, U.nz - nz, ls, U.lsum - ls);
        }
        if (c.uN[k] != c.N) std::memset(S.h.p, 0, Lp * sizeof(int32_t));
    }
    for (int64_t jb = t.gr_job_ptr[k]; jb < t.gr_job_ptr[k + 1]; ++jb) {
        int32_t* hr = S.hr.p;
        int32_t* wr = S.wr.p;
        int64_t nr = 0, lsr = 0, Lr = 1, Lw = 1;
        for (int64_t m = t.job_ref_ptr[jb]; m < t.job_ref_ptr[jb + 1]; ++m) {
            const int32_t q = t.job_ref[m];
            const int32_t* hh = hg + (q - q0) * Lp;
            for (int64_t l = 0, n = top(q); l < n; ++l) hr[l] += hh[l];
            nr += c.size[q];
            lsr += lq[q];
            Lr = imax(Lr, top(q));
        }
        for (int64_t m = t.job_cmp_ptr[jb]; m < t.job_cmp_ptr[jb + 1]; ++m) Lw = imax(Lw, top(t.target[t.job_cmp[m]]));
        weights(hr, wr, Lw);
        const int64_t nzr = nr - hr[0];
        for (int64_t m = t.job_cmp_ptr[jb]; m < t.job_cmp_ptr[jb + 1]; ++m) {
            const int32_t ci = t.job_cmp[m], q = t.target[ci];
            const int32_t* hh = hg + (q - q0) * Lp;
            const int64_t n = top(q);
            uint64_t uu = 0;
            for (int64_t l = 0; l < n; ++l) uu += mulw(hh[l], wr[l]);
            const int64_t u2 = static_cast<int64_t>(uu), ls = lq[q];
            const int64_t na = c.size[q], nz = na - hh[0];
            u128 ties = 0;
            if (c.tie) {  // the target's levels, then the references' above them
                ties = tie_sum(hr, hh, n, c.small, c.tiny);
                if (Lr > n) ties += tie_sum(hr + n, nullptr, Lr - n, c.small, c.tiny);
            }
            put(c, j, ci, u2, na, nr, ties, nz, nzr, ls, lsr);
        }
        std::memset(hr, 0, Lr * sizeof(int32_t));
    }
}

// All comparisons for one gene. s: its levels, groups in order; go[g]..go[g+1]: group g's run in s.
bool gene(const Ctx& c, Scratch& S, const u16* s, int64_t len, const u32* go, u32 base, int64_t j) {
    const Tests& t = *c.t;
    const int64_t G = t.n_groups, nc = t.n_clusters + 1;
    if (S.gm.n < G && !(S.gm.alloc(G, false) && S.gs.alloc(G, false) && S.gz.alloc(G, false) && S.gn.alloc(G, false)))
        return false;
    if (S.top.n < nc && !(S.top.alloc(nc, false) && S.cls.alloc(nc, false) && S.cnz.alloc(nc, false) && S.cst.alloc(nc, false)))
        return false;
    u16 mx = 0;
    for (int64_t g = 0; g < G && c.sum; ++g) {  // per group: highest level, level sum, nonzero entries (32-bit pieces)
        const u16* p = s + (go[g] - base);
        const int64_t n = go[g + 1] - go[g];
        u16 m = 0;
        int64_t sum = 0, nz = 0;
        for (int64_t e0 = 0; e0 < n; e0 += 32768) {
            const int64_t e1 = n - e0 < 32768 ? n : e0 + 32768;
            u32 a = 0, b = 0;
            for (int64_t e = e0; e < e1; ++e) {
                const u16 x = p[e];
                m = x > m ? x : m;
                a += x;
                b += x != 0;
            }
            sum += a;
            nz += b;
        }
        S.gm[g] = m;
        S.gs[g] = sum;
        S.gz[g] = nz;
        S.gn[g] = n;
        mx = m > mx ? m : mx;
    }
    if (!c.sum)  // the gene's highest level only; the walks count the rest
        for (int64_t e = 0; e < len; ++e) mx = s[e] > mx ? s[e] : mx;
    for (int64_t q = 0; q < nc && c.sum; ++q) {
        S.top[q] = 1;
        S.cls[q] = S.cnz[q] = S.cst[q] = 0;
    }
    for (int64_t k = 0; k < t.n_groupings && c.sum; ++k) {  // per cluster, from its groups
        if (c.one[k]) {  // a range of groups each: in registers (the scatter below waits on its own stores here)
            for (int64_t q = t.gr_ptr[k]; q < t.gr_ptr[k + 1]; ++q) {
                int32_t tq = 1;
                int64_t a = 0, b = 0, n = 0;
                for (int32_t g = c.lo[q]; g < c.hi[q]; ++g) {
                    tq = tq > S.gm[g] + 1 ? tq : S.gm[g] + 1;
                    a += S.gs[g];
                    b += S.gz[g];
                    n += S.gn[g];
                }
                S.top[q] = tq;
                S.cls[q] = a;
                S.cnz[q] = b;
                S.cst[q] = n;
            }
            continue;
        }
        const int32_t* gc = c.gcl + k * G;
        for (int64_t g = 0; g < G; ++g) {
            const int32_t q = gc[g];
            S.top[q] = S.top[q] > S.gm[g] + 1 ? S.top[q] : S.gm[g] + 1;
            S.cls[q] += S.gs[g];
            S.cnz[q] += S.gz[g];
            S.cst[q] += S.gn[g];
        }
    }
    if (len == 0) {  // nothing stored: every comparison is all zeros (as the walks would put it)
        for (int64_t k = 0; k < t.n_groupings; ++k) {
            for (int64_t i = t.gr_rest_ptr[k]; i < t.gr_rest_ptr[k + 1]; ++i) {
                const int32_t ci = t.rest[i];
                const int64_t na = c.size[t.target[ci]], nr = c.uN[k] - na;
                put(c, j, ci, na * nr, na, nr, 0, 0, 0, 0, 0);
            }
            for (int64_t jb = t.gr_job_ptr[k]; jb < t.gr_job_ptr[k + 1]; ++jb) {
                int64_t nr = 0;
                for (int64_t m = t.job_ref_ptr[jb]; m < t.job_ref_ptr[jb + 1]; ++m) nr += c.size[t.job_ref[m]];
                for (int64_t m = t.job_cmp_ptr[jb]; m < t.job_cmp_ptr[jb + 1]; ++m) {
                    const int32_t ci = t.job_cmp[m];
                    const int64_t na = c.size[t.target[ci]];
                    put(c, j, ci, na * nr, na, nr, 0, 0, 0, 0, 0);
                }
            }
        }
        return true;
    }
    const int64_t L = mx, Lp = L + 1, K = t.n_groupings;
    if (S.md.n < K && !S.md.alloc(K, false)) return false;
    int64_t hgn = 0, ncount = 0;  // the counting groupings' histograms, one after another
    for (int32_t k = 0; k < K; ++k) {
        int mode = c.mode;
        if (mode == 0) {  // entry steps against level steps, which vectorize: COUNT_WEIGHT / 8 of an entry step
            int64_t lenk = 0, wk = 0;
            if (c.sum) {
                for (int64_t q = t.gr_ptr[k]; q < t.gr_ptr[k + 1]; ++q) {
                    lenk += S.cst[q];
                    wk += c.mult[q] * S.cst[q];
                }
            } else {
                const int64_t f = c.tie ? 2 : 1;
                const auto st = [&](int32_t q) { return c.one[k] ? stored<true>(c, q, go) : stored<false>(c, q, go); };
                lenk = len;
                if (c.uN[k] != c.N) {
                    lenk = 0;
                    for (int64_t q = t.gr_ptr[k]; q < t.gr_ptr[k + 1]; ++q) lenk += st(static_cast<int32_t>(q));
                }
                for (int64_t jb = t.gr_job_ptr[k]; jb < t.gr_job_ptr[k + 1]; ++jb) {
                    for (int64_t m = t.job_ref_ptr[jb]; m < t.job_ref_ptr[jb + 1]; ++m) wk += st(t.job_ref[m]);
                    for (int64_t m = t.job_cmp_ptr[jb]; m < t.job_cmp_ptr[jb + 1]; ++m) wk += f * st(t.target[t.job_cmp[m]]);
                }
            }
            const int64_t walk = (t.gr_rest_ptr[k] < t.gr_rest_ptr[k + 1] ? 2 * lenk : 0) + wk + c.wlp[k] * Lp;
            const int64_t count = 2 * lenk + c.clp[k] * Lp;
            mode = count * (t.count_weight > 0 ? t.count_weight : COUNT_WEIGHT) < walk * 8 ? 2 : 1;
        }
        S.md[k] = static_cast<int8_t>(mode);
        if (mode == 2) {
            hgn += (t.gr_ptr[k + 1] - t.gr_ptr[k]) * Lp;
            ++ncount;
        }
    }
    if (S.hg.n < hgn && !S.hg.alloc(hgn, false)) return false;
    // two counting groupings build their histograms in one walk over the groups: a group's entries go into its own
    // histogram, which is added to its cluster of either; a group with few entries for its levels adds each entry to
    // both (docs/experiments.md, several groupings)
    int32_t* hk = S.hg.p;
    int32_t pend = -1;  // a counting grouping waiting for its partner
    int32_t* hpend = nullptr;
    for (int32_t k = 0; k < K && ncount >= 2 && c.sum; ++k) {
        if (S.md[k] != 2) continue;
        int32_t* h = hk;
        hk += (t.gr_ptr[k + 1] - t.gr_ptr[k]) * Lp;
        if (pend < 0) {
            pend = k;
            hpend = h;
            continue;
        }
        const int32_t a = pend, b = k;
        const int64_t qa0 = t.gr_ptr[a], qb0 = t.gr_ptr[b], nc0 = t.n_clusters;
        for (int64_t q = qa0; q < t.gr_ptr[a + 1]; ++q) std::memset(hpend + (q - qa0) * Lp, 0, S.top[q] * sizeof(int32_t));
        for (int64_t q = qb0; q < t.gr_ptr[b + 1]; ++q) std::memset(h + (q - qb0) * Lp, 0, S.top[q] * sizeof(int32_t));
        for (int64_t g = 0; g < G; ++g) {
            const u16* p = s + (go[g] - base);
            const u16* pe = s + (go[g + 1] - base);
            if (p == pe) continue;
            const int32_t qa = c.gcl[a * G + g], qb = c.gcl[b * G + g];
            int32_t* x = qa < nc0 ? hpend + (qa - qa0) * Lp : nullptr;
            int32_t* y = qb < nc0 ? h + (qb - qb0) * Lp : nullptr;
            const int64_t rg = S.gm[g] + 1;
            if (x && y && (pe - p) * 4 >= rg) {  // the group's own histogram (S.ha, kept zero), added to both
                int32_t* tmp = S.ha.p;
                for (; p != pe; ++p) tmp[*p]++;
                for (int64_t l = 0; l < rg; ++l) {
                    const int32_t v = tmp[l];
                    x[l] += v;
                    y[l] += v;
                    tmp[l] = 0;
                }
            } else if (x && y) {
                for (; p != pe; ++p) {
                    const u32 l = *p;
                    x[l]++;
                    y[l]++;
                }
            } else if (x || y) {
                int32_t* z = x ? x : y;
                for (; p != pe; ++p) z[*p]++;
            }
        }
        for (int64_t q = qa0; q < t.gr_ptr[a + 1]; ++q) hpend[(q - qa0) * Lp] += static_cast<int32_t>(c.size[q] - S.cst[q]);
        for (int64_t q = qb0; q < t.gr_ptr[b + 1]; ++q) h[(q - qb0) * Lp] += static_cast<int32_t>(c.size[q] - S.cst[q]);
        S.md[a] = S.md[b] = 3;  // counting, histograms built
        pend = -1;
    }
    S.full = false;
    hk = S.hg.p;
    for (int32_t k = 0; k < K; ++k) {
        const int mode = S.md[k];
        if (mode >= 2) {
            const bool b = mode == 3;
            if (c.sum) c.one[k] ? gene_count<true, true>(c, S, k, s, go, base, j, L, hk, b) : gene_count<false, true>(c, S, k, s, go, base, j, L, hk, b);
            else c.one[k] ? gene_count<true, false>(c, S, k, s, go, base, j, L, hk, b) : gene_count<false, false>(c, S, k, s, go, base, j, L, hk, b);
            hk += (t.gr_ptr[k + 1] - t.gr_ptr[k]) * Lp;
        } else if (c.sum) {
            c.one[k] ? gene_walk<true, true>(c, S, k, s, len, go, base, j, L) : gene_walk<false, true>(c, S, k, s, len, go, base, j, L);
        } else {
            c.one[k] ? gene_walk<true, false>(c, S, k, s, len, go, base, j, L) : gene_walk<false, false>(c, S, k, s, len, go, base, j, L);
        }
    }
    if (S.full) std::memset(S.hf.p, 0, Lp * sizeof(int32_t));
    return true;
}

template <class V, class I>
int run_t(const Matrix& m, const Tests& t, const Out& o) {
    const int T = t.n_threads > 0 ? t.n_threads : 1;
    const int64_t n = m.n_rows, ng = m.n_cols, G = t.n_groups;
    const V* data = static_cast<const V*>(m.data);
    const I* idx = static_cast<const I*>(m.indices);
    const int64_t* ptr = m.indptr;
    const double lpu = t.levels_per_unit;
    double tm[5] = {omp_get_wtime(), 0, 0, 0, 0};  // start, pass 0, blocks: copy, count

    // 1. included rows in group order
    Buf<int64_t> gstart, size, pos, perm;
    if (!gstart.alloc(G + 1, true) || !size.alloc(G, false) || !pos.alloc(G, false)) return E_MEMORY;
    for (int64_t r = 0; r < n; ++r)
        if (t.codes[r] >= 0) gstart[t.codes[r] + 1]++;
    for (int64_t g = 0; g < G; ++g) {
        size[g] = gstart[g + 1];
        gstart[g + 1] += gstart[g];
        pos[g] = gstart[g];
    }
    const int64_t N = gstart[G];
    if (!perm.alloc(N, false)) return E_MEMORY;
    for (int64_t r = 0; r < n; ++r)
        if (t.codes[r] >= 0) perm[pos[t.codes[r]]++] = r;

    // thread chunks of positions, balanced by stored entries
    Buf<int64_t> chunk;
    if (!chunk.alloc(T + 1, true)) return E_MEMORY;
    if (m.dense) {
        for (int k = 0; k <= T; ++k) chunk[k] = N * k / T;
    } else {
        int64_t total = 0;
        for (int64_t p = 0; p < N; ++p) total += ptr[perm[p] + 1] - ptr[perm[p]];
        int64_t acc = 0, k = 1;
        for (int64_t p = 0; p < N && k < T; ++p) {
            acc += ptr[perm[p] + 1] - ptr[perm[p]];
            while (k < T && acc * T >= total * k) chunk[k++] = p + 1;
        }
        while (k < T) chunk[k++] = N;
        chunk[T] = N;
    }

    // 2. pass 0: entries per chunk and gene, turned into each chunk's offset within the gene
    Buf<int32_t> cnt;
    Buf<int64_t> cur, tot;
    const int64_t CS = (ng + 1023) / 1024 * 1024;  // each thread's counts on 4 KB pages of their own (see fill below)
    if (!cnt.alloc(static_cast<int64_t>(T) * CS + 1024, true) || !tot.alloc(ng, false)) return E_MEMORY;
    int32_t* const cb = reinterpret_cast<int32_t*>((reinterpret_cast<uintptr_t>(cnt.p) + 4095) & ~static_cast<uintptr_t>(4095));
    if (!m.dense && !cur.alloc(N, false)) return E_MEMORY;
    int err = 0;
    tm[1] = omp_get_wtime();
    // chunk k by whichever thread takes it: OpenMP may give fewer threads than T (OMP_THREAD_LIMIT, OMP_DYNAMIC, a
    // nested region), and every chunk must still be done (thread k doing chunk k left the others' rows uncounted)
#pragma omp parallel for num_threads(T) schedule(static, 1) reduction(| : err)
    for (int k = 0; k < T; ++k) {
        int32_t* cc = cb + static_cast<int64_t>(k) * CS;
        for (int64_t p = chunk[k]; p < chunk[k + 1]; ++p) {
            const int64_t r = perm[p];
            if (m.dense) {
                const V* x = data + r * m.ld;
                for (int64_t j = 0; j < ng; ++j) cc[j] += x[j] != 0;
            } else {
                const int64_t a = ptr[r], b = ptr[r + 1], n = b - a;
                cur[p] = a;
                if (n <= 0) continue;
                const I* ix = idx + a;
                int bad = 0;  // strictly increasing (a vector loop), so only the ends need a range check
                for (int64_t q = 1; q < n; ++q) bad |= ix[q] <= ix[q - 1];
                if (bad) {
                    err |= E_UNSORTED;
                    continue;
                }
                if (ix[0] < 0 || static_cast<int64_t>(ix[n - 1]) >= ng) {
                    err |= E_INDEX;
                    continue;
                }
                for (int64_t q = 0; q < n; ++q) cc[ix[q]]++;
            }
        }
    }
    if (err) return err;
    tm[1] = omp_get_wtime() - tm[1];
#pragma omp parallel for num_threads(T) schedule(static)
    for (int64_t j = 0; j < ng; ++j) {
        int64_t run = 0;
        for (int k = 0; k < T; ++k) {
            const int64_t v = cb[static_cast<int64_t>(k) * CS + j];
            cb[static_cast<int64_t>(k) * CS + j] = static_cast<int32_t>(run);
            run += v;
        }
        tot[j] = run;
    }

    // 3. blocks of genes: about block_entries entries, and a bounded table of group starts
    const int64_t maxbg = imax(1, (int64_t(1) << 22) / (G + 1));
    const int64_t bdef = imax(int64_t(ED_BPR) * n, int64_t(1) << 24), bcap = int64_t(1) << ED_BMAX;
    const int64_t BE = t.block_entries > 0 ? t.block_entries : bdef < bcap ? bdef : bcap;
    Buf<int64_t> blk;
    if (!blk.alloc(ng + 1, false)) return E_MEMORY;
    int64_t nb = 0, acc = 0, maxent = 0, maxg = 0;
    blk[0] = 0;
    for (int64_t j = 0; j < ng; ++j) {
        if (j > blk[nb] && (acc + tot[j] > BE || j - blk[nb] >= maxbg)) {
            maxent = imax(maxent, acc);
            maxg = imax(maxg, j - blk[nb]);
            blk[++nb] = j;
            acc = 0;
        }
        acc += tot[j];
    }
    maxent = imax(maxent, acc);
    maxg = imax(maxg, ng - blk[nb]);
    blk[++nb] = ng;

    Buf<u16> stream;
    Buf<u32> goff;
    Buf<int64_t> boff;
    Buf<u32> fill;
    const int64_t FS = (maxg + 1023) / 1024 * 1024;  // u32 per thread: whole 4 KB pages
    if (!stream.alloc(maxent, false, true) || !goff.alloc(maxg * (G + 1), false, true) || !boff.alloc(maxg + 1, false) ||
        !fill.alloc(static_cast<int64_t>(T) * FS + 1024, false))
        return E_MEMORY;
    touch_pages(stream.p, static_cast<size_t>(maxent) * sizeof(u16), T);
    touch_pages(goff.p, static_cast<size_t>(maxg * (G + 1)) * sizeof(u32), T);
    {
        const size_t E = static_cast<size_t>(ng) * static_cast<size_t>(t.n_comp);
        huge_zeros(o.z, E * sizeof(double), T);
        huge_zeros(o.nz1, E * sizeof(int32_t), T);
        huge_zeros(o.nz2, E * sizeof(int32_t), T);
        huge_zeros(o.mean1, E * sizeof(float), T);
        huge_zeros(o.mean2, E * sizeof(float), T);
    }
    // each thread's write heads on pages of their own: the hardware prefetcher of the thread before pulled the
    // next thread's heads into its cache, so that thread's stores waited for the line back, from another L3 at
    // great cost (docs/experiments.md, copy across L3 domains); prefetchers do not cross a 4 KB page
    u32* const fb = reinterpret_cast<u32*>((reinterpret_cast<uintptr_t>(fill.p) + 4095) & ~static_cast<uintptr_t>(4095));
    Buf<int64_t> csize, uN;  // rows per cluster and per grouping
    Buf<int32_t> clo, chi;
    const int64_t C = t.n_comp, K = t.n_groupings;
    if (!csize.alloc(t.n_clusters, true) || !uN.alloc(K, true) || !clo.alloc(t.n_clusters, false) ||
        !chi.alloc(t.n_clusters, false))
        return E_MEMORY;
    for (int64_t q = 0; q < t.n_clusters; ++q) {
        for (int64_t m = t.cl_ptr[q]; m < t.cl_ptr[q + 1]; ++m)
            for (int64_t g = t.cl_run[2 * m]; g < t.cl_run[2 * m + 1]; ++g) csize[q] += size[g];
        const bool one = t.cl_ptr[q + 1] - t.cl_ptr[q] == 1;
        clo[q] = one ? t.cl_run[2 * t.cl_ptr[q]] : -1;
        chi[q] = one ? t.cl_run[2 * t.cl_ptr[q] + 1] : -1;
    }
    Buf<uint8_t> one;
    if (!one.alloc(K, false)) return E_MEMORY;
    for (int64_t k = 0; k < K; ++k) {
        one[k] = 1;
        for (int64_t q = t.gr_ptr[k]; q < t.gr_ptr[k + 1]; ++q) {
            uN[k] += csize[q];
            one[k] &= clo[q] >= 0;
        }
    }
    Buf<int32_t> gcl;  // each group's cluster per grouping; n_clusters: none
    if (!gcl.alloc(K * G, false)) return E_MEMORY;
    for (int64_t i = 0; i < K * G; ++i) gcl[i] = static_cast<int32_t>(t.n_clusters);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t q = t.gr_ptr[k]; q < t.gr_ptr[k + 1]; ++q)
            for (int64_t m = t.cl_ptr[q]; m < t.cl_ptr[q + 1]; ++m)
                for (int64_t g = t.cl_run[2 * m]; g < t.cl_run[2 * m + 1]; ++g) gcl[k * G + g] = static_cast<int32_t>(q);
    Buf<int64_t> mult, wlp, clp;  // the cost model's terms (Ctx)
    if (!mult.alloc(t.n_clusters, true) || !wlp.alloc(K, true) || !clp.alloc(K, true)) return E_MEMORY;
    const int64_t f = t.tie_correct ? 2 : 1;
    for (int64_t k = 0; k < K; ++k) {
        const int64_t nk = t.gr_ptr[k + 1] - t.gr_ptr[k], nrest = t.gr_rest_ptr[k + 1] - t.gr_rest_ptr[k];
        clp[k] = nk;
        if (nrest) {
            wlp[k] += 2;
            clp[k] += nk + 2 + 2 * nrest;
        }
        for (int64_t jb = t.gr_job_ptr[k]; jb < t.gr_job_ptr[k + 1]; ++jb) {
            wlp[k] += 2;
            clp[k] += t.job_ref_ptr[jb + 1] - t.job_ref_ptr[jb] + 2;
            for (int64_t m = t.job_ref_ptr[jb]; m < t.job_ref_ptr[jb + 1]; ++m) mult[t.job_ref[m]] += 1;
            for (int64_t m = t.job_cmp_ptr[jb]; m < t.job_cmp_ptr[jb + 1]; ++m) {
                mult[t.target[t.job_cmp[m]]] += f;
                clp[k] += f + 1;
            }
        }
    }
    bool sum = K >= 2;
    for (int64_t k = 0; k < K; ++k) sum |= t.gr_job_ptr[k + 1] - t.gr_job_ptr[k] >= 2;
    Scratch* scratch = new (std::nothrow) Scratch[T];
    if (!scratch) return E_MEMORY;
    const Ctx ctx{&t, &o, N, C, csize.p, uN.p, clo.p, chi.p, one.p, gcl.p, mult.p, wlp.p, clp.p, t.tie_correct, N < (int64_t(1) << 21), N < (int64_t(1) << 17), lpu, t.mode, sum};

    const int64_t PF = t.prefetch_rows > 0 ? t.prefetch_rows : ED_PF, PL = t.prefetch_lines > 0 ? t.prefetch_lines : ED_PL;
    for (int64_t ib = 0; ib < nb && !err; ++ib) {
        double t0 = omp_get_wtime();
        const int64_t j0 = blk[ib], j1 = blk[ib + 1], bg = j1 - j0;
        boff[0] = 0;
        for (int64_t jj = 0; jj < bg; ++jj) boff[jj + 1] = boff[jj] + tot[j0 + jj];
        int maxl = 0, suspect = 0;
#pragma omp parallel for num_threads(T) schedule(static, 1) reduction(| : err, suspect) reduction(max : maxl)
        for (int k = 0; k < T; ++k) {  // chunk k, as in pass 0
            u32* f = fb + static_cast<int64_t>(k) * FS;
            const int32_t* cc = cb + static_cast<int64_t>(k) * CS + j0;
            for (int64_t jj = 0; jj < bg; ++jj) f[jj] = static_cast<u32>(boff[jj] + cc[jj]);
            int64_t g = 0;
            while (g < G && gstart[g] < chunk[k]) ++g;
            u16* s = stream.p;
            u32 ml = 0;
            uint64_t mlu = 0;
            __m128d vmin = _mm_setzero_pd();
#ifdef ED_VW
            vd vminv = {};
            vi vml = {};
#endif
            for (int64_t p = chunk[k]; p < chunk[k + 1]; ++p) {
                while (g < G && gstart[g] == p) {  // group g starts here: remember where, in every gene
                    u32* gg = goff.p + g;
                    for (int64_t jj = 0; jj < bg; ++jj) gg[jj * (G + 1)] = f[jj];
                    ++g;
                }
                const int64_t r = perm[p];
                if (m.dense) {
                    const V* x = data + r * m.ld + j0;
                    for (int64_t jj = 0; jj < bg; ++jj) {
                        if (x[jj] != 0) {
                            const uint64_t l = level_fast(static_cast<double>(x[jj]), lpu, vmin);
                            mlu = l > mlu ? l : mlu;
                            s[f[jj]++] = static_cast<u16>(l);
                        }
                    }
                } else {
                    if (p + PF < chunk[k + 1]) {  // the row PF positions ahead: its cursor targets
                        const int64_t c2 = cur[p + PF];
                        for (int64_t pl = 0; pl < PL; ++pl) {
                            __builtin_prefetch(idx + c2 + 16 * pl);
                            __builtin_prefetch(data + c2 + 16 * pl);
                        }
                        __builtin_prefetch(ptr + perm[p + PF] + 1);
                    }
                    int64_t q = cur[p];
                    const int64_t b = ptr[r + 1];
#ifdef ED_VW
                    // 8 at a time while the 8th is still in the block (indices rise within a row), then one by one
                    while (q + 8 <= b && static_cast<int64_t>(idx[q + 7]) < j1) {
                        for (int h = 0; h < 8; h += ED_VW) {
                            const vi l = level_v(data + q + h, lpu, vminv);
                            vml = l > vml ? l : vml;
                            for (int i = 0; i < ED_VW; ++i) {
                                const u32 at = f[static_cast<int64_t>(idx[q + h + i]) - j0]++;
                                s[at] = static_cast<u16>(l[i]);
                                // a store whose line has left L1 waits for it: this gene's next line (the 32 values
                                // after this one) is asked for now, from the address just computed
                                __builtin_prefetch(s + at + ED_PW, 1, 3);
                            }
                        }
                        q += 8;
                    }
#endif
                    for (; q < b; ++q) {
                        const int64_t j = static_cast<int64_t>(idx[q]);
                        if (j >= j1) break;
                        const uint64_t l = level_fast(static_cast<double>(data[q]), lpu, vmin);
                        mlu = l > mlu ? l : mlu;
                        s[f[j - j0]++] = static_cast<u16>(l);
                    }
                    cur[p] = q;
                }
            }
#ifdef ED_VW
            for (int i = 0; i < ED_VW; ++i) {
                if (static_cast<uint64_t>(vml[i]) > mlu) mlu = static_cast<uint64_t>(vml[i]);
                if (vminv[i] < 0.0) suspect = 1;
            }
#endif
            if (mlu > static_cast<uint64_t>(MAX_LEVEL) || _mm_cvtsd_f64(vmin) < 0.0) suspect = 1;
            ml = static_cast<u32>(mlu < static_cast<uint64_t>(MAX_LEVEL) ? mlu : MAX_LEVEL);
            maxl = static_cast<int>(imax(maxl, ml));  // a thread may do several chunks
        }
        if (suspect) {  // name the error: the exact checks over every included row
            int e = 0;
            for (int64_t p = 0; p < N; ++p) {
                const int64_t r = perm[p];
                if (m.dense) {
                    for (int64_t j = 0; j < ng; ++j) level_of(static_cast<double>(data[r * m.ld + j]), lpu, e);
                } else {
                    for (int64_t q = ptr[r]; q < ptr[r + 1]; ++q) level_of(static_cast<double>(data[q]), lpu, e);
                }
            }
            err |= e ? e : E_RANGE;  // E_RANGE: v + 0.5 rounded up to 2^16 at the very edge
        }
        if (err) break;
        for (int64_t jj = 0; jj < bg; ++jj) goff[jj * (G + 1) + G] = static_cast<u32>(boff[jj + 1]);

        double t1 = omp_get_wtime();
        tm[2] += t1 - t0;
        int bad = 0;
#pragma omp parallel num_threads(T) reduction(| : bad)
        {
            Scratch& S = scratch[omp_get_thread_num()];
            if (!S.ensure(maxl + 1)) bad |= E_MEMORY;
#pragma omp for schedule(dynamic, 1)
            for (int64_t jj = 0; jj < bg; ++jj) {
                if (bad) continue;
                if (!gene(ctx, S, stream.p + boff[jj], boff[jj + 1] - boff[jj], goff.p + jj * (G + 1),
                          static_cast<u32>(boff[jj]), j0 + jj))
                    bad |= E_MEMORY;
            }
        }
        err |= bad;
        tm[3] += omp_get_wtime() - t1;
    }
    delete[] scratch;
    if (t.profile)
        std::fprintf(stderr, "eca_deg: %d threads, %lld rows, %lld genes, %lld blocks: total %.3fs, pass 0 %.3fs, copy %.3fs, count %.3fs\n",
                     T, (long long)N, (long long)ng, (long long)nb, omp_get_wtime() - tm[0], tm[1], tm[2], tm[3]);
    return err;
}

}  // namespace

int run(const Matrix& m, const Tests& t, const Out& o) {
    if (m.dense) return m.f64 ? run_t<double, int32_t>(m, t, o) : run_t<float, int32_t>(m, t, o);
    if (m.idx64) return m.f64 ? run_t<double, int64_t>(m, t, o) : run_t<float, int64_t>(m, t, o);
    return m.f64 ? run_t<double, int32_t>(m, t, o) : run_t<float, int32_t>(m, t, o);
}

}  // namespace ED_NS
}  // namespace ed
