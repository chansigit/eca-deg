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
    bool alloc(int64_t count, bool zero) {
        std::free(p);
        n = count;
        p = static_cast<T*>(zero ? std::calloc(count > 0 ? count : 1, sizeof(T))
                                 : std::malloc((count > 0 ? count : 1) * sizeof(T)));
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

inline u128 f3(int64_t t) {  // t^3 - t, the tie term of t equal values
    const u128 x = static_cast<u128>(static_cast<uint64_t>(t));
    return x * x * x - x;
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
    const double var4 = static_cast<double>(na) * static_cast<double>(nr) * static_cast<double>(q) /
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
#ifndef ED_PW  // the vector copy prefetches the stream lines of the values ED_PW positions ahead, for writing
#define ED_PW 32
#endif

struct Scratch {
    Buf<int32_t> h, w, hr, wr, ha;  // per level; kept zero between genes, except w and wr
    Buf<int32_t> hg;                // the counting mode: one histogram per group
    bool ensure(int64_t levels) {
        return h.grow_zero(levels) && w.grow_zero(levels) && hr.grow_zero(levels) && wr.grow_zero(levels) &&
               ha.grow_zero(levels);
    }
};

struct Ctx {
    const Tests* t;
    const Out* o;
    int64_t N, C, G;
    const int64_t* size;  // rows per group
    bool tie;
    bool small;  // N < 2^21: every tie sum fits in int64
    double lpu;
    int mode;  // 0: per gene the cheaper of walking and counting, 1: walk, 2: count
};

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
inline u128 tie_sum(const int32_t* a, const int32_t* b, int64_t n, bool small) {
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

// Prefix weights w[l] = 2 * (rows below l) + (rows at l) of histogram h over [0, n); returns sum of l * h[l].
inline int64_t weights(const int32_t* h, int32_t* w, int64_t n) {
    int64_t below = 0, ls = 0;
    for (int64_t l = 0; l < n; ++l) {
        const int64_t k = h[l];
        w[l] = static_cast<int32_t>(2 * below + k);
        below += k;
        ls += l * k;
    }
    return ls;
}

// Walking: each comparison reads the entries of its groups.
void gene_walk(const Ctx& c, Scratch& S, const u16* s, int64_t len, const u32* go, u32 base, int64_t j, int64_t L) {
    const Tests& t = *c.t;
    const int64_t N = c.N, Lp = L + 1;
    if (t.n_rest > 0) {  // against the rest: one histogram of every included row
        int32_t* h = S.h.p;
        int32_t* w = S.w.p;
        for (int64_t e = 0; e < len; ++e) h[s[e]]++;
        h[0] += static_cast<int32_t>(N - len);
        const int64_t lsum = weights(h, w, Lp);
        const u128 ties = c.tie ? tie_sum(h, nullptr, Lp, c.small) : 0;
        const int64_t nztot = N - h[0];
        for (int32_t i = 0; i < t.n_rest; ++i) {
            const int32_t ci = t.rest[i], g = t.target[ci];
            const int64_t a = go[g] - base, b = go[g + 1] - base;
            int64_t u2 = 0, nz = 0, ls = 0;
            for (int64_t e = a; e < b; ++e) {
                const int64_t l = s[e];
                u2 += w[l];
                nz += l != 0;
                ls += l;
            }
            const int64_t na = c.size[g], nr = N - na;
            u2 += (na - (b - a)) * static_cast<int64_t>(w[0]) - na * na;
            put(c, j, ci, u2, na, nr, ties, nz, nztot - nz, ls, lsum - ls);
        }
        std::memset(h, 0, Lp * sizeof(int32_t));
    }
    for (int32_t jb = 0; jb < t.n_jobs; ++jb) {  // against a set of groups
        int32_t* hr = S.hr.p;
        int32_t* wr = S.wr.p;
        int32_t* ha = S.ha.p;
        int64_t nr = 0, runs = 0;
        for (int64_t m = t.job_ref_ptr[jb]; m < t.job_ref_ptr[jb + 1]; ++m) {
            const int32_t g = t.job_ref[m];
            const int64_t a = go[g] - base, b = go[g + 1] - base;
            for (int64_t e = a; e < b; ++e) hr[s[e]]++;
            nr += c.size[g];
            runs += b - a;
        }
        hr[0] += static_cast<int32_t>(nr - runs);
        const int64_t lsr = weights(hr, wr, Lp);
        const u128 tiesr = c.tie ? tie_sum(hr, nullptr, Lp, c.small) : 0;
        const int64_t nzr = nr - hr[0];
        for (int64_t m = t.job_cmp_ptr[jb]; m < t.job_cmp_ptr[jb + 1]; ++m) {
            const int32_t ci = t.job_cmp[m], g = t.target[ci];
            const int64_t a = go[g] - base, b = go[g + 1] - base;
            const int64_t na = c.size[g];
            int64_t u2 = 0, nz = 0, ls = 0;
            u128 ties = tiesr;
            if (c.tie && c.small) {
                // the pooled tie term t^3 - t of a level grows by 3x(x + 1) when its count goes from x to x + 1:
                // added while walking (ha: the group's own counts so far), so a second walk only clears ha
                int64_t d = 0;
                for (int64_t e = a; e < b; ++e) {
                    const int64_t l = s[e];
                    const int64_t x = hr[l] + ha[l];
                    u2 += wr[l];
                    nz += l != 0;
                    ls += l;
                    d += 3 * x * (x + 1);
                    ha[l]++;
                }
                const int64_t x0 = hr[0] + ha[0], x1 = x0 + (na - (b - a));  // the zeros not stored
                d += (x1 * x1 * x1 - x1) - (x0 * x0 * x0 - x0);
                ties += static_cast<u128>(d);
                u2 += (na - (b - a)) * static_cast<int64_t>(wr[0]);
                ha[0] = 0;
                for (int64_t e = a; e < b; ++e) ha[s[e]] = 0;
                put(c, j, ci, u2, na, nr, ties, nz, nzr, ls, lsr);
                continue;
            }
            for (int64_t e = a; e < b; ++e) {  // ha: the group's own histogram, for the tie terms
                const int64_t l = s[e];
                u2 += wr[l];
                nz += l != 0;
                ls += l;
                ha[l]++;
            }
            u2 += (na - (b - a)) * static_cast<int64_t>(wr[0]);
            // the pooled tie terms change only at the levels the group has; the walk also clears ha
            ha[0] += static_cast<int32_t>(na - (b - a));
            if (c.tie) {
                for (int64_t e = a - 1; e < b; ++e) {
                    const int64_t l = e < a ? 0 : s[e];
                    if (ha[l]) ties += f3(hr[l] + ha[l]) - f3(hr[l]);
                    ha[l] = 0;
                }
            } else {
                ha[0] = 0;
                for (int64_t e = a; e < b; ++e) ha[s[e]] = 0;
            }
            put(c, j, ci, u2, na, nr, ties, nz, nzr, ls, lsr);
        }
        std::memset(hr, 0, Lp * sizeof(int32_t));
    }
}

// Counting: one histogram per group, then every comparison works on histograms only (dense genes).
bool gene_count(const Ctx& c, Scratch& S, const u16* s, const u32* go, u32 base, int64_t j, int64_t L) {
    const Tests& t = *c.t;
    const int64_t N = c.N, G = c.G, Lp = L + 1;
    if (S.hg.n < G * Lp && !S.hg.alloc(G * Lp, false)) return false;
    int32_t* hg = S.hg.p;
    std::memset(hg, 0, G * Lp * sizeof(int32_t));
    for (int64_t g = 0; g < G; ++g) {
        int32_t* hh = hg + g * Lp;
        const int64_t a = go[g] - base, b = go[g + 1] - base;
        for (int64_t e = a; e < b; ++e) hh[s[e]]++;
        hh[0] += static_cast<int32_t>(c.size[g] - (b - a));
    }
    if (t.n_rest > 0) {
        int32_t* h = S.h.p;
        int32_t* w = S.w.p;
        for (int64_t g = 0; g < G; ++g) {
            const int32_t* hh = hg + g * Lp;
            for (int64_t l = 0; l < Lp; ++l) h[l] += hh[l];
        }
        const int64_t lsum = weights(h, w, Lp);
        const u128 ties = c.tie ? tie_sum(h, nullptr, Lp, c.small) : 0;
        const int64_t nztot = N - h[0];
        for (int32_t i = 0; i < t.n_rest; ++i) {
            const int32_t ci = t.rest[i], g = t.target[ci];
            const int32_t* hh = hg + g * Lp;
            int64_t u2 = 0, ls = 0;
            for (int64_t l = 0; l < Lp; ++l) {
                u2 += static_cast<int64_t>(hh[l]) * w[l];
                ls += l * hh[l];
            }
            const int64_t na = c.size[g], nr = N - na, nz = na - hh[0];
            put(c, j, ci, u2 - na * na, na, nr, ties, nz, nztot - nz, ls, lsum - ls);
        }
        std::memset(h, 0, Lp * sizeof(int32_t));
    }
    for (int32_t jb = 0; jb < t.n_jobs; ++jb) {
        int32_t* hr = S.hr.p;
        int32_t* wr = S.wr.p;
        int64_t nr = 0;
        for (int64_t m = t.job_ref_ptr[jb]; m < t.job_ref_ptr[jb + 1]; ++m) {
            const int32_t g = t.job_ref[m];
            const int32_t* hh = hg + g * Lp;
            for (int64_t l = 0; l < Lp; ++l) hr[l] += hh[l];
            nr += c.size[g];
        }
        const int64_t lsr = weights(hr, wr, Lp);
        const int64_t nzr = nr - hr[0];
        for (int64_t m = t.job_cmp_ptr[jb]; m < t.job_cmp_ptr[jb + 1]; ++m) {
            const int32_t ci = t.job_cmp[m], g = t.target[ci];
            const int32_t* hh = hg + g * Lp;
            int64_t u2 = 0, ls = 0;
            for (int64_t l = 0; l < Lp; ++l) {
                u2 += static_cast<int64_t>(hh[l]) * wr[l];
                ls += l * hh[l];
            }
            const int64_t na = c.size[g], nz = na - hh[0];
            const u128 ties = c.tie ? tie_sum(hr, hh, Lp, c.small) : 0;
            put(c, j, ci, u2, na, nr, ties, nz, nzr, ls, lsr);
        }
        std::memset(hr, 0, Lp * sizeof(int32_t));
    }
    return true;
}

// All comparisons for one gene. s: its levels, groups in order; go[g]..go[g+1]: group g's run in s.
bool gene(const Ctx& c, Scratch& S, const u16* s, int64_t len, const u32* go, u32 base, int64_t j) {
    const Tests& t = *c.t;
    u16 mx = 0;
    for (int64_t e = 0; e < len; ++e) mx = s[e] > mx ? s[e] : mx;
    const int64_t L = mx, Lp = L + 1;
    int mode = c.mode;
    if (mode == 0) {  // entry steps against level steps, which vectorize: COUNT_WEIGHT / 8 of an entry step
        const int64_t k = c.tie ? 2 : 1;
        int64_t walk = 0, count = 2 * len + c.G * Lp;
        if (t.n_rest > 0) {
            walk += 2 * len + 2 * Lp;
            count += c.G * Lp + 2 * Lp + 2 * t.n_rest * Lp;
        }
        for (int32_t jb = 0; jb < t.n_jobs; ++jb) {
            for (int64_t m = t.job_ref_ptr[jb]; m < t.job_ref_ptr[jb + 1]; ++m)
                walk += go[t.job_ref[m] + 1] - go[t.job_ref[m]];
            walk += 2 * Lp;
            count += (t.job_ref_ptr[jb + 1] - t.job_ref_ptr[jb] + 2) * Lp;
            for (int64_t m = t.job_cmp_ptr[jb]; m < t.job_cmp_ptr[jb + 1]; ++m) {
                const int32_t g = t.target[t.job_cmp[m]];
                walk += k * (go[g + 1] - go[g]);
                count += (k + 1) * Lp;
            }
        }
        mode = count * (t.count_weight > 0 ? t.count_weight : COUNT_WEIGHT) < walk * 8 ? 2 : 1;
    }
    if (mode == 2) return gene_count(c, S, s, go, base, j, L);
    gene_walk(c, S, s, len, go, base, j, L);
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
    if (!cnt.alloc(static_cast<int64_t>(T) * ng, true) || !tot.alloc(ng, false)) return E_MEMORY;
    if (!m.dense && !cur.alloc(N, false)) return E_MEMORY;
    int err = 0;
    tm[1] = omp_get_wtime();
#pragma omp parallel num_threads(T) reduction(| : err)
    {
        const int k = omp_get_thread_num();
        int32_t* cc = cnt.p + static_cast<int64_t>(k) * ng;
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
            const int64_t v = cnt[static_cast<int64_t>(k) * ng + j];
            cnt[static_cast<int64_t>(k) * ng + j] = static_cast<int32_t>(run);
            run += v;
        }
        tot[j] = run;
    }

    // 3. blocks of genes: about block_entries entries, and a bounded table of group starts
    const int64_t maxbg = imax(1, (int64_t(1) << 22) / (G + 1));
    Buf<int64_t> blk;
    if (!blk.alloc(ng + 1, false)) return E_MEMORY;
    int64_t nb = 0, acc = 0, maxent = 0, maxg = 0;
    blk[0] = 0;
    for (int64_t j = 0; j < ng; ++j) {
        if (j > blk[nb] && (acc + tot[j] > t.block_entries || j - blk[nb] >= maxbg)) {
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
    if (!stream.alloc(maxent, false) || !goff.alloc(maxg * (G + 1), false) || !boff.alloc(maxg + 1, false) ||
        !fill.alloc(static_cast<int64_t>(T) * maxg, false))
        return E_MEMORY;
    Scratch* scratch = new (std::nothrow) Scratch[T];
    if (!scratch) return E_MEMORY;
    const Ctx ctx{&t, &o, N, t.n_comp, G, size.p, t.tie_correct, N < (int64_t(1) << 21), lpu, t.mode};

    const int64_t PF = t.prefetch_rows > 0 ? t.prefetch_rows : ED_PF, PL = t.prefetch_lines > 0 ? t.prefetch_lines : ED_PL;
    for (int64_t ib = 0; ib < nb && !err; ++ib) {
        double t0 = omp_get_wtime();
        const int64_t j0 = blk[ib], j1 = blk[ib + 1], bg = j1 - j0;
        boff[0] = 0;
        for (int64_t jj = 0; jj < bg; ++jj) boff[jj + 1] = boff[jj] + tot[j0 + jj];
        int maxl = 0, suspect = 0;
#pragma omp parallel num_threads(T) reduction(| : err, suspect) reduction(max : maxl)
        {
            const int k = omp_get_thread_num();
            u32* f = fill.p + static_cast<int64_t>(k) * maxg;
            const int32_t* cc = cnt.p + static_cast<int64_t>(k) * ng + j0;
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
                        // a store whose line has left L1 waits for it; ask for the lines of 8 later stores now
                        if (q + ED_PW + 8 <= b && static_cast<int64_t>(idx[q + ED_PW + 7]) < j1)
                            for (int i = 0; i < 8; ++i)
                                __builtin_prefetch(s + f[static_cast<int64_t>(idx[q + ED_PW + i]) - j0], 1, 3);
                        for (int h = 0; h < 8; h += ED_VW) {
                            const vi l = level_v(data + q + h, lpu, vminv);
                            vml = l > vml ? l : vml;
                            for (int i = 0; i < ED_VW; ++i)
                                s[f[static_cast<int64_t>(idx[q + h + i]) - j0]++] = static_cast<u16>(l[i]);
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
            maxl = static_cast<int>(ml);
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
