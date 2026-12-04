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
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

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

struct Scratch {
    Buf<int32_t> h, w, hr, wr, ha;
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
    double lpu;
};

// All comparisons for one gene. s: its levels, groups in order; go[g]..go[g+1]: group g's run in s.
void gene(const Ctx& c, Scratch& S, const u16* s, int64_t len, const u32* go, u32 base, int64_t j) {
    const Tests& t = *c.t;
    const int64_t N = c.N, C = c.C;
    int64_t L = 0;
    for (int64_t e = 0; e < len; ++e) L = s[e] > L ? s[e] : L;
    double* z = c.o->z + j * C;
    int32_t* nz1 = c.o->nz1 + j * C;
    int32_t* nz2 = c.o->nz2 + j * C;
    float* m1 = c.o->mean1 + j * C;
    float* m2 = c.o->mean2 + j * C;

    if (t.n_rest > 0) {  // against the rest: one histogram of every included row
        int32_t* h = S.h.p;
        int32_t* w = S.w.p;
        for (int64_t e = 0; e < len; ++e) h[s[e]]++;
        h[0] += static_cast<int32_t>(N - len);
        int64_t below = 0, lsum = 0;
        u128 ties = 0;
        for (int64_t l = 0; l <= L; ++l) {
            const int64_t k = h[l];
            w[l] = static_cast<int32_t>(2 * below + k);
            below += k;
            lsum += l * k;
            if (c.tie && k > 1) ties += f3(k);
        }
        const int64_t nztot = N - h[0];
        for (int32_t i = 0; i < t.n_rest; ++i) {
            const int32_t ci = t.rest[i];
            const int32_t g = t.target[ci];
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
            z[ci] = zscore(u2, na, nr, ties, c.tie);
            nz1[ci] = static_cast<int32_t>(nz);
            nz2[ci] = static_cast<int32_t>(nztot - nz);
            m1[ci] = static_cast<float>(static_cast<double>(ls) / (c.lpu * static_cast<double>(na)));
            m2[ci] = static_cast<float>(static_cast<double>(lsum - ls) / (c.lpu * static_cast<double>(nr)));
        }
        std::memset(h, 0, (L + 1) * sizeof(int32_t));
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
        int64_t below = 0, lsr = 0;
        u128 tiesr = 0;
        for (int64_t l = 0; l <= L; ++l) {
            const int64_t k = hr[l];
            wr[l] = static_cast<int32_t>(2 * below + k);
            below += k;
            lsr += l * k;
            if (c.tie && k > 1) tiesr += f3(k);
        }
        const int64_t nzr = nr - hr[0];
        for (int64_t m = t.job_cmp_ptr[jb]; m < t.job_cmp_ptr[jb + 1]; ++m) {
            const int32_t ci = t.job_cmp[m];
            const int32_t g = t.target[ci];
            const int64_t a = go[g] - base, b = go[g + 1] - base;
            const int64_t na = c.size[g];
            int64_t u2 = 0, nz = 0, ls = 0;
            for (int64_t e = a; e < b; ++e) {
                const int64_t l = s[e];
                u2 += wr[l];
                nz += l != 0;
                ls += l;
            }
            u2 += (na - (b - a)) * static_cast<int64_t>(wr[0]);
            u128 ties = tiesr;
            if (c.tie) {  // tie terms of the pooled histogram: change only at the levels the group has
                for (int64_t e = a; e < b; ++e) ha[s[e]]++;
                ha[0] += static_cast<int32_t>(na - (b - a));
                ties += f3(hr[0] + ha[0]) - f3(hr[0]);
                ha[0] = 0;
                for (int64_t e = a; e < b; ++e) {
                    const int64_t l = s[e];
                    if (ha[l]) {
                        ties += f3(hr[l] + ha[l]) - f3(hr[l]);
                        ha[l] = 0;
                    }
                }
            }
            z[ci] = zscore(u2, na, nr, ties, c.tie);
            nz1[ci] = static_cast<int32_t>(nz);
            nz2[ci] = static_cast<int32_t>(nzr);
            m1[ci] = static_cast<float>(static_cast<double>(ls) / (c.lpu * static_cast<double>(na)));
            m2[ci] = static_cast<float>(static_cast<double>(lsr) / (c.lpu * static_cast<double>(nr)));
        }
        std::memset(hr, 0, (L + 1) * sizeof(int32_t));
    }
}

template <class V, class I>
int run_t(const Matrix& m, const Tests& t, const Out& o) {
    const int T = t.n_threads > 0 ? t.n_threads : 1;
    const int64_t n = m.n_rows, ng = m.n_cols, G = t.n_groups;
    const V* data = static_cast<const V*>(m.data);
    const I* idx = static_cast<const I*>(m.indices);
    const int64_t* ptr = m.indptr;
    const double lpu = t.levels_per_unit;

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
                const int64_t a = ptr[r], b = ptr[r + 1];
                cur[p] = a;
                int64_t prev = -1;
                for (int64_t q = a; q < b; ++q) {
                    const int64_t j = static_cast<int64_t>(idx[q]);
                    if (j < 0 || j >= ng) {
                        err |= E_INDEX;
                        continue;
                    }
                    if (j <= prev) err |= E_UNSORTED;
                    prev = j;
                    cc[j]++;
                }
            }
        }
    }
    if (err) return err;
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
    const Ctx ctx{&t, &o, N, t.n_comp, G, size.p, t.tie_correct, lpu};

    for (int64_t ib = 0; ib < nb && !err; ++ib) {
        const int64_t j0 = blk[ib], j1 = blk[ib + 1], bg = j1 - j0;
        boff[0] = 0;
        for (int64_t jj = 0; jj < bg; ++jj) boff[jj + 1] = boff[jj] + tot[j0 + jj];
        int maxl = 0;
#pragma omp parallel num_threads(T) reduction(| : err) reduction(max : maxl)
        {
            const int k = omp_get_thread_num();
            u32* f = fill.p + static_cast<int64_t>(k) * maxg;
            const int32_t* cc = cnt.p + static_cast<int64_t>(k) * ng + j0;
            for (int64_t jj = 0; jj < bg; ++jj) f[jj] = static_cast<u32>(boff[jj] + cc[jj]);
            int64_t g = 0;
            while (g < G && gstart[g] < chunk[k]) ++g;
            u16* s = stream.p;
            u32 ml = 0;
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
                            const u32 l = level_of(static_cast<double>(x[jj]), lpu, err);
                            ml = l > ml ? l : ml;
                            s[f[jj]++] = static_cast<u16>(l);
                        }
                    }
                } else {
                    int64_t q = cur[p];
                    const int64_t b = ptr[r + 1];
                    for (; q < b; ++q) {
                        const int64_t j = static_cast<int64_t>(idx[q]);
                        if (j >= j1) break;
                        const u32 l = level_of(static_cast<double>(data[q]), lpu, err);
                        ml = l > ml ? l : ml;
                        s[f[j - j0]++] = static_cast<u16>(l);
                    }
                    cur[p] = q;
                }
            }
            maxl = static_cast<int>(ml);
        }
        if (err) break;
        for (int64_t jj = 0; jj < bg; ++jj) goff[jj * (G + 1) + G] = static_cast<u32>(boff[jj + 1]);

        int bad = 0;
#pragma omp parallel num_threads(T) reduction(| : bad)
        {
            Scratch& S = scratch[omp_get_thread_num()];
            if (!S.ensure(maxl + 1)) bad |= E_MEMORY;
#pragma omp for schedule(dynamic, 1)
            for (int64_t jj = 0; jj < bg; ++jj) {
                if (bad) continue;
                gene(ctx, S, stream.p + boff[jj], boff[jj + 1] - boff[jj], goff.p + jj * (G + 1),
                     static_cast<u32>(boff[jj]), j0 + jj);
            }
        }
        err |= bad;
    }
    delete[] scratch;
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
