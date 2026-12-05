// Result tables, compiled once for baseline x86-64 (the math functions only here, never in the engine variants;
// emath.hpp's, not the system's, so that every machine and the GPU give the same bytes).
// Per comparison: its genes by z (highest first, ties by gene index), the first k of them, with p, BH-adjusted p
// over all genes, log fold change and fractions. BH: genes by |z| descending (p ascending), q = suffix minimum of
// p * m / rank over the last positions of the tie blocks; a gene's adjusted p is q at the last position of its tie
// block (statsmodels' fdr_bh). With k < m only the head of the |z| order whose p can still lower an output's q is
// evaluated: a term p * m / rank is at least p, so positions with p above every output's own term change nothing.
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include "eca_deg.hpp"
#include "emath.hpp"

namespace ed {

namespace {

// (key, index) pairs into ascending key order, stable (equal keys keep their order): LSD radix on bits 31..63 of the
// key (3 passes of 11 bits; a pass whose digit is the same for every key is skipped), then insertion sort, which
// moves only keys equal in those bits.
void sort_kv(uint64_t* key, int32_t* idx, uint64_t* kt, int32_t* it, uint32_t* cnt, int64_t n) {
    constexpr int D = 3, B = 11, NB = 1 << B, SH = 31;
    if (n < 2) return;
    std::memset(cnt, 0, sizeof(uint32_t) * D * NB);
    for (int64_t i = 0; i < n; ++i)
        for (int d = 0; d < D; ++d) cnt[d * NB + ((key[i] >> (SH + B * d)) & (NB - 1))]++;
    uint64_t *ks = key, *kd = kt;
    int32_t *is = idx, *id = it;
    for (int d = 0; d < D; ++d) {
        uint32_t* c = cnt + d * NB;
        if (c[(ks[0] >> (SH + B * d)) & (NB - 1)] == static_cast<uint32_t>(n)) continue;
        uint32_t s = 0;
        for (int b = 0; b < NB; ++b) {
            const uint32_t x = c[b];
            c[b] = s;
            s += x;
        }
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t o = c[(ks[i] >> (SH + B * d)) & (NB - 1)]++;
            kd[o] = ks[i];
            id[o] = is[i];
        }
        std::swap(ks, kd);
        std::swap(is, id);
    }
    if (ks != key) {
        std::memcpy(key, ks, sizeof(uint64_t) * n);
        std::memcpy(idx, is, sizeof(int32_t) * n);
    }
    for (int64_t i = 1; i < n; ++i) {
        const uint64_t x = key[i];
        const int32_t y = idx[i];
        int64_t j = i;
        while (j > 0 && key[j - 1] > x) {
            key[j] = key[j - 1];
            idx[j] = idx[j - 1];
            --j;
        }
        key[j] = x;
        idx[j] = y;
    }
}

inline uint64_t bits(double x) {
    uint64_t u;
    std::memcpy(&u, &x, 8);
    return u;
}
inline double from_bits(uint64_t u) {
    double x;
    std::memcpy(&x, &u, 8);
    return x;
}
}  // namespace

void table(const TableIn& in, const TableOut& out) {
    const int64_t m = in.n_genes, C = in.n_comp, k = in.k;
    constexpr int64_t TB = 8;  // comparisons per tile: one cache line of the gene-major z
    const int64_t tiles = (C + TB - 1) / TB;
    const double dm = static_cast<double>(m);
    const bool wide = k * 8 > m;  // most genes go out: the tile's means and counts contiguous too
    const LogfcFn lfc = wide ? logfc_fn() : nullptr;  // then every gene's log fold change at once, in vectors
    // no more threads than tiles (each thread's work space is ~100 bytes per gene); an allocation failure inside the
    // parallel region must not leave it as an exception (that ends the process): it is raised after the region
    const int nthr = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(in.n_threads > 0 ? in.n_threads : 1, tiles)));
    int oom = 0;
#pragma omp parallel num_threads(nthr) reduction(| : oom)
    {
        // order: one slot more, for the unconditional store after the last negative z (the positives behind it)
        std::vector<int32_t> order, ga, it, pos, be;
        std::vector<uint64_t> ka, kt;
        std::vector<double> zt, q, pb;
        std::vector<float> m1t, m2t;
        std::vector<int32_t> n1t, n2t;
        std::vector<double> lf;
        std::vector<uint32_t> cnt;
        try {
            order.resize(m + 1), ga.resize(m), it.resize(m), pos.resize(m), be.resize(m), ka.resize(m), kt.resize(m);
            zt.resize(TB * m), q.resize(m), pb.resize(m), cnt.resize(4 << 11);
            if (wide) m1t.resize(TB * m), m2t.resize(TB * m), n1t.resize(TB * m), n2t.resize(TB * m), lf.resize(m);
        } catch (const std::bad_alloc&) {
            oom = 1;
        }
#pragma omp for schedule(dynamic, 1)
        for (int64_t t = 0; t < tiles; ++t) {
            if (oom) continue;
            const int64_t c0 = t * TB, nt = std::min(TB, C - c0);
            for (int64_t g = 0; g < m; ++g)  // the tile's columns, contiguous
                for (int64_t i = 0; i < nt; ++i) zt[i * m + g] = in.z[g * in.ld + c0 + i];
            if (wide)
                for (int64_t g = 0; g < m; ++g)
                    for (int64_t i = 0; i < nt; ++i) {
                        const int64_t e = g * in.ld + c0 + i;
                        m1t[i * m + g] = in.mean1[e];
                        m2t[i * m + g] = in.mean2[e];
                        n1t[i * m + g] = in.nz1[e];
                        n2t[i * m + g] = in.nz2[e];
                    }
            for (int64_t i = 0; i < nt; ++i) {
                const int64_t c = c0 + i;
                const double* z = zt.data() + i * m;
                // genes by |z| descending: ascending ~bits(|z|) (non-negative doubles order as their bits)
                for (int64_t g = 0; g < m; ++g) {
                    ka[g] = ~bits(std::fabs(z[g]));
                    ga[g] = static_cast<int32_t>(g);
                }
                sort_kv(ka.data(), ga.data(), kt.data(), it.data(), cnt.data(), m);
                auto az = [&](int64_t r) { return from_bits(~ka[r]); };
                for (int64_t r = 0; r < m; ++r) pos[ga[r]] = static_cast<int32_t>(r);
                auto block_end = [&](int64_t r) {
                    while (r + 1 < m && ka[r + 1] == ka[r]) ++r;
                    return r;
                };
                // genes by z descending (ties by gene index), the first k, read off the |z| order: the positive z in
                // it, then the zeros (its tail, by gene), then the negative z backwards with each run of equal z
                // turned back to gene order (stores unconditional, counts by the sign: no branch on it)
                {
                    int64_t n = 0, zs = m;
                    for (int64_t r = 0; r < m && n < k; ++r) {
                        order[n] = ga[r];
                        n += z[ga[r]] > 0.0;
                    }
                    while (zs > 0 && ka[zs - 1] == ~uint64_t(0)) --zs;  // |z| = 0
                    for (int64_t r = zs; r < m && n < k; ++r) order[n++] = ga[r];
                    if (n < k) {  // all of the negatives (every gene has its place: n reaches m)
                        const int64_t n0 = n;
                        for (int64_t r = zs - 1; r >= 0; --r) {
                            order[n] = ga[r];
                            n += z[ga[r]] < 0.0;
                        }
                        for (int64_t i = n0; i + 1 < n;) {
                            int64_t j = i + 1;
                            while (j < n && z[order[j]] == z[order[i]]) ++j;
                            std::reverse(order.begin() + i, order.begin() + j);
                            i = j;
                        }
                    }
                }
                // the head of the |z| order that matters: up to the first block whose p exceeds every output's term
                int64_t J = m;
                if (k < m) {
                    double theta = 0.0;
                    int64_t need = 0;
                    for (int64_t r = 0; r < k; ++r) {
                        const int64_t e = block_end(pos[order[r]]);
                        need = std::max(need, e + 1);
                        if (az(e) != 0.0)
                            theta = std::max(theta, em::erfc(az(e) * M_SQRT1_2) * dm / static_cast<double>(e + 1));
                    }
                    int64_t lo = need, hi = m;  // first position >= need with p > theta (p rises along the order)
                    while (lo < hi) {
                        const int64_t mid = (lo + hi) / 2;
                        if (em::erfc(az(mid) * M_SQRT1_2) > theta) hi = mid;
                        else lo = mid + 1;
                    }
                    J = lo;
                    while (J < m && J > 0 && ka[J] == ka[J - 1]) ++J;  // a whole tie block
                }
                double run = 1.0;
                for (int64_t r = J - 1; r >= 0; --r) {
                    // p = 1 at |z| = 0 and p * m / (r + 1) grows inside a tie block: neither can lower the minimum
                    if (r == J - 1 || ka[r] != ka[r + 1]) {
                        be[r] = static_cast<int32_t>(r);
                        const double a = az(r);
                        const double p = a != 0.0 ? em::erfc(a * M_SQRT1_2) : 1.0;
                        pb[r] = p;
                        if (a != 0.0) run = std::min(run, p * dm / static_cast<double>(r + 1));
                    } else {
                        pb[r] = pb[r + 1];
                        be[r] = be[r + 1];
                    }
                    q[r] = run;
                }
                const double n1 = static_cast<double>(in.n1[c]), n2 = static_cast<double>(in.n2[c]);
                if (wide) lfc(m1t.data() + i * m, m2t.data() + i * m, lf.data(), m);
                for (int64_t r = 0; r < k; ++r) {
                    const int64_t g = order[r], e = g * in.ld + c, o = c * k + r;
                    const int64_t b = be[pos[g]];
                    out.gene[o] = static_cast<int32_t>(g);
                    out.z[o] = z[g];
                    out.p[o] = pb[b];
                    out.padj[o] = q[b];
                    const int64_t et = i * m + g;
                    const int32_t c1 = wide ? n1t[et] : in.nz1[e], c2 = wide ? n2t[et] : in.nz2[e];
                    if (wide) {
                        out.logfc[o] = lf[g];
                    } else {
                        out.logfc[o] = em::logfc(in.mean1[e], in.mean2[e]);
                    }
                    out.pct1[o] = c1 / n1;
                    out.pct2[o] = c2 / n2;
                }
                if (out.comp)  // by the threads that write the rows: numpy's repeat and tile were serial
                    for (int64_t r = 0; r < k; ++r) {
                        out.comp[c * k + r] = static_cast<int32_t>(c);
                        out.rank[c * k + r] = static_cast<int32_t>(r);
                    }
            }
        }
    }
    if (oom) throw std::bad_alloc();
}

}  // namespace ed
