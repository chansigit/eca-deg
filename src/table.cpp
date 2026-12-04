// Result tables, compiled once for baseline x86-64 (libm calls only here, never in the engine variants).
// Per comparison: its genes by z (highest first, ties by gene index), the first k of them, with p, BH-adjusted p
// over all genes, log fold change and fractions. BH: sort |z| descending (p ascending), q = suffix minimum of
// p * m / rank; a gene's adjusted p is q at the last position of its tie block in |z| (statsmodels' fdr_bh).
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "eca_deg.hpp"

namespace ed {

namespace {

// Non-negative doubles into descending order: LSD radix on bits 20..63 of the pattern (4 passes of 11 bits; a pass
// whose digit is the same for every value is skipped), then insertion sort, which moves only values equal in those
// bits. Same result as std::sort, about 5x faster for one comparison's genes.
void sort_desc(double* a, double* tmp, uint32_t* cnt, int64_t n) {
    constexpr int D = 4, B = 11, NB = 1 << B, SH = 20;
    if (n < 2) return;
    std::memset(cnt, 0, sizeof(uint32_t) * D * NB);
    for (int64_t i = 0; i < n; ++i) {
        uint64_t u;
        std::memcpy(&u, a + i, 8);
        u = ~u;
        for (int d = 0; d < D; ++d) cnt[d * NB + ((u >> (SH + B * d)) & (NB - 1))]++;
    }
    double *src = a, *dst = tmp;
    for (int d = 0; d < D; ++d) {
        uint32_t* c = cnt + d * NB;
        uint64_t u0;
        std::memcpy(&u0, src, 8);
        if (c[(~u0 >> (SH + B * d)) & (NB - 1)] == static_cast<uint32_t>(n)) continue;
        uint32_t s = 0;
        for (int b = 0; b < NB; ++b) {
            const uint32_t x = c[b];
            c[b] = s;
            s += x;
        }
        for (int64_t i = 0; i < n; ++i) {
            uint64_t u;
            std::memcpy(&u, src + i, 8);
            dst[c[(~u >> (SH + B * d)) & (NB - 1)]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (src != a) std::memcpy(a, src, sizeof(double) * n);
    for (int64_t i = 1; i < n; ++i) {
        const double x = a[i];
        int64_t j = i;
        while (j > 0 && a[j - 1] < x) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = x;
    }
}

}  // namespace

void table(const TableIn& in, const TableOut& out) {
    const int64_t m = in.n_genes, C = in.n_comp, k = in.k;
    constexpr int64_t TB = 8;  // comparisons per tile: one cache line of the gene-major z
    const int64_t tiles = (C + TB - 1) / TB;
#pragma omp parallel num_threads(in.n_threads > 0 ? in.n_threads : 1)
    {
        std::vector<int32_t> order(m);
        std::vector<double> zt(TB * m), az(m), q(m), tmp(m);
        std::vector<uint32_t> cnt(4 << 11);
#pragma omp for schedule(dynamic, 1)
        for (int64_t t = 0; t < tiles; ++t) {
            const int64_t c0 = t * TB, nt = std::min(TB, C - c0);
            for (int64_t g = 0; g < m; ++g)  // the tile's columns, contiguous
                for (int64_t i = 0; i < nt; ++i) zt[i * m + g] = in.z[g * in.ld + c0 + i];
            for (int64_t i = 0; i < nt; ++i) {
                const int64_t c = c0 + i;
                const double* z = zt.data() + i * m;
                for (int64_t g = 0; g < m; ++g) {
                    order[g] = static_cast<int32_t>(g);
                    az[g] = std::fabs(z[g]);
                }
                auto by_z = [z](int32_t a, int32_t b) { return z[a] > z[b] || (z[a] == z[b] && a < b); };
                if (k < m) std::partial_sort(order.begin(), order.begin() + k, order.end(), by_z);
                else std::sort(order.begin(), order.end(), by_z);
                sort_desc(az.data(), tmp.data(), cnt.data(), m);
                double run = 1.0;
                for (int64_t r = m - 1; r >= 0; --r) {
                    // p = 1 at |z| = 0 and p * m / (r + 1) grows inside a tie block: neither can lower the minimum
                    if (az[r] != 0.0 && (r == m - 1 || az[r] != az[r + 1])) {
                        const double p = std::erfc(az[r] * M_SQRT1_2);
                        run = std::min(run, p * static_cast<double>(m) / static_cast<double>(r + 1));
                    }
                    q[r] = run;
                }
                const double n1 = static_cast<double>(in.n1[c]), n2 = static_cast<double>(in.n2[c]);
                for (int64_t r = 0; r < k; ++r) {
                    const int64_t g = order[r], e = g * in.ld + c, o = c * k + r;
                    const double zz = z[g], a = std::fabs(zz);
                    // last position whose |z| >= a: az is descending
                    const int64_t last =
                        std::upper_bound(az.begin(), az.end(), a, [](double v, double x) { return v > x; }) - az.begin() - 1;
                    out.gene[o] = static_cast<int32_t>(g);
                    out.z[o] = zz;
                    out.p[o] = std::erfc(a * M_SQRT1_2);
                    out.padj[o] = q[last];
                    const double e1 = std::expm1(static_cast<double>(in.mean1[e])),
                                 e2 = std::expm1(static_cast<double>(in.mean2[e]));
                    out.logfc[o] = std::log2((e1 + 1e-9) / (e2 + 1e-9));
                    out.pct1[o] = in.nz1[e] / n1;
                    out.pct2[o] = in.nz2[e] / n2;
                }
            }
        }
    }
}

}  // namespace ed
