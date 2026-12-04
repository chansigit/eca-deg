// Result tables, compiled once for baseline x86-64 (libm calls only here, never in the engine variants).
// Per comparison: its genes by z (highest first, ties by gene index), the first k of them, with p, BH-adjusted p
// over all genes, log fold change and fractions. BH: sort |z| descending (p ascending), q = suffix minimum of
// p * m / rank; a gene's adjusted p is q at the last position of its tie block in |z| (statsmodels' fdr_bh).
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "eca_deg.hpp"

namespace ed {

void table(const TableIn& in, const TableOut& out) {
    const int64_t m = in.n_genes, C = in.n_comp, k = in.k;
#pragma omp parallel num_threads(in.n_threads > 0 ? in.n_threads : 1)
    {
        std::vector<int32_t> order(m);
        std::vector<double> az(m), q(m);
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < C; ++c) {
            const double* z = in.z + c;  // gene-major: z[g * C]
            for (int64_t g = 0; g < m; ++g) {
                order[g] = static_cast<int32_t>(g);
                az[g] = std::fabs(z[g * C]);
            }
            auto by_z = [&](int32_t a, int32_t b) { return z[a * C] > z[b * C] || (z[a * C] == z[b * C] && a < b); };
            if (k < m) std::partial_sort(order.begin(), order.begin() + k, order.end(), by_z);
            else std::sort(order.begin(), order.end(), by_z);
            std::sort(az.begin(), az.end(), [](double a, double b) { return a > b; });
            double run = 1.0;
            for (int64_t r = m - 1; r >= 0; --r) {
                const double p = std::erfc(az[r] * M_SQRT1_2);
                run = std::min(run, p * static_cast<double>(m) / static_cast<double>(r + 1));
                q[r] = run;
            }
            const double n1 = static_cast<double>(in.n1[c]), n2 = static_cast<double>(in.n2[c]);
            for (int64_t r = 0; r < k; ++r) {
                const int64_t g = order[r], e = g * C + c, o = c * k + r;
                const double zz = in.z[e], a = std::fabs(zz);
                // last position whose |z| >= a: az is descending
                const int64_t last = std::upper_bound(az.begin(), az.end(), a, [](double v, double x) { return v > x; }) -
                                     az.begin() - 1;
                out.gene[o] = static_cast<int32_t>(g);
                out.z[o] = zz;
                out.p[o] = std::erfc(a * M_SQRT1_2);
                out.padj[o] = q[last];
                const double e1 = std::expm1(static_cast<double>(in.mean1[e])), e2 = std::expm1(static_cast<double>(in.mean2[e]));
                out.logfc[o] = std::log2((e1 + 1e-9) / (e2 + 1e-9));
                out.pct1[o] = in.nz1[e] / n1;
                out.pct2[o] = in.nz2[e] / n2;
            }
        }
    }
}

}  // namespace ed
