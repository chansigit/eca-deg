#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
// Non-negative doubles, descending, by LSD radix on the bit pattern (11-bit digits; digits equal for every key skipped)
static void sort_desc(double* a, double* tmp, int64_t n) {
    constexpr int D = 3, B = 11, NB = 1 << B, SH = 31;  // bits 31..63; the low bits by insertion
    static thread_local uint32_t cnt[D][NB];
    std::memset(cnt, 0, sizeof cnt);
    for (int64_t i = 0; i < n; ++i) {
        uint64_t u; std::memcpy(&u, a + i, 8); u = ~u;  // descending
        for (int d = 0; d < D; ++d) cnt[d][(u >> (SH + B * d)) & (NB - 1)]++;
    }
    double *src = a, *dst = tmp;
    for (int d = 0; d < D; ++d) {
        uint32_t* c = cnt[d];
        uint64_t u0; std::memcpy(&u0, src, 8); u0 = ~u0;
        if (c[(u0 >> (SH + B * d)) & (NB - 1)] == static_cast<uint32_t>(n)) continue;
        uint32_t s = 0; for (int b = 0; b < NB; ++b) { uint32_t x = c[b]; c[b] = s; s += x; }
        for (int64_t i = 0; i < n; ++i) { uint64_t u; std::memcpy(&u, src + i, 8); u = ~u; dst[c[(u >> (SH + B * d)) & (NB - 1)]++] = src[i]; }
        std::swap(src, dst);
    }
    if (src != a) std::memcpy(a, src, n * 8);
    for (int64_t i = 1; i < n; ++i) {  // finish: only keys equal in the top bits move
        const double x = a[i];
        int64_t j = i;
        while (j > 0 && a[j - 1] < x) { a[j] = a[j - 1]; --j; }
        a[j] = x;
    }
}
int main() {
    const int m = 8563, C = 500;
    std::mt19937_64 rng(1); std::normal_distribution<double> nd(0, 3);
    std::vector<double> Z((size_t)m * C); for (auto& v : Z) v = std::round(nd(rng) * 1e6) / 1e6;
    for (int i = 0; i < m * C; i += 7) Z[i] = 0.0;
    std::vector<double> az(m), bz(m), tmp(m);
    double t_sort = 0, t_rad = 0; bool same = true;
    for (int c = 0; c < C; ++c) {
        const double* z = Z.data() + (size_t)c * m;
        for (int g = 0; g < m; ++g) az[g] = bz[g] = std::fabs(z[g]);
        auto t0 = std::chrono::steady_clock::now();
        std::sort(az.begin(), az.end(), [](double a, double b) { return a > b; });
        auto t1 = std::chrono::steady_clock::now();
        sort_desc(bz.data(), tmp.data(), m);
        auto t2 = std::chrono::steady_clock::now();
        same &= std::memcmp(az.data(), bz.data(), m * 8) == 0;
        t_sort += std::chrono::duration<double>(t1 - t0).count(); t_rad += std::chrono::duration<double>(t2 - t1).count();
    }
    printf("per comparison ms: std::sort %.3f  radix %.3f  same %d\n", t_sort / C * 1e3, t_rad / C * 1e3, same);
}
