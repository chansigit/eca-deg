// The result table's vector math, compiled once per CPU build (setup.py, ED_NS) like the engine: emath.hpp's four-lane
// functions in that build's instructions; dispatch.cpp hands the table the build it picked. The same bytes in every
// build (the scalar functions' operations per lane).
#include <cstdint>
#include <cstring>

#include "eca_deg.hpp"
#include "emath.hpp"

#pragma GCC diagnostic ignored "-Wpsabi"  // the four-lane functions are inlined: no call crosses a build

namespace ed {
namespace ED_NS {

// out[g] = log2((expm1(a[g]) + 1e-9) / (expm1(b[g]) + 1e-9)), four genes at a time; a group with a special case for
// the vector code goes through the scalar functions
void logfc(const float* a, const float* b, double* out, int64_t n) {
    namespace v = em::v4;
    auto one = [](float x, float y) {
        return em::log2((em::expm1(static_cast<double>(x)) + 1e-9) / (em::expm1(static_cast<double>(y)) + 1e-9));
    };
    int64_t g = 0;
#ifdef __AVX2__  // without AVX2 the 64-bit lane compares and shifts are emulated: 2x slower than scalar
    for (; g + 4 <= n; g += 4) {
        const v::vd x1 = {a[g], a[g + 1], a[g + 2], a[g + 3]}, x2 = {b[g], b[g + 1], b[g + 2], b[g + 3]};
        if (v::all(v::expm1_ok(x1) & v::expm1_ok(x2))) {
            const v::vd q = (v::expm1(x1) + 1e-9) / (v::expm1(x2) + 1e-9);
            if (v::all(v::log2_ok(q))) {
                const v::vd r = v::log2(q);
                std::memcpy(out + g, &r, sizeof r);
                continue;
            }
        }
        for (int64_t j = g; j < g + 4; ++j) out[j] = one(a[j], b[j]);
    }
#endif
    for (; g < n; ++g) out[g] = one(a[g], b[g]);
}

}  // namespace ED_NS
}  // namespace ed
