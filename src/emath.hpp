// exp, expm1, log2 and erfc of FreeBSD's msun (fdlibm), for the result table on the CPU and the GPU: the same
// operations in the same order everywhere, so the same bytes on every CPU build and on the device (built without
// contraction into fused multiply-adds: -ffp-contract=off, nvcc -fmad=false). The system libm differs between
// machines (glibc picks FMA versions at run time) and CUDA's own functions differ from both. Against mpmath: exp,
// expm1 and log2 under 0.86 ulp, erfc under 2.5 ulp (glibc's, the same fdlibm method, 2.9). Status flags (inexact,
// overflow) are not raised.
//
// ====================================================
// Copyright (C) 1993, 2004 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
#pragma once

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define ED_HD __host__ __device__ __forceinline__
#else
#define ED_HD inline
#endif

namespace ed {
namespace em {

ED_HD uint32_t hi_word(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return static_cast<uint32_t>(u >> 32);
}
ED_HD uint32_t lo_word(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return static_cast<uint32_t>(u);
}
ED_HD double from_words(uint32_t hi, uint32_t lo) {
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    double x;
    memcpy(&x, &u, 8);
    return x;
}
ED_HD double inf() { return from_words(0x7ff00000u, 0); }

ED_HD double exp(double x) {
    constexpr double o_threshold = 7.09782712893383973096e+02, u_threshold = -7.45133219101941108420e+02,
                     ln2_hi = 6.93147180369123816490e-01, ln2_lo = 1.90821492927058770002e-10,
                     invln2 = 1.44269504088896338700e+00, P1 = 1.66666666666666019037e-01,
                     P2 = -2.77777777770155933842e-03, P3 = 6.61375632143793436117e-05,
                     P4 = -1.65339022054652515390e-06, P5 = 4.13813679705723846039e-08,
                     twom1000 = 9.33263618503218878990e-302;
    double hi = 0.0, lo = 0.0;
    int32_t k = 0;
    uint32_t hx = hi_word(x);
    const int32_t xsb = static_cast<int32_t>(hx >> 31);
    hx &= 0x7fffffff;
    if (hx >= 0x40862E42) {  // |x| >= 709.78...
        if (hx >= 0x7ff00000) {
            if (((hx & 0xfffff) | lo_word(x)) != 0) return x + x;  // NaN
            return xsb == 0 ? x : 0.0;
        }
        if (x > o_threshold) return inf();
        if (x < u_threshold) return 0.0;
    }
    if (hx > 0x3fd62e42) {  // |x| > 0.5 ln2
        if (hx < 0x3FF0A2B2) {  // and |x| < 1.5 ln2
            hi = xsb ? x + ln2_hi : x - ln2_hi;
            lo = xsb ? -ln2_lo : ln2_lo;
            k = 1 - xsb - xsb;
        } else {
            k = static_cast<int32_t>(invln2 * x + (xsb ? -0.5 : 0.5));
            const double t = k;
            hi = x - t * ln2_hi;  // exact
            lo = t * ln2_lo;
        }
        x = hi - lo;
    } else if (hx < 0x3e300000) {  // |x| < 2^-28
        return 1.0 + x;
    }
    const double t = x * x;
    const double twopk = k >= -1021 ? from_words(static_cast<uint32_t>(0x3ff + k) << 20, 0)
                                    : from_words(static_cast<uint32_t>(0x3ff + (k + 1000)) << 20, 0);
    const double c = x - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    if (k == 0) return 1.0 - ((x * c) / (c - 2.0) - x);
    const double y = 1.0 - ((lo - (x * c) / (2.0 - c)) - hi);
    if (k >= -1021) return k == 1024 ? y * 2.0 * 0x1p1023 : y * twopk;
    return y * twopk * twom1000;
}

ED_HD double expm1(double x) {
    constexpr double o_threshold = 7.09782712893383973096e+02, ln2_hi = 6.93147180369123816490e-01,
                     ln2_lo = 1.90821492927058770002e-10, invln2 = 1.44269504088896338700e+00,
                     Q1 = -3.33333333333331316428e-02, Q2 = 1.58730158725481460165e-03,
                     Q3 = -7.93650757867487942473e-05, Q4 = 4.00821782732936239552e-06,
                     Q5 = -2.01099218183624371326e-07;
    double hi, lo, c = 0.0, t, e, y;
    int32_t k;
    uint32_t hx = hi_word(x);
    const uint32_t xsb = hx & 0x80000000u;
    hx &= 0x7fffffff;
    if (hx >= 0x4043687A) {  // |x| >= 56 ln2
        if (hx >= 0x40862E42) {  // |x| >= 709.78...
            if (hx >= 0x7ff00000) {
                if (((hx & 0xfffff) | lo_word(x)) != 0) return x + x;  // NaN
                return xsb == 0 ? x : -1.0;
            }
            if (x > o_threshold) return inf();
        }
        if (xsb != 0) return -1.0;
    }
    if (hx > 0x3fd62e42) {  // |x| > 0.5 ln2
        if (hx < 0x3FF0A2B2) {  // and |x| < 1.5 ln2
            if (xsb == 0) {
                hi = x - ln2_hi;
                lo = ln2_lo;
                k = 1;
            } else {
                hi = x + ln2_hi;
                lo = -ln2_lo;
                k = -1;
            }
        } else {
            k = static_cast<int32_t>(invln2 * x + (xsb == 0 ? 0.5 : -0.5));
            t = k;
            hi = x - t * ln2_hi;  // exact
            lo = t * ln2_lo;
        }
        x = hi - lo;
        c = (hi - x) - lo;
    } else if (hx < 0x3c900000) {  // |x| < 2^-54
        return x;
    } else {
        k = 0;
    }
    const double hfx = 0.5 * x, hxs = x * hfx;
    const double r1 = 1.0 + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5))));
    t = 3.0 - r1 * hfx;
    e = hxs * ((r1 - t) / (6.0 - x * t));
    if (k == 0) return x - (x * e - hxs);
    const double twopk = from_words(static_cast<uint32_t>(0x3ff + k) << 20, 0);
    e = (x * (e - c) - c);
    e -= hxs;
    if (k == -1) return 0.5 * (x - e) - 0.5;
    if (k == 1) return x < -0.25 ? -2.0 * (e - (x + 0.5)) : 1.0 + 2.0 * (x - e);
    if (k <= -2 || k > 56) {
        y = 1.0 - (e - x);
        y = k == 1024 ? y * 2.0 * 0x1p1023 : y * twopk;
        return y - 1.0;
    }
    if (k < 20) {
        t = from_words(0x3ff00000u - (0x200000u >> k), 0);  // 1 - 2^-k
        y = t - (e - x);
        return y * twopk;
    }
    t = from_words(static_cast<uint32_t>(0x3ff - k) << 20, 0);  // 2^-k
    y = x - (e + t);
    y += 1.0;
    return y * twopk;
}

ED_HD double log2(double x) {
    constexpr double two54 = 1.80143985094819840000e+16, ivln2hi = 1.44269504072144627571e+00,
                     ivln2lo = 1.67517131648865118353e-10, Lg1 = 6.666666666666735130e-01,
                     Lg2 = 3.999999999940941908e-01, Lg3 = 2.857142874366239149e-01, Lg4 = 2.222219843214978396e-01,
                     Lg5 = 1.818357216161805012e-01, Lg6 = 1.531383769920937332e-01, Lg7 = 1.479819860511658591e-01;
    int32_t hx = static_cast<int32_t>(hi_word(x));
    const uint32_t lx = lo_word(x);
    int32_t k = 0;
    if (hx < 0x00100000) {  // x < 2^-1022
        if (((hx & 0x7fffffff) | static_cast<int32_t>(lx)) == 0) return -inf();
        if (hx < 0) return (x - x) / (x - x);  // NaN
        k -= 54;
        x *= two54;  // subnormal: scale up
        hx = static_cast<int32_t>(hi_word(x));
    }
    if (hx >= 0x7ff00000) return x + x;
    if (hx == 0x3ff00000 && lx == 0) return 0.0;
    k += (hx >> 20) - 1023;
    hx &= 0x000fffff;
    const int32_t i = (hx + 0x95f64) & 0x100000;
    x = from_words(static_cast<uint32_t>(hx | (i ^ 0x3ff00000)), lo_word(x));  // x or x/2 near 1
    k += (i >> 20);
    const double y = static_cast<double>(k), f = x - 1.0, hfsq = 0.5 * f * f;
    // k_log1p(f)
    const double s = f / (2.0 + f), z = s * s, w = z * z;
    const double t1 = w * (Lg2 + w * (Lg4 + w * Lg6)), t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)));
    const double r = s * (hfsq + (t2 + t1));
    double hi = f - hfsq;
    hi = from_words(hi_word(hi), 0);
    const double lo = (f - hi) - hfsq + r;
    double val_hi = hi * ivln2hi, val_lo = (lo + hi) * ivln2lo + lo * ivln2hi;
    const double w2 = y + val_hi;
    val_lo += (y - w2) + val_hi;
    val_hi = w2;
    return val_lo + val_hi;
}

ED_HD double erfc(double x) {
    constexpr double erx = 8.45062911510467529297e-01, pp0 = 1.28379167095512558561e-01,
                     pp1 = -3.25042107247001499370e-01, pp2 = -2.84817495755985104766e-02,
                     pp3 = -5.77027029648944159157e-03, pp4 = -2.37630166566501626084e-05,
                     qq1 = 3.97917223959155352819e-01, qq2 = 6.50222499887672944485e-02,
                     qq3 = 5.08130628187576562776e-03, qq4 = 1.32494738004321644526e-04,
                     qq5 = -3.96022827877536812320e-06, pa0 = -2.36211856075265944077e-03,
                     pa1 = 4.14856118683748331666e-01, pa2 = -3.72207876035701323847e-01,
                     pa3 = 3.18346619901161753674e-01, pa4 = -1.10894694282396677476e-01,
                     pa5 = 3.54783043256182359371e-02, pa6 = -2.16637559486879084300e-03,
                     qa1 = 1.06420880400844228286e-01, qa2 = 5.40397917702171048937e-01,
                     qa3 = 7.18286544141962662868e-02, qa4 = 1.26171219808761642112e-01,
                     qa5 = 1.36370839120290507362e-02, qa6 = 1.19844998467991074170e-02,
                     ra0 = -9.86494403484714822705e-03, ra1 = -6.93858572707181764372e-01,
                     ra2 = -1.05586262253232909814e+01, ra3 = -6.23753324503260060396e+01,
                     ra4 = -1.62396669462573470355e+02, ra5 = -1.84605092906711035994e+02,
                     ra6 = -8.12874355063065934246e+01, ra7 = -9.81432934416914548592e+00,
                     sa1 = 1.96512716674392571292e+01, sa2 = 1.37657754143519042600e+02,
                     sa3 = 4.34565877475229228821e+02, sa4 = 6.45387271733267880336e+02,
                     sa5 = 4.29008140027567833386e+02, sa6 = 1.08635005541779435134e+02,
                     sa7 = 6.57024977031928170135e+00, sa8 = -6.04244152148580987438e-02,
                     rb0 = -9.86494292470009928597e-03, rb1 = -7.99283237680523006574e-01,
                     rb2 = -1.77579549177547519889e+01, rb3 = -1.60636384855821916062e+02,
                     rb4 = -6.37566443368389627722e+02, rb5 = -1.02509513161107724954e+03,
                     rb6 = -4.83519191608651397019e+02, sb1 = 3.03380607434824582924e+01,
                     sb2 = 3.25792512996573918826e+02, sb3 = 1.53672958608443695994e+03,
                     sb4 = 3.19985821950859553908e+03, sb5 = 2.55305040643316442583e+03,
                     sb6 = 4.74528541206955367215e+02, sb7 = -2.24409524465858183362e+01;
    const int32_t hx = static_cast<int32_t>(hi_word(x)), ix = hx & 0x7fffffff;
    if (ix >= 0x7ff00000) return static_cast<double>((static_cast<uint32_t>(hx) >> 31) << 1) + 1.0 / x;
    if (ix < 0x3feb0000) {  // |x| < 0.84375
        if (ix < 0x3c700000) return 1.0 - x;  // |x| < 2^-56
        const double z = x * x;
        const double r = pp0 + z * (pp1 + z * (pp2 + z * (pp3 + z * pp4)));
        const double s = 1.0 + z * (qq1 + z * (qq2 + z * (qq3 + z * (qq4 + z * qq5))));
        const double y = r / s;
        if (hx < 0x3fd00000) return 1.0 - (x + x * y);  // x < 1/4
        double r2 = x * y;
        r2 += (x - 0.5);
        return 0.5 - r2;
    }
    if (ix < 0x3ff40000) {  // 0.84375 <= |x| < 1.25
        const double s = (x < 0.0 ? -x : x) - 1.0;
        const double P = pa0 + s * (pa1 + s * (pa2 + s * (pa3 + s * (pa4 + s * (pa5 + s * pa6)))));
        const double Q = 1.0 + s * (qa1 + s * (qa2 + s * (qa3 + s * (qa4 + s * (qa5 + s * qa6)))));
        if (hx >= 0) return (1.0 - erx) - P / Q;
        return 1.0 + (erx + P / Q);
    }
    if (ix < 0x403c0000) {  // |x| < 28
        x = x < 0.0 ? -x : x;
        const double s = 1.0 / (x * x);
        double R, S;
        if (ix < 0x4006DB6D) {  // |x| < 1/0.35
            R = ra0 + s * (ra1 + s * (ra2 + s * (ra3 + s * (ra4 + s * (ra5 + s * (ra6 + s * ra7))))));
            S = 1.0 + s * (sa1 + s * (sa2 + s * (sa3 + s * (sa4 + s * (sa5 + s * (sa6 + s * (sa7 + s * sa8)))))));
        } else {
            if (hx < 0 && ix >= 0x40180000) return 2.0;  // x < -6
            R = rb0 + s * (rb1 + s * (rb2 + s * (rb3 + s * (rb4 + s * (rb5 + s * rb6)))));
            S = 1.0 + s * (sb1 + s * (sb2 + s * (sb3 + s * (sb4 + s * (sb5 + s * (sb6 + s * sb7))))));
        }
        const double z = from_words(hi_word(x), 0);
        const double r = em::exp(-z * z - 0.5625) * em::exp((z - x) * (z + x) + R / S);
        return hx > 0 ? r / x : 2.0 - r / x;
    }
    return hx > 0 ? 0.0 : 2.0;
}

}  // namespace em
}  // namespace ed
