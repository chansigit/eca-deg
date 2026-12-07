// Picks the engine built for this CPU: Zen 4/5 and Zen 2 have their own builds, other CPUs the generic AVX-512 or AVX2
// build, or the baseline x86-64 one; Skylake-SP the AVX2 build (its 512-bit vectors lower the clock: the copy phase
// was 17-20 % slower with them, docs/experiments.md). ECA_DEG_ARCH=<name> forces one (tests, benchmarks).
#include <dlfcn.h>

#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

#include "eca_deg.hpp"

namespace ed {
#define ED_DECLARE(ns) \
    namespace ns {     \
    int run(const Matrix&, const Tests&, const Out&); \
    void logfc(const float*, const float*, double*, int64_t); \
    }
ED_DECLARE(k_sse2)
ED_DECLARE(k_avx2)
ED_DECLARE(k_znver2)
ED_DECLARE(k_avx512)
ED_DECLARE(k_znver4)

namespace {
struct Variant {
    const char* name;
    RunFn fn;
    LogfcFn logfc;
};
#define ED_VARIANT(name, ns) {name, ns::run, ns::logfc}
const Variant VARIANTS[] = {ED_VARIANT("sse2", k_sse2), ED_VARIANT("avx2", k_avx2), ED_VARIANT("znver2", k_znver2),
                            ED_VARIANT("avx512", k_avx512), ED_VARIANT("znver4", k_znver4)};

const Variant* runnable(const char* name) {
    __builtin_cpu_init();
    for (const auto& v : VARIANTS) {
        if (std::strcmp(v.name, name) != 0) continue;
        bool ok = true;
        if (!std::strcmp(name, "avx2") || !std::strcmp(name, "znver2")) ok = __builtin_cpu_supports("x86-64-v3");
        if (!std::strcmp(name, "avx512")) ok = __builtin_cpu_supports("x86-64-v4");
        if (!std::strcmp(name, "znver4"))
            ok = __builtin_cpu_supports("x86-64-v4") && __builtin_cpu_supports("avx512bf16");
        return ok ? &v : nullptr;
    }
    return nullptr;
}

const Variant* choose() {
    if (const char* env = std::getenv("ECA_DEG_ARCH"); env && *env) {
        const Variant* v = runnable(env);
        if (!v) throw std::invalid_argument(std::string("ECA_DEG_ARCH=") + env + ": unknown or not supported by this CPU");
        return v;
    }
    __builtin_cpu_init();
    const char* name = "sse2";
// GCC knows znver5 from 14 on; built with an older one, Zen 5 takes the avx512 build
#if defined(__clang__) ? __clang_major__ >= 19 : __GNUC__ >= 14
    if (__builtin_cpu_is("znver4") || __builtin_cpu_is("znver5")) name = "znver4";
#else
    if (__builtin_cpu_is("znver4")) name = "znver4";
#endif
    else if (__builtin_cpu_is("skylake-avx512")) name = "avx2";
    else if (__builtin_cpu_supports("x86-64-v4")) name = "avx512";
    else if (__builtin_cpu_is("znver2")) name = "znver2";
    else if (__builtin_cpu_supports("x86-64-v3")) name = "avx2";
    const Variant* v = runnable(name);
    return v ? v : &VARIANTS[0];
}
}  // namespace

// Chosen per call, so a test can switch ECA_DEG_ARCH between calls.
const char* kernel_name() { return choose()->name; }

LogfcFn logfc_fn() { return choose()->logfc; }

void check(int err) {
    if (err & E_MEMORY) throw std::bad_alloc();
    if (err & E_INDEX) throw std::invalid_argument("a column index is out of range");
    if (err & E_UNSORTED) throw std::invalid_argument("column indices must be sorted and unique within each row");
    if (err & E_NEGATIVE) throw std::invalid_argument("values must be non-negative numbers (no NaN)");
    if (err & E_RANGE)
        throw std::invalid_argument("a value is too large: levels_per_unit * value must stay below " +
                                    std::to_string(MAX_LEVEL));
}

void run(const Matrix& m, const Tests& t, const Out& o) { check(choose()->fn(m, t, o)); }

void run_gpu(const char* lib_path, const Matrix& m, const Tests& t, const Out& o) {
    using GpuFn = int (*)(const Matrix*, const Tests*, const Out*, char*, int);
    void* h = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);  // stays loaded; a second dlopen returns the same handle
    if (!h) throw std::runtime_error(std::string("eca-deg GPU library: ") + dlerror());
    const auto fn = reinterpret_cast<GpuFn>(dlsym(h, "ed_gpu_run"));
    if (!fn) throw std::runtime_error("eca-deg GPU library: no ed_gpu_run");
    char msg[512] = {0};
    const int err = fn(&m, &t, &o, msg, sizeof msg);
    if (err & E_GPU) throw std::runtime_error(std::string("eca-deg GPU: ") + msg);
    check(err);
}

}  // namespace ed
