# The engine (src/engine.cpp) and the table's vector math (src/vmath.cpp) are compiled once per CPU family, each
# into its own namespace; src/dispatch.cpp picks one at run time. Every build: -O3, no fast-math, no FMA contraction (-ffp-contract=off): all give the same bytes.
import os
from concurrent.futures import ThreadPoolExecutor

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# per build: -march, and where the copy's measured best differs from engine.cpp's defaults (docs/experiments.md): the
# avx512 build (Sapphire Rapids class; Skylake-SP runs the avx2 build, Zen 4 its own) prefetches 16 lines per row, and
# it and the Zen 4 build keep blocks of 256 values per row; every AVX-512 CPU has PREFETCHW, which x86-64-v4 does not
# enable
VARIANTS = [
    ("k_sse2", "-march=x86-64"),
    ("k_avx2", "-march=x86-64-v3"),
    ("k_znver2", "-march=znver2"),
    ("k_avx512", "-march=x86-64-v4 -mprfchw -DED_PL=16 -DED_BPR=256 -DED_BMAX=27"),
    ("k_znver4", "-march=znver4 -DED_BPR=256 -DED_BMAX=27"),
]
COMMON = ["-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math", "-fvisibility=hidden",
          "-fvisibility-inlines-hidden", os.environ.get("ECA_DEG_DEBUG", "-g0")]  # ECA_DEG_DEBUG=-g for profiling


class BuildExt(build_ext):
    def build_extension(self, ext):
        def one(variant):
            ns, flags = variant
            return self.compiler.compile(["src/engine.cpp", "src/vmath.cpp"], output_dir=f"{self.build_temp}/{ns}",
                                         macros=[("ED_NS", ns)], include_dirs=["src"], extra_postargs=COMMON + flags.split())

        with ThreadPoolExecutor(len(VARIANTS)) as pool:  # every build compiles at once
            ext.extra_objects = [o for objs in pool.map(one, VARIANTS) for o in objs]
        super().build_extension(ext)


ext = Extension("eca_deg._core", ["eca_deg/_core.pyx", "src/dispatch.cpp", "src/table.cpp"], include_dirs=["src"], language="c++", depends=["src/engine.cpp", "src/eca_deg.hpp", "src/emath.hpp", "src/vmath.cpp"],
                extra_compile_args=COMMON + ["-march=x86-64"], extra_link_args=["-fopenmp"])
setup(ext_modules=cythonize([ext], language_level=3), cmdclass={"build_ext": BuildExt})
