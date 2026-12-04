# The engine (src/engine.cpp) is compiled once per CPU family, each into its own namespace; src/dispatch.cpp picks
# one at run time. Every build: -O3, no fast-math, no FMA contraction (-ffp-contract=off): all give the same bytes.
from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

VARIANTS = [
    ("k_sse2", "-march=x86-64"),
    ("k_avx2", "-march=x86-64-v3"),
    ("k_znver2", "-march=znver2"),
    ("k_avx512", "-march=x86-64-v4"),
    ("k_skx", "-march=skylake-avx512"),
    ("k_znver4", "-march=znver4"),
]
COMMON = ["-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off", "-fno-math-errno", "-fvisibility=hidden",
          "-fvisibility-inlines-hidden", "-g0"]


class BuildExt(build_ext):
    def build_extension(self, ext):
        objects = []
        for ns, march in VARIANTS:
            objects += self.compiler.compile(["src/engine.cpp"], output_dir=f"{self.build_temp}/{ns}",
                                             macros=[("ED_NS", ns)], include_dirs=["src"],
                                             extra_postargs=COMMON + [march])
        ext.extra_objects = objects
        super().build_extension(ext)


ext = Extension("eca_deg._core", ["eca_deg/_core.pyx", "src/dispatch.cpp"], include_dirs=["src"], language="c++",
                extra_compile_args=COMMON + ["-march=x86-64"], extra_link_args=["-fopenmp"])
setup(ext_modules=cythonize([ext], language_level=3), cmdclass={"build_ext": BuildExt})
