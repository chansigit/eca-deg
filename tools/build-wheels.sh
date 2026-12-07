#!/bin/bash
# Release wheels of a commit, built with apptainer from a clean export (git archive):
#   OUT=<dir> bash tools/build-wheels.sh general|manylinux2014|image [commit]
# general  Linux x86-64 wheels for CPython 3.9 to 3.13, built in quay.io/pypa/manylinux_2_28_x86_64 (glibc 2.28 or
#          newer), version as in pyproject.toml: what `pip install` takes from a release.
# manylinux2014  the same for glibc 2.17 (CentOS 7), built in quay.io/pypa/manylinux2014_x86_64 with conda-forge's
#          GCC 14 (the image's GCC 10 knows neither x86-64-v3/v4 nor znver4) and libstdc++ linked in statically (the
#          system's is too old) and its symbols kept inside (--exclude-libs,ALL: its STB_GNU_UNIQUE symbols would
#          otherwise mix with the system libstdc++ another module loads later, free(): invalid pointer at scipy's
#          import; found by the eca-umap session): same bytes and speed as general (docs/experiments.md). pip prefers general where
#          glibc allows. Needs micromamba (MICROMAMBA=<path>) for the compiler.
# image    one CPython 3.12 wheel for ECA-RSI's compute image, built in python:3.12-trixie as eca-harmony's is; the
#          version gets the commit (0.1.0+g1234567) so the wheel names its source.
# auditwheel puts libgomp into each wheel. setup.py compiles the C++ engine for all five CPU families whatever the build
# machine, so any x86-64 machine can build. Images: MANYLINUX_IMG and TRIXIE_IMG (.sif files; pulled when missing).
# CUDA_HOME=<CUDA 12.8 toolkit>: the GPU engine (eca_deg/_gpu.so, build_gpu.sh) is built once in the manylinux image
# (glibc 2.28; newer glibc headers clash with CUDA 12.8's) and goes into every wheel; without it, CPU-only wheels.
# The build dependencies come from PyPI. The export stays in $TMPDIR (printed).
set -euo pipefail
KIND=${1:?general or image}; REF=${2:-HEAD}
SRC=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:?OUT=<dir for the wheels>}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
SHA=$(git -C "$SRC" rev-parse --verify "$REF^{commit}")
T=$(mktemp -d "${TMPDIR:-/tmp}/eca-deg-wheels.XXXXXX"); echo "building $KIND wheels of $SHA in $T"
git -C "$SRC" archive --prefix=src/ "$SHA" | tar x -C "$T"
MIMG=${MANYLINUX_IMG:-$T/manylinux_2_28_x86_64.sif}
GPUENV=""
if [ "$KIND" = manylinux2014 ]; then
  MIMG=${MANYLINUX2014_IMG:-$T/manylinux2014_x86_64.sif}
  [ -f "$MIMG" ] || apptainer pull "$MIMG" docker://quay.io/pypa/manylinux2014_x86_64
  MAMBA_ROOT_PREFIX=$T/mamba "${MICROMAMBA:-micromamba}" create -y -q -p "$T/gcc" -c conda-forge --override-channels \
    "gxx_linux-64=14" "sysroot_linux-64=2.17" > "$T/gcc.log"
  CXX=$T/gcc/bin/x86_64-conda-linux-gnu-g++
  GPUENV="export NVCC_APPEND_FLAGS='-ccbin $CXX -Xcompiler -static-libstdc++,-static-libgcc -Xlinker --exclude-libs,ALL -L$T/gcc/lib';"
fi
if [ -n "${CUDA_HOME:-}" ]; then
  [ -f "$MIMG" ] || apptainer pull "$MIMG" docker://quay.io/pypa/manylinux_2_28_x86_64
  apptainer exec --cleanenv --bind "$T,$CUDA_HOME" --pwd "$T/src" "$MIMG" bash -euo pipefail -c \
    "export PATH=$CUDA_HOME/bin:\$PATH; $GPUENV gcc --version | head -1; nvcc --version | tail -1; bash build_gpu.sh 2>&1 | grep -v deprecated-gpu-targets"
else
  echo "no CUDA_HOME: wheels without the GPU engine"
fi
case $KIND in
  general)
    IMG=$MIMG
    [ -f "$IMG" ] || apptainer pull "$IMG" docker://quay.io/pypa/manylinux_2_28_x86_64
    SCRIPT='gcc --version | head -1
      for py in cp39-cp39 cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313; do
        /opt/python/$py/bin/python -m pip wheel -q --no-deps -w dist ./src
      done
      for w in dist/*.whl; do auditwheel repair -w "$OUT" "$w"; done' ;;
  manylinux2014)
    IMG=$MIMG
    SCRIPT="export CC=$T/gcc/bin/x86_64-conda-linux-gnu-gcc CXX=$CXX LDFLAGS='-static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL'
      export LDSHARED=\"\$CXX -pthread -shared\"; \$CXX --version | head -1
      for py in cp39-cp39 cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313; do
        /opt/python/\$py/bin/python -m pip wheel -q --no-deps -w dist ./src
      done
      export LD_LIBRARY_PATH=$T/gcc/lib  # auditwheel bundles the compiler's libgomp (glibc 2.17)
      for w in dist/*.whl; do auditwheel repair --plat manylinux2014_x86_64 -w \"\$OUT\" \"\$w\"; done" ;;
  image)
    IMG=${TRIXIE_IMG:-$T/python312-trixie.sif}
    [ -f "$IMG" ] || apptainer pull "$IMG" docker://python:3.12-trixie
    sed -i -E "s/^version = \"([^\"]+)\"/version = \"\1+g${SHA:0:7}\"/" "$T/src/pyproject.toml"
    SCRIPT='gcc --version | head -1
      python -m venv venv && venv/bin/pip install -q build auditwheel patchelf
      export PATH=$PWD/venv/bin:$PATH  # auditwheel runs patchelf from PATH
      python -m build --wheel --outdir dist ./src > build.log 2>&1 || { tail -40 build.log; exit 1; }
      auditwheel repair -w "$OUT" dist/*.whl' ;;
  *) echo "general, manylinux2014 or image" >&2; exit 2 ;;
esac
# --cleanenv: the host's compiler settings must not reach the image's compiler.
apptainer exec --cleanenv --bind "$T,$OUT" --pwd "$T" --env "OUT=$OUT" "$IMG" bash -euo pipefail -c "$SCRIPT"
ls -la "$OUT"; sha256sum "$OUT"/*.whl
