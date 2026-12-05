#!/bin/bash
# Builds the GPU engine eca_deg/_gpu.so (src/gpu.cu) with nvcc: V100 (sm_70) to H100 (sm_90) and PTX for newer GPUs.
# The CPU extension is built separately (setup.py); _gpu.so needs only the CUDA driver at run time (static cudart).
# -fmad=false and -ffp-contract=off: the same doubles as the CPU engine.  usage: bash build_gpu.sh [out.so]
set -euo pipefail
cd "$(dirname "$0")"
OUT=${1:-eca_deg/_gpu.so}
ARCHS="-gencode arch=compute_70,code=sm_70 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80
       -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=[sm_90,compute_90]"
nvcc -O3 -std=c++17 -fmad=false -shared -cudart static $ARCHS -Isrc \
  -Xcompiler -fPIC,-fopenmp,-ffp-contract=off,-fvisibility=hidden -lgomp src/gpu.cu -o "$OUT"
echo "built $OUT"
