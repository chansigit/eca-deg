#!/bin/bash
# The illico comparison on one whole node: eca-deg's tests (every CPU build this node can run), then
# eca-deg, illico (Rust) and scanpy 1.13 wilcoxon_illico (eca-rsi's current engine on request: tools arg) on
# K562 essential (every group against the rest and against the control) and on one MSP round of Fat (both
# clusterings, globals + locals), CSR, at 1, 8 and all threads. One process per run.
# SNAP: a frozen copy of eca-deg (eca_deg/ with its built module, tests/, bench/), so the checkout can change.
# usage: sbatch -C CPU_GEN:<RME|SIE|SKX> -c <all cores of that node> [--export=ALL,SNAP=<dir>,ARCHES="avx2"] job_bench.sh [tools] [fmts]
# (normal has no --exclusive)
#SBATCH -p normal
#SBATCH -t 04:00:00
#SBATCH --mem=64G
#SBATCH -o /scratch/groups/lei/chensj16/eca/runs/deg-dev-20261203/jobs/%j.out
set -u
R=/scratch/groups/lei/chensj16/eca/runs/deg-dev-20261203
SNAP=${SNAP:?frozen copy of eca-deg: eca_deg/ with its built module, tests/}
BUILD=/scratch/groups/lei/chensj16/eca/runs/eca-harmony-20261203/wheels/python312-trixie-build.sif
TOOLS=${1:-ecadeg illico scanpy}; FMTS=${2:-csr}
ALL=$(nproc)
echo "eca-deg $SNAP"; echo "host $(hostname) job $SLURM_JOB_ID cpus $ALL $(lscpu | grep 'Model name' | sed 's/  */ /g')"
OUT=$R/results-$SLURM_JOB_ID.jsonl
apptainer exec --cleanenv --bind /scratch,/home $BUILD bash -c \
  "cd $SNAP && PYTHONPATH=$SNAP $R/venv/bin/python -c 'import eca_deg; print(\"eca_deg engine\", eca_deg.engine_name())' &&
   PYTHONPATH=$SNAP $R/venv/bin/python -m pytest -q -p no:cacheprovider tests 2>&1 | tail -2"
run() {  # tool script args...
  local cmd tool=$1; shift
  case $tool in
    ecadeg) cmd="apptainer exec --cleanenv --env ECA_DEG_SRC=$SNAP --env ECA_DEG_ARCH=${ARCH:-} --bind /scratch,/home $BUILD $R/venv/bin/python" ;;
    illico|scanpy) cmd="apptainer exec --cleanenv --bind /scratch,/home $R/py313.sif $R/cmp313/bin/python" ;;
    current) cmd="bash /home/groups/lei/chensj16/eca/src/eca-rsi/ops/run.sh compute" ;;
  esac
  timeout 2400 $cmd "$@" 2>>$R/jobs/$SLURM_JOB_ID.err | tee -a $OUT
}
for fmt in $FMTS; do for tool in $TOOLS; do for task in ovr ovo; do
  [ $tool = current ] && [ $task = ovo ] && continue   # hours: one scanpy test per group pair
  for T in 1 8 $ALL; do
    [ $tool = current ] && [ $T != 1 ] && continue      # one CPU per pool request today
    run $tool $SNAP/bench/bench_k562.py $R/k562 $tool $task $fmt $T $([ $tool = current ] && echo 1 || echo 3)
  done
done; done; done
for tool in $TOOLS; do [ $tool = current ] && continue; for key in 0 1; do for T in 1 8 $ALL; do
  run $tool $SNAP/bench/bench_fat.py $R/fat $tool $key both $T 3
done; done; done
# eca-deg only: both Fat clusterings in one call (several groupings), and other builds of this CPU (ARCHES="avx2 ...")
if [[ " $TOOLS " == *" ecadeg "* ]]; then
  for T in 1 8 $ALL; do
    apptainer exec --cleanenv --env FAT=$R/fat --env ECA_DEG_SRC=$SNAP --bind /scratch,/home $BUILD $R/venv/bin/python \
      $SNAP/bench/groupings.py $T 3 2>>$R/jobs/$SLURM_JOB_ID.err | sed "s/^/groupings /" | tee -a $R/jobs/$SLURM_JOB_ID.groupings
  done
  for ARCH in ${ARCHES:-}; do for T in 1 $ALL; do
    run ecadeg $SNAP/bench/bench_k562.py $R/k562 ecadeg ovr csr $T 3
    run ecadeg $SNAP/bench/bench_fat.py $R/fat ecadeg 0 both $T 3
  done; done
fi
echo done
