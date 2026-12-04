#!/bin/bash
# Tuning sweep on one whole node (bench/tune.py): the suite first (every CPU build this node runs gives the same
# bytes), then Fat and K562 at 1 thread and at every core, 3 rounds. SNAP: a frozen copy of eca-deg (eca_deg/
# with its built module, tests/, bench/).
# usage: sbatch -C CPU_GEN:<RME|SIE|SKX> -c <all cores of that node> --export=ALL,SNAP=<dir> job_tune.sh
#SBATCH -p normal
#SBATCH -t 01:30:00
#SBATCH --mem=32G
#SBATCH -o /scratch/groups/lei/chensj16/eca/runs/deg-dev-20261203/jobs/%j.out
set -u
R=/scratch/groups/lei/chensj16/eca/runs/deg-dev-20261203
SNAP=${SNAP:?frozen copy of eca-deg}
BUILD=/scratch/groups/lei/chensj16/eca/runs/eca-harmony-20261203/wheels/python312-trixie-build.sif
ALL=$(nproc)
echo "eca-deg $SNAP"; echo "host $(hostname) job $SLURM_JOB_ID cpus $ALL $(lscpu | grep 'Model name' | sed 's/  */ /g')"
PY="apptainer exec --cleanenv --env ECA_DEG_SRC=$SNAP --bind /scratch,/home $BUILD $R/venv/bin/python"
(cd $SNAP && PYTHONPATH=$SNAP $PY -m pytest -q -p no:cacheprovider tests 2>&1 | tail -2)
for kind in fat k562; do for T in 1 $ALL; do
  $PY $SNAP/bench/tune.py $kind $R/$kind $T 3 2>>$R/jobs/$SLURM_JOB_ID.err | tee -a $R/results-tune-$SLURM_JOB_ID.jsonl
done; done
echo done
