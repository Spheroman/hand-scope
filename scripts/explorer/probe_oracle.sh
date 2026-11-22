#!/bin/bash
#SBATCH -A cs5180.202710
#SBATCH -p courses
#SBATCH -c 28
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o %x-%j.out
# usage: HAND_SCOPE=~/hand-scope-opttok sbatch -J probe-<run> scripts/explorer/probe_oracle.sh <checkpoint> <games>
cd "${HAND_SCOPE:-$HOME/hand-scope}"
export CABT_LIB=$PWD/build/libcg.so PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/src HAND_SCOPE_DECK=absol
echo "== $1 vs unchanged checkpoint"
.venv/bin/python scripts/analysis/probe_oracle.py $1 $2 ${SLURM_CPUS_PER_TASK:-28}
echo "== $1 vs heuristic_absol"
PROBE_OPP=heuristic_absol .venv/bin/python scripts/analysis/probe_oracle.py $1 $2 ${SLURM_CPUS_PER_TASK:-28}
