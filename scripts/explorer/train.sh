#!/bin/bash
#SBATCH -p courses-gpu
#SBATCH -A cs5180.202710
#SBATCH --gres=gpu:p100:1
#SBATCH -c 20
#SBATCH --mem=96G
#SBATCH -t 23:30:00
#SBATCH -o %x-%j.out
# run from the job directory you want the slurm log in; HAND_SCOPE points at the checkout (default ~/hand-scope)
# usage: sbatch -J arm3-s0 scripts/explorer/train.sh --belief net --belief-coef 1.0
# Same settings as the Mac runs (16 workers x 24 games), fp32 (the P100 has no bf16). Resumes if latest.pt exists.
cd "${HAND_SCOPE:-$HOME/hand-scope}"
export CABT_LIB=$PWD/build/libcg.so PYTHONUNBUFFERED=1
run=runs/$SLURM_JOB_NAME
mkdir -p $run
if [ -f $run/latest.pt ]; then extra=--resume; else extra=; fi
echo "$(date) start $run on $(hostname) $extra $*"
.venv/bin/python scripts/train.py --run $run --seed 0 --iterations 2000 --workers 16 --device cuda --no-amp $extra "$@" >> $run/train.log 2>&1
echo "$(date) exit $?"
