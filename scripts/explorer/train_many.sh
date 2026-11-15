#!/bin/bash
#SBATCH -A cs5180.202710
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 23:30:00
#SBATCH -o %x-%j.out
# One or more training runs sharing one GPU (self-play is CPU-bound; the updates take turns).
# usage: sbatch -p gpu -J absol-a1a4 scripts/explorer/train_many.sh "absol-arm1-s0 --belief none" "absol-arm4-s0 --belief counter"
# Each argument is "<run name> <train.py flags>". HAND_SCOPE (the checkout, default ~/hand-scope),
# HAND_SCOPE_DECK and WORKERS (default 16 per run) come from the environment. Resumes runs with a latest.pt.
cd "${HAND_SCOPE:-$HOME/hand-scope}"
export CABT_LIB=$PWD/build/libcg.so PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/src
for spec in "$@"; do
  set -- $spec
  name=$1; shift
  run=runs/$name
  mkdir -p $run
  if [ -f $run/latest.pt ]; then extra=--resume; else extra=; fi
  echo "$(date) start $run on $(hostname) deck=${HAND_SCOPE_DECK:-dragapult} $extra $*"
  .venv/bin/python scripts/train.py --run $run --seed 0 --iterations 2000 --workers ${WORKERS:-16} --device cuda --no-amp $extra "$@" >> $run/train.log 2>&1 &
done
wait
echo "$(date) exit"
