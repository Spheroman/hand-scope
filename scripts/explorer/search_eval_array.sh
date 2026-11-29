#!/bin/bash
#SBATCH -p short
#SBATCH -A cs5180.202710
#SBATCH -c 16
#SBATCH --mem=24G
#SBATCH -t 4:00:00
#SBATCH -J p1-search
#SBATCH -x c3014,c3039
#SBATCH -o /home/wen.jac/hand-scope-jobs/p1-logs/%A_%a.out
#SBATCH --array=0-47
# Phase 1 win rates on Absol: arm 1 searching (true vs uniform guesses, one- and two-ply) against
# its plain policy, on the same 10,000 seeded games per variant (paired). 4 variants x 12 slices.
cd ~/hand-scope-absol
export CABT_LIB=$PWD/build/libcg.so PYTHONPATH=$PWD/src HAND_SCOPE_DECK=absol
V=$((SLURM_ARRAY_TASK_ID / 12)); S=$((SLURM_ARRAY_TASK_ID % 12))
A1=runs/absol-arm1-s0/latest.pt
FIX="SEARCH_COINS=1 SEARCH_TOP=3 SEARCH_GATE=2"
case $V in
  0) mode=true;    extra=; name=true-1ply;;
  1) mode=uniform; extra=; name=uniform-1ply;;
  2) mode=true;    extra=SEARCH_REPLY=3; name=true-2ply;;
  3) mode=uniform; extra=SEARCH_REPLY=3; name=uniform-2ply;;
esac
LO=$((S * 834)); HI=$(( (S + 1) * 834 )); [ $HI -gt 10000 ] && HI=10000
env $FIX $extra SEARCH_LO=$LO SEARCH_HI=$HI SEARCH_OUT=$HOME/hand-scope-jobs/p1-out/$name-$S.json \
  .venv/bin/python scripts/analysis/search_eval.py $A1 $A1 $mode 4 10000 16
