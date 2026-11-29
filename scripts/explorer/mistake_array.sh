#!/bin/bash
#SBATCH -p short
#SBATCH -A cs5180.202710
#SBATCH -c 16
#SBATCH --mem=24G
#SBATCH -t 3:00:00
#SBATCH -J mistakes
#SBATCH -o /home/wen.jac/hand-scope-jobs/mb-logs/%A_%a.out
#SBATCH --array=0-47
# The policy's flagged moves vs an alternative (scripts/analysis/mistake_branch.py): 2 arm 1 seeds
# x 2 opponents x 12 slices of 500 games (6000 games per seed and opponent).
# Submit with the old non-AVX2 nodes excluded:
#   sbatch -x "c3014,c3039,$(sinfo -h -p short -N -o %N | grep '^c30' | sort -u | paste -sd,)" scripts/explorer/mistake_array.sh
# Combine: python -c "import sys,glob; sys.path.insert(0,'scripts/analysis'); import mistake_branch as m; \
#   print(m.summarize_files(glob.glob('$HOME/hand-scope-jobs/mb-out/s0-*.json')))"
cd "${HAND_SCOPE:-$HOME/hand-scope-mb}"
export CABT_LIB=${CABT_LIB:-$HOME/hand-scope-absol/build/libcg.so} PYTHONPATH=$PWD/src
mkdir -p "$HOME/hand-scope-jobs/mb-out"
T=$SLURM_ARRAY_TASK_ID
SEED=$((T / 24)); OPP=$(( (T / 12) % 2 )); S=$((T % 12))
if [ $OPP = 0 ]; then opp=self; else opp=heuristic; fi
.venv/bin/python scripts/analysis/mistake_branch.py results/arm1-ptr-s$SEED/final.pt 6000 16 \
  "$HOME/hand-scope-jobs/mb-out/s$SEED-$opp-$S.json" $opp $((S * 500)) $((S * 500 + 500))
