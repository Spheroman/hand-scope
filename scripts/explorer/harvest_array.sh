#!/bin/bash
#SBATCH -p short
#SBATCH -A cs5180.202710
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 6:00:00
#SBATCH -J harvest
#SBATCH -o /home/wen.jac/hand-scope-jobs/harvest-logs/%A_%a.out
#SBATCH --array=0-19
# Game farming (scripts/farm/harvest.py) on CPU nodes: 20 slices of GAMES/20 games each.
# Environment: GEN (oracle checkpoint, arm 5), OPP (checkpoint or "self"), REF (playout policy, arm 1),
# GAMES (total, default 4000), K (paired playout worlds, default 32), NAME (output prefix).
# Submit with the old non-AVX2 nodes excluded, e.g.:
#   GEN=$HOME/hand-scope-absol/runs/absol-arm5-s0/pool/it20000.pt OPP=self \
#   REF=$HOME/hand-scope-absol/runs/absol-arm1-s0/pool/it04000.pt NAME=a5s0 \
#   sbatch --export=ALL -x "$(sinfo -h -p short -N -o %N | grep '^c30' | sort -u | paste -sd,)" \
#     scripts/explorer/harvest_array.sh
# Outputs: $HOME/hand-scope-jobs/harvest/$NAME-<slice>.jsonl (concatenate, or pass them all to the trainer).
cd "${HAND_SCOPE:-$HOME/hand-scope-absol}"
export CABT_LIB=${CABT_LIB:-$PWD/build/libcg.so} PYTHONPATH=$PWD/src HAND_SCOPE_DECK=${HAND_SCOPE_DECK:-absol}
mkdir -p "$HOME/hand-scope-jobs/harvest" "$HOME/hand-scope-jobs/harvest-logs"
GAMES=${GAMES:-4000}; K=${K:-32}; T=$SLURM_ARRAY_TASK_ID; N=${SLURM_ARRAY_TASK_COUNT:-20}
PER=$(( (GAMES + N - 1) / N ))
.venv/bin/python scripts/farm/harvest.py --generator "$GEN" --opponent "$OPP" --referee "$REF" \
  --games "$GAMES" --workers 16 --k "$K" --lo $((T * PER)) --hi $((T * PER + PER)) \
  --out "$HOME/hand-scope-jobs/harvest/$NAME-$T.jsonl"
