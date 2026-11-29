# Game farming: arm 5 as a generator of hand-dependent positions

The plan agreed with the team (`docs/findings-since-arm1.md`, "Next"): use the oracle arm 5 as a
generator of positions where the opponent's hand matters, label those positions by playing both moves
out, and fine-tune students with different belief inputs on them.

## 1. Harvest (`scripts/farm/harvest.py`)

Arm 5 (`--belief oracle`) plays seeded, seat-alternated games, greedy with the true facts, against an
opponent: a checkpoint, or itself. At each of its main-phase decisions with two or more options:

1. **Does the hand matter here?** Its pick is computed twice: with the true facts, and with no
   information (the facts' average over warm-up games). Only positions where the two picks differ
   go on.
2. **Which move is actually better?** A referee plays both moves out to the end of the game:
   - the referee is a fixed playout policy, arm 1 by default, greedy for both players;
   - it uses K paired worlds (32 by default) that keep the opponent's real hand and prizes; only
     deck orders are dealt afresh;
   - both moves see common random numbers, so the comparison is paired.
3. **The label.** The paired difference of results (true-facts move minus no-information move)
   decides it:
   - *clear* if |mean| > z standard errors (z = 2 by default);
   - the *better* move is the one with the higher mean.

The generator plays its true-facts move either way, and the game goes on.

**Output.** A JSON-lines file, one game per line. Each game stores its seed, the generator's seat,
every selection, and the scored positions. Positions are stored as a replay recipe, not as
encodings, so every student re-encodes them with its own history and belief input.

```
HAND_SCOPE_DECK=absol uv run python scripts/farm/harvest.py --generator arm5.pt --opponent self \
    --referee arm1-it4000.pt --games 200 --workers 8 --out harvest.jsonl --verbose
```

**On Explorer CPU nodes**, run 20 slices with `scripts/explorer/harvest_array.sh`; its header has
the command. It prints a summary per slice:
- the candidates per game;
- the share of candidates that are clear;
- how often the true-facts move is the better one;
- the mean win-rate gap.

## 2. Students (`--init-from`, `--aux-data`)

A student is a fresh run started from a no-belief checkpoint (arm 1 at 4000) with a belief mode of
its own:

- **The architecture and weights come from the source checkpoint.** The student's belief projection
  starts at zero, so at iteration 0 it plays exactly as the source (`tests/test_farm.py` checks the
  logits and values are equal).
- **A `net` student can take arm 3's belief net** with `--init-belief-from`.
- **Training:**
  - PPO self-play as usual, on full games;
  - plus an imitation loss: every minibatch adds `--aux-coef` times the cross-entropy towards the
    better move, on `--aux-batch` clear positions;
  - those positions come from the training split, about 9 in 10 games by a fixed hash of the seed.
    The rest is held out for scoring.

```
S=$HAND_SCOPE/scripts/explorer/train_many.sh
H=$(ls $HOME/hand-scope-jobs/harvest/a5s0-*.jsonl)
A1=$HOME/hand-scope-absol/runs/absol-arm1-s0/pool/it04000.pt
sbatch -p gpu ... $S "student-none-s0   --seed 0 --iterations 2000 --init-from $A1 --belief none    --aux-data $H --aux-coef 1.0" \
                     "student-oracle-s0 --seed 0 --iterations 2000 --init-from $A1 --belief oracle  --aux-data $H --aux-coef 1.0"
# also: --belief counter; --belief net --belief-coef 1.0 --init-belief-from <arm 3 checkpoint>
```

**The controls the plan calls for:**
- the same student with `--aux-coef 0` (PPO only, from the same start);
- an oracle student;
- every student at matched iterations.

## 3. Scoring (`scripts/farm/score.py`)

Each checkpoint is scored on the held-out positions, re-encoded as that model sees them. For its
greedy pick, the script reports:
- **accuracy:** how often it picks the better move;
- **which move it picks:** the true-facts move, the no-information move, or neither;
- **playout regret:** the better move's score minus its pick's, in win-rate units.

Confidence intervals bootstrap over games. Full-game strength comes from the usual matrix
(`scripts/analysis/absol_matrix.py`) and the probes.

```
HAND_SCOPE_DECK=absol uv run python scripts/farm/score.py --harvest harvest*.jsonl --split test \
    arm1=arm1-it4000.pt none=runs/student-none-s0/latest.pt oracle=runs/student-oracle-s0/latest.pt
```

## Reading the result

**The ceiling.** An oracle student trained on the labels shows how much of the playout-verified,
hand-dependent decisions a policy can learn when it sees the hand.

**How much each public input recovers.** That's the counter student and the belief-net student,
measured against two references:
- the no-belief student, which gets the same imitation data without any hand input;
- the oracle student's ceiling.

**What it costs.** Harvesting a position costs K × 2 full-game playouts on CPU. Expect a few
candidates per game, of which a minority are clear. Check the first slice's summary before scaling
up.
