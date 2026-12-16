# Results

**Arm 1 baseline: `arm1-ptr-s0`, `arm1-ptr-s1`, `arm1-ptr-s2`.** Compare every arm against these.

## Runs

| runs | what |
|---|---|
| `arm1-ptr-s*` | arm 1, no belief, the pointer model. **The baseline.** |
| `arm2-s*`, `arm3-s*`, `arm4-s*`, `arm5a-s0` | belief arms 2–5a (Dragapult); all use the pointer model |
| `arm1-ev-s0`, `arm2-ev-s0` | arms 1 and 2 with 32 event tokens in the policy (not used later) |

## Write-ups

| folder | what |
|---|---|
| `belief-study/` | the Dragapult study: cross-seed matrix, probes, belief quality |
| `lookahead/` | search with the model's value head; value of information in Dragapult |
| `absol-mirror/` | the Mega Absol Box heuristic, and how much of the hand a card counter sees |
| `absol-phase1/` | Absol: PPO arms, search with and without the true hand, decision quality |
| `absol-diag/` | Absol diagnostics: the value-head probe, next-action prediction |
| `absol-opttok/` | Absol: the belief fed into every option token |
| `absol-long/` | Absol: training to 20k on five seeds, matched-iteration matrices, oracle reliance over training, arm 3 probes, arm 5 with public beliefs |
| `mistakes/` | the human-flagged policy habits, played out against an alternative |
| `agency/` | agency per deck: legal options per decision and per turn, Dragapult vs Absol mirrors |


## `legacy/`: not part of the experiment

`legacy/arm1-slot-s0` and `legacy/arm1-slot-s1` are arm 1 trained with the original slot-embedding model, from before
the pointer model (PR #4). They are kept for one reason: they support the methods choice of the pointer model, which
beats them 62% and 53% head to head (see `arm1-ptr-s0/README.md`). `tests/test_model.py` also loads them, to check that
pre-pointer checkpoints still load. Never use them as a baseline: every arm in the study uses the pointer model, so a
comparison against these measures the pointer change, not the arm.
