# Results

**Arm 1 baseline: `arm1-ptr-s0`, `arm1-ptr-s1`, `arm1-ptr-s2`.** Compare every arm against these.

## Runs

| runs | what |
|---|---|
| `arm1-ptr-s*` | arm 1, no belief, the pointer model. **The baseline.** |
| `arm2-s*`, `arm3-s*`, `arm4-s*`, `arm5a-s0` | belief arms 2–5a (Dragapult); all use the pointer model |
| `arm1-ev-s0`, `arm2-ev-s0` | arms 1 and 2 with 32 event tokens in the policy (not used later) |
| `arm1-slot-s*` | **superseded**: arm 1 with the old slot-embedding model, from before PR #4. The pointer arm 1 beats them about 62%, so an arm compared against these looks about 10 points better than it is. |

## Write-ups

| folder | what |
|---|---|
| `belief-study/` | the Dragapult study: cross-seed matrix, probes, belief quality |
| `lookahead/` | search with the model's value head; value of information in Dragapult |
| `absol-mirror/` | the Mega Absol Box heuristic, and how much of the hand a card counter sees |
| `absol-phase1/` | Absol: PPO arms, search with and without the true hand, decision quality |
| `absol-diag/` | Absol diagnostics: the value-head probe, next-action prediction |
| `absol-opttok/` | Absol: the belief fed into every option token |

The Absol folders other than `absol-mirror/` arrive with PR #15.
