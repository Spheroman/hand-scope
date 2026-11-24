# Prize shaping (Absol, arm 1, seed 1)

Does rewarding prize-taking help the policy plan, or play from behind? `--prize-shaping 1.0` adds a
potential-based term to the win/loss reward:
- Φ = (opponent's prizes left − own prizes left) / 6, with Φ = 0 at the terminal step;
- the reward at each step gets c·(γΦ' − Φ).

Over a game the shaping telescopes to about zero, so in theory the optimal policy is unchanged. In
practice it makes taking prizes pay off at once and losing them hurt at once.

Run `absol-arm1-shape-s1`: the same settings as `absol-arm1-s1` (`--seed 1 --pointer --belief none`) plus the
shaping. Seeded, seat-alternated, greedy games, 2000 per row.

| iteration | plain vs shaped (head to head) | plain / shaped vs `heuristic_absol` |
|---|---|---|
| 4000 | 51.1% | 77.5 / 74.9% |
| 6000 | 54.1% | 80.2 / 79.3% |
| 8000 | **59.6%** (57.4–61.7) | 83.4 / 81.0% |

Playing from behind, against `heuristic_absol` (`comeback.py`):

| | comeback from ≥2 behind | from ≥3 behind | holds a 2+ lead |
|---|---|---|---|
| plain 4000 / shaped 4000 | 54.3 / 52.4% | 32.9 / 36.5% | 90.8 / 88.2% |
| plain 6000 / shaped 6000 | 53.7 / 57.9% | 33.3 / 38.5% | 92.8 / 92.4% |
| plain 8000 / shaped 8000 | **59.7 / 54.3%** | **42.4 / 34.4%** | 93.7 / 92.4% |

- **Shaping makes arm 1 weaker, and the gap grows with training:** plain wins 60–40 at 8000.
- **It does not improve playing from behind.** At 8000 the shaped policy comes back less often (54 vs 60% from two behind). The 6000 edge didn't last.
- **A likely reason:** an immediate reward for each knockout pulls the policy toward trading prizes now, over setting up the turn that wins the game.
- **More training helps comebacks more than shaping does.** The unshaped run's comeback rate rises with training (see `results/absol-long/comeback_arm1_s0.txt`: 35% → 61% from 2000 to 10k).
- **Caveat:** one seed, one shaping strength (c = 1.0).
