# Agency: how many options each deck gives a player

"Agency" is the number of options a player has available when making a decision (Ray Chen,
"Agency Theory", unpublished essay, Dec. 2026). The essay's term for draw and search effects is
*card selection*: more card selection gives more agency, but agency also counts play order,
Energy attachments, attacks and what a search card in hand can fetch. Card selection is what
the hand-turnover numbers in `results/absol-mirror/` and `mirror_candidates.py` measure
(new cards per turn: Dragapult 4.64, Absol 2.54). This folder measures agency itself: the engine
lists every legal option at every decision, so `scripts/analysis/agency.py` counts them.

Seeded mirror games (game k: engine seed k, agent seeds k and k + 1), greedy play. ± is a 95%
interval over decisions or turns.

| agents | deck | options per main-phase decision | options per decision (all prompts) | decisions per turn | bits of choice per turn |
|---|---|---|---|---|---|
| heuristics, 2000 games | Mega Absol Box (`heuristic_absol`) | 7.04 ± 0.02 | 6.31 ± 0.02 | 6.07 ± 0.05 | 15.33 ± 0.13 |
| | Dragapult ex (`heuristic_v5`) | 7.82 ± 0.03 | 5.68 ± 0.02 | 8.75 ± 0.08 | 19.24 ± 0.19 |
| arm 1, 1000 games each | Absol, seed 0 at 20k | 8.34 ± 0.04 | 6.91 ± 0.03 | 5.30 ± 0.06 | 14.06 ± 0.16 |
| | Absol, seed 1 at 20k | 8.00 ± 0.03 | 6.79 ± 0.03 | 4.94 ± 0.05 | 12.86 ± 0.13 |
| | Dragapult, seed 0 at 10k | 8.83 ± 0.04 | 6.08 ± 0.02 | 11.54 ± 0.13 | 26.07 ± 0.32 |
| | Dragapult, seed 0 at 2000 (`arm1-ptr-s0`) | 9.34 ± 0.04 | 6.31 ± 0.02 | 11.57 ± 0.13 | 26.50 ± 0.34 |

- **Dragapult is the higher-agency deck**, with either kind of agent.
- **Most of the gap is decisions per turn, not options per decision.** Each main-phase decision
  offers only 10–15% more options in Dragapult, but a Dragapult turn has 1.4× (heuristics) to
  about 2× (arm 1) as many decisions: Recon Directive, searches and two-step evolutions.
- **Bits of choice per turn** (log2 of the number of distinct lines of play along the line played)
  is 19.2 vs 15.3 with the heuristics and about 26 vs 13–14 with arm 1.
- **Training length barely matters** for Dragapult: arm 1 at 2000 and at 10k give the same turn
  numbers (26.5 and 26.1 bits).
- **Arm 1 is the fairer comparison:** both decks' arm 1 come from the same training recipe, while the
  heuristics are different hand-written programs.

## Caveats

- Options are counted along the lines the agents actually played, not over the whole game tree,
  so the numbers depend on the agents.
- A multi-pick prompt counts as the number of allowed subsets; forced moves (one option) add 0 bits.
- "Turn" groups the acting player's decisions by the engine's turn number, so a choice made on the
  opponent's turn (e.g. a new Active after a knockout) counts toward the opponent's turn number.
- Only the mirrors; Absol arm 1 at 20k (no 10k checkpoint is committed), Dragapult arm 1 at 10k.

## Files

| file | what |
|---|---|
| `heuristics_2000.txt` | both decks with the heuristics |
| `absol_arm1-s{0,1}-it20000.txt` | Absol arm 1, seeds 0 and 1 at 20k |
| `dragapult_arm1-s0-it10000.txt` | Dragapult arm 1, seed 0 at 10k (`results/drag-long/models/arm1-s0-it10000.pt`) |
| `dragapult_arm1-ptr-s0-it2000.txt` | Dragapult arm 1 baseline, seed 0 at 2000 |

```sh
export CABT_LIB=build/libcg.dylib
uv run python scripts/analysis/agency.py 2000 1 > results/agency/heuristics_2000.txt
HAND_SCOPE_DECK=absol AGENCY_AGENT=absol=ppo:results/absol-long/models/arm1-s0-it20000.pt \
    uv run python scripts/analysis/agency.py 1000 1 > results/agency/absol_arm1-s0-it20000.txt
HAND_SCOPE_DECK=dragapult AGENCY_AGENT=dragapult=ppo:results/drag-long/models/arm1-s0-it10000.pt \
    uv run python scripts/analysis/agency.py 1000 1 > results/agency/dragapult_arm1-s0-it10000.txt
```

## Card selection vs agency within a deck

Ray Chen's claim: all else equal, more card selection gives more agency. `scripts/analysis/agency_selection.py`
checks it turn by turn: on each of a player's own turns, the cards that entered the hand during the turn
(draw and search effects, not the start-of-turn draw) against that turn's bits of choice.

| agents | deck | new cards per turn | corr(new cards, bits) | bits per extra card | bits on turns with 0 new cards |
|---|---|---|---|---|---|
| heuristics, 1000 games | Absol | 1.81 | 0.21 | 1.02 | 14.6 (n = 3751) |
| | Dragapult | 4.11 | 0.65 | 2.88 | 6.9 (n = 2064) |
| arm 1, 500 games | Absol, seed 0 at 20k | 1.59 | 0.29 | 1.47 | 11.9 (n = 3952) |
| | Dragapult, seed 0 at 10k | 5.09 | 0.57 | 2.72 | 12.4 (n = 820) |

- Within Dragapult, turns with more card selection have clearly more choice (about 3 bits per extra card).
  Within Absol the link is weak, and Absol's rare 5+ card turns have fewer bits than its 1 to 3 card turns.
- On turns with no card selection, Absol has as much choice as Dragapult (arm 1) or more (heuristics). So
  Dragapult's higher agency comes from its card selection, which fits Ray's account.
- Correlation, not causation: turns with no new cards are a selected set (early, late or short turns).
