# Mega Absol Box mirror: heuristic and hidden-share measurement

The deck survey (`scripts/analysis/mirror_candidates.py`) picked the Mega Absol Box mirror as
the matchup where knowing the opponent's hand should matter most. This folder has the two
things needed before testing that: a competent hand-written player for the mirror, and a
measurement of how much of the opponent's hand a card counter already knows there.

## The heuristic (`hand_scope.baselines.heuristic_absol`, deck `decks.ABSOL_DECK`)

Seeded mirror games, seats alternated, 1000 games per opponent
(`scripts/analysis/absol_eval.py 1000`, output in `absol_eval.txt`):

| opponent | wins | win rate | 95% Wilson |
|---|---|---|---|
| random (uniform over options) | 1000 / 1000 | 100.0% | [99.6%, 100.0%] |
| eager (`mirror_candidates.py`) | 995 / 1000 | 99.5% | [98.8%, 99.8%] |
| itself (seat 0's share) | 505 / 1000 | 50.5% | [47.4%, 53.6%] |

Against its own first version (before the fixes found in game logs) it wins 63.1% of 3000 games.

## Hidden share (`scripts/analysis/hidden_share.py 2000`, output in `hidden_share.txt`)

2000 heuristic-vs-heuristic games per matchup. "Hidden" is the share of the opponent's cards
the memory-based card counter (`belief.HandTracker`, as in `mirror_candidates.py`) cannot
name, averaged over every decision of the acting player. Phases: early = turns 1-4; then
late = either player has 3 or fewer Prizes left, mid = the rest.

| opponent's hand hidden | Absol mirror | Dragapult mirror |
|---|---|---|
| all decisions | 77.7% | 94.3% |
| early | 89.7% | 92.9% |
| mid | 73.7% | 95.0% |
| late | 69.1% | 94.3% |
| at the start of own turns | 78.2% | 93.2% |
| decisions with at least one card known | 49.1% | 21.5% |
| decisions with the whole hand known | 7.0% | 0.5% |
| opponent's Prizes hidden | 100% | 100% |

Prizes are never named in either matchup: the only route is elimination from the deck list,
and in 500,000 decisions the hidden zones never got small enough for it.

Reveals per game (both players together):

| | Absol mirror | Dragapult mirror |
|---|---|---|
| hand reveals (Claw of Darkness) | 3.08, showing 15.1 cards | none |
| cards the counter learns from them (the hand minus the discard) | 11.2 | - |
| cards learned from revealed searches | 9.4 | 7.6 |
| cards learned from discard retrievals | 0.6 | 2.0 |

Staleness: of the cards that became known in turn T, the share still in that hand when turn
T + N opens (turns of both players count):

| | N=1 | N=2 | N=3 | N=4 | N=5 | N=6 |
|---|---|---|---|---|---|---|
| Absol, hand reveal (N=2: the counter's next turn) | 100% | 70.4% | 45.8% | 36.1% | 21.6% | 19.2% |
| Absol, search (N=1: the counter's next turn) | 37.8% | 32.4% | 21.1% | 18.5% | 12.1% | 9.7% |
| Dragapult, search | 32.2% | 27.6% | 9.1% | 8.0% | 5.1% | 4.5% |
| Dragapult, retrieval | 36.4% | 31.9% | 12.2% | 12.1% | 8.6% | 9.2% |

So in the Absol mirror the counter names about a fifth of the opponent's hand on average
(a third late in the game), four times the Dragapult mirror's 6%, and the knowledge from a
Claw of Darkness lasts: 70% of the revealed cards are still there on the counter's next
turn. Four fifths of the hand is still hidden, which is the room a hand model has.
