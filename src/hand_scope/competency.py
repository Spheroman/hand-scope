"""Competency checks: does an agent avoid obviously bad outcomes?

Win rate alone can hide a broken mechanic. The first check is deck-out
losses: games lost with an empty deck. Self-play games rarely run long enough
to deck out, so a learned policy gets little training signal against it, and
early arm-1 checkpoints lost up to ~8% of games to random play this way
(the heuristic loses ~0.3% of all games to random).
"""

from __future__ import annotations

from dataclasses import dataclass


def lost_by_deck_out(result: int, seat: int, deck_left: int) -> bool:
    """Whether `seat` lost a finished game with its deck empty."""
    return result not in (seat, 2) and deck_left == 0


@dataclass
class GameOutcome:
    score: float  # 1 win, 0.5 draw, 0 loss, for the agent under test
    decked_out: bool


def play(agent: str, opponent: str, i: int, base_seed: int | None) -> GameOutcome:
    """Game i of agent vs opponent, seated and seeded like scripts/arena.py."""
    from hand_scope.baselines import resolve
    from hand_scope.engine import Game

    (fa, da), (fb, db) = resolve(agent), resolve(opponent)
    pa, pb = fa(da, seed=2 * i), fb(db, seed=2 * i + 1)
    seat = i % 2
    seats, decks = ((pa, pb), (da, db)) if seat == 0 else ((pb, pa), (db, da))
    with Game(*decks, seed=None if base_seed is None else base_seed + i // 2) as g:
        while not g.done:
            g.select(seats[g.to_move](g.obs))
        score = 0.5 if g.result == 2 else float(g.result == seat)
        deck_left = g.obs["current"]["players"][seat]["deckCount"]  # public
        return GameOutcome(score, lost_by_deck_out(g.result, seat, deck_left))


def play_range(agent: str, opponent: str, start: int, count: int, base_seed: int | None) -> list[GameOutcome]:
    return [play(agent, opponent, i, base_seed) for i in range(start, start + count)]
