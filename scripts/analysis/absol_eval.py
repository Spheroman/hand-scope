"""Strength check of the Mega Absol Box heuristic in the seeded mirror.

`heuristic_absol` against each opponent on the same deck, seats alternated (game k has the
heuristic in seat k % 2, engine seed k): win rate with a Wilson 95% interval.

  random   uniform over the options
  eager    mirror_candidates.py's deck-agnostic agent: plays everything it can, then attacks
  self     the heuristic against itself (seat 0's share; a first-seat check)

    CABT_LIB=build/libcg.dylib uv run python scripts/analysis/absol_eval.py [GAMES] [WORKERS] [OPPONENTS...]
"""
from __future__ import annotations

import collections
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)


def opponent(kind: str, deck: list[int], seed: int):
    from hand_scope.agents import random_agent
    from hand_scope.baselines import heuristic_absol
    if kind == "random":
        return random_agent(deck, seed=seed)
    if kind == "eager":
        import mirror_candidates
        return mirror_candidates.make_agent("eager", deck, random.Random(seed))
    return heuristic_absol.heuristic_agent(deck, seed=seed)


def play(args):
    kind, seeds = args
    from hand_scope.baselines import heuristic_absol
    from hand_scope.decks import ABSOL_DECK as deck
    from hand_scope.engine import Game
    res = collections.Counter()
    for sd in seeds:
        seat = sd % 2
        agents = [None, None]
        agents[seat] = heuristic_absol.heuristic_agent(deck, seed=sd)
        agents[1 - seat] = opponent(kind, deck, 10_000 + sd)
        steps = 0
        with Game(deck, deck, seed=sd) as g:
            while not g.done and steps < 20000:
                g.select(agents[g.to_move](g.obs))
                steps += 1
            res["games"] += 1
            res["turns"] += g.obs["current"]["turn"]
            if not g.done:
                res["timeout"] += 1
            elif g.result == 2:
                res["draw"] += 1
            elif g.result == seat:
                res["win"] += 1
                res[f"win_seat{seat}"] += 1
            if g.done and g.result == g.obs["current"]["firstPlayer"]:
                res["first_player_wins"] += 1
    return kind, res


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    workers = min(int(sys.argv[2]) if len(sys.argv) > 2 else 6, 6)
    kinds = sys.argv[3:] or ["random", "eager", "self"]
    chunk = max(1, games // (workers * 4))
    jobs = [(k, list(range(i, min(games, i + chunk)))) for k in kinds for i in range(0, games, chunk)]
    total = collections.defaultdict(collections.Counter)
    with ProcessPoolExecutor(workers) as ex:
        for kind, res in ex.map(play, jobs):
            total[kind] += res
    print(f"{'opponent':9} {'games':>6} {'wins':>6} {'win rate':>9} {'95% Wilson':>16} {'draws':>6} {'timeouts':>8} {'turns':>6} {'1st wins':>8}")
    for kind in kinds:
        r = total[kind]
        n = r["games"]
        lo, hi = wilson(r["win"], n)
        print(f"{kind:9} {n:6d} {r['win']:6d} {r['win'] / n:9.3f} {f'[{lo:.3f}, {hi:.3f}]':>16} {r['draw']:6d} "
              f"{r['timeout']:8d} {r['turns'] / n:6.1f} {r['first_player_wins'] / n:8.3f}")


if __name__ == "__main__":
    main()
