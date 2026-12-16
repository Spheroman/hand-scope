"""Agency per deck: how many legal options the engine offers a player, in seeded mirror games.

"Agency" is the number of options a player has available when making a decision (Ray Chen,
"Agency Theory", unpublished essay, Dec. 2026). The engine lists every legal option at every
decision, so it can be counted directly. Game k uses engine seed k and agent seeds k and k + 1,
as in hidden_share.py.

Per decision (every `Game.select`):
  n_main   options at main-phase prompts (select type 0): what to play, attach, use or attack
           with next, or end the turn
  n_all    options at every prompt, sub-prompts included (targets, searches, discards, ...)
Per player-turn (all of the acting player's decisions with that turn number):
  dec      decisions in the turn
  bits     sum over those decisions of log2(choices), where choices is the number of options,
           or for a multi-pick prompt (pick between minCount and maxCount of n options) the
           number of allowed subsets. This is log2 of the number of distinct lines of play
           along the line actually played; forced moves (one option) add 0.

Agents: by default the hand-written heuristics, heuristic_absol and heuristic_v5. AGENCY_AGENT
replaces them with any agent spec `baselines.resolve` accepts, for one deck:

    CABT_LIB=build/libcg.dylib uv run python scripts/analysis/agency.py [GAMES] [WORKERS]
    HAND_SCOPE_DECK=absol AGENCY_AGENT=absol=ppo:results/absol-long/models/arm1-s0-it20000.pt \\
        CABT_LIB=build/libcg.dylib uv run python scripts/analysis/agency.py 1000 1

Means are printed with a 95% interval (1.96 standard errors over decisions or turns).
WORKERS=1 runs in-process (no process pool).
"""
from __future__ import annotations

import collections
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

MATCHUPS = {"absol": "heuristic_absol", "dragapult": "heuristic_v5"}
if os.environ.get("AGENCY_AGENT"):
    _deck, _agent = os.environ["AGENCY_AGENT"].split("=", 1)
    MATCHUPS = {_deck: _agent}
COLS = ("n_main", "n_all", "dec", "bits")


def choices(n: int, lo: int, hi: int) -> int:
    hi = min(hi, n)
    lo = max(0, min(lo, hi))
    return sum(math.comb(n, k) for k in range(lo, hi + 1)) or 1


def play(args):
    name, seeds = args
    from hand_scope.baselines import resolve
    from hand_scope.engine import Game

    factory, deck = resolve(MATCHUPS[name])
    st = collections.defaultdict(list)
    for sd in seeds:
        agents = (factory(deck, seed=sd), factory(deck, seed=sd + 1))
        turns = {}  # (seat, turn) -> [bits, decisions]
        with Game(deck, deck, seed=sd) as g:
            steps = 0
            while not g.done and steps < 20000:
                obs = g.obs
                cur, s = obs["current"], obs["select"]
                me, turn = cur["yourIndex"], cur["turn"]
                if s is not None:
                    n = len(s["option"])
                    st["n_all"].append(n)
                    if s["type"] == 0:
                        st["n_main"].append(n)
                    acc = turns.setdefault((me, turn), [0.0, 0])
                    acc[0] += math.log2(choices(n, s.get("minCount", 1), s.get("maxCount", 1)))
                    acc[1] += 1
                g.select(agents[me](obs))
                steps += 1
        for bits, dec in turns.values():
            st["bits"].append(bits)
            st["dec"].append(dec)
    return name, dict(st)


def mean_ci(x):
    m = sum(x) / len(x)
    sd = (sum((v - m) ** 2 for v in x) / (len(x) - 1)) ** 0.5
    return m, 1.96 * sd / len(x) ** 0.5


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    chunk = max(1, games // workers)
    jobs = [(name, list(range(k, min(games, k + chunk)))) for name in MATCHUPS for k in range(0, games, chunk)]
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    if workers == 1:
        results = map(play, jobs)
    else:
        results = ProcessPoolExecutor(workers).map(play, jobs)
    for name, st in results:
        for k, v in st.items():
            agg[name][k] += v
    print(f"games per deck: {games}; agents: {MATCHUPS}")
    print(f"{'deck':10} " + " ".join(f"{c:>16}" for c in COLS) + f" {'decisions':>10} {'turns':>7}")
    for name, st in agg.items():
        cells = []
        for c in COLS:
            m, ci = mean_ci(st[c])
            cells.append(f"{m:8.2f} ± {ci:5.2f}")
        print(f"{name:10} " + " ".join(f"{x:>16}" for x in cells) + f" {len(st['n_all']):>10} {len(st['dec']):>7}")


if __name__ == "__main__":
    main()
