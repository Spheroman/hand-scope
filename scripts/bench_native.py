"""Native observation exports vs the JSON path: time per decision and play_games throughput.

    python scripts/bench_native.py [--games 40] [--pg A.pt B.pt --pg-games 24]

1. Per observation and per encoded pick, over random-agent games (same seeds both ways):
   - JSON: GetBattleData + json.loads (Game._refresh), History.observe, features.encode
   - native: HsObserve (Game._refresh), Game.events + History.observe_rows, Game.encode
   The engine's own Select is timed separately (it is the same on both paths).
2. play_games between two checkpoints, greedy, one thread, native=False vs native=True.
"""

import argparse
import time

import torch

from hand_scope.agents import random_agent
from hand_scope.decks import DRAGAPULT_DECK as D
from hand_scope.engine import Game
from hand_scope.rl import features as F


def _traces(games: int) -> list[list[list[int]]]:
    """The choices of random-agent games (seeds 0..games-1), to replay without any agent."""
    out = []
    for seed in range(games):
        agents = (random_agent(seed=seed), random_agent(seed=seed + 1))
        with Game(D, D, seed=seed) as g:
            tr = []
            while not g.done:
                c = agents[g.to_move](g.obs)
                tr.append(c)
                g.select(c)
            out.append(tr)
    return out


def per_decision(traces) -> None:
    """Replays the same games both ways, encoding every pick of every decision with the seat's
    history, as a network seat would; the native side never builds an observation dict."""
    for native in (False, True):
        t_sel = t_hist = t_enc = 0.0
        n_obs = n_enc = 0
        for seed, tr in enumerate(traces):
            hist = [F.History(), F.History()]
            g = Game(D, D, seed=seed, native=native)
            for choice in tr:
                s = g.to_move
                t0 = time.perf_counter()
                if native:
                    _, num, cat = g.events()
                    hist[s].observe_rows(g.info.turn, num, cat)
                else:
                    obs = g.obs
                    hist[s].observe(obs)
                t1 = time.perf_counter()
                for k in range(min(len(choice) + 1, max(g.info.max_count, 1))):
                    if native:
                        g.encode(choice[:k], D, hist[s])
                    else:
                        F.encode(obs, choice[:k], D, hist[s])
                    n_enc += 1
                t2 = time.perf_counter()
                g.select(choice)  # the engine's Select + refresh (JSON: GetBattleData + json.loads)
                t_sel += time.perf_counter() - t2
                t_hist += t1 - t0
                t_enc += t2 - t1
                n_obs += 1
            g.close()
        name = "native" if native else "JSON  "
        print(f"{name}: {n_obs} observations, {n_enc} encodes | select+refresh {1e6 * t_sel / n_obs:7.1f} us/obs | "
              f"history {1e6 * t_hist / n_obs:6.1f} us/obs | encode {1e6 * t_enc / n_enc:6.1f} us/pick | "
              f"total {1e6 * (t_sel + t_hist + t_enc) / n_obs:7.1f} us/obs")


def refresh_cost(traces) -> None:
    """The refresh alone: GetBattleData + json.loads vs HsObserve, on the same states (replayed)."""
    import ctypes
    import json

    from hand_scope.engine import Info

    for native in (False, True):
        t = 0.0
        n = 0
        for seed, tr in enumerate(traces):
            with Game(D, D, seed=seed, native=True) as g:
                info = Info()
                for c in tr:
                    g.engine.Select(g._ptr, (ctypes.c_int * len(c))(*c), len(c))
                    t0 = time.perf_counter()
                    if native:
                        g.engine.HsObserve(g._ptr, 0, ctypes.byref(info))
                    else:
                        sd = g.engine.GetBattleData(g._ptr)
                        json.loads(sd.json)
                        ctypes.string_at(sd.data, sd.count)
                    t += time.perf_counter() - t0
                    n += 1
        print(f"refresh {'HsObserve          ' if native else 'GetBattleData+loads'}: {1e6 * t / n:7.1f} us/obs")


def search_steps(traces, per_root: int = 30) -> None:
    """A search rollout step: Search.step (JSON) + features.encode vs step_id + Search.encode,
    playing the first options from roots taken every 10 decisions of the traced games."""
    from hand_scope.engine import Search

    roots = []
    for seed, tr in enumerate(traces[:10]):
        with Game(D, D, seed=seed, native=True) as g:
            for k, c in enumerate(tr):
                if g.info.turn > 0 and k % 10 == 0:
                    o = 1 - g.to_move
                    w = dict(my_deck=g.zone(g.to_move, "deck"), my_prize=g.zone(g.to_move, "prize"),
                             opp_deck=g.zone(o, "deck"), opp_prize=g.zone(o, "prize"), opp_hand=g.zone(o, "hand"))
                    roots.append((g.search_input, w))
                g.select(c)
    for native in (False, True):
        n, t = 0, 0.0
        with Search() as s:
            for inp, w in roots:
                if native:
                    sid = s.begin_id(inp, **w)
                    info = s.last
                else:
                    sid, obs = s.begin(inp, **w)
                t0 = time.perf_counter()
                for _ in range(per_root):
                    if native:
                        if info.result >= 0:
                            break
                        s.encode(sid, [], D)
                        sid = s.step_id(sid, list(range(min(info.n_options, max(info.min_count, 1)))))
                        info = s.last
                    else:
                        if obs["current"]["result"] >= 0:
                            break
                        F.encode(obs, [], D)
                        sel = obs["select"]
                        sid, obs = s.step(sid, list(range(min(len(sel["option"]), max(sel["minCount"], 1)))))
                    n += 1
                t += time.perf_counter() - t0
                s.clear()
        print(f"search step + encode {'native' if native else 'JSON  '}: {1e6 * t / n:7.1f} us/step  ({n} steps)")


def throughput(a: str, b: str, games: int) -> None:
    from hand_scope.rl import model as M
    from hand_scope.rl.play import GameSpec, Neural, play_games

    torch.set_num_threads(1)
    models = {"a": M.load(a), "b": M.load(b)}
    specs = [GameSpec((Neural("a"), Neural("b")) if i % 2 == 0 else (Neural("b"), Neural("a")), seed=i // 2)
             for i in range(games)]
    for native in (False, True, False, True):
        t = time.perf_counter()
        res = play_games(specs, models, greedy=True, native=native)
        dt = time.perf_counter() - t
        dec = sum(r.decisions for r in res)
        print(f"play_games native={native!s:5}: {games} games in {dt:6.1f} s  ({games / dt:5.2f} games/s, "
              f"{dec / dt:6.0f} engine decisions/s), results {[r.result for r in res][:8]}...")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=40)
    p.add_argument("--pg", nargs=2, metavar=("A", "B"))
    p.add_argument("--pg-games", type=int, default=24)
    args = p.parse_args()
    traces = _traces(args.games)
    per_decision(traces)
    refresh_cost(traces)
    search_steps(traces)
    if args.pg:
        throughput(*args.pg, args.pg_games)
