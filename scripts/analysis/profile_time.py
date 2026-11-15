"""Where the wall time goes in SearchAgent games and in self-play (play_games).

    python scripts/analysis/profile_time.py search MODEL.pt OPPONENT.pt MODE K GAMES [--cprofile OUT]
    python scripts/analysis/profile_time.py selfplay MODEL.pt OPPONENT.pt GAMES [--cprofile OUT]

Wraps the hot functions with timers (inclusive wall time; none of the wrapped
functions calls another, so the buckets add up) and prints a table:

  engine C++    the ctypes calls (SearchBegin / SearchStep / Select / GetBattleData /
                VisualizeData): rules work plus the engine's own JSON writing
  json.loads    Python parsing of the returned JSON (with bytes per call)
  encode        features.encode
  stack/padded  Flat.stack + Flat.padded (+ the search's belief_input repeat)
  to_torch      model.to_torch
  forward       PolicyNet.__call__ (torch forward, no_grad)
  rest          everything else (game loop, _pending, argmax/sampling, SeatView, ...)

Single process, torch.set_num_threads(1), like the rollout workers and search_eval.
With --cprofile, the run is repeated under cProfile and the stats are dumped to OUT
(cProfile inflates Python-heavy buckets, so the timer table comes from the plain run).
"""
from __future__ import annotations

import argparse
import cProfile
import ctypes
import json
import pstats
import time
from collections import defaultdict

import torch

torch.set_num_threads(1)

from hand_scope import engine as E  # noqa: E402
from hand_scope.rl import features as F  # noqa: E402
from hand_scope.rl import model as M  # noqa: E402
from hand_scope.rl import play as P  # noqa: E402
from hand_scope.rl import search as S  # noqa: E402

T: dict[str, float] = defaultdict(float)
N: dict[str, int] = defaultdict(int)
BYTES: dict[str, int] = defaultdict(int)
_tag = ["?"]  # the ctypes call whose JSON json.loads is parsing


def _timed(name, fn):
    pc = time.perf_counter

    def w(*a, **k):
        t = pc()
        try:
            return fn(*a, **k)
        finally:
            T[name] += pc() - t
            N[name] += 1
    w.__wrapped__ = fn
    return w


def _timed_c(name, fn, restype_json: bool):
    """A ctypes function; for c_char_p results also counts the returned bytes."""
    pc = time.perf_counter

    def w(*a):
        t = pc()
        r = fn(*a)
        T["c:" + name] += pc() - t
        N["c:" + name] += 1
        if restype_json and r is not None:
            BYTES["c:" + name] += len(r)
        _tag[0] = name
        return r
    return w


class _Json:
    """Stands in for the json module inside hand_scope.engine."""

    def __getattr__(self, k):
        return getattr(json, k)

    @staticmethod
    def loads(s, *a, **k):
        t = time.perf_counter()
        r = json.loads(s, *a, **k)
        key = "json:" + _tag[0]
        T[key] += time.perf_counter() - t
        N[key] += 1
        BYTES[key] += len(s)
        return r


def install() -> None:
    lib = E.lib()
    for name, js in (("SearchBegin", True), ("SearchStep", True), ("Select", False), ("GetBattleData", False),
                     ("VisualizeData", True), ("BattleStartSeeded", False), ("SearchEnd", False), ("AgentStart", False),
                     ("BattleFinish", False)):
        setattr(lib, name, _timed_c(name, getattr(lib, name), js))
    E.json = _Json()

    enc = _timed("encode", F.encode)
    P.encode = enc
    S.encode = enc
    tt = _timed("to_torch", M.to_torch)
    P.to_torch = tt
    S.to_torch = tt
    M.PolicyNet.__call__ = _timed("forward", torch.nn.Module.__call__)

    # Flat.stack/padded are timed as one bucket; the search's _Net._batch (stack, padded and the
    # belief_input repeat) is timed as a whole, with the inner calls not timed again.
    stack0, padded0, batch0 = F.Flat.stack, F.Flat.padded, S._Net._batch
    t_stack, t_padded = _timed("stack", stack0), _timed("stack", padded0)
    F.Flat.stack = staticmethod(lambda encs: stack0(encs) if _in_batch[0] else t_stack(encs))
    F.Flat.padded = lambda self, idx=None: padded0(self, idx) if _in_batch[0] else t_padded(self, idx)

    def batch_w(self, encs):
        _in_batch[0] = True
        try:
            return batch0(self, encs)
        finally:
            _in_batch[0] = False
    S._Net._batch = _timed("stack", batch_w)


_in_batch = [False]


def reset() -> None:
    T.clear(), N.clear(), BYTES.clear()


def run_search(a) -> dict:
    from hand_scope.decks import DRAGAPULT_DECK as D
    m, o = M.load(a.model), M.load(a.opponent)
    stats = defaultdict(int)
    for i in range(a.games):
        agent = S.SearchAgent(m, mode=a.mode, k=a.k, seed=i)
        plain = P.policy_agent(o)
        seat = i % 2
        with E.Game(D, D, seed=70_000 + i // 2) as g:
            while not g.done:
                g.select(agent.act(g) if g.to_move == seat else plain(g.obs))
        stats["searched"] += agent.searched
        stats["decisions"] += agent.decisions
        stats["rollout_steps"] += agent.rollout_steps
        stats["failed"] += agent.failed
        agent.close()
    return dict(stats)


def run_selfplay(a) -> dict:
    models = {"cur": M.load(a.model), "opp": M.load(a.opponent)}
    specs = [P.GameSpec((P.Neural("cur", True), P.Neural("opp")) if i % 2 == 0 else (P.Neural("opp"), P.Neural("cur", True)),
                        seed=80_000 + i // 2) for i in range(a.games)]
    res = P.play_games(specs, models, generator=torch.Generator().manual_seed(0))
    t = time.perf_counter()
    data = P.trajectories_to_arrays([t_ for r in res for t_ in r.trajs.values()])
    T["trajectories_to_arrays"] += time.perf_counter() - t
    return {"games": len(res), "decisions": sum(r.decisions for r in res), "recorded_steps": len(data["actions"])}


GROUPS = [
    ("engine C++ (ctypes calls)", lambda k: k.startswith("c:")),
    ("json.loads", lambda k: k.startswith("json:")),
    ("features.encode", lambda k: k == "encode"),
    ("Flat.stack/padded", lambda k: k == "stack"),
    ("to_torch", lambda k: k == "to_torch"),
    ("torch forward", lambda k: k == "forward"),
    ("trajectories_to_arrays", lambda k: k == "trajectories_to_arrays"),
]


def report(wall: float, stats: dict) -> dict:
    print(f"\nwall {wall:.2f} s  {stats}")
    print(f"{'bucket':34s} {'s':>8s} {'%':>6s}")
    acc = 0.0
    for name, pred in GROUPS:
        s = sum(v for k, v in T.items() if pred(k))
        acc += s
        print(f"{name:34s} {s:8.2f} {100 * s / wall:5.1f}%")
    print(f"{'rest (Python overhead)':34s} {wall - acc:8.2f} {100 * (wall - acc) / wall:5.1f}%")
    print(f"\n{'detail':34s} {'s':>8s} {'calls':>9s} {'us/call':>9s} {'KB/call':>8s}")
    for k in sorted(T, key=lambda k: -T[k]):
        print(f"{k:34s} {T[k]:8.2f} {N[k]:9d} {1e6 * T[k] / max(N[k], 1):9.1f} {BYTES[k] / max(N[k], 1) / 1024:8.1f}")
    return {"wall": wall, "stats": stats, "T": dict(T), "N": dict(N), "BYTES": dict(BYTES)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["search", "selfplay"])
    ap.add_argument("model")
    ap.add_argument("opponent")
    ap.add_argument("rest", nargs="+")
    ap.add_argument("--cprofile")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.what == "search":
        a.mode, a.k, a.games = a.rest[0], int(a.rest[1]), int(a.rest[2])
        fn = run_search
    else:
        a.games = int(a.rest[0])
        fn = run_selfplay
    install()
    t = time.perf_counter()
    stats = fn(a)
    out = report(time.perf_counter() - t, stats)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    if a.cprofile:
        reset()
        pr = cProfile.Profile()
        t = time.perf_counter()
        pr.enable()
        fn(a)
        pr.disable()
        print(f"\n[cProfile run: wall {time.perf_counter() - t:.2f} s]")
        pr.dump_stats(a.cprofile)
        ps = pstats.Stats(pr).sort_stats("tottime")
        ps.print_stats(30)


if __name__ == "__main__":
    main()
