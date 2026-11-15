"""Per-decision cost of the network path vs batch size, on real decisions.

    python scripts/analysis/bench_batch.py MODEL.pt [N_DECISIONS]

Collects decisions from a few greedy self-play games, then times, per batch size B,
Flat.stack+padded, to_torch and the forward (torch.set_num_threads(1), no_grad) and
reports microseconds per decision. Also times encode and json.loads per decision, and
the engine's Select and GetBattleData calls, for scale.
"""
from __future__ import annotations

import json
import sys
import time

import torch

torch.set_num_threads(1)

from hand_scope.decks import DRAGAPULT_DECK as D  # noqa: E402
from hand_scope.engine import Game, lib  # noqa: E402
from hand_scope.rl import model as M  # noqa: E402
from hand_scope.rl.features import Flat, encode  # noqa: E402
from hand_scope.rl.play import policy_agent  # noqa: E402


def main() -> None:
    m = M.load(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    agent = policy_agent(m)
    raws, encs = [], []
    e = lib()
    t_sel = t_gbd = 0.0
    n_sel = 0
    seed = 0
    while len(encs) < n:
        g = Game(D, D, seed=90_000 + seed)
        seed += 1
        while not g.done:
            obs = g.obs
            if obs["select"] and len(obs["select"]["option"]) > 1:
                encs.append(encode(obs, (), D))
            c = agent(obs)
            arg = (__import__("ctypes").c_int * len(c))(*c)
            t = time.perf_counter()
            assert e.Select(g._ptr, arg, len(c)) == 0
            t_sel += time.perf_counter() - t
            t = time.perf_counter()
            sd = e.GetBattleData(g._ptr)
            t_gbd += time.perf_counter() - t
            raws.append(bytes(sd.json))
            g.obs = json.loads(sd.json)
            n_sel += 1
        g.close()
    print(f"collected {len(encs)} decisions from {seed} games; {n_sel} engine steps")
    print(f"Select {1e6 * t_sel / n_sel:.1f} us/step, GetBattleData {1e6 * t_gbd / n_sel:.1f} us/step, "
          f"JSON {sum(map(len, raws)) / len(raws) / 1024:.1f} KB/step")
    t = time.perf_counter()
    for r in raws:
        json.loads(r)
    print(f"json.loads {1e6 * (time.perf_counter() - t) / len(raws):.1f} us/step")
    obs = [json.loads(r) for r in raws[:2000]]
    obs = [o for o in obs if o["select"] and len(o["select"]["option"]) > 1]
    t = time.perf_counter()
    for o in obs:
        encode(o, (), D)
    print(f"encode {1e6 * (time.perf_counter() - t) / len(obs):.1f} us/decision")
    print(f"\n{'B':>5s} {'stack+pad':>10s} {'to_torch':>9s} {'forward':>9s} {'total':>9s}  (us per decision)")
    with torch.no_grad():
        for b in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            reps = max(1, 512 // b)
            ts = tt = tf = 0.0
            for r in range(reps):
                chunk = [encs[(r * b + i) % len(encs)] for i in range(b)]
                t0 = time.perf_counter()
                arr = Flat.stack(chunk).padded()
                t1 = time.perf_counter()
                x = M.to_torch(arr)
                t2 = time.perf_counter()
                m(x)
                t3 = time.perf_counter()
                ts, tt, tf = ts + t1 - t0, tt + t2 - t1, tf + t3 - t2
            k = 1e6 / (reps * b)
            print(f"{b:5d} {ts * k:10.1f} {tt * k:9.1f} {tf * k:9.1f} {(ts + tt + tf) * k:9.1f}")


if __name__ == "__main__":
    main()
