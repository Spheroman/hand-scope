"""Perturbation probes for a `--belief net` checkpoint (arm 3).

The probed side is the same checkpoint with its belief input replaced; it plays the
unchanged checkpoint over seeded, seat-alternated games:
  same      - unchanged (control; should be ~50%)
  constant  - the belief net's average prediction, every decision
  counter   - the card counter with memory (arm 4's input)
  oracle    - the true facts (opponent's hand and prizes), read from the engine
  shuffled  - the belief net's prediction from some other game's position

    uv run python scripts/analysis/probe.py results/arm3-s0/final.pt 2000 32 [modes...]

The deck follows HAND_SCOPE_DECK. With PROBE_OPP=<checkpoint.pt> the probed side plays that checkpoint
(greedy) instead of the unchanged one. Also reports how often the probed side's greedy move differs
from what the unchanged belief would have chosen.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

MODES = ("same", "constant", "counter", "oracle", "shuffled")


def _setup(path):
    import torch
    torch.set_num_threads(1)
    from hand_scope.rl import model as M
    return M.load(path), M.load(path)


def Stub():
    """Stands in for the belief net: returns the logits of a given probability vector."""
    import torch

    class _Stub(torch.nn.Module):
        p = None

        def forward(self, b):
            p = torch.from_numpy(np.clip(self.p, 1e-4, 1 - 1e-4).astype(np.float32))[None]
            return torch.log(p) - torch.log1p(-p)

    return _Stub()


def _agent(model, mode, pool, mean_p, rng, record=None, stats=None):
    import torch
    from hand_scope.decks import DECK as D
    from hand_scope.rl import belief as B
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    from hand_scope.rl.play import SeatView

    view = SeatView(model, tracker=True)
    stub = Stub() if mode not in ("same",) else None
    real_net = model.belief_net

    @torch.no_grad()
    def act(obs, g):
        view.observe(obs)
        seat = obs["current"]["yourIndex"]
        if mode == "constant":
            p = mean_p
        elif mode == "counter":
            p = B.counter_prior(obs, seat, D, known=view.tracker.vector())
        elif mode == "oracle":
            f = g.current_frame()
            assert f["current"]["yourIndex"] == seat
            p = B.labels(f, seat).astype(np.float32)
        elif mode == "shuffled":
            p = pool[rng.integers(len(pool))]
        else:
            p = None
        picks = []
        while True:
            kind, enc = view.pending(obs, picks, D, D)
            if kind == "submit":
                return list(enc)
            if kind == "forced":
                picks.append(enc)
                continue
            b = to_torch(Flat.stack([enc]).padded())
            if p is not None:
                if stats is not None:
                    a_true = int(model(b)[0].argmax(-1))
                stub.p = p
                model.belief_net = stub
            logits, _, _ = model(b)
            model.belief_net = real_net
            if p is not None and stats is not None:
                stats[0] += 1
                stats[1] += int(logits.argmax(-1)) != a_true
            if record is not None and p is None:
                record.append(torch.sigmoid(model._belief_logits[0]).numpy().copy())
            c = enc.choices[int(logits.argmax(-1))]
            if c < 0:
                return picks
            picks.append(c)

    return act


def _play(a, b, seed):
    from hand_scope.decks import DECK as D
    from hand_scope.engine import Game
    with Game(D, D, seed=seed) as g:
        seats = (a, b)
        while not g.done:
            g.select(seats[g.to_move](g.obs, g))
        return g.result


def work(path, mode, idx, pool_seed):
    rng = np.random.default_rng(pool_seed)
    normal, probed = _setup(path)
    # A pool of the belief net's own predictions, from warm-up games outside the probe's seeds.
    pool = []
    for k in range(6):
        rec = _agent(normal, "same", None, None, rng, record=pool)
        _play(rec, _agent(normal, "same", None, None, rng), 900_000 + pool_seed * 10 + k)
    pool = np.stack(pool)
    mean_p = pool.mean(0)
    import os
    opp = os.environ.get("PROBE_OPP")
    if opp:
        from hand_scope.rl import model as M
        from hand_scope.rl.play import policy_agent
        opp_model = M.load(opp)
    score, stats = 0.0, [0, 0]
    for i in idx:
        a = _agent(probed, mode, pool, mean_p, rng, stats=stats)
        if opp:
            pa = policy_agent(opp_model)
            b = lambda obs, g, pa=pa: pa(obs)
        else:
            b = _agent(normal, "same", None, None, rng)
        probe_seat = i % 2
        r = _play(a, b, 50_000 + i // 2) if probe_seat == 0 else _play(b, a, 50_000 + i // 2)
        score += 0.5 if r == 2 else float(r == probe_seat)
    return score, len(pool), stats


if __name__ == "__main__":
    from hand_scope.stats import wilson
    path, n, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    modes = sys.argv[4:] or MODES
    with ProcessPoolExecutor(w) as ex:
        for mode in modes:
            futs = [ex.submit(work, path, mode, list(range(k, n, w)), k) for k in range(w)]
            res = [f.result() for f in futs]
            s = sum(r[0] for r in res)
            dec, ch = sum(r[2][0] for r in res), sum(r[2][1] for r in res)
            lo, hi = wilson(s / n, n)
            moved = f"  greedy move changed in {ch / dec:.2%} of {dec} choices" if dec else ""
            print(f"{mode:9} probed side wins {s / n:6.1%}  [{lo:.1%}, {hi:.1%}]  n={n}{moved}", flush=True)
