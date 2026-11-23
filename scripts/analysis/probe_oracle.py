"""Does an oracle-input policy (arm 5a, `--belief oracle`) use its input? The probed side is the
same checkpoint with the true facts replaced; it plays the unchanged checkpoint (which gets the true
facts) over seeded, seat-alternated games:
  same      - unchanged (control; should be ~50%)
  constant  - the facts' average over warm-up games, every decision
  counter   - the card counter with memory (arm 4's estimate)
  shuffled  - the true facts of some other game's position
Also reports how often the greedy move changes under each replacement.
The deck follows HAND_SCOPE_DECK. With PROBE_OPP=<scripted agent> (e.g. heuristic_absol) or
PROBE_OPP=<checkpoint.pt> the probed side plays that instead of the unchanged checkpoint.
Mode "belief" feeds the probed side a `--belief net` model's predicted probabilities (PROBE_BELIEF=
<checkpoint.pt>, e.g. arm 3) in place of the true facts: an agent that needs no oracle.

    uv run python scripts/analysis/probe_oracle.py results/arm5a-s0/final.pt 2000 16 [modes...]
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

MODES = ("same", "constant", "counter", "shuffled")


def _agent(model, mode, pool, mean, rng, stats):
    import torch
    from hand_scope.decks import DECK as D
    from hand_scope.rl import belief as B
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    from hand_scope.rl.play import SeatView
    view = SeatView(model, tracker=True)
    bm = bview = None
    if mode == "belief":
        import os
        from hand_scope.rl import model as M
        bm = M.load(os.environ["PROBE_BELIEF"])
        bview = SeatView(bm)

    @torch.no_grad()
    def act(obs, g):
        view.observe(obs)
        if bview is not None:
            bview.observe(obs)
        seat = obs["current"]["yourIndex"]
        frame = g.current_frame()
        true = B.labels(frame, seat).astype(np.float32)
        if mode == "constant":
            fake = mean
        elif mode == "counter":
            fake = B.counter_prior(obs, seat, D, known=view.tracker.vector())
        elif mode == "shuffled":
            fake = pool[rng.integers(len(pool))]
        elif mode == "belief":
            kind_b, enc_b = bview.pending(obs, [], D, D)
            fake = None
            if kind_b == "choose":
                _, _, h = bm(to_torch(Flat.stack([enc_b]).padded()))
                fake = torch.sigmoid(bm.belief_logits(h))[0].numpy()
        else:
            fake = None
        if isinstance(pool, list) and len(pool) < 5000:
            pool.append(true)
        picks = []
        while True:
            kind, enc = view.pending(obs, picks, D, D, frame)
            if kind == "submit":
                return list(enc)
            if kind == "forced":
                picks.append(enc)
                continue
            b = Flat.stack([enc]).padded()
            a_true = int(model(to_torch(b))[0].argmax(-1))
            a = a_true
            if fake is not None:
                b["belief_input"] = fake[None].astype(np.float32)
                a = int(model(to_torch(b))[0].argmax(-1))
                stats[0] += 1
                stats[1] += a != a_true
            c = enc.choices[a]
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


def _scripted(name, i):
    if name.endswith(".pt"):  # a checkpoint, greedy
        from hand_scope.rl import model as M
        from hand_scope.rl.play import policy_agent
        agent = policy_agent(M.load(name))
        return lambda obs, g: agent(obs)
    from hand_scope.baselines import resolve
    factory, deck = resolve(name)
    agent = factory(deck, seed=2 * i + 1)
    return lambda obs, g: agent(obs)


def work(path, mode, idx, k):
    import os
    opp = os.environ.get("PROBE_OPP")
    import torch
    torch.set_num_threads(1)
    from hand_scope.rl import model as M
    rng = np.random.default_rng(k)
    normal, probed = M.load(path), M.load(path)
    pool, junk = [], [0, 0]
    for j in range(4):  # warm-up games outside the probe seeds: a pool of true facts
        _play(_agent(normal, "same", pool, None, rng, junk), _agent(normal, "same", None, None, rng, junk), 900_000 + 10 * k + j)
    pool = np.stack(pool)
    mean = pool.mean(0)
    stats, score = [0, 0], 0.0
    for i in idx:
        a = _agent(probed, mode, pool, mean, rng, stats)
        b = _agent(normal, "same", None, None, rng, junk) if not opp else _scripted(opp, i)
        seat = i % 2
        r = _play(a, b, 50_000 + i // 2) if seat == 0 else _play(b, a, 50_000 + i // 2)
        score += 0.5 if r == 2 else float(r == seat)
    return score, stats


if __name__ == "__main__":
    from hand_scope.stats import wilson
    path, n, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    modes = sys.argv[4:] or MODES
    with ProcessPoolExecutor(w) as ex:
        for mode in modes:
            res = list(ex.map(work, [path] * w, [mode] * w, [list(range(k, n, w)) for k in range(w)], range(w)))
            s = sum(r[0] for r in res)
            dec, changed = sum(r[1][0] for r in res), sum(r[1][1] for r in res)
            lo, hi = wilson(s / n, n)
            ch = f"  greedy move changed in {changed / dec:.2%} of {dec} choices" if dec else ""
            print(f"{mode:9} probed side wins {s / n:6.1%}  [{lo:.1%}, {hi:.1%}]  n={n}{ch}", flush=True)
