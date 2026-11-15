"""Which moves does arm 3's belief input change, and what are they worth?

For each seeded self-play game of a `--belief net` checkpoint (both seats the same greedy
agent), every decision is also decided with the belief input replaced by the belief net's
average prediction. Where the two selections differ, the game is replayed to that decision
(same seed, same earlier choices) and both selections are played out to the end with the
unchanged agent on both seats. The outcome difference is the decision's actual value; the
critic's estimate at the decider's next turn is its "perceived" value.

    uv run python scripts/analysis/branch.py results/arm3-s0/final.pt 1000 16 out.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for probe.py


class Agent:
    def __init__(self, model, mean_p):
        import probe as P
        from hand_scope.rl.play import SeatView
        self.m, self.mean, self.real, self.stub = model, mean_p, model.belief_net, P.Stub()
        self.view = SeatView(model)
        self.record = None

    def observe(self, obs):
        self.view.observe(obs)

    def choose(self, obs, constant=False):
        import torch
        from hand_scope.decks import DRAGAPULT_DECK as D
        from hand_scope.rl.features import Flat
        from hand_scope.rl.model import to_torch
        picks, v0 = [], None
        with torch.no_grad():
            while True:
                kind, enc = self.view.pending(obs, picks, D, D)
                if kind == "submit":
                    return list(enc), v0
                if kind == "forced":
                    picks.append(enc)
                    continue
                if constant:
                    self.stub.p = self.mean
                    self.m.belief_net = self.stub
                logits, v, _ = self.m(to_torch(Flat.stack([enc]).padded()))
                self.m.belief_net = self.real
                if self.record is not None and not constant:
                    self.record.append(torch.sigmoid(self.m._belief_logits[0]).numpy().copy())
                if v0 is None:
                    v0 = float(v[0])
                c = enc.choices[int(logits.argmax(-1))]
                if c < 0:
                    return picks, v0
                picks.append(c)


def _score(result, seat):
    return 0.5 if result == 2 else float(result == seat)


def _label(frame, sel):
    from hand_scope.replay import _Names, describe_option
    name = _Names([frame])
    opts = frame["select"]["option"]
    return "; ".join(describe_option(frame, opts[c], name) for c in sel) if sel else "Choose nothing"


def _branch(model, mean, seed, sels, k, sel_k):
    from hand_scope.decks import DRAGAPULT_DECK as D
    from hand_scope.engine import Game
    agents = [Agent(model, mean), Agent(model, mean)]
    with Game(D, D, seed=seed) as g:
        for i in range(k):
            agents[g.to_move].observe(g.obs)
            g.select(sels[i])
        s0 = g.to_move
        agents[s0].observe(g.obs)
        g.select(sel_k)
        v_next = None
        while not g.done:
            s = g.to_move
            agents[s].observe(g.obs)
            sel, v = agents[s].choose(g.obs)
            if s == s0 and v_next is None:
                v_next = v
            g.select(sel)
        return _score(g.result, s0), v_next


def work(path, seeds):
    import torch
    torch.set_num_threads(1)
    from hand_scope.decks import DRAGAPULT_DECK as D
    from hand_scope.engine import Game
    from hand_scope.replay import _prompt
    import probe as P
    from hand_scope.rl import model as M
    model = M.load(path)
    # The belief net's average prediction, from warm-up games outside the probe seeds.
    rec = []
    for k in range(3):
        a, b = Agent(model, None), Agent(model, None)
        a.record = rec
        with Game(D, D, seed=800_000 + seeds[0] * 10 + k) as g:
            while not g.done:
                ag = (a, b)[g.to_move]
                ag.observe(g.obs)
                g.select(ag.choose(g.obs)[0])
    mean = np.stack(rec).mean(0)
    out, mismatches, decisions = [], 0, 0
    for seed in seeds:
        agents = [Agent(model, mean), Agent(model, mean)]
        sels, changed = [], []
        with Game(D, D, seed=seed) as g:
            while not g.done:
                s, obs = g.to_move, g.obs
                agents[s].observe(obs)
                real, _ = agents[s].choose(obs)
                alt, _ = agents[s].choose(obs, constant=True)
                decisions += 1
                if real != alt:
                    f = g.current_frame()
                    changed.append((len(sels), s, f["current"]["turn"], _prompt(f["select"]["context"]),
                                    _label(f, real), _label(f, alt), real, alt))
                g.select(real)
                sels.append(real)
            base = g.result
        for k, s, turn, prompt, lr, la, real, alt in changed:
            r_real, v_real = _branch(model, mean, seed, sels, k, real)
            r_alt, v_alt = _branch(model, mean, seed, sels, k, alt)
            mismatches += r_real != _score(base, s)  # replaying the real move must reproduce the game
            out.append(dict(seed=seed, k=k, turn=turn, prompt=prompt, real=lr, alt=la,
                            win_real=r_real, win_alt=r_alt, v_real=v_real, v_alt=v_alt))
    return out, mismatches, decisions


if __name__ == "__main__":
    path, n, w, dst = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    seeds = [70_000 + i for i in range(n)]
    with ProcessPoolExecutor(w) as ex:
        res = list(ex.map(work, [path] * w, [seeds[k::w] for k in range(w)]))
    rows = [r for o, _, _ in res for r in o]
    mism, dec = sum(m for _, m, _ in res), sum(d for _, _, d in res)
    json.dump(rows, open(dst, "w"))
    print(f"{n} games, {dec} decisions, {len(rows)} changed by the belief input ({len(rows) / dec:.2%}); "
          f"replay mismatches {mism}")
