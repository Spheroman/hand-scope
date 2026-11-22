"""Probing classifiers: how much of the opponent's hidden hand and prizes can be read off each model's
hidden vector h (the global token's output, which feeds the value head)?

Positions come from seeded games between two arm 1 seeds, so every model is probed on the same
positions. Each model encodes them through its own SeatView (event history, counter, oracle as it
needs), and h is collected at every decision with more than one choice. A linear probe and a one-
hidden-layer MLP probe are fit from h to the 50 belief labels on 70% of the games and scored (BCE)
on the other 30% (split by game; the regularisation is chosen on a further 10% of games). On the same test positions: the card counter with and without memory, a constant
base-rate guess, and the models' own belief predictions (arm 2's head, arm 3's net).

    uv run python scripts/analysis/belief_probe.py GAMES WORKERS OUT.json RUN [RUN ...]
RUN is a results/ run name or a checkpoint path. The deck follows HAND_SCOPE_DECK.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

import os

# The two checkpoints whose games supply the positions (PROBE_PLAYERS="a.pt,b.pt" overrides).
PLAYERS = tuple(os.environ.get("PROBE_PLAYERS", "results/arm1-ptr-s0/final.pt,results/arm1-ptr-s1/final.pt").split(","))


@lru_cache(maxsize=32)
def _model(path):
    from hand_scope.rl import model as M
    return M.load(path)


def work(runs, games):
    import torch
    torch.set_num_threads(1)
    from hand_scope.decks import DECK as D
    from hand_scope.engine import Game
    from hand_scope.rl import belief as B
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    from hand_scope.rl.play import SeatView, policy_agent
    out = {"game": [], "y": [], "counter": [], "counter_hist": [], **{r: [] for r in runs}, **{r + ":own": [] for r in runs}}
    for gi in games:
        agents = (policy_agent(_model(PLAYERS[gi % 2])), policy_agent(_model(PLAYERS[1 - gi % 2])))
        obs_list = []
        with Game(D, D, seed=200_000 + gi) as g:
            while not g.done:
                obs_list.append((g.obs, g.to_move))
                g.select(agents[g.to_move](g.obs))
            frames = g.replay()
        tracker_views = [SeatView(_model(PLAYERS[0]), tracker=True), SeatView(_model(PLAYERS[0]), tracker=True)]
        keep = []
        for k, (o, s) in enumerate(obs_list):
            tracker_views[s].observe(o)
            if len(o["select"]["option"]) > 1:
                keep.append(k)
                out["game"].append(gi)
                out["y"].append(B.labels(frames[k], s))
                p, q = tracker_views[s].priors(o, D)
                out["counter"].append(p)
                out["counter_hist"].append(q)
        for run in runs:
            m = _model(run if run.endswith(".pt") else f"results/{run}/final.pt")
            views, encs = [SeatView(m), SeatView(m)], []
            for k, (o, s) in enumerate(obs_list):
                views[s].observe(o)
                if k in keep:
                    kind, enc = views[s].pending(o, [], D, D, frames[k])
                    assert kind == "choose"
                    encs.append(enc)
            with torch.no_grad():
                for st in range(0, len(encs), 256):
                    b = to_torch(Flat.stack(encs[st:st + 256]).padded())
                    _, _, h = m(b)
                    out[run].append(h.float().numpy())
                    if m.cfg.belief in ("aux", "net"):
                        out[run + ":own"].append(torch.sigmoid(m.belief_logits(h)).float().numpy())
    res = {k: (np.concatenate(v) if k in runs or k.endswith(":own") else np.array(v)) for k, v in out.items() if len(v)}
    return res


def bce(p, y, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_probe(x, y, games, test, hidden):
    """Fit on the training games, choose the regularisation on validation games (game id % 10 == 6),
    score on the test games. Linear: L2-regularised logistic regression, full-batch L-BFGS. MLP: one
    hidden layer with dropout, Adam, early stopping."""
    import torch
    torch.manual_seed(0)
    val = (games % 10 == 6) & ~test
    fit = ~test & ~val
    mu, sd = x[fit].mean(0), x[fit].std(0) + 1e-6
    X = torch.tensor((x - mu) / sd, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.float32)
    F, V, T = (torch.tensor(m) for m in (fit, val, test))
    loss = torch.nn.functional.binary_cross_entropy_with_logits
    d = X.shape[1]
    best = (9.0, None)
    if not hidden:
        for lam in (1e-5, 1e-4, 1e-3, 1e-2):
            net = torch.nn.Linear(d, Y.shape[1])
            opt = torch.optim.LBFGS(net.parameters(), lr=1, max_iter=500, history_size=20, line_search_fn="strong_wolfe")
            def closure():
                opt.zero_grad()
                l = loss(net(X[F]), Y[F]) + lam * net.weight.pow(2).sum()
                l.backward()
                return l
            opt.step(closure)
            with torch.no_grad():
                v = loss(net(X[V]), Y[V]).item()
                if v < best[0]:
                    best = (v, loss(net(X[T]), Y[T]).item())
        return best[1]
    net = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(hidden, Y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    idx = torch.nonzero(F).squeeze(1)
    bad = 0
    for epoch in range(300):
        net.train()
        perm = idx[torch.randperm(len(idx))]
        for st in range(0, len(perm), 512):
            i = perm[st:st + 512]
            l = loss(net(X[i]), Y[i])
            opt.zero_grad(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = loss(net(X[V]), Y[V]).item()
            if v < best[0] - 1e-4:
                best, bad = (v, loss(net(X[T]), Y[T]).item()), 0
            else:
                bad += 1
                if bad >= 15:
                    break
    return best[1]


if __name__ == "__main__":
    n, w, dst, runs = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4:]
    with ProcessPoolExecutor(w) as ex:
        parts = list(ex.map(work, [runs] * w, [list(range(k, n, w)) for k in range(w)]))
    data = {k: np.concatenate([p[k] for p in parts if k in p]) for k in parts[0]}
    test = data["game"] % 10 >= 7  # games ending in 7, 8, 9: 30% held out, split by game
    y = data["y"].astype(np.float32)
    ytr, yte = y[~test], y[test]
    rows = {"positions": int(len(y)), "test_positions": int(test.sum()),
            "base_rate": bce(np.broadcast_to(ytr.mean(0), yte.shape), yte),
            "counter": bce(data["counter"][test], yte), "counter_hist": bce(data["counter_hist"][test], yte)}
    for run in runs:
        h = data[run]
        rows[run] = {"linear": fit_probe(h, y, data["game"], test, 0), "mlp": fit_probe(h, y, data["game"], test, 256)}
        if run + ":own" in data:
            rows[run]["own_prediction"] = bce(data[run + ":own"][test], yte)
        print(run, rows[run], flush=True)
    json.dump(rows, open(dst, "w"), indent=1)
    print(json.dumps({k: v for k, v in rows.items() if not isinstance(v, dict)}))
