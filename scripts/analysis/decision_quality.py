"""How much does each guess about the opponent's hidden cards cost the lookahead, decision by decision?

Positions: main-phase decisions (two or more options) from seeded games of a model against itself,
every EVERY-th one. At each, for the policy's top-3 options:
  truth    each option's value from NQ rollouts in the real world (the opponent's real hand and
           prizes; decks shuffled, every option on the same random draws), an independent sample
  per guess mode (true / uniform / counter / belief):
    many   the option the search picks from NQ guessed worlds (its best mean): what the guess is
           worth without sampling noise
    k4     the option the gated K=4 search picks (as `search_eval.py` plays), REPEATS times
Regret = truth value of the best option - truth value of the one picked (value-head units, a
win is +1, a loss -1). The policy's own move (the top option) is scored the same way.
The gap between "true" and the other modes is the value of the information at that decision.

    uv run python scripts/analysis/decision_quality.py MODEL.pt BELIEF_MODEL.pt GAMES EVERY WORKERS OUT.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

MODES = ("true", "uniform", "counter", "belief")
NQ, REPEATS, TOP = 48, 3, 3


def work(model, belief_model, games, every):
    import torch
    torch.set_num_threads(1)
    from hand_scope.decks import DRAGAPULT_DECK as D
    from hand_scope.engine import Game
    from hand_scope.rl import model as M
    from hand_scope.rl.search import SearchAgent
    m, bm = M.load(model), M.load(belief_model)
    rows = []
    for gi in games:
        seat_agents = []
        for seat in range(2):
            a = {"truth": SearchAgent(m, mode="true", k=NQ, seed=10_000 + gi * 2 + seat, coins=True, top=TOP)}
            for mode in MODES:
                a[mode] = SearchAgent(m, mode=mode, k=4, seed=gi * 2 + seat, coins=True, top=TOP, gate=2.0,
                                      belief_model=bm if mode == "belief" else None)
            seat_agents.append(a)
        k = 0
        with Game(D, D, seed=80_000 + gi) as g:
            while not g.done:
                obs, seat = g.obs, g.to_move
                agents = seat_agents[seat]
                for a in agents.values():
                    a.observe(obs)
                plain = agents["truth"]
                if plain.searchable(obs):
                    k += 1
                    opts = plain.candidates(obs)
                    if k % every == 0 and len(opts) >= 2:
                        try:
                            rows.append(_position(g, agents, opts, gi))
                        except Exception as e:  # a world the engine rejects: skip the position
                            rows.append({"game": gi, "error": repr(e)})
                g.select(plain.net.choose(obs))  # both seats play the plain greedy policy
        for a in seat_agents:
            for x in a.values():
                x.close()
    return rows


def _position(g, agents, opts, gi):
    out = agents["truth"].option_scores(g, opts, k=NQ)
    q = out[1].mean(0)
    row = {"game": gi, "turn": g.obs["current"]["turn"], "n_options": len(g.obs["select"]["option"]),
           "q": q.tolist(), "policy": 0}
    for mode in MODES:
        a = agents[mode]
        many = a.option_scores(g, opts, k=NQ)
        k4 = []
        for _ in range(REPEATS):
            s = a.option_scores(g, opts)[1]
            k4.append(a._pick(s))
        row[mode] = {"many": int(np.argmax(many[1].mean(0))), "k4": k4}
    return row


def summarize(rows):
    rows = [r for r in rows if "q" in r]
    q = [np.array(r["q"]) for r in rows]
    best = np.array([x.max() for x in q])
    reg = lambda pick: float(np.mean([best[i] - q[i][p] for i, p in enumerate(pick)]))
    acc = lambda pick: float(np.mean([q[i][p] >= best[i] - 1e-9 for i, p in enumerate(pick)]))
    out = {"positions": len(rows), "policy": {"regret": reg([0] * len(rows)), "best": acc([0] * len(rows))}}
    for mode in MODES:
        many = [r[mode]["many"] for r in rows]
        k4 = [r[mode]["k4"] for r in rows]
        out[mode] = {"many_regret": reg(many), "many_best": acc(many),
                     "k4_regret": float(np.mean([reg([k[j] for k in k4]) for j in range(REPEATS)])),
                     "k4_best": float(np.mean([acc([k[j] for k in k4]) for j in range(REPEATS)])),
                     "many_differs_from_true": float(np.mean([r[mode]["many"] != r["true"]["many"] for r in rows]))}
    # where the information matters: positions whose true-world best differs from uniform's
    gap = [best[i] - q[i][r["uniform"]["many"]] - (best[i] - q[i][r["true"]["many"]]) for i, r in enumerate(rows)]
    out["info_gap_uniform_minus_true"] = {"mean": float(np.mean(gap)), "se": float(np.std(gap) / np.sqrt(len(gap))),
                                          "share_positive": float(np.mean(np.array(gap) > 1e-9)),
                                          "share_negative": float(np.mean(np.array(gap) < -1e-9))}
    return out


if __name__ == "__main__":
    model, belief_model, n, every, w, dst = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    with ProcessPoolExecutor(w) as ex:
        parts = list(ex.map(work, [model] * w, [belief_model] * w, [list(range(j, n, w)) for j in range(w)], [every] * w))
    rows = [r for p in parts for r in p]
    summary = summarize(rows)
    json.dump({"summary": summary, "rows": rows}, open(dst, "w"))
    print(json.dumps(summary, indent=1))
