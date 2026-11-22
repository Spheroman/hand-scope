"""A SearchAgent (rl/search.py) against a plain greedy policy, over seeded, seat-alternated games
(game i: seed 70_000 + i // 2, the search agent in seat i % 2). The deck follows HAND_SCOPE_DECK.
OUT also gets the per-game scores (for paired comparisons between runs on the same games).

    uv run python scripts/analysis/search_eval.py MODEL.pt OPPONENT.pt MODE K GAMES WORKERS [BELIEF_MODEL.pt]

With SEARCH_LO / SEARCH_HI / SEARCH_OUT in the environment it plays only games [LO, HI) and writes
{"score", "games", "stats"} to OUT (one slice of a Slurm job array; see aggregate below).
SEARCH_DEVICE (default cpu) is where the search agent's batched forwards run. SEARCH_COINS=1,
SEARCH_TOP=n and SEARCH_GATE=z turn on common coins, the top-n candidates and the policy gate;
SEARCH_REPLY=m the two-ply search over the opponent's m best replies; SEARCH_PROMPTS=single also
searches single-pick prompts (new Active, switch-ins, targets).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor


def work(model, opponent, mode, k, idx, belief_model):
    import torch
    torch.set_num_threads(1)
    from hand_scope.decks import DECK as D
    from hand_scope.engine import Game
    from hand_scope.rl import model as M
    from hand_scope.rl.play import policy_agent
    from hand_scope.rl.search import SearchAgent
    m, o = M.load(model), M.load(opponent)  # the agent moves m to SEARCH_DEVICE; o stays on the CPU
    bm = M.load(belief_model) if belief_model else None
    score, stats, t0, per_game = 0.0, [0, 0, 0, 0, 0], time.time(), {}
    for i in idx:
        env = os.environ.get
        agent = SearchAgent(m, mode=mode, k=k, seed=i, belief_model=bm, device=env("SEARCH_DEVICE", "cpu"),
                            coins=env("SEARCH_COINS") == "1", top=int(env("SEARCH_TOP")) if env("SEARCH_TOP") else None,
                            gate=float(env("SEARCH_GATE")) if env("SEARCH_GATE") else None,
                            reply=int(env("SEARCH_REPLY")) if env("SEARCH_REPLY") else None,
                            prompts=env("SEARCH_PROMPTS", "main"))
        plain = policy_agent(o)
        seat = i % 2
        with Game(D, D, seed=70_000 + i // 2) as g:
            while not g.done:
                g.select(agent.act(g) if g.to_move == seat else plain(g.obs))
            r = g.result
        per_game[i] = 0.5 if r == 2 else float(r == seat)
        score += per_game[i]
        stats[0] += agent.searched; stats[1] += agent.decisions; stats[2] += agent.failed; stats[3] += agent.rollout_steps; stats[4] += agent.kept
        agent.close()
    return score, stats, time.time() - t0, per_game


if __name__ == "__main__":
    from hand_scope.stats import wilson
    model, opponent, mode, k, n, w = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    belief_model = sys.argv[7] if len(sys.argv) > 7 else None
    t = time.time()
    lo_g, hi_g = int(os.environ.get("SEARCH_LO", 0)), int(os.environ.get("SEARCH_HI", n))
    games = list(range(lo_g, hi_g))
    with ProcessPoolExecutor(w) as ex:
        res = list(ex.map(work, [model] * w, [opponent] * w, [mode] * w, [k] * w, [games[j::w] for j in range(w)], [belief_model] * w))
    n = len(games)
    if os.environ.get("SEARCH_OUT"):
        json.dump({"score": sum(r[0] for r in res), "games": n,
                   "stats": [sum(r[1][j] for r in res) for j in range(5)],
                   "per_game": {str(i): v for r in res for i, v in r[3].items()}}, open(os.environ["SEARCH_OUT"], "w"))
    s = sum(r[0] for r in res)
    st = [sum(r[1][j] for r in res) for j in range(5)]
    lo, hi = wilson(s / n, n)
    print(f"{model} search[{mode}, K={k}] vs {opponent}: {s / n:.1%} [{lo:.1%}, {hi:.1%}] n={n}  "
          f"searched {st[0]} of {st[1]} decisions, gate kept the policy's move {st[4]}, {st[2]} fell back, {st[3] / max(st[0], 1):.0f} rollout steps per search; "
          f"{sum(r[2] for r in res) / n:.1f} s per game-worker, wall {time.time() - t:.0f} s", flush=True)
