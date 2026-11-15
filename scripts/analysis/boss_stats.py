"""How heuristic_v5 uses Boss's Orders, in heuristic_v5 self-play: how often it gusts, whom, whether
the gusted Pokemon is knocked out that turn, and whether that KO ends the game.

    uv run python scripts/analysis/boss_stats.py GAMES WORKERS
"""
import collections
import sys
from concurrent.futures import ProcessPoolExecutor


def work(idx):
    from hand_scope.baselines import heuristic_v5 as H
    from hand_scope.engine import Game
    c = collections.Counter()
    for i in idx:
        agents = (H.heuristic_agent(H.DRAGAPULT_DECK, seed=2 * i), H.heuristic_agent(H.DRAGAPULT_DECK, seed=2 * i + 1))
        pending = None  # (booster, target serial, target id, turn)
        boss_next = {0: False, 1: False}
        benched_ex = collections.Counter()
        with Game(H.DRAGAPULT_DECK, H.DRAGAPULT_DECK, seed=80_000 + i) as g:
            while not g.done:
                obs, s = g.obs, g.obs["select"]
                me = obs["current"]["yourIndex"]
                if pending and obs["current"]["turn"] != pending[3]:
                    booster, serial, tid, _ = pending
                    vic = obs["current"]["players"][1 - booster]
                    alive = any(p and p.get("serial") == serial for z in ("active", "bench") for p in (vic.get(z) or []))
                    c[("ko" if not alive else "survived", tid)] += 1
                    pending = None
                choice = agents[g.to_move](obs)
                if s and s["type"] == H.SEL_MAIN and len(choice) == 1:
                    o = s["option"][choice[0]]
                    if o["type"] == H.OPT_PLAY:
                        cid = H._hand_ids(obs)[o["index"]]
                        if cid == H.BOSS_ORDERS:
                            c["boss_played"] += 1
                            boss_next[me] = True
                        if cid in (H.FEZANDIPITI_EX, H.MEOWTH_EX):
                            benched_ex[cid] += 1
                elif boss_next[me] and s and all(op.get("playerIndex") == 1 - me for op in s["option"]):
                    o = s["option"][choice[0]]
                    p = H._get_pokemon_at(obs["current"]["players"][1 - me], o.get("area"), o.get("index", 0))
                    if p:
                        c[("gust", p["id"])] += 1
                        pending = (me, p.get("serial"), p["id"], obs["current"]["turn"])
                    boss_next[me] = False
                g.select(choice)
            if pending:
                c[("ko_wins_game" if g.result == pending[0] else "game_ended_no_win", pending[2])] += 1
        c["games"] += 1
        for k, v in benched_ex.items():
            c[("played_ex", k)] += v
    return c


if __name__ == "__main__":
    n, w = int(sys.argv[1]), int(sys.argv[2])
    with ProcessPoolExecutor(w) as ex:
        total = sum(ex.map(work, [list(range(k, n, w)) for k in range(w)]), collections.Counter())
    names = {140: "Fezandipiti ex", 1071: "Meowth ex", 119: "Dreepy", 120: "Drakloak", 121: "Dragapult ex", 112: "Munkidori", 235: "Budew", 65: "Dunsparce", 66: "Dudunsparce"}
    g = total["games"]
    print(f"{g} games, Boss's Orders played {total['boss_played']} times ({total['boss_played'] / g:.2f}/game)")
    for k in sorted({k[1] for k in total if isinstance(k, tuple) and k[0] == "gust"}, key=lambda t: -total[("gust", t)]):
        gust, ko, wins = total[("gust", k)], total[("ko", k)] + total[("ko_wins_game", k)], total[("ko_wins_game", k)]
        print(f"  gusted {names.get(k, k):15} {gust:5d} ({gust / g:.3f}/game)  KO'd that turn {ko:5d}  of which the KO won the game {wins:4d}")
    for cid in (140, 1071):
        print(f"  {names[cid]} played from hand {total[('played_ex', cid)]} times ({total[('played_ex', cid)] / g:.2f}/game)")
