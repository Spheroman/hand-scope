import random
import sys
from pathlib import Path

import pytest

from hand_scope.baselines import heuristic_absol as H
from hand_scope.baselines import resolve
from hand_scope.decks import ABSOL_DECK
from hand_scope.engine import Game

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))


def mon(cid, serial, hp, max_hp, energies=(), player=0):
    return {"id": cid, "serial": serial, "playerIndex": player, "hp": hp, "maxHp": max_hp, "appearThisTurn": False,
            "energies": list(energies), "energyCards": [], "tools": [], "preEvolution": []}


def player(active, bench=(), hand=(), prizes=6):
    return {"active": [active], "bench": list(bench), "benchMax": 5, "deckCount": 30, "discard": [],
            "prize": [None] * prizes, "handCount": len(hand), "hand": [{"id": c, "serial": 200 + i} for i, c in enumerate(hand)],
            "confused": False}


def obs(me, opp, select, turn=6, looking=None):
    cur = {"turn": turn, "yourIndex": 0, "firstPlayer": 1, "supporterPlayed": False, "energyAttached": True,
           "retreated": False, "result": -1, "round": 1, "stadium": [], "looking": looking, "players": [me, opp]}
    base = {"minCount": 1, "maxCount": 1, "context": 0, "deck": None, "contextCard": None, "effect": None}
    return {"select": {**base, **select}, "logs": [], "current": cur}


def test_registered():
    factory, deck = resolve("heuristic_absol")
    assert factory is H.heuristic_agent and deck == ABSOL_DECK and len(deck) == 60


@pytest.mark.parametrize("opponent", ["random_absol", "eager", "heuristic_absol"])
def test_plays_legal_games(opponent):
    """Full games, both seats: any selection the engine rejects raises EngineError."""
    for i in range(12):
        if opponent == "eager":
            import mirror_candidates
            other = mirror_candidates.make_agent("eager", ABSOL_DECK, random.Random(i))
        else:
            other = resolve(opponent)[0](ABSOL_DECK, seed=100 + i)
        agents = [H.heuristic_agent(ABSOL_DECK, seed=i), other]
        if i % 2:
            agents.reverse()
        with Game(ABSOL_DECK, ABSOL_DECK) as g:
            steps = 0
            while not g.done:
                g.select(agents[g.to_move](g.obs))
                steps += 1
                assert steps < 20000
            assert g.result in (0, 1, 2)


def test_attack_math():
    opp = player(mon(H.MEGA_ABSOL, 50, 280, 280, [7, 7, 7], 1))
    absol = opp["active"][0]
    assert H.attack_damage(H.EAR_FORCE, H.MEGA_AUDINO, absol, opp) == 260
    assert H.attack_damage(H.CLAW, H.MEGA_ABSOL, mon(H.MUNKIDORI, 51, 110, 110), opp) == 400  # Weakness
    assert H.attack_damage(H.MIND_BEND, H.MUNKIDORI, mon(H.OGERPON, 52, 210, 210), opp) == 0  # Cornerstone Stance
    assert H.attack_damage(H.TERMINAL_PERIOD, H.MEGA_ABSOL, mon(H.MEGA_AUDINO, 53, 210, 270), opp) == 210
    assert H.attack_damage(H.TERMINAL_PERIOD, H.MEGA_ABSOL, mon(H.MEGA_AUDINO, 53, 200, 270), opp) == 0
    # Claw of Darkness leaves 80 HP on a fresh Mega Absol ex: three Munkidori loads finish it, two do not.
    me_absol = mon(H.MEGA_ABSOL, 1, 280, 280, [7, 7, 7])
    assert H.strike(me_absol, absol, [], [3, 3, 2], opp, 6)["attack"] == H.CLAW
    assert not H.strike(me_absol, absol, [], [3, 2], opp, 6)["ko"]
    # exactly six counters from two Munkidori: Terminal Period instead
    assert H.strike(me_absol, absol, [], [3, 3], opp, 6)["attack"] == H.TERMINAL_PERIOD


def test_terminal_period_line():
    """Target on 3 counters, 3 of ours to move: Munkidori makes it exactly 6, then Terminal Period."""
    me = player(mon(H.MEGA_ABSOL, 1, 250, 280, [7, 7]), [mon(H.MUNKIDORI, 2, 110, 110, [7])])
    opp = player(mon(H.MEGA_AUDINO, 50, 240, 270, [7], 1), [mon(H.MUNKIDORI, 51, 110, 110, player=1)])
    agent = H.heuristic_agent(ABSOL_DECK, seed=0)
    main = [{"type": 10, "area": 5, "index": 0}, {"type": 13, "attackId": H.TERMINAL_PERIOD}, {"type": 14}]
    assert agent(obs(me, opp, {"type": 0, "option": main})) == [0]
    src = {"type": 1, "context": H.CTX_REMOVE_COUNTER, "option": [{"type": 3, "area": 4, "index": 0, "playerIndex": 0}]}
    assert agent(obs(me, opp, src)) == [0]
    count = {"type": 8, "context": H.CTX_REMOVE_COUNTER_COUNT, "option": [{"type": 0, "number": n} for n in (1, 2, 3)]}
    assert agent(obs(me, opp, count)) == [2]
    target = {"type": 1, "context": H.CTX_DAMAGE_COUNTER, "option": [
        {"type": 3, "area": 5, "index": 0, "playerIndex": 1}, {"type": 3, "area": 4, "index": 0, "playerIndex": 1}]}
    assert agent(obs(me, opp, target)) == [1]
    me["active"][0]["hp"], opp["active"][0]["hp"] = 280, 210  # the move happened: exactly 6 counters
    assert agent(obs(me, opp, {"type": 0, "option": main[1:]})) == [0]
    # one counter too many and Terminal Period does nothing: no attack
    opp["active"][0]["hp"] = 200
    assert agent(obs(me, opp, {"type": 0, "option": main[1:]})) == [1]


def test_boss_for_a_knock_out():
    """Claw of Darkness cannot take the fresh Active but takes the Benched Latias ex (Weakness)."""
    me = player(mon(H.MEGA_ABSOL, 1, 280, 280, [7, 7, 7]), [mon(H.MUNKIDORI, 2, 110, 110, [7])], hand=[H.BOSS, H.PETREL])
    opp = player(mon(H.MEGA_AUDINO, 50, 270, 270, [7], 1), [mon(H.LATIAS, 51, 210, 210, player=1)])
    agent = H.heuristic_agent(ABSOL_DECK, seed=0)
    main = [{"type": 7, "index": 0}, {"type": 7, "index": 1}, {"type": 13, "attackId": H.CLAW}, {"type": 14}]
    assert agent(obs(me, opp, {"type": 0, "option": main})) == [0]
    gust = {"type": 1, "context": H.CTX_SWITCH, "effect": {"id": H.BOSS},
            "option": [{"type": 3, "area": 5, "index": 0, "playerIndex": 1}]}
    assert agent(obs(me, opp, gust)) == [0]
    # without a Knock Out behind it the gust stays in hand and Petrel is the Supporter
    opp["bench"] = [mon(H.MEGA_ABSOL, 52, 280, 280, player=1)]
    assert agent(obs(me, opp, {"type": 0, "option": main})) == [1]


def test_claw_discards_the_best_card():
    me = player(mon(H.MEGA_ABSOL, 1, 280, 280, [7, 7, 7]))
    opp = player(mon(H.MEGA_ABSOL, 50, 80, 280, [7, 7, 7], 1), [mon(H.MEGA_AUDINO, 51, 270, 270, player=1)])
    looking = [{"id": c, "serial": 300 + i, "playerIndex": 1}
               for i, c in enumerate([H.WATCHTOWER, H.POKEGEAR, H.JUMBO_ICE_CREAM, H.DARKNESS, H.ENERGY_SWITCH])]
    pick = {"type": 1, "context": H.CTX_DISCARD, "effect": {"id": H.MEGA_ABSOL},
            "option": [{"type": 3, "area": 12, "index": i, "playerIndex": 1} for i in range(len(looking))]}
    agent = H.heuristic_agent(ABSOL_DECK, seed=0)
    # their damaged Active holds three Energy: the Jumbo Ice Cream would undo the attack
    assert agent(obs(me, opp, pick, looking=looking)) == [2]
    looking[2]["id"] = H.LILLIE  # their only Supporter
    assert agent(obs(me, opp, pick, looking=looking)) == [2]
