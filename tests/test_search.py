import random

import pytest

from hand_scope.agents import random_agent
from hand_scope.baselines import resolve
from hand_scope.decks import DRAGAPULT_DECK
from hand_scope.engine import Game, Search, supports_seed

COIN = 22  # log entry type of a coin flip


def _ids(cards):
    return [c["id"] for c in cards or () if c]


def _truth(frame, seat):
    """The real hidden zones of `frame`, as `Search.begin` arguments for `seat`."""
    me, opp = frame["current"]["players"][seat], frame["current"]["players"][1 - seat]
    return dict(my_deck=_ids(me["deck"]), my_prize=_ids(me["prize"]), opp_deck=_ids(opp["deck"]),
                opp_prize=_ids(opp["prize"]), opp_hand=_ids(opp["hand"]),
                opp_active=_ids(opp.get("active")) if (opp.get("active") or [None])[0] is None else [])


def _strip(x):
    """Drop card `serial`s: the search numbers the cards it deals into hidden zones afresh."""
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k != "serial"}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _public(obs):
    """What must match between a real and a searched observation: the prompt and the board
    (card serials aside)."""
    cur = obs["current"]
    players = [{k: p.get(k) for k in ("handCount", "deckCount", "active", "bench", "discard")} for p in cur["players"]]
    me = cur["yourIndex"]
    players[me]["hand"] = cur["players"][me].get("hand")
    return _strip({"turn": cur["turn"], "yourIndex": me, "result": cur["result"], "players": players,
                   "select": obs["select"]})


def _subsequence(short, long):
    it = iter(long)
    return all(x in it for x in short)


def _shuffled(before, after):
    """Did either deck get shuffled (or take cards back) between two frames? Draws and searches
    only remove cards, which keeps the rest in order."""
    return any(not _subsequence(_ids(b["deck"]), _ids(a["deck"]))
               for a, b in zip(before["current"]["players"], after["current"]["players"]))


def test_search_from_the_true_state_replays_the_game():
    if not supports_seed():
        pytest.skip("needs the source-built engine")
    factory, deck = resolve("heuristic_v5")
    checked = 0
    for game in range(6):
        agents = (factory(deck, seed=2 * game), factory(deck, seed=2 * game + 1))
        trace = []  # (obs, search_input, frame, choice)
        with Game(deck, deck, seed=5000 + game) as g:
            while not g.done:
                choice = agents[g.to_move](g.obs)
                trace.append((g.obs, g.search_input, g.current_frame(), choice))
                g.select(choice)
        with Search() as s:
            for k in range(2, len(trace) - 20, 10):
                obs, inp, frame, _ = trace[k]
                if obs["current"]["turn"] == 0:
                    continue
                sid, sobs = s.begin(inp, **_truth(frame, obs["current"]["yourIndex"]))
                assert _public(sobs) == _public(obs)
                for j in range(k, min(k + 20, len(trace) - 1)):
                    if any(e["type"] == COIN for e in trace[j + 1][0].get("logs") or ()) or _shuffled(trace[j][2], trace[j + 1][2]):
                        break  # the search flips its own coins and shuffles with its own RNG from here on
                    sid, sobs = s.step(sid, trace[j][3])
                    assert _public(sobs) == _public(trace[j + 1][0]), (game, k, j)
                    checked += 1
                s.clear()
    assert checked > 100


def test_search_runs_from_guessed_worlds():
    rng = random.Random(0)
    agent = random_agent(seed=1)
    with Game(DRAGAPULT_DECK, DRAGAPULT_DECK) as g, Search() as s:
        steps = 0
        while not g.done:
            obs, inp, frame = g.obs, g.search_input, g.current_frame()
            if obs["current"]["turn"] > 0 and rng.random() < 0.2:
                truth = _truth(frame, obs["current"]["yourIndex"])
                # A wrong but consistent guess: deal the opponent's hidden cards out at random.
                pool = truth["opp_deck"] + truth["opp_prize"] + truth["opp_hand"]
                rng.shuffle(pool)
                h, p = len(truth["opp_hand"]), len(truth["opp_prize"])
                guess = dict(truth, opp_hand=pool[:h], opp_prize=pool[h:h + p], opp_deck=pool[h + p:])
                mine = truth["my_deck"] + truth["my_prize"]
                rng.shuffle(mine)
                guess.update(my_prize=mine[:len(truth["my_prize"])], my_deck=mine[len(truth["my_prize"]):])
                sid, sobs = s.begin(inp, **guess)
                assert sobs["current"]["players"][sobs["current"]["yourIndex"]]["hand"] == obs["current"]["players"][obs["current"]["yourIndex"]]["hand"]
                for _ in range(30):
                    if sobs["current"]["result"] >= 0:
                        break
                    sid, sobs = s.step(sid, agent(sobs))
                    steps += 1
                s.clear()
            g.select(agent(obs))
    assert steps > 50
