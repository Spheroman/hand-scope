import collections

import pytest

from hand_scope import EngineError, Game
from hand_scope.agents import random_agent
from hand_scope.decks import SAMPLE_DECK
from hand_scope.play import play_game


def test_random_games_finish():
    agents = (random_agent(SAMPLE_DECK, seed=0), random_agent(SAMPLE_DECK, seed=1))
    results = collections.Counter(play_game(agents, (SAMPLE_DECK, SAMPLE_DECK)) for _ in range(50))
    assert sum(results.values()) == 50
    assert set(results) <= {0, 1, 2}


def test_interleaved_games_are_independent():
    agent = random_agent(SAMPLE_DECK, seed=0)
    games = [Game(SAMPLE_DECK, SAMPLE_DECK) for _ in range(4)]
    while not all(g.done for g in games):
        for g in games:
            if not g.done:
                g.select(agent(g.obs))
    assert all(g.result in (0, 1, 2) for g in games)
    for g in games:
        g.close()


def test_opponent_hand_hidden_but_in_replay():
    agent = random_agent(SAMPLE_DECK, seed=0)
    with Game(SAMPLE_DECK, SAMPLE_DECK) as g:
        for _ in range(20):
            if g.done:
                break
            g.select(agent(g.obs))
        me = g.to_move
        assert g.obs["current"]["players"][1 - me]["hand"] is None
        frame = g.replay()[-1]["current"]["players"]
        assert frame[0]["hand"] is not None and frame[1]["hand"] is not None


def test_coexists_with_kaggle_env():
    from kaggle_environments import make

    make("cabt", configuration={"bo": 1}).run(["random", "random"])
    assert play_game((random_agent(SAMPLE_DECK, seed=0), random_agent(SAMPLE_DECK, seed=1)), (SAMPLE_DECK, SAMPLE_DECK)) in (0, 1, 2)


def test_bad_deck_rejected():
    with pytest.raises(ValueError):
        Game(SAMPLE_DECK[:59], SAMPLE_DECK)
    with pytest.raises(EngineError):
        Game([99999] * 60, SAMPLE_DECK)
