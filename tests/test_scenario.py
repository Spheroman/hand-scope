
import pytest

from hand_scope.agents import random_agent
from hand_scope.baselines import resolve

from hand_scope.scenario import (
    record_game,
    available_turns,
    extract_scenario,
    save_data,
    load_data,
    public_state,
    restore_scenario,
    play_scenario
)


# ==================================================
# Shared test data
# ==================================================

@pytest.fixture(scope="module")
def record():

    factory, deck = resolve("heuristic_v5")

    agents = [
        factory(deck, seed=123),
        factory(deck, seed=456)
    ]

    data = record_game(agents, [deck, deck])

    save_data(
        data,
        "scenarios/games/test_game.json"
    )

    return data


@pytest.fixture(scope="module")
def scenario(record):

    turns = available_turns(record)

    assert turns, "No valid turns found"

    # Prefer turn 5; otherwise use the middle turn.
    turn = 5 if 5 in turns else turns[len(turns) // 2]

    data = extract_scenario(record, turn)

    save_data(
        data,
        "scenarios/positions/test_scenario.json"
    )

    return data


# ==================================================
# 1. Game recording
# ==================================================

def test_record_game(record):

    assert len(record["decks"]) == 2
    assert len(record["decisions"]) > 0
    assert record["result"] in (0, 1, 2)

    for d in record["decisions"]:

        assert d["seat"] in (0, 1)

        assert d["seat"] == (
            d["observation"]["current"]["yourIndex"]
        )

        assert d["turn"] == (
            d["observation"]["current"]["turn"]
        )

        assert d["search_input"]

    print(
        "\nRecorded decisions:",
        len(record["decisions"])
    )


# ==================================================
# 2. Scenario extraction
# ==================================================

def test_extract_scenario(record, scenario):

    i = scenario["decision_index"]
    original = record["decisions"][i]
    current = scenario["current"]

    assert scenario["turn"] == original["turn"]
    assert current["seat"] == original["seat"]

    assert current["observation"] == (
        original["observation"]
    )

    assert current["frame"] == original["frame"]

    assert current["search_input"] == (
        original["search_input"]
    )

    assert scenario["turn"] > 0

    print("\nExtracted turn:", scenario["turn"])


# ==================================================
# 3. Observation history
# ==================================================

def test_history(record, scenario):

    i = scenario["decision_index"]

    expected = [[], []]

    for d in record["decisions"][:i]:
        expected[d["seat"]].append(d["observation"])

    assert scenario["history"] == expected

    for seat in range(2):

        for obs in scenario["history"][seat]:
            assert obs["current"]["yourIndex"] == seat

    assert sum(
        len(h) for h in scenario["history"]
    ) == i

    print(
        "\nHistory lengths:",
        [len(h) for h in scenario["history"]]
    )


# ==================================================
# 4. Serialization
# ==================================================

def test_serialization(scenario, tmp_path):

    path = tmp_path / "scenario.json"

    save_data(scenario, path)
    restored = load_data(path)

    assert restored == scenario


# ==================================================
# 5. State restoration
# ==================================================

def test_restoration(scenario):

    original = scenario["current"]["observation"]

    with restore_scenario(scenario) as (g, _):

        assert not g.done

        assert g.to_move == scenario["current"]["seat"]

        assert g.obs["current"]["turn"] == scenario["turn"]

        assert public_state(g.restored_obs) == (
            public_state(original)
        )

        assert g.obs["logs"] == original.get("logs", [])


# ==================================================
# 6. Execute a new action
# ==================================================

def test_step(scenario):

    agent = random_agent(seed=1)

    with restore_scenario(scenario) as (g, _):

        action = agent(g.obs)
        obs = g.select(action)

        assert isinstance(obs, dict)
        assert "current" in obs
        assert "select" in obs


# ==================================================
# 7. Repeated restoration
# ==================================================

def test_repeated_restoration(scenario):

    states = []

    for _ in range(3):

        with restore_scenario(scenario) as (g, _):
            states.append(public_state(g.obs))

    assert states[0] == states[1] == states[2]


# ==================================================
# 8. Play to terminal state
# ==================================================

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_play_to_end(scenario, seed):

    agents = [
        random_agent(seed=2 * seed),
        random_agent(seed=2 * seed + 1)
    ]

    result = play_scenario(scenario, agents)

    assert result["result"] in (0, 1, 2)
    assert result["decisions"] > 0

    print("\nRollout:", result)
