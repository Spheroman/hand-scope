
import os

from pathlib import Path
from copy import deepcopy

import pytest

from hand_scope.agents import random_agent

from hand_scope.scenario import (
    load_data,
    restore_scenario
)

from hand_scope.play_scenario import (
    PPOScenarioAgent,
    prepare_agent,
    play_scenario,
    print_results
)


# ==================================================
# 1. Configuration and fixtures
# ==================================================

SCENARIO_PATH = Path(
    "scenarios/positions/test_scenario.json"
)

CHECKPOINT = os.environ.get("PPO_CHECKPOINT")


@pytest.fixture(scope="module")
def scenario_path():

    assert SCENARIO_PATH.exists(), (
        "Scenario not found. "
        "Run tests/test_scenario3.py first."
    )

    return SCENARIO_PATH


@pytest.fixture(scope="module")
def scenario(scenario_path):

    return load_data(scenario_path)


@pytest.fixture(scope="module")
def ppo_spec():

    if not CHECKPOINT:
        pytest.skip("PPO_CHECKPOINT is not configured")

    assert Path(CHECKPOINT).is_file(), (
        f"Checkpoint not found: {CHECKPOINT}"
    )

    return f"ppo:{CHECKPOINT}"


@pytest.fixture(scope="module")
def ppo_model(ppo_spec):

    from hand_scope.rl.model import load

    return load(ppo_spec.removeprefix("ppo:"))


# ==================================================
# 2. Result validation utility
# ==================================================

def validate_results(result, n_games):

    assert result["games"] == n_games

    assert (
        result["player0_wins"]
        + result["player1_wins"]
        + result["draws"]
    ) == n_games

    assert (
        result["player0_win_rate"]
        + result["player1_win_rate"]
        + result["draw_rate"]
    ) == pytest.approx(1.0)

    assert len(result["rollouts"]) == n_games

    assert result["avg_decisions"] > 0

    for rollout in result["rollouts"]:

        assert rollout["result"] in (0, 1, 2)
        assert rollout["decisions"] > 0

        assert (
            rollout["end_turn"]
            >= rollout["start_turn"]
        )


# ==================================================
# 3. Baseline tests
# ==================================================

def test_random_vs_random(scenario_path):

    result = play_scenario(
        scenario_path,
        agent0="random",
        agent1="random",
        n_games=3,
        verbose=False
    )

    validate_results(result, 3)
    print_results(result)


def test_heuristic_vs_random(scenario_path):

    result = play_scenario(
        scenario_path,
        agent0="heuristic_v5",
        agent1="random",
        n_games=3,
        verbose=False
    )

    validate_results(result, 3)
    print_results(result)


def test_heuristic_vs_heuristic(scenario_path):

    result = play_scenario(
        scenario_path,
        agent0="heuristic_v5",
        agent1="heuristic_v5",
        n_games=3,
        verbose=False
    )

    validate_results(result, 3)


def test_custom_factory(scenario_path):

    result = play_scenario(
        scenario_path,
        agent0=random_agent,
        agent1=random_agent,
        n_games=2,
        verbose=False
    )

    validate_results(result, 2)


def test_invalid_game_count(scenario_path):

    with pytest.raises(ValueError):

        play_scenario(
            scenario_path,
            n_games=0
        )


# ==================================================
# 4. PPO initialization tests
# ==================================================

def test_ppo_initialization(scenario, ppo_model):

    seat = scenario["current"]["seat"]

    agent = PPOScenarioAgent(
        model=ppo_model,
        deck=scenario["decks"][seat],
        opp_deck=scenario["decks"][1 - seat],
        history=scenario["history"][seat]
    )

    assert agent.model is ppo_model
    assert callable(agent)

    if ppo_model.history_len:
        assert agent.view.history is not None

    if ppo_model.cfg.belief == "counter":
        assert agent.view.tracker is not None


def test_ppo_history_replay(
    scenario,
    ppo_model,
    monkeypatch
):

    from hand_scope.rl.play import SeatView

    observed = []
    original_observe = SeatView.observe

    def observe_spy(self, obs):

        observed.append(deepcopy(obs))

        return original_observe(self, obs)

    monkeypatch.setattr(
        SeatView,
        "observe",
        observe_spy
    )

    seat = scenario["current"]["seat"]
    history = scenario["history"][seat]

    agent = PPOScenarioAgent(
        model=ppo_model,
        deck=scenario["decks"][seat],
        opp_deck=scenario["decks"][1 - seat],
        history=history
    )

    # Every historical observation was processed,
    # in the correct order.
    assert observed == history

    with restore_scenario(scenario) as (g, _):

        current = deepcopy(g.obs)

        action = agent(g.obs)

        # Current observation must be processed once.
        assert observed == history + [current]

        g.select(action)


def test_ppo_independent_agents(
    scenario,
    ppo_spec
):

    seat = scenario["current"]["seat"]

    factory = prepare_agent(
        ppo_spec,
        scenario,
        seat,
        model_cache={}
    )

    agent1 = factory(seed=1)
    agent2 = factory(seed=2)

    # Model weights are shared.
    assert agent1.model is agent2.model

    # Agent memories must be independent.
    assert agent1 is not agent2
    assert agent1.view is not agent2.view

    if agent1.view.history is not None:

        assert (
            agent1.view.history
            is not agent2.view.history
        )

    if agent1.view.tracker is not None:

        assert (
            agent1.view.tracker
            is not agent2.view.tracker
        )


# ==================================================
# 5. PPO decision tests
# ==================================================

@pytest.mark.parametrize("greedy", [True, False])
def test_ppo_action(
    scenario,
    ppo_spec,
    greedy
):

    seat = scenario["current"]["seat"]

    factory = prepare_agent(
        ppo_spec,
        scenario,
        seat,
        greedy=greedy
    )

    agent = factory(seed=123)

    with restore_scenario(scenario) as (g, _):

        action = agent(g.obs)

        assert isinstance(action, list)

        assert all(
            isinstance(c, int) for c in action
        )

        sel = g.obs["select"]

        assert (
            sel["minCount"]
            <= len(action)
            <= sel["maxCount"]
        )

        assert all(
            0 <= c < len(sel["option"])
            for c in action
        )

        assert len(action) == len(set(action))

        # Engine must accept the selected action.
        g.select(action)


# ==================================================
# 6. Complete PPO scenario rollouts
# ==================================================

def test_ppo_vs_random(
    scenario_path,
    ppo_spec
):

    result = play_scenario(
        scenario_path,
        agent0=ppo_spec,
        agent1="random",
        n_games=2,
        verbose=False
    )

    validate_results(result, 2)
    print_results(result)


def test_random_vs_ppo(
    scenario_path,
    ppo_spec
):

    result = play_scenario(
        scenario_path,
        agent0="random",
        agent1=ppo_spec,
        n_games=2,
        verbose=False
    )

    validate_results(result, 2)


def test_ppo_vs_heuristic(
    scenario_path,
    ppo_spec
):

    result = play_scenario(
        scenario_path,
        agent0=ppo_spec,
        agent1="heuristic_v5",
        n_games=2,
        verbose=False
    )

    validate_results(result, 2)
    print_results(result)


def test_ppo_vs_ppo(
    scenario_path,
    ppo_spec
):

    result = play_scenario(
        scenario_path,
        agent0=ppo_spec,
        agent1=ppo_spec,
        n_games=2,
        verbose=False
    )

    validate_results(result, 2)
    print_results(result)


# ==================================================
# 7. Oracle protection
# ==================================================

def test_oracle_rejected(
    scenario,
    monkeypatch
):

    from types import SimpleNamespace
    from hand_scope.rl import model as M

    fake_model = SimpleNamespace(
        cfg=SimpleNamespace(belief="oracle")
    )

    monkeypatch.setattr(
        M,
        "load",
        lambda path: fake_model
    )

    with pytest.raises(NotImplementedError):

        prepare_agent(
            "ppo:oracle.pt",
            scenario,
            seat=0
        )
