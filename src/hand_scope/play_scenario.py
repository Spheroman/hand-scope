
from __future__ import annotations

from collections import Counter
from copy import deepcopy

from hand_scope.agents import random_agent
from hand_scope.baselines import resolve
from hand_scope.scenario import (
    load_data,
    play_scenario as play_once
)


# ==================================================
# 1. PPO Agent
# ==================================================

class PPOScenarioAgent:

    def __init__(
        self,
        model,
        deck,
        opp_deck,
        history,
        seed=0,
        greedy=True
    ):
        import torch
        from hand_scope.rl.play import SeatView

        self.model = model
        self.deck = deck
        self.opp_deck = opp_deck
        self.greedy = greedy

        self.view = SeatView(model)

        if self.view.oracle:
            raise NotImplementedError(
                "Oracle agents require live hidden-state access"
            )

        self.generator = torch.Generator().manual_seed(seed)

        # Reconstruct the agent's memory.
        for obs in history:
            self.view.observe(deepcopy(obs))

    def __call__(self, obs):

        import torch
        from hand_scope.rl.features import Flat
        from hand_scope.rl.model import to_torch

        # Observe each decision exactly once.
        self.view.observe(obs)

        picks = []

        with torch.no_grad():

            while True:

                kind, enc = self.view.pending(
                    obs,
                    picks,
                    self.deck,
                    self.opp_deck
                )

                if kind == "submit":
                    return [int(c) for c in enc]

                if kind == "forced":
                    picks.append(int(enc))
                    continue

                batch = Flat.stack([enc]).padded()

                logits, _, _ = self.model(
                    to_torch(batch)
                )

                if self.greedy:
                    idx = int(logits.argmax(-1).item())

                else:
                    probs = torch.softmax(logits, dim=-1)

                    idx = int(
                        torch.multinomial(
                            probs,
                            1,
                            generator=self.generator
                        ).item()
                    )

                choice = int(enc.choices[idx])

                # STOP selection.
                if choice < 0:
                    return picks

                picks.append(choice)


# ==================================================
# 2. Agent factory
# ==================================================

def prepare_agent(
    spec,
    scenario,
    seat,
    greedy=True,
    model_cache=None
):
    """
    Prepare a factory for one seat.

    Supported specifications:
        "random"
        "heuristic_v5"
        "ppo:path/to/checkpoint.pt"
        callable(seed=...)
    """

    deck = scenario["decks"][seat]
    opp_deck = scenario["decks"][1 - seat]
    history = scenario["history"][seat]

    # Custom factory.
    if callable(spec):
        return spec

    if not isinstance(spec, str):
        raise TypeError(
            "Agent must be a string or callable factory"
        )

    # Random agent.
    if spec == "random":
        return random_agent

    # PPO agent.
    if spec.startswith("ppo:"):

        from hand_scope.rl.model import load

        path = spec.removeprefix("ppo:")

        if model_cache is None:
            model_cache = {}

        if path not in model_cache:
            model_cache[path] = load(path)

        model = model_cache[path]

        if model.cfg.belief in ("oracle", "oracle_value"):
            raise NotImplementedError(
                "Oracle agents are not supported "
                "by the current scenario environment"
            )

        def factory(seed=0):

            return PPOScenarioAgent(
                model=model,
                deck=deck,
                opp_deck=opp_deck,
                history=history,
                seed=seed,
                greedy=greedy
            )

        return factory

    # Heuristic or other registered baseline.
    factory, expected_deck = resolve(spec)

    if Counter(deck) != Counter(expected_deck):
        raise ValueError(
            f"Deck mismatch for agent {spec}, seat {seat}"
        )

    def baseline_factory(seed=0):
        return factory(deck, seed=seed)

    return baseline_factory


# ==================================================
# 3. Batch scenario execution
# ==================================================

def play_scenario(
    scenario_path,
    agent0="random",
    agent1="random",
    n_games=100,
    seed=0,
    greedy=True,
    verbose=True
):

    if n_games <= 0:
        raise ValueError("n_games must be positive")

    scenario = load_data(scenario_path)

    # Load each checkpoint only once.
    model_cache = {}

    factories = [
        prepare_agent(
            spec,
            scenario,
            seat,
            greedy=greedy,
            model_cache=model_cache
        )
        for seat, spec in enumerate((agent0, agent1))
    ]

    results = Counter()

    total_decisions = 0
    total_turns = 0

    rollouts = []

    for i in range(n_games):

        # Fresh agent instances and history per game.
        agents = [
            factories[0](seed=seed + 2 * i),
            factories[1](seed=seed + 2 * i + 1)
        ]

        result = play_once(scenario, agents)

        results[result["result"]] += 1

        total_decisions += result["decisions"]

        total_turns += (
            result["end_turn"] - result["start_turn"]
        )

        rollouts.append({
            "game": i,
            **result
        })

        if verbose:
            print(
                f"Game {i + 1}/{n_games} | "
                f"Result: {result['result']} | "
                f"Decisions: {result['decisions']} | "
                f"End turn: {result['end_turn']}"
            )

    return {
        "scenario": str(scenario_path),
        "agent0": agent_name(agent0),
        "agent1": agent_name(agent1),
        "start_turn": scenario["turn"],
        "games": n_games,
        "seed": seed,
        "greedy": greedy,

        "player0_wins": results[0],
        "player1_wins": results[1],
        "draws": results[2],

        "player0_win_rate": results[0] / n_games,
        "player1_win_rate": results[1] / n_games,
        "draw_rate": results[2] / n_games,

        "avg_decisions": total_decisions / n_games,
        "avg_turns": total_turns / n_games,

        "rollouts": rollouts
    }


# ==================================================
# 4. Result utilities
# ==================================================

def agent_name(agent):

    if isinstance(agent, str):
        return agent

    return getattr(
        agent,
        "__name__",
        type(agent).__name__
    )


def print_results(summary):

    print("\n========== Scenario Results ==========")

    print(f"Scenario: {summary['scenario']}")
    print(f"Start turn: {summary['start_turn']}")
    print(f"Total games: {summary['games']}")

    print(
        f"\nPlayer 0 ({summary['agent0']}): "
        f"{summary['player0_wins']} wins "
        f"({summary['player0_win_rate']:.2%})"
    )

    print(
        f"Player 1 ({summary['agent1']}): "
        f"{summary['player1_wins']} wins "
        f"({summary['player1_win_rate']:.2%})"
    )

    print(
        f"Draws: {summary['draws']} "
        f"({summary['draw_rate']:.2%})"
    )

    print(
        f"Average decisions: "
        f"{summary['avg_decisions']:.2f}"
    )

    print(
        f"Average turns: "
        f"{summary['avg_turns']:.2f}"
    )

    print("======================================")
