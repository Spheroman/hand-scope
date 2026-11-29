from hand_scope.play_scenario import (
    play_scenario,
    print_results
)
from hand_scope.scenario3 import save_data


def main():

    # Experiment configuration
    scenario = "scenarios/positions/test_scenario.json"

    agent0 = "ppo:results/arm3-s0/final.pt"
    agent1 = "ppo:results/arm1-s0/final.pt"

    n_games = 100
    seed = 0
    greedy = True

    # Run experiment
    results = play_scenario(
        scenario_path=scenario,
        agent0=agent0,
        agent1=agent1,
        n_games=n_games,
        seed=seed,
        greedy=greedy,
        verbose=False
    )

    # Display results
    print_results(results)

    # Save results
    save_data(
        results,
        "scenarios/results/experiment.json"
    )


if __name__ == "__main__":
    main()