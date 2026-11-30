import random
from pathlib import Path

from hand_scope.baselines import resolve
from hand_scope.scenario import (
    record_game,
    available_turns,
    extract_scenario,
    save_data,
)


def generate_scenarios(
    n_scenarios,
    agent0="heuristic_v5",
    agent1="heuristic_v5",
    min_turn=6,
    seed=42,
    output_dir="scenarios",
    save_games=True,
):
    if n_scenarios <= 0:
        raise ValueError("n_scenarios must be positive")

    rng = random.Random(seed)

    factory0, deck0 = resolve(agent0)
    factory1, deck1 = resolve(agent1)

    game_dir = Path(output_dir) / "games"
    scenario_dir = Path(output_dir) / "positions"

    scenario_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    attempts = 0
    index = 0

    generated = []

    while count < n_scenarios:
        attempts += 1

        agents = [
            factory0(deck0, seed=seed + attempts * 2),
            factory1(deck1, seed=seed + attempts * 2 + 1),
        ]

        record = record_game(agents, [deck0, deck1])

        turns = [
            t for t in available_turns(record)
            if t >= min_turn
        ]

        if not turns:
            continue

        turn = rng.choice(turns)
        scenario = extract_scenario(record, turn)

        # Avoid overwriting existing files
        while True:
            name = f"game_{index:05d}"
            game_path = game_dir / f"{name}.json.gz"

            if (
                not game_path.exists()
                and not list(scenario_dir.glob(f"{name}_turn*"))
            ):
                break

            index += 1

        scenario_path = (
            scenario_dir / f"{name}_turn{turn}.json.gz"
        )

        if save_games:
            save_data(record, game_path)

        save_data(scenario, scenario_path)

        generated.append(scenario_path)

        count += 1
        index += 1

        print(
            f"[{count}/{n_scenarios}] "
            f"Turn: {turn} | "
            f"Decisions: {len(record['decisions'])} | "
            f"Winner: {record['result']}",
            flush=True,
        )

    print(f"\nGenerated {count} scenarios.")
    print(f"Total attempted games: {attempts}")

    return generated


if __name__ == "__main__":
    generate_scenarios(
        n_scenarios=20,
        output_dir="scenarios/pilot",
        save_games=True,
    )