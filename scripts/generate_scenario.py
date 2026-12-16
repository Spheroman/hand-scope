from pathlib import Path

from hand_scope.baselines import resolve
from hand_scope.scenario import record_game, save_data


def generate_games(
    n_games,
    agent0="heuristic_v5",
    agent1="heuristic_v5",
    seed=42,
    output_dir="scenarios/pilot",
):
    if n_games <= 0:
        raise ValueError("n_games must be positive")

    factory0, deck0 = resolve(agent0)
    factory1, deck1 = resolve(agent1)

    game_dir = Path(output_dir) / "games"
    game_dir.mkdir(parents=True, exist_ok=True)

    generated = []
    index = 0

    for i in range(n_games):

        # Avoid overwriting existing games
        while True:
            game_name = f"game_{index:05d}"
            game_path = game_dir / f"{game_name}.json.gz"

            if not game_path.exists():
                break

            index += 1

        agents = [
            factory0(deck0, seed=seed + index * 2),
            factory1(deck1, seed=seed + index * 2 + 1),
        ]

        # Record the entire game
        record = record_game(agents, [deck0, deck1])

        save_data(record, game_path)

        generated.append(game_path)

        total_turns = max(
            d["turn"] for d in record["decisions"]
        )

        print(
            f"[{i + 1}/{n_games}] "
            f"{game_name} | "
            f"Turns: {total_turns} | "
            f"Decisions: {len(record['decisions'])} | "
            f"Winner: {record['result']}",
            flush=True,
        )

        index += 1

    print(f"\nGenerated {len(generated)} games.")
    print(f"Saved to: {game_dir}")

    return generated


if __name__ == "__main__":
    generate_games(
        n_games=200,
        agent0 = "ppo:results/arm1-ptr-s0/final.pt",
        agent1 = "ppo:results/arm1-ptr-s0/final.pt",
        output_dir="scenarios/pilot",
    )