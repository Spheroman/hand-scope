from pathlib import Path
import random

from hand_scope.scenario import (
    load_data,
    save_data,
    available_turns,
    extract_scenario,
)


def main():
    turns_before_end = 5
    seed = 42

    game_dir = Path("scenarios/pilot/games")

    output_dir = Path(
        f"scenarios/training/n_minus_{turns_before_end}"
    )

    game_paths = sorted(game_dir.glob("*.json.gz"))

    if not game_paths:
        raise ValueError("No original games found")

    splits = {
        "train": game_paths,
    }

    for split, paths in splits.items():

        saved = 0
        skipped = 0

        for path in paths:

            record = load_data(path)

            n_turns = max(
                d["turn"]
                for d in record["decisions"]
            )

            target = n_turns - turns_before_end

            if target not in available_turns(record):
                skipped += 1
                continue

            scenario = extract_scenario(record, target)

            name = path.name.removesuffix(".json.gz")

            save_data(
                scenario,
                output_dir / split /
                f"{name}_turn{target}.json.gz",
            )

            saved += 1

        print(
            f"{split}: "
            f"saved={saved}, skipped={skipped}"
        )


if __name__ == "__main__":
    main()