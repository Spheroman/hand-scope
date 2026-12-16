from pathlib import Path
from collections import Counter

from hand_scope.scenario import (
    load_data,
    save_data,
    available_turns,
    extract_scenario,
)
from hand_scope.play_scenario import (
    play_scenario,
    print_results,
)


def play_matchup(
    scenario_path,
    agent0,
    agent1,
    n_games=100,
    seed=0,
    greedy=True,
    exchange_players=True,
):
    win_reasons = {
        0: Counter(),
        1: Counter(),
    }
    results = {}

    matchups = [(agent0, agent1)]

    if exchange_players:
        matchups.append((agent1, agent0))

    position0_wins = 0
    position1_wins = 0
    draws = 0
    total_games = 0
    remaining_turns = []

    for i, (a0, a1) in enumerate(matchups):

        name = "original" if i == 0 else "exchanged"

        result = play_scenario(
            scenario_path=scenario_path,
            agent0=a0,
            agent1=a1,
            n_games=n_games,
            seed=seed,
            greedy=greedy,
            verbose=False,
        )

        results[name] = result

        print(f"\n========== {name.upper()} ==========")
        print_results(result)

        # Aggregate results by position, not agent
        position0_wins += result["player0_wins"]
        position1_wins += result["player1_wins"]
        draws += result["draws"]
        total_games += result["games"]

        # Calculate remaining turns for each game
        for rollout in result["rollouts"]:
            turns = (
                rollout["end_turn"]
                - rollout["start_turn"]
            )

            remaining_turns.append(turns)

            winner = rollout["result"]
            reason = rollout["win_reason"]

            if winner in (0, 1):
                win_reasons[winner][reason] += 1

    results["combined"] = {
        "games": total_games,
        "start_turn": results["original"]["start_turn"],
        "position0_wins": position0_wins,
        "position1_wins": position1_wins,
        "position0_win_rate": position0_wins / total_games,
        "position1_win_rate": position1_wins / total_games,
        "draws": draws,
        "draw_rate": draws / total_games,
        "min_remaining_turns": min(remaining_turns),
        "max_remaining_turns": max(remaining_turns),
        "avg_remaining_turns": (sum(remaining_turns) / len(remaining_turns)),
    }

    summary = results["combined"]

    print("\n========== Position Statistics ==========")
    print(f"Total games: {total_games}")
    print(f"Start turn: {summary['start_turn']}")

    print(
        f"Position 0: {position0_wins} wins " f"({summary['position0_win_rate']:.2%})"
    )

    print(
        f"Position 1: {position1_wins} wins " f"({summary['position1_win_rate']:.2%})"
    )

    print(f"Draws: {draws} ({summary['draw_rate']:.2%})")

    print("\n========== Remaining Turns ==========")
    print(f"Min: {summary['min_remaining_turns']}")
    print(f"Max: {summary['max_remaining_turns']}")
    print(f"Avg: {summary['avg_remaining_turns']:.2f}")

    results["combined"]["win_reasons"] = {
        "position0": dict(win_reasons[0]),
        "position1": dict(win_reasons[1]),
    }

    print("\n========== Win Conditions ==========")

    print(f"{'Reason':<20}{'P0':>8}{'P1':>8}{'Total':>8}")

    for reason in (
        "prize_win",
        "deck_out",
        "board_out",
        "ambiguous",
        "other",
    ):
        p0 = win_reasons[0][reason]
        p1 = win_reasons[1][reason]

        print(
            f"{reason:<20}"
            f"{p0:>8}"
            f"{p1:>8}"
            f"{p0 + p1:>8}"
        )

    return results


def print_summary(all_results, output_path=None):
    lines = [
        "========== All Scenarios ==========",
        f"{'Scenario':<25}{'P0 Win':>9}{'P1 Win':>9}"
        f"{'Gap':>9}{'Min':>6}{'Max':>6}{'Avg':>8}"
    ]

    ranked = sorted(
        all_results.items(),
        key=lambda item: abs(
            item[1]["position0_win_rate"]
            - item[1]["position1_win_rate"]
        )
    )

    for name, r in ranked:
        p0 = r["position0_win_rate"]
        p1 = r["position1_win_rate"]
        gap = abs(p0 - p1)

        lines.append(
            f"{name:<25}{p0:>9.2%}{p1:>9.2%}{gap:>9.2%}"
            f"{r['min_remaining_turns']:>6}"
            f"{r['max_remaining_turns']:>6}"
            f"{r['avg_remaining_turns']:>8.2f}"
        )

    report = "\n".join(lines)

    print(report)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")


def main():
    agent0 = "ppo:results/absol-long/models/arm1-s0-it20000.pt"
    # agent1 = "ppo:results/arm3-s0/final.pt"
    agent1 = "ppo:results/arm1-ptr-s0/final.pt"
    result_signature = "20000vs2000"

    n_games = 100
    seed = 0
    greedy = True
    turns_before_end = 3

    game_dir = Path("scenarios/pilot/games")

    # Separate experiments by extraction standard
    output_dir = Path(
        f"scenarios/pilot/n_minus_{turns_before_end}"
    )

    scenario_dir = output_dir / "positions"
    result_dir = output_dir / "results"

    game_paths = sorted(game_dir.glob("*.json.gz"))

    all_results = {}

    for i, game_path in enumerate(game_paths):

        game_name = game_path.name.removesuffix(".json.gz")

        record = load_data(game_path)

        n = max(d["turn"] for d in record["decisions"])
        target_turn = n - turns_before_end

        print("\n" + "=" * 60)
        print(f"Game {i + 1}/{len(game_paths)}")
        print(f"Original game: {game_name}")
        print(f"Total turns: {n}")
        print(f"Target turn: {target_turn}")
        print("=" * 60)

        # Do not change the extraction standard
        if target_turn not in available_turns(record):
            print("Skipped: target turn unavailable")
            continue

        scenario = extract_scenario(record, target_turn)

        name = f"{game_name}_turn{target_turn}"

        scenario_path = scenario_dir / f"{name}.json.gz"

        save_data(scenario, scenario_path)

        results = play_matchup(
            scenario_path=scenario_path,
            agent0=agent0,
            agent1=agent1,
            n_games=n_games,
            seed=seed,
            greedy=greedy,
            exchange_players=True,
        )

        results["combined"]["original_turns"] = n
        results["combined"]["turns_before_end"] = turns_before_end

        save_data(
            results,
            result_dir / f"{name}.json",
        )

        all_results[name] = results["combined"]

        save_data(
            all_results,
            result_dir / f"all_results_{result_signature}.json",
        )

    print_summary(all_results, result_dir / f"summary_n-{turns_before_end}.txt")

    print(f"\nTested: {len(all_results)}/{len(game_paths)}")


if __name__ == "__main__":
    main()
