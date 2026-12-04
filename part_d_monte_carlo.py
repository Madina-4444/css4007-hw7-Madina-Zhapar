import os
from collections import defaultdict

import pandas as pd


SEEDS = [11, 22, 33]
CHECKPOINTS = [100, 1000, 10000]

INPUT_DIR = "outputs/game-logs"
OUTPUT_DIR = "outputs/fixed-policy/monte-carlo"


def parse_state(state):

    state = state.strip("()")

    player_sum, dealer_showing, usable_ace = state.split(",")

    return (
        int(player_sum),
        int(dealer_showing),
        int(usable_ace)
    )


def create_usable_ace_tables(values, counts):

    tables = []

    for usable_ace in [0, 1]:

        rows = []

        for player_sum in range(4, 22):

            row = {
                "player_sum": player_sum
            }

            for dealer in range(1, 11):

                state = (
                    f"({player_sum},{dealer},{usable_ace})"
                )

                if state in values:

                    row[f"D{dealer}_value"] = values[state]
                    row[f"D{dealer}_visits"] = counts[state]

                else:

                    row[f"D{dealer}_value"] = "NA"
                    row[f"D{dealer}_visits"] = 0

            rows.append(row)

        tables.append(
            (
                usable_ace,
                pd.DataFrame(rows)
            )
        )

    return tables


def save_value_tables(
        values,
        counts,
        seed,
        checkpoint
):

    detailed_rows = []

    for state in sorted(values.keys()):

        detailed_rows.append({
            "state": state,
            "visits": counts[state],
            "value": values[state]
        })

    detailed_df = pd.DataFrame(
        detailed_rows
    )

    detailed_df.to_csv(
        f"{OUTPUT_DIR}/seed{seed}_mc_{checkpoint}.csv",
        index=False
    )

    tables = create_usable_ace_tables(
        values,
        counts
    )

    for usable_ace, table_df in tables:

        table_df.to_csv(
            f"{OUTPUT_DIR}/"
            f"seed{seed}_mc_{checkpoint}_usable_{usable_ace}.csv",
            index=False
        )


def run_mc_for_checkpoint(
        df,
        checkpoint
):

    returns = defaultdict(list)

    selected_games = df[
        df["game"] <= checkpoint
    ]

    for game_id in sorted(
        selected_games["game"].unique()
    ):

        episode = selected_games[
            selected_games["game"] == game_id
        ]

        rewards = list(
            episode["reward"]
        )

        rows = episode.to_dict(
            orient="records"
        )

        for i, row in enumerate(rows):

            state = row["observation"]

            G = sum(rewards[i:])

            returns[state].append(G)

    values = {}
    counts = {}

    for state, return_list in returns.items():

        values[state] = (
            sum(return_list)
            / len(return_list)
        )

        counts[state] = len(return_list)

    return values, counts


def process_seed(seed):

    file_path = (
        f"{INPUT_DIR}/"
        f"fixed_policy_seed{seed}.csv"
    )

    df = pd.read_csv(file_path)

    summary_rows = []

    for checkpoint in CHECKPOINTS:

        values, counts = run_mc_for_checkpoint(
            df,
            checkpoint
        )

        save_value_tables(
            values,
            counts,
            seed,
            checkpoint
        )

        summary_rows.append({
            "seed": seed,
            "games": checkpoint,
            "states_seen": len(values)
        })

        print(
            f"Seed {seed} | "
            f"Games {checkpoint} | "
            f"States seen = {len(values)}"
        )

    return summary_rows


def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    summary_rows = []

    for seed in SEEDS:

        summary_rows.extend(
            process_seed(seed)
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        f"{OUTPUT_DIR}/summary.csv",
        index=False
    )

    print("\nFinished Monte Carlo evaluation.")


if __name__ == "__main__":
    main()