import os
from collections import defaultdict

import pandas as pd


SEEDS = [11, 22, 33]
CHECKPOINTS = [100, 1000, 10000]

ALPHA = 0.1
GAMMA = 1.0

INPUT_DIR = "outputs/game-logs"
OUTPUT_DIR = "outputs/fixed-policy/td0"


def create_usable_ace_tables(values, visits):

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

                if visits[state] > 0:

                    row[f"D{dealer}_value"] = values[state]
                    row[f"D{dealer}_visits"] = visits[state]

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


def save_tables(values, visits, seed, checkpoint):

    detailed_rows = []

    for state in sorted(visits.keys()):

        if visits[state] == 0:
            continue

        detailed_rows.append({
            "state": state,
            "visits": visits[state],
            "value": values[state]
        })

    pd.DataFrame(
        detailed_rows
    ).to_csv(
        f"{OUTPUT_DIR}/seed{seed}_td0_{checkpoint}.csv",
        index=False
    )

    tables = create_usable_ace_tables(
        values,
        visits
    )

    for usable_ace, table_df in tables:

        table_df.to_csv(
            f"{OUTPUT_DIR}/"
            f"seed{seed}_td0_{checkpoint}_usable_{usable_ace}.csv",
            index=False
        )


def run_td_checkpoint(df, checkpoint):

    values = defaultdict(float)
    visits = defaultdict(int)

    subset = df[
        df["game"] <= checkpoint
    ]

    for _, row in subset.iterrows():

        state = row["observation"]
        reward = row["reward"]
        next_state = row["next_observation"]

        visits[state] += 1

        old_value = values[state]

        if next_state == "END":

            next_value = 0.0

        else:

            next_value = values[next_state]

        target = reward + (
            GAMMA * next_value
        )

        values[state] = (
            old_value
            +
            ALPHA
            *
            (
                target - old_value
            )
        )

    return values, visits


def process_seed(seed):

    file_path = (
        f"{INPUT_DIR}/"
        f"fixed_policy_seed{seed}.csv"
    )

    df = pd.read_csv(file_path)

    summary_rows = []

    for checkpoint in CHECKPOINTS:

        values, visits = run_td_checkpoint(
            df,
            checkpoint
        )

        save_tables(
            values,
            visits,
            seed,
            checkpoint
        )

        states_seen = sum(
            1
            for v in visits.values()
            if v > 0
        )

        summary_rows.append({
            "seed": seed,
            "games": checkpoint,
            "states_seen": states_seen
        })

        print(
            f"Seed {seed} | "
            f"Games {checkpoint} | "
            f"States seen = {states_seen}"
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

    pd.DataFrame(
        summary_rows
    ).to_csv(
        f"{OUTPUT_DIR}/summary.csv",
        index=False
    )

    print("\nFinished TD(0) evaluation.")


if __name__ == "__main__":
    main()