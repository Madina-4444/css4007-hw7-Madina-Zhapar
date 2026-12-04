import os
from collections import defaultdict

import pandas as pd


SEEDS = [11, 22, 33]
CHECKPOINTS = [100, 1000, 10000]

GAMMA = 1.0
TOLERANCE = 1e-6
MAX_SWEEPS = 10000

INPUT_DIR = "outputs/game-logs"
OUTPUT_DIR = "outputs/fixed-policy/model-based"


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


def save_tables(
        values,
        visits,
        seed,
        checkpoint,
        sweeps,
        converged
):

    rows = []

    for state in sorted(visits.keys()):

        if visits[state] == 0:
            continue

        rows.append({
            "state": state,
            "visits": visits[state],
            "value": values[state]
        })

    pd.DataFrame(rows).to_csv(
        f"{OUTPUT_DIR}/seed{seed}_model_{checkpoint}.csv",
        index=False
    )

    tables = create_usable_ace_tables(
        values,
        visits
    )

    for usable_ace, table_df in tables:

        table_df.to_csv(
            f"{OUTPUT_DIR}/"
            f"seed{seed}_model_{checkpoint}_usable_{usable_ace}.csv",
            index=False
        )

    pd.DataFrame([
        {
            "seed": seed,
            "games": checkpoint,
            "sweeps": sweeps,
            "converged": converged
        }
    ]).to_csv(
        f"{OUTPUT_DIR}/"
        f"seed{seed}_model_{checkpoint}_meta.csv",
        index=False
    )


def build_model(df):

    transition_counts = defaultdict(int)
    reward_lists = defaultdict(list)

    state_action_counts = defaultdict(int)
    state_visits = defaultdict(int)

    for _, row in df.iterrows():

        s = row["observation"]
        a = row["action"]
        ns = row["next_observation"]
        r = row["reward"]

        transition_counts[(s, a, ns)] += 1

        reward_lists[(s, a, ns)].append(r)

        state_action_counts[(s, a)] += 1

        state_visits[s] += 1

    probabilities = {}
    rewards = {}

    for key, count in transition_counts.items():

        s, a, ns = key

        probabilities[key] = (
            count
            /
            state_action_counts[(s, a)]
        )

        rewards[key] = (
            sum(reward_lists[key])
            /
            len(reward_lists[key])
        )

    return (
        probabilities,
        rewards,
        state_visits
    )


def evaluate_policy(
        probabilities,
        rewards,
        state_visits
):

    values = defaultdict(float)

    states = list(
        state_visits.keys()
    )

    converged = False

    for sweep in range(
        1,
        MAX_SWEEPS + 1
    ):

        new_values = {}

        delta = 0.0

        for state in states:

            v = 0.0

            for (
                s,
                a,
                next_state
            ), prob in probabilities.items():

                if s != state:
                    continue

                reward = rewards[
                    (s, a, next_state)
                ]

                next_value = (
                    0.0
                    if next_state == "END"
                    else values[next_state]
                )

                v += prob * (
                    reward
                    + GAMMA * next_value
                )

            new_values[state] = v

            delta = max(
                delta,
                abs(
                    v - values[state]
                )
            )

        for state in states:
            values[state] = new_values[state]

        if delta < TOLERANCE:

            converged = True

            return (
                values,
                sweep,
                converged
            )

    return (
        values,
        MAX_SWEEPS,
        converged
    )


def process_seed(seed):

    file_path = (
        f"{INPUT_DIR}/"
        f"fixed_policy_seed{seed}.csv"
    )

    full_df = pd.read_csv(
        file_path
    )

    summary_rows = []

    for checkpoint in CHECKPOINTS:

        subset = full_df[
            full_df["game"] <= checkpoint
        ]

        (
            probabilities,
            rewards,
            visits
        ) = build_model(subset)

        (
            values,
            sweeps,
            converged
        ) = evaluate_policy(
            probabilities,
            rewards,
            visits
        )

        save_tables(
            values,
            visits,
            seed,
            checkpoint,
            sweeps,
            converged
        )

        summary_rows.append({
            "seed": seed,
            "games": checkpoint,
            "states_seen": len(visits),
            "sweeps": sweeps,
            "converged": converged
        })

        print(
            f"Seed {seed} | "
            f"Games {checkpoint} | "
            f"States = {len(visits)} | "
            f"Sweeps = {sweeps} | "
            f"Converged = {converged}"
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

    print(
        "\nFinished Model-Based evaluation."
    )


if __name__ == "__main__":
    main()