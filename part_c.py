import os
from collections import defaultdict

import pandas as pd


GAMMA = 1.0
ALPHA = 0.1

OUTPUT_DIR = "outputs/paper-replay"


# ==========================================================
# Utility
# ==========================================================

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_text(filename, text):
    path = os.path.join(OUTPUT_DIR, filename)

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Saved: {path}")


def load_data():
    states = pd.read_csv("data/states.csv")
    games = pd.read_csv("data/paper-games.csv")

    return states, games


# ==========================================================
# Model-Based Learning
# ==========================================================

def run_model_based(games):

    counts = defaultdict(int)
    rewards = defaultdict(list)

    for _, row in games.iterrows():

        s = row["state"]
        a = row["action"]
        ns = row["next_state"]
        r = row["reward"]

        counts[(s, a, ns)] += 1
        rewards[(s, a, ns)].append(r)

    sa_counts = defaultdict(int)

    for (s, a, ns), c in counts.items():
        sa_counts[(s, a)] += c

    lines = []

    lines.append("=== MODEL-BASED LEARNING ===\n")

    lines.append("TRANSITION COUNTS\n")

    for key in sorted(counts.keys()):
        lines.append(f"{key}: {counts[key]}")

    lines.append("\nTRANSITION PROBABILITIES\n")

    probs = {}

    for (s, a, ns), c in counts.items():

        p = c / sa_counts[(s, a)]
        probs[(s, a, ns)] = p

        lines.append(
            f"P({ns}|{s},{a}) = {p:.12f}"
        )

    lines.append("\nMEAN REWARDS\n")

    mean_rewards = {}

    for key, vals in rewards.items():

        mean_r = sum(vals) / len(vals)

        mean_rewards[key] = mean_r

        lines.append(
            f"R{key} = {mean_r:.12f}"
        )

    states = ["A", "B", "C", "D", "E"]

    V0 = {s: 0.0 for s in states}
    V0["END"] = 0.0

    policy = {
        "A": 1,
        "B": 0,
        "C": 1,
        "D": 1,
        "E": 0
    }

    def sweep(old_values):

        new_values = {}

        for s in states:

            a = policy[s]

            value = 0.0

            for (ss, aa, ns), prob in probs.items():

                if ss == s and aa == a:

                    reward = mean_rewards[(ss, aa, ns)]

                    value += prob * (
                        reward +
                        GAMMA * old_values.get(ns, 0.0)
                    )

            new_values[s] = value

        return new_values

    V1 = sweep(V0)

    V1["END"] = 0.0

    V2 = sweep(V1)

    lines.append("\nV1 TABLE\n")

    for s in states:
        lines.append(f"{s}: {V1[s]:.12f}")

    lines.append("\nV2 TABLE\n")

    for s in states:
        lines.append(f"{s}: {V2[s]:.12f}")

    lines.append("\nFINAL TABLE\n")

    lines.append(
        f"{'State':<10}{'V0':<15}{'V1':<15}{'V2':<15}"
    )

    for s in states:
        lines.append(
            f"{s:<10}"
            f"{0:<15.12f}"
            f"{V1[s]:<15.12f}"
            f"{V2[s]:<15.12f}"
        )

    save_text(
        "model_based.txt",
        "\n".join(lines)
    )

    return V1, V2


# ==========================================================
# Monte Carlo
# ==========================================================

def run_monte_carlo(games):

    lines = []

    lines.append("=== MONTE CARLO ===\n")

    returns = defaultdict(list)

    for game_id in sorted(games["game"].unique()):

        episode = games[
            games["game"] == game_id
        ]

        rewards = list(episode["reward"])

        rows = episode.to_dict("records")

        for i, row in enumerate(rows):

            state = row["state"]

            G = sum(rewards[i:])

            returns[state].append(G)

    results = {}

    for state in sorted(returns.keys()):

        vals = returns[state]

        avg = sum(vals) / len(vals)

        results[state] = avg

        lines.append(f"\nState {state}")

        lines.append(f"Returns = {vals}")
        lines.append(f"Visits = {len(vals)}")
        lines.append(f"Average = {avg:.12f}")

    lines.append("\nFINAL MONTE CARLO TABLE\n")

    lines.append(
        f"{'State':<10}{'Visits':<10}{'Value':<15}"
    )

    for state in sorted(results.keys()):

        lines.append(
            f"{state:<10}"
            f"{len(returns[state]):<10}"
            f"{results[state]:<15.12f}"
        )

    save_text(
        "monte_carlo.txt",
        "\n".join(lines)
    )

    return results


# ==========================================================
# TD(0)
# ==========================================================

def run_td(games):

    lines = []

    lines.append("=== TD(0) ===\n")

    V = {
        "A": 0.0,
        "B": 0.0,
        "C": 0.0,
        "D": 0.0,
        "E": 0.0
    }

    snapshots = []

    for p in range(2):

        lines.append(f"\nPASS {p+1}\n")

        for _, row in games.iterrows():

            s = row["state"]
            ns = row["next_state"]
            r = row["reward"]

            old = V[s]

            next_v = 0.0 if ns == "END" else V[ns]

            target = r + GAMMA * next_v

            V[s] = old + ALPHA * (
                target - old
            )

            lines.append(
                f"{s}->{ns} "
                f"old={old:.12f} "
                f"target={target:.12f} "
                f"new={V[s]:.12f}"
            )

        snapshots.append(V.copy())

    for idx, snap in enumerate(snapshots):

        lines.append(
            f"\nPASS {idx+1} SUMMARY"
        )

        for state in ["A","B","C","D","E"]:

            lines.append(
                f"{state}: {snap[state]:.12f}"
            )

    save_text(
        "td0.txt",
        "\n".join(lines)
    )

    return snapshots[-1]


# ==========================================================
# Q-Learning
# ==========================================================

def run_q_learning(games):

    lines = []

    lines.append("=== Q-LEARNING ===\n")

    Q = defaultdict(float)

    snapshots = []

    for p in range(2):

        lines.append(f"\nPASS {p+1}\n")

        for _, row in games.iterrows():

            s = row["state"]
            a = row["action"]
            ns = row["next_state"]
            r = row["reward"]

            old = Q[(s, a)]

            if ns == "END":
                max_next = 0.0
            else:
                max_next = max(
                    Q[(ns, 0)],
                    Q[(ns, 1)]
                )

            target = r + GAMMA * max_next

            Q[(s, a)] = old + ALPHA * (
                target - old
            )

            lines.append(
                f"({s},{a}) "
                f"old={old:.12f} "
                f"max_next={max_next:.12f} "
                f"target={target:.12f} "
                f"new={Q[(s,a)]:.12f}"
            )

        snapshots.append(dict(Q))

    for idx, snap in enumerate(snapshots):

        lines.append(
            f"\nPASS {idx+1} SUMMARY"
        )

        for s in ["A","B","C","D","E"]:

            lines.append(
                f"{s}: "
                f"Q(hit)={snap.get((s,1),0):.12f} "
                f"Q(stick)={snap.get((s,0),0):.12f}"
            )

    save_text(
        "qlearning.txt",
        "\n".join(lines)
    )

    return Q


# ==========================================================
# Comparison
# ==========================================================

def save_comparison():

    paper = [
        ["Model-Based", "V2(A)", -0.333333333333],
        ["MonteCarlo", "V(A)", -0.333333333333],
        ["TD0", "V(A)", -0.14003],
        ["QLearning", "Q(A,hit)", -0.13922]
    ]

    df = pd.DataFrame(
        paper,
        columns=[
            "method",
            "item",
            "paper_result"
        ]
    )

    out = os.path.join(
        OUTPUT_DIR,
        "comparison.csv"
    )

    df.to_csv(out, index=False)

    print(f"Saved: {out}")


# ==========================================================
# Main
# ==========================================================

def main():

    ensure_output_dir()

    states, games = load_data()

    run_model_based(games)

    run_monte_carlo(games)

    run_td(games)

    run_q_learning(games)

    save_comparison()

    print("\nPart C replay complete.")


if __name__ == "__main__":
    main()