# part_d_generate_games.py

import os
import gymnasium as gym
import pandas as pd

SEEDS = [11, 22, 33]
NUM_GAMES = 10000
SAFETY_LIMIT = 100

OUTPUT_DIR = "outputs/game-logs"


def fixed_policy(obs):
    """
    hit below 20
    stick at 20 or 21

    0 = stick
    1 = hit
    """

    player_sum, dealer_showing, usable_ace = obs

    if player_sum < 20:
        return 1

    return 0


def obs_to_string(obs):

    if obs == "END":
        return "END"

    player_sum, dealer_showing, usable_ace = obs

    return f"({player_sum},{dealer_showing},{int(usable_ace)})"


def generate_seed(seed):

    env = gym.make(
        "Blackjack-v1",
        natural=False,
        sab=False
    )

    rows = []

    obs, info = env.reset(seed=seed)

    for game_id in range(1, NUM_GAMES + 1):

        if game_id > 1:
            obs, info = env.reset()

        step = 0

        while True:

            step += 1

            if step > SAFETY_LIMIT:

                rows.append({
                    "seed": seed,
                    "game": game_id,
                    "step": step,
                    "observation": obs_to_string(obs),
                    "action": "CUTOFF",
                    "reward": 0,
                    "next_observation": "END",
                    "terminal": True,
                    "cutoff": True
                })

                break

            action = fixed_policy(obs)

            next_obs, reward, terminated, truncated, info = env.step(action)

            learner_next_state = (
                "END"
                if terminated
                else obs_to_string(next_obs)
            )

            rows.append({
                "seed": seed,
                "game": game_id,
                "step": step,
                "observation": obs_to_string(obs),
                "action": action,
                "reward": reward,
                "next_observation": learner_next_state,
                "terminal": terminated,
                "cutoff": False
            })

            if terminated:
                break

            obs = next_obs

    env.close()

    df = pd.DataFrame(rows)

    output_file = (
        f"{OUTPUT_DIR}/"
        f"fixed_policy_seed{seed}.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print(
        f"Seed {seed}: "
        f"{len(df)} transitions saved"
    )

    return df


def summarize_log(df, seed):

    terminal_rows = df[df["terminal"] == True]

    wins = (terminal_rows["reward"] == 1).sum()
    draws = (terminal_rows["reward"] == 0).sum()
    losses = (terminal_rows["reward"] == -1).sum()

    return {
        "seed": seed,
        "games": df["game"].nunique(),
        "transitions": len(df),
        "terminals": int(df["terminal"].sum()),
        "cutoffs": int(df["cutoff"].sum()),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "mean_reward": terminal_rows["reward"].mean()
    }


def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    summary_rows = []

    for seed in SEEDS:

        df = generate_seed(seed)

        summary_rows.append(
            summarize_log(df, seed)
        )

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        f"{OUTPUT_DIR}/summary.csv",
        index=False
    )

    print("\n=== SUMMARY ===")
    print(summary_df)

    print("\nFinished generating logs.")


if __name__ == "__main__":
    main()