import os
import ast

import gymnasium as gym
import pandas as pd


TRAIN_SEEDS = [11, 22, 33]

EVAL_SEEDS = {
    11: 1011,
    22: 1022,
    33: 1033
}

NUM_GAMES = 10000
SAFETY_LIMIT = 100

QTABLE_DIR = "outputs/q-learning"
OUTPUT_DIR = "outputs/q-learning/evaluation"


def fixed_policy(obs):
    player_sum, dealer_showing, usable_ace = obs

    if player_sum < 20:
        return 1

    return 0


def obs_to_state(obs):
    player_sum, dealer_showing, usable_ace = obs

    return (
        player_sum,
        dealer_showing,
        int(usable_ace)
    )


def load_qtable(seed, epsilon):
    epsilon_name = str(epsilon).replace(".", "_")

    file_path = (
        f"{QTABLE_DIR}/"
        f"seed{seed}_eps{epsilon_name}_qtable.csv"
    )

    df = pd.read_csv(file_path)

    q = {}

    for _, row in df.iterrows():

        state = ast.literal_eval(row["state"])

        q[(state, 0)] = row["q_stick"]
        q[(state, 1)] = row["q_hit"]

    return q


def greedy_q_action(q, state):
    q_stick = q.get((state, 0), 0.0)
    q_hit = q.get((state, 1), 0.0)

    if q_hit > q_stick:
        return 1

    if q_stick > q_hit:
        return 0

    return 0


def evaluate_policy(
    policy_name,
    eval_seed,
    q_table=None
):
    env = gym.make(
        "Blackjack-v1",
        natural=False,
        sab=False
    )

    wins = 0
    losses = 0
    draws = 0
    cutoffs = 0

    rewards = []

    obs, _ = env.reset(
        seed=eval_seed
    )

    for game in range(NUM_GAMES):

        if game > 0:
            obs, _ = env.reset()

        game_reward = 0

        terminated_normally = False

        for step in range(SAFETY_LIMIT):

            if policy_name == "baseline":
                action = fixed_policy(obs)

            else:
                state = obs_to_state(obs)

                action = greedy_q_action(
                    q_table,
                    state
                )

            next_obs, reward, terminated, truncated, _ = env.step(action)

            game_reward = reward

            if terminated:

                terminated_normally = True

                if reward == 1:
                    wins += 1

                elif reward == -1:
                    losses += 1

                else:
                    draws += 1

                break

            obs = next_obs

        if not terminated_normally:
            cutoffs += 1

        rewards.append(game_reward)

    env.close()

    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "cutoffs": cutoffs,
        "mean_reward": sum(rewards) / len(rewards)
    }


def main():
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    results = []

    for train_seed in TRAIN_SEEDS:

        eval_seed = EVAL_SEEDS[train_seed]

        baseline_result = evaluate_policy(
            policy_name="baseline",
            eval_seed=eval_seed
        )

        results.append({
            "training_seed": train_seed,
            "policy": "baseline",
            "evaluation_seed": eval_seed,
            **baseline_result
        })

        for epsilon in [0.2, 0.0]:

            q = load_qtable(
                train_seed,
                epsilon
            )

            result = evaluate_policy(
                policy_name="qlearning",
                eval_seed=eval_seed,
                q_table=q
            )

            results.append({
                "training_seed": train_seed,
                "policy": f"q_learning_eps_{epsilon}",
                "evaluation_seed": eval_seed,
                **result
            })

            print(
                f"Seed {train_seed} "
                f"epsilon={epsilon} "
                f"reward={result['mean_reward']:.4f}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        f"{OUTPUT_DIR}/evaluation_summary.csv",
        index=False
    )

    print()
    print(results_df)
    print()
    print("Finished evaluation.")


if __name__ == "__main__":
    main()