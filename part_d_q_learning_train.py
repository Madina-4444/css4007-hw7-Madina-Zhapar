import os
import random
from collections import defaultdict

import gymnasium as gym
import pandas as pd

SEEDS = [11, 22, 33]

TRAIN_GAMES = 50000
SAFETY_LIMIT = 100

ALPHA = 0.1
GAMMA = 1.0

EPSILONS = [0.2, 0.0]

OUTPUT_DIR = "outputs/q-learning"


def obs_to_state(obs):
    player_sum, dealer_showing, usable_ace = obs

    return (
        player_sum,
        dealer_showing,
        int(usable_ace)
    )


def epsilon_greedy(q_table, state, epsilon, rng):
    if rng.random() < epsilon:
        return rng.choice([0, 1])

    q_stick = q_table[(state, 0)]
    q_hit = q_table[(state, 1)]

    if q_stick > q_hit:
        return 0

    if q_hit > q_stick:
        return 1

    return rng.choice([0, 1])


def train_seed(seed, epsilon):
    env = gym.make(
        "Blackjack-v1",
        natural=False,
        sab=False
    )

    rng = random.Random(seed)

    q = defaultdict(float)

    visits = defaultdict(int)

    reward_log = []

    for game in range(1, TRAIN_GAMES + 1):

        obs, _ = env.reset()

        total_reward = 0

        for _ in range(SAFETY_LIMIT):

            state = obs_to_state(obs)

            action = epsilon_greedy(
                q,
                state,
                epsilon,
                rng
            )

            next_obs, reward, terminated, truncated, _ = env.step(action)

            total_reward += reward

            visits[(state, action)] += 1

            old_q = q[(state, action)]

            if terminated:
                max_next_q = 0.0
            else:
                next_state = obs_to_state(next_obs)

                max_next_q = max(
                    q[(next_state, 0)],
                    q[(next_state, 1)]
                )

            target = reward + GAMMA * max_next_q

            q[(state, action)] = (
                old_q
                + ALPHA * (target - old_q)
            )

            if terminated:
                break

            obs = next_obs

        reward_log.append(total_reward)

    env.close()

    return q, visits, reward_log


def save_q_tables(q, visits, seed, epsilon):
    rows = []

    states = sorted(
        {
            state
            for state, action in q.keys()
        }
    )

    for state in states:
        q_stick = q[(state, 0)]
        q_hit = q[(state, 1)]

        hit_visits = visits[(state, 1)]
        stick_visits = visits[(state, 0)]

        if q_hit > q_stick:
            greedy = "hit"
        elif q_stick > q_hit:
            greedy = "stick"
        else:
            greedy = "tie"

        rows.append({
            "state": str(state),
            "q_hit": q_hit,
            "q_stick": q_stick,
            "hit_visits": hit_visits,
            "stick_visits": stick_visits,
            "greedy_action": greedy
        })

    epsilon_name = str(epsilon).replace(".", "_")

    pd.DataFrame(rows).to_csv(
        f"{OUTPUT_DIR}/seed{seed}_eps{epsilon_name}_qtable.csv",
        index=False
    )


def save_training_rewards(rewards, seed, epsilon):
    blocks = []

    for start in range(0, TRAIN_GAMES, 1000):

        end = start + 1000

        mean_reward = (
            sum(rewards[start:end])
            / len(rewards[start:end])
        )

        blocks.append({
            "block": (start // 1000) + 1,
            "mean_reward": mean_reward
        })

    epsilon_name = str(epsilon).replace(".", "_")

    pd.DataFrame(blocks).to_csv(
        f"{OUTPUT_DIR}/seed{seed}_eps{epsilon_name}_training_rewards.csv",
        index=False
    )


def main():
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    for epsilon in EPSILONS:
        for seed in SEEDS:

            print(
                f"Training seed={seed}, epsilon={epsilon}"
            )

            q, visits, rewards = train_seed(
                seed,
                epsilon
            )

            save_q_tables(
                q,
                visits,
                seed,
                epsilon
            )

            save_training_rewards(
                rewards,
                seed,
                epsilon
            )

    print("Finished Q-learning training.")


if __name__ == "__main__":
    main()