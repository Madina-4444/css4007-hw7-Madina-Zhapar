# test_policy_log.py

import pandas as pd

df = pd.read_csv(
    "outputs/game-logs/fixed_policy_seed11.csv"
)

print(df.head())

print("\nUnique games:")
print(df["game"].nunique())

print("\nSample states:")
print(df["observation"].head(10))