import numpy as np
import pandas as pd
from env import load_days
from charging_env import ChargingEnv
from baselines import evaluate
from agents import split_days, train
import random

CAPACITY, BONUS, EPISODES = 60.0, 0.20, 3000
ALPHAS = [0.01, 0.05, 0.1, 0.3]
SEEDS = [0, 1, 2]


def score(m):
    return m["cost per day ($)"] + 0.5 * m["unmet kWh per day"]


days = load_days()
train_days, test_days = split_days(days)
train_env = ChargingEnv(train_days, reward_mode="bonus", bonus=BONUS,
                        state_mode="forced", capacity=CAPACITY)
test_env = ChargingEnv(test_days, state_mode="forced", capacity=CAPACITY)

rows = []
for algo in ["qlearning", "sarsa", "mc"]:
    for alpha in ALPHAS:
        for seed in SEEDS:
            print("Training", algo, "alpha", alpha, "seed", seed, flush=True)
            Q, _ = train(train_env, algo, episodes=EPISODES, alpha=alpha, seed=seed)
            policy = lambda s, rng: int(np.argmax(Q[s]))
            m = evaluate(test_env, policy, random.Random(0))
            rows.append({"algo": algo, "alpha": alpha, "seed": seed, "score": score(m)})

df = pd.DataFrame(rows)
g = df.groupby(["algo", "alpha"])["score"].agg(["mean", "std"]).round(2)
g.to_csv("results/robustness.csv")
print(g.to_string())