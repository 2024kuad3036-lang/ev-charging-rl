import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from env import load_days
from charging_env import ChargingEnv
from baselines import evaluate, always_full
from agents import split_days, train

CAPACITY, BONUS, EPISODES = 60.0, 0.20, 3000
CHECKPOINTS = {0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000, 2000, 3000}
SEEDS = [0, 1, 2]
ALGOS = ["qlearning", "sarsa", "mc"]


def score(m):
    return m["cost per day ($)"] + 0.5 * m["unmet kWh per day"]


days = load_days()
train_days, test_days = split_days(days)
train_env = ChargingEnv(train_days, reward_mode="bonus", bonus=BONUS,
                        state_mode="forced", capacity=CAPACITY)
test_env = ChargingEnv(test_days, state_mode="forced", capacity=CAPACITY)
ref = score(evaluate(test_env, always_full, random.Random(0)))

rows = []
for algo in ALGOS:
    for seed in SEEDS:
        print("Training", algo, "seed", seed, flush=True)

        def cb(ep, Q, algo=algo, seed=seed):
            if ep in CHECKPOINTS:
                policy = lambda s, rng: int(np.argmax(Q[s]))
                m = evaluate(test_env, policy, random.Random(0))
                rows.append({"algo": algo, "seed": seed, "episode": ep,
                             "score": score(m)})

        train(train_env, algo, episodes=EPISODES, seed=seed, callback=cb, every=1)

df = pd.DataFrame(rows)
df.to_csv("results/convergence_speed.csv", index=False)
mean = df.groupby(["algo", "episode"])["score"].mean().unstack(0)
print("always_full reference:", round(ref, 2))
print(mean.round(2).to_string())

for algo in ALGOS:
    c = mean[algo]
    final = c.iloc[-1]
    beat = c[c < ref].index.min()
    near = c[c <= final + 1.0].index.min()
    print(f"{algo}: beats always_full at episode {beat}; within 1.0 of its final score at episode {near}")

plt.figure(figsize=(8, 4))
for algo in ALGOS:
    g = df[df["algo"] == algo].groupby("episode")["score"].agg(["mean", "std"]).fillna(0)
    plt.plot(g.index, g["mean"], marker="o", markersize=3, label=algo)
    plt.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], alpha=0.2)
plt.axhline(ref, linestyle="--", color="gray", label="always_full")
plt.xscale("symlog", linthresh=10)
plt.ylim(20, 60)
plt.xlabel("Training episode (log scale)")
plt.ylabel("Test score (lower is better)")
plt.title("Convergence speed, bonus reward, 60 kW station")
plt.legend()
plt.savefig("results/convergence_speed.png", dpi=500, bbox_inches="tight")