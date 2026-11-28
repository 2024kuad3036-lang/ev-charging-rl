import random
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from env import load_days
from charging_env import ChargingEnv
from baselines import evaluate, always_full
from agents import split_days, train

CAPACITY = 60.0
BONUS = 0.20
EPISODES = 3000
EVERY = 300
SEEDS = [0, 1, 2]            # raise to [0, 1, 2, 3, 4] later if time allows
ALGOS = ["qlearning", "sarsa", "mc"]
REWARDS = ["sparse", "shaped", "bonus"]


def score(m):
    return m["cost per day ($)"] + 0.5 * m["unmet kWh per day"]


days = load_days()
train_days, test_days = split_days(days)
test_env = ChargingEnv(test_days, state_mode="forced", capacity=CAPACITY)
ref = score(evaluate(test_env, always_full, random.Random(0)))
print("always_full reference score:", round(ref, 2), flush=True)

curve_rows, final_rows = [], []
for mode in REWARDS:
    train_env = ChargingEnv(train_days, reward_mode=mode, bonus=BONUS,
                            state_mode="forced", capacity=CAPACITY)
    for algo in ALGOS:
        for seed in SEEDS:
            print("Training", mode, algo, "seed", seed, flush=True)
            eval_time = [0.0]

            def cb(ep, Q):
                t1 = time.time()
                policy = lambda s, rng: int(np.argmax(Q[s]))
                m = evaluate(test_env, policy, random.Random(0))
                curve_rows.append({"reward": mode, "algo": algo, "seed": seed,
                                   "episode": ep, "score": score(m)})
                eval_time[0] += time.time() - t1

            t0 = time.time()
            Q, _ = train(train_env, algo, episodes=EPISODES, seed=seed,
                         callback=cb, every=EVERY)
            seconds = time.time() - t0 - eval_time[0]

            policy = lambda s, rng: int(np.argmax(Q[s]))
            m = evaluate(test_env, policy, random.Random(0))
            final_rows.append({"reward": mode, "algo": algo, "seed": seed,
                               "cost": m["cost per day ($)"],
                               "unmet": m["unmet kWh per day"],
                               "score": score(m), "train_seconds": seconds})

curves = pd.DataFrame(curve_rows)
final = pd.DataFrame(final_rows)
curves.to_csv("results/final_curves.csv", index=False)
final.to_csv("results/final_runs.csv", index=False)

summary = final.groupby(["reward", "algo"])[["cost", "unmet", "score", "train_seconds"]]
table = summary.mean().round(2).join(summary.std().round(2), rsuffix="_std")
table.to_csv("results/final_summary.csv")
print("\nalways_full reference score:", round(ref, 2))
print(table.to_string())

# Convergence plot for the bonus reward (mean over seeds, shaded = std)
plt.figure(figsize=(8, 4))
for algo in ALGOS:
    c = curves[(curves["reward"] == "bonus") & (curves["algo"] == algo)]
    g = c.groupby("episode")["score"].agg(["mean", "std"]).fillna(0)
    plt.plot(g.index, g["mean"], label=algo)
    plt.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], alpha=0.2)
plt.axhline(ref, linestyle="--", color="gray", label="always_full")
plt.xlabel("Training episode")
plt.ylabel("Test score (lower is better)")
plt.title("Convergence, bonus reward, 60 kW station")
plt.legend()
plt.savefig("results/convergence_bonus.png", dpi=500, bbox_inches="tight")