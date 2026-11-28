import random
import numpy as np
import matplotlib.pyplot as plt
from env import load_days
from charging_env import ChargingEnv
from baselines import evaluate, always_full, price_aware, random_policy
from agents import split_days, train

EPISODES = 3000        # use 300 for a quick test first, then 3000 for the real run

days = load_days()
train_days, test_days = split_days(days)
print("Train days:", len(train_days), "| Test days:", len(test_days))
train_env = ChargingEnv(train_days)
test_env = ChargingEnv(test_days)


def score(m):
    return m["cost per day ($)"] + 0.5 * m["unmet kWh per day"]


table, curves = {}, {}
for name, policy in [("always_full", always_full),
                     ("price_aware", price_aware),
                     ("random", random_policy)]:
    table[name] = evaluate(test_env, policy, random.Random(0))

for algo in ["qlearning", "sarsa", "mc"]:
    print("Training", algo, "...")
    Q, returns = train(train_env, algo, episodes=EPISODES)
    np.save(f"results/Q_{algo}.npy", Q)
    curves[algo] = returns
    policy = lambda s, rng, Q=Q: int(np.argmax(Q[s]))
    table[algo] = evaluate(test_env, policy, random.Random(0))

print("\nTEST RESULTS (days the agent never trained on)")
print(f"{'method':<13}{'cost $':>9}{'unmet kWh':>11}{'unmet %':>9}{'score':>9}")
for name, m in table.items():
    print(f"{name:<13}{m['cost per day ($)']:>9.2f}{m['unmet kWh per day']:>11.2f}"
          f"{m['unmet (% of demand)']:>9.2f}{score(m):>9.2f}")

# Learning curves (smoothed)
w = min(100, max(2, EPISODES // 5))
plt.figure(figsize=(8, 4))
for algo, r in curves.items():
    plt.plot(np.convolve(r, np.ones(w) / w, mode="valid"), label=algo)
plt.xlabel("Episode")
plt.ylabel("Return (smoothed)")
plt.title("Learning curves")
plt.legend()
plt.savefig("results/learning_curves.png", dpi=500, bbox_inches="tight")