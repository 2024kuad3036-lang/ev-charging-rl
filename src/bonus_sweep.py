import random
import numpy as np
from env import load_days
from charging_env import ChargingEnv
from baselines import evaluate, always_full
from agents import split_days, train

EPISODES = 3000
BONUSES = [0.10, 0.15, 0.20, 0.30]

days = load_days()
train_days, test_days = split_days(days)
test_env = ChargingEnv(test_days)


def score(m):
    return m["cost per day ($)"] + 0.5 * m["unmet kWh per day"]


ref = evaluate(test_env, always_full, random.Random(0))
print("Reference always_full score:", round(score(ref), 2),
      "| cost", round(ref["cost per day ($)"], 2),
      "| unmet", round(ref["unmet kWh per day"], 2))
print(f"\n{'bonus':<7}{'algorithm':<11}{'cost $':>8}{'unmet kWh':>11}{'score':>8}")

for b in BONUSES:
    train_env = ChargingEnv(train_days, reward_mode="bonus", bonus=b)
    for algo in ["qlearning", "sarsa", "mc"]:
        Q, _ = train(train_env, algo, episodes=EPISODES)
        policy = lambda s, rng, Q=Q: int(np.argmax(Q[s]))
        m = evaluate(test_env, policy, random.Random(0))
        print(f"{b:<7}{algo:<11}{m['cost per day ($)']:>8.2f}"
              f"{m['unmet kWh per day']:>11.2f}{score(m):>8.2f}")