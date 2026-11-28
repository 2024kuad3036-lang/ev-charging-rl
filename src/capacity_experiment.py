import random
import numpy as np
import pandas as pd
from env import load_days, price
from charging_env import ChargingEnv
from baselines import evaluate, always_full
from agents import split_days, train

EPISODES = 3000
BONUS = 0.20                 # between the cheap (0.08) and expensive (0.25) prices
CAPACITIES = [45.0, 60.0]    # kW (the earlier experiments used 30 kW)


def just_in_time(state, rng):
    """Heuristic baseline: charge only if forced to, or if electricity is cheap."""
    hour = state // 16
    forced = (state % 16) // 4
    backlog = state % 4
    if forced == 0:
        return 2 if (price(hour) <= 0.08 and backlog > 0) else 0
    return 1 if forced == 1 else 2


def score(m):
    return m["cost per day ($)"] + 0.5 * m["unmet kWh per day"]


days = load_days()
train_days, test_days = split_days(days)

rows = []
for cap in CAPACITIES:
    test_env = ChargingEnv(test_days, state_mode="forced", capacity=cap)
    for name, policy in [("always_full", always_full), ("just_in_time", just_in_time)]:
        m = evaluate(test_env, policy, random.Random(0))
        rows.append({"capacity kW": cap, "reward": "-", "method": name, **m,
                     "score": score(m)})
    for mode in ["shaped", "bonus"]:
        train_env = ChargingEnv(train_days, reward_mode=mode, bonus=BONUS,
                                state_mode="forced", capacity=cap)
        for algo in ["qlearning", "sarsa", "mc"]:
            print("Training", cap, "kW |", mode, "|", algo, flush=True)
            Q, _ = train(train_env, algo, episodes=EPISODES)
            policy = lambda s, rng, Q=Q: int(np.argmax(Q[s]))
            m = evaluate(test_env, policy, random.Random(0))
            rows.append({"capacity kW": cap, "reward": mode, "method": algo, **m,
                         "score": score(m)})

out = pd.DataFrame(rows)
out.to_csv("results/capacity_results.csv", index=False)
print(out[["capacity kW", "reward", "method", "cost per day ($)",
           "unmet kWh per day", "score"]].round(2).to_string(index=False))